"""Worker-local video handles and frame access in the source decoder's coordinates."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator, ValuesView
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Generic, NamedTuple, Protocol, TypeVar
from weakref import WeakSet

import numpy as np


class _Closeable(Protocol):
    def close(self) -> None: ...


_Reader = TypeVar("_Reader", bound=_Closeable)
_OPEN_CACHES: WeakSet[VideoReaderCache] = WeakSet()


class VideoReaderCache(Generic[_Reader]):
    """Single-consumer LRU. Evict before opening, pickle cold, close in the parent before fork."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Video reader capacity must be positive")
        self.capacity = capacity
        self._readers: OrderedDict[Hashable, _Reader] = OrderedDict()

    def get_or_open(self, key: Hashable, opener: Callable[[], _Reader]) -> _Reader:
        if key in self._readers:
            self._readers.move_to_end(key)
        else:
            if len(self._readers) == self.capacity:
                self._readers.popitem(last=False)[1].close()
            _OPEN_CACHES.add(self)
            self._readers[key] = opener()
        return self._readers[key]

    def discard(self, key: Hashable) -> None:
        reader = self._readers.pop(key, None)
        if reader is not None:
            reader.close()

    def clear(self) -> None:
        while self._readers:
            self._readers.popitem(last=False)[1].close()

    def __len__(self) -> int:
        return len(self._readers)

    def values(self) -> ValuesView[_Reader]:
        return self._readers.values()

    def __reduce__(self) -> tuple:
        return type(self), (self.capacity,)


def _close_before_fork() -> None:
    for cache in list(_OPEN_CACHES):
        cache.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_close_before_fork)


class OpenCVFrameReader:
    """Ordinal access, returning the capture's native BGR pixels."""

    def __init__(self, path: str | Path, **options: Any) -> None:
        import cv2

        self.path = path
        self.capture = cv2.VideoCapture(str(path), **options)
        if not self.capture.isOpened():
            self.close()
            raise OSError(f"Cannot open video {path}")
        self.frame_count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.next_index = 0
        self._start_times: np.ndarray | None = None

    def read(self, index: int, *, seek: bool = False) -> np.ndarray:
        import cv2

        if (seek or index != self.next_index) and not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise OSError(f"{self.path}: cannot seek to frame_index {index}")
        ok, frame = self.capture.read()
        if not ok:
            raise OSError(f"{self.path}: cannot decode frame_index {index}")
        self.next_index = index + 1
        return frame

    def read_timestamps(self, timestamps: list[float] | np.ndarray) -> np.ndarray:
        """Preserve nominal-FPS seeks. On VFR media they can land on different frames than ordinal reads."""
        import cv2

        if self._start_times is None:
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self._start_times = np.arange(int(self.frame_count))[:, None] / fps
        indices = np.abs(self._start_times - timestamps).argmin(axis=0)
        return np.array([self.read(int(index), seek=True) for index in indices])

    def close(self) -> None:
        self.capture.release()


class DecordFrameReader:
    """Indexed RGB batches with Decord's own codec, resize and duplicate handling."""

    def __init__(self, path: str | Path, **options: Any) -> None:
        import decord

        self.reader = decord.VideoReader(str(path), **{"num_threads": 1, **options})
        self._start_times: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.reader)

    def read_indices(self, indices: list[int] | np.ndarray) -> np.ndarray:
        batch = self.reader.get_batch(indices)
        return batch.asnumpy() if hasattr(batch, "asnumpy") else np.asarray(batch)

    def read_timestamps(self, timestamps: list[float] | np.ndarray) -> np.ndarray:
        if self._start_times is None:
            self._start_times = self.reader.get_frame_timestamp(range(len(self)))[:, :1].copy()
        indices = np.abs(self._start_times - timestamps).argmin(axis=0)
        return self.read_indices(indices)

    def close(self) -> None:
        self.reader = None
        self._start_times = None


@dataclass
class _DecodeCursor:
    container: Any
    frames: Iterator | None = None
    last_seconds: float | None = None


class PyAVTimestampReader(NamedTuple):
    """Timestamp access with an adjacent-frame shortcut checked against the decoded PTS."""

    cursor: _DecodeCursor
    stream: Any

    @classmethod
    def open(cls, path: str | Path, threads: int = 1) -> PyAVTimestampReader:
        import av

        container = av.open(str(path))
        try:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = threads
            if threads == 1:
                stream.codec_context.thread_type = "NONE"
            return cls(_DecodeCursor(container), stream)
        except BaseException:
            container.close()
            raise

    def read(self, target: float, tolerance: float, *, seek_to_target: bool = False) -> np.ndarray | None:
        """Read the first eligible PTS after a backward keyframe seek, or its last frame at EOF.

        Studio seeks at the target and treats missing PTS as zero. Physical v3 seeks
        half a nominal frame earlier and skips missing PTS. A forward step may bypass
        that seek only if the previous frame is ineligible and the next frame covers
        the new seek point. A gap, boundary ambiguity or reverse step uses the seek.
        """
        seek_seconds = max(0.0, target if seek_to_target else target - tolerance)
        cursor, stream = self
        last = cursor.last_seconds
        cursor.last_seconds = None
        if cursor.frames is not None and last is not None and last + tolerance < target <= last + 3 * tolerance:
            from av.error import FFmpegError

            try:
                frame = next(cursor.frames, None)
                if frame is not None and frame.pts is not None:
                    time_base = stream.time_base if seek_to_target else frame.time_base
                    seconds = float(frame.pts * time_base)
                    if seek_seconds <= seconds <= target + tolerance and seconds + tolerance >= target:
                        pixels = frame.to_ndarray(format="rgb24")
                        cursor.last_seconds = seconds
                        return pixels
            except FFmpegError:
                pass

        cursor.frames = None
        cursor.container.seek(
            int(seek_seconds / float(stream.time_base)), stream=stream, any_frame=False, backward=True,
        )
        cursor.frames = cursor.container.decode(stream)
        chosen = None
        for frame in cursor.frames:
            if frame.pts is None and not seek_to_target:
                continue
            time_base = stream.time_base if seek_to_target else frame.time_base
            seconds = float(frame.pts * time_base) if frame.pts is not None else 0.0
            chosen = frame
            if seconds + tolerance >= target:
                cursor.last_seconds = seconds if frame.pts is not None else None
                break
        return chosen.to_ndarray(format="rgb24") if chosen is not None else None

    def close(self) -> None:
        self.cursor.frames = None
        self.cursor.container.close()
