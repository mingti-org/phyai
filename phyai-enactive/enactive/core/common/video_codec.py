from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import av
import numpy as np


@dataclass(frozen=True)
class VideoCodecInfo:
    codec: str
    codec_tag: str
    pixel_format: str
    width: int
    height: int

    @property
    def browser_compatible(self) -> bool:
        return (
            self.codec == "h264"
            and self.codec_tag.lower() in {"avc1", "h264"}
            and self.pixel_format == "yuv420p"
        )


def probe_video(path: str | Path) -> VideoCodecInfo:
    """Read the first video stream and verify that at least one frame decodes."""

    video_path = Path(path)
    with av.open(video_path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {video_path}")
        stream = container.streams.video[0]
        if next(container.decode(stream), None) is None:
            raise ValueError(f"No decodable video frame found in {video_path}")
        context = stream.codec_context
        return VideoCodecInfo(
            codec=str(context.name or ""),
            codec_tag=str(context.codec_tag or ""),
            pixel_format=str(context.format.name if context.format else ""),
            width=int(context.width),
            height=int(context.height),
        )


@contextmanager
def _h264_output(path: Path) -> Iterator[Path]:
    with TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) as directory:
        temporary = Path(directory) / "video.mp4"
        yield temporary
        info = probe_video(temporary)
        if not info.browser_compatible:
            raise RuntimeError(f"Encoded video is not browser compatible: {temporary} ({info})")
        temporary.replace(path)


def _encode_h264(path: Path, frames: Iterable[av.VideoFrame], rate: Fraction) -> None:
    source = iter(frames)
    first = next(source, None)
    if first is None:
        raise ValueError("Cannot encode a video without frames")
    with av.open(path, mode="w", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.width = first.width + (first.width % 2)
        stream.height = first.height + (first.height % 2)
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "20"}
        for frame in chain((first,), source):
            normalized = frame.reformat(width=stream.width, height=stream.height, format=stream.pix_fmt)
            for packet in stream.encode(normalized):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def write_h264_video(
    path: str | Path,
    frames: Iterable[np.ndarray],
    *,
    fps: float,
    pixel_format: Literal["rgb24", "bgr24"] = "rgb24",
) -> None:
    """Atomically encode same-sized HWC uint8 frames into a browser-compatible MP4."""

    rate = Fraction(str(fps)).limit_denominator(100_000)
    if rate <= 0:
        raise ValueError("Video frame rate must be positive")

    def video_frames() -> Iterator[av.VideoFrame]:
        for frame in frames:
            height, width = frame.shape[:2]
            if height % 2 or width % 2:
                frame = np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)))
            yield av.VideoFrame.from_ndarray(frame, format=pixel_format)

    with _h264_output(Path(path)) as temporary:
        _encode_h264(temporary, video_frames(), rate)


def transcode_mp4_to_h264(
    path: str | Path,
    *,
    logger: logging.Logger | None = None,
) -> bool:
    """Atomically normalize an MP4 to browser-compatible H.264.

    Return ``True`` when the file was rewritten and ``False`` when it was
    already compatible. Raise on invalid input or a failed transcode while
    preserving the original file.
    """

    video_path = Path(path)
    info = probe_video(video_path)
    if info.browser_compatible:
        return False

    with _h264_output(video_path) as temporary:
        with av.open(video_path) as source:
            source_stream = source.streams.video[0]
            rate = source_stream.average_rate or source_stream.base_rate or Fraction(5, 1)
            _encode_h264(temporary, source.decode(source_stream), rate)
    if logger is not None:
        logger.info("Transcoded %s to browser-compatible H.264", video_path)
    return True


__all__ = ["VideoCodecInfo", "probe_video", "transcode_mp4_to_h264", "write_h264_video"]
