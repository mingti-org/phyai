# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Hashable
import logging
import threading
from typing import Any

import numpy as np

from enactive.data.common.video import DecordFrameReader, OpenCVFrameReader, VideoReaderCache


_WORKER = threading.local()


def worker_video_readers() -> VideoReaderCache:
    """Share four handles across all map sources serviced by the same worker thread."""
    if not hasattr(_WORKER, "readers"):
        _WORKER.readers = VideoReaderCache(4)
    return _WORKER.readers


class _TorchvisionFrameReader:
    def __init__(self, path: str) -> None:
        import torchvision

        torchvision.set_video_backend("pyav")
        self.reader = torchvision.io.VideoReader(path, "video")
        self.path = path
        try:
            stream = self.reader.container.streams.video[0]
            stream.codec_context.thread_count = 1
            stream.codec_context.thread_type = "NONE"
        except BaseException:
            self.close()
            raise

    def read_timestamps(self, timestamps: list[float] | np.ndarray) -> np.ndarray:
        first_ts = timestamps[0]
        last_ts = timestamps[-1]
        self.reader.seek(first_ts, keyframes_only=True)
        loaded_frames = []
        loaded_ts = []
        try:
            for frame in self.reader:
                current_ts = frame["pts"]
                loaded_frames.append(frame["data"].numpy())
                loaded_ts.append(current_ts)
                if current_ts >= last_ts:
                    break
        except Exception:
            error_msg = f"Error reading video file: {self.path}\n"
            logging.warning(error_msg)
            try:
                with open("video_errors.log", "a") as handle:
                    handle.write(error_msg)
            except OSError:
                pass
            raise
        loaded_ts = np.array(loaded_ts)
        selected_frames = []
        for target_ts in timestamps:
            valid = np.flatnonzero(loaded_ts <= target_ts)
            index = valid[np.abs(loaded_ts[valid] - target_ts).argmin()] if valid.size else 0
            selected_frames.append(loaded_frames[index])
        return np.array(selected_frames).transpose(0, 2, 3, 1)

    def close(self) -> None:
        self.reader.container.close()


def _open_reader(
    path: str, backend: str, options: dict[str, Any],
) -> DecordFrameReader | OpenCVFrameReader | _TorchvisionFrameReader:
    if backend == "decord":
        return DecordFrameReader(path, **options)
    if backend == "opencv":
        import cv2

        if not options:
            try:
                return OpenCVFrameReader(path, apiPreference=cv2.CAP_ANY, params=[cv2.CAP_PROP_N_THREADS, 1])
            except OSError:
                pass
        return OpenCVFrameReader(path, **options)
    if backend == "torchvision_av":
        return _TorchvisionFrameReader(path)
    raise NotImplementedError(backend)


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict | None = None,
    *,
    reader_cache: VideoReaderCache | None = None,
) -> np.ndarray:
    """Decode in request order using the selected backend's timestamp and color convention."""
    options = video_backend_kwargs or {}
    cache = reader_cache if reader_cache is not None else VideoReaderCache(1)
    one_shot = reader_cache is None
    option_key = tuple((name, tuple(value) if isinstance(value, list) else value) for name, value in sorted(options.items()))
    key: Hashable = (video_path, video_backend, option_key)
    try:
        hash(key)
    except TypeError:
        key = object()
        one_shot = True
    try:
        reader = cache.get_or_open(key, lambda: _open_reader(video_path, video_backend, options))
        return reader.read_timestamps(timestamps)
    except OSError as exc:
        one_shot = True
        if video_backend == "opencv":
            raise ValueError(str(exc)) from exc
        raise
    except BaseException:
        one_shot = True
        raise
    finally:
        if one_shot:
            cache.discard(key)
