from fractions import Fraction
import multiprocessing as mp
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import av
import cv2
import numpy as np
import pytest

from enactive.data.common.video import OpenCVFrameReader, PyAVTimestampReader, VideoReaderCache
from enactive.data.trajectory.map.video import get_frames_by_timestamps


def _encode(path, *, codec="libx264", ticks=range(32)):
    with av.open(str(path), "w") as output:
        stream = output.add_stream(codec, rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.gop_size = 5
        if codec == "libaom-av1":
            stream.options = {"cpu-used": "8"}
        rows, cols, channels = np.indices((48, 64, 3))
        for index, tick in enumerate(ticks):
            rgb = (rows * 3 + cols * 5 + channels * 81 + index * 19).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = tick, Fraction(1, 20)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def _seek_rgb(container, stream, target, tolerance, studio):
    start = max(0, target if studio else target - tolerance)
    container.seek(int(start / float(stream.time_base)), stream=stream, any_frame=False, backward=True)
    chosen = None
    for frame in container.decode(stream):
        if frame.pts is None and not studio:
            continue
        chosen = frame
        time_base = stream.time_base if studio else frame.time_base
        seconds = float(frame.pts * time_base) if frame.pts is not None else 0.0
        if seconds + tolerance >= target:
            break
    return chosen.to_ndarray(format="rgb24") if chosen is not None else None


@pytest.mark.parametrize("codec", ["libx264", "libaom-av1"])
@pytest.mark.parametrize("studio", [False, True])
def test_pts_cursor_and_seek_fallback_match_native_pixels(tmp_path, codec, studio):
    path = _encode(tmp_path / "vfr.mp4", codec=codec, ticks=[3, 4, 5, 6, 10, 11, 14, 15, 16, 19, 20, 21, 24, 25])
    targets = [.15, .20, .25, .30, .35, .50, .475, .75, .75, .149, .201, 1.29, 2.70, .25]
    reader = PyAVTimestampReader.open(path)
    reader.cursor.container = Mock(wraps=reader.cursor.container)
    try:
        with av.open(str(path)) as reference:
            stream = reference.streams.video[0]
            stream.codec_context.thread_count = 1
            stream.codec_context.thread_type = "NONE"
            for index, target in enumerate(targets):
                pixels = reader.read(target, .025, seek_to_target=studio)
                expected = _seek_rgb(reference, stream, target, .025, studio)
                np.testing.assert_array_equal(pixels, expected)
                if index == 3:
                    assert reader.cursor.container.seek.call_count == 1
            assert 1 < reader.cursor.container.seek.call_count < len(targets)
    finally:
        reader.close()


def test_adjacent_decode_error_retries_the_original_keyframe_seek(tmp_path):
    path = _encode(tmp_path / "retry-pts.mp4")
    reader = PyAVTimestampReader.open(path)
    try:
        reader.read(.20, .025)
        failure = Mock(side_effect=av.error.InvalidDataError(1, "invalid packet"))
        reader.cursor.frames = iter(failure, None)
        actual = reader.read(.25, .025)
        failure.assert_called_once_with()
        with av.open(str(path)) as reference:
            expected = _seek_rgb(reference, reference.streams.video[0], .25, .025, False)
        np.testing.assert_array_equal(actual, expected)
    finally:
        reader.close()


@pytest.mark.parametrize("backend", ["decord", "opencv", "torchvision_av"])
def test_map_cache_preserves_backend_timestamps_color_and_resize(tmp_path, backend):
    path = str(_encode(tmp_path / "colors.mp4"))
    options = {"width": 32, "height": 24} if backend == "decord" else {}
    batches = [[0., .09, .125, .125, .21, .66], [.06, .31], [0., .91, .15, 1.15]]
    if backend == "decord":
        import decord

        reference = decord.VideoReader(path, **options, num_threads=2)
        times = reference.get_frame_timestamp(range(len(reference)))[:, :1]
        expected = [reference.get_batch(np.abs(times - batch).argmin(axis=0)).asnumpy() for batch in batches]
    elif backend == "opencv":
        capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            times = np.arange(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))[:, None] / capture.get(cv2.CAP_PROP_FPS)
            expected = []
            for batch in batches:
                frames = []
                for index in np.abs(times - batch).argmin(axis=0):
                    assert capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, pixels = capture.read()
                    assert ok
                    frames.append(pixels)
                expected.append(np.stack(frames))
        finally:
            capture.release()
    else:
        with av.open(path) as container:
            decoded = [(float(frame.time), frame.to_ndarray(format="rgb24")) for frame in container.decode(video=0)]
        times = np.array([time for time, _ in decoded])
        expected = [np.stack([decoded[np.flatnonzero(times <= target)[-1]][1] for target in batch]) for batch in batches]

    cache = VideoReaderCache(2)
    try:
        for batch, baseline in zip(batches, expected):
            actual = get_frames_by_timestamps(path, batch, backend, options, reader_cache=cache)
            np.testing.assert_array_equal(actual, baseline)
            assert len(cache) == 1
            actual[:] = 0
    finally:
        cache.clear()


def test_opencv_nominal_timestamp_access_seeks_across_vfr_gap(tmp_path):
    path = str(_encode(tmp_path / "gap.mp4", ticks=[*range(36), *range(240, 276)]))
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected = []
        for index in range(36):
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            assert ok
            expected.append(frame)
    finally:
        capture.release()
    actual = get_frames_by_timestamps(path, np.arange(36) / fps, "opencv")
    np.testing.assert_array_equal(actual, expected)


def test_failed_decode_closes_cached_handle_and_retry_reopens(tmp_path, monkeypatch):
    path = _encode(tmp_path / "retry.mp4")
    options = {"apiPreference": cv2.CAP_FFMPEG, "params": [cv2.CAP_PROP_N_THREADS, 1]}
    cache = VideoReaderCache(1)
    try:
        expected = get_frames_by_timestamps(str(path), [.4], "opencv", options, reader_cache=cache)
        reader, = cache.values()
        with monkeypatch.context() as patch:
            patch.setattr(reader, "read", Mock(side_effect=OSError("codec failed")))
            with pytest.raises(ValueError, match="codec failed"):
                get_frames_by_timestamps(str(path), [.4], "opencv", options, reader_cache=cache)
        assert not cache and not reader.capture.isOpened()
        actual = get_frames_by_timestamps(str(path), [.4], "opencv", options, reader_cache=cache)
        np.testing.assert_array_equal(actual, expected)
    finally:
        cache.clear()


def _open_fd_count(paths):
    return sum(link.resolve() in paths for link in Path("/proc/self/fd").iterdir())


def _open_capture(path):
    return OpenCVFrameReader(path, apiPreference=cv2.CAP_FFMPEG, params=[cv2.CAP_PROP_N_THREADS, 1])


def _worker_bounds(cache, paths, pipe):
    initial = len(cache), _open_fd_count(paths)
    opened = []
    pixels = []

    def open_reader(path):
        reader = _open_capture(path)
        opened.append((_open_fd_count(paths), int(reader.capture.get(cv2.CAP_PROP_N_THREADS))))
        return reader

    try:
        for path in paths:
            reader = cache.get_or_open(path, lambda path=path: open_reader(path))
            pixels.append(reader.read(3).tobytes())
    finally:
        cache.clear()
    pipe.send((initial, opened, len(set(pixels)), _open_fd_count(paths)))
    pipe.close()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires Linux file descriptor inspection")
@pytest.mark.parametrize("method", [method for method in ("fork", "spawn") if method in mp.get_all_start_methods()])
def test_warm_cache_worker_starts_cold_evicts_before_open_and_closes(tmp_path, method):
    paths = [tmp_path / f"view{index}.mp4" for index in range(4)]
    _encode(paths[0])
    for path in paths[1:]:
        copyfile(paths[0], path)
    cache = VideoReaderCache(2)
    context = mp.get_context(method)
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker_bounds, args=(cache, paths, send))
    try:
        expected = cache.get_or_open(paths[0], lambda: _open_capture(paths[0])).read(3)
        assert _open_fd_count(paths) == 1
        process.start()
        send.close()
        assert receive.poll(30)
        initial, opened, unique_images, final_fds = receive.recv()
        process.join(10)
        assert process.exitcode == 0
        assert initial == (0, 0) and final_fds == 0
        assert opened == [(1, 1), (2, 1), (2, 1), (2, 1)] and unique_images == 1
        assert _open_fd_count(paths) == (method == "spawn")
        actual = cache.get_or_open(paths[0], lambda: _open_capture(paths[0])).read(3)
        np.testing.assert_array_equal(actual, expected)
    finally:
        cache.clear()
        receive.close()
        send.close()
        if process.is_alive():
            process.terminate()
            process.join(10)
