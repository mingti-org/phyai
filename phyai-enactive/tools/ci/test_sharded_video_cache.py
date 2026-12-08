"""Bounded frame caching with the same decord resize/pixel contract."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from enactive.data.trajectory.sharded.episode_loader import EpisodeDataError, LeRobotEpisodeData


def episode(length=10000, video_size=(8, 6)):
    return LeRobotEpisodeData(pd.DataFrame({"task_index": [0] * length}), 7,
                              {"video.front": Path("fake.mp4"), "video.left": Path("left.mp4")},
                              {0: "go"}, video_size=video_size)


class Reader:
    calls = []
    opened = []
    length = 10000

    def __init__(self, path, *, num_threads, width=8, height=6):
        self.opened.append((path, width, height, num_threads))
        self.width, self.height = width, height

    def __len__(self):
        return self.length

    def get_batch(self, indices):
        self.calls.append(list(indices))
        result = np.stack([np.full((self.height, self.width, 3), int(i) % 256, dtype=np.uint8)
                           for i in indices])
        return SimpleNamespace(asnumpy=lambda: result)


@pytest.fixture
def reader(monkeypatch):
    import decord
    Reader.calls, Reader.opened, Reader.length = [], [], 10000
    monkeypatch.setattr(decord, "VideoReader", Reader)
    return Reader


def test_only_requested_unique_frames_are_decoded_and_return_order_preserved(reader):
    with episode() as data:
        frames = data.frames("video.front", [99, 2, 99, 50])
        assert reader.calls == [[2, 50, 99]]
        assert frames[:, 0, 0, 0].tolist() == [99, 2, 99, 50]
        frames[:] = 0
        assert data.frames("video.front", [99, 3])[:, 0, 0, 0].tolist() == [99, 3]
        assert reader.calls == [[2, 50, 99], [3]]
        assert reader.opened == [("fake.mp4", 8, 6, 2)]
    assert not data._video_readers and not data._frame_cache
    assert data._frame_cache_bytes == 0


def test_frame_lru_is_byte_bounded_across_views_and_handles_oversized_requests(reader):
    with episode() as data:
        frame_bytes = 8 * 6 * 3
        data._frame_cache_limit = 2 * frame_bytes
        result = data.frames("video.front", [0, 1, 2, 0])
        assert result[:, 0, 0, 0].tolist() == [0, 1, 2, 0]
        assert data._frame_cache_bytes == 2 * frame_bytes
        data.frames("video.left", [4, 5])
        assert list(data._frame_cache) == [("video.left", 4), ("video.left", 5)]
        assert data._frame_cache_bytes == sum(frame.nbytes for frame in data._frame_cache.values())
        data._frame_cache_limit = frame_bytes // 2
        data.close()
        data.frames("video.front", [9, 9])
        assert data._frame_cache_bytes == 0


def test_short_video_raises_even_when_requested_prefix_exists(reader):
    reader.length = 5
    with episode(length=10) as data, pytest.raises(EpisodeDataError, match="shorter than"):
        data.frames("video.front", [0])


@pytest.mark.parametrize("indices", [[-1], [10000]])
def test_invalid_indices_raise_without_decoding(reader, indices):
    with episode() as data, pytest.raises(EpisodeDataError, match="out of bounds"):
        data.frames("video.front", indices)
    assert not reader.calls


@pytest.mark.parametrize("stage", ["open", "decode"])
def test_reader_failures_preserve_cause_and_release_cached_resources(reader, monkeypatch, stage):
    import decord

    failure = OSError(f"video {stage} failed")

    def fail(*args, **kwargs):
        raise failure

    data = episode()
    key = "video.left" if stage == "open" else "video.front"
    with pytest.raises(EpisodeDataError, match=f"failed to {stage} episode video") as caught:
        with data:
            data.frames("video.front", [0])
            assert data._video_readers and data._frame_cache_bytes > 0
            if stage == "open":
                monkeypatch.setattr(decord, "VideoReader", fail)
            else:
                monkeypatch.setattr(reader, "get_batch", fail)
            data.frames(key, [1])

    assert caught.value.__cause__ is failure
    assert "dataset_episode=7" in str(caught.value)
    assert key in str(caught.value)
    assert str(data._video_paths[key]) in str(caught.value)
    if stage == "decode":
        assert "indices=[1]" in str(caught.value)
    assert not data._video_readers and not data._frame_cache
    assert data._frame_cache_bytes == 0


def test_real_decord_requested_frames_equal_sequential_preload_pixels(tmp_path):
    import av
    import decord
    path = tmp_path / "short.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        rng = np.random.default_rng(42)
        for _ in range(36):
            frame = av.VideoFrame.from_ndarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    baseline = decord.VideoReader(str(path), width=32, height=24, num_threads=2)
    full = baseline.get_batch(list(range(len(baseline)))).asnumpy()
    with LeRobotEpisodeData(pd.DataFrame({"task_index": [0] * 36}), 0,
                            {"video.front": path}, {0: "go"}, video_size=(32, 24)) as data:
        for indices in ([35, 0, 9, 9], [3, 30, 0, 35], [1, 17, 34]):
            np.testing.assert_array_equal(data.frames("video.front", indices), full[indices])
