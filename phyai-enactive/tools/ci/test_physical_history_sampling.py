"""Offline physical samples and online requests must select the same history."""

from dataclasses import replace
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.data.trajectory.joint_position import LeRobotV3JointPositionDataset
from tools.ci.test_joint_position_trajectory import _config, _write_v3_fixture
from tools.ci.test_manipulation_request_scope import _episode_request, handler  # noqa: F401


SAMPLERS = [
    {"mode": "timestamp"},
    {"mode": "frame_ebbinghaus", "k": 0},
    {"mode": "frame_ebbinghaus", "k": 3},
    {"mode": "frame_uniform", "window_frames": 3, "include_start": False},
    {"mode": "latest", "include_start": False},
    {"mode": "replan_sparse", "stride": 2},
    {"mode": "random_global", "seed": 17},
    {"mode": "temporal_decay", "gamma": 0.2, "seed": 7},
    {"mode": "weighted_mixed", "seed": 23, "choices": [
        {"mode": "frame_ebbinghaus", "k": 0, "weight": 1},
        {"mode": "latest", "include_start": False, "weight": 2},
        {"mode": "random_global", "seed": 17, "weight": 1},
    ]},
]


def _history_dataset(root, timestamps, memory):
    """Extend the shared physical fixture to one five-row episode."""
    _write_v3_fixture(root)
    data_path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(data_path).to_pylist()
    for index, (row, timestamp) in enumerate(zip(rows, timestamps, strict=True)):
        row.update(episode_index=0, frame_index=index, task_index=0, timestamp=timestamp)
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    episode_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episode = pq.read_table(episode_path).to_pylist()[0]
    episode.update(dataset_to_index=len(rows), length=len(rows))
    for key in episode:
        if key.endswith("/to_timestamp"):
            episode[key] = 0.5
    pq.write_table(pa.Table.from_pylist([episode]), episode_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = 1
    info_path.write_text(json.dumps(info))
    return LeRobotV3JointPositionDataset(
        root, image_views=_config(root)["datasets"][0]["image_views"],
        action_horizon=2, valid_action_dim=14, visual_memory=memory,
    )


def _assert_history_equal(actual, expected):
    assert "visual_memory_states" not in actual
    assert "visual_memory_states" not in expected
    for view, frames in expected["visual_memory_frames"].items():
        np.testing.assert_array_equal(actual["visual_memory_frames"][view], frames)
    np.testing.assert_array_equal(actual["visual_memory_frame_gaps"], expected["visual_memory_frame_gaps"])


@pytest.mark.parametrize("sampling", SAMPLERS, ids=[
    "timestamp", "uniform", "ebbinghaus", "window-uniform", "latest", "stride", "random", "decay", "weighted",
])
@pytest.mark.parametrize("timestamps", [
    [0.0, 0.04, 0.11, 0.25, 0.39],
    [0.0, 0.04, 0.11, 0.11, 0.39],
    [0.0, 0.0, 0.11, 0.25, 0.39],
], ids=["irregular", "duplicate-clock", "duplicate-start-clock"])
def test_physical_dataset_and_handler_share_sampling_and_transaction(
    tmp_path, handler, monkeypatch, sampling, timestamps,  # noqa: F811 - shared pytest fixture
):
    memory = normalize_visual_memory_config({"type": "video_vit", "history": {
        "num_frames": 3, "interval_seconds": 0.1, "views": "all",
        "sampling": sampling,
    }})
    dataset = _history_dataset(tmp_path / "physical", timestamps, memory)
    handler._seed = 0
    handler._visual_memory_history_config = memory["history"]
    handler.model_runtime_metadata.update(
        visual_memory=memory, policy_image_views=["base", "left_wrist", "right_wrist"],
    )
    handler.model.capabilities = replace(handler.model.capabilities, supports_observation_history=True)
    observed = []

    def build_inputs(**kwargs):
        observed.append(kwargs)
        return kwargs

    monkeypatch.setattr(handler.model, "build_policy_inputs", build_inputs)
    decode = handler.model.decode_policy_actions
    try:
        for index, timestamp in enumerate(timestamps):
            sample = dataset[index]
            payload = _episode_request(
                index, timestamp_s=timestamp, rgb_views=sample["rgb_views"],
                proprio_state=sample["state"], instruction=sample["instruction"],
            )
            if index == 3:
                committed = handler._visual_history
                monkeypatch.setattr(handler.model, "decode_policy_actions", lambda *a, **k: np.zeros((1, 3)))
                with pytest.raises(ValueError, match="Policy action shape"):
                    handler.infer(payload)
                assert handler._visual_history is committed
                assert handler._next_request_sequence == index
                _assert_history_equal(observed[-1], sample)
                monkeypatch.setattr(handler.model, "decode_policy_actions", decode)
            result = handler.infer(payload)
            _assert_history_equal(observed[-1], sample)
            committed = handler._visual_history
            calls = len(observed)
            assert handler.infer(payload) == result
            assert len(observed) == calls
            assert handler._visual_history is committed
            if sampling["mode"] != "timestamp":
                assert len(committed) == index + 1
        first = dataset[0]
        handler.infer(_episode_request(
            0, request_id="reset-history", timestamp_s=timestamps[0],
            rgb_views=first["rgb_views"], proprio_state=first["state"],
        ))
        _assert_history_equal(observed[-1], first)
        assert len(handler._visual_history) == 1
        handler.release_session(client_session_id="client-one", assignment_id="run", env_id="env",
                                episode_id="episode", event_id="ended")
        assert handler._visual_history == []
        assert handler._visual_history_clock is None
    finally:
        dataset.clear_runtime_caches()
