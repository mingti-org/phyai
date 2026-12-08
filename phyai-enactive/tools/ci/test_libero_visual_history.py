"""Physical LIBERO history must reach the shared model and online contracts."""

from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pytest

from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.data.trajectory.libero import OpenPILiberoDataset
from enactive.data.vla import build_vla_data
from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter
from tools.ci.test_manipulation_request_scope import _episode_request, handler  # noqa: F401


_TIMESTAMPS = ((0.0, 0.04, 0.11, 0.25, 0.39), (0.0, 0.0, 0.07))


def _write_fixture(root):
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v2.0", "chunks_size": 1000, "fps": 10,
        "data_path": "episode-{episode_index}.parquet",
    }))
    (meta / "openpi_norm_stats.json").write_text(json.dumps({
        key: {"q01": [-1.0] * width, "q99": [1.0] * width}
        for key, width in (("state", 8), ("actions", 7))
    }))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick the mug"}) + "\n")
    (meta / "episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": index, "length": len(times)}) + "\n"
        for index, times in enumerate(_TIMESTAMPS)
    ))
    for episode_index, timestamps in enumerate(_TIMESTAMPS):
        rows = []
        for index, timestamp in enumerate(timestamps):
            row = {
                "state": [float(episode_index * 10 + index)] * 8, "actions": [index / 10] * 7,
                "task_index": 0, "frame_index": index, "timestamp": timestamp,
            }
            for key, offset in (("image", 20), ("wrist_image", 100)):
                buffer = BytesIO()
                Image.fromarray(np.full((8, 12, 3), offset + episode_index * 30 + index, np.uint8)).save(buffer, format="PNG")
                row[key] = {"bytes": buffer.getvalue()}
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows), root / f"episode-{episode_index}.parquet")


@pytest.mark.parametrize("sampling,expected_indices", [
    ({"mode": "timestamp"}, [2, 3, 4]),
    ({"mode": "frame_ebbinghaus", "k": 0}, [0, 2, 4]),
    ({"mode": "frame_ebbinghaus", "k": 3}, [0, 3, 4]),
    ({"mode": "replan_sparse", "stride": 2}, [0, 2, 4]),
], ids=["timestamp", "uniform", "ebbinghaus", "stride"])
def test_libero_history_matches_online_and_model_inputs_across_episodes(
    tmp_path, handler, monkeypatch, sampling, expected_indices,  # noqa: F811
):
    _write_fixture(tmp_path)
    memory = normalize_visual_memory_config({"type": "video_vit", "history": {
        "num_frames": 3, "interval_seconds": 0.1, "views": ["left_wrist", "base"],
        "sampling": sampling,
    }})
    built = build_vla_data(
        config_path="unused.yaml", config_data={"action_horizon": 2, "datasets": [
            {"adapter": "libero_joint_action", "path": str(tmp_path)},
        ]}, data_args=SimpleNamespace(visual_memory_config=memory), training_args=SimpleNamespace(seed=7),
        traj_repr="step_delta", resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=False,
    )
    dataset = built.train_dataset
    baseline = OpenPILiberoDataset(tmp_path, action_horizon=2)
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None, norm_stats=built.norm_stats, image_token_id=1, image_seq_len=4,
        image_size=8, prompt_collator_enabled=True, visual_memory=memory,
    )
    handler._seed = 0
    handler._visual_memory_history_config = memory["history"]
    handler.model_runtime_metadata.update(visual_memory=memory, policy_image_views=["base", "left_wrist"])
    observed = []

    def build_inputs(**kwargs):
        observed.append(kwargs)
        return kwargs

    monkeypatch.setattr(handler.model, "build_policy_inputs", build_inputs)
    start = 0
    for episode_index, timestamps in enumerate(_TIMESTAMPS):
        for index, timestamp in enumerate(timestamps):
            sample = dataset[start + index]
            current = baseline[start + index]
            np.testing.assert_array_equal(sample["actions"], current["actions"])
            np.testing.assert_array_equal(sample["state"], current["state"])
            indices = sample["sample_meta"]["visual_memory_indices"]
            assert indices[-1] == index
            assert list(sample["visual_memory_frames"]) == ["left_wrist", "base"]
            assert "visual_memory_states" not in sample
            for view, frames in sample["visual_memory_frames"].items():
                np.testing.assert_array_equal(frames, [baseline[start + int(i)]["rgb_views"][view] for i in indices])
            np.testing.assert_allclose(sample["visual_memory_frame_gaps"],
                                       (np.asarray(timestamps)[indices] - timestamp) / 0.1)
            handler.infer(_episode_request(
                index, request_id=f"episode-{episode_index}-frame-{index}", timestamp_s=timestamp,
                rgb_views=sample["rgb_views"], proprio_state=sample["state"], instruction=sample["instruction"],
            ))
            online = observed[-1]
            for view, frames in sample["visual_memory_frames"].items():
                np.testing.assert_array_equal(online["visual_memory_frames"][view], frames)
            np.testing.assert_array_equal(online["visual_memory_frame_gaps"], sample["visual_memory_frame_gaps"])
            assert "visual_memory_states" not in online
            model_inputs = adapter(sample)
            assert model_inputs["visual_memory_pixel_values_videos"].shape == (1, 2, 3, 3, 8, 8)
            np.testing.assert_array_equal(model_inputs["visual_memory_frame_gaps"][0], sample["visual_memory_frame_gaps"])
            np.testing.assert_array_equal(model_inputs["visual_memory_view_indices"], [[1, 0]])
        start += len(timestamps)
    np.testing.assert_array_equal(dataset[4]["sample_meta"]["visual_memory_indices"], expected_indices)
    assert len(dataset) == len(baseline) == 8
    assert built.norm_stats == {"state": baseline.norm_stats["state"], "action": baseline.norm_stats["actions"]}


@pytest.mark.parametrize("timestamps,error", [
    (None, "requires recorded timestamp"),
    ([0.0, 0.1, float("nan"), 0.3, 0.4], "finite"),
    ([0.0, 0.1, 0.05, 0.3, 0.4], "monotonically"),
], ids=["missing", "nonfinite", "backward"])
def test_libero_history_requires_real_timestamps_but_current_only_samples_do_not(tmp_path, timestamps, error):
    _write_fixture(tmp_path)
    path = tmp_path / "episode-0.parquet"
    rows = pq.read_table(path).to_pylist()
    for index, row in enumerate(rows):
        row.pop("timestamp")
        if timestamps is not None:
            row["timestamp"] = timestamps[index]
    pq.write_table(pa.Table.from_pylist(rows), path)
    baseline = OpenPILiberoDataset(tmp_path)
    assert not any(key.startswith("visual_memory") for key in baseline[4])
    assert "timestamp" not in baseline._load_episode(0, path)
    dataset = OpenPILiberoDataset(tmp_path, visual_memory={"type": "video_vit", "history": {
        "num_frames": 3, "sampling": {"mode": "frame_ebbinghaus", "k": 0},
    }})
    with pytest.raises(ValueError, match=error):
        dataset[4]


@pytest.mark.parametrize("memory,error", [
    ({"type": "native", "history": {"num_frames": 3}}, "type=video_vit"),
    ({"type": "video_vit", "output_mode": "full_tokens", "history": {}}, "output_mode=current_only"),
    ({"type": "video_vit", "history": {"sampling": {"mode": "arc_eqfar"}}}, "Cartesian XY"),
    ({"type": "video_vit", "history": {"views": ["right_wrist"]}}, "no current image slot"),
])
def test_libero_rejects_unsupported_history_at_initialization(tmp_path, memory, error):
    _write_fixture(tmp_path)
    with pytest.raises(ValueError, match=error):
        OpenPILiberoDataset(tmp_path, visual_memory=memory)
