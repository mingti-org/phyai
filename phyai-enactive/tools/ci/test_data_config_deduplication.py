"""CI contracts for shared data configuration behavior."""

from __future__ import annotations

import importlib
import json
import sys
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import EnactiveCEDataConfig
from enactive.data.trajectory.map.data_configs.enactive_n1_data_config import (
    EnactiveN1DataConfig,
)
from enactive.data.trajectory.map.data_configs.enactive_n1_minti_data_config import EnactiveN1MintiDataConfig
from enactive.data.trajectory.map.data_configs.enactive_seg_ce_data_config import EnactiveSegCEDataConfig
from enactive.core.common.trajectory_ops import (
    keypoints_to_relative_actions,
    relative_deltas_to_absolute,
    sample_forward_keypoints,
    sample_history_keypoints,
)
from enactive.data.trajectory.map.post_transform_action_stats import (
    compute_canonical_post_transform_action_stats,
)
from enactive.data.trajectory.map.transform.canonical_action import (
    CanonicalActionTransform, RelativeToAbsoluteActionTransform,
)


def _modality_signature(config) -> dict[str, tuple[list[str], list[str]]]:
    return {
        name: (list(modality.modality_keys), list(modality.optional_keys or []))
        for name, modality in config.modality_configs.items()
    }


def test_n1_variants_share_the_same_modality_contract() -> None:
    metadata = {
        "memory_size": 14,
        "memory_step": 2,
        "understander_memory_size": 2,
        "generator_memory_size": 8,
    }
    assert _modality_signature(EnactiveN1DataConfig(**metadata)) == _modality_signature(
        EnactiveN1MintiDataConfig(**metadata)
    )


@pytest.mark.parametrize("config_type", [EnactiveN1DataConfig, EnactiveN1MintiDataConfig])
@pytest.mark.parametrize(("modality", "expected"), [
    ("video", [5, 0, 2, 5]),
    ("action", [2, 3, 4, 5, 6, 6, 5]),
])
def test_n1_map_selectors_are_spawn_serializable(config_type, modality, expected) -> None:
    config = config_type(memory_size=6, memory_step=3, understander_memory_size=1, generator_memory_size=3)
    config.action_horizon = 3
    mapping = config.modality_configs[modality]

    selector = ForkingPickler.loads(ForkingPickler.dumps(mapping.delta_indices))

    indices = selector.get_indices(modality, mapping.modality_keys[0], base_index=5, max_length=7)
    np.testing.assert_array_equal(indices, expected)
    assert selector.get_max_delta() == 1


def test_ce_variants_share_the_same_modality_contract() -> None:
    metadata = {
        "memory_size": 10,
        "understander_memory_size": 2,
        "generator_memory_size": 8,
    }
    assert _modality_signature(EnactiveCEDataConfig(**metadata)) == _modality_signature(
        EnactiveSegCEDataConfig(**metadata)
    )


@pytest.mark.parametrize("config_type", [EnactiveN1DataConfig, EnactiveN1MintiDataConfig, EnactiveCEDataConfig, EnactiveSegCEDataConfig])
@pytest.mark.parametrize("metadata", [{}, {"memory_size": 12, "understander_memory_size": 3, "generator_memory_size": 4}])
def test_image_history_and_pose_reconstruction_use_the_same_resolved_sampling(config_type, metadata) -> None:
    config = config_type(**metadata)
    selector = config.modality_configs["video"].delta_indices
    prepare = config.transforms.transforms[-1]
    sampled = selector.get_indices("video", "video.front", base_index=40, max_length=100)
    image_history = sampled[:-selector.generator_memory_size]
    pose_history = prepare._compute_understander_indices(base_index=40)
    np.testing.assert_array_equal(image_history, pose_history)


@pytest.mark.parametrize("preserve_anchor", [False, True])
@pytest.mark.parametrize("numpy_input", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_relative_to_absolute_transform_preserves_source_layout(preserve_anchor, numpy_input, dtype) -> None:
    deltas = torch.tensor([[1, 0, 0, 90], [1, 0, 1, -90]], dtype=dtype)
    expected = torch.tensor([[1, 0, 0, 90], [1, 1, 1, 0]], dtype=dtype)
    anchor = torch.tensor([[4, 5, 6, 7]], dtype=dtype)
    actions = torch.cat([deltas, anchor]) if preserve_anchor else deltas
    source = actions.numpy() if numpy_input else actions
    data = {"action.delta_pose": source}
    transform = RelativeToAbsoluteActionTransform(
        apply_to=["action.delta_pose", "action.missing_pose"], preserve_anchor=preserve_anchor,
    )
    assert transform.apply(data) is data
    assert data["action.delta_pose"] is source
    absolute = data["action.abs_pose"]
    assert absolute.dtype == dtype
    torch.testing.assert_close(absolute[:-1] if preserve_anchor else absolute, expected)
    if preserve_anchor:
        assert torch.equal(absolute[-1:], anchor)
    np.testing.assert_allclose(relative_deltas_to_absolute(deltas.numpy()), expected.numpy(), atol=1e-6)


@pytest.mark.parametrize("rows", [0, 1])
def test_anchor_only_or_empty_source_does_not_invent_an_action(rows) -> None:
    data = {"action.delta_pose": torch.zeros(rows, 4)}
    RelativeToAbsoluteActionTransform(
        apply_to=["action.delta_pose"], preserve_anchor=True,
    ).apply(data)
    assert "action.abs_pose" not in data


def test_canonical_sampling_preserves_rotations_and_decelerates_only_the_future() -> None:
    poses = np.array(
        [[0, 0, 0, 170], [0, 0, 0, -175], [1, 0, 1, -165], [1, 0, 1, -160]],
        dtype=np.float64,
    )
    uniform = sample_forward_keypoints(
        poses, base_index=0, horizon=2, target_path_length_m=1.0,
    )
    np.testing.assert_allclose(uniform, [[0, 0, 0, 170], [0.5, 0, 0.5, 190], [1, 0, 1, 200]])
    np.testing.assert_allclose(keypoints_to_relative_actions(uniform)[:, 3], [20, 10])

    slowed = sample_forward_keypoints(
        poses, base_index=0, horizon=2, target_path_length_m=1.0, decel_zone_m=2.0,
    )
    np.testing.assert_allclose(slowed[:, 0], [0, 0.25, 0.4375])
    history = sample_history_keypoints(
        poses, base_index=3, horizon=2, target_path_length_m=1.0,
    )
    np.testing.assert_allclose(history, uniform)
    terminal = sample_forward_keypoints(
        poses, base_index=3, horizon=2, target_path_length_m=1.0, decel_zone_m=2.0,
    )
    np.testing.assert_array_equal(keypoints_to_relative_actions(terminal), np.zeros((2, 4)))


def test_canonical_map_statistics_match_training_targets(tmp_path) -> None:
    poses = np.array(
        [[0, 0, 0, 170], [0, 0, 0, -175], [1, 0, 1, -165], [1, 0, 1, -160]],
        dtype=np.float64,
    )
    frame = pd.DataFrame({"observation.state": list(poses)})
    episode_dir = tmp_path / "data" / "chunk-000"
    episode_dir.mkdir(parents=True)
    frame.to_parquet(episode_dir / "episode_000000.parquet")
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": len(poses)}) + "\n",
    )
    (meta_dir / "info.json").write_text(json.dumps({
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "chunks_size": 1000,
    }))
    transform = CanonicalActionTransform(
        apply_to=["action.delta_pose"], action_horizon=2, target_path_length_m=1.0,
    )
    training_actions = np.concatenate([
        transform.apply({}, dataset=SimpleNamespace(curr_traj_data=frame), base_index=index)[
            "action.delta_pose"
        ][:-1]
        for index in range(len(poses))
    ])
    stats = compute_canonical_post_transform_action_stats(
        tmp_path, action_horizon=2, target_path_length_m=1.0,
    )["action"]["delta_pose"]
    np.testing.assert_array_equal(stats["mean"], training_actions.mean(axis=0))
    np.testing.assert_array_equal(stats["q99"], np.quantile(training_actions, 0.99, axis=0))


@pytest.mark.parametrize("tool_name", [
    "plot_canonical_action_alignment",
    "analyze_canonical_action_step_distribution",
    "plot_canonical_trajectory_examples",
])
def test_canonical_analysis_tools_execute_against_parquet(tmp_path, monkeypatch, tool_name) -> None:
    tool = importlib.import_module(f"tools.data.{tool_name}")
    episode_dir = tmp_path / "data" / "chunk-000"
    episode_dir.mkdir(parents=True)
    poses = np.zeros((20, 4), dtype=np.float64)
    poses[:, 0] = np.arange(20) * 0.2
    pd.DataFrame({"observation.state": list(poses)}).to_parquet(
        episode_dir / "episode_000000.parquet",
    )
    config = tmp_path / "data.yaml"
    config.write_text(f"datasets:\n- path: {tmp_path}\n")
    output = tmp_path / "result.json"
    argv = [
        tool_name, "--seg-ce-config", str(config), "--minti-config", str(config),
        "--horizon", "4", "--target-path-length-m", "1.0", "--output-json", str(output),
    ]
    if tool_name == "analyze_canonical_action_step_distribution":
        argv.extend([
            "--output-png-components", str(tmp_path / "components.png"),
            "--output-png-totals", str(tmp_path / "totals.png"),
        ])
    else:
        argv.extend(["--output-png", str(tmp_path / "plot.png")])
    monkeypatch.setattr(sys, "argv", argv)
    tool.main()
    payload = json.loads(output.read_text())
    assert payload["canonical_action"] == {
        "horizon": 4, "target_path_length_m": 1.0, "decel_zone_m": 0.0,
    }
    if "records" in payload:
        for record in payload["records"]:
            np.testing.assert_allclose(np.asarray(record["canonical_actions"])[:, 0], 0.25)
    else:
        assert payload["seg_ce"]["path_xy_m"]["max"] == pytest.approx(1.0)


def test_canonical_alignment_distinguishes_path_length_from_endpoint() -> None:
    from tools.data.plot_canonical_action_alignment import _analyze, _flatten_metric

    actions = np.array([[1, 0, 0, 90], [1, 0, 0, 0]], dtype=np.float32)
    metrics = _analyze([actions])
    assert metrics["path_xy_m"]["mean"] == pytest.approx(2.0)
    assert metrics["endpoint_xy_m"]["mean"] == pytest.approx(np.sqrt(2.0))
    assert _flatten_metric([actions], "path_xy") == pytest.approx([2.0])
    assert _flatten_metric([actions], "endpoint_xy") == pytest.approx([np.sqrt(2.0)])
