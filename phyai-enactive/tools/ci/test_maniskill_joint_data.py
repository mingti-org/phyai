"""Recorded controller commands, tail truth and arithmetic survive the data boundary."""

from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from enactive.core.common.quantiles import normalize_quantiles, unnormalize_quantiles
from enactive.core.config.validation import validate_data_config
from enactive.data.adapters import get_dataset_adapter, validate_dataset_source
from enactive.data.trajectory.maniskill import ManiSkillJointDataset
from enactive.data.vla import build_vla_data


def _fixture(root):
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "chunks_size": 1000,
                "fps": 10,
                "data_path": "episode_{episode_index}.parquet",
                "total_episodes": 2,
                "total_frames": 5,
                "features": {
                    "state": {"shape": [9]},
                    "actions": {"shape": [8]},
                    "image": {"shape": [6, 8, 3]},
                    "wrist_image": {"shape": [6, 8, 3]},
                },
            }
        )
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "episode_index": i,
                    "length": n,
                }
            )
            + "\n"
            for i, n in enumerate((3, 2))
        )
    )
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "insert the peg in the hole"}) + "\n")
    stats = {
        key: {
            "q01": np.linspace(-0.887787, -0.24577, width).tolist(),
            "q99": np.linspace(0.124994, 0.993824, width).tolist(),
        }
        for key, width in (("state", 9), ("actions", 8))
    }
    (root / "norm_stats.json").write_text(json.dumps({"norm_stats": stats}))
    rows_by_episode = []
    for ep, n in enumerate((3, 2)):
        rows = []
        for frame in range(n):
            row = {
                "state": [ep + frame / 11 + i / 13 for i in range(9)],
                "actions": [ep + frame / 7 + i / 17 for i in range(8)],
                "task_index": 0,
                "frame_index": frame,
            }
            for view, offset in (("image", 0), ("wrist_image", 51)):
                rgb = (np.arange(6 * 8 * 3).reshape(6, 8, 3) + offset + frame).astype(np.uint8)
                blob = BytesIO()
                Image.fromarray(rgb).save(blob, format="PNG")
                row[view] = {"bytes": blob.getvalue()}
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows), root / f"episode_{ep}.parquet")
        rows_by_episode.append(rows)
    return stats, rows_by_episode


def test_real_registry_shared_builder_preserves_asymmetric_command_and_tail(tmp_path):
    stats, rows = _fixture(tmp_path)
    cfg = {
        "action_horizon": 4,
        "trajectory_representation": "step_delta",
        "shuffle": False,
        "seed": 0,
        "datasets": [{"adapter": "maniskill_joint_action", "path": str(tmp_path)}],
    }
    assert not validate_data_config(cfg).errors
    result = build_vla_data(
        config_path="unused",
        config_data=cfg,
        data_args=SimpleNamespace(visual_memory_config=None),
        training_args=SimpleNamespace(seed=0, dataloader_drop_last=True),
        traj_repr="step_delta",
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=False,
    )
    assert result.sample_contract == "control_action_physical_v1"
    assert len(result.train_dataset) == 5
    tail = result.train_dataset[2]
    np.testing.assert_array_equal(tail["state"], np.asarray(rows[0][2]["state"], np.float32))
    np.testing.assert_array_equal(
        tail["actions"], np.repeat(np.asarray(rows[0][2]["actions"], np.float32)[None], 4, axis=0)
    )
    np.testing.assert_array_equal(tail["sample_meta"]["action_is_pad"], [False, True, True, True])
    assert tail["sample_meta"]["supervise_repeated_action_tail"] is True
    assert tail["sample_meta"]["normalization_arithmetic"] == "float64"
    assert result.norm_stats["action"]["q01"] == stats["actions"]["q01"]
    assert result.norm_stats["state"]["valid_dim"] == 9
    assert result.norm_stats["action"]["valid_dim"] == 8
    metadata = result.checkpoint_metadata["control_action"]
    assert metadata["control_mode"] == "pd_joint_delta_pos"
    assert metadata["modalities"]["action"]["actions"]["representation"] == "step_delta"
    assert metadata["modalities"]["state"]["state"]["shape"] == [9]
    assert get_dataset_adapter("maniskill_joint_action").action_dim == 8


def test_declared_arithmetic_matches_float64_reference_and_preserves_legacy(tmp_path):
    stats, _ = _fixture(tmp_path)
    dataset = ManiSkillJointDataset(tmp_path)
    values = dataset[1]["state"]
    reference = (values - np.asarray(stats["state"]["q01"], np.float64)) / (
        np.asarray(stats["state"]["q99"], np.float64) - np.asarray(stats["state"]["q01"], np.float64) + 1e-6
    ) * 2 - 1
    actual = normalize_quantiles(values, dataset.norm_stats["state"])
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(actual.astype(np.float32), reference.astype(np.float32))
    legacy = normalize_quantiles(values, stats["state"])
    assert legacy.dtype == np.float32
    assert not np.array_equal(legacy.astype(np.float64), actual)
    np.testing.assert_allclose(unnormalize_quantiles(actual, dataset.norm_stats["state"]), values, atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="arithmetic"):
        normalize_quantiles(values, stats["state"], arithmetic="auto")


@pytest.mark.parametrize(
    "field,value",
    [
        ("supervise_repeated_action_tail", "true"),
        ("supervise_repeated_action_tail", 1),
        ("normalization_arithmetic", None),
        ("normalization_arithmetic", "auto"),
        ("delta_action_mask", [True] * 8),
    ],
)
def test_invalid_capability_requests_rejected(field, value):
    with pytest.raises(ValueError):
        validate_dataset_source({"adapter": "maniskill_joint_action", "path": "/data", field: value})


def test_source_rejects_wrong_semantics_and_foreign_capability():
    cfg = {
        "action_horizon": 10,
        "trajectory_representation": "absolute_target",
        "datasets": [{"adapter": "maniskill_joint_action", "path": "/data"}],
    }
    assert validate_data_config(cfg).errors
    with pytest.raises(ValueError, match="control-command"):
        validate_dataset_source({"adapter": "joint_position", "path": "/data", "supervise_repeated_action_tail": True})


@pytest.mark.parametrize("problem", ["width", "nonfinite", "missing", "catalogue", "norm_conflict"])
def test_bad_real_source_rejected(tmp_path, problem):
    _fixture(tmp_path)
    if problem in {"width", "catalogue"}:
        path = tmp_path / "meta/info.json"
        info = json.loads(path.read_text())
        if problem == "width":
            info["features"]["state"]["shape"] = [8]
        else:
            info["total_frames"] = 6
        path.write_text(json.dumps(info))
    elif problem == "missing":
        (tmp_path / "episode_1.parquet").unlink()
    elif problem == "norm_conflict":
        path = tmp_path / "norm_stats.json"
        payload = json.loads(path.read_text())
        payload["norm_stats"]["actions"]["normalization_arithmetic"] = "float32"
        path.write_text(json.dumps(payload))
    else:
        path = tmp_path / "episode_0.parquet"
        rows = pq.read_table(path).to_pylist()
        rows[0]["actions"][7] = float("nan")
        pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises((ValueError, FileNotFoundError)):
        ManiSkillJointDataset(tmp_path)[0]


def test_disabling_tail_supervision_preserves_physical_truth(tmp_path):
    _fixture(tmp_path)
    sample = ManiSkillJointDataset(tmp_path, action_horizon=4, supervise_repeated_action_tail=False)[2]
    assert not sample["sample_meta"]["supervise_repeated_action_tail"]
    np.testing.assert_array_equal(sample["sample_meta"]["action_is_pad"], [False, True, True, True])
    assert np.all(sample["actions"][1:] == sample["actions"][0])


def test_float64_state_reaches_prompt_bins_without_early_rounding():
    from enactive.core.prompt.config import load_prompt_module
    from enactive.core.prompt.state import format_understander_state_prompt

    prompt = load_prompt_module("scripts/configs/prompts/openpi_pi05_state_instruction.py")
    # Just below an exactly representable bin edge; an FP32 cast crosses it.
    state = np.asarray([0.5 - 1e-10] * 9, dtype=np.float64)
    expected = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
    assert expected[0] != prompt.discretize_state(state.astype(np.float32))[0]
    np.testing.assert_array_equal(prompt.discretize_state(state), expected)
    rendered = prompt.format_user_text("insert the peg in the hole", state=state)
    assert "State: " + " ".join(map(str, expected)) + ";" in rendered
    captured = []
    format_understander_state_prompt(
        SimpleNamespace(format_state_prompt=lambda x: captured.append(x.copy()) or "state"), state, dims=9
    )
    assert captured[0].dtype == np.float64
    np.testing.assert_array_equal(captured[0], state)


def test_input_gate_rejects_dtype_value_and_nonfinite_drift():
    from tools.ci.pi05_maniskill_inputs import exact

    records = []
    expected = np.asarray([0.25, -0.5], np.float32)
    for changed in (expected.astype(np.float64), expected + np.float32(0.001), np.asarray([np.nan, -0.5], np.float32)):
        with pytest.raises(AssertionError):
            exact(changed, expected, field="actions", records=records)
    assert records == []
    exact(expected, expected.copy(), field="actions", records=records)
    assert records[0]["exact"]


def test_input_gate_rejects_unpassed_reference_before_payload_load(tmp_path):
    import hashlib
    from tools.ci.pi05_maniskill_inputs import admit_reference

    receipt = tmp_path / "reference-inputs.json"
    receipt.write_text(json.dumps({"passed": False, "clean": True}))
    with pytest.raises(ValueError, match="not passed"):
        admit_reference(tmp_path, hashlib.sha256(receipt.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="SHA"):
        admit_reference(tmp_path, "0" * 64)
