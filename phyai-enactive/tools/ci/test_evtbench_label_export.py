"""PID export, portable resources, and publication after complete conversion."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from cli.app import run
from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.dataset import DaggerVLADataset
from enactive.data.dagger.evtbench_export import export_evtbench_labels
from enactive.data.dagger.evtbench_replay_teacher import (
    EVTBENCH_STT_NATIVE_CONTROL, evtbench_normalized_controls_to_spatial_target,
)
from enactive.data.dagger.record_io import iter_records
from tools.ci.test_evtbench_dagger_contract import _config, _context


def _collect(path, *, pure_turn=False):
    collector = DaggerCollector(_config(
        enabled=True, output_dir=path, execute_corrections=True,
        model_path="checkpoint", prompt_path="prompt.py",
        trajectory_representation="step_delta", action_norm_mode="quantile",
    ))
    ctx = _context(path, step=0, x=0., distance=2.)
    if pure_turn:
        poses = np.zeros((17, 4))
        poses[:, 3] = np.deg2rad(np.r_[0., np.cumsum([4.] * 8 + [-4.] * 8)])
        ctx.sim_obs.raw["dagger_teacher_rollout"]["robot_poses_world"] = poses.tolist()
        ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"] = (
            [[0., 0., .5]] * 8 + [[0., 0., -.5]] * 8
        )
    collector.record(ctx)
    return path / "all_samples.jsonl", ctx


def _dataset(index):
    return DaggerVLADataset(
        index, action_horizon=16, navigation_task="tracking", correction_only=False,
        action_stats={"q01": [-2.] * 4, "q99": [2.] * 4},
        state_stats={"min": [-10.] * 4, "max": [10.] * 4},
    )


def test_collect_export_pid_and_move_tree(tmp_path, monkeypatch):
    root = tmp_path / "data"
    first, ctx = _collect(root / "collection" / "node0")
    second, _ = _collect(root / "collection" / "node1", pure_turn=True)
    source = next(iter_records(first))
    assert source["dagger_teacher_rollout"] == ctx.sim_obs.raw["dagger_teacher_rollout"]
    assert source["dynamic_execution_control"] == ctx.sim_obs.raw["dynamic_execution_control"]
    assert source["native_step"] == 0
    assert run(["dagger", "export-evtbench-labels", str(first), str(second),
                "--output-root", str(root / "labels"), "--decel-zone-m", "1.5"]) == 0
    summary = json.loads((root / "labels/summary.json").read_text())
    assert summary["records"] == 2
    assert set(summary["outputs"]) == {"pid"}
    rows = list(iter_records(root / "labels/pid/dagger_replay.jsonl"))
    expected, _ = evtbench_normalized_controls_to_spatial_target(
        ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"],
        control=EVTBENCH_STT_NATIVE_CONTROL, decel_zone_m=1.5,
    )
    np.testing.assert_array_equal(rows[0]["teacher_action_chunk"], expected)
    np.testing.assert_array_equal(source["teacher_action_chunk"], expected)
    assert source["teacher_action_contract"] == rows[0]["teacher_action_contract"]
    yaw = np.rad2deg(.5 * 6.28 / 40)
    np.testing.assert_allclose(np.asarray(rows[1]["teacher_action_chunk"])[:, 3],
                               [yaw] * 8 + [-yaw] * 8, rtol=0., atol=1e-6)
    assert rows[0]["image_path"] == source["image_path"]
    assert rows[0]["loss_weights"] == source["loss_weights"] == [1.] * 16
    assert "dagger_teacher_rollout" not in rows[0]
    assert all(row["teacher_action_contract"]["decel_zone_m"] == 1.5 for row in rows)
    # Whole-tree replication must keep every relative image reference valid.
    moved = tmp_path / "peer-data"
    shutil.copytree(root, moved)
    monkeypatch.chdir(tmp_path)
    for variant in ("pid",):
        index = moved / "labels" / variant / "dagger_replay.jsonl"
        disk = json.loads(index.read_text().splitlines()[0])
        assert not Path(disk["image_path"]).is_absolute()
        dataset = _dataset(index)
        assert len(dataset) == 2
        for i in range(len(dataset)):
            assert str(moved) in dataset.records[i]["image_path"]
            assert dataset[i]["action_input"]["dagger_loss_weights"].shape[-1] == 16


def test_conversion_failure_keeps_previous_indexes_and_rerun_succeeds(tmp_path):
    source, _ = _collect(tmp_path / "collection")
    root = tmp_path / "labels"
    initial = source.read_text()
    export_evtbench_labels([source], root)
    previous = {p: p.read_bytes() for p in root.rglob("*.json*")}
    broken = json.loads(initial)
    broken["dagger_teacher_rollout"]["robot_poses_world"][0][0] = float("nan")
    source.write_text(initial + json.dumps(broken) + "\n")
    with pytest.raises(ValueError, match="finite"):
        export_evtbench_labels([source], root)
    assert {p: p.read_bytes() for p in previous} == previous
    assert not list(root.glob(".export-*"))
    source.write_text(initial)
    export_evtbench_labels([source], root)
    assert {p: p.read_bytes() for p in previous} == previous


@pytest.mark.parametrize("distance,facing", [(2., 1.), (3.5, 1.), (.7, 1.), (2., 0.)])
def test_online_final_labels_preserve_dynamic_execution(tmp_path, distance, facing):
    from enactive.data.dagger.dynamic_tracking_teacher import DynamicTrackingDaggerTeacher
    cfg = _config(enabled=True, output_dir=tmp_path, execute_corrections=True,
                  model_path="checkpoint", prompt_path="prompt.py",
                  trajectory_representation="step_delta", action_norm_mode="quantile")
    ctx = _context(tmp_path, step=0, x=0., distance=distance, facing=facing)
    actions = ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"]
    for a in actions:
        a[0] = .02  # Short rollout exercises the deceleration difference.
    baseline = DynamicTrackingDaggerTeacher().label(ctx, cfg)
    online = DaggerCollector(cfg).teacher.label(ctx, cfg)
    for field in baseline.__dataclass_fields__:
        if field in {"teacher_action_chunk", "teacher_actions_discrete", "loss_weights",
                     "label_source", "teacher_action_contract"}:
            continue
        np.testing.assert_equal(getattr(online, field), getattr(baseline, field), err_msg=field)
    final, _ = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL, decel_zone_m=1.5)
    uniform, _ = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL, decel_zone_m=0.)
    assert not np.allclose(final, uniform)
    np.testing.assert_array_equal(online.teacher_action_chunk, final)
