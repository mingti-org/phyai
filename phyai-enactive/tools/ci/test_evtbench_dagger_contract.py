from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.dynamic_tracking_teacher import DynamicTrackingDaggerTeacher
from enactive.data.dagger.dataset import DaggerVLADataset, DaggerRecordIndex
from enactive.data.dagger.evtbench_replay_teacher import EVTBENCH_STT_SPATIAL_TARGET_CONTRACT
from enactive.data.dagger.schema import DaggerConfig, DaggerStepContext
from enactive.core.common.trajectory_ops import compute_understander_pose_delta_local
from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorObservation
from enactive.runtime.simulator.evtbench_worker import _radial_recovery_target, _safe_recovery_candidate_valid


_REPLAY_CONFIG_SHA256 = "a" * 64


def _replay_payload(step: int) -> dict[str, object]:
    actions = np.zeros((16, 3), dtype=np.float64)
    actions[:, 0] = 0.5
    poses = np.zeros((17, 4), dtype=np.float64)
    poses[:, 0] = np.arange(17, dtype=np.float64) * 0.05
    return {
        "schema": "evtbench_pose_replay_teacher_v1",
        "config_sha256": _REPLAY_CONFIG_SHA256,
        "episode_id": "episode-0",
        "source_step": step,
        "decision_dt_s": 0.1,
        "action_horizon": 16,
        "actions_normalized": actions.tolist(),
        "robot_poses_world": poses.tolist(),
        "action_diagnostics": [
            {"distance_m": 2.0, "yaw_error_rad": 0.0} for _ in range(16)
        ],
        "main_state_digest_before": "b" * 64,
        "main_state_digest_after": "b" * 64,
        "alignment": {"max_pose_error": 0.0, "action_state_match": True},
        "simple_pid_version": "2.0.1",
    }


def _context(
    tmp_path,
    *,
    step: int,
    x: float,
    distance: float,
    path_found: bool = True,
    facing: float = 1.0,
    student_row0: tuple[float, float, float, float] = (0.1, 0.0, 0.0, 0.0),
    student_trajectory: np.ndarray | None = None,
    leader_direction: float = 1.0,
    leader_step_distance: float = 0.0,
    recovery_paths: list[list[list[float]]] | None = None,
    wants_stop: bool = False,
    stagnation_count: int = 0,
):
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    if student_trajectory is None:
        action = np.zeros((16, 4), dtype=np.float32)
        action[:] = np.asarray(student_row0, dtype=np.float32)
    else:
        action = np.asarray(student_trajectory, dtype=np.float32)
    state = np.asarray([x, 0.0, 0.88, 0.0], dtype=np.float32)
    leader_x = x + distance
    predicted_leader = np.asarray(
        [leader_x + leader_direction * leader_step_distance, 0.0],
        dtype=np.float64,
    )
    if recovery_paths is None:
        recovery_paths = [
            np.linspace([x, 0.0], predicted_leader + offset, 17).tolist()
            for offset in (
                np.asarray([-2.0, 0.0]),
                np.asarray([0.0, 2.0]),
                np.asarray([2.0, 0.0]),
                np.asarray([0.0, -2.0]),
            )
        ]
    history_states = np.repeat(state[None, :], 10, axis=0)
    history_states[:, 0] += np.arange(-9, 1, dtype=np.float32) * 0.01
    raw = {
        "metrics": {
            "distance_to_leader": distance,
            "human_following": float(distance <= 3.0 and facing >= 0.5),
            "facing": facing,
        },
        "dynamic_teacher_plan": {
            "recovery_path_candidates_xy_model": recovery_paths if path_found else [],
            "leader_xy_model": [leader_x, 0.0],
            "predicted_leader_xy_model": predicted_leader.tolist(),
            "leader_motion_source": "actual_displacement",
            "leader_planned_step_distance_m": leader_step_distance,
        },
        "dynamic_execution_control": {
            "ctrl_freq": 40.0,
            "longitudinal_speed": 15.0,
            "lateral_speed": 10.0,
            "angular_speed": 6.28,
        },
        "suite": "stt",
        "dataset_index": 0,
        "official_episode_id": "episode-0",
        "native_step": step,
        "dagger_teacher_rollout": _replay_payload(step),
        "dagger_teacher_failure": None,
    }
    history_indices = np.arange(step, step + 10)
    return DaggerStepContext(
        sim_obs=SimulatorObservation(
            rgb=image,
            rgb_views={view: image for view in NAVIGATION_RGB_VIEWS},
            state_xyzyaw=state,
            instruction="Follow the person.",
            episode_id="stt_train_000000",
            scene_id="scene.glb",
            task_type="evtbench",
            split="train",
            step_id=step,
            raw=raw,
        ),
        debug_base_dir=tmp_path,
        raw_rgb_np=image,
        current_view_rgbs={view: image for view in NAVIGATION_RGB_VIEWS},
        current_frame_index=int(history_indices[-1]),
        understander_frames=[image] * 10,
        instruction="Follow the person.",
        current_state=state,
        current_global=state,
        understander_indices=history_indices,
        understander_states_xyzyaw=history_states,
        past_actions_key=action,
        past_actions_interp=torch.from_numpy(action),
        hist_token_text="",
        summary_used="",
        summary_active_after_step="",
        raw_text="",
        actions_list=[],
        wants_stop=wants_stop,
        stop_reason="",
        pred_endpoint_dist_m=None,
        recon_traj_4d=action,
        recon_traj_4d_discrete=action[:8],
        move_dist=0.1,
        stagnation_count=stagnation_count,
        stop_gate_debug={},
    )


def _config(**kwargs) -> DaggerConfig:
    values = {
        "action_horizon": 16,
        "target_path_length_m": 1.5,
        "teacher_label_mode": "evtbench_pose_replay",
        "replay_teacher_config_path": Path("evtbench_pose_replay_teacher.json"),
        "replay_teacher_config_sha256": _REPLAY_CONFIG_SHA256,
    }
    values.update(kwargs)
    return DaggerConfig(**values)


@pytest.mark.parametrize("field,value", [
    ("action_horizon", 8), ("valid_action_dim", 3),
    ("trajectory_representation", "chunk_anchor"), ("target_path_length_m", 2.0),
])
def test_spatial_collection_rejects_incompatible_config_before_output(tmp_path, field, value):
    values = dict(enabled=True, output_dir=tmp_path / "dagger", model_path="checkpoint",
                  prompt_path="prompt.py", action_norm_mode="quantile",
                  trajectory_representation="step_delta", valid_action_dim=4)
    config = _config(**{**values, field: value})
    with pytest.raises(ValueError, match=field):
        config.validate()
    assert not config.output_dir.exists()


def test_pure_turn_teacher_is_persisted_without_aborting_collection(tmp_path):
    config = _config(enabled=True, output_dir=tmp_path / "dagger", model_path="checkpoint",
                     prompt_path="prompt.py", action_norm_mode="quantile",
                     trajectory_representation="step_delta", valid_action_dim=4).validate()
    ctx = _context(tmp_path, step=0, x=0.0, distance=2.0)
    actions = np.zeros((16, 3))
    actions[:, 2] = 0.5
    ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"] = actions.tolist()
    result = DaggerCollector(config).record(ctx)
    assert result["persisted"] and not result["abort_episode"]
    records = DaggerRecordIndex(config.output_dir / "all_samples.jsonl")
    assert len(records) == 1
    chunk = np.asarray(records[0]["teacher_action_chunk"])
    np.testing.assert_array_equal(chunk[:, :3], np.zeros((16, 3)))
    np.testing.assert_allclose(chunk[:, 3], np.rad2deg(0.5 * 6.28 / 40), atol=1.0e-6)
    assert records[0]["loss_weights"] == [1.0] * 16
    assert records[0]["teacher_action_contract"] == {**EVTBENCH_STT_SPATIAL_TARGET_CONTRACT, "decel_zone_m": 1.5}
    assert "execute_teacher_action_chunk" not in records[0]


def test_safe_recovery_candidate_validates_actual_snapped_clearance() -> None:
    assert _safe_recovery_candidate_valid(1.0)
    assert _safe_recovery_candidate_valid(2.0)
    assert _safe_recovery_candidate_valid(3.0)
    assert not _safe_recovery_candidate_valid(0.99)
    assert not _safe_recovery_candidate_valid(3.01)


def test_radial_recovery_target_preserves_current_side_at_two_meters() -> None:
    target = _radial_recovery_target(
        robot_position=[0.0, 0.0, 0.0],
        predicted_leader=[0.7969, 0.0, 0.0],
    )

    assert target is not None
    np.testing.assert_allclose(target, [-1.2031, 0.0, 0.0], atol=1e-6)
    assert np.linalg.norm(np.asarray(target)[[0, 2]] - np.asarray([0.7969, 0.0])) == pytest.approx(2.0)


@pytest.mark.parametrize("distance", [1.046909, 1.139763])
def test_dynamic_teacher_can_recover_from_observed_predicted_too_close_states(tmp_path, distance) -> None:
    leader_step_distance = 0.25
    predicted_leader_x = distance - leader_step_distance
    radial_target_x = predicted_leader_x - 2.0
    student_trajectory = np.zeros((16, 4), dtype=np.float32)
    student_trajectory[:, 0] = np.arange(1, 17, dtype=np.float32) * 0.09375
    ctx = _context(
        tmp_path,
        step=0,
        x=0.0,
        distance=distance,
        student_trajectory=student_trajectory,
        leader_direction=-1.0,
        leader_step_distance=leader_step_distance,
        recovery_paths=[np.linspace([0.0, 0.0], [radial_target_x, 0.0], 17).tolist()],
    )

    label = DynamicTrackingDaggerTeacher().label(ctx, _config())

    assert label.failure_type == "dynamic_tracking_recovery_predicted_too_close"
    assert label.execute_teacher is True
    assert label.record_disposition == "stage_cycle"
    assert label.abort_episode is False
    assert np.count_nonzero(label.execution_action_chunk[:, :2]) > 0
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk[:8],
        degree=True,
    )
    teacher_tick, held = DynamicTrackingDaggerTeacher._native_tick_path(
        pose=np.asarray(ctx.current_state, dtype=np.float64),
        trajectory=trajectory,
        control=ctx.sim_obs.raw["dynamic_execution_control"],
    )
    assert held is False
    _, _, minimum_distance = DynamicTrackingDaggerTeacher._tick_distances(
        teacher_tick,
        ctx.sim_obs.raw["dynamic_teacher_plan"],
    )
    assert minimum_distance >= 1.0 - 1e-3


def test_dynamic_teacher_recovers_from_observed_close_state_with_large_heading_error(tmp_path) -> None:
    pose = np.asarray([0.4379816, -0.3708557, 0.88, -41.63061], dtype=np.float32)
    leader_xy = np.asarray([1.4762393, -0.5051644], dtype=np.float64)
    predicted_leader_xy = np.asarray([1.2216440, -0.4811335], dtype=np.float64)
    radial_target = predicted_leader_xy + 2.0 * (
        pose[:2].astype(np.float64) - predicted_leader_xy
    ) / np.linalg.norm(pose[:2] - predicted_leader_xy)
    ctx = _context(
        tmp_path,
        step=0,
        x=float(pose[0]),
        distance=float(np.linalg.norm(leader_xy - pose[:2])),
        recovery_paths=[[pose[:2].tolist(), radial_target.tolist()]],
    )
    ctx.current_state[:] = pose
    ctx.sim_obs.state_xyzyaw[:] = pose
    ctx.sim_obs.raw["dynamic_teacher_plan"].update(
        {
            "leader_xy_model": leader_xy.tolist(),
            "predicted_leader_xy_model": predicted_leader_xy.tolist(),
            "leader_planned_step_distance_m": float(np.linalg.norm(predicted_leader_xy - leader_xy)),
        }
    )

    label = DynamicTrackingDaggerTeacher().label(ctx, _config())

    assert label.failure_type == "dynamic_tracking_recovery_predicted_too_close"
    assert label.execute_teacher is True
    assert label.abort_episode is False
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk[:8],
        degree=True,
    )
    teacher_tick, held = DynamicTrackingDaggerTeacher._native_tick_path(
        pose=pose.astype(np.float64),
        trajectory=trajectory,
        control=ctx.sim_obs.raw["dynamic_execution_control"],
    )
    assert held is False
    safe, end_distance, minimum_distance = DynamicTrackingDaggerTeacher._recovery_tick_is_safe(
        teacher_tick,
        ctx.sim_obs.raw["dynamic_teacher_plan"],
    )
    assert safe is True
    assert end_distance > float(ctx.sim_obs.raw["metrics"]["distance_to_leader"])
    assert minimum_distance >= float(ctx.sim_obs.raw["metrics"]["distance_to_leader"]) - 1e-3


def test_dynamic_teacher_maximizes_clearance_when_leader_closes_faster_than_one_tick(tmp_path) -> None:
    ctx = _context(
        tmp_path,
        step=0,
        x=0.0,
        distance=0.9,
        leader_direction=-1.0,
        leader_step_distance=0.3,
        recovery_paths=[np.linspace([0.0, 0.0], [-1.4, 0.0], 17).tolist()],
    )
    ctx.current_state[3] = 90.0
    ctx.sim_obs.state_xyzyaw[3] = 90.0

    label = DynamicTrackingDaggerTeacher().label(ctx, _config())

    assert label.failure_type == "dynamic_tracking_recovery_too_close"
    assert label.execute_teacher is True
    assert label.record_disposition == "stage_cycle"
    assert label.abort_episode is False
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk[:8],
        degree=True,
    )
    teacher_tick, held = DynamicTrackingDaggerTeacher._native_tick_path(
        pose=np.asarray(ctx.current_state, dtype=np.float64),
        trajectory=trajectory,
        control=ctx.sim_obs.raw["dynamic_execution_control"],
    )
    assert held is False
    strict_safe, end_distance, minimum_distance = DynamicTrackingDaggerTeacher._recovery_tick_is_safe(
        teacher_tick,
        ctx.sim_obs.raw["dynamic_teacher_plan"],
    )
    hold_tick = np.repeat(
        np.asarray(ctx.current_state, dtype=np.float64)[None, :2],
        DynamicTrackingDaggerTeacher.TICK_PATH_SAMPLES,
        axis=0,
    )
    _, hold_end_distance, hold_minimum_distance = DynamicTrackingDaggerTeacher._tick_distances(
        hold_tick,
        ctx.sim_obs.raw["dynamic_teacher_plan"],
    )
    assert strict_safe is False
    assert end_distance < 0.9
    assert minimum_distance > hold_minimum_distance
    assert end_distance > hold_end_distance


def test_dynamic_teacher_builds_full_spatial_h16_toward_safe_two_meter_target(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    teacher.label(_context(tmp_path, step=0, x=0.0, distance=3.5), _config())
    label = teacher.label(
        _context(tmp_path, step=10, x=0.0, distance=3.5),
        _config(),
    )

    assert label.execute_teacher is True
    assert label.record_disposition == "stage_cycle"
    assert label.loss_weights.tolist() == [0.0] * 16
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk,
        degree=True,
    )
    np.testing.assert_allclose(trajectory[-1, :2], [1.5, 0.0], atol=1e-6)
    assert np.count_nonzero(np.linalg.norm(label.execution_action_chunk[:, :2], axis=1)) == 16
    assert float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], trajectory[:, :2]]), axis=0), axis=1).sum()) <= 1.5


def test_dynamic_teacher_does_not_intervene_for_safe_micro_adjustment(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=1.55,
            student_row0=(0.1, 0.0, 0.0, 0.0),
        ),
        _config(),
    )

    assert label.execute_teacher is False
    assert label.record_disposition == "immediate"
    assert np.count_nonzero(label.teacher_action_chunk) == 0


def test_dynamic_teacher_anticipates_one_leader_tick_not_one_tick_per_row(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    teacher.label(_context(tmp_path, step=0, x=0.0, distance=3.5), _config())
    label = teacher.label(
        _context(
            tmp_path,
            step=10,
            x=0.0,
            distance=3.2,
            leader_step_distance=0.25,
        ),
        _config(),
    )

    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk,
        degree=True,
    )
    np.testing.assert_allclose(trajectory[-1, :2], [1.45, 0.0], atol=1e-6)


def test_dynamic_teacher_recovers_too_close_state_to_two_meter_target(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=0.8,
        ),
        _config(),
    )
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk,
        degree=True,
    )
    assert label.execute_teacher is True
    assert label.failure_type == "dynamic_tracking_recovery_too_close"
    assert float(np.linalg.norm(trajectory[-1, :2] - np.asarray([0.8, 0.0]))) >= 1.0


def test_dynamic_teacher_uses_hold_only_inside_official_safe_band(tmp_path) -> None:
    trajectory = np.zeros((16, 4), dtype=np.float32)
    trajectory[:, 0] = np.arange(1, 17, dtype=np.float32) * 0.09375
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=1.1,
            student_trajectory=trajectory,
        ),
        _config(),
    )

    assert label.failure_type == "dynamic_tracking_recovery_predicted_too_close"
    assert label.execute_teacher is True
    assert label.record_disposition == "stage_cycle"
    assert np.count_nonzero(label.teacher_action_chunk) == 0


def test_dynamic_teacher_does_not_intervene_only_because_robot_is_in_front(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=2.0,
            leader_direction=-1.0,
            leader_step_distance=0.25,
            wants_stop=True,
        ),
        _config(),
    )

    assert label.failure_type == "dynamic_tracking_student_safe"
    assert label.execute_teacher is False
    assert label.record_disposition == "immediate"


def test_dynamic_teacher_uses_recovery_path_after_ten_invisible_ticks(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    first = teacher.label(_context(tmp_path, step=0, x=0.0, distance=2.0, facing=0.0), _config())
    label = teacher.label(_context(tmp_path, step=10, x=0.0, distance=2.0, facing=0.0), _config())

    assert first.execute_teacher is False
    assert label.failure_type == "dynamic_tracking_recovery_not_visible"
    assert label.execute_teacher is True
    assert np.count_nonzero(label.execution_action_chunk[:, :2]) > 0


def test_dynamic_teacher_does_not_take_over_safe_student_stop(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=2.0,
            leader_step_distance=0.1,
            wants_stop=True,
        ),
        _config(),
    )

    assert label.failure_type == "dynamic_tracking_student_safe"
    assert label.execute_teacher is False
    assert label.record_disposition == "immediate"
    assert np.count_nonzero(label.loss_weights) == 0


def test_dynamic_teacher_allows_stop_before_predicted_too_far_state(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=2.9,
            leader_step_distance=0.2,
            wants_stop=True,
        ),
        _config(),
    )

    assert label.failure_type == "dynamic_tracking_student_safe"
    assert label.execute_teacher is False
    assert label.record_disposition == "immediate"
    assert label.loss_weights.tolist() == [0.0] * 16


def test_dynamic_teacher_previews_full_h8_through_native_tick_controller(tmp_path) -> None:
    trajectory = np.zeros((16, 4), dtype=np.float32)
    trajectory[:, 0] = np.arange(1, 17, dtype=np.float32) * 0.09375
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=1.2,
            student_trajectory=trajectory,
        ),
        _config(),
    )

    assert "predicted_too_close" in label.failure_type
    assert label.execute_teacher is True
    assert label.teacher_execute_horizon == 8


def test_dynamic_teacher_does_not_take_over_safe_stagnation(tmp_path) -> None:
    label = DynamicTrackingDaggerTeacher().label(
        _context(
            tmp_path,
            step=0,
            x=0.0,
            distance=2.0,
            stagnation_count=10,
        ),
        _config(),
    )

    assert label.failure_type == "dynamic_tracking_student_safe"
    assert label.execute_teacher is False
    assert np.count_nonzero(label.loss_weights) == 0


def test_dynamic_teacher_rejects_a_student_tick_that_crosses_the_leader_path(tmp_path) -> None:
    leader_start = np.asarray([1.2, 0.0], dtype=np.float64)
    leader_step = 0.25
    ctx = _context(
        tmp_path,
        step=0,
        x=0.0,
        distance=float(leader_start[0]),
        leader_direction=-1.0,
        leader_step_distance=leader_step,
        student_trajectory=np.column_stack(
            [
                np.arange(1, 17, dtype=np.float32) * 0.09375,
                np.zeros((16, 3), dtype=np.float32),
            ]
        ),
    )
    config = _config()
    label = DynamicTrackingDaggerTeacher().label(ctx, config)

    assert label.execute_teacher is True
    assert "predicted_too_close" in label.failure_type
    trajectory = relative_action_to_trajectory(
        np.zeros(4, dtype=np.float32),
        label.execution_action_chunk[:8],
        degree=True,
    )
    teacher_tick, held = DynamicTrackingDaggerTeacher._native_tick_path(
        pose=np.asarray(ctx.current_state, dtype=np.float64),
        trajectory=trajectory,
        control=ctx.sim_obs.raw["dynamic_execution_control"],
    )
    assert held is False
    _, _, minimum_distance = DynamicTrackingDaggerTeacher._tick_distances(
        teacher_tick,
        ctx.sim_obs.raw["dynamic_teacher_plan"],
    )
    assert minimum_distance >= 1.0 - 1e-3


def test_dynamic_teacher_hands_off_on_first_safe_student_tick(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config()

    correction = teacher.label(_context(tmp_path, step=0, x=0.0, distance=0.8), config)
    assert correction.execute_teacher is True
    assert correction.teacher_execute_horizon == 8
    assert correction.record_disposition == "stage_cycle"

    handoff = teacher.label(_context(tmp_path, step=1, x=0.1, distance=2.0), config)
    assert handoff.failure_type == "dynamic_tracking_handoff"
    assert handoff.execute_teacher is False
    assert handoff.record_disposition == "commit_cycle"


def test_successful_cycle_commits_complete_student_teacher_records(tmp_path) -> None:
    output = tmp_path / "dagger"
    config = _config(
        enabled=True,
        output_dir=output,
        execute_corrections=True,
        model_path="checkpoint",
        prompt_path="prompt.py",
        trajectory_representation="step_delta",
        action_norm_mode="quantile",
        valid_action_dim=4,
    )
    collector = DaggerCollector(config)

    first = collector.record(_context(tmp_path, step=0, x=0.0, distance=0.8))
    assert first["teacher_execute_horizon"] == 8
    assert np.asarray(first["execute_teacher_action_chunk"]).shape == (16, 4)
    assert first["persisted"] is False
    assert not (output / "all_samples.jsonl").exists()

    handoff = collector.record(_context(tmp_path, step=1, x=0.1, distance=2.0))
    assert handoff["persisted"] is True

    records = [json.loads(line) for line in (output / "all_samples.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 2
    assert {record["correction_cycle_id"] for record in records} == {1}
    assert [record["correction_weight"] for record in records] == [1.0, 0.0]
    assert [record["loss_weights"] for record in records] == [
        [1.0] * 16,
        [1.0] * 16,
    ]
    assert [record["failure_type"] for record in records][-1] == "dynamic_tracking_handoff"
    assert records[0]["understander_image_paths"][1:] == records[1]["understander_image_paths"][:-1]
    for record in records:
        assert np.asarray(record["student_action_chunk"]).shape == (16, 4)
        assert np.asarray(record["teacher_action_chunk"]).shape == (16, 4)
        assert "execute_teacher_action_chunk" not in record
        assert record["image_path"] == record["understander_image_paths"][-1]
    assert len(list(output.rglob("*.png"))) == 17
    assert np.asarray(records[0]["understander_states_xyzyaw"]).shape == (10, 4)
    assert "visual_memory_pose_delta" not in records[0]

    dataset = DaggerVLADataset(
        output / "all_samples.jsonl",
        action_stats={"q01": [-2.0] * 4, "q99": [2.0] * 4},
        state_stats={"min": [-10.0] * 4, "max": [10.0] * 4},
        correction_only=True,
    )
    sample = dataset[0]
    np.testing.assert_allclose(
        sample["visual_memory_pose_delta"].numpy(),
        compute_understander_pose_delta_local(
            np.asarray(records[0]["understander_states_xyzyaw"], dtype=np.float32)
        )[None, ...],
    )


def test_failed_cycle_is_not_published(tmp_path) -> None:
    output = tmp_path / "dagger"
    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=output,
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )

    collector.record(_context(tmp_path, step=0, x=0.0, distance=0.8))
    collector.reset_episode()

    assert not output.exists()


def test_cycle_identity_does_not_depend_on_every_n_persistence(tmp_path) -> None:
    output = tmp_path / "dagger"
    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=output,
            every_n=2,
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )

    collector.record(_context(tmp_path, step=1, x=0.0, distance=0.8))
    collector.record(_context(tmp_path, step=2, x=0.1, distance=2.0))
    collector.record(_context(tmp_path, step=3, x=0.2, distance=2.0))
    collector.record(_context(tmp_path, step=4, x=0.3, distance=2.0))

    records = [json.loads(line) for line in (output / "all_samples.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 2
    assert {record["correction_cycle_id"] for record in records} == {1}
    assert any(
        "frame_00000010" in path
        for path in records[0]["understander_image_paths"]
    )
    assert all(
        (output / path).is_file()
        for record in records
        for path in record["understander_image_paths"]
    )


def test_unavailable_path_has_no_training_label_and_discards_cycle(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config(execute_corrections=True)

    safe = teacher.label(
        _context(tmp_path, step=0, x=0.0, distance=2.0, path_found=False),
        config,
    )
    assert safe.execute_teacher is False
    assert safe.record_disposition == "immediate"
    assert safe.abort_episode is False
    assert np.count_nonzero(safe.loss_weights) == 0

    unsafe = teacher.label(
        _context(tmp_path, step=1, x=0.0, distance=0.8, path_found=False),
        config,
    )
    assert unsafe.execute_teacher is False
    assert unsafe.teacher_execute_horizon is None
    assert unsafe.record_disposition == "discard_cycle"
    assert unsafe.abort_episode is True

    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=tmp_path / "dagger",
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )
    record = collector.record(_context(tmp_path, step=2, x=0.0, distance=0.8, path_found=False))
    assert record["abort_episode"] is True
    assert record["persisted"] is False


def test_safe_request_persists_replay_teacher_label_without_execution(tmp_path) -> None:
    output = tmp_path / "dagger"
    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=output,
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )

    record = collector.record(_context(tmp_path, step=0, x=0.0, distance=2.0))

    assert record["persisted"] is True
    assert record["correction_weight"] == 0.0
    assert record["loss_weights"].tolist() == [1.0] * 16
    np.testing.assert_allclose(record["teacher_action_chunk"][:, 0], 1.5 / 16)
    assert "execute_teacher_action_chunk" not in record
    persisted = json.loads((output / "all_samples.jsonl").read_text().splitlines()[0])
    assert persisted["label_source"] == "evtbench_pose_replay"
    assert persisted["teacher_action_contract"] == {**EVTBENCH_STT_SPATIAL_TARGET_CONTRACT, "decel_zone_m": 1.5}
    assert "execute_teacher_action_chunk" not in persisted


def test_correction_uses_dynamic_chunk_but_trains_on_replay_chunk(tmp_path) -> None:
    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=tmp_path / "dagger",
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )

    ctx = _context(tmp_path, step=0, x=0.0, distance=0.8)
    for action in ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"]:
        action[0] = 0.02
    record = collector.record(ctx)

    assert record["correction_weight"] == 1.0
    from enactive.data.dagger.evtbench_replay_teacher import evtbench_normalized_controls_to_spatial_target
    expected, _ = evtbench_normalized_controls_to_spatial_target(
        ctx.sim_obs.raw["dagger_teacher_rollout"]["actions_normalized"],
        control=ctx.sim_obs.raw["dynamic_execution_control"], decel_zone_m=1.5,
    )
    np.testing.assert_array_equal(record["teacher_action_chunk"], expected)
    assert not np.allclose(
        record["execute_teacher_action_chunk"], record["teacher_action_chunk"]
    )


def test_invalid_replay_payload_aborts_without_persisting(tmp_path) -> None:
    output = tmp_path / "dagger"
    collector = DaggerCollector(
        _config(
            enabled=True,
            output_dir=output,
            execute_corrections=True,
            model_path="checkpoint",
            prompt_path="prompt.py",
            trajectory_representation="step_delta",
            action_norm_mode="quantile",
            valid_action_dim=4,
        )
    )
    ctx = _context(tmp_path, step=0, x=0.0, distance=2.0)
    ctx.sim_obs.raw["dagger_teacher_rollout"] = None
    ctx.sim_obs.raw["dagger_teacher_failure"] = "ReplayTeacherError: alignment failed"

    record = collector.record(ctx)

    assert record["abort_episode"] is True
    assert record["persisted"] is False
    assert record["correction_weight"] == 0.0
    assert record["failure_type"].startswith("evtbench_pose_replay_unavailable_")
    assert not output.exists()


def test_recovery_windows_use_native_ticks_and_reset_on_visibility(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config()
    for step in [20, 20, 21, 29]:
        assert not teacher.label(_context(tmp_path, step=step, x=0, distance=2, facing=0), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=30, x=0, distance=2, facing=1), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=31, x=0, distance=2, facing=0), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=40, x=0, distance=2, facing=0), config).execute_teacher
    assert teacher.label(_context(tmp_path, step=41, x=0, distance=2, facing=0), config).execute_teacher


@pytest.mark.parametrize('progress,extended', [(0.499, False), (0.5, True)])
def test_far_window_progress_and_absolute_fifteen_tick_deadline(tmp_path, progress, extended) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config()
    for step in [0, 0, 9]:
        assert not teacher.label(_context(tmp_path, step=step, x=0, distance=4), config).execute_teacher
    label = teacher.label(_context(tmp_path, step=10, x=0, distance=4-progress), config)
    assert label.execute_teacher is (not extended)
    if extended:
        assert not teacher.label(_context(tmp_path, step=14, x=0, distance=3.4), config).execute_teacher
        assert teacher.label(_context(tmp_path, step=15, x=0, distance=3.1), config).execute_teacher


def test_windows_independent_and_episode_reset(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config()
    teacher.label(_context(tmp_path, step=0, x=0, distance=4, facing=0), config)
    # Distance recovered but invisible remains: the independent timer still expires.
    assert teacher.label(_context(tmp_path, step=10, x=0, distance=3, facing=0), config).execute_teacher
    teacher.reset_episode()
    assert not teacher.label(_context(tmp_path, step=100, x=0, distance=4, facing=0), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=109, x=0, distance=3, facing=1), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=110, x=0, distance=4, facing=1), config).execute_teacher


def test_predicted_close_overrides_far_observation_window(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    # Deliberately large leader motion isolates the ordering of close versus far checks.
    ctx = _context(tmp_path, step=0, x=0, distance=3.5, leader_direction=-1, leader_step_distance=3, wants_stop=True)
    label = teacher.label(ctx, _config(execute_corrections=True))
    assert label.failure_type.endswith('predicted_too_close')
    # Impossible leader jump leaves no safe recovery, but must never grant grace.
    assert label.record_disposition == 'discard_cycle'
    assert label.abort_episode


def test_handoff_stays_strict_and_teacher_ticks_do_not_consume_student_window(tmp_path) -> None:
    teacher = DynamicTrackingDaggerTeacher()
    config = _config()
    teacher.label(_context(tmp_path, step=0, x=0, distance=0.8), config)
    label = teacher.label(_context(tmp_path, step=20, x=0, distance=2.9, leader_step_distance=0.2, wants_stop=True), config)
    assert label.execute_teacher
    label = teacher.label(_context(tmp_path, step=21, x=0, distance=2), config)
    assert label.record_disposition == 'commit_cycle'
    assert not teacher.label(_context(tmp_path, step=22, x=0, distance=4, facing=0), config).execute_teacher
    assert not teacher.label(_context(tmp_path, step=31, x=0, distance=4, facing=0), config).execute_teacher


@pytest.mark.parametrize('distance', [2.9, 3.5])
def test_recovery_allows_temporary_distance_increase_but_not_close_crossing(distance) -> None:
    teacher = DynamicTrackingDaggerTeacher
    plan = {'leader_xy_model': [distance, 0], 'predicted_leader_xy_model': [distance, 0]}
    retreat = np.array([[0, 0], [-0.3, 0]])
    assert teacher._recovery_tick_is_safe(retreat, plan)[0]
    crossing = np.array([[0, 0], [distance-0.5, 0]])
    assert not teacher._recovery_tick_is_safe(crossing, plan)[0]
