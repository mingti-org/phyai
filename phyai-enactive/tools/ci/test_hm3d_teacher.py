from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.hm3d_teacher import (
    HM3DObjectNavTeacher,
    HM3D_TEACHER_LABEL_MODE,
    canonicalize_hm3d_teacher_plan,
)
from enactive.data.dagger.schema import DaggerConfig


def _plan(**updates):
    plan = {
        "schema": "hm3d_teacher_plan_v2",
        "status": "ready",
        "selection_identity": "subset-sha",
        "scene": "scene-a",
        "episode_id": "source-7",
        "dataset_index": 7,
        "source_step": 3,
        "target_identity": ["object", 0, 1],
        "goal_object_id": "object",
        "distance_to_goal_m": 2.0,
        "fixed_target_distance_m": 2.0,
        "native_step_duration_s": .1,
        "native_max_linear_velocity": .3,
        "native_max_angular_velocity": .45,
        "no_progress_budget_s": 2 * np.pi / .45 + 1.5 / .3,
        "current_pose": [0.0, 0.0, 0.0],
        "path_xy": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        "shadow_rollout": {
            "schema": "hm3d_fixed_goal_shadow_v1",
            "poses_global": [[i * .1, 0, 0, 0] for i in range(16)],
            "controls": [[.2, 0, .5]] * 15,
            "collisions": [False] * 15,
            "traveled_m": 1.5, "requested_length_m": 1.5,
            "stop_reason": "path_length", "main_pose_unchanged": True,
        },
    }
    plan.update(updates)
    if "distance_to_goal_m" in updates and "fixed_target_distance_m" not in updates:
        plan["fixed_target_distance_m"] = updates["distance_to_goal_m"]
    return plan


def _context(plan, **updates):
    raw = {
        "backend": "hm3d",
        "dataset_index": 7,
        "native_step": 3,
        "source_scene": "scene-a",
        "hm3d_teacher_plan": plan,
        "previous_execution_control": {"execution_owner": "student"},
    }
    values = {
        "sim_obs": NS(raw=raw, episode_id="source-7", scene_id="scene-a"),
        "force_teacher_label": False,
        "gt_path_error_delta_m": None,
        "gt_path_error_m": None,
        "stagnation_count": 0,
        "wants_stop": False,
        "recon_traj_4d": np.tile([.1, 0., 0., 0.], (16, 1)),
        "recon_traj_4d_discrete": np.array([[.1 * (i+1), 0., 0., 0.] for i in range(8)]),
    }
    values.update(updates)
    return NS(**values)


def _config(**updates):
    values = {
        "teacher_label_mode": HM3D_TEACHER_LABEL_MODE,
        "trajectory_representation": "step_delta",
        "model_path": "model",
        "prompt_path": "prompt",
        "action_norm_mode": "q99",
        "execute_corrections": True,
    }
    values.update(updates)
    return DaggerConfig(**values)


def test_canonicalizer_keeps_full_h16_and_body_frame_motion():
    chunk, contract, stop = canonicalize_hm3d_teacher_plan(
        _plan(), action_horizon=16, target_path_length_m=1.5
    )
    assert chunk.shape == (16, 4) and not stop
    assert np.sum(chunk[:, 0]) == pytest.approx(1.5)
    np.testing.assert_allclose(chunk[:, 1:3], 0.0, atol=1e-7)
    assert contract["target_identity"] == ["object", 0, 1]


def test_canonicalizer_emits_explicit_stop_at_native_goal_radius():
    chunk, _, stop = canonicalize_hm3d_teacher_plan(
        _plan(distance_to_goal_m=0.099, fixed_target_distance_m=2., path_xy=[]),
        action_horizon=16,
        target_path_length_m=1.5,
    )
    assert stop and not np.any(chunk)


def test_teacher_unavailable_or_wrong_identity_aborts_whole_attempt():
    teacher = HM3DObjectNavTeacher()
    unavailable = teacher.label(
        _context(_plan(status="unavailable", reason="unreachable")), _config()
    )
    assert unavailable.abort_episode
    assert unavailable.record_disposition == "discard_cycle"
    assert unavailable.correction_weight == 0
    mismatch = teacher.label(_context(_plan(source_step=4)), _config())
    assert mismatch.abort_episode and "identity_mismatch" in mismatch.failure_type


def test_teacher_stop_executes_and_teacher_motion_does_not_retrigger_stagnation():
    teacher = HM3DObjectNavTeacher()
    stop = teacher.label(_context(_plan(distance_to_goal_m=0.05, path_xy=[])), _config())
    assert stop.oracle_stop_label == 1 and stop.execute_teacher
    assert stop.teacher_actions_discrete == [0]

    ctx = _context(_plan(), stagnation_count=10)
    ctx.sim_obs.raw["previous_execution_control"] = {"execution_owner": "teacher"}
    label = teacher.label(ctx, _config())
    assert label.failure_type == "hm3d_student_agree"
    assert label.correction_weight == 0
    assert label.teacher_action_chunk.shape == (16, 4)


def test_far_student_stop_immediately_executes_teacher_motion():
    config = _config()
    collector = DaggerCollector(config)
    ctx = _context(
        _plan(distance_to_goal_m=2.0),
        wants_stop=True,
        actions_list=[0],
    )
    label = collector.teacher.label(ctx, config)
    assert label.failure_type == "hm3d_wrong_stop" and not label.execute_teacher

    outcome = collector._orchestrate(
        ctx, label, config, client_machine_flag=False
    )
    record = collector._execution_record(
        ctx=ctx,
        label=outcome.label,
        outcome=outcome,
        cfg=config,
        student_action=np.zeros((16, 4), dtype=np.float32),
        intervene_flags=np.ones((16,), dtype=bool),
        loss_weights=np.ones((16,), dtype=np.float32),
    )
    assert outcome.phase == "escort"
    assert record["execute_teacher"] is True
    assert record["teacher_wants_stop"] is False
    assert record["teacher_execute_horizon"] == 1
    assert np.asarray(record["execute_teacher_action_chunk"]).shape == (16, 4)
