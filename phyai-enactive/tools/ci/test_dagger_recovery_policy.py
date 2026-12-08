"""Persisted recovery policy bounds and behavior under changed budgets."""

from dataclasses import replace
import hashlib
import json

import pytest

from enactive.data.dagger.dynamic_tracking_teacher import DynamicTrackingDaggerTeacher
from enactive.data.dagger.objectnav_orchestrator import ObjectNavOrchestrator, ObjectNavProgressClock
from enactive.data.dagger.recovery_policy import ObjectNavRecoveryPolicy, TrackingRecoveryPolicy
from enactive.data.dagger.schema import DaggerConfig, resolve_dagger_config_from_env
from tools.ci.test_evtbench_dagger_contract import _config, _context


def test_custom_policies_round_trip_through_existing_pinned_artifact(tmp_path):
    config = DaggerConfig(
        enabled=True, output_dir=tmp_path, model_path="checkpoint", prompt_path="prompt.py",
        trajectory_representation="step_delta", action_norm_mode="quantile",
        tracking_recovery=TrackingRecoveryPolicy(3, 4, 6, .2),
        objectnav_recovery=ObjectNavRecoveryPolicy(student_window=2., progress_grace=1.),
        ovon_recovery=ObjectNavRecoveryPolicy(student_window=3., max_corrections=2,
                                              wrong_stop_as_correction=True),
    )
    artifact = tmp_path / "dagger.json"
    payload = config.canonical_bytes()
    artifact.write_bytes(payload)
    loaded = resolve_dagger_config_from_env(
        default_output_dir=tmp_path, model_path="checkpoint", prompt_path="prompt.py",
        trajectory_representation="step_delta", action_norm_mode="quantile",
        action_horizon=16, valid_action_dim=4,
        environ={"ENACTIVE_DAGGER_CONFIG_PATH": str(artifact),
                 "ENACTIVE_DAGGER_CONFIG_SHA256": hashlib.sha256(payload).hexdigest()},
    )
    assert loaded.tracking_recovery == config.tracking_recovery
    assert loaded.objectnav_recovery == config.objectnav_recovery
    assert loaded.ovon_recovery == config.ovon_recovery
    assert loaded.canonical_bytes() == payload
    changed = replace(config, tracking_recovery=replace(config.tracking_recovery, invisible_ticks=4))
    assert changed.canonical_bytes() != payload
    raw = json.loads(payload)
    raw["config"]["tracking_recovery"]["old_visibility_window"] = 3
    with pytest.raises(ValueError, match="requires exactly"):
        DaggerConfig.from_dict(raw)


@pytest.mark.parametrize("values", [
    {"invisible_ticks": 0}, {"invisible_ticks": True},
    {"far_observation_ticks": 1.5}, {"far_extended_ticks": 9},
    {"far_progress_m": -0.1}, {"far_progress_m": float("nan")},
    {"far_progress_m": float("inf")},
])
def test_tracking_policy_rejects_unbounded_or_inconsistent_windows(values):
    with pytest.raises(ValueError):
        replace(TrackingRecoveryPolicy(), **values).validate()


@pytest.mark.parametrize("values", [
    {"student_window": 0}, {"student_window": float("inf")},
    {"progress_grace": -1}, {"teacher_min_progress_m": float("nan")},
    {"handoff_progress_m": -0.1}, {"max_corrections": True},
    {"max_corrections": 0}, {"wrong_stop_as_correction": 1},
    {"stationary_max_travel_m": -1}, {"stationary_max_travel_m": float("nan")},
])
def test_objectnav_policy_rejects_invalid_progress_and_recovery_budgets(values):
    with pytest.raises(ValueError):
        replace(ObjectNavRecoveryPolicy(), **values).validate()


def test_custom_tracking_windows_count_native_ticks_and_keep_absolute_cap(tmp_path):
    config = _config(tracking_recovery=TrackingRecoveryPolicy(2, 4, 6, .2))
    teacher = DynamicTrackingDaggerTeacher()
    for step in (0, 0, 3):
        assert not teacher.label(_context(tmp_path, step=step, x=0, distance=4), config).execute_teacher
    for step in (4, 5):
        assert not teacher.label(_context(tmp_path, step=step, x=0, distance=3.7), config).execute_teacher
    assert teacher.label(_context(tmp_path, step=6, x=0, distance=3.6), config).execute_teacher
    teacher.reset_episode()
    assert not teacher.label(_context(tmp_path, step=20, x=0, distance=2, facing=0), config).execute_teacher
    assert teacher.label(_context(tmp_path, step=22, x=0, distance=2, facing=0), config).execute_teacher


@pytest.mark.parametrize("predicted", [False, True])
def test_long_observation_windows_never_delay_close_distance_safety(tmp_path, predicted):
    config = _config(execute_corrections=True, tracking_recovery=TrackingRecoveryPolicy(100, 100, 150, .5))
    if predicted:
        ctx = _context(tmp_path, step=0, x=0, distance=3.5,
                       leader_direction=-1, leader_step_distance=3, wants_stop=True)
    else:
        ctx = _context(tmp_path, step=0, x=0, distance=.8)
    label = DynamicTrackingDaggerTeacher().label(ctx, config)
    assert label.failure_type.endswith("predicted_too_close" if predicted else "too_close")
    assert label.execute_teacher or label.abort_episode


def test_custom_goal_progress_and_turn_grace_share_one_orchestrator():
    policy = ObjectNavRecoveryPolicy(
        student_window=2., student_min_progress_m=.2, progress_grace=1.,
        teacher_min_progress_m=.05, handoff_progress_m=.4, max_corrections=1,
    )
    clock = ObjectNavProgressClock(1., 9., 1., "actions")
    orchestrator = ObjectNavOrchestrator()

    def step(native_step, distance):
        return orchestrator.step(distance=distance, native_step=native_step,
                                 clock=clock, policy=policy, wants_stop=False,
                                 teacher_stop=False, matching_turn=True)

    assert step(0, 10.)["phase"] == "student"
    assert step(2, 10.)["reason"] == "student_matching_turn_grace"
    assert step(3, 10.)["phase"] == "correction"
    result = step(4, 9.6)
    assert result["phase"] == "escort"
    assert result["reason"] == "correction_limit"
    assert result["progress_grace_budget"] == 1.
    assert result["student_min_progress_m"] == .2
    assert result["handoff_progress_m"] == .4


def test_native_owners_select_independent_configured_policies():
    from enactive.data.dagger.hm3d_teacher import HM3DObjectNavTeacher
    from enactive.data.dagger.ovon_teacher import OVONObjectNavTeacher

    config = DaggerConfig()
    assert HM3DObjectNavTeacher.recovery_policy(config).max_corrections == 3
    assert OVONObjectNavTeacher.recovery_policy(config).max_corrections == 5
    changed = replace(config, ovon_recovery=replace(config.ovon_recovery, max_corrections=2))
    assert HM3DObjectNavTeacher.recovery_policy(changed) == config.objectnav_recovery
    assert OVONObjectNavTeacher.recovery_policy(changed).max_corrections == 2
