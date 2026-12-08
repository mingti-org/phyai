"""Conditional Habitat handoff must not shorten other collection budgets."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.replay_teacher import replay_student_action_disagrees
from enactive.data.dagger.schema import DaggerConfig, DaggerLabel


def _chunk(angle=0.0):
    chunk = np.tile([0.1, 0.0, 0.0, 0.0], (16, 1))
    chunk[0] = [0.0, 0.0, 0.0, angle]
    return chunk


def _case(**overrides):
    config = dict(
        execute_corrections=True, single_step_student=True,
        trajectory_representation="step_delta",
    )
    config.update(overrides)
    collector = DaggerCollector(DaggerConfig(**config))
    label = DaggerLabel(
        teacher_action_chunk=_chunk(), teacher_actions_discrete=[1], execution_action_chunk=None,
        failure_type="student_agree", oracle_stop_label=0,
        correction_weight=0.0, label_source="habitat_replay",
        loss_weights=np.ones(16),
    )
    ctx = SimpleNamespace(
        sim_obs=SimpleNamespace(
            episode_id="ep", scene_id="scene",
            raw={"metrics": {"distance_to_goal": 5.0,
                             "reference_path_gps": [[0, 0], [2, 0], [5, 0]],
                             "goal_gps": [5, 0]}},
        ),
        current_state=np.zeros(4), gt_progress_index=0, gt_path_error_m=0.5,
        move_dist=0.0, wants_stop=False, actions_list=[], stagnation_count=0,
        recon_traj_4d=_chunk(90),
    )
    collector.orchestrator._enter("post_error")
    collector._correction_cycle_id = 1
    return collector, ctx, label


def _step(collector, ctx, label):
    return collector._orchestrate(ctx, label, collector.config, client_machine_flag=False)


def test_fifth_request_rejoins_then_holds_and_returns_student():
    collector, ctx, label = _case()
    for _ in range(4):
        assert _step(collector, ctx, label).phase == "post_error"
    outcome = _step(collector, ctx, label)
    assert outcome.phase == "rejoin"
    assert outcome.emit_goal is not None
    assert not outcome.suppress_oracle
    assert collector.orchestrator._cycles == 1
    assert collector._correction_cycle_id == 1
    np.testing.assert_array_equal(outcome.label.teacher_action_chunk, label.teacher_action_chunk)
    np.testing.assert_array_equal(outcome.label.loss_weights, label.loss_weights)
    ctx.gt_path_error_m = 0.0
    assert _step(collector, ctx, label).phase == "hold"
    ctx.move_dist = 1.5
    assert _step(collector, ctx, label).phase == "normal"


def test_motion_at_threshold_resets_stagnant_counter():
    collector, ctx, label = _case()
    for _ in range(4):
        _step(collector, ctx, label)
    ctx.move_dist = 0.03
    assert _step(collector, ctx, label).phase == "post_error"
    ctx.move_dist = 0.0
    for _ in range(4):
        assert _step(collector, ctx, label).phase == "post_error"
    assert _step(collector, ctx, label).phase == "rejoin"


@pytest.mark.parametrize("config", [
    {"execute_corrections": False}, {"single_step_student": False},
    {"trajectory_representation": "chunk_anchor"},
])
def test_ineligible_config_retains_ten_request_backstop(config):
    collector, ctx, label = _case(**config)
    for _ in range(9):
        assert _step(collector, ctx, label).phase == "post_error"
    assert _step(collector, ctx, label).phase == "rejoin"


def test_reference_teacher_does_not_enable_rule():
    collector, ctx, label = _case()
    label = replace(label, label_source="reference_path_expert")
    for _ in range(9):
        assert _step(collector, ctx, label).phase == "post_error"
    assert _step(collector, ctx, label).phase == "rejoin"


@pytest.mark.parametrize("backend,correction_step", [("hm3d", 5), ("ovon", 10)])
def test_objectnav_progress_does_not_consume_vln_disagreement_state(backend, correction_step):
    from tools.ci import test_hm3d_teacher, test_ovon_dagger

    fixtures = test_hm3d_teacher if backend == "hm3d" else test_ovon_dagger
    collector = DaggerCollector(replace(fixtures._config(), single_step_student=True))
    collector.orchestrator._enter("post_error")
    collector.orchestrator._stagnant = 9
    for step in range(correction_step + 1):
        plan = fixtures._plan(source_step=step)
        if backend == "hm3d":
            plan["native_step_duration_s"] = 1.0
        ctx = fixtures._context(plan)
        ctx.sim_obs.raw["native_step"] = step
        label = collector.teacher.label(ctx, collector.config)
        assert not label.abort_episode
        outcome = _step(collector, ctx, label)
        assert outcome.phase == ("student" if step < correction_step else "correction")
        if backend == "ovon" and step == 5:
            assert outcome.objectnav_control["reason"] == "student_matching_forward_grace"
        assert collector.orchestrator.phase == "post_error"
        assert collector.orchestrator._stagnant == 9


def test_wrong_stop_still_escorts_on_fifth_request():
    collector, ctx, label = _case()
    for _ in range(4):
        _step(collector, ctx, label)
    ctx.wants_stop = True
    assert _step(collector, ctx, label).phase == "escort"


@pytest.mark.parametrize("angle,teacher_action,expected", [
    (90, 1, True), (-90, 1, True), (90, 2, False), (-90, 3, False),
    (30, 1, False), (30.001, 1, True), (15, 1, False), (90, 0, False),
])
def test_native_action_and_direction_must_both_disagree(angle, teacher_action, expected):
    assert replay_student_action_disagrees(_chunk(angle), _chunk(), [teacher_action]) == expected


def test_bearing_wrap_and_zero_displacement_heading_convention():
    assert not replay_student_action_disagrees(_chunk(179), _chunk(-179), [3])
    student = np.zeros((16, 4))
    student[0, 3] = 90
    teacher = np.zeros((16, 4))
    teacher[0, 3] = -90
    assert replay_student_action_disagrees(student, teacher, [3])
    # Client empty-plan fallback is forward, not STOP.
    assert replay_student_action_disagrees(np.zeros((16, 4)), teacher, [3])
    assert not replay_student_action_disagrees(np.zeros((16, 4)), _chunk(), [1])


@pytest.mark.parametrize("student", [None, np.zeros((7, 4)), np.zeros((8, 3)), np.full((16, 4), np.nan)])
def test_unavailable_student_data_does_not_trigger(student):
    assert not replay_student_action_disagrees(student, _chunk(), [1])


def test_distance_and_request_backstops_unchanged():
    collector, ctx, label = _case()
    ctx.move_dist = 2.0
    assert _step(collector, ctx, label).phase == "rejoin"
    collector, ctx, label = _case()
    ctx.move_dist = 0.03
    for _ in range(15):
        assert _step(collector, ctx, label).phase == "post_error"
    assert _step(collector, ctx, label).phase == "rejoin"


def test_trigger_request_not_counted_and_agreeing_turn_keeps_old_budget():
    collector, ctx, label = _case()
    collector.orchestrator.reset()
    trigger = replace(label, oracle_goal_gps=[2.0, 0.0])
    assert _step(collector, ctx, trigger).phase == "post_error"
    assert collector.orchestrator._stagnant == 0
    label = replace(label, teacher_actions_discrete=[2])
    for _ in range(9):
        assert _step(collector, ctx, label).phase == "post_error"
    assert _step(collector, ctx, label).phase == "rejoin"


@pytest.mark.parametrize("source", ["evtbench_pose_replay", "dynamic_tracking_runtime_teacher"])
def test_evtbench_keeps_bypassing_phase_machine(source):
    collector, ctx, label = _case()
    label = replace(label, label_source=source)
    for _ in range(16):
        outcome = _step(collector, ctx, label)
        assert outcome.phase is None
        assert outcome.label is label
    assert collector.orchestrator._requests == 0
