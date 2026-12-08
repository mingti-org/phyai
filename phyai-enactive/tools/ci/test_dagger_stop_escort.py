"""Wrongful STOP enters escort while ordinary divergence retains student handoff."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector, _default_intervene_flags, _default_loss_weights
from enactive.data.dagger.schema import DaggerConfig, DaggerLabel
from enactive.runtime.inference.navigation.dagger_wire import build_dagger_execution


def _context(*, distance=5.0, wants_stop=True, stagnation_count=0):
    return SimpleNamespace(
        sim_obs=SimpleNamespace(
            episode_id="episode-1",
            scene_id="scene-1",
            raw={"metrics": {
                "distance_to_goal": distance,
                "reference_path_gps": [[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]],
                "goal_gps": [5.0, 0.0],
            }},
        ),
        current_state=np.zeros(4, dtype=np.float32),
        gt_progress_index=0,
        gt_path_error_m=0.5,
        move_dist=0.25,
        wants_stop=wants_stop,
        actions_list=[0] if wants_stop else [1],
        stagnation_count=stagnation_count,
    )


def _motion_label():
    return DaggerLabel(
        teacher_action_chunk=np.tile([0.1, 0.0, 0.0, 0.0], (16, 1)).astype(np.float32),
        execution_action_chunk=None,
        teacher_actions_discrete=[1],
        failure_type="gt_divergence",
        oracle_stop_label=0,
        correction_weight=1.0,
        oracle_goal_gps=[2.0, 0.0],
        oracle_goal_progress_index=1,
        execute_actions_discrete=[],
        loss_weights=np.ones(16, dtype=np.float32),
        label_source="habitat_replay",
    )


def _safe_motion_label():
    return replace(
        _motion_label(), correction_weight=0.0, failure_type="student_agree",
        oracle_goal_gps=None, oracle_goal_progress_index=None, execute_actions_discrete=None,
    )


def _execution(collector, ctx, label):
    outcome = collector._orchestrate(
        ctx, label, collector.config, client_machine_flag=False,
    )
    flags = _default_intervene_flags(outcome.label, collector.config.action_horizon)
    record = collector._execution_record(
        ctx=ctx,
        label=outcome.label,
        outcome=outcome,
        cfg=collector.config,
        student_action=np.zeros((16, 4), dtype=np.float32),
        intervene_flags=flags,
        loss_weights=_default_loss_weights(outcome.label, flags, collector.config.action_horizon),
    )
    directive = build_dagger_execution(record, wants_stop=ctx.wants_stop, reference_length=3)
    return outcome, record, directive


@pytest.mark.parametrize("phase,trigger", [
    ("normal", False),
    ("normal", True),  # This request enters post_error before STOP interception.
    ("post_error", True),
    ("post_error", False),
])
@pytest.mark.parametrize("distance", [1.5, 5.0])
def test_wrongful_stop_escorts_without_student_handoff(phase, trigger, distance):
    collector = DaggerCollector(DaggerConfig(execute_corrections=True))
    collector.orchestrator.phase = phase
    collector._correction_cycle_id = 1 if phase == "post_error" else 0
    label = _motion_label() if trigger else _safe_motion_label()
    outcome, record, directive = _execution(collector, _context(distance=distance), label)
    assert outcome.phase == collector.orchestrator.phase == "escort"
    assert not outcome.suppress_oracle
    assert directive["kind"] == "oracle_rejoin"  # Native planner wire kind, not phase.
    assert record["student_wants_stop"] is True
    assert record["teacher_wants_stop"] is False
    assert record["execute_teacher"] is True
    assert record["post_error_student_steps"] == 0
    assert record["correction_weight"] == 0.0
    assert record["failure_type"] == "orchestrated_escort"
    np.testing.assert_array_equal(record["teacher_action_chunk"], label.teacher_action_chunk)
    np.testing.assert_array_equal(record["loss_weights"], label.loss_weights)
    assert collector._correction_cycle_id == 1
    assert collector.orchestrator._cycles == 0

    ctx = _context(distance=1.5)
    ctx.gt_path_error_m = 0.0
    ctx.move_dist = 2.0  # Passing hold distance must not hand control back.
    for _ in range(3):
        outcome, _, directive = _execution(collector, ctx, _safe_motion_label())
        assert outcome.phase == "escort"
        assert directive["kind"] == "oracle_rejoin"
    assert collector.orchestrator._distance_m == pytest.approx(6.0)
    assert collector._correction_cycle_id == 1

    outcome, record, directive = _execution(collector, _context(distance=0.9), _motion_label())
    assert outcome.phase == "stop_at_final"
    assert directive == {"kind": "teacher_stop"}
    assert record["oracle_stop_label"] == 1
    assert not np.any(record["teacher_action_chunk"])
    assert np.all(record["loss_weights"] == 1)


@pytest.mark.parametrize("finish_escort", [True, False])
def test_post_error_budget_expiry_stop_still_enters_escort(finish_escort):
    collector = DaggerCollector(DaggerConfig(execute_corrections=True, finish_escort=finish_escort))
    collector.orchestrator.phase = "post_error"
    collector._correction_cycle_id = 1
    ctx = _context()
    ctx.move_dist = collector.orchestrator.post_error_distance_m
    outcome, _, directive = _execution(collector, ctx, _motion_label())
    assert outcome.phase == "escort"
    assert directive["kind"] == "oracle_rejoin"
    assert collector._correction_cycle_id == 1


@pytest.mark.parametrize("phase", ["normal", "post_error"])
@pytest.mark.parametrize("distance", [0.5, 1.0, 5.0])
def test_student_and_teacher_stop_agreement_does_not_trigger_rejoin(phase, distance):
    collector = DaggerCollector(DaggerConfig(execute_corrections=True))
    collector.orchestrator.phase = phase
    label = replace(
        _safe_motion_label(),
        teacher_action_chunk=np.zeros((16, 4), dtype=np.float32),
        teacher_actions_discrete=[0],
        oracle_stop_label=1,
        oracle_goal_gps=None,
    )
    outcome, _, directive = _execution(collector, _context(distance=distance), label)
    assert outcome.phase == phase
    assert outcome.label.oracle_stop_label == 1
    assert directive == {"kind": "student_stop"}


@pytest.mark.parametrize("guard", [
    "corrections_off", "no_reference", "no_distance", "inside_radius",
])
def test_post_error_stop_preserves_correction_guards(guard):
    config = DaggerConfig(execute_corrections=guard != "corrections_off")
    collector = DaggerCollector(config)
    collector.orchestrator.phase = "post_error"
    ctx = _context()
    metrics = ctx.sim_obs.raw["metrics"]
    if guard == "no_reference":
        metrics.pop("reference_path_gps")
    elif guard == "no_distance":
        metrics.pop("distance_to_goal")
    elif guard == "inside_radius":
        metrics["distance_to_goal"] = config.stop_at_final_radius_m
    outcome = collector._orchestrate(ctx, _motion_label(), config, client_machine_flag=False)
    assert outcome.phase not in {"rejoin", "escort"}
    assert outcome.emit_goal is None


@pytest.mark.parametrize("finish_escort", [True, False])
def test_divergence_retains_handoff_and_three_cycle_limit(finish_escort):
    collector = DaggerCollector(DaggerConfig(execute_corrections=True, finish_escort=finish_escort))
    for cycle in range(1, 4):
        ctx = _context(wants_stop=False)
        outcome, _, directive = _execution(collector, ctx, _motion_label())
        assert outcome.phase == "post_error"
        assert directive == {"kind": "student_motion"}
        ctx.move_dist = 2.0
        outcome, _, directive = _execution(collector, ctx, _motion_label())
        assert outcome.phase == "rejoin"
        assert directive["kind"] == "oracle_rejoin"
        assert collector.orchestrator._cycles == cycle
        assert collector._correction_cycle_id == cycle
        ctx.gt_path_error_m = 0.1
        ctx.move_dist = 0.25
        outcome, _, _ = _execution(collector, ctx, _safe_motion_label())
        assert outcome.phase == "hold"
        ctx.move_dist = 1.5
        outcome, _, directive = _execution(collector, ctx, _safe_motion_label())
        if cycle == 3 and finish_escort:
            assert outcome.phase == "escort"
            assert directive["kind"] == "oracle_rejoin"
        else:
            assert outcome.phase == "normal"
            assert directive == {"kind": "student_motion"}
        assert collector.orchestrator._cycles == cycle


@pytest.mark.parametrize("handoff_phase", ["hold", "rejoin"])
def test_stop_at_handoff_enters_escort_once(handoff_phase):
    collector = DaggerCollector(DaggerConfig(execute_corrections=True))
    collector.orchestrator.enter_rejoin()
    collector._correction_cycle_id = 1
    ctx = _context()
    if handoff_phase == "hold":
        ctx.gt_path_error_m = 0.1
        _execution(collector, ctx, _safe_motion_label())
        ctx.move_dist = 1.5
    else:
        ctx.move_dist = 20.0  # Existing rejoin distance-budget handoff.
    assert collector.orchestrator.phase == handoff_phase
    outcome, record, directive = _execution(collector, ctx, _safe_motion_label())
    assert outcome.phase == "escort"
    assert directive["kind"] == "oracle_rejoin"
    assert record["teacher_wants_stop"] is False
    assert collector.orchestrator._cycles == 1
    assert collector._correction_cycle_id == 2
    assert collector.orchestrator._distance_m == 0.0


@pytest.mark.parametrize("handoff_phase", ["rejoin", "hold", "escort"])
def test_oracle_budget_expiry_hands_back_despite_a_new_oracle_proposal(handoff_phase):
    config = DaggerConfig(
        execute_corrections=True,
        finish_escort=False,
        orchestration_rejoin_max_distance_m=0.5,
        orchestration_hold_distance_m=0.5,
    )
    collector = DaggerCollector(config)
    ctx = _context(wants_stop=False)
    label = _motion_label()
    if handoff_phase == "escort":
        collector.orchestrator.enter_escort()
        ctx.move_dist = 0.0
        for _ in range(collector.orchestrator.ESCORT_STAGNANT_REQUESTS - 1):
            _, _, directive = _execution(collector, ctx, label)
            assert directive["kind"] == "oracle_rejoin"
    else:
        collector.orchestrator.enter_rejoin()
        if handoff_phase == "hold":
            ctx.gt_path_error_m = 0.1
            _execution(collector, ctx, _safe_motion_label())
            ctx.gt_path_error_m = 0.5
        ctx.move_dist = 0.5
    assert collector.orchestrator.phase == handoff_phase

    outcome, record, directive = _execution(collector, ctx, label)

    assert outcome.phase == collector.orchestrator.phase == "normal"
    assert directive == {"kind": "student_motion"}
    assert "oracle_goal_gps" not in record
    np.testing.assert_array_equal(record["teacher_action_chunk"], label.teacher_action_chunk)
    np.testing.assert_array_equal(record["loss_weights"], label.loss_weights)


@pytest.mark.parametrize("finish_escort", [True, False])
def test_stuck_only_normal_guard_keeps_existing_escort_behavior(finish_escort):
    config = DaggerConfig(execute_corrections=True, finish_escort=finish_escort)
    collector = DaggerCollector(config)
    ctx = _context(wants_stop=False, stagnation_count=config.stuck_escort_steps)
    outcome, _, _ = _execution(collector, ctx, _safe_motion_label())
    assert outcome.phase == ("escort" if finish_escort else "normal")


def test_wrong_stop_escorts_even_when_student_stagnation_is_high():
    config = DaggerConfig(execute_corrections=True)
    collector = DaggerCollector(config)
    ctx = _context(stagnation_count=config.stuck_escort_steps)
    outcome, _, directive = _execution(collector, ctx, _safe_motion_label())
    assert outcome.phase == "escort"
    assert directive["kind"] == "oracle_rejoin"
    assert collector.orchestrator._cycles == 0


def test_post_error_stagnation_without_stop_still_uses_original_drift_budget():
    config = DaggerConfig(execute_corrections=True)
    collector = DaggerCollector(config)
    collector.orchestrator.phase = "post_error"
    ctx = _context(wants_stop=False, stagnation_count=config.stuck_escort_steps)
    outcome, _, directive = _execution(collector, ctx, _motion_label())
    assert outcome.phase == "post_error"
    assert directive == {"kind": "student_motion"}


def test_post_error_unavailable_teacher_still_aborts():
    collector = DaggerCollector(DaggerConfig(execute_corrections=True))
    collector.orchestrator.phase = "post_error"
    label = replace(
        _motion_label(),
        abort_episode=True,
        record_disposition="discard_cycle",
        failure_type="habitat_replay_teacher_unavailable_target_unreachable",
    )
    outcome = collector._orchestrate(_context(), label, collector.config, client_machine_flag=False)
    assert outcome.label is label
    assert outcome.emit_goal is None
    assert collector.orchestrator.phase == "post_error"


def test_disabled_collection_does_not_handle_student_stop():
    collector = DaggerCollector(DaggerConfig(enabled=False, execute_corrections=True))
    assert collector.record(SimpleNamespace()) is None
