from __future__ import annotations

from enactive.data.dagger.orchestrator import OracleRejoinOrchestrator


def _orchestrator(*, hold_distance_m: float) -> OracleRejoinOrchestrator:
    return OracleRejoinOrchestrator(
        post_error_distance_m=2.0,
        hold_distance_m=hold_distance_m,
        rejoin_max_distance_m=20.0,
        rejoin_done_error_m=0.35,
        finish_escort=False,
    )


def test_shared_orchestrator_lifecycle_and_zero_hold_semantics() -> None:
    orchestrator = _orchestrator(hold_distance_m=1.5)

    decision = orchestrator.step(
        oracle_triggered=True,
        gt_path_error_m=0.5,
        reference_available=True,
    )
    assert decision.phase == "post_error"
    assert decision.suppress_oracle is True

    decision = orchestrator.step(
        oracle_triggered=False,
        gt_path_error_m=0.5,
        reference_available=True,
        move_dist_m=1.0,
    )
    assert decision.phase == "post_error"
    assert decision.force_teacher_label is True

    decision = orchestrator.step(
        oracle_triggered=False,
        gt_path_error_m=0.5,
        reference_available=True,
        move_dist_m=1.0,
    )
    assert decision.phase == "rejoin"
    assert decision.emit_oracle_goal is True

    decision = orchestrator.step(
        oracle_triggered=False,
        gt_path_error_m=0.2,
        reference_available=True,
        move_dist_m=0.25,
    )
    assert decision.phase == "hold"
    assert decision.emit_oracle_goal is True
    assert decision.zero_correction_weight is True

    decision = orchestrator.step(
        oracle_triggered=False,
        gt_path_error_m=0.1,
        reference_available=True,
        move_dist_m=1.0,
    )
    assert decision.phase == "hold"

    decision = orchestrator.step(
        oracle_triggered=False,
        gt_path_error_m=0.1,
        reference_available=True,
        move_dist_m=0.5,
    )
    assert decision.phase == "normal"

    zero_hold = _orchestrator(hold_distance_m=0.0)
    zero_hold.step(
        oracle_triggered=True,
        gt_path_error_m=0.5,
        reference_available=True,
    )
    zero_hold.step(
        oracle_triggered=False,
        gt_path_error_m=0.5,
        reference_available=True,
        move_dist_m=2.0,
    )
    decision = zero_hold.step(
        oracle_triggered=False,
        gt_path_error_m=0.2,
        reference_available=True,
        move_dist_m=0.25,
    )
    assert decision.phase == "normal"
    assert decision.emit_oracle_goal is False


def test_wall_trigger_enters_rejoin_without_post_error_drift() -> None:
    orchestrator = _orchestrator(hold_distance_m=1.5)

    decision = orchestrator.step(
        oracle_triggered=True,
        immediate_rejoin=True,
        gt_path_error_m=0.5,
        reference_available=True,
    )

    assert decision.phase == "rejoin"
    assert decision.emit_oracle_goal is True
    assert decision.suppress_oracle is False
