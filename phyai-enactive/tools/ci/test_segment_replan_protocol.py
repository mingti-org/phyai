"""CI contracts for high-policy segment replanning."""

from __future__ import annotations

from enactive.runtime.inference.navigation.segment_lifecycle import (
    ReplanAckLedger,
    SegmentRuntimeState,
    classify_low_policy_segment_outcome,
    commit_prepared_replan_response,
    resolve_replan_request,
    resolve_segment_schedule,
)
from enactive.runtime.inference.navigation.stop_gate import (
    StopGateConfig,
    stop_gate_config_for_scheduler,
    stop_is_requested,
)
from enactive.runtime.inference.navigation.server_config import _validate_segment_low_policy


def _pending_segment(segment_id: int = 7) -> SegmentRuntimeState:
    state = SegmentRuntimeState()
    state.begin(segment_id, step_id=3)
    state.note_action_response(step_id=3)
    state.mark_outcome(
        status="completed",
        reason="low_policy_stop",
        source="low_policy",
        step_id=4,
    )
    return state


def test_current_pending_token_takes_priority_over_old_cached_motion() -> None:
    ledger = ReplanAckLedger()
    ledger.begin("old-token")
    ledger.prepare("old-token", object(), segment_commit="motion", step_id=2)
    ledger.complete("old-token", {"continuous_action": [[1.0]], "stop": False})
    state = _pending_segment()

    decision = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="old-token",
    )

    assert decision.action == "stale_pending"
    assert decision.cached_response is None


def test_unknown_or_expired_ack_never_becomes_a_normal_action_request() -> None:
    state = SegmentRuntimeState()
    ledger = ReplanAckLedger()

    unknown = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="unknown-token",
    )
    assert unknown.action == "unknown"

    ledger.begin("used-token")
    ledger.prepare("used-token", object())
    ledger.complete("used-token", {"stop": False})
    ledger.retire_response_cache()
    expired = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="used-token",
    )
    assert expired.action == "consumed"


def test_latest_response_cache_expires_when_physical_observation_advances() -> None:
    state = SegmentRuntimeState()
    ledger = ReplanAckLedger()
    ledger.begin("token")
    ledger.prepare("token", object())
    ledger.complete("token", {"stop": False, "high_policy_plan_id": "plan-1"})

    duplicate = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="token",
    )
    assert duplicate.action == "cached"
    assert duplicate.cached_response == {
        "stop": False,
        "high_policy_plan_id": "plan-1",
    }

    ledger.retire_response_cache()
    expired = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="token",
    )
    assert expired.action == "consumed"


def test_inflight_ack_requires_same_observation_and_can_finish_with_new_pending() -> None:
    ledger = ReplanAckLedger()
    ledger.begin("handoff-a")
    active = SegmentRuntimeState(active_segment_id=8)

    retry = resolve_replan_request(
        active,
        ledger,
        ack_event_present=True,
        ack_token="handoff-a",
    )
    missing = resolve_replan_request(
        active,
        ledger,
        ack_event_present=False,
        ack_token=None,
    )
    assert retry.action == "retry_inflight"
    assert missing.action == "require_inflight_ack"

    active.mark_outcome(
        status="completed",
        reason="low_policy_stop",
        source="low_policy",
    )
    control_retry = resolve_replan_request(
        active,
        ledger,
        ack_event_present=True,
        ack_token="handoff-a",
    )
    assert control_retry.action == "retry_inflight_control"


def test_empty_ack_token_is_invalid_and_prepared_plan_survives_retry() -> None:
    state = SegmentRuntimeState()
    ledger = ReplanAckLedger()
    invalid = resolve_replan_request(
        state,
        ledger,
        ack_event_present=True,
        ack_token="",
    )
    assert invalid.action == "invalid_ack"

    plan = object()
    ledger.begin("token")
    ledger.prepare("token", plan, segment_commit="motion", step_id=9)
    prepared = ledger.prepared_for("token")
    assert prepared is not None
    assert prepared.action_plan is plan
    assert prepared.segment_commit == "motion"
    assert prepared.step_id == 9


def test_successful_commit_updates_segment_and_ack_ledger_together() -> None:
    state = SegmentRuntimeState(active_segment_id=12)
    ledger = ReplanAckLedger()
    ledger.begin("token")
    ledger.prepare("token", object(), segment_commit="motion", step_id=6)

    commit_prepared_replan_response(
        state,
        ledger,
        token="token",
        response={"stop": False, "high_policy_plan_id": "segment-12-action-1"},
    )

    assert state.action_calls == 1
    assert state.last_step == 6
    assert ledger.inflight_token == ""
    assert ledger.prepared_response is None
    assert ledger.was_consumed("token")
    assert ledger.cached_response("token") == {
        "stop": False,
        "high_policy_plan_id": "segment-12-action-1",
    }


def test_progress_force_stop_completes_only_the_active_segment() -> None:
    outcome = classify_low_policy_segment_outcome(
        "progress_force_stop",
        True,
        pred_endpoint_dist_m=0.1,
        endpoint_threshold_m=0.25,
    )

    assert outcome == {
        "status": "completed",
        "reason": "low_policy_stop",
        "source": "local_runtime",
    }


def test_obsolete_unstructured_stop_reasons_are_not_terminal_signals() -> None:
    for reason in ("keyword", "stagnation", "small_movement"):
        assert stop_is_requested([1], reason) is False
        assert (
            classify_low_policy_segment_outcome(
                reason,
                True,
                pred_endpoint_dist_m=0.0,
                endpoint_threshold_m=0.25,
            )
            is None
        )


def test_segment_local_physical_stagnation_still_triggers_replan() -> None:
    state = SegmentRuntimeState()
    state.begin(7, step_id=1)
    for step_id in range(1, 4):
        state.note_action_response(step_id=step_id, made_progress=False)

    outcome = resolve_segment_schedule(
        state,
        max_action_calls=20,
        stagnation_action_calls=3,
        step_id=4,
    )

    assert outcome is not None
    assert outcome.status == "stalled"
    assert outcome.reason == "segment_stagnation_limit"
    assert outcome.metadata == {"stagnation_action_calls": 3}


def test_segment_scheduler_disables_episode_level_force_stop() -> None:
    config = StopGateConfig(progress_force_stop=True)

    segment_config = stop_gate_config_for_scheduler(config, scheduler="segment")
    legacy_config = stop_gate_config_for_scheduler(config, scheduler="env_steps")

    assert segment_config.progress_force_stop is False
    assert legacy_config is config


def test_segment_scheduler_rejects_gt_or_teacher_low_policy() -> None:
    for mode in ("gt", "oracle", "gt_oracle", "teacher", "teacher_oracle"):
        try:
            _validate_segment_low_policy("segment", mode)
        except ValueError as exc:
            assert "instruction-following low policy" in str(exc)
        else:
            raise AssertionError(f"segment scheduler unexpectedly accepted {mode!r}")

    _validate_segment_low_policy("env_steps", "gt")
