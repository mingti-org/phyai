"""High-policy navigation segment lifecycle state."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SegmentOutcome:
    """Terminal executor outcome for one high-policy navigation segment."""

    segment_id: int
    status: str
    reason: str
    source: str
    action_calls: int
    start_step: int | None = None
    end_step: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def terminal(self) -> bool:
        return True

    @property
    def metrics(self) -> dict[str, Any]:
        return self.metadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": int(self.segment_id),
            "status": str(self.status),
            "reason": str(self.reason),
            "source": str(self.source),
            "action_calls": int(self.action_calls),
            "start_step": None if self.start_step is None else int(self.start_step),
            "end_step": None if self.end_step is None else int(self.end_step),
            "terminal": True,
            "metadata": dict(self.metadata),
            "metrics": dict(self.metadata),
        }


@dataclass
class SegmentRuntimeState:
    """Server-owned lifecycle state for the currently executing segment.

    ``action_calls`` counts responses that actually dispatch physical actions.
    HTTP control retries used only to request a new plan must not call
    :meth:`note_action_response`.
    """

    active_segment_id: int | None = None
    action_calls: int = 0
    stagnation_action_calls: int = 0
    start_step: int | None = None
    last_step: int | None = None
    awaiting_progress_observation: bool = False
    pending_outcome: SegmentOutcome | None = None
    awaiting_replan: bool = False
    replan_token: str = ""

    @property
    def active(self) -> bool:
        return self.active_segment_id is not None and not self.awaiting_replan

    def reset(self) -> None:
        self.active_segment_id = None
        self.action_calls = 0
        self.stagnation_action_calls = 0
        self.start_step = None
        self.last_step = None
        self.awaiting_progress_observation = False
        self.pending_outcome = None
        self.awaiting_replan = False
        self.replan_token = ""

    def begin(self, segment_id: int, *, step_id: int | None = None) -> bool:
        """Begin a newly issued segment and clear all prior local counters.

        Re-emitting the same ID is a cached/fallback output, not a new segment.
        It must not reset the timeout or consume a completed outcome.
        """

        normalized_segment_id = int(segment_id)
        if self.active_segment_id == normalized_segment_id:
            return False
        self.active_segment_id = normalized_segment_id
        self.action_calls = 0
        self.stagnation_action_calls = 0
        self.start_step = None if step_id is None else int(step_id)
        self.last_step = self.start_step
        self.awaiting_progress_observation = False
        self.pending_outcome = None
        self.awaiting_replan = False
        self.replan_token = ""
        return True

    start = begin

    def observe_progress(
        self,
        *,
        made_progress: bool,
        step_id: int | None = None,
    ) -> None:
        """Record motion caused by the previously dispatched physical actions.

        The progress counter is segment-local. Starting a new segment resets it,
        so an already-high episode-level stagnation counter cannot immediately
        terminate the new segment.
        """

        if (
            self.active_segment_id is None
            or self.awaiting_replan
            or not self.awaiting_progress_observation
        ):
            return
        self.awaiting_progress_observation = False
        if made_progress:
            self.stagnation_action_calls = 0
        else:
            self.stagnation_action_calls += 1
        if step_id is not None:
            self.last_step = int(step_id)

    def note_action_response(
        self,
        *,
        step_id: int | None = None,
        made_progress: bool | None = None,
    ) -> None:
        """Count one response that will execute physical actions.

        ``made_progress`` is a compatibility convenience. New callers should
        report observed motion through :meth:`observe_progress` at the start of
        the next request, then call this method only when returning actions.
        """

        if self.active_segment_id is None or self.awaiting_replan:
            return
        self.action_calls += 1
        self.awaiting_progress_observation = True
        if made_progress is not None:
            self.observe_progress(made_progress=made_progress, step_id=step_id)
        elif step_id is not None:
            self.last_step = int(step_id)

    def mark_outcome(
        self,
        *,
        status: str,
        reason: str,
        source: str,
        step_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SegmentOutcome | None:
        """Finalize the active segment once and create a replan token."""

        if self.pending_outcome is not None:
            return self.pending_outcome
        if self.active_segment_id is None:
            return None
        if step_id is not None:
            self.last_step = int(step_id)
        outcome = SegmentOutcome(
            segment_id=int(self.active_segment_id),
            status=str(status),
            reason=str(reason),
            source=str(source),
            action_calls=int(self.action_calls),
            start_step=self.start_step,
            end_step=self.last_step,
            metadata=dict(metadata or {}),
        )
        self.pending_outcome = outcome
        self.awaiting_replan = True
        self.awaiting_progress_observation = False
        self.replan_token = uuid.uuid4().hex
        return outcome

    def accepts_replan_token(self, token: str | None) -> bool:
        return bool(
            self.awaiting_replan
            and self.replan_token
            and str(token or "") == self.replan_token
        )

    def consume_pending_outcome(self, *, token: str | None = None) -> SegmentOutcome | None:
        """Consume a completed outcome after the planner accepts the handoff."""

        if token is not None and not self.accepts_replan_token(token):
            return None
        outcome = self.pending_outcome
        self.pending_outcome = None
        self.awaiting_replan = False
        self.replan_token = ""
        self.active_segment_id = None
        self.awaiting_progress_observation = False
        return outcome

    def debug_dict(self) -> dict[str, Any]:
        return {
            "active_segment_id": self.active_segment_id,
            "active": bool(self.active),
            "action_calls": int(self.action_calls),
            "stagnation_action_calls": int(self.stagnation_action_calls),
            "start_step": self.start_step,
            "last_step": self.last_step,
            "awaiting_progress_observation": bool(self.awaiting_progress_observation),
            "awaiting_replan": bool(self.awaiting_replan),
            "replan_token": self.replan_token,
            "pending_outcome": (
                self.pending_outcome.to_dict() if self.pending_outcome is not None else None
            ),
        }


@dataclass(frozen=True)
class PreparedReplanResponse:
    """Action plan held until its wire response is known to be serializable."""

    action_plan: Any
    segment_commit: str = "none"
    step_id: int | None = None
    policy_state_candidate: Any = None


@dataclass
class ReplanAckLedger:
    """Track one in-flight handoff and the latest safe duplicate response.

    A response cache is valid only until the client advances with a normal
    physical observation or another replan handoff begins. Consumed tokens are
    retained longer so expired duplicates fail closed instead of becoming a
    normal action request.
    """

    max_consumed_tokens: int = 16
    inflight_token: str = ""
    prepared_response: PreparedReplanResponse | None = None
    consumed_tokens: dict[str, None] = field(default_factory=dict)
    response_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def _normalize_token(token: str | None) -> str:
        return str(token or "").strip()

    def reset(self) -> None:
        self.inflight_token = ""
        self.prepared_response = None
        self.consumed_tokens = {}
        self.response_cache = {}

    def begin(self, token: str) -> None:
        normalized = self._normalize_token(token)
        if not normalized:
            raise ValueError("replan transition requires a non-empty ACK token")
        if self.inflight_token and self.inflight_token != normalized:
            raise ValueError(
                "cannot begin a new replan transition while another ACK is in flight"
            )
        self.response_cache = {}
        self.inflight_token = normalized
        self.prepared_response = None

    def is_inflight(self, token: str | None) -> bool:
        normalized = self._normalize_token(token)
        return bool(normalized and normalized == self.inflight_token)

    def prepare(
        self,
        token: str,
        action_plan: Any,
        *,
        segment_commit: str = "none",
        step_id: int | None = None,
        policy_state_candidate: Any = None,
    ) -> None:
        normalized = self._normalize_token(token)
        if not self.is_inflight(normalized):
            raise ValueError("cannot prepare a response for a non-inflight replan ACK")
        if segment_commit not in {"none", "motion", "reset"}:
            raise ValueError(f"unsupported segment commit mode: {segment_commit!r}")
        self.prepared_response = PreparedReplanResponse(
            action_plan=action_plan,
            segment_commit=segment_commit,
            step_id=None if step_id is None else int(step_id),
            policy_state_candidate=policy_state_candidate,
        )

    def prepared_for(self, token: str | None) -> PreparedReplanResponse | None:
        if not self.is_inflight(token):
            return None
        return self.prepared_response

    def complete(self, token: str, response: dict[str, Any]) -> None:
        normalized = self._normalize_token(token)
        if not self.is_inflight(normalized):
            raise ValueError("cannot complete a non-inflight replan ACK")
        self.consumed_tokens[normalized] = None
        while len(self.consumed_tokens) > max(1, int(self.max_consumed_tokens)):
            oldest = next(iter(self.consumed_tokens))
            self.consumed_tokens.pop(oldest, None)
        self.response_cache = {normalized: dict(response)}
        self.inflight_token = ""
        self.prepared_response = None

    def cached_response(self, token: str | None) -> dict[str, Any] | None:
        cached = self.response_cache.get(self._normalize_token(token))
        return None if cached is None else dict(cached)

    def was_consumed(self, token: str | None) -> bool:
        return self._normalize_token(token) in self.consumed_tokens

    def retire_response_cache(self) -> None:
        self.response_cache = {}


@dataclass(frozen=True)
class ReplanRequestDecision:
    action: str
    cached_response: dict[str, Any] | None = None


def resolve_replan_request(
    state: SegmentRuntimeState,
    ledger: ReplanAckLedger,
    *,
    ack_event_present: bool,
    ack_token: str | None,
) -> ReplanRequestDecision:
    """Classify a request before it can mutate history or dispatch motion."""

    token = str(ack_token or "").strip()
    if ack_event_present and not token:
        return ReplanRequestDecision("invalid_ack")

    if state.awaiting_replan:
        if ack_event_present and ledger.is_inflight(token):
            return ReplanRequestDecision("retry_inflight_control")
        if not ack_event_present:
            if ledger.inflight_token:
                return ReplanRequestDecision("require_inflight_ack")
            return ReplanRequestDecision("resend_pending")
        if state.accepts_replan_token(token):
            if ledger.inflight_token:
                return ReplanRequestDecision("conflicting_inflight")
            return ReplanRequestDecision("accept_pending")
        return ReplanRequestDecision("stale_pending")

    if ack_event_present:
        if ledger.is_inflight(token):
            return ReplanRequestDecision("retry_inflight")
        cached = ledger.cached_response(token)
        if cached is not None:
            return ReplanRequestDecision("cached", cached_response=cached)
        if ledger.was_consumed(token):
            return ReplanRequestDecision("consumed")
        return ReplanRequestDecision("unknown")

    if ledger.inflight_token:
        return ReplanRequestDecision("require_inflight_ack")
    return ReplanRequestDecision("normal")


def commit_prepared_replan_response(
    state: SegmentRuntimeState,
    ledger: ReplanAckLedger,
    *,
    token: str,
    response: dict[str, Any],
) -> PreparedReplanResponse:
    """Commit segment counters and ACK bookkeeping without an await boundary."""

    prepared = ledger.prepared_for(token)
    if prepared is None:
        raise ValueError("replan response commit requires a prepared action plan")
    if prepared.segment_commit == "motion":
        state.note_action_response(step_id=prepared.step_id)
    elif prepared.segment_commit == "reset":
        state.reset()
    ledger.complete(token, response)
    return prepared


def start_segment(
    state: SegmentRuntimeState,
    segment_id: int,
    *,
    step_id: int | None = None,
) -> bool:
    return state.begin(segment_id, step_id=step_id)


def update_segment_progress(
    state: SegmentRuntimeState,
    *,
    made_progress: bool | None,
    step_id: int | None = None,
) -> None:
    if made_progress is not None:
        state.observe_progress(made_progress=made_progress, step_id=step_id)


def mark_segment_outcome(
    state: SegmentRuntimeState,
    *,
    status: str,
    reason: str,
    source: str,
    step_id: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> SegmentOutcome | None:
    return state.mark_outcome(
        status=status,
        reason=reason,
        source=source,
        step_id=step_id,
        metadata=metadata,
    )


def resolve_segment_schedule(
    state: SegmentRuntimeState,
    *,
    max_action_calls: int,
    stagnation_action_calls: int,
    step_id: int | None = None,
) -> SegmentOutcome | None:
    """Return or create the terminal outcome that should trigger replanning."""

    if state.pending_outcome is not None:
        return state.pending_outcome
    if state.active_segment_id is None:
        return None
    if stagnation_action_calls > 0 and state.stagnation_action_calls >= stagnation_action_calls:
        return state.mark_outcome(
            status="stalled",
            reason="segment_stagnation_limit",
            source="local_runtime",
            step_id=step_id,
            metadata={"stagnation_action_calls": int(state.stagnation_action_calls)},
        )
    if max_action_calls > 0 and state.action_calls >= max_action_calls:
        return state.mark_outcome(
            status="timeout",
            reason="segment_action_call_limit",
            source="local_runtime",
            step_id=step_id,
            metadata={"max_action_calls": int(max_action_calls)},
        )
    return None


def consume_segment_outcome(
    state: SegmentRuntimeState,
    *,
    token: str | None = None,
) -> SegmentOutcome | None:
    return state.consume_pending_outcome(token=token)


def classify_low_policy_segment_outcome(
    stop_reason: str,
    stop_predicted: bool,
    pred_endpoint_dist_m: float | None,
    endpoint_threshold_m: float,
) -> dict[str, str] | None:
    """Classify a low-policy terminal signal without granting episode STOP.

    This helper deliberately separates executor termination from semantic
    success. ``status=completed`` means the local navigator returned; the high
    policy still decides from rollout evidence whether the subgoal was reached.
    """

    if not stop_predicted:
        return None
    reason = str(stop_reason or "").strip().lower()
    if reason in {
        "discrete_head",
        "planner_stop",
        "trajectory_endpoint_reached",
    }:
        return {
            "status": "completed",
            "reason": "low_policy_stop",
            "source": "low_policy",
        }
    if reason == "progress_force_stop":
        return {
            "status": "completed",
            "reason": "low_policy_stop",
            "source": "local_runtime",
        }
    if reason == "planner_empty_or_short_trajectory":
        endpoint_is_near = (
            pred_endpoint_dist_m is not None
            and float(pred_endpoint_dist_m) <= float(endpoint_threshold_m)
        )
        if endpoint_is_near:
            return {
                "status": "completed",
                "reason": "low_policy_stop",
                "source": "low_policy",
            }
        return {
            "status": "blocked",
            "reason": "invalid_or_short_trajectory",
            "source": "low_policy",
        }
    if reason in {"no_action_pred", "discrete_head_missing"}:
        return {
            "status": "blocked",
            "reason": "low_policy_no_action_prediction",
            "source": "low_policy",
        }
    return None
