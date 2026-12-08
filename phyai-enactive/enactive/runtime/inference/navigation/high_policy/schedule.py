"""High-policy scheduling for the navigation policy runtime."""

from __future__ import annotations

import re
from typing import Any

from enactive.runtime.inference.navigation.history_profiles import resolve_history_profile


def word_count(text: str) -> int:
    return len(re.findall(r"[\w\u4e00-\u9fff]+", text or ""))


def high_policy_schedule_decision(
    *,
    scheduler: str,
    step_id: int | None,
    last_env_step: int | None,
    every_n_env_steps: int,
    act_call_index: int,
    last_act_call: int | None,
    every_n_act_calls: int,
    has_output: bool,
    segment_active: bool = False,
    segment_outcome: Any | None = None,
) -> tuple[bool, dict]:
    env_step_available = step_id is not None
    if scheduler == "segment":
        outcome_status = ""
        if isinstance(segment_outcome, dict):
            outcome_status = str(segment_outcome.get("status") or "")
        elif segment_outcome is not None:
            outcome_status = str(getattr(segment_outcome, "status", "") or "")
        if segment_outcome is not None:
            due = True
            reason = f"segment_{outcome_status or 'completed'}"
        elif segment_active:
            due = False
            reason = "segment_active"
        elif not has_output:
            due = True
            reason = "no_previous_output"
        else:
            due = True
            reason = "no_active_segment"
    elif not has_output:
        due = True
        reason = "no_previous_output"
    elif step_id == 0:
        due = True
        reason = "episode_start"
    elif scheduler == "env_steps" and env_step_available:
        if last_env_step is None:
            due = True
            reason = "no_previous_env_step"
        else:
            due = (int(step_id) - int(last_env_step)) >= every_n_env_steps
            reason = "env_step_interval" if due else "env_step_wait"
    else:
        if last_act_call is None:
            due = True
            reason = "no_previous_act_call"
        else:
            due = (int(act_call_index) - int(last_act_call)) >= every_n_act_calls
            reason = "act_call_interval" if due else "act_call_wait"
    debug = {
        "scheduler": scheduler,
        "step_id": None if step_id is None else int(step_id),
        "last_env_step": None if last_env_step is None else int(last_env_step),
        "env_step_delta": None
        if step_id is None or last_env_step is None
        else int(step_id) - int(last_env_step),
        "every_n_env_steps": int(every_n_env_steps),
        "act_call_index": int(act_call_index),
        "last_act_call": None if last_act_call is None else int(last_act_call),
        "act_call_delta": None
        if last_act_call is None
        else int(act_call_index) - int(last_act_call),
        "every_n_act_calls": int(every_n_act_calls),
        "segment_active": bool(segment_active),
        "segment_outcome": (
            segment_outcome.to_dict()
            if hasattr(segment_outcome, "to_dict")
            else segment_outcome
        ),
        "due": bool(due),
        "reason": reason,
    }
    return bool(due), debug


def high_policy_attempt_consumes_schedule(output: Any | None) -> bool:
    if output is None:
        return False
    reason = str(getattr(output, "reason", "") or (getattr(output, "debug", {}) or {}).get("reason", ""))
    return not reason.startswith("waiting_for_quality_recent_frames")


def resolve_high_policy_history_override(
    output: Any | None,
    *,
    catalog: dict[str, dict[str, Any]],
    dense_history: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Resolve a planner profile through the server-owned checkpoint whitelist."""
    if output is None or not bool(getattr(output, "enabled", False)):
        return None, {"enabled": False, "reason": "no_enabled_high_policy_output"}
    requested = str(getattr(output, "history_profile", "") or "").strip()
    if not requested:
        return None, {"enabled": False, "reason": "high_policy_has_no_history_profile"}
    effective, sampling, profile_debug = resolve_history_profile(
        catalog,
        requested,
        dense_history=bool(dense_history),
    )
    return sampling, {
        "enabled": True,
        "mode": str(sampling.get("mode") or ""),
        "reason": "high_policy_profile",
        "selected_config": dict(sampling),
        "history_profile": effective,
        "history_profile_resolution": profile_debug,
    }


def high_policy_requests_stop(output: Any | None) -> bool:
    return bool(
        output is not None
        and getattr(output, "enabled", False)
        and getattr(output, "request_stop", False)
    )
