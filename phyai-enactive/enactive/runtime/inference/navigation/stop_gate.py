from __future__ import annotations

from dataclasses import dataclass, replace

from enactive.runtime.inference.navigation.summary_memory import is_completion_summary, progress_stop_permission


@dataclass
class StopGateConfig:
    mode: str = "raw"
    min_step: int = 12
    confirm_steps: int = 2
    max_endpoint_dist_m: float = 0.25
    fallback_action: int = 1
    action_execute_horizon: int = 16
    progress_stop_gate: bool = True
    progress_force_stop: bool = True
    progress_force_max_endpoint_dist_m: float = 0.15
    progress_force_small_movement_steps: int = 1
    progress_force_stagnation_steps: int = 1


def stop_gate_config_for_scheduler(
    config: StopGateConfig,
    *,
    scheduler: str,
) -> StopGateConfig:
    """Disable episode-level forced STOP while a high policy owns completion."""

    if str(scheduler).strip().lower() == "segment" and config.progress_force_stop:
        return replace(config, progress_force_stop=False)
    return config


def stop_is_requested(actions_list, stop_reason: str) -> bool:
    if not actions_list:
        return True
    if list(actions_list) == [0]:
        return True
    return stop_reason in {
        "planner_empty_or_short_trajectory",
        "planner_stop",
        "no_action_pred",
    }


def fallback_non_stop_actions(state, config: StopGateConfig) -> list[int]:
    if getattr(state, "last_non_stop_actions", None):
        fallback = [int(a) for a in state.last_non_stop_actions if int(a) != 0]
        if fallback:
            return fallback[: config.action_execute_horizon]
    return [config.fallback_action]


def apply_stop_gate(
    actions_list: list[int],
    *,
    state,
    config: StopGateConfig,
    stop_reason: str,
    step_id: int | None,
    pred_endpoint_dist_m: float | None,
    summary_used: str,
    summary_active_after_step: str,
    wants_stop: bool | None = None,
) -> tuple[list[int], dict]:
    """Apply an online STOP gate and mutate the provided episode state.

    ``wants_stop`` lets trajectory-primary (continuous) adapters pass the stop
    decision explicitly (derived from the trajectory endpoint), so they never
    have to fabricate a discrete action just to feed this gate. Legacy discrete
    clients leave it None and derive the decision from ``actions_list`` /
    ``stop_reason`` for compatibility."""
    raw_actions = [int(a) for a in (actions_list or [])]
    if wants_stop is None:
        wants_stop = stop_is_requested(raw_actions, stop_reason)
    step_i = -1 if step_id is None else int(step_id)
    progress_permission = progress_stop_permission(summary_active_after_step, summary_used)

    progress_force_stop = (
        config.progress_stop_gate
        and config.progress_force_stop
        and progress_permission is True
        and step_i >= config.min_step
        and pred_endpoint_dist_m is not None
        and pred_endpoint_dist_m <= config.progress_force_max_endpoint_dist_m
        and (
            getattr(state, "consecutive_small_movement_count", 0) >= config.progress_force_small_movement_steps
            or getattr(state, "consecutive_state_stagnation_count", 0) >= config.progress_force_stagnation_steps
        )
    )
    if not wants_stop:
        if progress_force_stop:
            state.consecutive_stop_predictions += 1
            final_actions = [0]
            return final_actions, {
                "stop_mode": config.mode,
                "stop_predicted": True,
                "stop_allowed": True,
                "stop_blocked": False,
                "stop_blocked_reason": "",
                "consecutive_stop_predictions": int(state.consecutive_stop_predictions),
                "planner_raw_actions": raw_actions,
                "planner_final_actions": final_actions,
                "progress_stop_gate": bool(config.progress_stop_gate),
                "progress_stop_permission": progress_permission,
                "progress_force_stop": True,
                "progress_force_reason": (
                    f"progress_allowed_endpoint:{pred_endpoint_dist_m:.3f}"
                    f"<={config.progress_force_max_endpoint_dist_m:.3f}"
                ),
            }
        state.consecutive_stop_predictions = 0
        state.last_stop_blocked_reason = ""
        if raw_actions:
            state.last_non_stop_actions = raw_actions
        return raw_actions, {
            "stop_mode": config.mode,
            "stop_predicted": False,
            "stop_allowed": False,
            "stop_blocked": False,
            "stop_blocked_reason": "",
            "consecutive_stop_predictions": 0,
            "planner_raw_actions": raw_actions,
            "planner_final_actions": raw_actions,
            "progress_stop_gate": bool(config.progress_stop_gate),
            "progress_stop_permission": progress_permission,
            "progress_force_stop": False,
            "progress_force_reason": "",
        }

    state.consecutive_stop_predictions += 1
    block_reasons: list[str] = []

    if config.mode in ("no_early_stop", "guarded") and step_i >= 0 and step_i < config.min_step:
        block_reasons.append(f"step_below_min:{step_i}<{config.min_step}")

    if config.progress_stop_gate and progress_permission is False:
        block_reasons.append("progress_stop_not_allowed")

    if config.mode == "guarded":
        if state.consecutive_stop_predictions < config.confirm_steps:
            block_reasons.append(
                f"confirmation_pending:{state.consecutive_stop_predictions}<{config.confirm_steps}"
            )
        planner_stop = stop_reason in {"planner_empty_or_short_trajectory", "planner_stop"}
        if planner_stop and pred_endpoint_dist_m is not None and pred_endpoint_dist_m > config.max_endpoint_dist_m:
            block_reasons.append(
                f"endpoint_too_far:{pred_endpoint_dist_m:.3f}>{config.max_endpoint_dist_m:.3f}"
            )
        if is_completion_summary(summary_used) or is_completion_summary(summary_active_after_step):
            pass

    progress_blocked = any(reason.startswith("progress_") for reason in block_reasons)
    stop_allowed = not block_reasons or (config.mode == "raw" and not progress_blocked)
    if config.mode == "raw":
        if stop_allowed:
            final_actions = [0]
            block_reason = ""
        else:
            final_actions = fallback_non_stop_actions(state, config)
            block_reason = ",".join(block_reasons)
    elif stop_allowed:
        final_actions = [0]
        block_reason = ""
    else:
        final_actions = fallback_non_stop_actions(state, config)
        block_reason = ",".join(block_reasons)

    state.last_stop_blocked_reason = block_reason
    if final_actions != [0]:
        state.last_non_stop_actions = final_actions

    return final_actions, {
        "stop_mode": config.mode,
        "stop_predicted": True,
        "stop_allowed": bool(final_actions == [0]),
        "stop_blocked": bool(final_actions != [0]),
        "stop_blocked_reason": block_reason,
        "consecutive_stop_predictions": int(state.consecutive_stop_predictions),
        "planner_raw_actions": raw_actions,
        "planner_final_actions": final_actions,
        "progress_stop_gate": bool(config.progress_stop_gate),
        "progress_stop_permission": progress_permission,
        "progress_force_stop": False,
        "progress_force_reason": "",
    }
