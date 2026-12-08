"""Canonical navigation request/response protocol validation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from enactive.runtime.inference.navigation.stop_gate import StopGateConfig, stop_gate_config_for_scheduler
from enactive.core.common.policy_protocol import navigation_stop_policy
from enactive.runtime.protocol import (
    resolve_client_action_transport,
    validate_segment_replan_capability,
)


@dataclass(frozen=True)
class PreparedSimulatorRequest:
    action_transport: str
    sim_obs: Any
    reported_executed_actions: list[int] | None
    native_step_student: bool


class SimulatorRequestPreparationError(ValueError):
    def __init__(self, message: str, *, action_transport: str) -> None:
        super().__init__(message)
        self.action_transport = action_transport


def _reported_executed_actions(sim_obs) -> list[int] | None:
    if not isinstance(sim_obs.raw, dict) or "executed_actions" not in sim_obs.raw:
        return None
    value = sim_obs.raw.get("executed_actions")
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("observation.executed_actions must be a list of action ids")
    actions = [int(item) for item in value]
    if any(action < 0 for action in actions):
        raise ValueError("observation.executed_actions must contain non-negative action ids")
    return actions


def prepare_simulator_request(
    req_data: dict[str, Any],
    *,
    simulator,
    high_policy_scheduler: str,
) -> PreparedSimulatorRequest:
    """Validate the client protocol and normalize one simulator request."""

    obs = req_data.get("observation", {}) if isinstance(req_data, dict) else {}
    action_transport = simulator.action_transport
    try:
        action_transport = resolve_client_action_transport(
            obs if isinstance(obs, dict) else {},
            default_transport=simulator.action_transport,
            supported_transports=simulator.supported_action_transports,
            required_transport="chunk",
        )
        validate_segment_replan_capability(obs, scheduler=high_policy_scheduler)
        sim_obs = simulator.parse_request(req_data)
        navigation_stop_policy(sim_obs.raw)
        reported_executed_actions = _reported_executed_actions(sim_obs)
        capabilities = sim_obs.raw.get("client_capabilities")
        native_step_student = capabilities.get("native_step_student", False) if isinstance(capabilities, dict) else False
        if not isinstance(native_step_student, bool):
            raise ValueError("client_capabilities.native_step_student must be a boolean")
    except Exception as exc:
        raise SimulatorRequestPreparationError(
            str(exc), action_transport=action_transport
        ) from exc
    return PreparedSimulatorRequest(
        action_transport=action_transport,
        sim_obs=sim_obs,
        reported_executed_actions=reported_executed_actions,
        native_step_student=native_step_student,
    )


def resolve_request_stop_gate(
    sim_obs,
    *,
    base_config: StopGateConfig,
    scheduler: str,
) -> tuple[StopGateConfig, float, str]:
    """Resolve a bounded per-request endpoint threshold and scheduler policy."""

    default = float(base_config.max_endpoint_dist_m)
    raw = sim_obs.raw
    threshold = default
    source = "env_default"
    if "stop_endpoint_threshold_m" in raw:
        value = raw["stop_endpoint_threshold_m"]
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)):
            raise ValueError("observation.stop_endpoint_threshold_m must be a finite number")
        threshold = float(min(1.0, max(0.05, value)))
        source = "observation.stop_endpoint_threshold_m"

    config = base_config
    if abs(threshold - default) >= 1e-9:
        config = replace(base_config, max_endpoint_dist_m=threshold)
    config = stop_gate_config_for_scheduler(config, scheduler=scheduler)
    return config, threshold, source
