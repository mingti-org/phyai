"""Encode EVTBench shadow recovery labels as production native commands."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from enactive.core.common.navigation_normalization import denormalize_action, normalize_action
from enactive.data.dagger.evtbench_replay_teacher import evtbench_normalized_controls_to_spatial_target
from enactive.runtime.protocol import (
    CONTINUOUS_ACTION_HORIZON,
    CONTINUOUS_VALID_ACTION_DIM,
    canonical_continuous_response_fields,
    canonical_response_to_trajectory,
    validate_chunk_execute_horizon,
)
from .evtbench import RecoveryEncoder, canonical_trajectory_to_evt_command


def build_recovery_encoder(context: Mapping[str, Any], execute_horizon: int | None) -> RecoveryEncoder:
    """Apply the selected action bounds and the live client's spatial prefix."""

    if context["action_horizon"] != CONTINUOUS_ACTION_HORIZON:
        raise ValueError("EVTBench backward label recovery requires H16")
    consumer = "EVTBench backward label recovery"
    execute = validate_chunk_execute_horizon(execute_horizon, consumer=consumer)
    stats = context["normalization"]["action"]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    if (
        low.shape != high.shape
        or low.shape not in {(CONTINUOUS_VALID_ACTION_DIM,), (CONTINUOUS_ACTION_HORIZON, CONTINUOUS_VALID_ACTION_DIM)}
        or not np.isfinite([low, high]).all()
        or np.any(high < low)
    ):
        raise ValueError("Invalid EVTBench backward label recovery action statistics")
    decel = float(context["decel_zone_m"])

    def encode(payloads: list[dict[str, Any]], control: dict[str, float]) -> list[list[float]]:
        velocities = []
        for payload in payloads:
            label, _ = evtbench_normalized_controls_to_spatial_target(
                payload["actions_normalized"], control=control, decel_zone_m=decel,
            )
            encoded = normalize_action(label.astype(np.float64), low, high, clip=True)
            decoded = denormalize_action(encoded, low, high)
            response = canonical_continuous_response_fields(
                decoded, trajectory_representation="step_delta", execute_horizon=execute, consumer=consumer,
            )
            trajectory = canonical_response_to_trajectory(response, consumer=consumer)
            velocities.append(canonical_trajectory_to_evt_command(trajectory, **control).velocity.tolist())
        return velocities

    return encode
