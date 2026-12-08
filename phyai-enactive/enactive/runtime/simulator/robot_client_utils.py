"""Shared configuration validation and instruction-polling helpers for real-robot simulator clients."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from enactive.core.common.json_utils import coerce_string_map
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClient


def require_mapping(value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return {str(key): item for key, item in value.items()}


def require_strict_keys(value: Mapping[str, Any], *, field: str, allowed: set[str]) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {unknown}")


def require_string_map(
    value: Any,
    *,
    field: str,
    required_keys: Sequence[str],
) -> dict[str, str]:
    return coerce_string_map(value, field=field, required_keys=required_keys)


def require_string_sequence(value: Any, *, field: str, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a sequence of strings")
    result = tuple(str(item).strip() for item in value)
    if (not allow_empty and not result) or not all(result):
        raise ValueError(f"{field} must contain non-empty strings")
    return result


def require_float_vector(value: Any, *, field: str, length: int) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a sequence of {length} numbers")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a sequence of {length} numbers") from exc
    if len(result) != int(length) or not np.isfinite(np.asarray(result)).all():
        raise ValueError(f"{field} must contain exactly {length} finite numbers")
    return result


def require_bool_vector(value: Any, *, field: str, length: int) -> tuple[bool, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a sequence of {length} booleans")
    if len(value) != int(length) or not all(isinstance(item, bool) for item in value):
        raise ValueError(f"{field} must contain exactly {length} booleans")
    return tuple(value)


def require_positive_float(value: Any, *, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a positive number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a positive number") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{field} must be a positive number")
    return result


def poll_instruction_provider(client: Any) -> None:
    """Poll an optional interactive instruction provider and reset rollout state on revision change."""
    provider = client._instruction_provider
    if provider is None:
        return
    text, revision = provider()
    revision = int(revision)
    if revision == client._instruction_revision:
        return
    normalized = str(text or "").strip()
    if normalized:
        client.instruction = normalized
        client._instruction_revision = revision
        client._reset_rollout_state()


class Ros2RobotSimulatorClient(SimulatorClient):
    """Shared lifecycle, instruction-polling, and diagnostics base for ROS2 robot clients."""

    def _live_episode_id_value(self) -> str:
        return f"{self.name}_live"

    def _live_scene_id(self) -> str:
        return str(self.config.robot_model)

    def episodes(self) -> list[EpisodeSpec]:
        return [
            EpisodeSpec(
                episode_id=self._live_episode_id_value(),
                instruction=self.instruction,
                scene_id=self._live_scene_id(),
                extra={
                    "backend": self.name,
                    "task_type": "realworld_manipulation",
                    "split": "live",
                    "max_act_calls": self.max_act_calls,
                },
            )
        ]

    def _reset_rollout_state(self) -> None:
        self._calls = 0
        self._action_steps = 0
        self._done = False
        self._stop_reason = ""
        self._rtc_feedback_trace = []

    def rtc_feedback_trace(self) -> list[dict[str, Any]]:
        """Return feedback samples captured during synchronous and RTC action execution."""
        return [dict(sample) for sample in self._rtc_feedback_trace]

    def set_instruction_provider(self, getter: Callable[[], tuple[str, int]]) -> None:
        self._instruction_provider = getter

    def _poll_instruction(self) -> None:
        poll_instruction_provider(self)

    def dashboard_initial_instruction(self) -> str:
        return self.instruction

    def is_done(self) -> bool:
        return self._done

    def termination_info(self) -> dict[str, Any]:
        return {
            "reason": self._stop_reason or ("backend_done" if self._done else "running"),
            "motion_enabled": self.motion_enabled,
            "action_steps": self._action_steps,
            "act_calls": self._calls,
        }

    def close(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.close()
