"""Checkpoint-owned state/action normalization for online policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from enactive.core.checkpoint.schema import NORMALIZATION_FILENAME
from enactive.core.common.quantiles import normalize_quantiles, unnormalize_quantiles


def _active_normalization_dim(stats: dict[str, Any], *, name: str) -> int:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    if q01.ndim != 1 or q01.shape != q99.shape or q01.size == 0:
        raise ValueError(f"Policy {name} q01/q99 must be matching non-empty vectors")
    if not np.all(np.isfinite(q01)) or not np.all(np.isfinite(q99)):
        raise ValueError(f"Policy {name} q01/q99 must contain only finite values")
    if np.any(q99 < q01):
        raise ValueError(f"Policy {name} q01/q99 must not contain decreasing dimensions")
    active = q99 > q01
    explicit_valid_dim = stats.get("valid_dim")
    if explicit_valid_dim is not None:
        if not isinstance(explicit_valid_dim, int) or isinstance(explicit_valid_dim, bool):
            raise ValueError(f"Policy {name} valid_dim must be an integer")
        valid_dim = int(explicit_valid_dim)
        if valid_dim <= 0 or valid_dim > int(active.size):
            raise ValueError(
                f"Policy {name} valid_dim must be in [1, {int(active.size)}], got {valid_dim}"
            )
        if not np.any(active[:valid_dim]):
            raise ValueError(f"Policy {name} q01/q99 must contain at least one active dimension")
        if np.any(active[valid_dim:]):
            raise ValueError(
                f"Policy {name} dimensions after valid_dim={valid_dim} must be constant padding"
            )
        return valid_dim
    if not np.any(active):
        raise ValueError(f"Policy {name} q01/q99 must contain at least one active dimension")
    active_dim = int(np.flatnonzero(~active)[0]) if np.any(~active) else int(active.size)
    if not np.all(active[:active_dim]) or np.any(active[active_dim:]):
        raise ValueError(
            f"Policy {name} constant dimensions are only allowed as trailing model-width padding"
        )
    return active_dim


def resolve_policy_normalization_path(
    checkpoint: str | Path,
    manifest: dict[str, Any],
) -> Path:
    root = Path(checkpoint).expanduser().resolve()
    if manifest.get("normalization_file") != NORMALIZATION_FILENAME:
        raise ValueError("Policy checkpoint must declare its checkpoint-local normalization_file")
    path = root / NORMALIZATION_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Policy normalization sidecar not found: {path}")
    return path


def _normalization_entries(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    state = payload.get("state")
    actions = payload.get("action", payload.get("actions"))
    for name, stats in (("state", state), ("action", actions)):
        if not isinstance(stats, dict) or stats.get("q01") is None or stats.get("q99") is None:
            raise ValueError(f"Policy normalization sidecar is missing {name}.q01/q99")
    return {"state": state, "actions": actions}


def load_policy_normalization_stats(path: str | Path) -> dict[str, dict[str, Any]]:
    stats_path = Path(path).expanduser().resolve()
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Policy normalization sidecar must be a mapping: {stats_path}")
    stats = _normalization_entries(payload)
    _active_normalization_dim(stats["state"], name="state")
    _active_normalization_dim(stats["actions"], name="action")
    return stats


def _range_normalization_type(stats: dict[str, Any], *, name: str) -> str:
    value = str(stats.get("normalization_type", "quantile")).strip().lower()
    if value not in {"quantile", "bounds"}:
        raise ValueError(
            f"Policy {name} normalization_type must be 'quantile' or 'bounds', got {value!r}"
        )
    return value


def _normalize_bounds(
    value: np.ndarray,
    stats: dict[str, Any],
    *,
    constant_value: str,
) -> np.ndarray:
    low = np.asarray(stats["q01"], dtype=np.float32)[..., : value.shape[-1]]
    high = np.asarray(stats["q99"], dtype=np.float32)[..., : value.shape[-1]]
    span = high - low
    constant = np.abs(span) < 1e-4 * (np.abs(high) + np.abs(low) + 1e-8)
    scale = np.where(constant, np.float32(1.0), span)
    normalized = (value - low) / scale * 2.0 - 1.0
    if constant_value == "zero":
        normalized = np.where(constant, np.float32(0.0), normalized)
    elif constant_value == "identity":
        normalized = np.where(constant, value, normalized)
    else:
        raise ValueError(f"Unsupported constant bounds policy {constant_value!r}")
    if bool(stats.get("clip", True)):
        normalized = np.clip(normalized, -1.0, 1.0)
    return np.asarray(normalized, dtype=np.float32)


class PolicyNormalizer:
    """Checkpoint-driven range normalization with exact quantile or bounds math."""

    def __init__(self, stats: dict[str, dict[str, Any]]) -> None:
        self._stats = stats
        self._state_dim = _active_normalization_dim(stats["state"], name="state")
        self._action_dim = _active_normalization_dim(stats["actions"], name="action")
        state_method = _range_normalization_type(stats["state"], name="state")
        action_method = _range_normalization_type(stats["actions"], name="action")
        if state_method != action_method:
            raise ValueError(
                "Policy state/action normalization_type must match: "
                f"state={state_method!r} action={action_method!r}"
            )
        self._method = state_method

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PolicyNormalizer":
        return cls(_normalization_entries(payload))

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        manifest: dict[str, Any],
    ) -> "PolicyNormalizer":
        path = resolve_policy_normalization_path(checkpoint, manifest)
        return cls(load_policy_normalization_stats(path))

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def method(self) -> str:
        return self._method

    def normalize_state(self, state: Any) -> np.ndarray:
        value = np.asarray(state, dtype=np.float32).reshape(-1)
        if value.shape[-1] != self._state_dim:
            raise ValueError(
                f"Policy state has {value.shape[-1]} dims, expected {self._state_dim}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError("Policy state must contain only finite values")
        if self.method == "bounds":
            return _normalize_bounds(value, self._stats["state"], constant_value="zero")
        return normalize_quantiles(value, self._stats["state"])

    def normalize_actions(self, actions: Any) -> np.ndarray:
        value = np.asarray(actions, dtype=np.float32)
        if value.ndim != 2 or value.shape[-1] != self.action_dim:
            raise ValueError(
                f"Policy actions must have shape [horizon, {self.action_dim}], got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError("Policy actions must contain only finite values")
        if self.method == "bounds":
            normalized = _normalize_bounds(
                value,
                self._stats["actions"],
                constant_value="identity",
            )
        else:
            normalized = normalize_quantiles(value, self._stats["actions"])
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def denormalize_actions(self, actions: Any) -> np.ndarray:
        value = np.asarray(actions, dtype=np.float32)
        action_dim = self.action_dim
        if value.ndim != 2 or value.shape[-1] < action_dim:
            raise ValueError(
                f"Policy actions must have shape [horizon, >={action_dim}], got {value.shape}"
            )
        value = value[:, :action_dim]
        stats = self._stats["actions"]
        if self.method == "bounds":
            low = np.asarray(stats["q01"], dtype=np.float32)[:action_dim]
            high = np.asarray(stats["q99"], dtype=np.float32)[:action_dim]
            restored = (value + 1.0) * np.float32(0.5) * (high - low) + low
        else:
            restored = unnormalize_quantiles(value, stats)
        with np.errstate(over="ignore"):
            physical = np.ascontiguousarray(restored, dtype=np.float32)
        if not np.all(np.isfinite(physical)):
            raise ValueError("Policy actions must contain only finite values")
        return physical


__all__ = [
    "PolicyNormalizer",
    "load_policy_normalization_stats",
    "resolve_policy_normalization_path",
]
