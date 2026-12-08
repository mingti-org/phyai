"""Task-scoped navigation normalization shared by training and inference.

The checkpoint contains effective four-dimensional bounds, not data-source
histograms. Physical state and action construction belong to their producers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

SCHEMA = "navigation_normalization_v1"
NAVIGATION_TASKS = ("vln", "tracking", "objectnav")


def navigation_task(value: str) -> str:
    if value not in NAVIGATION_TASKS:
        raise ValueError(f"navigation_task must be one of {NAVIGATION_TASKS}, got {value!r}")
    return value


def _vector(value, name: str) -> tuple[float, ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain four finite numbers")
    return tuple(float(x) for x in array)


@dataclass(frozen=True)
class NavigationStats:
    state_min: tuple[float, ...]
    state_max: tuple[float, ...]
    action_q01: tuple[float, ...]
    action_q99: tuple[float, ...]

    @classmethod
    def from_dict(cls, payload: Mapping) -> NavigationStats:
        state, action = payload["state"], payload["action"]
        result = cls(
            _vector(state["min"], "state.min"),
            _vector(state["max"], "state.max"),
            _vector(action["q01"], "action.q01"),
            _vector(action["q99"], "action.q99"),
        )
        for low, high in ((result.state_min, result.state_max), (result.action_q01, result.action_q99)):
            if any(a > b for a, b in zip(low, high)):
                raise ValueError("navigation normalization lower bounds exceed upper bounds")
        return result

    def to_dict(self) -> dict:
        return {
            "state": {"min": list(self.state_min), "max": list(self.state_max)},
            "action": {"q01": list(self.action_q01), "q99": list(self.action_q99)},
        }

    def data_statistics(self) -> dict:
        """Statistics for a single dataset transform, never a checkpoint table."""
        return {
            "state": {"min": list(self.state_min), "max": list(self.state_max)},
            "action": {"min": list(self.action_q01), "max": list(self.action_q99),
                       "q01": list(self.action_q01), "q99": list(self.action_q99)},
        }


@dataclass(frozen=True)
class NavigationNormalization:
    entries: tuple[tuple[str, NavigationStats], ...]

    def __post_init__(self):
        names = [navigation_task(task) for task, _ in self.entries]
        if not names or len(set(names)) != len(names):
            raise ValueError("Navigation normalization needs distinct task entries")
        object.__setattr__(self, "entries", tuple(sorted(self.entries)))

    @classmethod
    def from_dict(cls, payload: Mapping) -> NavigationNormalization:
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"Navigation checkpoint requires schema={SCHEMA!r}")
        tasks = payload.get("tasks")
        if not isinstance(tasks, dict) or not tasks:
            raise ValueError("navigation normalization requires a non-empty tasks table")
        return cls(tuple((navigation_task(task), NavigationStats.from_dict(stats))
                         for task, stats in sorted(tasks.items())))

    @classmethod
    def load(cls, path: str | Path) -> NavigationNormalization:
        with Path(path).open(encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(task for task, _ in self.entries)

    def __getitem__(self, task: str) -> NavigationStats:
        return dict(self.entries)[task]

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "tasks": {task: stats.to_dict() for task, stats in self.entries}}


def stats_from_data_asset(payload: Mapping, task: str) -> NavigationStats:
    """Read explicitly selected dataset statistics; not an old-model importer."""
    navigation_task(task)
    if "schema" in payload:
        return NavigationNormalization.from_dict(payload)[task]
    stats = payload["DRONE"]
    state, action = stats["state"], stats["action"]

    def reduce(value, low: bool):
        array = np.asarray(value, dtype=np.float64)
        if array.ndim == 2:
            if array.shape != (16, 4):
                raise ValueError(f"Navigation source action statistics require H16/4D, got {array.shape}")
            array = array.min(axis=0) if low else array.max(axis=0)
        return array

    return NavigationStats.from_dict({
        "state": {"min": state["min"], "max": state["max"]},
        "action": {"q01": reduce(action["q01"], True), "q99": reduce(action["q99"], False)},
    })


def normalize_state(value, low, high):
    """Encode each non-degenerate state dimension; constant dimensions are zero."""
    import torch
    if isinstance(value, torch.Tensor):
        low = torch.as_tensor(low, device=value.device, dtype=value.dtype)
        high = torch.as_tensor(high, device=value.device, dtype=value.dtype)
        active = high - low > 1e-6
        scale = torch.where(active, high - low, torch.ones_like(low))
        encoded = (2 * (value - low) / scale - 1).clamp(-1, 1)
        return torch.where(active, encoded, torch.zeros_like(encoded))
    value = np.asarray(value)
    low, high = np.asarray(low, dtype=value.dtype), np.asarray(high, dtype=value.dtype)
    active = high - low > 1e-6
    scale = np.where(active, high - low, 1)
    return np.where(active, np.clip(2 * (value - low) / scale - 1, -1, 1), 0)


def normalize_action(value, low, high, *, eps: float = 1e-6, clip: bool = False):
    """Quantile encoding; raw/replay callers retain their existing clip policy."""
    import torch
    if isinstance(value, torch.Tensor):
        low = torch.as_tensor(low, device=value.device, dtype=value.dtype)
        high = torch.as_tensor(high, device=value.device, dtype=value.dtype)
        encoded = 2 * (value - low) / (high - low + eps) - 1
        return encoded.clamp(-1, 1) if clip else encoded
    value = np.asarray(value)
    low, high = np.asarray(low, dtype=value.dtype), np.asarray(high, dtype=value.dtype)
    encoded = 2 * (value - low) / (high - low + eps) - 1
    return np.clip(encoded, -1, 1) if clip else encoded


def denormalize_action(value, low, high):
    import torch
    if isinstance(value, torch.Tensor):
        low = torch.as_tensor(low, device=value.device, dtype=value.dtype)
        high = torch.as_tensor(high, device=value.device, dtype=value.dtype)
    else:
        value = np.asarray(value)
        low, high = np.asarray(low, dtype=value.dtype), np.asarray(high, dtype=value.dtype)
    return (value + 1) / 2 * (high - low) + low


@dataclass(frozen=True)
class NormalizationSelection:
    navigation_task: str
    normalization_task: str
    stats: NavigationStats
    source: str
    source_path: str
    selection: str

    def to_dict(self) -> dict:
        return {"navigation_task": self.navigation_task, "normalization_task": self.normalization_task,
                "source": self.source, "source_path": self.source_path, "selection": self.selection,
                **self.stats.to_dict()}


def select_normalization(
    table: NavigationNormalization, task: str, *, explicit_task: str | None = None,
    source: str = "checkpoint", source_path: str = "",
) -> NormalizationSelection:
    navigation_task(task)
    if explicit_task:
        selected, reason = navigation_task(explicit_task), "explicit_task"
        if selected not in table.tasks:
            raise ValueError(f"Explicit normalization task {selected!r} absent from {table.tasks}")
    elif task in table.tasks:
        selected, reason = task, "task_match"
    elif len(table.tasks) == 1:
        selected, reason = table.tasks[0], "single_task_fallback"
    else:
        raise ValueError(f"No normalization for {task!r}; specify normalization_task from {table.tasks}")
    return NormalizationSelection(task, selected, table[selected], source, source_path, reason)


def normalization_usage(rows, *, count_key="episode_count") -> list[dict]:
    """Aggregate episode provenance without silently dropping distinct settings."""
    usage = {}
    for row in rows:
        payload = row.get("normalization")
        if payload is None:
            continue
        key = json.dumps(payload, sort_keys=True, allow_nan=False)
        if key not in usage:
            usage[key] = {**payload, count_key: 0}
        usage[key][count_key] += 1
    return [usage[key] for key in sorted(usage)]
