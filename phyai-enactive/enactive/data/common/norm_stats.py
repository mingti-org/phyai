"""Normalization-statistics helpers shared by dataset composition layers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F

from enactive.data.common.result import VLADataBuildResult


def align_step_stats_to_horizon(values: Any, action_horizon: int | None) -> Any:
    """Resample per-step stats to the configured action horizon."""
    if action_horizon is None:
        return values
    horizon = int(action_horizon)
    if horizon <= 0:
        return values

    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[0] == horizon:
        return values

    tensor_t = tensor.transpose(0, 1).unsqueeze(0)
    aligned = F.interpolate(tensor_t, size=horizon, mode="linear", align_corners=True)
    return aligned.squeeze(0).transpose(0, 1).tolist()


def align_norm_stats_to_action_horizon(norm_stats: dict | None, action_horizon: int | None) -> dict | None:
    """Return norm stats whose trajectory stats match the runtime action horizon."""
    if norm_stats is None:
        return None

    aligned = deepcopy(norm_stats)
    traj_stats = aligned.get("traj")
    if isinstance(traj_stats, dict):
        for key in ("min", "max", "q01", "q99", "mean", "std"):
            if key in traj_stats and traj_stats[key] is not None:
                traj_stats[key] = align_step_stats_to_horizon(traj_stats[key], action_horizon)
    return aligned


def _coerce_stat_tensors(values: list[Any], *, field: str, key: str) -> list[torch.Tensor]:
    tensors = [torch.as_tensor(value, dtype=torch.float32) for value in values]

    if field == "state" and all(tensor.ndim == 1 for tensor in tensors):
        if any(tensor.numel() < 4 for tensor in tensors):
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise ValueError(
                f"Cannot merge dataset norm_stats {field}.{key}: "
                f"all state stats need at least 4 dims, got {shapes}"
            )
        return [tensor[:4] for tensor in tensors]

    target = max(tensors, key=lambda tensor: (tensor.ndim, tensor.numel())).shape
    target_numel = 1
    for size in target:
        target_numel *= int(size)

    coerced = []
    for tensor in tensors:
        if tensor.shape == target:
            coerced.append(tensor)
        elif tensor.ndim == 1 and len(target) == 2 and tensor.shape[0] == target[1]:
            coerced.append(tensor.unsqueeze(0).expand(target))
        elif tensor.numel() == target_numel:
            coerced.append(tensor.reshape(target))
        else:
            raise ValueError(
                f"Cannot merge dataset norm_stats {field}.{key}: "
                f"shape {tuple(tensor.shape)} does not match target {tuple(target)}"
            )
    return coerced


def _stat_value(block: dict, key: str):
    value = block.get(key)
    if value is not None:
        return value
    if key == "q01":
        return block.get("min")
    if key == "q99":
        return block.get("max")
    return None


def merge_statistic_blocks(blocks: list[dict], *, field: str) -> dict:
    """Merge compatible stat envelopes across every contributing source."""

    field_stats = {}
    for key in ("min", "max", "q01", "q99"):
        values = [_stat_value(block, key) for block in blocks]
        values = [value for value in values if value is not None]
        if not values:
            continue
        tensors = _coerce_stat_tensors(values, field=field, key=key)
        stacked = torch.stack(tensors)
        field_stats[key] = (
            stacked.amin(dim=0).tolist()
            if key in ("min", "q01")
            else stacked.amax(dim=0).tolist()
        )
    return field_stats


def merge_component_norm_stats(
    results: list[VLADataBuildResult],
    action_horizon: int,
) -> dict | None:
    """Merge compatible physical/canonical stats from composed data builders."""

    stats_list = [result.norm_stats for result in results if isinstance(result.norm_stats, dict)]
    if not stats_list:
        return None

    navigation = [s for s in stats_list if s.get("schema") == "navigation_normalization_v1"]
    if navigation:
        if any(s != navigation[0] for s in stats_list):
            raise ValueError("Navigation components must consume the same resolved task table")
        return navigation[0]

    merged: dict[str, dict] = {}
    for field in ("action", "state", "traj"):
        blocks = [stats.get(field) for stats in stats_list if isinstance(stats.get(field), dict)]
        if not blocks:
            continue

        field_stats = merge_statistic_blocks(blocks, field=field)

        if field_stats:
            merged[field] = field_stats

    return align_norm_stats_to_action_horizon(merged, action_horizon)


__all__ = [
    "align_norm_stats_to_action_horizon",
    "align_step_stats_to_horizon",
    "merge_component_norm_stats",
    "merge_statistic_blocks",
]
