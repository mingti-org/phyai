# -*- coding: utf-8 -*-
"""
Dataset normalization statistics: load action/state/traj stats and aggregate for mixture datasets.

Extracted from scripts/entrypoints/train/train_enactive.py to make it reusable across training scripts.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import torch

from enactive.data.trajectory.map.traj_stats import (
    get_or_compute_traj_stats,
)
from enactive.data.trajectory.map.relative_pose_stats import (
    RELPOSE_KEY,
    get_or_compute_relative_pose_stats,
    load_relative_pose_stats,
)
from enactive.data.trajectory.map.schema import DatasetStatisticalValues
from enactive.data.common.norm_stats import align_norm_stats_to_action_horizon

logger = logging.getLogger(__name__)


# ─── build_norm_stats_from_dataset ────────────────────────────────────────────

def _load_action_stats_for_dataset(
    ds, action_key: str = "delta_pose"
) -> tuple[list, list, list, list] | None:
    """Read the statistics installed by this source's resolved transform.

    Dataset construction owns raw metadata and post-transform sidecar loading.
    Re-reading a sidecar here can select another source/horizon's cached recipe.
    """
    stats = ds.metadata.statistics.action.get(action_key)
    if stats is None:
        return None
    return tuple(getattr(stats, key).tolist() for key in ("min", "max", "q01", "q99"))


def _load_state_stats_for_dataset(ds) -> tuple[list[float], list[float]] | None:
    """Read the canonical navigation state statistics prepared by the loader."""
    stats = ds.metadata.statistics.state.get("drone")
    if stats is None:
        return None
    return stats.min.tolist(), stats.max.tolist()


def _get_traj_stats_for_dataset(ds) -> dict | None:
    ds_path = getattr(ds, "dataset_path", None)
    if ds_path is None:
        return None
    return get_or_compute_traj_stats(Path(ds_path))


def build_norm_stats_from_dataset(
    dataset,
    require_state: bool = True,
    action_key: str = "delta_pose",
    action_horizon: int | None = None,
) -> dict | None:
    """Load and aggregate action / state / traj normalization statistics from dataset(s).

    Args:
        dataset: A single dataset or a mixture dataset (with `.datasets` attribute).
        require_state: If True (default), returns None when state stats are missing.
            Set to False for training scripts that don't need state stats (e.g. train_conditioned_generator).

    Returns:
        Dict with keys "action", "traj", and optionally "state", or None on failure.
    """
    if hasattr(dataset, "datasets"):
        action_mins, action_maxs = [], []
        action_q01s, action_q99s = [], []
        state_mins, state_maxs = [], []
        traj_mins, traj_maxs = [], []
        for ds in dataset.datasets:
            action_stats = _load_action_stats_for_dataset(ds, action_key=action_key)
            if action_stats is None:
                return None
            action_mins.append(torch.as_tensor(action_stats[0], dtype=torch.float32))
            action_maxs.append(torch.as_tensor(action_stats[1], dtype=torch.float32))
            if action_stats[2] is not None:
                action_q01s.append(torch.as_tensor(action_stats[2], dtype=torch.float32))
            if action_stats[3] is not None:
                action_q99s.append(torch.as_tensor(action_stats[3], dtype=torch.float32))

            state_stats = _load_state_stats_for_dataset(ds)
            if state_stats is None:
                if require_state:
                    return None
            else:
                state_mins.append(torch.as_tensor(state_stats[0], dtype=torch.float32))
                state_maxs.append(torch.as_tensor(state_stats[1], dtype=torch.float32))

            traj_s = _get_traj_stats_for_dataset(ds)
            if traj_s is None:
                return None
            traj_mins.append(torch.as_tensor(traj_s["min"], dtype=torch.float32))
            traj_maxs.append(torch.as_tensor(traj_s["max"], dtype=torch.float32))

        action_min = torch.stack(action_mins).min(dim=0).values.tolist()
        action_max = torch.stack(action_maxs).max(dim=0).values.tolist()
        action_q01 = torch.stack(action_q01s).min(dim=0).values.tolist() if action_q01s else None
        action_q99 = torch.stack(action_q99s).max(dim=0).values.tolist() if action_q99s else None
        state_min = torch.stack(state_mins).min(dim=0).values.tolist() if state_mins else None
        state_max = torch.stack(state_maxs).max(dim=0).values.tolist() if state_maxs else None
        traj_min = torch.stack(traj_mins).min(dim=0).values.tolist()
        traj_max = torch.stack(traj_maxs).max(dim=0).values.tolist()
    else:
        action_stats = _load_action_stats_for_dataset(dataset, action_key=action_key)
        if action_stats is None:
            return None
        action_min, action_max, action_q01, action_q99 = action_stats

        state_stats = _load_state_stats_for_dataset(dataset)
        if state_stats is None:
            if require_state:
                return None
            state_min, state_max = None, None
        else:
            state_min, state_max = state_stats

        traj_s = _get_traj_stats_for_dataset(dataset)
        if traj_s is None:
            return None
        traj_min, traj_max = traj_s["min"], traj_s["max"]

    action_dict: dict = {"min": action_min, "max": action_max}
    if action_q01 is not None:
        action_dict["q01"] = action_q01
    if action_q99 is not None:
        action_dict["q99"] = action_q99

    result: dict = {
        "action": action_dict,
        "traj": {
            "min": traj_min,
            "max": traj_max,
        },
    }
    if state_min is not None and state_max is not None:
        result["state"] = {"min": state_min, "max": state_max}

    return align_norm_stats_to_action_horizon(result, action_horizon)


# ─── ensure_relpose_stats_for_dataset ─────────────────────────────────────────

def ensure_relpose_stats_for_dataset(
    ds,
    is_main_process: bool = False,
    rank: int = 0,
    world_size: int = 1,
    wait_timeout_sec: int = 1800,
    poll_interval_sec: float = 2.0,
):
    """Compute or load relative-pose statistics and inject into dataset metadata.

    In distributed training, rank 0 computes while other ranks poll for the result.
    """
    if world_size <= 1 or rank == 0:
        relpose_stats = get_or_compute_relative_pose_stats(ds)
    else:
        ds_path = getattr(ds, "dataset_path", None)
        relpose_stats = None
        if ds_path is not None:
            start_t = time.time()
            while (time.time() - start_t) < wait_timeout_sec:
                relpose_stats = load_relative_pose_stats(Path(ds_path))
                if relpose_stats is not None:
                    break
                time.sleep(poll_interval_sec)
        if relpose_stats is None:
            logger.warning(
                f"[relpose_stats][rank{rank}] wait timeout, fallback to local compute: {getattr(ds, 'dataset_path', 'unknown')}"
            )
            relpose_stats = get_or_compute_relative_pose_stats(ds)

    if relpose_stats is None:
        if is_main_process:
            logger.warning(
                f"[relpose_stats] failed to load/compute for dataset: {getattr(ds, 'dataset_path', 'unknown')}"
            )
        return

    try:
        stats_obj = DatasetStatisticalValues.model_validate(
            {
                "max": relpose_stats["max"],
                "min": relpose_stats["min"],
                "mean": relpose_stats["mean"],
                "std": relpose_stats["std"],
                "q01": relpose_stats["q01"],
                "q99": relpose_stats["q99"],
            }
        )
        ds.metadata.statistics.state[RELPOSE_KEY] = stats_obj
        ds.set_transforms_metadata(ds.metadata)
        if is_main_process:
            logger.info(
                f"[relpose_stats] ready for {ds.dataset_path}: num_samples={relpose_stats.get('num_samples', 'unknown')}"
            )
    except Exception as exc:
        if is_main_process:
            logger.warning(f"[relpose_stats] attach failed for {getattr(ds, 'dataset_path', 'unknown')}: {exc}")
