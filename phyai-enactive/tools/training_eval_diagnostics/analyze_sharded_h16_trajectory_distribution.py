#!/usr/bin/env python3
"""Analyze sharded trajectory h16 trajectories before training normalization.

The script reuses the sharded trajectory stats/action transform path, so it observes
the same geometry target that enters training just before NormalizeTransform and
AssembleCollatorTransform.  It intentionally skips video decoding.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from enactive.data.vla import (
    derive_data_kind,
    resolve_action_horizon_from_config,
    resolve_trajectory_representation_from_config,
    resolve_valid_action_dim_from_config,
)
from enactive.data.common.canonical import canonical_action_config_from_traj_align
from enactive.data.trajectory.sharded import data_types as _enactive_data_types  # noqa: F401
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.factory import (
    DatasetConfig,
    _per_dataset_transform_metadata,
    _resolve_dataset_type_config,
    load_config as load_enactive_mixture_config,
)
from enactive.data.trajectory.sharded.transforms.base import Transform


DIM_NAMES = ("dx_m", "dy_m", "dz_m", "dyaw_deg")
GROUP_COLORS = {
    "unreal_4cam": "#1f77b4",
    "habitat": "#ff7f0e",
    "continuous": "#2ca02c",
    "point_nav": "#9467bd",
    "other": "#7f7f7f",
}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


def source_group(path: str, dataset_type: str) -> str:
    p = str(path).lower()
    t = str(dataset_type).upper()
    if "unreal_saved_4cam" in p or t == "POINT_NAV_POSE_ONLY":
        return "unreal_4cam"
    if t == "CONTINUOUS_POSE_ONLY":
        return "continuous"
    if t == "HABITAT_POSE_ONLY":
        return "habitat"
    if "point" in p:
        return "point_nav"
    return "other"


def source_family(path: str, dataset_type: str) -> str:
    p = str(path)
    low = p.lower()
    if "unreal_saved_4cam" in low:
        return "DataEngine/unreal_saved_4cam"
    if "goat-bench" in low:
        return "goat-bench"
    if "ovon" in low:
        return "ovon"
    if "vln-ce" in low:
        parts = Path(p).parts
        return "/".join(parts[-2:]) if len(parts) >= 2 else Path(p).name
    if str(dataset_type).upper() == "CONTINUOUS_POSE_ONLY":
        return f"continuous/{Path(p).name}"
    return Path(p).name


def as_dataset_config(entry: dict[str, Any], path: str) -> DatasetConfig:
    from enactive.data.adapters import get_dataset_adapter

    adapter = get_dataset_adapter(entry.get("adapter"))
    return DatasetConfig(
        path=path,
        adapter=adapter.name,
        dataset_type=str(adapter.implementation_key),
        norm_stats_path=entry.get("norm_stats_path"),
        key_action_horizon=(
            int(entry["key_action_horizon"])
            if entry.get("key_action_horizon") is not None
            else None
        ),
        traj_align_length_m=(
            float(entry["traj_align_length_m"])
            if entry.get("traj_align_length_m") is not None
            else None
        ),
        default_instruction=(
            str(entry["default_instruction"])
            if entry.get("default_instruction") is not None
            else None
        ),
    )


def resolve_dataset_path(path: str, *, repo_root: Path, config_path: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    repo_candidate = (repo_root / p).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return (config_path.parent / p).resolve()


def sample_flat_steps(lengths: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    total = int(np.asarray(lengths, dtype=np.int64).sum())
    if total <= 0 or n <= 0:
        return []
    n = min(int(n), total)
    flat = rng.choice(total, size=n, replace=False)
    flat.sort()
    cum = np.cumsum(lengths, dtype=np.int64)
    ep = np.searchsorted(cum, flat, side="right")
    prev = np.concatenate([[0], cum[:-1]])
    step = flat - prev[ep]
    pairs = list(zip(ep.astype(int).tolist(), step.astype(int).tolist()))
    rng.shuffle(pairs)
    return pairs


def set_transform_metadata(transforms: list[Any], metadata: dict[str, Any]) -> None:
    for transform in transforms:
        if isinstance(transform, Transform):
            transform.set_metadata(metadata)


def collect_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    idx = int(payload["idx"])
    entry = payload["entry"]
    abs_path = payload["abs_path"]
    top_metadata = payload["metadata"]
    action_horizon = int(payload["action_horizon"])
    seed = int(payload["seed"])
    samples_per_dataset = int(payload["samples_per_dataset"])

    ds_cfg = as_dataset_config(entry, abs_path)
    group = source_group(entry.get("path", abs_path), ds_cfg.dataset_type)
    family = source_family(entry.get("path", abs_path), ds_cfg.dataset_type)
    out: dict[str, Any] = {
        "idx": idx,
        "path": entry.get("path", abs_path),
        "abs_path": abs_path,
        "dataset_type": ds_cfg.dataset_type,
        "group": group,
        "family": family,
        "weight": 1.0,
        "actions": np.zeros((0, action_horizon, 4), dtype=np.float32),
        "episode_indices": np.zeros((0,), dtype=np.int32),
        "step_indices": np.zeros((0,), dtype=np.int32),
        "episode_lengths": np.zeros((0,), dtype=np.int32),
        "errors": [],
    }

    if not Path(abs_path).exists():
        out["errors"].append(f"missing path: {abs_path}")
        return out

    try:
        loader = LeRobotEpisodeLoader(abs_path)
        lengths = np.asarray(loader.episode_lengths, dtype=np.int64)
        out["num_episodes"] = int(loader.num_episodes)
        out["num_frames"] = int(lengths.sum())
    except Exception as exc:
        out["errors"].append(f"loader failed: {type(exc).__name__}: {exc}")
        return out

    if out["num_frames"] <= 0:
        out["errors"].append("empty dataset")
        return out

    try:
        type_cfg = _resolve_dataset_type_config(ds_cfg, top_metadata)
        item_metadata = _per_dataset_transform_metadata(ds_cfg, top_metadata)
        transforms = copy.deepcopy(type_cfg.stats_transforms)
        set_transform_metadata(transforms, item_metadata)
        extractor = copy.deepcopy(type_cfg.stats_extractor)
    except Exception as exc:
        out["errors"].append(f"type config failed: {type(exc).__name__}: {exc}")
        return out

    rng = np.random.default_rng(seed + idx * 1_000_003)
    pairs = sample_flat_steps(lengths, samples_per_dataset, rng)
    by_ep: dict[int, list[int]] = defaultdict(list)
    for ep_idx, step_idx in pairs:
        by_ep[int(ep_idx)].append(int(step_idx))

    actions: list[np.ndarray] = []
    ep_ids: list[int] = []
    step_ids: list[int] = []
    ep_lens: list[int] = []
    fail_count = 0

    for ep_idx, steps in by_ep.items():
        try:
            ep_data = loader.load_episode(ep_idx)
        except Exception as exc:
            fail_count += len(steps)
            if len(out["errors"]) < 8:
                out["errors"].append(f"episode {ep_idx} load failed: {type(exc).__name__}: {exc}")
            continue
        try:
            for step_idx in steps:
                try:
                    sample = extractor(ep_data, step_idx)
                    for transform in transforms:
                        sample = transform(sample)
                    action = np.asarray(sample["action"], dtype=np.float32)
                    if action.ndim != 2 or action.shape[0] != action_horizon or action.shape[1] < 4:
                        raise ValueError(f"bad action shape {action.shape}")
                    actions.append(action[:, :4].astype(np.float32, copy=False))
                    ep_ids.append(int(ep_data.episode_index))
                    step_ids.append(int(step_idx))
                    ep_lens.append(int(ep_data.length))
                except Exception as exc:
                    fail_count += 1
                    if len(out["errors"]) < 8:
                        out["errors"].append(
                            f"sample ep={ep_idx} step={step_idx} failed: {type(exc).__name__}: {exc}"
                        )
        finally:
            ep_data.close()

    if actions:
        out["actions"] = np.stack(actions, axis=0)
        out["episode_indices"] = np.asarray(ep_ids, dtype=np.int32)
        out["step_indices"] = np.asarray(step_ids, dtype=np.int32)
        out["episode_lengths"] = np.asarray(ep_lens, dtype=np.int32)
    out["sampled"] = int(len(actions))
    out["failed_samples"] = int(fail_count)
    return out


def integrate_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float64)
    n, horizon, _ = actions.shape
    traj = np.zeros((n, horizon + 1, 4), dtype=np.float32)
    for t in range(horizon):
        yaw = np.deg2rad(traj[:, t, 3].astype(np.float64))
        dx = actions[:, t, 0].astype(np.float64)
        dy = actions[:, t, 1].astype(np.float64)
        traj[:, t + 1, 0] = traj[:, t, 0] + dx * np.cos(yaw) - dy * np.sin(yaw)
        traj[:, t + 1, 1] = traj[:, t, 1] + dx * np.sin(yaw) + dy * np.cos(yaw)
        traj[:, t + 1, 2] = traj[:, t, 2] + actions[:, t, 2]
        next_yaw = traj[:, t, 3].astype(np.float64) + actions[:, t, 3].astype(np.float64)
        traj[:, t + 1, 3] = ((next_yaw + 180.0) % 360.0 - 180.0).astype(np.float32)
    return traj


def weighted_quantile(values: np.ndarray, quantiles: list[float] | np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    q = np.asarray(quantiles, dtype=np.float64)
    mask = np.isfinite(v)
    v = v[mask]
    if v.size == 0:
        return np.full(q.shape, np.nan, dtype=np.float64)
    if weights is None:
        return np.quantile(v, q)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)[mask]
    keep = np.isfinite(w) & (w > 0)
    v = v[keep]
    w = w[keep]
    if v.size == 0 or float(w.sum()) <= 0.0:
        return np.full(q.shape, np.nan, dtype=np.float64)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w)
    return np.interp(q * cdf[-1], cdf, v)


def weighted_mean(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    mask = np.isfinite(v)
    if weights is None:
        return float(np.mean(v[mask])) if np.any(mask) else float("nan")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)[mask]
    v = v[mask]
    keep = np.isfinite(w) & (w > 0)
    if not np.any(keep):
        return float("nan")
    return float(np.average(v[keep], weights=w[keep]))


def compute_metrics(actions: np.ndarray) -> dict[str, np.ndarray]:
    xy_step = np.linalg.norm(actions[..., :2], axis=-1)
    traj = integrate_actions(actions)
    endpoint = traj[:, -1, :]
    path_len = xy_step.sum(axis=1)
    displacement = np.linalg.norm(endpoint[:, :2], axis=-1)
    straightness = displacement / np.maximum(path_len, 1e-6)
    abs_yaw_sum = np.abs(actions[..., 3]).sum(axis=1)
    max_abs_yaw = np.abs(actions[..., 3]).max(axis=1)
    lateral_abs_sum = np.abs(actions[..., 1]).sum(axis=1)
    forward_abs_sum = np.abs(actions[..., 0]).sum(axis=1)
    lateral_ratio = lateral_abs_sum / np.maximum(forward_abs_sum + lateral_abs_sum, 1e-6)
    reverse_frac = (actions[..., 0] < -0.01).mean(axis=1)
    static_steps = (xy_step < 0.005) & (np.abs(actions[..., 3]) < 0.5)
    return {
        "path_len_m": path_len.astype(np.float32),
        "endpoint_disp_m": displacement.astype(np.float32),
        "endpoint_x_m": endpoint[:, 0].astype(np.float32),
        "endpoint_y_m": endpoint[:, 1].astype(np.float32),
        "endpoint_z_m": endpoint[:, 2].astype(np.float32),
        "endpoint_yaw_deg": endpoint[:, 3].astype(np.float32),
        "straightness": straightness.astype(np.float32),
        "abs_yaw_sum_deg": abs_yaw_sum.astype(np.float32),
        "max_abs_yaw_deg": max_abs_yaw.astype(np.float32),
        "lateral_ratio": lateral_ratio.astype(np.float32),
        "reverse_frac": reverse_frac.astype(np.float32),
        "static_frac": static_steps.mean(axis=1).astype(np.float32),
        "xy_step_mean_m": xy_step.mean(axis=1).astype(np.float32),
        "xy_step_max_m": xy_step.max(axis=1).astype(np.float32),
    }


def metric_summary(values: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    qs = weighted_quantile(values, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], weights)
    return {
        "mean": weighted_mean(values, weights),
        "q01": float(qs[0]),
        "q05": float(qs[1]),
        "q25": float(qs[2]),
        "q50": float(qs[3]),
        "q75": float(qs[4]),
        "q95": float(qs[5]),
        "q99": float(qs[6]),
    }


def make_row_weights(dataset_indices: np.ndarray, dataset_weights: dict[int, float], dataset_counts: dict[int, int]) -> np.ndarray:
    w = np.zeros(dataset_indices.shape[0], dtype=np.float64)
    for idx, ds_weight in dataset_weights.items():
        count = max(1, int(dataset_counts.get(idx, 0)))
        w[dataset_indices == idx] = float(ds_weight) / count
    total = float(w.sum())
    if total > 0:
        w /= total
    return w


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_mix(group_rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["group"] for r in group_rows]
    weights = np.asarray([r["weight_ratio"] for r in group_rows], dtype=float)
    samples = np.asarray([r["sample_ratio"] for r in group_rows], dtype=float)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - 0.18, weights * 100.0, width=0.36, label="YAML train weight")
    ax.bar(x + 0.18, samples * 100.0, width=0.36, label="collected samples")
    ax.set_ylabel("ratio (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Dataset mix by source group")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "01_dataset_mix_by_group.png", dpi=180)
    plt.close(fig)


def plot_action_hist(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    flat = actions.reshape(-1, actions.shape[-1])
    flat_groups = np.repeat(groups, actions.shape[1])
    flat_w = np.repeat(row_w, actions.shape[1])
    unique_groups = sorted(set(groups.tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for dim, ax in enumerate(axes.ravel()):
        vals = flat[:, dim]
        qlo, qhi = weighted_quantile(vals, [0.002, 0.998], flat_w)
        if not np.isfinite(qlo) or not np.isfinite(qhi) or qlo == qhi:
            qlo, qhi = float(np.nanmin(vals)), float(np.nanmax(vals))
        bins = np.linspace(qlo, qhi, 100)
        for group in unique_groups:
            mask = flat_groups == group
            if not np.any(mask):
                continue
            ax.hist(
                vals[mask],
                bins=bins,
                weights=flat_w[mask],
                density=True,
                histtype="step",
                linewidth=1.6,
                color=GROUP_COLORS.get(group, None),
                label=group,
            )
        ax.set_title(DIM_NAMES[dim])
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Per-step action distribution before NormalizeTransform", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "02_action_dim_hist_by_group.png", dpi=180)
    plt.close(fig)


def plot_step_quantiles(actions: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    horizon = actions.shape[1]
    x = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for dim, ax in enumerate(axes.ravel()):
        q = np.zeros((horizon, 5), dtype=np.float64)
        for t in range(horizon):
            q[t] = weighted_quantile(actions[:, t, dim], [0.01, 0.1, 0.5, 0.9, 0.99], row_w)
        ax.fill_between(x, q[:, 0], q[:, 4], color="#d9d9d9", alpha=0.75, label="q01-q99")
        ax.fill_between(x, q[:, 1], q[:, 3], color="#9ecae1", alpha=0.65, label="q10-q90")
        ax.plot(x, q[:, 2], color="#08519c", linewidth=2.0, label="median")
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_title(DIM_NAMES[dim])
        ax.set_xlabel("horizon step")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Train-weighted per-horizon quantiles", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "03_per_horizon_quantiles_weighted.png", dpi=180)
    plt.close(fig)


def plot_group_step_medians(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    horizon = actions.shape[1]
    x = np.arange(1, horizon + 1)
    unique_groups = sorted(set(groups.tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for dim, ax in enumerate(axes.ravel()):
        for group in unique_groups:
            mask = groups == group
            if not np.any(mask):
                continue
            med = [
                weighted_quantile(actions[mask, t, dim], [0.5], row_w[mask])[0]
                for t in range(horizon)
            ]
            ax.plot(x, med, linewidth=1.8, color=GROUP_COLORS.get(group, None), label=group)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_title(DIM_NAMES[dim])
        ax.set_xlabel("horizon step")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Per-group median action across horizon", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "04_per_group_horizon_medians.png", dpi=180)
    plt.close(fig)


def plot_metric_hist(metrics: dict[str, np.ndarray], groups: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    keys = ["path_len_m", "endpoint_disp_m", "abs_yaw_sum_deg", "straightness"]
    titles = ["16-step path length (m)", "Endpoint displacement (m)", "Sum |yaw| (deg)", "Straightness disp/path"]
    unique_groups = sorted(set(groups.tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for key, title, ax in zip(keys, titles, axes.ravel()):
        vals = metrics[key]
        qlo, qhi = weighted_quantile(vals, [0.002, 0.998], row_w)
        if key == "straightness":
            qlo, qhi = 0.0, 1.05
        bins = np.linspace(float(qlo), float(qhi), 90)
        for group in unique_groups:
            mask = groups == group
            if not np.any(mask):
                continue
            ax.hist(
                vals[mask],
                bins=bins,
                weights=row_w[mask],
                density=True,
                histtype="step",
                linewidth=1.6,
                color=GROUP_COLORS.get(group, None),
                label=group,
            )
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Train-weighted trajectory metric distributions", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "05_trajectory_metric_hist_by_group.png", dpi=180)
    plt.close(fig)


def plot_endpoint_scatter(metrics: dict[str, np.ndarray], groups: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = len(groups)
    take = min(n, 9000)
    probs = row_w / max(float(row_w.sum()), 1e-12)
    idx = rng.choice(n, size=take, replace=False if take < n else True, p=probs)
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    for group in sorted(set(groups.tolist())):
        mask = groups[idx] == group
        if not np.any(mask):
            continue
        ii = idx[mask]
        ax.scatter(
            metrics["endpoint_x_m"][ii],
            metrics["endpoint_y_m"][ii],
            s=6,
            alpha=0.25,
            color=GROUP_COLORS.get(group, None),
            label=group,
            linewidths=0,
        )
    circle = plt.Circle((0.0, 0.0), 1.5, color="black", fill=False, linestyle="--", linewidth=1.0, alpha=0.4)
    ax.add_artist(circle)
    ax.scatter([0], [0], marker="+", color="black", s=60)
    ax.set_xlabel("endpoint x (m)")
    ax.set_ylabel("endpoint y (m)")
    ax.set_title("Integrated h16 endpoint cloud (dashed circle = 1.5m)")
    ax.axis("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(out_dir / "06_endpoint_xy_scatter_weighted.png", dpi=180)
    plt.close(fig)


def plot_trajectory_overlays(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed + 17)
    unique_groups = sorted(set(groups.tolist()))
    fig, axes = plt.subplots(1, len(unique_groups), figsize=(5.0 * len(unique_groups), 4.8), squeeze=False)
    for ax, group in zip(axes.ravel(), unique_groups):
        mask = np.where(groups == group)[0]
        if mask.size == 0:
            continue
        probs = row_w[mask] / max(float(row_w[mask].sum()), 1e-12)
        take = min(mask.size, 160)
        chosen = rng.choice(mask, size=take, replace=False if take < mask.size else True, p=probs)
        traj = integrate_actions(actions[chosen])
        for one in traj:
            ax.plot(one[:, 0], one[:, 1], color=GROUP_COLORS.get(group, "#555555"), alpha=0.12, linewidth=0.8)
        ax.scatter([0], [0], marker="+", color="black", s=45)
        ax.set_title(group)
        ax.axis("equal")
        ax.grid(alpha=0.25)
    fig.suptitle("Random integrated trajectory overlays by group", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "07_trajectory_overlays_by_group.png", dpi=180)
    plt.close(fig)


def plot_static_by_horizon(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    xy_step = np.linalg.norm(actions[..., :2], axis=-1)
    static = (xy_step < 0.005) & (np.abs(actions[..., 3]) < 0.5)
    horizon = actions.shape[1]
    x = np.arange(1, horizon + 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if not np.any(mask):
            continue
        vals = []
        for t in range(horizon):
            vals.append(weighted_mean(static[mask, t].astype(np.float32), row_w[mask]))
        ax.plot(x, np.asarray(vals) * 100.0, marker="o", linewidth=1.8, color=GROUP_COLORS.get(group, None), label=group)
    ax.set_xlabel("horizon step")
    ax.set_ylabel("near-zero steps (%)")
    ax.set_title("Near-zero action rate by horizon")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "08_near_zero_rate_by_horizon.png", dpi=180)
    plt.close(fig)


def plot_estimated_normalized(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path) -> dict[str, Any]:
    flat = actions.reshape(-1, actions.shape[-1])
    flat_groups = np.repeat(groups, actions.shape[1])
    flat_w = np.repeat(row_w, actions.shape[1])
    q01 = np.zeros(4, dtype=np.float64)
    q99 = np.zeros(4, dtype=np.float64)
    for dim in range(4):
        q01[dim], q99[dim] = weighted_quantile(flat[:, dim], [0.01, 0.99], flat_w)
    scale = np.maximum(q99 - q01, 1e-9)
    normed = (flat - q01.reshape(1, 4)) / scale.reshape(1, 4) * 2.0 - 1.0
    unique_groups = sorted(set(groups.tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    coverage: dict[str, Any] = {"q01": q01.tolist(), "q99": q99.tolist(), "by_group": {}}
    for dim, ax in enumerate(axes.ravel()):
        bins = np.linspace(-3.0, 3.0, 120)
        for group in unique_groups:
            mask = flat_groups == group
            if not np.any(mask):
                continue
            out_frac = weighted_mean((np.abs(normed[mask, dim]) > 1.0).astype(np.float32), flat_w[mask])
            coverage["by_group"].setdefault(group, {})[DIM_NAMES[dim]] = {"estimated_outside_q01_q99": out_frac}
            ax.hist(
                normed[mask, dim],
                bins=bins,
                weights=flat_w[mask],
                density=True,
                histtype="step",
                linewidth=1.4,
                color=GROUP_COLORS.get(group, None),
                label=group,
            )
        ax.axvline(-1.0, color="black", linestyle="--", alpha=0.45)
        ax.axvline(1.0, color="black", linestyle="--", alpha=0.45)
        ax.set_title(f"{DIM_NAMES[dim]} normalized with sample weighted q01/q99")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Estimated NormalizeTransform q99 coverage (sample-weighted)", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "09_estimated_normalized_action_coverage.png", dpi=180)
    plt.close(fig)
    return coverage


def plot_dataset_scatter(dataset_rows: list[dict[str, Any]], out_dir: Path) -> None:
    rows = [r for r in dataset_rows if r.get("sampled", 0) > 0]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    for group in sorted({r["group"] for r in rows}):
        part = [r for r in rows if r["group"] == group]
        x = np.asarray([r["weight"] for r in part], dtype=float)
        y = np.asarray([r.get("path_len_m_q50", np.nan) for r in part], dtype=float)
        s = np.asarray([max(10.0, min(160.0, math.sqrt(max(r.get("num_frames", 1), 1)) * 0.6)) for r in part])
        ax.scatter(x, y, s=s, alpha=0.65, color=GROUP_COLORS.get(group, None), label=group, edgecolors="none")
    ax.set_xscale("log")
    ax.axhline(1.5, color="black", linestyle="--", linewidth=1.0, alpha=0.45)
    ax.set_xlabel("YAML dataset weight (log)")
    ax.set_ylabel("dataset median h16 path length (m)")
    ax.set_title("Dataset-level path length vs sampling weight")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "10_dataset_weight_vs_path_length.png", dpi=180)
    plt.close(fig)


def plot_metric_scatter(metrics: dict[str, np.ndarray], groups: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed + 31)
    n = len(groups)
    take = min(n, 10000)
    idx = rng.choice(n, size=take, replace=False if take < n else True, p=row_w / max(row_w.sum(), 1e-12))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for group in sorted(set(groups.tolist())):
        mask = groups[idx] == group
        if not np.any(mask):
            continue
        ii = idx[mask]
        color = GROUP_COLORS.get(group, None)
        axes[0].scatter(metrics["path_len_m"][ii], np.abs(metrics["endpoint_yaw_deg"][ii]), s=6, alpha=0.25, color=color, label=group, linewidths=0)
        axes[1].scatter(metrics["path_len_m"][ii], metrics["lateral_ratio"][ii], s=6, alpha=0.25, color=color, label=group, linewidths=0)
    axes[0].set_xlabel("path length (m)")
    axes[0].set_ylabel("|endpoint yaw| (deg)")
    axes[0].set_title("Path length vs endpoint yaw")
    axes[1].set_xlabel("path length (m)")
    axes[1].set_ylabel("lateral ratio")
    axes[1].set_title("Path length vs lateral motion")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "11_metric_scatter_weighted_samples.png", dpi=180)
    plt.close(fig)


def plot_dxdy_scatter(actions: np.ndarray, groups: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed + 47)
    flat = actions.reshape(-1, actions.shape[-1])
    flat_groups = np.repeat(groups, actions.shape[1])
    flat_w = np.repeat(row_w, actions.shape[1])
    n = flat.shape[0]
    take = min(n, 15000)
    idx = rng.choice(n, size=take, replace=False if take < n else True, p=flat_w / max(flat_w.sum(), 1e-12))
    fig, ax = plt.subplots(figsize=(7.2, 6.8))
    for group in sorted(set(groups.tolist())):
        mask = flat_groups[idx] == group
        if not np.any(mask):
            continue
        ii = idx[mask]
        ax.scatter(flat[ii, 0], flat[ii, 1], s=5, alpha=0.22, color=GROUP_COLORS.get(group, None), label=group, linewidths=0)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("local dx per step (m)")
    ax.set_ylabel("local dy per step (m)")
    ax.set_title("Per-step local XY action cloud")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(out_dir / "12_step_dxdy_cloud.png", dpi=180)
    plt.close(fig)


def compatibility_notes(summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    cfg = summary["config"]
    weighted = summary["weighted_metrics"]
    action_q = summary["weighted_action_quantiles"]

    if cfg["action_horizon"] == 16 and cfg["valid_action_dim"] == 4:
        notes.append("shape_ok: dataset emits h16 x 4 actions; default PI action_dim=32 uses mask/padding, so shape is compatible.")
    else:
        notes.append(
            f"shape_check: action_horizon={cfg['action_horizon']} valid_action_dim={cfg['valid_action_dim']}."
        )
    if cfg["trajectory_representation"] == "step_delta":
        notes.append("representation_ok: step_delta actions match the default PI flow-matching training path.")
    else:
        notes.append("representation_warning: step_delta loss assumptions may not apply to this reference frame.")

    path_q50 = weighted["path_len_m"]["q50"]
    path_q95 = weighted["path_len_m"]["q95"]
    static_mean = weighted["static_frac"]["mean"]
    yaw_q99 = abs(action_q["dyaw_deg"]["q99"])
    z_abs_q99 = max(abs(action_q["dz_m"]["q01"]), abs(action_q["dz_m"]["q99"]))

    if 1.1 <= path_q50 <= 1.55 and path_q95 <= 1.65:
        notes.append("scale_ok: train-weighted path length is concentrated near the 1.5m canonical target.")
    else:
        notes.append(f"scale_watch: path_len q50={path_q50:.3f}m q95={path_q95:.3f}m; check canonical truncation/static tails.")
    if static_mean <= 0.20:
        notes.append(f"static_ok: mean near-zero step fraction is {static_mean:.1%}.")
    else:
        notes.append(f"static_warning: mean near-zero step fraction is {static_mean:.1%}, which can bias the generator toward short moves.")
    if yaw_q99 <= 30.0:
        notes.append(f"yaw_ok: per-step dyaw q99 is {yaw_q99:.2f} deg.")
    else:
        notes.append(f"yaw_watch: per-step dyaw q99 is {yaw_q99:.2f} deg; yaw-heavy samples may dominate loss.")
    if z_abs_q99 <= 0.20:
        notes.append(f"z_ok: |dz| q99 is {z_abs_q99:.3f}m.")
    else:
        notes.append(f"z_watch: |dz| q99 is {z_abs_q99:.3f}m; vertical movement/noise is non-trivial for a navigation policy.")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="scripts/configs/data/enactive__upload_all_pose_canonical_plus_unreal_4cam__h16.yaml",
        help="sharded trajectory YAML to analyze.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/data/analysis/enactive_upload_all_pose_canonical_plus_unreal_4cam_h16_trajdist",
        help="Directory for plots and summary files.",
    )
    parser.add_argument("--samples-per-dataset", type=int, default=512, help="Uniform random samples per dataset entry.")
    parser.add_argument("--workers", type=int, default=8, help="Dataset-level parallel workers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-datasets", type=int, default=0, help="Debug limit; 0 means all datasets.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    out_dir = ensure_dir(Path(args.output_dir).resolve())
    raw_cfg = yaml.safe_load(config_path.read_text()) or {}
    mixture_cfg = load_enactive_mixture_config(raw_cfg)

    action_horizon = resolve_action_horizon_from_config(raw_cfg)
    traj_repr = resolve_trajectory_representation_from_config(raw_cfg)
    valid_action_dim = resolve_valid_action_dim_from_config(raw_cfg)
    metadata: dict[str, Any] = {
        "trajectory_representation": traj_repr,
        "action_horizon": int(action_horizon),
    }
    canonical_cfg = canonical_action_config_from_traj_align(raw_cfg.get("traj_align_length_m"))
    if isinstance(canonical_cfg, dict):
        metadata["canonical_action"] = canonical_cfg

    entries = list(raw_cfg.get("datasets") or [])
    if args.max_datasets > 0:
        entries = entries[: args.max_datasets]
    payloads = []
    for idx, entry in enumerate(entries):
        abs_path = resolve_dataset_path(str(entry["path"]), repo_root=REPO_ROOT, config_path=config_path)
        payloads.append(
            {
                "idx": idx,
                "entry": dict(entry),
                "abs_path": str(abs_path),
                "metadata": dict(metadata),
                "action_horizon": int(action_horizon),
                "seed": int(args.seed),
                "samples_per_dataset": int(args.samples_per_dataset),
            }
        )

    print(
        f"[collect] config={config_path} datasets={len(payloads)} "
        f"horizon={action_horizon} samples_per_dataset={args.samples_per_dataset} workers={args.workers}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for i, payload in enumerate(payloads, start=1):
            result = collect_dataset(payload)
            results.append(result)
            print(f"[collect] {i}/{len(payloads)} {result['group']} sampled={result.get('sampled', 0)} {result['path']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            future_map = {executor.submit(collect_dataset, payload): payload for payload in payloads}
            for done, future in enumerate(as_completed(future_map), start=1):
                result = future.result()
                results.append(result)
                print(
                    f"[collect] {done}/{len(payloads)} {result['group']} "
                    f"sampled={result.get('sampled', 0)} errors={len(result.get('errors') or [])} {result['path']}",
                    flush=True,
                )
    results.sort(key=lambda r: int(r["idx"]))

    dataset_rows: list[dict[str, Any]] = []
    all_actions: list[np.ndarray] = []
    all_dataset_indices: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    all_families: list[np.ndarray] = []
    dataset_weights: dict[int, float] = {}
    dataset_counts: dict[int, int] = {}
    errors: list[dict[str, Any]] = []

    for result in results:
        idx = int(result["idx"])
        actions = np.asarray(result["actions"], dtype=np.float32)
        sampled = int(actions.shape[0])
        dataset_weights[idx] = float(result["weight"])
        dataset_counts[idx] = sampled
        row: dict[str, Any] = {
            "idx": idx,
            "path": result["path"],
            "dataset_type": result["dataset_type"],
            "group": result["group"],
            "family": result["family"],
            "weight": float(result["weight"]),
            "num_episodes": int(result.get("num_episodes", 0) or 0),
            "num_frames": int(result.get("num_frames", 0) or 0),
            "sampled": sampled,
            "failed_samples": int(result.get("failed_samples", 0) or 0),
        }
        if result.get("errors"):
            errors.append({"idx": idx, "path": result["path"], "errors": result["errors"]})
        if sampled:
            metrics_i = compute_metrics(actions)
            for metric_name in ("path_len_m", "endpoint_disp_m", "abs_yaw_sum_deg", "static_frac", "straightness"):
                s = metric_summary(metrics_i[metric_name])
                row[f"{metric_name}_q50"] = s["q50"]
                row[f"{metric_name}_q95"] = s["q95"]
                row[f"{metric_name}_q99"] = s["q99"]
                row[f"{metric_name}_mean"] = s["mean"]
            all_actions.append(actions)
            all_dataset_indices.append(np.full(sampled, idx, dtype=np.int32))
            all_groups.append(np.asarray([result["group"]] * sampled, dtype=object))
            all_families.append(np.asarray([result["family"]] * sampled, dtype=object))
        dataset_rows.append(row)

    if not all_actions:
        raise RuntimeError("No action samples collected.")

    actions = np.concatenate(all_actions, axis=0)
    dataset_indices = np.concatenate(all_dataset_indices, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    families = np.concatenate(all_families, axis=0)
    row_w = make_row_weights(dataset_indices, dataset_weights, dataset_counts)
    sample_w = np.full(actions.shape[0], 1.0 / actions.shape[0], dtype=np.float64)
    metrics = compute_metrics(actions)

    flat_actions = actions.reshape(-1, actions.shape[-1])
    flat_train_w = np.repeat(row_w, actions.shape[1])
    flat_sample_w = np.repeat(sample_w, actions.shape[1])

    weighted_action_quantiles: dict[str, dict[str, float]] = {}
    unweighted_action_quantiles: dict[str, dict[str, float]] = {}
    for dim, name in enumerate(DIM_NAMES):
        weighted_action_quantiles[name] = metric_summary(flat_actions[:, dim], flat_train_w)
        unweighted_action_quantiles[name] = metric_summary(flat_actions[:, dim], flat_sample_w)

    weighted_metrics = {name: metric_summary(value, row_w) for name, value in metrics.items()}
    unweighted_metrics = {name: metric_summary(value, sample_w) for name, value in metrics.items()}

    total_weight = sum(float(r["weight"]) for r in dataset_rows)
    total_sampled = sum(int(r["sampled"]) for r in dataset_rows)
    group_rows: list[dict[str, Any]] = []
    for group in sorted({r["group"] for r in dataset_rows}):
        mask = groups == group
        group_weight = sum(float(r["weight"]) for r in dataset_rows if r["group"] == group)
        group_sampled = sum(int(r["sampled"]) for r in dataset_rows if r["group"] == group)
        row: dict[str, Any] = {
            "group": group,
            "datasets": sum(1 for r in dataset_rows if r["group"] == group),
            "weight": group_weight,
            "weight_ratio": group_weight / total_weight if total_weight else 0.0,
            "sampled": group_sampled,
            "sample_ratio": group_sampled / total_sampled if total_sampled else 0.0,
        }
        if np.any(mask):
            wg = row_w[mask]
            for metric_name in ("path_len_m", "endpoint_disp_m", "abs_yaw_sum_deg", "static_frac", "straightness"):
                s = metric_summary(metrics[metric_name][mask], wg)
                row[f"{metric_name}_q50"] = s["q50"]
                row[f"{metric_name}_q95"] = s["q95"]
                row[f"{metric_name}_q99"] = s["q99"]
                row[f"{metric_name}_mean"] = s["mean"]
        group_rows.append(row)

    estimated_norm_coverage = plot_estimated_normalized(actions, groups, row_w, out_dir) if not args.no_plots else {}

    summary = {
        "config": {
            "path": str(config_path),
            "data_kind": derive_data_kind(raw_cfg.get("datasets") or []),
            "trajectory_representation": traj_repr,
            "action_horizon": int(action_horizon),
            "valid_action_dim": int(valid_action_dim),
            "model_default": {
                "cli_train_model": (
                    "layerwise-qwen3-vl-action-video-vit-gen"
                ),
                "model_config": "scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml",
                "model_action_dim": 32,
            },
            "traj_align_length_m": raw_cfg.get("traj_align_length_m"),
            "canonical_action": metadata.get("canonical_action"),
            "max_steps": raw_cfg.get("max_steps"),
            "shard_size": raw_cfg.get("shard_size"),
            "group_by_length": raw_cfg.get("group_by_length"),
            "understander_sampling": raw_cfg.get("understander_sampling"),
            "mixture_config": {
                "datasets": len(mixture_cfg.datasets),
                "max_steps": mixture_cfg.max_steps,
                "seed": mixture_cfg.seed,
            },
        },
        "collection": {
            "samples_per_dataset": int(args.samples_per_dataset),
            "total_samples": int(actions.shape[0]),
            "workers": int(args.workers),
            "seed": int(args.seed),
            "errors": errors,
        },
        "group_summary": group_rows,
        "weighted_action_quantiles": weighted_action_quantiles,
        "unweighted_action_quantiles": unweighted_action_quantiles,
        "weighted_metrics": weighted_metrics,
        "unweighted_metrics": unweighted_metrics,
        "estimated_sample_weighted_normalization": estimated_norm_coverage,
    }
    summary["compatibility_notes"] = compatibility_notes(summary)

    save_csv(out_dir / "dataset_summary.csv", dataset_rows)
    save_csv(out_dir / "group_summary.csv", group_rows)
    metrics_rows: list[dict[str, Any]] = []
    for i in range(actions.shape[0]):
        row = {
            "sample_idx": i,
            "dataset_idx": int(dataset_indices[i]),
            "group": str(groups[i]),
            "family": str(families[i]),
            "train_weight": float(row_w[i]),
        }
        for key, value in metrics.items():
            row[key] = float(value[i])
        metrics_rows.append(row)
    save_csv(out_dir / "sample_metrics.csv", metrics_rows)
    np.savez_compressed(
        out_dir / "trajectory_samples.npz",
        actions=actions.astype(np.float32),
        dataset_indices=dataset_indices.astype(np.int32),
        groups=groups.astype(str),
        families=families.astype(str),
        train_weights=row_w.astype(np.float64),
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )

    if not args.no_plots:
        plot_mix(group_rows, out_dir)
        plot_action_hist(actions, groups, row_w, out_dir)
        plot_step_quantiles(actions, row_w, out_dir)
        plot_group_step_medians(actions, groups, row_w, out_dir)
        plot_metric_hist(metrics, groups, row_w, out_dir)
        plot_endpoint_scatter(metrics, groups, row_w, out_dir, args.seed)
        plot_trajectory_overlays(actions, groups, row_w, out_dir, args.seed)
        plot_static_by_horizon(actions, groups, row_w, out_dir)
        plot_dataset_scatter(dataset_rows, out_dir)
        plot_metric_scatter(metrics, groups, row_w, out_dir, args.seed)
        plot_dxdy_scatter(actions, groups, row_w, out_dir, args.seed)

    print(f"[done] samples={actions.shape[0]} output={out_dir}", flush=True)
    print("[done] compatibility notes:", flush=True)
    for note in summary["compatibility_notes"]:
        print(f"  - {note}", flush=True)


if __name__ == "__main__":
    main()
