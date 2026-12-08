#!/usr/bin/env python3
"""Plot the h16 trajectory-window distribution for the current training data.

The script observes the sharded trajectory action label after the same pose/action
stats transforms used by training, but before NormalizeTransform.  It skips all
image decoding and only reads pose/instruction parquet data.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
)
from enactive.data.trajectory.sharded.transforms.base import Transform
from enactive.data.common.discrete_action import (
    discrete_action_forward_threshold_m,
    discrete_action_positive_yaw_action,
    discrete_action_turn_threshold_deg,
    infer_discrete_action_from_pose_pair,
)


ACTION_DIM_NAMES = ("dx_m", "dy_m", "dz_m", "dyaw_deg")
ACTION_CLASS_NAMES = ("stop", "forward", "left", "right")
FAMILY_COLORS = {
    "VLN-CE-r2r": "#1f77b4",
    "VLN-CE-rxr": "#ff7f0e",
    "VLN-CE-scalevln": "#2ca02c",
    "OVON": "#d62728",
    "Unreal": "#9467bd",
    "continuous": "#8c564b",
    "point_nav": "#e377c2",
    "other": "#7f7f7f",
}


def _other_turn_action(positive_yaw_action: int) -> int:
    return 2 if int(positive_yaw_action) == 3 else 3


def _class_from_delta_turn_priority(
    delta: np.ndarray,
    *,
    forward_threshold_m: float,
    turn_threshold_deg: float,
    positive_yaw_action: int,
) -> int:
    """Classify a continuous delta as stop/forward/left/right.

    This is intentionally turn-priority.  The auxiliary discrete head uses raw
    Habitat transitions and move-priority labels; h16 canonical deltas can move
    and rotate in the same small step, so turn-priority is more useful for
    asking whether the continuous target contains an early left/right signal.
    """
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    if arr.shape[0] < 4:
        return -100
    move_m = float(np.linalg.norm(arr[:3]))
    dyaw = float(((arr[3] + 180.0) % 360.0) - 180.0)
    if abs(dyaw) >= float(turn_threshold_deg):
        return int(positive_yaw_action) if dyaw > 0.0 else _other_turn_action(positive_yaw_action)
    if move_m >= float(forward_threshold_m):
        return 1
    return 0


def _window_class_from_sequence(seq: np.ndarray) -> int:
    """Collapse a short action sequence to one class: first turn, else forward, else stop."""
    arr = np.asarray(seq, dtype=np.int16).reshape(-1)
    valid = arr[np.isin(arr, [0, 1, 2, 3])]
    if valid.size == 0:
        return -100
    turns = valid[np.isin(valid, [2, 3])]
    if turns.size:
        return int(turns[0])
    if np.any(valid == 1):
        return 1
    return 0


def classify_continuous_steps_turn_priority(
    actions: np.ndarray,
    *,
    steps: int,
    forward_threshold_m: float,
    turn_threshold_deg: float,
    positive_yaw_action: int,
) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    steps = min(int(steps), actions.shape[1])
    out = np.full((actions.shape[0], steps), -100, dtype=np.int16)
    for i in range(actions.shape[0]):
        for t in range(steps):
            out[i, t] = _class_from_delta_turn_priority(
                actions[i, t],
                forward_threshold_m=forward_threshold_m,
                turn_threshold_deg=turn_threshold_deg,
                positive_yaw_action=positive_yaw_action,
            )
    return out


def summarize_action_classes(classes: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    cls = np.asarray(classes, dtype=np.int16).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != cls.shape[0]:
        raise ValueError(f"weights/classes length mismatch: {w.shape[0]} vs {cls.shape[0]}")
    valid = np.isin(cls, [0, 1, 2, 3]) & np.isfinite(w) & (w > 0)
    total_w = float(w[valid].sum())
    total_n = int(valid.sum())
    out: dict[str, float] = {
        "valid_count": float(total_n),
        "valid_weight": total_w,
    }
    for idx, name in enumerate(ACTION_CLASS_NAMES):
        mask = valid & (cls == idx)
        frac = float(w[mask].sum() / total_w) if total_w > 0.0 else float("nan")
        out[f"{name}_frac"] = frac
        out[f"{name}_count"] = float(mask.sum())
    left = out["left_frac"]
    right = out["right_frac"]
    out["turn_frac"] = left + right
    out["left_right_balance"] = min(left, right) / max(max(left, right), 1e-12)
    return out


def action_summary_row(scope: str, group: str, classes: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    row: dict[str, Any] = {"scope": scope, "group": group}
    row.update(summarize_action_classes(classes, weights))
    return row


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


def _slug(text: str) -> str:
    out = []
    for ch in str(text):
        if ch.isalnum() or ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "data"


def resolve_dataset_path(path: str, *, config_path: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    repo_candidate = (REPO_ROOT / p).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return (config_path.parent / p).resolve()


def source_family(path: str, dataset_type: str) -> str:
    p = str(path).lower()
    if "vln-ce-r2r" in p:
        return "VLN-CE-r2r"
    if "vln-ce-rxr" in p:
        return "VLN-CE-rxr"
    if "vln-ce-scalevln" in p:
        return "VLN-CE-scalevln"
    if "ovon" in p:
        return "OVON"
    if "unreal" in p:
        return "Unreal"
    dtype = str(dataset_type).upper()
    if dtype == "CONTINUOUS_POSE_ONLY":
        return "continuous"
    if dtype == "POINT_NAV_POSE_ONLY":
        return "point_nav"
    return "other"


def as_dataset_config(entry: dict[str, Any], abs_path: str) -> DatasetConfig:
    from enactive.data.adapters import get_dataset_adapter

    adapter = get_dataset_adapter(entry.get("adapter"))
    return DatasetConfig(
        path=abs_path,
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


def set_transform_metadata(transforms: list[Any], metadata: dict[str, Any]) -> None:
    for transform in transforms:
        if isinstance(transform, Transform):
            transform.set_metadata(metadata)


def sample_flat_steps(
    lengths: np.ndarray,
    *,
    count: int,
    rng: np.random.Generator,
    exhaustive: bool,
    stride: int,
) -> list[tuple[int, int]]:
    lengths = np.asarray(lengths, dtype=np.int64)
    stride = max(1, int(stride))
    if exhaustive:
        out: list[tuple[int, int]] = []
        for ep_idx, length in enumerate(lengths.tolist()):
            out.extend((int(ep_idx), int(step)) for step in range(0, int(length), stride))
        return out

    total = int(lengths.sum())
    if total <= 0 or count <= 0:
        return []
    count = min(int(count), total)
    flat = rng.choice(total, size=count, replace=False)
    flat.sort()
    cum = np.cumsum(lengths, dtype=np.int64)
    ep = np.searchsorted(cum, flat, side="right")
    prev = np.concatenate([[0], cum[:-1]])
    step = flat - prev[ep]
    pairs = list(zip(ep.astype(int).tolist(), step.astype(int).tolist()))
    rng.shuffle(pairs)
    return pairs


def collect_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    idx = int(payload["idx"])
    entry = payload["entry"]
    abs_path = str(payload["abs_path"])
    metadata = dict(payload["metadata"])
    horizon = int(payload["action_horizon"])
    valid_dim = int(payload["valid_action_dim"])
    seed = int(payload["seed"])
    samples_per_dataset = int(payload["samples_per_dataset"])
    exhaustive = bool(payload["exhaustive"])
    stride = int(payload["stride"])

    ds_cfg = as_dataset_config(entry, abs_path)
    family = source_family(entry.get("path", abs_path), ds_cfg.dataset_type)
    out: dict[str, Any] = {
        "idx": idx,
        "path": entry.get("path", abs_path),
        "abs_path": abs_path,
        "dataset_type": ds_cfg.dataset_type,
        "family": family,
        "weight": 1.0,
        "actions": np.zeros((0, horizon, min(valid_dim, 4)), dtype=np.float32),
        "raw_first_action_classes": np.zeros((0,), dtype=np.int16),
        "raw_first3_action_classes": np.zeros((0,), dtype=np.int16),
        "episode_indices": np.zeros((0,), dtype=np.int64),
        "step_indices": np.zeros((0,), dtype=np.int64),
        "episode_lengths": np.zeros((0,), dtype=np.int64),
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

    try:
        type_cfg = _resolve_dataset_type_config(ds_cfg, metadata)
        item_metadata = _per_dataset_transform_metadata(ds_cfg, metadata)
        transforms = copy.deepcopy(type_cfg.stats_transforms)
        set_transform_metadata(transforms, item_metadata)
        extractor = copy.deepcopy(type_cfg.stats_extractor)
    except Exception as exc:
        out["errors"].append(f"type config failed: {type(exc).__name__}: {exc}")
        return out

    rng = np.random.default_rng(seed + idx * 1_000_003)
    pairs = sample_flat_steps(
        lengths,
        count=samples_per_dataset,
        rng=rng,
        exhaustive=exhaustive,
        stride=stride,
    )
    by_ep: dict[int, list[int]] = defaultdict(list)
    for ep_idx, step_idx in pairs:
        by_ep[int(ep_idx)].append(int(step_idx))

    actions: list[np.ndarray] = []
    raw_first_action_classes: list[int] = []
    raw_first3_action_classes: list[int] = []
    ep_ids: list[int] = []
    step_ids: list[int] = []
    ep_lens: list[int] = []
    failed = 0

    for ep_idx, steps in by_ep.items():
        try:
            ep_data = loader.load_episode(ep_idx)
        except Exception as exc:
            failed += len(steps)
            if len(out["errors"]) < 10:
                out["errors"].append(f"episode {ep_idx} load failed: {type(exc).__name__}: {exc}")
            continue
        try:
            for step_idx in steps:
                try:
                    sample = extractor(ep_data, step_idx)
                    for transform in transforms:
                        sample = transform(sample)
                    action = np.asarray(sample["action"], dtype=np.float32)
                    if action.ndim != 2 or action.shape[0] != horizon or action.shape[1] < 4:
                        raise ValueError(f"bad action shape {action.shape}")
                    raw_poses = np.asarray(
                        ep_data.frames(
                            "observation.state",
                            list(range(int(step_idx), min(int(step_idx) + 4, int(ep_data.length)))),
                        ),
                        dtype=np.float64,
                    )
                    raw_step_classes: list[int] = []
                    for raw_t in range(max(0, raw_poses.shape[0] - 1)):
                        raw_step_classes.append(
                            infer_discrete_action_from_pose_pair(
                                raw_poses[raw_t],
                                raw_poses[raw_t + 1],
                                forward_threshold_m=discrete_action_forward_threshold_m(),
                                turn_threshold_deg=discrete_action_turn_threshold_deg(),
                                positive_yaw_action=discrete_action_positive_yaw_action(),
                            )
                        )
                    if raw_step_classes:
                        raw_first = int(raw_step_classes[0])
                        raw_first3 = _window_class_from_sequence(np.asarray(raw_step_classes[:3], dtype=np.int16))
                    else:
                        raw_first = -100
                        raw_first3 = -100
                    actions.append(action[:, :4].astype(np.float32, copy=False))
                    raw_first_action_classes.append(raw_first)
                    raw_first3_action_classes.append(raw_first3)
                    ep_ids.append(int(ep_data.episode_index))
                    step_ids.append(int(step_idx))
                    ep_lens.append(int(ep_data.length))
                except Exception as exc:
                    failed += 1
                    if len(out["errors"]) < 10:
                        out["errors"].append(
                            f"sample ep={ep_idx} step={step_idx} failed: {type(exc).__name__}: {exc}"
                        )
        finally:
            ep_data.close()

    if actions:
        out["actions"] = np.stack(actions, axis=0)
        out["raw_first_action_classes"] = np.asarray(raw_first_action_classes, dtype=np.int16)
        out["raw_first3_action_classes"] = np.asarray(raw_first3_action_classes, dtype=np.int16)
        out["episode_indices"] = np.asarray(ep_ids, dtype=np.int64)
        out["step_indices"] = np.asarray(step_ids, dtype=np.int64)
        out["episode_lengths"] = np.asarray(ep_lens, dtype=np.int64)
    out["sampled"] = int(len(actions))
    out["failed_samples"] = int(failed)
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


def signed_turn_peak(actions: np.ndarray, end_step: int | None = None) -> np.ndarray:
    dyaw = np.asarray(actions[..., 3], dtype=np.float32)
    if end_step is not None:
        dyaw = dyaw[:, : int(end_step)]
    idx = np.argmax(np.abs(dyaw), axis=1)
    return dyaw[np.arange(dyaw.shape[0]), idx]


def compute_metrics(actions: np.ndarray) -> dict[str, np.ndarray]:
    xy_step = np.linalg.norm(actions[..., :2], axis=-1)
    traj = integrate_actions(actions)
    endpoint = traj[:, -1, :]
    path_len = xy_step.sum(axis=1)
    displacement = np.linalg.norm(endpoint[:, :2], axis=-1)
    straightness = displacement / np.maximum(path_len, 1e-6)
    abs_yaw_sum = np.abs(actions[..., 3]).sum(axis=1)
    max_abs_yaw = np.abs(actions[..., 3]).max(axis=1)
    max_abs_yaw_first3 = np.abs(actions[:, : min(3, actions.shape[1]), 3]).max(axis=1)
    first_step_abs_yaw = np.abs(actions[:, 0, 3])
    lateral_abs_sum = np.abs(actions[..., 1]).sum(axis=1)
    forward_abs_sum = np.abs(actions[..., 0]).sum(axis=1)
    lateral_ratio = lateral_abs_sum / np.maximum(forward_abs_sum + lateral_abs_sum, 1e-6)
    endpoint_lateral_ratio = np.abs(endpoint[:, 1]) / np.maximum(np.abs(endpoint[:, 0]), 1e-6)
    turn_peak = signed_turn_peak(actions)
    turn_peak_first3 = signed_turn_peak(actions, end_step=min(3, actions.shape[1]))
    static_steps = (xy_step < 0.005) & (np.abs(actions[..., 3]) < 0.5)
    reverse_steps = actions[..., 0] < -0.01
    return {
        "path_len_m": path_len.astype(np.float32),
        "endpoint_disp_m": displacement.astype(np.float32),
        "endpoint_x_m": endpoint[:, 0].astype(np.float32),
        "endpoint_y_m": endpoint[:, 1].astype(np.float32),
        "endpoint_yaw_deg": endpoint[:, 3].astype(np.float32),
        "straightness": straightness.astype(np.float32),
        "abs_yaw_sum_deg": abs_yaw_sum.astype(np.float32),
        "max_abs_yaw_deg": max_abs_yaw.astype(np.float32),
        "max_abs_yaw_first3_deg": max_abs_yaw_first3.astype(np.float32),
        "first_step_abs_yaw_deg": first_step_abs_yaw.astype(np.float32),
        "lateral_ratio": lateral_ratio.astype(np.float32),
        "endpoint_lateral_ratio": endpoint_lateral_ratio.astype(np.float32),
        "turn_peak_signed_deg": turn_peak.astype(np.float32),
        "turn_peak_first3_signed_deg": turn_peak_first3.astype(np.float32),
        "static_frac": static_steps.mean(axis=1).astype(np.float32),
        "reverse_frac": reverse_steps.mean(axis=1).astype(np.float32),
        "xy_step_mean_m": xy_step.mean(axis=1).astype(np.float32),
        "xy_step_max_m": xy_step.max(axis=1).astype(np.float32),
    }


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
    if not np.any(mask):
        return float("nan")
    if weights is None:
        return float(np.mean(v[mask]))
    w = np.asarray(weights, dtype=np.float64).reshape(-1)[mask]
    v = v[mask]
    keep = np.isfinite(w) & (w > 0)
    if not np.any(keep):
        return float("nan")
    return float(np.average(v[keep], weights=w[keep]))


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
    weights = np.zeros(dataset_indices.shape[0], dtype=np.float64)
    for idx, ds_weight in dataset_weights.items():
        count = max(1, int(dataset_counts.get(idx, 0)))
        weights[dataset_indices == idx] = float(ds_weight) / count
    total = float(weights.sum())
    if total > 0:
        weights /= total
    return weights


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def family_order(families: np.ndarray | list[str]) -> list[str]:
    seen = sorted(set(np.asarray(families).astype(str).tolist()))
    preferred = ["VLN-CE-r2r", "VLN-CE-rxr", "VLN-CE-scalevln", "OVON", "Unreal", "continuous", "point_nav", "other"]
    return [x for x in preferred if x in seen] + [x for x in seen if x not in preferred]


def plot_dataset_mix(group_rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["family"] for r in group_rows]
    weights = np.asarray([r["weight_ratio"] for r in group_rows], dtype=float)
    samples = np.asarray([r["sample_ratio"] for r in group_rows], dtype=float)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.18, weights * 100.0, width=0.36, label="YAML train weight")
    ax.bar(x + 0.18, samples * 100.0, width=0.36, label="collected sample ratio")
    ax.set_ylabel("ratio (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Training data mixture by source family")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "01_dataset_mix_by_source_family.png", dpi=180)
    plt.close(fig)


def plot_delta_hist(actions: np.ndarray, families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    flat = actions.reshape(-1, actions.shape[-1])
    flat_family = np.repeat(families, actions.shape[1])
    flat_w = np.repeat(row_w, actions.shape[1])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for dim, ax in enumerate(axes.ravel()):
        values = flat[:, dim]
        qlo, qhi = weighted_quantile(values, [0.002, 0.998], flat_w)
        if not np.isfinite(qlo) or not np.isfinite(qhi) or abs(qhi - qlo) < 1e-12:
            qlo, qhi = float(np.nanmin(values)), float(np.nanmax(values))
        bins = np.linspace(float(qlo), float(qhi), 100)
        for family in family_order(families):
            mask = flat_family == family
            if not np.any(mask):
                continue
            ax.hist(
                values[mask],
                bins=bins,
                weights=flat_w[mask],
                density=True,
                histtype="step",
                linewidth=1.5,
                color=FAMILY_COLORS.get(family),
                label=family,
            )
        ax.set_title(ACTION_DIM_NAMES[dim])
        ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.35)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Per-step delta action distribution before NormalizeTransform", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "02_delta_action_hist_by_source_family.png", dpi=180)
    plt.close(fig)


def plot_delta_step_quantiles(actions: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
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
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        ax.set_title(ACTION_DIM_NAMES[dim])
        ax.set_xlabel("horizon step")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Train-weighted per-horizon delta quantiles", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "03_delta_per_horizon_quantiles.png", dpi=180)
    plt.close(fig)


def plot_cumulative_step_quantiles(traj: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    points = traj[:, 1:, :]
    horizon = points.shape[1]
    labels = ("cum_x_m", "cum_y_m", "cum_z_m", "cum_yaw_deg")
    x = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for dim, ax in enumerate(axes.ravel()):
        q = np.zeros((horizon, 5), dtype=np.float64)
        for t in range(horizon):
            q[t] = weighted_quantile(points[:, t, dim], [0.01, 0.1, 0.5, 0.9, 0.99], row_w)
        ax.fill_between(x, q[:, 0], q[:, 4], color="#f0f0f0", alpha=0.9, label="q01-q99")
        ax.fill_between(x, q[:, 1], q[:, 3], color="#fdae6b", alpha=0.6, label="q10-q90")
        ax.plot(x, q[:, 2], color="#a63603", linewidth=2.0, label="median")
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        ax.set_title(labels[dim])
        ax.set_xlabel("future point index")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Distribution of the 16 cumulative future points", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "04_cumulative_16point_quantiles.png", dpi=180)
    plt.close(fig)


def plot_endpoint_scatter(metrics: dict[str, np.ndarray], families: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = len(families)
    take = min(n, 12000)
    probs = row_w / max(float(row_w.sum()), 1e-12)
    idx = rng.choice(n, size=take, replace=False if take < n else True, p=probs)
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    for family in family_order(families):
        mask = families[idx] == family
        if not np.any(mask):
            continue
        ii = idx[mask]
        ax.scatter(
            metrics["endpoint_x_m"][ii],
            metrics["endpoint_y_m"][ii],
            s=6,
            alpha=0.25,
            color=FAMILY_COLORS.get(family),
            label=family,
            linewidths=0,
        )
    ax.scatter([0], [0], marker="+", color="black", s=60)
    ax.set_xlabel("endpoint x (m)")
    ax.set_ylabel("endpoint y (m)")
    ax.set_title("Integrated h16 endpoint cloud")
    ax.axis("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(out_dir / "05_endpoint_xy_scatter.png", dpi=180)
    plt.close(fig)


def plot_trajectory_overlays(actions: np.ndarray, families: np.ndarray, row_w: np.ndarray, out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed + 17)
    ordered = family_order(families)
    fig, axes = plt.subplots(1, len(ordered), figsize=(4.5 * len(ordered), 4.5), squeeze=False)
    for ax, family in zip(axes.ravel(), ordered):
        mask = np.where(families == family)[0]
        if mask.size == 0:
            continue
        probs = row_w[mask] / max(float(row_w[mask].sum()), 1e-12)
        take = min(mask.size, 180)
        chosen = rng.choice(mask, size=take, replace=False if take < mask.size else True, p=probs)
        traj = integrate_actions(actions[chosen])
        for one in traj:
            ax.plot(one[:, 0], one[:, 1], color=FAMILY_COLORS.get(family), alpha=0.12, linewidth=0.8)
        ax.scatter([0], [0], marker="+", color="black", s=45)
        ax.set_title(family)
        ax.axis("equal")
        ax.grid(alpha=0.25)
    fig.suptitle("Random h16 trajectory overlays by source family", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "06_trajectory_overlays_by_source_family.png", dpi=180)
    plt.close(fig)


def plot_metric_hist(metrics: dict[str, np.ndarray], families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    keys = [
        "path_len_m",
        "endpoint_disp_m",
        "max_abs_yaw_deg",
        "max_abs_yaw_first3_deg",
        "lateral_ratio",
        "straightness",
    ]
    titles = [
        "16-step path length (m)",
        "Endpoint displacement (m)",
        "Max |dyaw| over h16 (deg)",
        "Max |dyaw| over first 3 steps (deg)",
        "Lateral motion ratio",
        "Straightness = displacement/path",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for key, title, ax in zip(keys, titles, axes.ravel()):
        values = metrics[key]
        qlo, qhi = weighted_quantile(values, [0.002, 0.998], row_w)
        if key in {"straightness", "lateral_ratio"}:
            qlo = 0.0
            qhi = min(max(float(qhi), 0.1), 1.5 if key == "lateral_ratio" else 1.05)
        if not np.isfinite(qlo) or not np.isfinite(qhi) or abs(qhi - qlo) < 1e-12:
            qlo, qhi = float(np.nanmin(values)), float(np.nanmax(values))
        bins = np.linspace(float(qlo), float(qhi), 90)
        for family in family_order(families):
            mask = families == family
            if not np.any(mask):
                continue
            ax.hist(
                values[mask],
                bins=bins,
                weights=row_w[mask],
                density=True,
                histtype="step",
                linewidth=1.5,
                color=FAMILY_COLORS.get(family),
                label=family,
            )
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Window-level h16 trajectory metric distributions", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "07_window_metric_histograms.png", dpi=180)
    plt.close(fig)


def plot_turn_bars(metrics: dict[str, np.ndarray], families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    thresholds = [
        ("first_step_|dyaw|>5", metrics["first_step_abs_yaw_deg"] > 5.0),
        ("first3_max|dyaw|>5", metrics["max_abs_yaw_first3_deg"] > 5.0),
        ("first3_max|dyaw|>15", metrics["max_abs_yaw_first3_deg"] > 15.0),
        ("h16_max|dyaw|>5", metrics["max_abs_yaw_deg"] > 5.0),
        ("h16_max|dyaw|>15", metrics["max_abs_yaw_deg"] > 15.0),
        ("h16_max|dyaw|>30", metrics["max_abs_yaw_deg"] > 30.0),
        ("straight_like", (metrics["max_abs_yaw_deg"] <= 5.0) & (metrics["lateral_ratio"] <= 0.05)),
    ]
    ordered = family_order(families)
    labels = [name for name, _ in thresholds]
    x = np.arange(len(labels))
    width = min(0.82 / max(1, len(ordered)), 0.18)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for j, family in enumerate(ordered):
        mask = families == family
        vals = []
        for _, flag in thresholds:
            vals.append(weighted_mean(flag[mask].astype(np.float32), row_w[mask]) * 100.0)
        offset = (j - (len(ordered) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=family, color=FAMILY_COLORS.get(family), alpha=0.85)
    ax.set_ylabel("windows (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Turn richness and straight-like window rates")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "08_turn_richness_bars.png", dpi=180)
    plt.close(fig)


def plot_turn_sign_balance(metrics: dict[str, np.ndarray], families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    ordered = family_order(families)
    labels = ["left_peak>5", "right_peak<-5", "left_first3>5", "right_first3<-5", "endpoint_left>5", "endpoint_right<-5"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(labels))
    width = min(0.82 / max(1, len(ordered)), 0.18)
    for j, family in enumerate(ordered):
        mask = families == family
        vals = [
            metrics["turn_peak_signed_deg"][mask] > 5.0,
            metrics["turn_peak_signed_deg"][mask] < -5.0,
            metrics["turn_peak_first3_signed_deg"][mask] > 5.0,
            metrics["turn_peak_first3_signed_deg"][mask] < -5.0,
            metrics["endpoint_yaw_deg"][mask] > 5.0,
            metrics["endpoint_yaw_deg"][mask] < -5.0,
        ]
        means = [weighted_mean(v.astype(np.float32), row_w[mask]) * 100.0 for v in vals]
        offset = (j - (len(ordered) - 1) / 2.0) * width
        ax.bar(x + offset, means, width=width, label=family, color=FAMILY_COLORS.get(family), alpha=0.85)
    ax.set_ylabel("windows (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Left/right turn sign balance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "09_turn_sign_balance.png", dpi=180)
    plt.close(fig)


def plot_static_reverse_by_horizon(actions: np.ndarray, families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> None:
    xy_step = np.linalg.norm(actions[..., :2], axis=-1)
    static = (xy_step < 0.005) & (np.abs(actions[..., 3]) < 0.5)
    reverse = actions[..., 0] < -0.01
    horizon = actions.shape[1]
    x = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for family in family_order(families):
        mask = families == family
        if not np.any(mask):
            continue
        static_vals = [weighted_mean(static[mask, t].astype(np.float32), row_w[mask]) * 100.0 for t in range(horizon)]
        reverse_vals = [weighted_mean(reverse[mask, t].astype(np.float32), row_w[mask]) * 100.0 for t in range(horizon)]
        axes[0].plot(x, static_vals, marker="o", linewidth=1.6, color=FAMILY_COLORS.get(family), label=family)
        axes[1].plot(x, reverse_vals, marker="o", linewidth=1.6, color=FAMILY_COLORS.get(family), label=family)
    axes[0].set_title("Near-zero action rate by horizon")
    axes[0].set_ylabel("steps (%)")
    axes[1].set_title("Backward dx rate by horizon")
    for ax in axes:
        ax.set_xlabel("horizon step")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "10_static_reverse_by_horizon.png", dpi=180)
    plt.close(fig)


def plot_norm_coverage(actions: np.ndarray, families: np.ndarray, row_w: np.ndarray, out_dir: Path) -> dict[str, Any]:
    flat = actions.reshape(-1, actions.shape[-1])
    flat_family = np.repeat(families, actions.shape[1])
    flat_w = np.repeat(row_w, actions.shape[1])
    q01 = np.zeros(4, dtype=np.float64)
    q99 = np.zeros(4, dtype=np.float64)
    for dim in range(4):
        q01[dim], q99[dim] = weighted_quantile(flat[:, dim], [0.01, 0.99], flat_w)
    scale = np.maximum(q99 - q01, 1e-9)
    normed = (flat - q01.reshape(1, 4)) / scale.reshape(1, 4) * 2.0 - 1.0
    coverage: dict[str, Any] = {"q01": q01.tolist(), "q99": q99.tolist(), "outside_by_family": {}}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for dim, ax in enumerate(axes.ravel()):
        bins = np.linspace(-3.0, 3.0, 120)
        for family in family_order(families):
            mask = flat_family == family
            if not np.any(mask):
                continue
            outside = np.abs(normed[mask, dim]) > 1.0
            coverage["outside_by_family"].setdefault(family, {})[ACTION_DIM_NAMES[dim]] = weighted_mean(
                outside.astype(np.float32),
                flat_w[mask],
            )
            ax.hist(
                normed[mask, dim],
                bins=bins,
                weights=flat_w[mask],
                density=True,
                histtype="step",
                linewidth=1.4,
                color=FAMILY_COLORS.get(family),
                label=family,
            )
        ax.axvline(-1.0, color="black", linestyle="--", alpha=0.45)
        ax.axvline(1.0, color="black", linestyle="--", alpha=0.45)
        ax.set_title(f"{ACTION_DIM_NAMES[dim]} sample q01/q99 normalization")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Estimated q01/q99 NormalizeTransform coverage", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "11_estimated_q99_norm_coverage.png", dpi=180)
    plt.close(fig)
    return coverage


def plot_dataset_metric_table(dataset_rows: list[dict[str, Any]], out_dir: Path) -> None:
    rows = [r for r in dataset_rows if int(r.get("sampled", 0) or 0) > 0]
    if not rows:
        return
    rows = sorted(rows, key=lambda r: (str(r["family"]), int(r["idx"])))
    labels = [f"{r['idx']:02d}:{Path(str(r['path'])).name}" for r in rows]
    cols = [
        ("path_len_m_q50", "path q50"),
        ("max_abs_yaw_deg_mean", "max yaw mean"),
        ("max_abs_yaw_first3_deg_mean", "first3 yaw mean"),
        ("straight_like_frac", "straight-like"),
        ("turn_gt15_frac", "turn>15"),
        ("static_frac_mean", "static mean"),
    ]
    data = np.asarray([[float(r.get(key, np.nan)) for key, _ in cols] for r in rows], dtype=np.float64)
    fig_h = max(5.0, 0.35 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([name for _, name in cols], rotation=25, ha="right")
    ax.set_title("Dataset-level window metrics")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            text = "nan" if not np.isfinite(val) else f"{val:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_dir / "12_dataset_metric_heatmap.png", dpi=180)
    plt.close(fig)


def category_summary(metrics: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, float]:
    flags = {
        "straight_like_frac": (metrics["max_abs_yaw_deg"] <= 5.0) & (metrics["lateral_ratio"] <= 0.05),
        "turn_gt5_frac": metrics["max_abs_yaw_deg"] > 5.0,
        "turn_gt15_frac": metrics["max_abs_yaw_deg"] > 15.0,
        "turn_gt30_frac": metrics["max_abs_yaw_deg"] > 30.0,
        "first3_turn_gt5_frac": metrics["max_abs_yaw_first3_deg"] > 5.0,
        "first3_turn_gt15_frac": metrics["max_abs_yaw_first3_deg"] > 15.0,
        "first_step_turn_gt5_frac": metrics["first_step_abs_yaw_deg"] > 5.0,
        "high_lateral_frac": metrics["lateral_ratio"] > 0.20,
        "endpoint_not_forward_frac": metrics["endpoint_lateral_ratio"] > 0.20,
        "static_heavy_frac": metrics["static_frac"] > 0.25,
        "reverse_any_frac": metrics["reverse_frac"] > 0.0,
        "left_peak_gt5_frac": metrics["turn_peak_signed_deg"] > 5.0,
        "right_peak_gt5_frac": metrics["turn_peak_signed_deg"] < -5.0,
    }
    return {key: weighted_mean(flag.astype(np.float32), weights) for key, flag in flags.items()}


def reasonability_notes(summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    cfg = summary["config"]
    weighted = summary["weighted_metrics"]
    cats = summary["weighted_categories"]
    target = cfg.get("traj_align_length_m")
    if target is not None and float(target) > 0:
        target = float(target)
        q50 = weighted["path_len_m"]["q50"]
        q95 = weighted["path_len_m"]["q95"]
        if abs(q50 - target) <= max(0.15, 0.12 * target) and q95 <= target * 1.25:
            notes.append(f"path_length_ok: h16 path length is centered near traj_align_length_m={target:.2f}m (q50={q50:.3f}, q95={q95:.3f}).")
        else:
            notes.append(f"path_length_watch: h16 path length is not tightly centered on {target:.2f}m (q50={q50:.3f}, q95={q95:.3f}).")
    straight = cats["straight_like_frac"]
    if straight <= 0.45:
        notes.append(f"straight_mix_ok: straight-like windows are {straight:.1%}; not overwhelmingly monotonic.")
    else:
        notes.append(f"straight_mix_warning: straight-like windows are {straight:.1%}; this can bias closed-loop toward forward motion.")
    first3 = cats["first3_turn_gt5_frac"]
    full15 = cats["turn_gt15_frac"]
    if first3 >= 0.10:
        notes.append(f"initial_turn_ok: first-3-step >5deg turns are {first3:.1%}.")
    else:
        notes.append(f"initial_turn_warning: first-3-step >5deg turns are only {first3:.1%};起步转向监督可能不足.")
    if full15 >= 0.15:
        notes.append(f"turn_rich_ok: h16 >15deg turn windows are {full15:.1%}.")
    else:
        notes.append(f"turn_rich_watch: h16 >15deg turn windows are {full15:.1%}; turn-rich data may be light.")
    left = cats["left_peak_gt5_frac"]
    right = cats["right_peak_gt5_frac"]
    balance = min(left, right) / max(max(left, right), 1e-6)
    if balance >= 0.5:
        notes.append(f"turn_sign_ok: left/right peak turn rates are reasonably balanced ({left:.1%}/{right:.1%}).")
    else:
        notes.append(f"turn_sign_watch: left/right peak turn rates are imbalanced ({left:.1%}/{right:.1%}).")
    static = weighted["static_frac"]["mean"]
    if static <= 0.15:
        notes.append(f"static_ok: mean near-zero step fraction is {static:.1%}.")
    else:
        notes.append(f"static_warning: mean near-zero step fraction is {static:.1%}; check padded episode tails / stop-like windows.")
    return notes


def write_markdown(summary: dict[str, Any], out_dir: Path) -> None:
    lines = [
        "# Training Window-16 Distribution",
        "",
        f"- Config: `{summary['config']['path']}`",
        f"- Backend: `{summary['config'].get('backend')}`",
        f"- Action horizon: `{summary['config']['action_horizon']}`",
        f"- Trajectory representation: `{summary['config']['trajectory_representation']}`",
        f"- Collected windows: `{summary['collection']['total_samples']}`",
        f"- Mode: `{'exhaustive' if summary['collection']['exhaustive'] else 'sample'}`",
        "",
        "## Main Plots",
        "",
        "- `01_dataset_mix_by_source_family.png`: YAML sampling weight vs collected sample ratio.",
        "- `02_delta_action_hist_by_source_family.png`: per-step dx/dy/dz/dyaw distribution.",
        "- `03_delta_per_horizon_quantiles.png`: per-horizon delta quantiles for all 16 steps.",
        "- `04_cumulative_16point_quantiles.png`: cumulative future point distribution across the 16 target points.",
        "- `05_endpoint_xy_scatter.png`: integrated endpoint cloud.",
        "- `06_trajectory_overlays_by_source_family.png`: random h16 trajectory overlays by source.",
        "- `07_window_metric_histograms.png`: path length, endpoint, yaw, lateral, straightness histograms.",
        "- `08_turn_richness_bars.png`: straight/turn-rich bucket rates.",
        "- `09_turn_sign_balance.png`: left/right turn balance.",
        "- `10_static_reverse_by_horizon.png`: near-zero and backward step rates by horizon.",
        "- `11_estimated_q99_norm_coverage.png`: estimated q01/q99 normalization coverage.",
        "- `12_dataset_metric_heatmap.png`: dataset-level metric heatmap.",
        "- `action_class_summary.csv`: stop/forward/left/right ratios for raw first action, raw first-3-step priority, and continuous h16 first-step/first-3-step targets.",
        "",
        "## Reasonability Notes",
        "",
    ]
    for note in summary.get("reasonability_notes", []):
        lines.append(f"- {note}")
    lines.extend(["", "## Weighted Category Summary", ""])
    for key, value in sorted(summary["weighted_categories"].items()):
        lines.append(f"- `{key}`: {value:.3%}")
    lines.extend(["", "## Weighted Action Class Summary", ""])
    for scope, row in sorted(summary.get("action_class_summary", {}).items()):
        lines.append(
            f"- `{scope}`: stop={row['stop_frac']:.3%}, forward={row['forward_frac']:.3%}, "
            f"left={row['left_frac']:.3%}, right={row['right_frac']:.3%}, "
            f"turn={row['turn_frac']:.3%}, left/right balance={row['left_right_balance']:.3f}"
        )
    lines.extend(["", "## Weighted Metric Summary", ""])
    for key in ("path_len_m", "endpoint_disp_m", "max_abs_yaw_deg", "max_abs_yaw_first3_deg", "lateral_ratio", "straightness", "static_frac"):
        s = summary["weighted_metrics"][key]
        lines.append(f"- `{key}`: mean={s['mean']:.4g}, q50={s['q50']:.4g}, q95={s['q95']:.4g}, q99={s['q99']:.4g}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_metadata(raw_cfg: dict[str, Any], action_horizon: int, traj_repr: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "trajectory_representation": traj_repr,
        "action_horizon": int(action_horizon),
    }
    canonical_cfg = canonical_action_config_from_traj_align(raw_cfg.get("traj_align_length_m"))
    if isinstance(canonical_cfg, dict):
        metadata["canonical_action"] = canonical_cfg
    if raw_cfg.get("understander_memory_size") is not None:
        metadata["understander_memory_size"] = int(raw_cfg["understander_memory_size"])
    if raw_cfg.get("understander_image_resolution") is not None:
        metadata["understander_image_resolution"] = raw_cfg.get("understander_image_resolution")
    if raw_cfg.get("understander_multiview") is not None:
        metadata["understander_multiview"] = raw_cfg.get("understander_multiview")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml",
        help="Current training data YAML.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to outputs/data/analysis/training_window16_distribution/<config-stem>.",
    )
    parser.add_argument("--samples-per-dataset", type=int, default=2048, help="Random windows per dataset entry in sample mode.")
    parser.add_argument("--workers", type=int, default=8, help="Dataset-level parallel workers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exhaustive", action="store_true", help="Scan every window from every dataset entry.")
    parser.add_argument("--stride", type=int, default=1, help="Window stride for exhaustive mode.")
    parser.add_argument("--max-datasets", type=int, default=0, help="Debug limit; 0 means all dataset entries.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    raw_cfg = yaml.safe_load(config_path.read_text()) or {}
    from enactive.data.adapters import get_dataset_adapter

    if derive_data_kind(raw_cfg.get("datasets") or []) != "trajectory" or not all(
        get_dataset_adapter(entry.get("adapter")).execution == "sharded"
        for entry in raw_cfg.get("datasets", [])
    ):
        raise ValueError("This script currently analyzes sharded trajectory configs only.")

    action_horizon = resolve_action_horizon_from_config(raw_cfg)
    valid_action_dim = resolve_valid_action_dim_from_config(raw_cfg)
    traj_repr = resolve_trajectory_representation_from_config(raw_cfg)
    if int(action_horizon) != 16:
        print(f"[warn] action_horizon={action_horizon}; script still works but plots are not h16-specific.", flush=True)
    if int(valid_action_dim) < 4:
        raise ValueError(f"Need at least 4 physical action dims, got valid_action_dim={valid_action_dim}")

    default_out = REPO_ROOT / "outputs" / "data" / "analysis" / "training_window16_distribution" / _slug(config_path.stem)
    out_dir = Path(args.output_dir).resolve() if args.output_dir else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = build_metadata(raw_cfg, action_horizon, traj_repr)
    entries = list(raw_cfg.get("datasets") or [])
    if args.max_datasets > 0:
        entries = entries[: int(args.max_datasets)]
    if not entries:
        raise ValueError("Config has no datasets.")

    payloads: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        abs_path = resolve_dataset_path(str(entry["path"]), config_path=config_path)
        payloads.append(
            {
                "idx": idx,
                "entry": dict(entry),
                "abs_path": str(abs_path),
                "metadata": dict(metadata),
                "action_horizon": int(action_horizon),
                "valid_action_dim": int(valid_action_dim),
                "seed": int(args.seed),
                "samples_per_dataset": int(args.samples_per_dataset),
                "exhaustive": bool(args.exhaustive),
                "stride": int(args.stride),
            }
        )

    mode = "exhaustive" if args.exhaustive else "sample"
    print(
        f"[collect] config={config_path} datasets={len(payloads)} horizon={action_horizon} "
        f"mode={mode} samples_per_dataset={args.samples_per_dataset} stride={args.stride} workers={args.workers}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for i, payload in enumerate(payloads, start=1):
            result = collect_dataset(payload)
            results.append(result)
            print(
                f"[collect] {i}/{len(payloads)} {result['family']} sampled={result.get('sampled', 0)} errors={len(result.get('errors') or [])} {result['path']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {executor.submit(collect_dataset, payload): payload for payload in payloads}
            for done, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results.append(result)
                print(
                    f"[collect] {done}/{len(payloads)} {result['family']} sampled={result.get('sampled', 0)} "
                    f"errors={len(result.get('errors') or [])} {result['path']}",
                    flush=True,
                )
    results.sort(key=lambda r: int(r["idx"]))

    all_actions: list[np.ndarray] = []
    all_raw_first_action_classes: list[np.ndarray] = []
    all_raw_first3_action_classes: list[np.ndarray] = []
    all_dataset_indices: list[np.ndarray] = []
    all_families: list[np.ndarray] = []
    all_episode_indices: list[np.ndarray] = []
    all_step_indices: list[np.ndarray] = []
    dataset_weights: dict[int, float] = {}
    dataset_counts: dict[int, int] = {}
    dataset_rows: list[dict[str, Any]] = []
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
            "abs_path": result["abs_path"],
            "dataset_type": result["dataset_type"],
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
            cats_i = category_summary(metrics_i, np.ones(sampled, dtype=np.float64) / sampled)
            for metric_name in (
                "path_len_m",
                "endpoint_disp_m",
                "max_abs_yaw_deg",
                "max_abs_yaw_first3_deg",
                "lateral_ratio",
                "straightness",
                "static_frac",
            ):
                s = metric_summary(metrics_i[metric_name])
                row[f"{metric_name}_mean"] = s["mean"]
                row[f"{metric_name}_q50"] = s["q50"]
                row[f"{metric_name}_q95"] = s["q95"]
                row[f"{metric_name}_q99"] = s["q99"]
            row.update(cats_i)
            all_actions.append(actions)
            all_raw_first_action_classes.append(np.asarray(result["raw_first_action_classes"], dtype=np.int16))
            all_raw_first3_action_classes.append(np.asarray(result["raw_first3_action_classes"], dtype=np.int16))
            all_dataset_indices.append(np.full(sampled, idx, dtype=np.int32))
            all_families.append(np.asarray([result["family"]] * sampled, dtype=object))
            all_episode_indices.append(np.asarray(result["episode_indices"], dtype=np.int64))
            all_step_indices.append(np.asarray(result["step_indices"], dtype=np.int64))
        dataset_rows.append(row)

    if not all_actions:
        raise RuntimeError("No action windows collected.")

    actions = np.concatenate(all_actions, axis=0)
    raw_first_action_classes = np.concatenate(all_raw_first_action_classes, axis=0)
    raw_first3_action_classes = np.concatenate(all_raw_first3_action_classes, axis=0)
    dataset_indices = np.concatenate(all_dataset_indices, axis=0)
    families = np.concatenate(all_families, axis=0).astype(str)
    episode_indices = np.concatenate(all_episode_indices, axis=0)
    step_indices = np.concatenate(all_step_indices, axis=0)
    row_w = make_row_weights(dataset_indices, dataset_weights, dataset_counts)
    sample_w = np.full(actions.shape[0], 1.0 / actions.shape[0], dtype=np.float64)
    traj = integrate_actions(actions)
    metrics = compute_metrics(actions)

    flat_actions = actions.reshape(-1, actions.shape[-1])
    flat_w = np.repeat(row_w, actions.shape[1])
    weighted_action_quantiles = {
        ACTION_DIM_NAMES[dim]: metric_summary(flat_actions[:, dim], flat_w)
        for dim in range(4)
    }
    weighted_metrics = {name: metric_summary(values, row_w) for name, values in metrics.items()}
    unweighted_metrics = {name: metric_summary(values, sample_w) for name, values in metrics.items()}
    weighted_categories = category_summary(metrics, row_w)
    unweighted_categories = category_summary(metrics, sample_w)
    continuous_first_action_classes = classify_continuous_steps_turn_priority(
        actions,
        steps=1,
        forward_threshold_m=discrete_action_forward_threshold_m(),
        turn_threshold_deg=discrete_action_turn_threshold_deg(),
        positive_yaw_action=discrete_action_positive_yaw_action(),
    )[:, 0]
    continuous_first3_step_classes = classify_continuous_steps_turn_priority(
        actions,
        steps=3,
        forward_threshold_m=discrete_action_forward_threshold_m(),
        turn_threshold_deg=discrete_action_turn_threshold_deg(),
        positive_yaw_action=discrete_action_positive_yaw_action(),
    )
    continuous_first3_action_classes = np.asarray(
        [_window_class_from_sequence(row) for row in continuous_first3_step_classes],
        dtype=np.int16,
    )
    action_class_rows: list[dict[str, Any]] = [
        action_summary_row("raw_pose_first_action", "weighted_all", raw_first_action_classes, row_w),
        action_summary_row("raw_pose_first3_priority", "weighted_all", raw_first3_action_classes, row_w),
        action_summary_row("continuous_h16_first_step_turn_priority", "weighted_all", continuous_first_action_classes, row_w),
        action_summary_row("continuous_h16_first3_turn_priority", "weighted_all", continuous_first3_action_classes, row_w),
    ]
    action_class_summary = {row["scope"]: dict(row) for row in action_class_rows}

    total_weight = sum(float(r["weight"]) for r in dataset_rows)
    total_sampled = sum(int(r["sampled"]) for r in dataset_rows)
    group_rows: list[dict[str, Any]] = []
    for family in family_order(families):
        mask = families == family
        fam_rows = [r for r in dataset_rows if r["family"] == family]
        group_row: dict[str, Any] = {
            "family": family,
            "datasets": len(fam_rows),
            "weight": sum(float(r["weight"]) for r in fam_rows),
            "weight_ratio": sum(float(r["weight"]) for r in fam_rows) / total_weight if total_weight else 0.0,
            "sampled": sum(int(r["sampled"]) for r in fam_rows),
            "sample_ratio": sum(int(r["sampled"]) for r in fam_rows) / total_sampled if total_sampled else 0.0,
        }
        if np.any(mask):
            wg = row_w[mask]
            for metric_name in ("path_len_m", "max_abs_yaw_deg", "max_abs_yaw_first3_deg", "lateral_ratio", "static_frac"):
                s = metric_summary(metrics[metric_name][mask], wg)
                group_row[f"{metric_name}_mean"] = s["mean"]
                group_row[f"{metric_name}_q50"] = s["q50"]
                group_row[f"{metric_name}_q95"] = s["q95"]
            group_row.update(category_summary({k: v[mask] for k, v in metrics.items()}, wg))
            action_class_rows.extend(
                [
                    action_summary_row("raw_pose_first_action", family, raw_first_action_classes[mask], wg),
                    action_summary_row("raw_pose_first3_priority", family, raw_first3_action_classes[mask], wg),
                    action_summary_row(
                        "continuous_h16_first_step_turn_priority",
                        family,
                        continuous_first_action_classes[mask],
                        wg,
                    ),
                    action_summary_row(
                        "continuous_h16_first3_turn_priority",
                        family,
                        continuous_first3_action_classes[mask],
                        wg,
                    ),
                ]
            )
        group_rows.append(group_row)

    estimated_norm_coverage = {}
    if not args.no_plots:
        plot_dataset_mix(group_rows, out_dir)
        plot_delta_hist(actions, families, row_w, out_dir)
        plot_delta_step_quantiles(actions, row_w, out_dir)
        plot_cumulative_step_quantiles(traj, row_w, out_dir)
        plot_endpoint_scatter(metrics, families, row_w, out_dir, args.seed)
        plot_trajectory_overlays(actions, families, row_w, out_dir, args.seed)
        plot_metric_hist(metrics, families, row_w, out_dir)
        plot_turn_bars(metrics, families, row_w, out_dir)
        plot_turn_sign_balance(metrics, families, row_w, out_dir)
        plot_static_reverse_by_horizon(actions, families, row_w, out_dir)
        estimated_norm_coverage = plot_norm_coverage(actions, families, row_w, out_dir)
        plot_dataset_metric_table(dataset_rows, out_dir)

    sample_rows: list[dict[str, Any]] = []
    for i in range(actions.shape[0]):
        row = {
            "sample_idx": int(i),
            "dataset_idx": int(dataset_indices[i]),
            "family": str(families[i]),
            "episode_index": int(episode_indices[i]),
            "step_index": int(step_indices[i]),
            "train_weight": float(row_w[i]),
        }
        for key, value in metrics.items():
            row[key] = float(value[i])
        row["raw_pose_first_action_class"] = int(raw_first_action_classes[i])
        row["raw_pose_first3_priority_class"] = int(raw_first3_action_classes[i])
        row["continuous_h16_first_step_turn_priority_class"] = int(continuous_first_action_classes[i])
        row["continuous_h16_first3_turn_priority_class"] = int(continuous_first3_action_classes[i])
        sample_rows.append(row)

    save_csv(out_dir / "dataset_summary.csv", dataset_rows)
    save_csv(out_dir / "source_family_summary.csv", group_rows)
    save_csv(out_dir / "action_class_summary.csv", action_class_rows)
    save_csv(out_dir / "sample_metrics.csv", sample_rows)
    np.savez_compressed(
        out_dir / "trajectory_window_samples.npz",
        actions=actions.astype(np.float32),
        trajectories=traj.astype(np.float32),
        raw_first_action_classes=raw_first_action_classes.astype(np.int16),
        raw_first3_action_classes=raw_first3_action_classes.astype(np.int16),
        continuous_first_action_classes=continuous_first_action_classes.astype(np.int16),
        continuous_first3_action_classes=continuous_first3_action_classes.astype(np.int16),
        dataset_indices=dataset_indices.astype(np.int32),
        families=families.astype(str),
        episode_indices=episode_indices.astype(np.int64),
        step_indices=step_indices.astype(np.int64),
        train_weights=row_w.astype(np.float64),
    )

    summary = {
        "config": {
            "path": str(config_path),
            "data_kind": derive_data_kind(raw_cfg.get("datasets") or []),
            "trajectory_representation": traj_repr,
            "action_horizon": int(action_horizon),
            "valid_action_dim": int(valid_action_dim),
            "traj_align_length_m": raw_cfg.get("traj_align_length_m"),
            "canonical_action": metadata.get("canonical_action"),
            "max_steps": raw_cfg.get("max_steps"),
            "shard_size": raw_cfg.get("shard_size"),
            "batch_mixing": raw_cfg.get("batch_mixing"),
        },
        "collection": {
            "mode": mode,
            "exhaustive": bool(args.exhaustive),
            "stride": int(args.stride),
            "samples_per_dataset": int(args.samples_per_dataset),
            "total_samples": int(actions.shape[0]),
            "workers": int(args.workers),
            "seed": int(args.seed),
            "errors": errors,
        },
        "source_family_summary": group_rows,
        "weighted_action_quantiles": weighted_action_quantiles,
        "weighted_metrics": weighted_metrics,
        "unweighted_metrics": unweighted_metrics,
        "weighted_categories": weighted_categories,
        "unweighted_categories": unweighted_categories,
        "action_class_summary": action_class_summary,
        "estimated_q99_normalization": estimated_norm_coverage,
    }
    summary["reasonability_notes"] = reasonability_notes(summary)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    write_markdown(summary, out_dir)

    print(f"[done] samples={actions.shape[0]} output={out_dir}", flush=True)
    for note in summary["reasonability_notes"]:
        print(f"  - {note}", flush=True)


if __name__ == "__main__":
    main()
