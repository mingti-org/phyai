#!/usr/bin/env python3
"""Audit whether a data config matches the desired closed-loop window mix.

The script reads LeRobot-style parquet episodes from a Enactive data YAML and
computes window-level pose proxies for the desired closed-loop categories.
Categories that require missing metadata, such as near-obstacle or teacher
correction, are reported as unmeasurable instead of being silently guessed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

from enactive.data.vla import derive_data_kind

PROJECT_ROOT = Path(__file__).resolve().parents[2]


TARGET_RANGES: dict[str, tuple[float, float]] = {
    "clean_teacher_success": (0.25, 0.35),
    "turn_rich_or_junction": (0.20, 0.30),
    "near_obstacle_or_narrow": (0.10, 0.20),
    "recovery_or_correction": (0.15, 0.25),
    "near_goal_or_stop": (0.05, 0.10),
    "hard_negative_teacher_fix": (0.05, 0.10),
}

DISPLAY_NAMES: dict[str, str] = {
    "clean_teacher_success": "clean teacher success",
    "turn_rich_or_junction": "turn-rich / junction",
    "near_obstacle_or_narrow": "near-obstacle / narrow passage",
    "recovery_or_correction": "recovery / correction",
    "near_goal_or_stop": "near-goal / stop",
    "hard_negative_teacher_fix": "hard negatives with teacher fix",
}

METADATA_CANDIDATES: dict[str, tuple[str, ...]] = {
    "near_obstacle_distance": (
        "nearest_obstacle_distance",
        "observation.nearest_obstacle_distance",
        "extra.nearest_obstacle_distance",
        "extra.min_obstacle_distance",
        "min_obstacle_distance",
    ),
    "collision": (
        "collision",
        "observation.collision",
        "extra.collision",
        "extra.contact",
        "contact",
    ),
    "recovery": (
        "recovery",
        "extra.recovery",
        "extra.is_recovery",
        "is_recovery",
        "teacher_correction",
        "extra.teacher_correction",
    ),
    "model_rollout": (
        "model_rollout",
        "extra.model_rollout",
        "extra.policy_source",
        "policy_source",
    ),
    "goal_distance": (
        "goal_distance",
        "observation.goal_distance",
        "extra.goal_distance",
        "geodesic_distance_to_goal",
        "extra.geodesic_distance_to_goal",
    ),
    "stop": (
        "stop",
        "done",
        "terminated",
        "success",
        "extra.stop",
        "extra.done",
        "extra.success",
    ),
}


@dataclass
class DatasetStats:
    path: str
    weight: float
    files_used: int = 0
    files_total: int = 0
    episodes_used: int = 0
    windows: int = 0
    frames: int = 0
    observed: Counter[str] = field(default_factory=Counter)
    proxy: Counter[str] = field(default_factory=Counter)
    raw_sums: Counter[str] = field(default_factory=Counter)
    numeric: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    available_columns: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)

    def fraction(self, key: str, *, source: str = "proxy") -> float:
        if self.windows <= 0:
            return 0.0
        counts = self.proxy if source == "proxy" else self.observed
        return float(counts.get(key, 0)) / float(self.windows)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def _select_files(files: list[Path], max_files: int | None) -> list[Path]:
    if max_files is None or max_files <= 0 or len(files) <= max_files:
        return files
    idx = np.linspace(0, len(files) - 1, int(max_files), dtype=int)
    return [files[int(i)] for i in idx]


def _read_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def _available_columns(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq

        return list(pq.read_schema(path).names)
    except Exception:
        pass
    try:
        return list(pd.read_parquet(path, engine="pyarrow").columns)
    except Exception:
        try:
            return list(pd.read_parquet(path).columns)
        except Exception:
            return []


def _state_matrix(series: pd.Series) -> np.ndarray:
    vals = series.to_numpy()
    if len(vals) == 0:
        return np.zeros((0, 7), dtype=np.float64)
    arr = np.asarray(vals.tolist(), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[-1] < 7:
        raise ValueError(f"observation.state must have at least 7 dims, got {arr.shape}")
    return arr[:, :7]


def _norm_angle_deg(x: np.ndarray) -> np.ndarray:
    return ((x + 180.0) % 360.0) - 180.0


def _yaw_deg_from_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(quat, dtype=np.float64)).as_euler("ZYX", degrees=True)[:, 0]


def _as_bool_array(series: pd.Series, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    vals = series.to_numpy()
    for i, value in enumerate(vals[:n]):
        if isinstance(value, (bool, np.bool_)):
            out[i] = bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            out[i] = float(value) != 0.0 and math.isfinite(float(value))
        elif isinstance(value, str):
            out[i] = value.strip().lower() in {"1", "true", "yes", "stop", "success", "done", "teacher", "model"}
    return out


def _as_numeric_array(series: pd.Series, n: int) -> np.ndarray:
    out = np.full(n, np.nan, dtype=np.float64)
    vals = series.to_numpy()
    for i, value in enumerate(vals[:n]):
        try:
            if isinstance(value, (list, tuple, np.ndarray)):
                arr = np.asarray(value, dtype=np.float64).reshape(-1)
                out[i] = float(arr[0]) if arr.size else np.nan
            else:
                out[i] = float(value)
        except Exception:
            pass
    return out


def _match_columns(available: set[str], names: tuple[str, ...]) -> list[str]:
    return [name for name in names if name in available]


def _window_end_indices(cumdist: np.ndarray, target_m: float, max_frames: int) -> np.ndarray:
    n = len(cumdist)
    starts = np.arange(n, dtype=np.int64)
    if n == 0:
        return starts
    if target_m <= 0:
        return np.minimum(starts + int(max_frames), n - 1)
    target = cumdist + float(target_m)
    ends = np.searchsorted(cumdist, target, side="left")
    ends = np.minimum(ends, starts + int(max_frames))
    ends = np.minimum(ends, n - 1)
    return ends.astype(np.int64)


def _local_endpoint(xy: np.ndarray, yaw_deg: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = xy[ends] - xy[starts]
    yaw = np.deg2rad(yaw_deg[starts])
    c = np.cos(yaw)
    s = np.sin(yaw)
    # World to local under the usual planar yaw convention. Only magnitudes are
    # used for thresholds, so small convention differences do not affect flags.
    local_x = c * delta[:, 0] + s * delta[:, 1]
    local_y = -s * delta[:, 0] + c * delta[:, 1]
    return local_x, local_y


def _episode_metrics(
    states: np.ndarray,
    *,
    target_m: float,
    max_frames: int,
    stride: int,
) -> dict[str, np.ndarray]:
    n = len(states)
    if n < 2:
        return {}
    xy = states[:, :2].astype(np.float64, copy=False)
    yaw = _yaw_deg_from_quat_xyzw(states[:, 3:7])
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    ends = _window_end_indices(cum, target_m=target_m, max_frames=max_frames)
    starts = np.arange(n, dtype=np.int64)
    if stride > 1:
        starts = starts[:: int(stride)]
        ends = ends[starts]
    valid = ends > starts
    starts = starts[valid]
    ends = ends[valid]
    if len(starts) == 0:
        return {}

    path_len = cum[ends] - cum[starts]
    remaining_path = cum[-1] - cum[starts]
    local_x, local_y = _local_endpoint(xy, yaw, starts, ends)
    endpoint_xy = np.linalg.norm(xy[ends] - xy[starts], axis=1)
    endpoint_dyaw = _norm_angle_deg(yaw[ends] - yaw[starts])

    max_abs_dyaw = np.zeros(len(starts), dtype=np.float64)
    yaw_sign_changes = np.zeros(len(starts), dtype=np.float64)
    for out_i, (s, e) in enumerate(zip(starts, ends)):
        rel = _norm_angle_deg(yaw[s : e + 1] - yaw[s])
        max_abs_dyaw[out_i] = float(np.max(np.abs(rel)))
        step_dyaw = _norm_angle_deg(np.diff(yaw[s : e + 1]))
        nz = step_dyaw[np.abs(step_dyaw) >= 1.0]
        if len(nz) >= 2:
            yaw_sign_changes[out_i] = float(np.any(np.sign(nz[1:]) != np.sign(nz[:-1])))

    lateral_ratio = np.abs(local_y) / np.maximum(path_len, 1e-6)
    endpoint_forward_ratio = local_x / np.maximum(path_len, 1e-6)
    return {
        "starts": starts,
        "ends": ends,
        "path_len": path_len,
        "remaining_path": remaining_path,
        "endpoint_xy": endpoint_xy,
        "endpoint_x": local_x,
        "endpoint_y_abs": np.abs(local_y),
        "endpoint_dyaw_abs": np.abs(endpoint_dyaw),
        "max_abs_dyaw": max_abs_dyaw,
        "lateral_ratio": lateral_ratio,
        "endpoint_forward_ratio": endpoint_forward_ratio,
        "yaw_sign_change": yaw_sign_changes,
    }


def _column_window_any(flags: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.zeros(len(starts), dtype=bool)
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return out
    for i, (s, e) in enumerate(zip(starts, ends)):
        pos = np.searchsorted(idx, s, side="left")
        out[i] = pos < len(idx) and idx[pos] <= e
    return out


def _column_window_min(values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.full(len(starts), np.nan, dtype=np.float64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        vals = values[s : e + 1]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[i] = float(np.min(vals))
    return out


def _add_numeric(stats: DatasetStats, name: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if len(finite):
        stats.numeric[name].extend(finite.astype(float).tolist())


def _classify_episode(
    df: pd.DataFrame,
    available: set[str],
    stats: DatasetStats,
    *,
    target_m: float,
    max_frames: int,
    stride: int,
    turn_deg: float,
    strong_turn_deg: float,
    lateral_ratio_threshold: float,
    lateral_endpoint_m: float,
    near_goal_m: float,
    near_obstacle_m: float,
    recovery_lateral_ratio: float,
) -> None:
    states = _state_matrix(df["observation.state"])
    stats.frames += len(states)
    metrics = _episode_metrics(states, target_m=target_m, max_frames=max_frames, stride=stride)
    if not metrics:
        return
    starts = metrics["starts"]
    ends = metrics["ends"]
    n = len(starts)
    stats.windows += n

    turn_rich = (
        (metrics["max_abs_dyaw"] >= turn_deg)
        | (metrics["lateral_ratio"] >= lateral_ratio_threshold)
        | (metrics["endpoint_y_abs"] >= lateral_endpoint_m)
    )
    strong_turn = metrics["max_abs_dyaw"] >= strong_turn_deg
    near_goal_pose = (metrics["remaining_path"] <= near_goal_m) | (ends >= len(states) - 1)
    recovery_pose_proxy = (
        (metrics["lateral_ratio"] >= recovery_lateral_ratio)
        | (metrics["endpoint_forward_ratio"] <= 0.15)
        | ((metrics["max_abs_dyaw"] >= 45.0) & (metrics["path_len"] <= target_m * 1.25))
        | (metrics["yaw_sign_change"] > 0.0)
    )

    stats.proxy["turn_rich_or_junction"] += int(np.count_nonzero(turn_rich))
    stats.proxy["near_goal_or_stop"] += int(np.count_nonzero(near_goal_pose))
    stats.proxy["recovery_or_correction"] += int(np.count_nonzero(recovery_pose_proxy))
    stats.raw_sums["strong_turn_gt_15deg"] += int(np.count_nonzero(strong_turn))
    stats.raw_sums["straight_pose_proxy"] += int(np.count_nonzero(~turn_rich))

    observed_near_obstacle = np.zeros(n, dtype=bool)
    obstacle_cols = _match_columns(available, METADATA_CANDIDATES["near_obstacle_distance"])
    if obstacle_cols:
        for col in obstacle_cols:
            window_min = _column_window_min(_as_numeric_array(df[col], len(states)), starts, ends)
            observed_near_obstacle |= np.isfinite(window_min) & (window_min <= near_obstacle_m)
            _add_numeric(stats, f"{col}_window_min", window_min)
    collision_cols = _match_columns(available, METADATA_CANDIDATES["collision"])
    if collision_cols:
        for col in collision_cols:
            observed_near_obstacle |= _column_window_any(_as_bool_array(df[col], len(states)), starts, ends)
    if obstacle_cols or collision_cols:
        stats.observed["near_obstacle_or_narrow"] += int(np.count_nonzero(observed_near_obstacle))

    observed_recovery = np.zeros(n, dtype=bool)
    recovery_cols = _match_columns(available, METADATA_CANDIDATES["recovery"])
    if recovery_cols:
        for col in recovery_cols:
            observed_recovery |= _column_window_any(_as_bool_array(df[col], len(states)), starts, ends)
        stats.observed["recovery_or_correction"] += int(np.count_nonzero(observed_recovery))

    observed_model = np.zeros(n, dtype=bool)
    rollout_cols = _match_columns(available, METADATA_CANDIDATES["model_rollout"])
    if rollout_cols:
        for col in rollout_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                observed_model |= _column_window_any(_as_bool_array(df[col], len(states)), starts, ends)
            else:
                values = df[col].astype(str).str.lower().to_numpy()
                flags = np.asarray(["model" in v or "rollout" in v for v in values], dtype=bool)
                observed_model |= _column_window_any(flags, starts, ends)
    if rollout_cols or recovery_cols:
        hard = observed_model & (observed_recovery | observed_near_obstacle | turn_rich)
        stats.observed["hard_negative_teacher_fix"] += int(np.count_nonzero(hard))

    goal_cols = _match_columns(available, METADATA_CANDIDATES["goal_distance"])
    observed_near_goal = np.zeros(n, dtype=bool)
    if goal_cols:
        for col in goal_cols:
            window_min = _column_window_min(_as_numeric_array(df[col], len(states)), starts, ends)
            observed_near_goal |= np.isfinite(window_min) & (window_min <= near_goal_m)
            _add_numeric(stats, f"{col}_window_min", window_min)
    stop_cols = _match_columns(available, METADATA_CANDIDATES["stop"])
    if stop_cols:
        for col in stop_cols:
            observed_near_goal |= _column_window_any(_as_bool_array(df[col], len(states)), starts, ends)
    if goal_cols or stop_cols:
        stats.observed["near_goal_or_stop"] += int(np.count_nonzero(observed_near_goal))

    special = turn_rich | near_goal_pose | recovery_pose_proxy
    if obstacle_cols or collision_cols:
        special |= observed_near_obstacle
    clean_pose_proxy = (~special) & (metrics["path_len"] >= max(0.25, target_m * 0.5))
    stats.proxy["clean_teacher_success"] += int(np.count_nonzero(clean_pose_proxy))

    _add_numeric(stats, "path_len", metrics["path_len"])
    _add_numeric(stats, "remaining_path", metrics["remaining_path"])
    _add_numeric(stats, "endpoint_y_abs", metrics["endpoint_y_abs"])
    _add_numeric(stats, "lateral_ratio", metrics["lateral_ratio"])
    _add_numeric(stats, "max_abs_dyaw", metrics["max_abs_dyaw"])
    _add_numeric(stats, "endpoint_dyaw_abs", metrics["endpoint_dyaw_abs"])


def analyze_dataset(
    entry: dict[str, Any],
    *,
    max_files_per_dataset: int | None,
    target_m: float,
    max_frames: int,
    stride: int,
    turn_deg: float,
    strong_turn_deg: float,
    lateral_ratio_threshold: float,
    lateral_endpoint_m: float,
    near_goal_m: float,
    near_obstacle_m: float,
    recovery_lateral_ratio: float,
) -> DatasetStats:
    root = _resolve(entry["path"])
    stats = DatasetStats(path=str(root.relative_to(PROJECT_ROOT) if root.is_relative_to(PROJECT_ROOT) else root), weight=float(entry.get("weight", 1.0)))
    files_all = sorted(root.rglob("*.parquet"))
    stats.files_total = len(files_all)
    files = _select_files(files_all, max_files_per_dataset)
    stats.files_used = len(files)
    if not files:
        stats.errors.append("no parquet files found")
        return stats

    first_columns = set(_available_columns(files[0]))
    stats.available_columns.update(first_columns)
    extra_columns: set[str] = {"observation.state"}
    for candidates in METADATA_CANDIDATES.values():
        extra_columns.update(_match_columns(first_columns, candidates))
    columns = [c for c in sorted(extra_columns) if c in first_columns]
    if "observation.state" not in columns:
        stats.errors.append("missing observation.state")
        return stats

    for path in files:
        try:
            df = _read_columns(path, columns)
            stats.episodes_used += 1
            _classify_episode(
                df,
                first_columns,
                stats,
                target_m=target_m,
                max_frames=max_frames,
                stride=stride,
                turn_deg=turn_deg,
                strong_turn_deg=strong_turn_deg,
                lateral_ratio_threshold=lateral_ratio_threshold,
                lateral_endpoint_m=lateral_endpoint_m,
                near_goal_m=near_goal_m,
                near_obstacle_m=near_obstacle_m,
                recovery_lateral_ratio=recovery_lateral_ratio,
            )
        except Exception as exc:
            if len(stats.errors) < 10:
                stats.errors.append(f"{path}: {type(exc).__name__}: {exc}")
    return stats


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _aggregate(stats: list[DatasetStats], key: str, *, source: str) -> tuple[float, float]:
    raw_num = 0
    raw_den = 0
    weighted_num = 0.0
    weighted_den = 0.0
    for row in stats:
        if row.windows <= 0:
            continue
        counts = row.proxy if source == "proxy" else row.observed
        raw_num += int(counts.get(key, 0))
        raw_den += row.windows
        weighted_num += row.weight * (float(counts.get(key, 0)) / float(row.windows))
        weighted_den += row.weight
    raw = raw_num / raw_den if raw_den else 0.0
    weighted = weighted_num / weighted_den if weighted_den else 0.0
    return raw, weighted


def _status(value: float | None, target: tuple[float, float], measurable: bool) -> str:
    if not measurable or value is None:
        return "unmeasurable"
    lo, hi = target
    if lo <= value <= hi:
        return "ok"
    if value < lo:
        return "low"
    return "high"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _markdown_report(
    *,
    config: Path,
    output: dict[str, Any],
    target_m: float,
    source_target_m: str,
) -> str:
    lines: list[str] = []
    lines.append("# Closed-Loop Data Distribution Audit")
    lines.append("")
    lines.append(f"- config: `{config}`")
    lines.append(f"- analyzed target window: `{target_m:.3f} m` ({source_target_m})")
    lines.append(f"- action_horizon: `{output['config'].get('action_horizon')}`")
    lines.append(f"- datasets: `{len(output['datasets'])}`")
    lines.append(f"- sampled windows: `{output['summary']['total_windows']}`")
    lines.append("")
    if output["config"].get("traj_align_length_m") != target_m:
        lines.append("> Note: analyzed target differs from YAML `traj_align_length_m` because an override was used.")
        lines.append("")
    lines.append("## Target Comparison")
    lines.append("")
    lines.append("| Category | Target | Raw observed/proxy | YAML-weighted | Status | Basis |")
    lines.append("|---|---:|---:|---:|---|---|")
    for row in output["comparison"]:
        value = row["weighted_fraction"]
        raw = row["raw_fraction"]
        target = row["target_range"]
        weighted = "NA" if value is None else f"{100.0 * value:.2f}%"
        raw_s = "NA" if raw is None else f"{100.0 * raw:.2f}%"
        lines.append(
            f"| {row['name']} | {100.0 * target[0]:.0f}%-{100.0 * target[1]:.0f}% | "
            f"{raw_s} | {weighted} | {row['status']} | {row['basis']} |"
        )
    lines.append("")
    lines.append("## Important Interpretation")
    lines.append("")
    lines.append("- `turn-rich / junction`, `near-goal / stop`, and `clean teacher success` can be estimated from pose windows.")
    lines.append("- `near-obstacle`, `recovery/correction`, and `hard negatives with teacher fix` require explicit metadata. If the source parquet has no such fields, the report marks them as `unmeasurable`.")
    lines.append("- The `recovery/correction` pose number is a weak proxy only; true recovery means the agent was off the teacher path and a teacher corrected it.")
    lines.append("")
    lines.append("## Dataset Rows")
    lines.append("")
    lines.append("| Dataset | Weight | Files | Windows | Clean proxy | Turn proxy | Near-goal proxy | Recovery proxy |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in output["datasets"]:
        windows = max(int(row["windows"]), 1)
        lines.append(
            f"| `{row['path']}` | {row['weight']:.4f} | {row['files_used']}/{row['files_total']} | "
            f"{row['windows']} | {100.0 * row['proxy_counts'].get('clean_teacher_success', 0) / windows:.2f}% | "
            f"{100.0 * row['proxy_counts'].get('turn_rich_or_junction', 0) / windows:.2f}% | "
            f"{100.0 * row['proxy_counts'].get('near_goal_or_stop', 0) / windows:.2f}% | "
            f"{100.0 * row['proxy_counts'].get('recovery_or_correction', 0) / windows:.2f}% |"
        )
    lines.append("")
    lines.append("## Numeric Window Stats")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(output["numeric_summary"], indent=2, ensure_ascii=False))
    lines.append("```")
    return "\n".join(lines) + "\n"


def _plot(output_dir: Path, output: dict[str, Any]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    names = [row["name"] for row in output["comparison"]]
    values = [np.nan if row["weighted_fraction"] is None else 100.0 * row["weighted_fraction"] for row in output["comparison"]]
    lo = [100.0 * row["target_range"][0] for row in output["comparison"]]
    hi = [100.0 * row["target_range"][1] for row in output["comparison"]]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x, values, color="#4575b4", label="weighted observed/proxy")
    ax.vlines(x, lo, hi, color="#d73027", linewidth=6, alpha=0.45, label="target range")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("fraction (%)")
    ax.set_title("Closed-loop window mix vs target")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "closed_loop_mix_vs_target.png", dpi=160)
    plt.close(fig)

    numeric = output.get("numeric_arrays_for_plot")
    if not numeric:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    specs = [
        ("max_abs_dyaw", "max |dyaw| in window (deg)", 80),
        ("lateral_ratio", "abs(endpoint_y) / path_len", 80),
        ("remaining_path", "remaining path to episode end (m)", 80),
    ]
    for ax, (key, title, bins) in zip(axes, specs):
        vals = np.asarray(numeric.get(key, []), dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            upper = np.percentile(vals, 99)
            vals = vals[vals <= upper]
            ax.hist(vals, bins=bins, color="#74add1", edgecolor="black", linewidth=0.2)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "pose_window_proxy_histograms.png", dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml"),
        help="Enactive data YAML to audit.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data/analysis/closed_loop_data_distribution"))
    parser.add_argument("--max-files-per-dataset", type=int, default=500, help="Deterministic file sample per dataset; <=0 means all.")
    parser.add_argument("--stride", type=int, default=4, help="Analyze every Nth start frame inside each selected episode.")
    parser.add_argument("--target-path-length-m", type=float, default=None, help="Override YAML traj_align_length_m.")
    parser.add_argument("--max-window-frames", type=int, default=128)
    parser.add_argument("--turn-deg", type=float, default=5.0)
    parser.add_argument("--strong-turn-deg", type=float, default=15.0)
    parser.add_argument("--lateral-ratio-threshold", type=float, default=0.15)
    parser.add_argument("--lateral-endpoint-m", type=float, default=0.25)
    parser.add_argument("--near-goal-m", type=float, default=None, help="Default: max(target_path_length_m, 2.0).")
    parser.add_argument("--near-obstacle-m", type=float, default=0.5)
    parser.add_argument("--recovery-lateral-ratio", type=float, default=0.5)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = _resolve(args.config)
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    datasets = raw_cfg.get("datasets") or []
    if not datasets:
        raise SystemExit(f"No datasets found in {cfg_path}")

    yaml_target = raw_cfg.get("traj_align_length_m")
    if args.target_path_length_m is not None:
        target_m = float(args.target_path_length_m)
        source_target_m = "CLI override"
    elif yaml_target is not None and float(yaml_target) > 0:
        target_m = float(yaml_target)
        source_target_m = "YAML traj_align_length_m"
    else:
        target_m = 2.0
        source_target_m = "default fallback; YAML has no positive traj_align_length_m"
    near_goal_m = float(args.near_goal_m) if args.near_goal_m is not None else max(target_m, 2.0)

    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[DatasetStats] = []
    for entry in datasets:
        row = analyze_dataset(
            entry,
            max_files_per_dataset=None if args.max_files_per_dataset <= 0 else int(args.max_files_per_dataset),
            target_m=target_m,
            max_frames=int(args.max_window_frames),
            stride=max(1, int(args.stride)),
            turn_deg=float(args.turn_deg),
            strong_turn_deg=float(args.strong_turn_deg),
            lateral_ratio_threshold=float(args.lateral_ratio_threshold),
            lateral_endpoint_m=float(args.lateral_endpoint_m),
            near_goal_m=near_goal_m,
            near_obstacle_m=float(args.near_obstacle_m),
            recovery_lateral_ratio=float(args.recovery_lateral_ratio),
        )
        rows.append(row)
        print(
            f"{row.path}: files={row.files_used}/{row.files_total} windows={row.windows} "
            f"turn_proxy={row.fraction('turn_rich_or_junction'):.3f} "
            f"near_goal_proxy={row.fraction('near_goal_or_stop'):.3f}",
            flush=True,
        )

    available_any = set().union(*(row.available_columns for row in rows))
    measurable = {
        "clean_teacher_success": True,
        "turn_rich_or_junction": True,
        "near_goal_or_stop": True,
        "recovery_or_correction": bool(_match_columns(available_any, METADATA_CANDIDATES["recovery"])),
        "near_obstacle_or_narrow": bool(
            _match_columns(available_any, METADATA_CANDIDATES["near_obstacle_distance"])
            or _match_columns(available_any, METADATA_CANDIDATES["collision"])
        ),
        "hard_negative_teacher_fix": bool(
            _match_columns(available_any, METADATA_CANDIDATES["model_rollout"])
            and _match_columns(available_any, METADATA_CANDIDATES["recovery"])
        ),
    }
    basis = {
        "clean_teacher_success": "pose proxy: non-special straight/teacher window",
        "turn_rich_or_junction": "pose proxy: max |dyaw|, lateral ratio, endpoint lateral",
        "near_goal_or_stop": "pose proxy unless goal/stop metadata exists",
        "recovery_or_correction": "metadata required; pose proxy is reported separately in dataset table",
        "near_obstacle_or_narrow": "metadata required",
        "hard_negative_teacher_fix": "metadata required",
    }

    comparison = []
    for key, target in TARGET_RANGES.items():
        source = "observed" if key in {"near_obstacle_or_narrow", "recovery_or_correction", "hard_negative_teacher_fix"} else "proxy"
        raw, weighted = _aggregate(rows, key, source=source)
        value: float | None = weighted if measurable[key] or source == "proxy" else None
        raw_value: float | None = raw if measurable[key] or source == "proxy" else None
        comparison.append(
            {
                "key": key,
                "name": DISPLAY_NAMES[key],
                "target_range": [target[0], target[1]],
                "raw_fraction": raw_value,
                "weighted_fraction": value,
                "status": _status(value, target, measurable[key] or source == "proxy"),
                "basis": basis[key],
                "measurable": measurable[key],
            }
        )

    total_windows = sum(row.windows for row in rows)
    numeric_all: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, values in row.numeric.items():
            numeric_all[key].extend(values)
    numeric_summary = {key: _percentiles(values) for key, values in sorted(numeric_all.items())}

    dataset_payloads = []
    for row in rows:
        dataset_payloads.append(
            {
                "path": row.path,
                "weight": row.weight,
                "files_used": row.files_used,
                "files_total": row.files_total,
                "episodes_used": row.episodes_used,
                "frames": row.frames,
                "windows": row.windows,
                "available_metadata_columns": sorted(
                    col
                    for cols in METADATA_CANDIDATES.values()
                    for col in _match_columns(row.available_columns, cols)
                ),
                "proxy_counts": dict(row.proxy),
                "observed_counts": dict(row.observed),
                "raw_sums": dict(row.raw_sums),
                "errors": row.errors,
            }
        )

    plot_arrays = {
        key: values[:200000]
        for key, values in numeric_all.items()
        if key in {"max_abs_dyaw", "lateral_ratio", "remaining_path"}
    }
    output = {
        "config": {
            "path": str(cfg_path.relative_to(PROJECT_ROOT) if cfg_path.is_relative_to(PROJECT_ROOT) else cfg_path),
            "data_kind": derive_data_kind(raw_cfg.get("datasets") or []),
            "action_horizon": int(raw_cfg.get("action_horizon", 16)),
            "traj_align_length_m": raw_cfg.get("traj_align_length_m"),
            "analyzed_target_path_length_m": target_m,
            "target_path_length_source": source_target_m,
            "max_window_frames": int(args.max_window_frames),
            "stride": int(args.stride),
        },
        "summary": {
            "total_windows": total_windows,
            "total_files_used": sum(row.files_used for row in rows),
            "total_files_available": sum(row.files_total for row in rows),
            "available_metadata_any": sorted(available_any),
        },
        "comparison": comparison,
        "datasets": dataset_payloads,
        "numeric_summary": numeric_summary,
    }

    _write_json(output_dir / "closed_loop_data_distribution.json", output)
    report = _markdown_report(config=args.config, output=output, target_m=target_m, source_target_m=source_target_m)
    (output_dir / "closed_loop_data_distribution.md").write_text(report, encoding="utf-8")
    if not args.no_plot:
        plot_output = dict(output)
        plot_output["numeric_arrays_for_plot"] = plot_arrays
        _plot(output_dir, plot_output)
    print(f"Wrote {output_dir / 'closed_loop_data_distribution.md'}", flush=True)
    print(f"Wrote {output_dir / 'closed_loop_data_distribution.json'}", flush=True)


if __name__ == "__main__":
    main()
