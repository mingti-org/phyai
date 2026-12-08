#!/usr/bin/env python3
"""Visualize concrete samples behind Enactive training spike / hard-batch dumps.

The ``enactive-training`` monitoring guide uses this script.

1. Read a ``training_diagnostics/spikes/step_*`` directory.
2. Join ``sample_meta.json`` with per-sample FM diagnostics in
   ``batch_summary.json``.
3. Re-open the original LeRobot episode and decode the understander input frames.
4. Plot input frames, raw local target trajectory, and the loss-space trajectory
   saved by the spike dump when available.

It is intentionally read-only. All output is written under
``<spike-dir>/sample_visualizations`` unless ``--output-dir`` is provided.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import enactive.data.trajectory.sharded  # noqa: F401 - register dataset types
from enactive.core.common.understander_sampling import sample_understander_indices
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.transforms.pose import (
    CanonicalSpatialTrajectoryTransform,
    TrajectoryRepresentationTransform,
    PoseConversionTransform,
    RelativePoseTransform,
)
from enactive.data.trajectory.sharded.transforms.interpolate import TrajectoryInterpolateTransform
from enactive.core.geometry.action import relative_action_to_trajectory


@dataclass
class SampleConfigContext:
    raw: dict[str, Any]
    path: Path | None
    history: dict[str, Any]


@dataclass
class SampleVizRecord:
    batch_index: int
    meta: dict[str, Any]
    loss_rel: float | None
    loss_abs: float | None
    loss_abs_scaled: float | None
    context_sub_mode: Any
    has_cot: Any
    has_future: Any
    future_tokens: Any
    lm_label: Any
    dump_action_xyzyaw: np.ndarray | None


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "item"


def _reason_tag(value: str, *, max_parts: int = 3) -> str:
    parts = [
        _safe_name(part.strip())
        for part in str(value).split(",")
        if part.strip() and "no_obvious" not in _safe_name(part.strip()).lower()
    ]
    if not parts:
        return "normal"
    return "__".join(parts[:max_parts])


def _resolve_path(path: str | Path | None) -> Path | None:
    if path is None or str(path) == "":
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _nested_float(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    try:
        value = float(current)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _dump_metric_value(spike_dir: Path, select_by: str) -> float | None:
    metrics = _read_json(spike_dir / "metrics.json", {})
    if not isinstance(metrics, dict):
        return None
    if select_by == "loss":
        return _nested_float(metrics, ("losses", "total_loss"))
    if select_by == "grad_clip":
        diagnostic = metrics.get("diagnostic_metrics")
        if not isinstance(diagnostic, dict):
            return None
        for key in (
            "diag/grad_clip_scale_est/trainer_global",
            "diag/grad_clip_scale_est",
        ):
            try:
                value = float(diagnostic.get(key))
            except (TypeError, ValueError):
                value = None
            if value is not None and math.isfinite(value):
                return value
    return None


def _select_spike_dir(training_output_dir: Path, select_by: str) -> Path:
    return _select_spike_dirs(training_output_dir, select_by, num_dumps=1)[0]


def _select_spike_dirs(training_output_dir: Path, select_by: str, num_dumps: int) -> list[Path]:
    spike_root = training_output_dir / "training_diagnostics" / "spikes"
    dirs = [p for p in spike_root.glob("step_*") if p.is_dir()]
    if not dirs:
        raise FileNotFoundError(f"No spike dirs under {spike_root}")
    limit = max(1, int(num_dumps))
    if select_by == "latest":
        return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]

    scored: list[tuple[float, Path]] = []
    for path in dirs:
        value = _dump_metric_value(path, select_by)
        if value is not None:
            scored.append((value, path))
    if not scored:
        raise RuntimeError(
            f"No spike dumps under {spike_root} contain metric for --select-by {select_by}. "
            "For grad_clip selection, enable low-clip hard-batch dumps in training diagnostics."
        )
    if select_by == "loss":
        return [
            path
            for _, path in sorted(scored, key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)[:limit]
        ]
    if select_by == "grad_clip":
        return [
            path
            for _, path in sorted(scored, key=lambda item: (item[0], -item[1].stat().st_mtime))[:limit]
        ]
    raise ValueError(f"Unsupported select_by: {select_by}")


def _load_sample_config(path: Path | None, model_path: Path) -> SampleConfigContext:
    from enactive.core.config.visual_memory import normalize_visual_memory_config

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else {}
    if not isinstance(raw, dict):
        raise ValueError(f"Data config must be a mapping: {path}")
    model = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict):
        raise ValueError(f"Model config must be a mapping: {model_path}")
    model = model.get("model", model)
    history = normalize_visual_memory_config(model.get("visual_memory")).get("history")
    if history is None or history["views"] != ["front"]:
        raise ValueError("Pose sample visualization requires explicit Model visual_memory.history with views=[front]")
    if (history.get("sampling") or {}).get("mode", "timestamp") == "timestamp":
        raise ValueError("Pose sample visualization requires frame/arc history sampling")
    return SampleConfigContext(raw=raw, path=path, history=history)


def _find_dataset_entry(raw_cfg: dict[str, Any], dataset_path: str | None) -> dict[str, Any] | None:
    target = _resolve_path(dataset_path)
    if target is None:
        return None
    for item in raw_cfg.get("datasets") or []:
        if not isinstance(item, dict):
            continue
        item_path = _resolve_path(item.get("path"))
        if item_path == target:
            return item
    return None


def _effective_traj_align_m(raw_cfg: dict[str, Any], entry: dict[str, Any] | None) -> float | None:
    if entry and entry.get("traj_align_length_m") is not None:
        return float(entry["traj_align_length_m"])
    if raw_cfg.get("traj_align_length_m") is not None:
        return float(raw_cfg["traj_align_length_m"])
    return None


def _action_horizon(raw_cfg: dict[str, Any], dump_action: np.ndarray | None) -> int:
    if raw_cfg.get("action_horizon") is not None:
        return int(raw_cfg["action_horizon"])
    if dump_action is not None and dump_action.ndim == 2:
        return int(dump_action.shape[0])
    return 16




def _loader_episode_arg(loader: LeRobotEpisodeLoader, meta: dict[str, Any]) -> int:
    """Resolve sample metadata to the compact episode row expected by the loader."""
    candidates = [
        meta.get("episode_index"),
        meta.get("trajectory_id"),
        meta.get("episode"),
    ]
    episode_indices = getattr(loader, "_episode_indices", np.asarray([], dtype=np.int64))
    for raw in candidates:
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        # sharded trajectory currently records the compact row index in sample_meta.
        if 0 <= value < len(episode_indices):
            return value
        # Some gr00t/LeRobot metadata records the actual stored episode id.
        matches = np.nonzero(episode_indices == value)[0]
        if matches.size:
            return int(matches[0])
    raise KeyError(f"Cannot resolve episode from sample_meta: {meta}")


def _video_keys(ep) -> list[str]:
    return [k for k in ep.keys() if isinstance(k, str) and k.startswith("video.")]


def _choose_front_key(ep, requested: str | None) -> str | None:
    keys = _video_keys(ep)
    if requested and requested in keys:
        return requested
    if "video.front" in keys:
        return "video.front"
    return keys[0] if keys else None


def _decode_video_frames(ep, key: str | None, indices: np.ndarray) -> np.ndarray | None:
    if key is None:
        return None
    try:
        return np.asarray(ep.frames(key, indices.astype(int).tolist()))
    except Exception:
        return None


def _compute_understander_indices(
    ep,
    step_index: int,
    *,
    sampling: dict[str, Any],
    count: int,
) -> np.ndarray:
    states = None
    if "observation.state" in ep.keys():
        safe_step = max(0, min(int(step_index), int(ep.length) - 1))
        states = ep.frames("observation.state", list(range(safe_step + 1)))
    return sample_understander_indices(
        current_index=int(step_index),
        max_length=int(ep.length),
        states=states,
        config=sampling,
        num_frames=count,
    )


def _quat_pose_to_local_actions(
    ep,
    step_index: int,
    *,
    raw_cfg: dict[str, Any],
    entry: dict[str, Any] | None,
    action_horizon: int,
    dump_action: np.ndarray | None,
    max_window_frames: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Return unnormalized local relative actions [H,4] from raw poses."""
    if "observation.state" not in ep.keys():
        return None, {"error": "missing observation.state"}

    dataset_type = str((entry or {}).get("dataset_type") or (entry or {}).get("config") or "")
    key_action_horizon = int((entry or {}).get("key_action_horizon") or 8)
    traj_align_m = _effective_traj_align_m(raw_cfg, entry)
    canonical_enabled = traj_align_m is not None and float(traj_align_m) >= 0.0
    if canonical_enabled:
        target_m = float(traj_align_m) if float(traj_align_m) > 0 else 1.5
        raw_indices = list(range(int(step_index), min(int(ep.length) - 1, int(step_index) + int(max_window_frames)) + 1))
    else:
        if "CONTINUOUS" in dataset_type:
            raw_window = action_horizon
        else:
            raw_window = key_action_horizon
        raw_indices = [max(0, min(int(i), int(ep.length) - 1)) for i in range(int(step_index), int(step_index) + raw_window + 1)]
        target_m = None

    if not raw_indices:
        raw_indices = [max(0, min(int(step_index), int(ep.length) - 1))]

    current = ep.frames("observation.state", [max(0, min(int(step_index), int(ep.length) - 1))])[:, :7]
    future = ep.frames("observation.state", raw_indices)[:, :7]
    sample = {"state": current, "action": future}

    try:
        RelativePoseTransform(trajectory_key="action", reference_key="state")(sample)
        PoseConversionTransform(["action", "state"], from_repr="xyz_quat_xyzw", to_repr="xyz_yaw_deg")(sample)
        if canonical_enabled:
            CanonicalSpatialTrajectoryTransform(
                action_key="action",
                past_action_key=None,
                action_horizon=action_horizon,
                target_path_length_m=float(target_m),
            )(sample)
        else:
            if "CONTINUOUS" not in dataset_type:
                TrajectoryInterpolateTransform(keys=["action"], target_points=action_horizon + 1)(sample)
            TrajectoryRepresentationTransform(
                key="action", repr="xyz_yaw_deg", trajectory_representation="step_delta",
            )(sample)
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}

    action = np.asarray(sample.get("action"), dtype=np.float64)
    info = {
        "raw_pose_indices": raw_indices,
        "dataset_type": dataset_type,
        "canonical_enabled": canonical_enabled,
        "target_path_length_m": target_m,
        "action_horizon": action_horizon,
    }
    if dump_action is not None:
        info["dump_action_shape"] = list(dump_action.shape)
    return action[:, :4], info


def _trajectory_xy(actions: np.ndarray | None, *, physical: bool) -> np.ndarray | None:
    if actions is None or actions.ndim != 2 or actions.shape[1] < 2:
        return None
    arr = np.asarray(actions[:, :4], dtype=np.float64)
    if physical and arr.shape[1] >= 4:
        base = np.zeros(4, dtype=np.float64)
        traj = relative_action_to_trajectory(base, arr[:, :4], degree=True)
        return np.vstack([base[:2], traj[:, :2]])
    xy = np.cumsum(arr[:, :2], axis=0)
    return np.vstack([np.zeros((1, 2), dtype=np.float64), xy])


def _action_stats(actions: np.ndarray | None, *, physical: bool) -> dict[str, Any]:
    if actions is None or actions.ndim != 2 or actions.shape[0] == 0:
        return {}
    arr = np.asarray(actions[:, : min(4, actions.shape[1])], dtype=np.float64)
    xy = _trajectory_xy(arr, physical=physical)
    step_xy = arr[:, :2] if arr.shape[1] >= 2 else np.zeros((arr.shape[0], 2), dtype=np.float64)
    path_xy_m = float(np.linalg.norm(step_xy, axis=1).sum()) if step_xy.size else 0.0
    endpoint_x = float(xy[-1, 0]) if xy is not None else None
    endpoint_y = float(xy[-1, 1]) if xy is not None else None
    lateral_ratio = None
    if endpoint_x is not None and endpoint_y is not None:
        lateral_ratio = float(abs(endpoint_y) / max(abs(endpoint_x), 1e-6))
    yaw = arr[:, 3] if arr.shape[1] >= 4 else np.asarray([], dtype=np.float64)
    max_abs_dyaw_deg = float(np.max(np.abs(yaw))) if yaw.size else 0.0
    flags: list[str] = []
    if lateral_ratio is not None and lateral_ratio > 0.5:
        flags.append("HIGH_LATERAL")
    if max_abs_dyaw_deg > 90:
        flags.append("YAW_JUMP_GT_90DEG")
    elif max_abs_dyaw_deg > 30:
        flags.append("TURN_GT_30DEG")
    if path_xy_m < 0.2:
        flags.append("VERY_SHORT_XY")
    return {
        "path_xy_m": path_xy_m,
        "endpoint_x_m": endpoint_x,
        "endpoint_y_m": endpoint_y,
        "lateral_ratio": lateral_ratio,
        "max_abs_dyaw_deg": max_abs_dyaw_deg,
        "flags": flags,
    }


def _loss_flags(record: SampleVizRecord) -> list[str]:
    flags: list[str] = []
    rel = record.loss_rel
    abs_scaled = record.loss_abs_scaled
    if isinstance(abs_scaled, (float, int)) and math.isfinite(float(abs_scaled)):
        if abs_scaled > 1.0:
            flags.append("AUX_ABS_SPIKE")
        elif abs_scaled > 0.3:
            flags.append("AUX_ABS_HIGH")
    if (
        isinstance(rel, (float, int))
        and isinstance(abs_scaled, (float, int))
        and math.isfinite(float(rel))
        and math.isfinite(float(abs_scaled))
        and float(abs_scaled) > max(0.2, 5.0 * float(rel))
    ):
        flags.append("AUX_ABS_DOMINANT")
    if isinstance(rel, (float, int)) and math.isfinite(float(rel)) and rel > 0.15:
        flags.append("FM_REL_HIGH")
    return flags


def _dedupe_flags(flags: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for flag in flags:
        if flag in seen:
            continue
        out.append(flag)
        seen.add(flag)
    return out


def _is_spike_diagnosis(diagnosis: str) -> bool:
    flags = {part.strip() for part in str(diagnosis).split(",")}
    return bool(flags.intersection({"AUX_ABS_SPIKE", "AUX_ABS_HIGH", "AUX_ABS_DOMINANT", "FM_REL_HIGH"}))


def _reason_text(diagnosis: str) -> str:
    explanations = {
        "AUX_ABS_SPIKE": "aux absolute-trajectory loss is very high",
        "AUX_ABS_HIGH": "aux absolute-trajectory loss is high",
        "AUX_ABS_DOMINANT": "aux absolute loss dominates FM relative loss",
        "FM_REL_HIGH": "FM relative loss is high",
        "HIGH_LATERAL": "trajectory has large lateral ratio",
        "YAW_JUMP_GT_90DEG": "yaw jump is suspiciously large",
        "TURN_GT_30DEG": "window contains a strong turn",
        "VERY_SHORT_XY": "short motion can amplify normalized loss",
    }
    parts = [part.strip() for part in str(diagnosis).split(",") if part.strip()]
    text = [explanations.get(part, part) for part in parts]
    if not text:
        return "no explicit sample-level spike reason"
    return "; ".join(text[:4])


def _brief_diagnosis(record: SampleVizRecord, raw_stats: dict[str, Any], dump_stats: dict[str, Any]) -> str:
    flags = _loss_flags(record)
    if not flags:
        return "no obvious single-sample anomaly"
    flags.extend(raw_stats.get("flags") or [])
    flags.extend(dump_stats.get("flags") or [])
    return ", ".join(_dedupe_flags(flags))


def _record_fast_diagnosis(record: SampleVizRecord) -> str:
    """Diagnose a sample before expensive episode/video decoding."""
    return _brief_diagnosis(record, {}, _action_stats(record.dump_action_xyzyaw, physical=False))


def _plot_trajectory(ax, actions: np.ndarray | None, title: str, *, physical: bool, color: str) -> None:
    xy = _trajectory_xy(actions, physical=physical)
    if xy is None:
        ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        return
    ax.plot(xy[:, 0], xy[:, 1], marker="o", markersize=2.5, linewidth=1.4, color=color)
    ax.scatter([xy[0, 0]], [xy[0, 1]], s=35, color="green", label="current")
    ax.scatter([xy[-1, 0]], [xy[-1, 1]], s=35, color="black", marker="*", label="end")
    ax.axhline(0.0, color="0.85", linewidth=0.8)
    ax.axvline(0.0, color="0.85", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def _plot_action_channels(ax, actions: np.ndarray | None, title: str) -> None:
    if actions is None or actions.ndim != 2:
        ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        return
    labels = ["dx", "dy", "dz", "dyaw"]
    for i in range(min(actions.shape[1], 4)):
        ax.plot(actions[:, i], marker=".", linewidth=1.0, label=labels[i])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def _plot_sample(
    *,
    record: SampleVizRecord,
    spike_dir: Path,
    output_dir: Path,
    data_ctx: SampleConfigContext,
    video_key: str | None,
    max_window_frames: int,
) -> dict[str, Any]:
    meta = record.meta
    dataset_path = _resolve_path(meta.get("dataset_path") or meta.get("path"))
    if dataset_path is None:
        raise ValueError(f"sample has no dataset_path: {meta}")
    loader = LeRobotEpisodeLoader(dataset_path)
    ep_arg = _loader_episode_arg(loader, meta)
    ep = loader.load_episode(ep_arg)
    step_index = int(meta.get("step_index") or meta.get("frame_idx") or 0)
    step_index = max(0, min(step_index, int(ep.length) - 1))

    entry = _find_dataset_entry(data_ctx.raw, meta.get("dataset_path") or meta.get("path"))
    action_horizon = _action_horizon(data_ctx.raw, record.dump_action_xyzyaw)
    understander_frames = data_ctx.history["num_frames"]
    understander_indices = _compute_understander_indices(
        ep, step_index, sampling=data_ctx.history["sampling"], count=understander_frames
    )
    front_key = _choose_front_key(ep, video_key)
    frames = _decode_video_frames(ep, front_key, understander_indices)

    current_view_keys = [k for k in ("video.front", "video.left", "video.right", "video.rear") if k in ep.keys()]
    current_views = {
        k: _decode_video_frames(ep, k, np.asarray([step_index], dtype=np.int64))
        for k in current_view_keys
    }

    raw_actions, raw_info = _quat_pose_to_local_actions(
        ep,
        step_index,
        raw_cfg=data_ctx.raw,
        entry=entry,
        action_horizon=action_horizon,
        dump_action=record.dump_action_xyzyaw,
        max_window_frames=max_window_frames,
    )
    ep.close()

    raw_stats = _action_stats(raw_actions, physical=True)
    dump_stats = _action_stats(record.dump_action_xyzyaw, physical=False)
    diagnosis = _brief_diagnosis(record, raw_stats, dump_stats)
    reason_tag = _reason_tag(diagnosis)

    source = str(meta.get("source") or dataset_path.name)
    stem = (
        f"sample_{record.batch_index:02d}__"
        f"{_safe_name(source)}__ep{meta.get('episode_index', meta.get('trajectory_id', 'na'))}"
        f"__step{step_index}__{reason_tag}"
    )
    png_path = output_dir / f"{stem}.png"

    nframes = int(frames.shape[0]) if isinstance(frames, np.ndarray) and frames.ndim == 4 else 0
    ncols = max(4, min(max(nframes, 1), 10))
    fig = plt.figure(figsize=(1.75 * ncols, 9.2))
    gs = fig.add_gridspec(4, ncols, height_ratios=[1.1, 0.75, 1.35, 1.0])

    title = (
        f"{spike_dir.name} | batch #{record.batch_index} | {source}\n"
        f"path={meta.get('dataset_path')} | ep={meta.get('episode_index', meta.get('trajectory_id'))} "
        f"step={step_index} | rel={record.loss_rel} abs_scaled={record.loss_abs_scaled} "
        f"abs={record.loss_abs} | spike_reason={diagnosis} | why={_reason_text(diagnosis)}\n"
        f"ctx={record.context_sub_mode} cot={record.has_cot} fut_tokens={record.future_tokens} "
        f"lm_label={record.lm_label}"
    )
    fig.suptitle(title, fontsize=10)

    for col in range(ncols):
        ax = fig.add_subplot(gs[0, col])
        if frames is not None and col < nframes:
            ax.imshow(frames[col])
            ax.set_title(f"understander[{col}]\nf={int(understander_indices[col])}", fontsize=7)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    for col in range(ncols):
        ax = fig.add_subplot(gs[1, col])
        if col < len(current_view_keys):
            key = current_view_keys[col]
            val = current_views.get(key)
            if isinstance(val, np.ndarray) and val.ndim == 4 and val.shape[0] > 0:
                ax.imshow(val[0])
                ax.set_title(key, fontsize=7)
            else:
                ax.text(0.5, 0.5, key, ha="center", va="center", fontsize=7)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_raw = fig.add_subplot(gs[2, : ncols // 2])
    _plot_trajectory(ax_raw, raw_actions, "raw local physical target trajectory", physical=True, color="#d62728")
    ax_dump = fig.add_subplot(gs[2, ncols // 2 :])
    _plot_trajectory(ax_dump, record.dump_action_xyzyaw, "dump action_xyzyaw cumsum (loss-space)", physical=False, color="#1f77b4")

    ax_ch_raw = fig.add_subplot(gs[3, : ncols // 2])
    _plot_action_channels(ax_ch_raw, raw_actions, "raw physical action channels")
    ax_ch_dump = fig.add_subplot(gs[3, ncols // 2 :])
    _plot_action_channels(ax_ch_dump, record.dump_action_xyzyaw, "dump action channels")

    stats_text = (
        f"raw path={raw_stats.get('path_xy_m', 0.0):.3f}m "
        f"end=({raw_stats.get('endpoint_x_m')}, {raw_stats.get('endpoint_y_m')}) "
        f"lat_ratio={raw_stats.get('lateral_ratio')} "
        f"max|dyaw|={raw_stats.get('max_abs_dyaw_deg', 0.0):.1f}deg\n"
        f"dump path={dump_stats.get('path_xy_m', 0.0):.3f} "
        f"lat_ratio={dump_stats.get('lateral_ratio')} "
        f"max|dyaw|={dump_stats.get('max_abs_dyaw_deg', 0.0):.1f}deg"
    )
    fig.text(0.5, 0.012, stats_text, ha="center", va="bottom", fontsize=8)

    fig.tight_layout(rect=(0, 0.025, 1, 0.875))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    return {
        "batch_index": record.batch_index,
        "source": source,
        "dataset_path": str(dataset_path),
        "episode_index": meta.get("episode_index"),
        "trajectory_id": meta.get("trajectory_id"),
        "step_index": step_index,
        "loss_rel": record.loss_rel,
        "loss_abs": record.loss_abs,
        "loss_abs_scaled": record.loss_abs_scaled,
        "context_sub_mode": record.context_sub_mode,
        "has_cot": record.has_cot,
        "has_future": record.has_future,
        "future_tokens": record.future_tokens,
        "lm_label": record.lm_label,
        "video_key": front_key,
        "understander_indices": understander_indices.astype(int).tolist(),
        "raw_action_info": raw_info,
        "raw_action_stats": raw_stats,
        "dump_action_stats": dump_stats,
        "diagnosis": diagnosis,
        "dump_action_available": record.dump_action_xyzyaw is not None,
        "png": str(png_path),
    }


def _records_from_spike(spike_dir: Path) -> tuple[list[SampleVizRecord], dict[str, Any]]:
    meta = _read_json(spike_dir / "sample_meta.json", [])
    batch = _read_json(spike_dir / "batch_summary.json", {})
    top = _read_json(spike_dir / "top_trajectories.json", [])
    if not isinstance(meta, list):
        raise ValueError(f"Expected list in {spike_dir / 'sample_meta.json'}")
    if not isinstance(batch, dict):
        batch = {}
    top_actions: dict[int, np.ndarray] = {}
    for item in top if isinstance(top, list) else []:
        if not isinstance(item, dict) or item.get("batch_index") is None:
            continue
        arr = np.asarray(item.get("action_xyzyaw"), dtype=np.float64)
        if arr.ndim == 2:
            top_actions[int(item["batch_index"])] = arr

    rel = batch.get("fm_loss_per_sample") or []
    abs_raw = batch.get("fm_loss_abs_per_sample") or []
    abs_scaled = batch.get("fm_loss_abs_scaled_per_sample") or []
    ctx = batch.get("context_sub_mode") or []
    has_cot = batch.get("context_has_cot") or []
    has_future = batch.get("context_has_future_tokens") or []
    future_tokens = batch.get("context_future_token_count") or []
    lm_label = batch.get("context_lm_label_enabled") or []

    records: list[SampleVizRecord] = []
    for i, item in enumerate(meta):
        if not isinstance(item, dict):
            item = {"source": str(item)}
        records.append(
            SampleVizRecord(
                batch_index=i,
                meta=item,
                loss_rel=float(rel[i]) if i < len(rel) and rel[i] is not None else None,
                loss_abs=float(abs_raw[i]) if i < len(abs_raw) and abs_raw[i] is not None else None,
                loss_abs_scaled=float(abs_scaled[i]) if i < len(abs_scaled) and abs_scaled[i] is not None else None,
                context_sub_mode=ctx[i] if i < len(ctx) else None,
                has_cot=has_cot[i] if i < len(has_cot) else None,
                has_future=has_future[i] if i < len(has_future) else None,
                future_tokens=future_tokens[i] if i < len(future_tokens) else None,
                lm_label=lm_label[i] if i < len(lm_label) else None,
                dump_action_xyzyaw=top_actions.get(i),
            )
        )
    return records, batch


def _rank_records(records: list[SampleVizRecord], mode: str, top_k: int) -> list[SampleVizRecord]:
    def val(rec: SampleVizRecord, key: str) -> float:
        out = getattr(rec, key)
        return float(out) if isinstance(out, (float, int)) and math.isfinite(float(out)) else float("-inf")

    if mode == "abs_scaled":
        return sorted(records, key=lambda r: val(r, "loss_abs_scaled"), reverse=True)[:top_k]
    if mode == "rel":
        return sorted(records, key=lambda r: val(r, "loss_rel"), reverse=True)[:top_k]

    selected: list[SampleVizRecord] = []
    seen: set[int] = set()
    for key in ("loss_abs_scaled", "loss_rel"):
        for rec in sorted(records, key=lambda r, k=key: val(r, k), reverse=True):
            if rec.batch_index in seen:
                continue
            selected.append(rec)
            seen.add(rec.batch_index)
            if len(selected) >= top_k:
                return selected
    return selected


def _write_report(output_dir: Path, spike_dir: Path, summaries: list[dict[str, Any]]) -> Path:
    report = output_dir / "index.md"
    lines = [
        "# Spike Sample Visualization",
        "",
        f"- spike: `{spike_dir}`",
        f"- samples: {len(summaries)}",
        "",
    ]
    for item in summaries:
        lines.extend(
            [
                f"## batch #{item['batch_index']} {item['source']}",
                "",
                f"- dataset: `{item['dataset_path']}`",
                f"- episode: `{item.get('episode_index')}` trajectory: `{item.get('trajectory_id')}` step: `{item.get('step_index')}`",
                f"- loss_rel: `{item.get('loss_rel')}` loss_abs_scaled: `{item.get('loss_abs_scaled')}` loss_abs: `{item.get('loss_abs')}`",
                f"- diagnosis: `{item.get('diagnosis')}`",
                f"- raw_action_stats: `{item.get('raw_action_stats')}`",
                f"- dump_action_stats: `{item.get('dump_action_stats')}`",
                f"- understander_indices: `{item.get('understander_indices')}`",
                f"- raw_action_info: `{item.get('raw_action_info')}`",
                "",
                f"![sample]({Path(item['png']).name})",
                "",
            ]
        )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spike-dir", type=Path, default=None, help="Specific training_diagnostics/spikes/step_* directory.")
    parser.add_argument(
        "--training-output-dir",
        type=Path,
        default=None,
        help="Training output dir; used with --select-by when --spike-dir is omitted.",
    )
    parser.add_argument(
        "--select-by",
        choices=["latest", "loss", "grad_clip"],
        default="latest",
        help="How to choose a dump from --training-output-dir when --spike-dir is omitted.",
    )
    parser.add_argument("--data-config", type=Path, default=None, help="Optional Data YAML used to reconstruct the target trajectory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Default: <spike-dir>/sample_visualizations.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of samples to visualize.")
    parser.add_argument(
        "--num-dumps",
        type=int,
        default=1,
        help="Number of spike dump directories to visualize when --spike-dir is omitted.",
    )
    parser.add_argument("--sort-by", choices=["both", "abs_scaled", "rel"], default="both", help="How to choose hard samples from the spike batch.")
    parser.add_argument(
        "--require-sample-reason",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only render samples with an explicit loss-side spike reason. Use for stable spike archives, not normal comparison galleries.",
    )
    parser.add_argument("--model-config", type=Path, required=True, help="Resolved Model YAML or checkpoint config.json owning visual history.")
    parser.add_argument("--video-key", default="video.front", help="Preferred video key for understander frames.")
    parser.add_argument("--max-window-frames", type=int, default=128, help="Raw future pose window for canonical trajectory reconstruction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.spike_dir is None:
        if args.training_output_dir is None:
            raise SystemExit("error: --training-output-dir is required when --spike-dir is omitted")
        root = args.training_output_dir
        try:
            spike_dirs = _select_spike_dirs(root, args.select_by, args.num_dumps)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(f"error: {exc}") from None
    else:
        spike_dirs = [args.spike_dir]

    for spike_dir in spike_dirs:
        _visualize_spike_dir(spike_dir=spike_dir, args=args)


def _visualize_spike_dir(*, spike_dir: Path, args: argparse.Namespace) -> None:
    spike_dir = spike_dir.resolve()
    if not spike_dir.is_dir():
        raise FileNotFoundError(f"Spike dir not found: {spike_dir}")

    output_dir = args.output_dir or (spike_dir / "sample_visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_ctx = _load_sample_config(args.data_config, args.model_config)
    records, _ = _records_from_spike(spike_dir)
    selected = _rank_records(records, args.sort_by, max(1, int(args.top_k)))
    understander_frames = data_ctx.history["num_frames"]

    summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for rec in selected:
        try:
            if args.require_sample_reason and not _is_spike_diagnosis(_record_fast_diagnosis(rec)):
                continue
            summaries.append(
                _plot_sample(
                    record=rec,
                    spike_dir=spike_dir,
                    output_dir=output_dir,
                    data_ctx=data_ctx,
                    video_key=args.video_key,
                    max_window_frames=args.max_window_frames,
                )
            )
        except Exception as exc:
            errors.append({"batch_index": str(rec.batch_index), "error": f"{type(exc).__name__}: {exc}"})

    summary = {
        "spike_dir": str(spike_dir),
        "select_by": args.select_by,
        "data_config": str(args.data_config) if args.data_config else None,
        "sort_by": args.sort_by,
        "top_k": int(args.top_k),
        "visual_history": data_ctx.history,
        "understander_frames": understander_frames,
        "samples": summaries,
        "errors": errors,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = _write_report(output_dir, spike_dir, summaries)
    print(f"Spike: {spike_dir}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved report:  {report_path}")
    for item in summaries:
        print(f"Saved sample #{item['batch_index']}: {item['png']}")
    if errors:
        print("Errors:")
        for err in errors:
            print(f"  batch #{err['batch_index']}: {err['error']}")


if __name__ == "__main__":
    main()
