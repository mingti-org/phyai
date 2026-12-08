#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot map delta-accumulated trajectory vs sharded state-relative trajectory.

This script checks the question: does "delta accumulation" and "state pose
relative-to-current" produce the same local absolute trajectory for the current
VLN-CE data files?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.common.trajectory_ops import smooth_resample_xyz_yaw  # noqa: E402


DEFAULT_MAP_ROOT = PROJECT_ROOT / "datasets/InternData-N1/exp/VLN-CE-r2r"
DEFAULT_SHARDED_ROOT = PROJECT_ROOT / "datasets/upload/125cm_30deg/VLN-CE-r2r"


def _episode_path(root: Path, episode: int) -> Path:
    matches = sorted(root.glob(f"data/*/episode_{episode:06d}.parquet"))
    if not matches:
        raise FileNotFoundError(f"episode_{episode:06d}.parquet not found under {root}")
    return matches[0]


def _wrap_yaw_deg(yaw: np.ndarray) -> np.ndarray:
    return (yaw + 180.0) % 360.0 - 180.0


def _delta_to_abs(delta: np.ndarray) -> np.ndarray:
    delta = np.asarray(delta, dtype=np.float64)
    dx, dy, dz, dyaw = delta[:, 0], delta[:, 1], delta[:, 2], delta[:, 3]
    yaw_raw = np.cumsum(dyaw)
    yaw_prev = np.concatenate([[0.0], yaw_raw[:-1]])
    theta = np.deg2rad(yaw_prev)
    gx = dx * np.cos(theta) - dy * np.sin(theta)
    gy = dx * np.sin(theta) + dy * np.cos(theta)
    return np.column_stack([
        np.cumsum(gx),
        np.cumsum(gy),
        np.cumsum(dz),
        _wrap_yaw_deg(yaw_raw),
    ])


def _state_window_to_local_abs(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    ref = states[0]
    ref_pos = ref[:3]
    ref_rot_inv = Rotation.from_quat(ref[3:7]).inv()
    rel_xyz = ref_rot_inv.apply(states[:, :3] - ref_pos)
    rel_rot = ref_rot_inv * Rotation.from_quat(states[:, 3:7])
    yaw = rel_rot.as_euler("ZYX", degrees=True)[:, 0]
    return np.column_stack([rel_xyz, _wrap_yaw_deg(yaw)])


def _load_map_raw(root: Path, episode: int, step: int, horizon: int) -> np.ndarray:
    df = pd.read_parquet(_episode_path(root, episode), columns=["action"])
    if step + horizon > len(df):
        raise ValueError(f"map window exceeds episode length: step={step}, horizon={horizon}, len={len(df)}")
    actions = np.stack(df["action"].iloc[step: step + horizon].to_numpy())
    return _delta_to_abs(actions[:, :4])


def _load_sharded_raw(root: Path, episode: int, step: int, horizon: int) -> np.ndarray:
    df = pd.read_parquet(_episode_path(root, episode), columns=["observation.state"])
    if step + horizon + 1 > len(df):
        raise ValueError(f"enactive window exceeds episode length: step={step}, horizon={horizon}, len={len(df)}")
    states = np.stack(df["observation.state"].iloc[step: step + horizon + 1].to_numpy())
    return _state_window_to_local_abs(states)


def _yaw_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _wrap_yaw_deg(a - b)


def _plot(map_raw, sharded_raw, map_smooth, sharded_smooth, output: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz_err = np.linalg.norm(map_smooth[:, :3] - sharded_smooth[:, :3], axis=1)
    yaw_err = np.abs(_yaw_error_deg(map_smooth[:, 3], sharded_smooth[:, 3]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    ax.plot(map_raw[:, 0], map_raw[:, 1], "o--", label="map raw delta->abs")
    ax.plot(sharded_raw[:, 0], sharded_raw[:, 1], "o--", label="enactive raw state->relative")
    ax.plot(map_smooth[:, 0], map_smooth[:, 1], "-", label="map smoothed")
    ax.plot(sharded_smooth[:, 0], sharded_smooth[:, 1], "-", label="enactive smoothed")
    ax.set_title("XY trajectory")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(map_smooth[:, 3], label="map yaw")
    ax.plot(sharded_smooth[:, 3], label="enactive yaw")
    ax.set_title("Yaw after smoothing")
    ax.set_xlabel("resampled index")
    ax.set_ylabel("deg")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(xyz_err, label="xyz L2")
    ax.plot(yaw_err, label="abs yaw diff")
    ax.set_title(
        "Error\n"
        f"xyz mean/max={xyz_err.mean():.4g}/{xyz_err.max():.4g}, "
        f"yaw mean/max={yaw_err.mean():.4g}/{yaw_err.max():.4g}"
    )
    ax.set_xlabel("resampled index")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map_root", default=str(DEFAULT_MAP_ROOT))
    parser.add_argument("--sharded_root", default=str(DEFAULT_SHARDED_ROOT))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--target_points", type=int, default=33)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "tools/data/outputs/abs_traj_backend_comparison.png"),
    )
    args = parser.parse_args()

    map_root = Path(args.map_root)
    sharded_root = Path(args.sharded_root)
    output = Path(args.output)

    map_raw = _load_map_raw(map_root, args.episode, args.step, args.horizon)
    sharded_raw = _load_sharded_raw(sharded_root, args.episode, args.step, args.horizon)

    map_path = np.vstack([np.zeros((1, 4), dtype=np.float64), map_raw])
    sharded_path = sharded_raw
    map_smooth = smooth_resample_xyz_yaw(map_path, args.target_points)[1:]
    sharded_smooth = smooth_resample_xyz_yaw(sharded_path, args.target_points)[1:]

    title = (
        f"episode={args.episode}, step={args.step}, horizon={args.horizon}\n"
        f"map={map_root}\n"
        f"sharded={sharded_root}"
    )
    _plot(map_raw, sharded_raw, map_smooth, sharded_smooth, output, title)

    xyz_err = np.linalg.norm(map_smooth[:, :3] - sharded_smooth[:, :3], axis=1)
    yaw_err = np.abs(_yaw_error_deg(map_smooth[:, 3], sharded_smooth[:, 3]))
    print(f"saved_plot={output}")
    print(f"map_raw_shape={map_raw.shape} sharded_raw_shape={sharded_raw.shape}")
    print(f"xyz_err_mean={xyz_err.mean():.6f} xyz_err_max={xyz_err.max():.6f}")
    print(f"yaw_err_mean={yaw_err.mean():.6f} yaw_err_max={yaw_err.max():.6f}")


if __name__ == "__main__":
    main()
