#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check action-derived vs state-derived absolute trajectories in the same episode.

This avoids comparing different dataset roots against each other. For each
backend, it uses one parquet episode and compares two representations of the
same trajectory:

* map: step-delta action accumulation vs observation.state chunk-anchor pose
* sharded: step-delta action accumulation vs observation.state chunk-anchor pose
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


def _map_delta_to_abs(delta: np.ndarray) -> np.ndarray:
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


def _map_state_to_local_abs(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    ref = states[0]
    dx = states[:, 0] - ref[0]
    dy = states[:, 1] - ref[1]
    theta = np.deg2rad(ref[3])
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    return np.column_stack([
        dx * cos_t + dy * sin_t,
        -dx * sin_t + dy * cos_t,
        states[:, 2] - ref[2],
        _wrap_yaw_deg(states[:, 3] - ref[3]),
    ])


def _sharded_action_to_abs(action_pose: np.ndarray) -> np.ndarray:
    action_pose = np.asarray(action_pose, dtype=np.float64)
    cur_pos = np.zeros(3, dtype=np.float64)
    cur_rot = Rotation.identity()
    out = []
    for pose in action_pose:
        local_pos = pose[:3]
        local_rot = Rotation.from_quat(pose[3:7])
        cur_pos = cur_pos + cur_rot.apply(local_pos)
        cur_rot = cur_rot * local_rot
        yaw = cur_rot.as_euler("ZYX", degrees=True)[0]
        out.append(np.concatenate([cur_pos.copy(), [_wrap_yaw_deg(yaw)]]))
    return np.asarray(out, dtype=np.float64)


def _sharded_state_to_local_abs(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    ref = states[0]
    ref_rot_inv = Rotation.from_quat(ref[3:7]).inv()
    rel_xyz = ref_rot_inv.apply(states[:, :3] - ref[:3])
    rel_rot = ref_rot_inv * Rotation.from_quat(states[:, 3:7])
    yaw = rel_rot.as_euler("ZYX", degrees=True)[:, 0]
    return np.column_stack([rel_xyz, _wrap_yaw_deg(yaw)])


def _load_same_trajectory(root: Path, backend: str, episode: int, step: int, horizon: int):
    df = pd.read_parquet(_episode_path(root, episode), columns=["observation.state", "action"])
    if step + horizon + 1 > len(df):
        raise ValueError(
            f"window exceeds episode length: step={step}, horizon={horizon}, len={len(df)}"
        )
    states = np.stack(df["observation.state"].iloc[step: step + horizon + 1].to_numpy())
    actions = np.stack(df["action"].iloc[step: step + horizon].to_numpy())
    if backend == "map":
        action_abs = _map_delta_to_abs(actions[:, :4])
        state_abs = _map_state_to_local_abs(states)[1:]
    elif backend == "sharded":
        action_abs = _sharded_action_to_abs(actions[:, :7])
        state_abs = _sharded_state_to_local_abs(states)[1:]
    else:
        raise ValueError(f"unknown backend: {backend}")
    return action_abs, state_abs, len(df)


def _yaw_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _wrap_yaw_deg(a - b)


def _plot(action_abs, state_abs, action_smooth, state_smooth, output: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_xyz_err = np.linalg.norm(action_abs[:, :3] - state_abs[:, :3], axis=1)
    raw_yaw_err = np.abs(_yaw_error_deg(action_abs[:, 3], state_abs[:, 3]))
    smooth_xyz_err = np.linalg.norm(action_smooth[:, :3] - state_smooth[:, :3], axis=1)
    smooth_yaw_err = np.abs(_yaw_error_deg(action_smooth[:, 3], state_smooth[:, 3]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(action_abs[:, 0], action_abs[:, 1], "o--", label="action-derived raw")
    axes[0].plot(state_abs[:, 0], state_abs[:, 1], "x--", label="state-derived raw")
    axes[0].plot(action_smooth[:, 0], action_smooth[:, 1], "-", label="action-derived smooth")
    axes[0].plot(state_smooth[:, 0], state_smooth[:, 1], "-", label="state-derived smooth")
    axes[0].set_title("XY")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(action_smooth[:, 3], label="action yaw")
    axes[1].plot(state_smooth[:, 3], label="state yaw")
    axes[1].set_title("Smoothed yaw")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(smooth_xyz_err, label="smooth xyz L2")
    axes[2].plot(smooth_yaw_err, label="smooth yaw abs")
    axes[2].set_title(
        "Error\n"
        f"raw xyz/yaw max={raw_xyz_err.max():.3g}/{raw_yaw_err.max():.3g}, "
        f"smooth xyz/yaw max={smooth_xyz_err.max():.3g}/{smooth_yaw_err.max():.3g}"
    )
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)


def _run_one(root: Path, backend: str, episode: int, step: int, horizon: int, target_points: int, output: Path):
    action_abs, state_abs, episode_len = _load_same_trajectory(
        root,
        backend,
        episode,
        step,
        horizon,
    )
    action_smooth = smooth_resample_xyz_yaw(
        np.vstack([np.zeros((1, 4), dtype=np.float64), action_abs]),
        target_points,
    )[1:]
    state_smooth = smooth_resample_xyz_yaw(
        np.vstack([np.zeros((1, 4), dtype=np.float64), state_abs]),
        target_points,
    )[1:]
    _plot(
        action_abs,
        state_abs,
        action_smooth,
        state_smooth,
        output,
        f"{backend}: episode={episode}, step={step}, horizon={horizon}, len={episode_len}\n{root}",
    )
    raw_xyz_err = np.linalg.norm(action_abs[:, :3] - state_abs[:, :3], axis=1)
    raw_yaw_err = np.abs(_yaw_error_deg(action_abs[:, 3], state_abs[:, 3]))
    smooth_xyz_err = np.linalg.norm(action_smooth[:, :3] - state_smooth[:, :3], axis=1)
    smooth_yaw_err = np.abs(_yaw_error_deg(action_smooth[:, 3], state_smooth[:, 3]))
    print(f"{backend}_saved_plot={output}")
    print(f"{backend}_raw_xyz_max={raw_xyz_err.max():.9g} raw_yaw_max={raw_yaw_err.max():.9g}")
    print(f"{backend}_smooth_xyz_max={smooth_xyz_err.max():.9g} smooth_yaw_max={smooth_yaw_err.max():.9g}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("map", "sharded", "both"), default="both")
    parser.add_argument("--map_root", default=str(DEFAULT_MAP_ROOT))
    parser.add_argument("--sharded_root", default=str(DEFAULT_SHARDED_ROOT))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--target_points", type=int, default=33)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "tools/data/outputs"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.backend in ("map", "both"):
        _run_one(
            Path(args.map_root),
            "map",
            args.episode,
            args.step,
            args.horizon,
            args.target_points,
            output_dir / f"same_traj_map_ep{args.episode}_step{args.step}.png",
        )
    if args.backend in ("sharded", "both"):
        _run_one(
            Path(args.sharded_root),
            "sharded",
            args.episode,
            args.step,
            args.horizon,
            args.target_points,
            output_dir / f"same_traj_sharded_ep{args.episode}_step{args.step}.png",
        )


if __name__ == "__main__":
    main()
