#!/usr/bin/env python3
"""Plot Enactive horizon trajectory to Habitat discrete-action bridge."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from enactive.data.dagger.collector import _relative_trajectory_from_actions
from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.runtime.simulator.habitat import HabitatAdapter


ACTION_NAME = {
    0: "STOP",
    1: "FWD",
    2: "LEFT",
    3: "RIGHT",
}


def parse_actions(text: str) -> list[int]:
    actions = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    for action in actions:
        if action not in ACTION_NAME:
            raise ValueError(f"Unsupported Habitat action: {action}")
    return actions


def load_trajectory(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("trajectory", "pred_traj_4d", "teacher_action_chunk", "student_action_chunk"):
                if key in payload:
                    payload = payload[key]
                    break
        arr = np.asarray(payload, dtype=np.float32)
    else:
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                try:
                    rows.append([float(x) for x in row[:4]])
                except ValueError:
                    continue
        arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Trajectory must be shaped [N,4+], got {arr.shape}")
    return arr[:, :4]


def discrete_exec_trajectory(actions: list[int], *, positive_yaw_action: int = 2) -> np.ndarray:
    pose = np.zeros(4, dtype=np.float32)
    poses = [pose.copy()]
    for action in actions:
        if action == 1:
            yaw = np.deg2rad(float(pose[3]))
            pose[0] += 0.25 * np.cos(yaw)
            pose[1] += 0.25 * np.sin(yaw)
        elif action == 2:
            pose[3] += 15.0 if positive_yaw_action == 2 else -15.0
        elif action == 3:
            pose[3] += 15.0 if positive_yaw_action == 3 else -15.0
        pose[3] = (float(pose[3]) + 180.0) % 360.0 - 180.0
        poses.append(pose.copy())
    return np.asarray(poses, dtype=np.float32)


def trajectory_from_actions(actions: list[int], horizon: int) -> np.ndarray:
    chunk = _relative_trajectory_from_actions(actions, horizon, positive_yaw_action=HabitatAdapter.positive_yaw_action)
    traj = relative_action_to_trajectory(np.array([0, 0, 0, 0], dtype=np.float32), chunk, degree=True)
    return traj.astype(np.float32)


def full_prediction_trajectory(args: argparse.Namespace) -> tuple[np.ndarray, str]:
    if args.trajectory:
        arr = load_trajectory(Path(args.trajectory))
        source = str(args.trajectory)
    else:
        arr = trajectory_from_actions(parse_actions(args.actions), args.horizon)
        source = f"actions:{args.actions}"

    if arr.shape[0] > args.horizon:
        arr = arr[: args.horizon]
    elif arr.shape[0] < args.horizon:
        pad = arr[-1:].repeat(args.horizon - arr.shape[0], axis=0) if arr.shape[0] else np.zeros((args.horizon, 4), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    return np.concatenate([np.zeros((1, 4), dtype=np.float32), arr], axis=0), source


def draw_yaw_arrows(ax, traj: np.ndarray, *, color: str, label: str, every: int = 1) -> None:
    if len(traj) == 0:
        return
    pts = traj[::every]
    yaw = np.deg2rad(pts[:, 3])
    ax.quiver(
        pts[:, 0],
        pts[:, 1],
        np.cos(yaw),
        np.sin(yaw),
        color=color,
        alpha=0.5,
        angles="xy",
        scale_units="xy",
        scale=12,
        width=0.004,
        label=label,
    )


def annotate_points(ax, traj: np.ndarray, *, color: str, label_base: str) -> None:
    for idx, pose in enumerate(traj):
        ax.text(float(pose[0]), float(pose[1]), f"{label_base}{idx}", fontsize=6, color=color)


def heading_from_xy(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    delta = np.diff(xy, axis=0, append=xy[-1:])
    if len(delta) > 1:
        delta[-1] = delta[-2]
    yaw = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    return ((yaw + 180.0) % 360.0 - 180.0).astype(np.float32)


def xy_to_traj(x: np.ndarray, y: np.ndarray, *, yaw: np.ndarray | None = None) -> np.ndarray:
    xy = np.stack([x, y], axis=1).astype(np.float32)
    if yaw is None:
        yaw = heading_from_xy(xy)
    z = np.zeros((xy.shape[0], 1), dtype=np.float32)
    return np.concatenate([xy, z, np.asarray(yaw, dtype=np.float32).reshape(-1, 1)], axis=1)


def rich_horizon16_cases(horizon: int) -> list[tuple[str, np.ndarray]]:
    t = np.linspace(0.0, 1.0, horizon, dtype=np.float32)
    cases: list[tuple[str, np.ndarray]] = []

    cases.append(("straight", xy_to_traj(0.25 * np.arange(1, horizon + 1, dtype=np.float32), np.zeros(horizon, dtype=np.float32))))

    x = 2.0 * t
    y = 0.75 * np.sin(2.0 * np.pi * t)
    cases.append(("s_curve", xy_to_traj(x, y)))

    pts = np.asarray([[0.0, 0.0], [0.75, 0.0], [0.75, 0.75], [1.5, 0.75], [1.5, 1.25]], dtype=np.float32)
    seg_t = np.linspace(0, len(pts) - 1, horizon + 1, dtype=np.float32)[1:]
    low = np.floor(seg_t).astype(int)
    high = np.clip(low + 1, 0, len(pts) - 1)
    alpha = (seg_t - low).reshape(-1, 1)
    poly = pts[low] * (1 - alpha) + pts[high] * alpha
    cases.append(("polyline_turns", xy_to_traj(poly[:, 0], poly[:, 1])))

    yaw = np.linspace(15.0, 240.0, horizon, dtype=np.float32)
    cases.append(("in_place_rotation", xy_to_traj(np.zeros(horizon, dtype=np.float32), np.zeros(horizon, dtype=np.float32), yaw=yaw)))

    theta = np.linspace(np.pi / 10.0, 1.85 * np.pi, horizon, dtype=np.float32)
    r = 0.65
    cases.append(("circle_like", xy_to_traj(r * np.cos(theta) - r, r * np.sin(theta))))

    theta = np.linspace(0.05, np.pi / 2.0, horizon, dtype=np.float32)
    cases.append(("left_arc", xy_to_traj(1.2 * np.sin(theta), 1.2 * (1.0 - np.cos(theta)))))

    theta = np.linspace(0.05, -np.pi / 2.0, horizon, dtype=np.float32)
    cases.append(("right_arc", xy_to_traj(1.2 * np.sin(-theta), -1.2 * (1.0 - np.cos(theta)))))

    x = np.linspace(0.15, 2.2, horizon, dtype=np.float32)
    y = np.where(np.arange(horizon) % 2 == 0, 0.18, -0.18).astype(np.float32)
    cases.append(("zigzag_jitter", xy_to_traj(x, y)))

    x = np.concatenate([np.linspace(0.2, 1.2, horizon // 2), np.linspace(1.0, 0.15, horizon - horizon // 2)]).astype(np.float32)
    y = np.zeros(horizon, dtype=np.float32)
    cases.append(("forward_then_back", xy_to_traj(x, y)))

    x = np.concatenate([np.linspace(0.2, 0.8, 5), np.full(horizon - 5, 0.8)]).astype(np.float32)
    y = np.zeros(horizon, dtype=np.float32)
    yaw = np.concatenate([np.zeros(5), np.linspace(0.0, -150.0, horizon - 5)]).astype(np.float32)
    cases.append(("short_walk_then_turn", xy_to_traj(x, y, yaw=yaw)))

    return cases


def draw_bridge_on_axis(ax, pred_full: np.ndarray, converted_actions: list[int], *, title: str, horizon: int) -> dict:
    exec_full = discrete_exec_trajectory(converted_actions, positive_yaw_action=HabitatAdapter.positive_yaw_action)
    ax.plot(pred_full[:, 0], pred_full[:, 1], "o-", color="tab:blue", linewidth=1.6, markersize=3, label="continuous")
    ax.plot(exec_full[:, 0], exec_full[:, 1], "x--", color="tab:red", linewidth=1.5, markersize=4, label="discrete_exec")
    draw_yaw_arrows(ax, pred_full, color="tab:blue", label="continuous_yaw", every=max(1, horizon // 4))
    draw_yaw_arrows(ax, exec_full, color="tab:red", label="discrete_yaw", every=max(1, len(exec_full) // 6))
    ax.scatter(pred_full[0, 0], pred_full[0, 1], c="green", marker="^", s=50, zorder=5)
    ax.scatter(pred_full[-1, 0], pred_full[-1, 1], c="tab:blue", marker="*", s=70, zorder=5)
    ax.scatter(exec_full[-1, 0], exec_full[-1, 1], c="tab:red", marker="X", s=55, zorder=5)
    action_prefix = ",".join(str(a) for a in converted_actions[:8])
    if len(converted_actions) > 8:
        action_prefix += ",..."
    if not action_prefix:
        action_prefix = "empty"
    ax.set_title(f"{title}\nactions={len(converted_actions)} [{action_prefix}]", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    return {
        "title": title,
        "converted_actions": converted_actions,
        "converted_action_names": [ACTION_NAME[a] for a in converted_actions],
        "continuous_end_xyzyaw": pred_full[-1].astype(float).tolist(),
        "discrete_end_xyzyaw": exec_full[-1].astype(float).tolist(),
    }


def plot_panel(args: argparse.Namespace) -> dict:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = HabitatAdapter(debug_dir_fallback=output.parent)
    cases = rich_horizon16_cases(args.horizon)
    fig, axes = plt.subplots(2, 5, figsize=(24, 9))
    summaries = []
    for ax, (title, traj) in zip(axes.reshape(-1), cases):
        pred_full = np.concatenate([np.zeros((1, 4), dtype=np.float32), traj[: args.horizon]], axis=0)
        converted_actions = adapter.trajectory_to_actions(pred_full, max_actions=args.horizon)
        summaries.append(draw_bridge_on_axis(ax, pred_full, converted_actions, title=title, horizon=args.horizon))
    handles, labels = axes.reshape(-1)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10)
    fig.suptitle("Enactive horizon16 continuous trajectory -> Habitat discrete action bridge sanity panel", fontsize=15)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(output, dpi=170)
    plt.close(fig)
    summary = {
        "output": str(output),
        "horizon": int(args.horizon),
        "num_cases": len(summaries),
        "cases": summaries,
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def plot_bridge(args: argparse.Namespace) -> dict:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    pred_full, source = full_prediction_trajectory(args)
    adapter = HabitatAdapter(debug_dir_fallback=output.parent)
    converted_actions = adapter.trajectory_to_actions(pred_full, max_actions=args.horizon)
    exec_full = discrete_exec_trajectory(converted_actions, positive_yaw_action=adapter.positive_yaw_action)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(pred_full[:, 0], pred_full[:, 1], "o-", color="tab:blue", linewidth=2, markersize=4, label=f"16-horizon continuous trajectory ({len(pred_full)-1} steps)")
    ax.plot(exec_full[:, 0], exec_full[:, 1], "x--", color="tab:red", linewidth=2, markersize=6, label=f"Habitat discrete execution ({len(converted_actions)} actions)")
    draw_yaw_arrows(ax, pred_full, color="tab:blue", label="continuous yaw", every=max(1, args.horizon // 8))
    draw_yaw_arrows(ax, exec_full, color="tab:red", label="discrete yaw", every=1)
    annotate_points(ax, pred_full, color="tab:blue", label_base="p")
    annotate_points(ax, exec_full, color="tab:red", label_base="d")

    ax.scatter(pred_full[0, 0], pred_full[0, 1], c="green", marker="^", s=120, label="start", zorder=5)
    ax.scatter(pred_full[-1, 0], pred_full[-1, 1], c="tab:blue", marker="*", s=160, label="continuous end", zorder=5)
    ax.scatter(exec_full[-1, 0], exec_full[-1, 1], c="tab:red", marker="X", s=140, label="discrete end", zorder=5)
    action_text = ",".join(f"{a}:{ACTION_NAME[a]}" for a in converted_actions)
    ax.set_title(f"Enactive trajectory -> Habitat actions\nsource={source}\nconverted={action_text}", fontsize=10)
    ax.set_xlabel("local x / forward meters")
    ax.set_ylabel("local y / left meters")
    ax.grid(True, alpha=0.35)
    ax.axis("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)

    summary = {
        "output": str(output),
        "source": source,
        "horizon": int(args.horizon),
        "converted_actions": converted_actions,
        "converted_action_names": [ACTION_NAME[a] for a in converted_actions],
        "continuous_end_xyzyaw": pred_full[-1].astype(float).tolist(),
        "discrete_end_xyzyaw": exec_full[-1].astype(float).tolist(),
    }
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/eval/analysis/habitat_action_bridge/h16_bridge_panel.png")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--actions", default="1,3,1,2,1", help="Comma-separated Habitat actions used to synthesize a 16-horizon trajectory.")
    parser.add_argument("--trajectory", default=None, help="Optional JSON/CSV trajectory in Enactive model frame [x,y,z,yaw] rows. If omitted, --actions generates the trajectory.")
    parser.add_argument("--single", action="store_true", help="Plot one trajectory instead of the default 10-case panel.")
    args = parser.parse_args()
    result = plot_bridge(args) if args.single or args.trajectory else plot_panel(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
