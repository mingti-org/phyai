"""VLN_CE datatype 正确性验证 — 使用注册的完整 pipeline，生成 GIF。

直接使用 registry 中 VLN_CE 的 train_extractor + train_transforms（含
RelativePose → PoseConversion → Interpolate → ConsecutiveDelta →
VideoAugment → SaveRaw → Normalize → AssembleCollator）。

从 AssembleCollatorTransform 输出的 BatchFeature 中提取数据，
对 action 做 denormalize 还原 body-frame delta，再重建轨迹。

Usage:
    python tools/data/visualize_vln_ce_pipeline.py --steps 50 --fps 4
"""

from __future__ import annotations

import argparse
import textwrap

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

# ── sharded trajectory imports ────────────────────────────────────────────────
import enactive.data.trajectory.sharded.data_types  # noqa: F401  (trigger registration)
from enactive.data.trajectory.sharded.dataset import ShardedEpisodeDataset
from enactive.data.trajectory.sharded import build_dataset


# ── BatchFeature → visualization data extraction ─────────────────────

def extract_viz_data(sample, ds: ShardedEpisodeDataset) -> dict:
    """从 AssembleCollatorTransform 输出的 BatchFeature 提取可视化所需数据。

    处理流程:
      generator_images:  (1,8,3,224,224) float → permute → clip → uint8 (8,224,224,3)
      action:       (1,32,32) normalized → [:,:,:4] → denorm(q99) → (32,4) raw deltas
      past_actions: (1,32,4) raw (SaveRawFieldsTransform 在 norm 前保存) → (32,4)
      understander_goal:    (4,) xyz_yaw_deg raw
      instruction:  str
    """
    # -- Video: (1,8,3,H,W) float → (8,H,W,3) uint8 --
    generator_images = sample["generator_images"]
    if isinstance(generator_images, torch.Tensor):
        generator_images = generator_images.numpy()
    imgs = generator_images[0]  # (8, 3, H, W)
    imgs = np.transpose(imgs, (0, 2, 3, 1))  # (8, H, W, 3)
    imgs = np.clip(imgs, 0, 255).astype(np.uint8)

    # -- Future action: (1,32,32) normalized → denorm → (32,4) raw deltas --
    action_padded = sample["action_input"]["action"]
    if isinstance(action_padded, torch.Tensor):
        action_padded = action_padded.numpy()
    action_norm = action_padded[0, :, :4]  # (32, 4) normalized
    action_raw = ds.denormalize("action", action_norm)  # (32, 4) raw deltas

    # -- Past action: (1,32,4) raw --
    past_actions = sample["action_input"]["past_actions"]
    if isinstance(past_actions, torch.Tensor):
        past_actions = past_actions.numpy()
    past_raw = past_actions[0]  # (32, 4) raw deltas

    # -- Goal: (4,) xyz_yaw_deg --
    goal = sample["understander_goal"]
    if isinstance(goal, torch.Tensor):
        goal = goal.numpy()
    goal = goal.flatten()[:4]

    # -- Instruction --
    instruction = sample.get("instruction", "")
    if isinstance(instruction, list):
        instruction = instruction[0] if instruction else ""

    return {
        "video_hist": imgs,           # (8, H, W, 3) uint8
        "video": imgs[-1],            # (H, W, 3) uint8, current frame
        "action": action_raw,         # (32, 4) raw body-frame deltas
        "past_action": past_raw,      # (32, 4) raw body-frame deltas
        "goal_pose": goal,            # (4,) xyz_yaw_deg
        "instruction": instruction,
    }


# ── delta → trajectory reconstruction ──────────────────────────────────

def deltas_to_trajectory(deltas: np.ndarray) -> np.ndarray:
    """Body-frame deltas (N,4) → trajectory (N+1, 4), starting at [0,0,0,0].

    deltas columns: [dx_local, dy_local, dz, dyaw_deg]
    """
    N = len(deltas)
    traj = np.zeros((N + 1, 4))
    for i in range(N):
        dx, dy, dz, dyaw = deltas[i]
        theta = np.deg2rad(traj[i, 3])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        traj[i + 1, 0] = traj[i, 0] + dx * cos_t - dy * sin_t
        traj[i + 1, 1] = traj[i, 1] + dx * sin_t + dy * cos_t
        traj[i + 1, 2] = traj[i, 2] + dz
        traj[i + 1, 3] = (traj[i, 3] + dyaw + 180.0) % 360.0 - 180.0
    return traj


def reconstruct_past_trajectory(past_deltas: np.ndarray) -> np.ndarray:
    """Past deltas (oldest→current) → trajectory ending at [0,0,0,0].

    past_action deltas 沿 oldest→current 方向累积。从 [0,0,0,0] 出发重建后
    平移 x,y,z 使末端点 = [0,0,0,0]（当前位姿）。
    """
    raw = deltas_to_trajectory(past_deltas)
    raw[:, 0] -= raw[-1, 0]
    raw[:, 1] -= raw[-1, 1]
    raw[:, 2] -= raw[-1, 2]
    return raw


# ── plotting ───────────────────────────────────────────────────────────

C_PAST = "#3B82F6"
C_PAST_LIGHT = "#93C5FD"
C_FUTURE = "#EF4444"
C_FUTURE_LIGHT = "#FCA5A5"
C_GOAL = "#22C55E"
C_CURRENT = "#111827"


def _traj_extent(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 1.0
    span_x = pts[:, 0].max() - pts[:, 0].min()
    span_y = pts[:, 1].max() - pts[:, 1].min()
    return max(np.hypot(span_x, span_y), 0.1)


def draw_trajectory(ax, traj, color, color_light, label, arrow_every=4,
                    arrow_scale=1.0):
    n = len(traj)
    for i in range(n - 1):
        alpha = 0.3 + 0.7 * (i / max(n - 2, 1))
        ax.plot(traj[i:i + 2, 0], traj[i:i + 2, 1],
                color=color, linewidth=2.0, alpha=alpha, zorder=3)
    ax.scatter(traj[-1, 0], traj[-1, 1], s=30, color=color,
               edgecolors="white", linewidths=0.5, zorder=6)
    ax.scatter([], [], s=40, color=color, label=label)
    arrow_len = 0.03 * arrow_scale
    for i in range(0, n, arrow_every):
        yaw_rad = np.deg2rad(traj[i, 3])
        dx = arrow_len * np.cos(yaw_rad)
        dy = arrow_len * np.sin(yaw_rad)
        alpha = 0.4 + 0.6 * (i / max(n - 1, 1))
        ax.annotate("", xy=(traj[i, 0] + dx, traj[i, 1] + dy),
                    xytext=(traj[i, 0], traj[i, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=color_light,
                                    lw=1.0, alpha=alpha),
                    zorder=5)


def render_frame(viz: dict, step_num: int) -> np.ndarray:
    fig = plt.figure(figsize=(16, 8.5), dpi=110, facecolor="white")
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[5.5, 1.0, 0.5],
        width_ratios=[1, 1.3],
        hspace=0.22, wspace=0.12,
        left=0.03, right=0.97, top=0.95, bottom=0.03,
    )

    # ── 左上: 当前视频帧 (model input, 224x224 augmented) ──
    ax_video = fig.add_subplot(gs[0, 0])
    ax_video.imshow(viz["video"])
    ax_video.set_title("Current Frame (model input)", fontsize=12,
                       fontweight="bold", pad=6)
    ax_video.axis("off")

    # ── 左下: 8 帧历史 (generator_images) ──
    hist = viz["video_hist"]  # (8, H, W, 3)
    gs_hist = gs[1, 0].subgridspec(1, 8, wspace=0.04)
    for i in range(8):
        ax_h = fig.add_subplot(gs_hist[0, i])
        ax_h.imshow(hist[i])
        ax_h.axis("off")
        if i == 7:
            for spine in ax_h.spines.values():
                spine.set_visible(True)
                spine.set_color(C_FUTURE)
                spine.set_linewidth(2)
            ax_h.set_title("now", fontsize=7, fontweight="bold",
                           color=C_FUTURE)
        else:
            ax_h.set_title(f"t{i-7}", fontsize=6, color="#9CA3AF")

    # ── 右: 鸟瞰轨迹图 ──
    ax_traj = fig.add_subplot(gs[0:2, 1])

    future_traj = deltas_to_trajectory(viz["action"])
    past_traj = reconstruct_past_trajectory(viz["past_action"])

    all_xy = np.concatenate([future_traj[:, :2], past_traj[:, :2]])
    extent = _traj_extent(all_xy)
    arrow_scale = max(extent / 1.5, 0.5)

    draw_trajectory(ax_traj, past_traj, C_PAST, C_PAST_LIGHT,
                    "Past trajectory", arrow_every=4, arrow_scale=arrow_scale)
    draw_trajectory(ax_traj, future_traj, C_FUTURE, C_FUTURE_LIGHT,
                    "Future trajectory", arrow_every=4,
                    arrow_scale=arrow_scale)

    # 当前位置
    ax_traj.scatter([0], [0], s=140, color=C_CURRENT, marker="o",
                    zorder=10, label="Current", edgecolors="white",
                    linewidths=1.5)
    arr_len = 0.04 * arrow_scale
    ax_traj.annotate(
        "", xy=(arr_len, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=C_CURRENT, lw=2.5),
        zorder=11,
    )

    # Goal
    goal = viz["goal_pose"]
    ax_traj.scatter(goal[0], goal[1], s=250, color=C_GOAL, marker="*",
                    zorder=10, label="Goal", edgecolors="#166534",
                    linewidths=0.8)

    ax_traj.set_aspect("equal")
    ax_traj.grid(True, alpha=0.25, linestyle="--")
    ax_traj.legend(fontsize=8, loc="best", framealpha=0.9,
                   edgecolor="#E5E7EB")
    ax_traj.set_xlabel("x", fontsize=10)
    ax_traj.set_ylabel("y", fontsize=10)
    ax_traj.set_title("Bird's Eye Trajectory (relative to current pose)",
                      fontsize=12, fontweight="bold", pad=6)

    goal_xy = goal[:2].reshape(1, 2)
    all_pts = np.concatenate([future_traj[:, :2], past_traj[:, :2], goal_xy])
    ptp = all_pts.max(axis=0) - all_pts.min(axis=0)
    pad = max(0.3, ptp.max() * 0.18)
    ax_traj.set_xlim(all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad)
    ax_traj.set_ylim(all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad)

    # ── 底部: 文本 ──
    ax_text = fig.add_subplot(gs[2, :])
    ax_text.axis("off")
    instr = textwrap.shorten(viz["instruction"], width=130, placeholder="...")
    info = f"Step {step_num}  |  {instr}"
    ax_text.text(0.5, 0.5, info, transform=ax_text.transAxes,
                 fontsize=9, ha="center", va="center",
                 fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F9FAFB",
                           ec="#D1D5DB", lw=0.8))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgba = rgba.reshape(h, w, 4)[:, :, :3]
    plt.close(fig)
    return rgba


# ── main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="VLN_CE datatype 正确性验证 — 完整 pipeline 可视化")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--output", type=str, default="vlnce_pipeline_viz.gif")
    parser.add_argument("--data_path", type=str, required=True,
                        help="LeRobot VLN-CE dataset root")
    args = parser.parse_args()

    print(f"Data:   {args.data_path}")
    print(f"Steps:  {args.steps}")
    print(f"FPS:    {args.fps}")
    print(f"Output: {args.output}")

    from enactive.data.vla import normalize_dataset_config

    # 通过公开 adapter contract 规范化，再进入 sharded factory。
    config, _ = normalize_dataset_config(
        {
            "action_horizon": 16,
            "datasets": [{"adapter": "vln_ce_pose", "path": args.data_path}],
        },
        "auto",
    )
    config["shuffle"] = False
    mixture = build_dataset(config)
    # denormalize 用第一个子 dataset 的 NormalizeTransform
    sub_ds = mixture.datasets[0]

    frames = []
    print("Rendering...")
    for i, sample in enumerate(mixture):
        viz = extract_viz_data(sample, sub_ds)
        frame = render_frame(viz, i)
        frames.append(frame)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{args.steps}]")

    print(f"Writing GIF ({len(frames)} frames)...")
    duration = 1000 // args.fps
    iio.imwrite(args.output, frames, duration=duration, loop=0)
    print(f"Done → {args.output}")


if __name__ == "__main__":
    main()
