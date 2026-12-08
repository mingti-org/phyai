"""Per-step navigation inference visualization snapshot persistence."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from enactive.core.common.wire_io import get_safe_folder_name
from enactive.core.geometry.action import relative_action_to_trajectory

logger = logging.getLogger("visualizer")

PRED_TRAJ_COLOR = "#0b55ff"
DISCRETE_PLAN_COLOR = "#7e22ce"
EXEC_TRAJ_COLOR = "#16a34a"
CORRECTION_TRAJ_COLOR = "#dc2626"


def action_sign_legend(positive_yaw_action=2):
    positive = int(positive_yaw_action)
    negative = 2 if positive == 3 else 3
    if positive == 2:
        return "model +yaw/+y=physical LEFT -> action 2; model -yaw/y<0=physical RIGHT -> action 3"
    return f"model +yaw action={positive}; model -yaw action={negative}"


def _simulate_discrete_actions(actions, *, positive_yaw_action=2):
    sim_x, sim_y = [0.0], [0.0]
    cx, cy, cyaw = 0.0, 0.0, 0.0
    step, turn = 0.25, np.deg2rad(15)
    sim_yaw = [cyaw]
    for action in actions or []:
        a = int(action)
        if a == 1:
            cx += step * np.cos(cyaw)
            cy += step * np.sin(cyaw)
        elif a == 2:
            cyaw += turn if positive_yaw_action == 2 else -turn
        elif a == 3:
            cyaw += turn if positive_yaw_action == 3 else -turn
        sim_x.append(cx)
        sim_y.append(cy)
        sim_yaw.append(cyaw)
    return sim_x, sim_y, sim_yaw


def _plot_step_arrows(
    ax,
    xy,
    *,
    color,
    label=None,
    alpha=0.65,
    every=1,
    width=0.003,
):
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return
    start = arr[:-1:every, :2]
    delta = arr[1::every, :2] - arr[:-1:every, :2]
    keep = np.linalg.norm(delta, axis=1) > 1e-6
    if not np.any(keep):
        return
    ax.quiver(
        start[keep, 0],
        start[keep, 1],
        delta[keep, 0],
        delta[keep, 1],
        color=color,
        alpha=alpha,
        angles='xy',
        scale_units='xy',
        scale=1,
        width=width,
        headwidth=4.5,
        headlength=6,
        headaxislength=5,
        label=label or '_nolegend_',
        zorder=4,
    )


def _yaw_to_rad(yaw):
    yaw = float(yaw)
    return np.deg2rad(yaw) if abs(yaw) > (2 * np.pi + 1e-3) else yaw


def _simulate_discrete_actions_from_pose(start_pose, actions, *, positive_yaw_action=2):
    start = np.asarray(start_pose, dtype=np.float64).reshape(-1)
    cx = float(start[0]) if start.size >= 1 else 0.0
    cy = float(start[1]) if start.size >= 2 else 0.0
    cyaw = _yaw_to_rad(start[2] if start.size >= 3 else 0.0)
    xs, ys = [cx], [cy]
    step, turn = 0.25, np.deg2rad(15)
    for action in actions or []:
        a = int(action)
        if a == 1:
            cx += step * np.cos(cyaw)
            cy += step * np.sin(cyaw)
        elif a == 2:
            cyaw += turn if positive_yaw_action == 2 else -turn
        elif a == 3:
            cyaw += turn if positive_yaw_action == 3 else -turn
        xs.append(cx)
        ys.append(cy)
    return np.column_stack([xs, ys])


def _coerce_rgb_image(image):
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _draw_birdview_axis(
    ax,
    *,
    image=None,
    positions=None,
    future_actions=None,
    title="Birdview",
    positive_yaw_action=2,
):
    image_arr = _coerce_rgb_image(image)
    if image_arr is not None:
        ax.imshow(image_arr)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        return

    ax.set_title(f"{title} (server trajectory fallback)", fontsize=10)
    ax.grid(True, alpha=0.25)
    pos_arr = None
    if positions is not None and len(positions) > 0:
        pos_arr = np.asarray(positions, dtype=np.float64)
        if pos_arr.ndim == 1:
            pos_arr = pos_arr.reshape(1, -1)
        if pos_arr.shape[1] >= 2:
            ax.plot(pos_arr[:, 0], pos_arr[:, 1], color="#2563eb", linewidth=2, label="env path so far")
            ax.scatter(pos_arr[0, 0], pos_arr[0, 1], c="#16a34a", marker="^", s=70, label="start")
            ax.scatter(pos_arr[-1, 0], pos_arr[-1, 1], c="#2563eb", marker="o", s=45, label="current")

    if future_actions and pos_arr is not None and pos_arr.shape[1] >= 3:
        yaw_col = 3 if pos_arr.shape[1] >= 4 else 2
        start_pose = [pos_arr[-1, 0], pos_arr[-1, 1], pos_arr[-1, yaw_col]]
        future = _simulate_discrete_actions_from_pose(
            start_pose,
            future_actions,
            positive_yaw_action=positive_yaw_action,
        )
        ax.plot(
            future[:, 0],
            future[:, 1],
            color=EXEC_TRAJ_COLOR,
            linestyle="--",
            linewidth=2,
            label="returned execution",
        )
        ax.scatter(future[-1, 0], future[-1, 1], c=EXEC_TRAJ_COLOR, marker="X", s=65, label="exec end")

    ax.axis("equal")
    ax.legend(fontsize=8, loc="best")



def save_inference_snapshot(
    generator_pil_list=None,
    understander_pil_list=None,
    current_view_pil_list=None,
    current_view_names=None,
    pred_traj_4d=None,
    actions_list=None,
    instruction="",
    base_dir=None,
    current_state=None,
    vlm_goal_pos=None,
    model_output_text=None,
    cumulative_positions=None,
    hist_abs=None,
    hist_token_text=None,
    positive_yaw_action=2,
    extra_debug=None,
    folder_name=None,
    birdview_before=None,
    birdview_after=None,
):
    """保存单步推理的详细可视化"""
    try:
        if base_dir is None:
            raise ValueError("base_dir is required")
        generator_pil_list = generator_pil_list or []
        understander_pil_list = understander_pil_list or []
        current_view_pil_list = current_view_pil_list or []
        current_view_names = list(current_view_names or [])

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_folder_name = (str(folder_name).strip() if folder_name else "") or get_safe_folder_name(instruction)
        instruction_dir = Path(base_dir) / safe_folder_name
        instruction_dir.mkdir(parents=True, exist_ok=True)
        save_path = instruction_dir / f"infer_{timestamp}.png"
        txt_path = instruction_dir / f"infer_{timestamp}.txt"
        step_id = None
        if isinstance(extra_debug, dict):
            raw_step_id = extra_debug.get("step_id")
            try:
                step_id = int(raw_step_id) if raw_step_id is not None else None
            except (TypeError, ValueError):
                step_id = None
        frame_dir_name = (
            f"enactive_inputs/step_{step_id:05d}_{timestamp}"
            if step_id is not None
            else f"enactive_inputs/infer_{timestamp}"
        )
        frames_dir = instruction_dir / frame_dir_name

        start_pose = np.zeros((1, 4))
        full_traj = np.concatenate([start_pose, pred_traj_4d], axis=0)

        # Persist each visual input stream separately. The understander stream is
        # front-view history; current views are the native multi-view inputs.
        frames_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(generator_pil_list):
            if isinstance(img, Image.Image):
                img.convert("RGB").save(frames_dir / f"generator_{idx}.png")
        for idx, img in enumerate(understander_pil_list):
            if isinstance(img, Image.Image):
                img.convert("RGB").save(frames_dir / f"understander_{idx}.png")
        for idx, img in enumerate(current_view_pil_list):
            if not isinstance(img, Image.Image):
                continue
            raw_name = current_view_names[idx] if idx < len(current_view_names) else str(idx)
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_name)).strip("_") or str(idx)
            img.convert("RGB").save(frames_dir / f"current_{safe_name}.png")
        
        num_generator = len(generator_pil_list)
        num_understander = len(understander_pil_list)
        num_current_views = len(current_view_pil_list)
        max_cols = max(num_generator, num_understander, num_current_views, 4)
        image_rows = (
            int(num_generator > 0)
            + int(num_understander > 0)
            + int(num_current_views > 0)
        )
        image_rows = max(image_rows, 1)

        has_birdview_row = birdview_before is not None or birdview_after is not None
        fig_width = min(max(2.05 * max_cols, 12.0), 24.0)
        fig_height = 10.8 if has_birdview_row else 7.8
        fig = plt.figure(figsize=(fig_width, fig_height))
        height_ratios = [0.95 if image_rows == 1 else 1.45, 2.25]
        if has_birdview_row:
            height_ratios.append(1.15)
        gs = gridspec.GridSpec(
            len(height_ratios),
            1,
            height_ratios=height_ratios,
            hspace=0.24,
        )
        gs_top = gridspec.GridSpecFromSubplotSpec(
            image_rows,
            max_cols,
            subplot_spec=gs[0],
            hspace=0.06,
            wspace=0.06,
        )
        
        # Generator images
        row_idx = 0
        for c, img in enumerate(generator_pil_list):
            if c >= max_cols:
                break
            ax = fig.add_subplot(gs_top[row_idx, c])
            ax.imshow(img)
            ax.set_title(f"Generator T-{num_generator-1-c}", fontsize=8)
            ax.axis('off')

        if num_generator > 0:
            row_idx += 1
            
        # Understander images
        for c, img in enumerate(understander_pil_list):
            if c >= max_cols:
                break
            ax = fig.add_subplot(gs_top[row_idx, c])
            ax.imshow(img)
            ax.set_title(f"Understander Frame {c}", fontsize=8)
            ax.axis('off')

        if num_understander > 0:
            row_idx += 1

        # Native current views (for example front/left/right/rear).
        for c, img in enumerate(current_view_pil_list):
            if c >= max_cols:
                break
            ax = fig.add_subplot(gs_top[row_idx, c])
            ax.imshow(img)
            view_name = current_view_names[c] if c < len(current_view_names) else str(c)
            ax.set_title(f"Current {view_name}", fontsize=8)
            ax.axis('off')

        # Trajectory Plot
        ax_traj = fig.add_subplot(gs[1])

        if hist_abs is not None and len(hist_abs) > 0:
            hist_abs = np.asarray(hist_abs, dtype=np.float64)
            hist_abs_plot = np.concatenate([hist_abs, start_pose], axis=0)
            ax_traj.plot(
                hist_abs_plot[:, 0],
                hist_abs_plot[:, 1],
                '-',
                color='hotpink',
                linewidth=2,
                label='History (past actions)',
                marker='D',
                markersize=3,
                alpha=0.75,
            )
            if hist_abs.shape[1] >= 4:
                hist_yaw_rad = np.deg2rad(hist_abs[:, 3])
                ax_traj.quiver(
                    hist_abs[:, 0],
                    hist_abs[:, 1],
                    np.cos(hist_yaw_rad),
                    np.sin(hist_yaw_rad),
                    color='hotpink',
                    alpha=0.45,
                    angles='xy',
                    scale_units='xy',
                    scale=15,
                    width=0.002,
                    headwidth=4,
                    label='History Direction',
                )
            ax_traj.scatter(
                hist_abs[0, 0],
                hist_abs[0, 1],
                c='hotpink',
                s=80,
                marker='P',
                edgecolors='black',
                linewidth=1,
                label='Hist Start',
                zorder=6,
            )

        ax_traj.plot(
            full_traj[:, 0],
            full_traj[:, 1],
            color=PRED_TRAJ_COLOR,
            linestyle='-',
            linewidth=2,
            label='1. model continuous prediction',
        )

        if full_traj.shape[1] >= 4:
            _plot_step_arrows(
                ax_traj,
                full_traj[:, :2],
                color=PRED_TRAJ_COLOR,
                alpha=0.62,
                width=0.0027,
            )
        
        extra_debug = extra_debug or {}
        discrete_plan_actions = extra_debug.get("planner_actions_discrete")
        if discrete_plan_actions is None:
            discrete_plan_actions = extra_debug.get("student_actions_discrete")
        correction_applied = bool(extra_debug.get("dagger_correction_applied", False))
        final_actions = extra_debug.get("dagger_final_actions_discrete", actions_list)

        if discrete_plan_actions is not None:
            stu_x, stu_y, stu_yaw = _simulate_discrete_actions(
                discrete_plan_actions,
                positive_yaw_action=positive_yaw_action,
            )
            ax_traj.plot(
                stu_x,
                stu_y,
                '--o',
                color=DISCRETE_PLAN_COLOR,
                linewidth=2,
                markersize=4,
                label='2. discretized trajectory',
            )
            _plot_step_arrows(
                ax_traj,
                np.column_stack([stu_x, stu_y]),
                color=DISCRETE_PLAN_COLOR,
                alpha=0.62,
                width=0.0027,
            )

        exec_color = CORRECTION_TRAJ_COLOR if correction_applied else EXEC_TRAJ_COLOR
        exec_label = 'teacher/correction execution' if correction_applied else '3. returned execution trajectory'
        sim_x, sim_y, sim_yaw = _simulate_discrete_actions(
            final_actions,
            positive_yaw_action=positive_yaw_action,
        )
        ax_traj.plot(
            sim_x,
            sim_y,
            '-.x',
            color=exec_color,
            linewidth=2.4,
            markersize=6,
            label=exec_label,
        )
        ax_traj.quiver(
            sim_x,
            sim_y,
            np.cos(np.asarray(sim_yaw)),
            np.sin(np.asarray(sim_yaw)),
            color=exec_color,
            alpha=0.45,
            angles='xy',
            scale_units='xy',
            scale=15,
            width=0.002,
            headwidth=4,
            label='_nolegend_',
        )

        teacher_chunk = extra_debug.get("dagger_teacher_action_chunk")
        if correction_applied and teacher_chunk is not None:
            try:
                teacher_arr = np.asarray(teacher_chunk, dtype=np.float64)
                if teacher_arr.ndim == 2 and teacher_arr.shape[0] > 0 and teacher_arr.shape[1] >= 2:
                    teacher_traj = relative_action_to_trajectory(
                        np.zeros(4, dtype=np.float64),
                        teacher_arr[:, :4],
                        degree=True,
                    )
                    teacher_xy = np.concatenate([start_pose[:, :2], teacher_traj[:, :2]], axis=0)
                    ax_traj.plot(
                        teacher_xy[:, 0],
                        teacher_xy[:, 1],
                        color='red',
                        linestyle=':',
                        linewidth=2,
                        label='DAgger Teacher Chunk',
                    )
            except Exception:
                pass

        ax_traj.scatter(full_traj[0, 0], full_traj[0, 1], c='green', s=100, marker='^', label='Start', zorder=5)
        ax_traj.scatter(full_traj[-1, 0], full_traj[-1, 1], c=PRED_TRAJ_COLOR, s=100, marker='*', label='Pred End', zorder=5)
        ax_traj.scatter(sim_x[-1], sim_y[-1], c=exec_color, s=100, marker='X', label=f'{exec_label} End', zorder=5)

        if vlm_goal_pos:
            gx, gy = vlm_goal_pos
            ax_traj.scatter(gx, gy, c='magenta', s=200, marker='*', label='Text Goal')

        ax_traj.set_xlabel("local x / forward meters")
        ax_traj.set_ylabel("local y / model-positive lateral meters")
        ax_traj.text(
            0.01,
            0.01,
            action_sign_legend(positive_yaw_action),
            transform=ax_traj.transAxes,
            fontsize=8,
            color="#374151",
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 2},
        )
        ax_traj.legend(fontsize=8, loc='best')
        ax_traj.grid(True)
        ax_traj.axis('equal')

        if has_birdview_row:
            gs_bird = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.08)
            ax_bird_before = fig.add_subplot(gs_bird[0, 0])
            _draw_birdview_axis(
                ax_bird_before,
                image=birdview_before,
                positions=cumulative_positions,
                title='Birdview before returned action',
                positive_yaw_action=positive_yaw_action,
            )
            ax_bird_after = fig.add_subplot(gs_bird[0, 1])
            _draw_birdview_axis(
                ax_bird_after,
                image=birdview_after,
                positions=cumulative_positions,
                future_actions=final_actions,
                title='Birdview after returned action',
                positive_yaw_action=positive_yaw_action,
            )

        state_str = "N/A"
        if current_state is not None:
            # current_state 通常是 [x, y, z, yaw]
            # 为了防止由 Tensor 转 numpy 带来的格式问题，尝试将其展平并取前4位
            try:
                s = np.array(current_state).flatten()
                if len(s) >= 4:
                    state_str = f"[{s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f}, {s[3]:.2f}]"
                else:
                    state_str = str(s)
            except Exception:
                state_str = str(current_state)

        und_state_str = ""
        if extra_debug and extra_debug.get("state_prompt_context"):
            und_state_str = f"\nUnd {extra_debug.get('state_prompt_context')}"

        title_text = f"Instruction: {instruction}\nState(raw): {state_str}{und_state_str}\nTimestamp: {timestamp}"
        fig.suptitle(title_text, fontsize=12, y=0.985)

        plt.savefig(save_path, dpi=110, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved inference snapshot to {save_path}")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"instruction: {instruction}\n")
            f.write(f"timestamp: {timestamp}\n")
            f.write(f"state: {state_str}\n")
            f.write(f"model_output: {model_output_text if model_output_text is not None else ''}\n")
            if vlm_goal_pos is not None:
                f.write(f"vlm_goal_pos_xy_m: [{vlm_goal_pos[0]}, {vlm_goal_pos[1]}]\n")
            f.write(f"actions: {actions_list}\n")
            f.write(f"action_sign_legend: {action_sign_legend(positive_yaw_action)}\n")
            f.write(f"frame_dir: {frame_dir_name}\n")

            if extra_debug:
                f.write("\n[debug]\n")
                for key, value in extra_debug.items():
                    if value is None:
                        continue
                    if isinstance(value, (list, tuple, np.ndarray)):
                        try:
                            arr = np.asarray(value)
                            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
                                f.write(f"\n[{key}]\n")
                                if arr.shape[1] == 4:
                                    f.write("step,x,y,z,yaw\n")
                                else:
                                    f.write("step," + ",".join(f"v{i}" for i in range(arr.shape[1])) + "\n")
                                for idx, row in enumerate(arr):
                                    f.write(f"{idx}," + ",".join(str(float(v)) for v in row) + "\n")
                                continue
                            if arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
                                f.write(f"{key}: {arr.tolist()}\n")
                                continue
                        except Exception:
                            pass
                    f.write(f"{key}: {value}\n")

            f.write("\n[predicted_full_traj_xyzyaw]\n")
            f.write("step,x,y,z,yaw\n")
            for idx, pose in enumerate(full_traj):
                pose4 = np.zeros(4, dtype=np.float64)
                pose4[: min(4, pose.shape[0])] = pose[: min(4, pose.shape[0])]
                f.write(f"{idx},{pose4[0]},{pose4[1]},{pose4[2]},{pose4[3]}\n")

            if cumulative_positions is not None and len(cumulative_positions) > 0:
                f.write("\n[cumulative_env_traj]\n")
                f.write("step,x,y,yaw\n")
                for idx, pos in enumerate(cumulative_positions):
                    pos_arr = np.asarray(pos).reshape(-1)
                    x = float(pos_arr[0]) if pos_arr.size >= 1 else 0.0
                    y = float(pos_arr[1]) if pos_arr.size >= 2 else 0.0
                    yaw = float(pos_arr[2]) if pos_arr.size >= 3 else 0.0
                    f.write(f"{idx},{x},{y},{yaw}\n")

            if hist_token_text:
                f.write("\n[hist_tokens]\n")
                f.write(str(hist_token_text).rstrip() + "\n")

            if hist_abs is not None and len(hist_abs) > 0:
                f.write("\n[hist_abs_xyzyaw]\n")
                f.write("step,x,y,z,yaw\n")
                for idx, pose in enumerate(np.asarray(hist_abs)):
                    pose4 = np.zeros(4, dtype=np.float64)
                    pose = np.asarray(pose).reshape(-1)
                    pose4[: min(4, pose.shape[0])] = pose[: min(4, pose.shape[0])]
                    f.write(f"{idx},{pose4[0]},{pose4[1]},{pose4[2]},{pose4[3]}\n")

        logger.info(f"Saved inference text to {txt_path}")
    except Exception as e:
        logger.error(f"Failed to plot inference snapshot: {e}")

