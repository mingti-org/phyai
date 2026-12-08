from __future__ import annotations

import logging
import os
import textwrap

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from enactive.evaluation.open_loop.goal_parsing import (
    parse_coordinate_string,
    transform_point_from_understander_to_generator,
)
from enactive.evaluation.open_loop.metrics_plot import (
    compute_summary_f1,
)
from enactive.evaluation.open_loop.artifacts import DETAILED_METRICS_FILENAME
from enactive.evaluation.open_loop.types import (
    OpenLoopSampleMetrics as _OpenLoopSampleMetrics,
    SingleEvalSettings as _SingleEvalSettings,
    SingleInference as _SingleInference,
    SingleSample as _SingleSample,
    WorkerRuntime as _WorkerRuntime,
)


logger = logging.getLogger("enactive_traindata_inference")

def _single_plot_trajectories(
    ax,
    pred_traj,
    gt_traj,
    sample_idx,
    predicted_understander_goal=None,
    gt_understander_goal=None,
    understander_state=None,
    generator_state=None,
    pred_abs=None,
    gt_abs=None,
    hist_abs=None,
    fut_token_abs=None,
):
    """可视化轨迹（单进程版）。

    与 batch 的 _plot_traj_simple 的区别：pred_abs/gt_abs 缺省时由相对动作
    重建、goal/state 不做额外类型防御（保持历史行为）。
    """
    from enactive.core.geometry.action import relative_action_to_trajectory

    init_pose = np.array([0, 0, 0, 0])  # 起点

    if pred_abs is None:
        pred_abs = relative_action_to_trajectory(init_pose, pred_traj, degree=True)
    if gt_abs is None:
        gt_abs = relative_action_to_trajectory(init_pose, gt_traj, degree=True)

    # Absolute 轨迹不含原点，补上 (0,0,0,0) 以便画图从原点连线
    origin = np.zeros((1, pred_abs.shape[1]))
    pred_abs_plot = np.concatenate([origin, pred_abs], axis=0)
    gt_abs_plot = np.concatenate([origin, gt_abs], axis=0)

    # History trajectory (粉色): 终点在原点，时间倒序累积
    if hist_abs is not None and len(hist_abs) > 0:
        hist_abs_plot = np.concatenate([hist_abs, origin], axis=0)
        ax.plot(hist_abs_plot[:, 0], hist_abs_plot[:, 1], '-', color='hotpink', linewidth=2,
                label='History (past actions)', marker='D', markersize=3, alpha=0.7)
        hist_yaw_rad = np.deg2rad(hist_abs[:, 3])
        ax.quiver(hist_abs[:, 0], hist_abs[:, 1], np.cos(hist_yaw_rad), np.sin(hist_yaw_rad),
                  color='hotpink', alpha=0.4, angles='xy', scale_units='xy', scale=15, width=0.002, headwidth=4)
        ax.scatter(hist_abs[0, 0], hist_abs[0, 1], c='hotpink', s=80, marker='P',
                   edgecolors='black', linewidth=1, label='Hist Start', zorder=6)

    # Fut token trajectory (紫色): GT actions 经 encode→decode 后的量化轨迹
    if fut_token_abs is not None and len(fut_token_abs) > 0:
        fut_abs_plot = np.concatenate([origin, fut_token_abs], axis=0)
        ax.plot(fut_abs_plot[:, 0], fut_abs_plot[:, 1], '-', color='darkviolet', linewidth=1.5,
                label='GT Fut Tokens (quantized)', marker='v', markersize=3, alpha=0.6)

    # 绘图：X-Y 平面轨迹
    ax.plot(pred_abs_plot[:, 0], pred_abs_plot[:, 1], 'b-', linewidth=2, label='Predicted', marker='o', markersize=4)
    ax.plot(gt_abs_plot[:, 0], gt_abs_plot[:, 1], 'r--', linewidth=2, label='Ground Truth', marker='s', markersize=4)

    # 箭头（原始点，不含 origin）
    pred_yaw_rad = np.deg2rad(pred_abs[:, 3])
    ax.quiver(pred_abs[:, 0], pred_abs[:, 1], np.cos(pred_yaw_rad), np.sin(pred_yaw_rad),
               color='b', alpha=0.5, angles='xy', scale_units='xy', scale=15, width=0.002, headwidth=4)

    gt_yaw_rad = np.deg2rad(gt_abs[:, 3])
    ax.quiver(gt_abs[:, 0], gt_abs[:, 1], np.cos(gt_yaw_rad), np.sin(gt_yaw_rad),
               color='r', alpha=0.5, angles='xy', scale_units='xy', scale=15, width=0.002, headwidth=4)

    # 起点终点
    ax.scatter(0, 0, c='green', s=100, marker='^', label='Start', zorder=5)
    ax.scatter(pred_abs[-1, 0], pred_abs[-1, 1], c='blue', s=100, marker='*', label='Pred End', zorder=5)
    ax.scatter(gt_abs[-1, 0], gt_abs[-1, 1], c='red', s=100, marker='X', label='GT End', zorder=5)

    # 绘制 VLM 和 GT Goal
    if understander_state is not None and generator_state is not None:
        understander_state = np.array(understander_state)
        generator_state = np.array(generator_state)

        vlm_pt = parse_coordinate_string(predicted_understander_goal)
        if vlm_pt is not None:
            vlm_pt_rel = transform_point_from_understander_to_generator(vlm_pt, understander_state, generator_state)
            ax.scatter(vlm_pt_rel[0], vlm_pt_rel[1], c='blue', s=200, marker='*', edgecolors='black', linewidth=1.5, label='Predicted Goal (Text)', zorder=10)

        understander_pt = parse_coordinate_string(gt_understander_goal)
        if understander_pt is not None:
            understander_pt_rel = transform_point_from_understander_to_generator(understander_pt, understander_state, generator_state)
            ax.scatter(understander_pt_rel[0], understander_pt_rel[1], c='red', s=200, marker='X', edgecolors='black', linewidth=1.5, label='GT Goal (Text)', zorder=10)

        # understander_state 相对位置
        rel_understander = understander_state[:2] - generator_state[:2]
        theta1 = np.deg2rad(-generator_state[3])
        R1 = np.array([[np.cos(theta1), -np.sin(theta1)], [np.sin(theta1),  np.cos(theta1)]])
        rel_understander_rot = R1 @ rel_understander
        ax.scatter(rel_understander_rot[0], rel_understander_rot[1], c='purple', s=180, marker='^', edgecolors='black', linewidth=1.5, label='understander_state (rel)', zorder=11)

    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_title('Trajectory Analysis', fontweight='bold')
    ax.legend(loc='best', fontsize='small')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')

def _single_plot_sample(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    output_dir: str,
    real_idx: int,
    sample: _SingleSample,
    inf: _SingleInference,
    m: _OpenLoopSampleMetrics,
    eval_user_text: str,
    gt_summary: str | None,
    generated_summary: str | None,
) -> None:
    """Phase G2: 单样本可视化（Generator/Understander 帧 + 轨迹 + summary 标注）。

    与 batch 的 _plot_batch_sample 的区别：额外的 pred_abs_path 重算一致性
    检查、history 轨迹直接使用 collator 的 raw past_actions（无 detach 路径差异）。
    """
    from enactive.core.geometry.action import relative_action_to_trajectory

    model = rt.model
    fig = None
    try:
        num_generator = len(sample.pil_generator)
        num_understander = len(sample.pil_videos)
        max_cols = max(num_generator, num_understander)
        max_cols = max(max_cols, 1)

        fig = plt.figure(figsize=(4 * max_cols, 14))
        gs = gridspec.GridSpec(2, 1, height_ratios=[1.2, 1.5], hspace=0.3)

        # Top Images
        gs_top = gridspec.GridSpecFromSubplotSpec(2, max_cols, subplot_spec=gs[0], hspace=0.1, wspace=0.1)
        for c in range(max_cols):
            ax_img = fig.add_subplot(gs_top[0, c])
            if c < num_generator:
                ax_img.imshow(sample.pil_generator[c])
                ax_img.set_title(f"Generator {c}", fontsize=9)
            ax_img.axis('off')
        for c in range(max_cols):
            ax_img = fig.add_subplot(gs_top[1, c])
            if c < num_understander:
                ax_img.imshow(sample.pil_videos[c])
                ax_img.set_title(f"Understander {c}", fontsize=9)
            ax_img.axis('off')

        # History trajectory: past_actions → 反归一化 → 反向累积到原点
        hist_abs_path = None
        past_actions_t = sample.past_actions_t
        if past_actions_t is not None and past_actions_t.shape[1] > 0:
            _pa_raw = past_actions_t[0].cpu().float()  # [K, 4] raw
            # past_actions 已经是 denormalized (raw delta)，直接用
            _pa_np = _pa_raw.numpy()
            # past_actions[0] 是最远的历史，past_actions[-1] 是最近的
            # 正向累积得到历史轨迹（终点=当前位置=原点）
            # 先反向累积：从原点往回走 → 翻转 past_actions 顺序取负
            _pa_reversed_neg = -_pa_np[::-1].copy()  # 反向、取负 = 从原点往过去走
            hist_abs_backward = relative_action_to_trajectory(
                np.array([0, 0, 0, 0]), _pa_reversed_neg, degree=True
            )
            # 再翻转回来：第一个点=最远历史位置，最后一个点=上一步位置
            hist_abs_path = hist_abs_backward[::-1].copy()

        # Fut token trajectory: GT actions → encode → decode → denormalize
        fut_token_abs_path = None
        _act_tok = model.get_action_tokenizer() if hasattr(model, "get_action_tokenizer") else None
        if _act_tok is not None and sample.gt_action_normalized is not None:
            try:
                _gt_norm_for_tok = sample.gt_action_normalized[0].cpu().float()
                _fut_codes = _act_tok.encode_future(_gt_norm_for_tok)
                T_fut = _gt_norm_for_tok.shape[0]
                _fut_decoded = _act_tok.decode(_fut_codes, T=T_fut)
                normalizer = inf.normalizer if inf.normalizer is not None else rt.normalizer
                _fut_denorm = normalizer.denormalize_action_pred(
                    _fut_decoded[..., :st.action_dim].unsqueeze(0).to(st.device)
                )[0].cpu().float().numpy()
                if rt.trajectory_representation == "chunk_anchor":
                    fut_token_abs_path = _fut_denorm
                else:
                    fut_token_abs_path = relative_action_to_trajectory(
                        np.array([0, 0, 0, 0]), _fut_denorm, degree=True
                    )
            except Exception as _e:
                logger.warning(f"Fut token decode failed: {_e}")

        # Bottom Trajectory
        ax_traj = fig.add_subplot(gs[1])
        _single_plot_trajectories(
            ax_traj,
            m.pred_traj_np, m.gt_traj_np, real_idx,
            predicted_understander_goal=inf.predicted_understander_goal,
            gt_understander_goal=sample.gt_goal_str,
            understander_state=(
                sample.understander_state.squeeze(0).tolist() if sample.understander_state is not None else None
            ),
            generator_state=sample.generator_state.squeeze(0).tolist() if sample.generator_state is not None else None,
            pred_abs=m.pred_abs_path,
            gt_abs=m.gt_abs_path,
            hist_abs=hist_abs_path,
            fut_token_abs=fut_token_abs_path,
        )

        # 一致性检查：确保打印/记录使用的 pred_abs_path 与绘图输入完全一致
        pred_abs_recomputed = (
            m.pred_traj_np
            if rt.trajectory_representation == "chunk_anchor"
            else relative_action_to_trajectory(np.array([0, 0, 0, 0]), m.pred_traj_np, degree=True)
        )
        if not np.allclose(pred_abs_recomputed, m.pred_abs_path, atol=1e-6):
            logger.warning("pred_abs_path and recomputed plotting trajectory are not identical for sample %s", real_idx)

        _prompt_preview = (eval_user_text or sample.instruction or "").strip()
        _prompt_preview = textwrap.fill(_prompt_preview, width=max(70, 16 * max_cols))
        title_text = f"Sample {real_idx}\n{_prompt_preview}\n"
        if inf.predicted_understander_goal:
            title_text += f"VLM Pred: {inf.predicted_understander_goal}\n"

        fig.suptitle(title_text, fontsize=11, y=0.99)

        # Summary comparison at bottom of figure
        if st.enable_summary and (gt_summary or generated_summary):
            _sum_lines = []
            _sum_lines.append(f"GT Summary:   {gt_summary or '(empty at this timestep)'}")
            _sum_lines.append(f"Gen Summary:  {generated_summary or '(no <summary> tag)'}")
            if gt_summary and generated_summary:
                _sf1_plot = compute_summary_f1(generated_summary, gt_summary)
                _sum_lines.append(f"Token F1: {_sf1_plot:.3f}")
            _sum_text = "\n".join(_sum_lines)
            fig.text(0.02, 0.01, _sum_text, fontsize=8, fontfamily='monospace',
                     verticalalignment='bottom',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

        filename = f"sample_{real_idx:04d}.png"
        fig.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
        with open(os.path.join(output_dir, DETAILED_METRICS_FILENAME), "a", encoding="utf-8") as report:
            report.write(f"Visualization (Sample {real_idx}): {filename}\n\n")
    except Exception as e:
        logger.error("Failed to plot sample %s: %s", real_idx, e)
    finally:
        if fig is not None:
            plt.close(fig)
