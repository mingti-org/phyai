from __future__ import annotations

import os
import textwrap

import numpy as np

from enactive.evaluation.open_loop.goal_parsing import (
    parse_coordinate_string,
    transform_point_from_understander_to_generator,
)
from enactive.evaluation.open_loop.input_building import text_for_plot
from enactive.evaluation.open_loop.types import BatchInference, BatchSamples, WorkerRuntime


DISCRETE_ACTION_NAMES = ["STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"]


def compute_summary_f1(generated: str, reference: str) -> float:
    """Token-level F1 between generated and reference summary."""
    gen_tokens = set((generated or "").lower().split())
    ref_tokens = set((reference or "").lower().split())
    if not gen_tokens or not ref_tokens:
        return 0.0
    common = gen_tokens & ref_tokens
    precision = len(common) / len(gen_tokens)
    recall = len(common) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_midpoint_metrics(displacement_errors: np.ndarray) -> tuple[int, float, float]:
    """Return 1-indexed midpoint step, ADE over first half, and FDE at midpoint."""
    errors = np.asarray(displacement_errors, dtype=np.float64).reshape(-1)
    if errors.size == 0:
        return 0, 0.0, 0.0
    midpoint_step = max(1, errors.size // 2)
    midpoint_idx = midpoint_step - 1
    return midpoint_step, float(np.mean(errors[:midpoint_step])), float(errors[midpoint_idx])


def discrete_action_metric_keys() -> list[str]:
    keys = [
        "discrete_action_acc",
        "discrete_action_pred_stop_rate",
        "discrete_action_gt_stop_rate",
    ]
    for name in DISCRETE_ACTION_NAMES:
        keys.append(f"discrete_action_acc_{name.lower()}")
        keys.append(f"discrete_action_gt_count_{name.lower()}")
        keys.append(f"discrete_action_pred_count_{name.lower()}")
    return keys


def init_discrete_action_metrics(stats: dict) -> None:
    for key in discrete_action_metric_keys():
        stats.setdefault(key, [])


def record_discrete_action_metric(stats: dict, pred_action: int, gt_action: int) -> None:
    if gt_action < 0 or gt_action >= len(DISCRETE_ACTION_NAMES):
        return
    if pred_action < 0 or pred_action >= len(DISCRETE_ACTION_NAMES):
        return
    stats["discrete_action_acc"].append(float(pred_action == gt_action))
    stats["discrete_action_pred_stop_rate"].append(float(pred_action == 0))
    stats["discrete_action_gt_stop_rate"].append(float(gt_action == 0))
    for action_id, name in enumerate(DISCRETE_ACTION_NAMES):
        action_name = name.lower()
        is_gt = gt_action == action_id
        is_pred = pred_action == action_id
        if is_gt:
            stats[f"discrete_action_acc_{action_name}"].append(float(pred_action == gt_action))
        stats[f"discrete_action_gt_count_{action_name}"].append(float(is_gt))
        stats[f"discrete_action_pred_count_{action_name}"].append(float(is_pred))


def format_discrete_action_section(stats: dict, avg_fn) -> str:
    n = len(stats.get("discrete_action_acc", []))
    if n <= 0:
        return ""
    lines = [
        f"\n3. DISCRETE ACTION CLASSIFIER (n={n})",
        f"   - Next Action Accuracy:              {avg_fn(stats['discrete_action_acc']):.2%}",
        f"   - Pred STOP Rate:                    {avg_fn(stats['discrete_action_pred_stop_rate']):.2%}",
        f"   - GT   STOP Rate:                    {avg_fn(stats['discrete_action_gt_stop_rate']):.2%}",
    ]
    for name in DISCRETE_ACTION_NAMES:
        action_name = name.lower()
        gt_count = int(sum(stats.get(f"discrete_action_gt_count_{action_name}", [])))
        pred_count = int(sum(stats.get(f"discrete_action_pred_count_{action_name}", [])))
        acc_values = stats.get(f"discrete_action_acc_{action_name}", [])
        acc_text = f"{avg_fn(acc_values):.2%}" if acc_values else "N/A"
        lines.append(f"   - {name:<12} acc={acc_text:>7}  gt={gt_count:6d}  pred={pred_count:6d}")
    return "\n".join(lines) + "\n"


def _plot_batch_sample(
    rt: WorkerRuntime,
    cfg: dict,
    output_dir: str,
    b: int,
    real_idx: int,
    samples: BatchSamples,
    inf: BatchInference,
    *,
    pred_abs_path: np.ndarray,
    gt_abs_path: np.ndarray,
    predicted_understander_goal: str | None,
    gt_goal_str: str | None,
    instruction: str,
    gt_summary: str,
    generated_summary: str,
) -> None:
    """Phase 6: 单样本可视化（Generator/Understander 帧 + 轨迹 + summary 标注）。"""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import torch

    from enactive.core.geometry.action import relative_action_to_trajectory

    logger = rt.logger
    try:
        pil_generator = samples.pil_generator[b]
        pil_videos = samples.pil_videos[b]
        num_generator  = len(pil_generator)
        num_understander_ = len(pil_videos)
        max_cols  = max(num_generator, num_understander_, 1)
        fig = plt.figure(figsize=(4 * max_cols, 14))
        gs  = gridspec.GridSpec(2, 1, height_ratios=[1.2, 1.5], hspace=0.3)
        gs_top = gridspec.GridSpecFromSubplotSpec(2, max_cols, subplot_spec=gs[0], hspace=0.1, wspace=0.1)
        for c in range(max_cols):
            ax_img = fig.add_subplot(gs_top[0, c])
            if c < num_generator:
                ax_img.imshow(pil_generator[c])
                ax_img.set_title(f"Generator {c}", fontsize=9)
            ax_img.axis("off")
        for c in range(max_cols):
            ax_img = fig.add_subplot(gs_top[1, c])
            if c < num_understander_:
                ax_img.imshow(pil_videos[c])
                ax_img.set_title(f"Understander {c}", fontsize=9)
            ax_img.axis("off")
        ax_traj = fig.add_subplot(gs[1])
        def _state_for_plot(state, sample_offset: int):
            if not isinstance(state, torch.Tensor):
                return None
            state_cpu = state.detach().cpu()
            if state_cpu.ndim == 1:
                return state_cpu.tolist()
            if state_cpu.ndim >= 2:
                return state_cpu[sample_offset].tolist()
            return None

        s2s = _state_for_plot(inf.b_understander_state, b)
        s1s = _state_for_plot(inf.b_generator_state, b)

        hist_abs_path = None
        past_actions_t = inf.past_actions_t
        if isinstance(past_actions_t, torch.Tensor) and past_actions_t.shape[1] > 0:
            _pa_np = past_actions_t[b].detach().cpu().float().numpy()
            _pa_reversed_neg = -_pa_np[::-1].copy()
            hist_abs_backward = relative_action_to_trajectory(
                np.array([0, 0, 0, 0]), _pa_reversed_neg, degree=True
            )
            hist_abs_path = hist_abs_backward[::-1].copy()

        fut_token_abs_path = None
        _act_tok = rt.model.get_action_tokenizer() if hasattr(rt.model, "get_action_tokenizer") else None
        if _act_tok is not None and inf.gt_action_normalized is not None:
            try:
                _gt_norm_for_tok = inf.gt_action_normalized[b].detach().cpu().float()
                _fut_codes = _act_tok.encode_future(_gt_norm_for_tok)
                _fut_decoded = _act_tok.decode(_fut_codes, T=_gt_norm_for_tok.shape[0])
                from enactive.runtime.inference.navigation.normalization import BatchTaskNormalizer
                normalizer = inf.normalizer if inf.normalizer is not None else rt.normalizer
                if isinstance(normalizer, BatchTaskNormalizer):
                    normalizer = normalizer.for_index(b)
                _fut_denorm = normalizer.denormalize_action_pred(
                    _fut_decoded[..., :cfg["action_dim"]].unsqueeze(0).to(rt.device)
                )[0].detach().cpu().float().numpy()
                if rt.trajectory_representation == "chunk_anchor":
                    fut_token_abs_path = _fut_denorm
                else:
                    fut_token_abs_path = relative_action_to_trajectory(
                        np.array([0, 0, 0, 0]), _fut_denorm, degree=True
                    )
            except Exception as _e:
                logger.warning(f"Fut token decode failed for sample {real_idx}: {_e}")

        _plot_traj_simple(
            ax_traj, pred_abs_path, gt_abs_path, real_idx,
            predicted_understander_goal, gt_goal_str, s2s, s1s,
            hist_abs=hist_abs_path,
            fut_token_abs=fut_token_abs_path,
        )
        _prompt_preview = textwrap.fill(
            (text_for_plot(samples.eval_user_texts[b]) or instruction or "").strip(),
            width=max(70, 16 * max_cols),
        )
        title_text = f"Sample {real_idx}\n{_prompt_preview}\n"
        if predicted_understander_goal:
            title_text += f"VLM Pred: {predicted_understander_goal}\n"
        fig.suptitle(title_text, fontsize=11, y=0.99)
        if cfg.get("enable_summary", False) and (gt_summary or generated_summary):
            _sum_lines = [
                f"GT Summary:   {gt_summary or '(empty at this timestep)'}",
                f"Gen Summary:  {generated_summary or '(no <summary> tag)'}",
            ]
            if gt_summary and generated_summary:
                _sum_lines.append(f"Token F1: {compute_summary_f1(generated_summary, gt_summary):.3f}")
            fig.text(
                0.02,
                0.01,
                "\n".join(_sum_lines),
                fontsize=8,
                fontfamily="monospace",
                verticalalignment="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
            )
        plt.savefig(os.path.join(output_dir, f"sample_{real_idx:04d}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        logger.error(f"Plot failed for sample {real_idx}: {e}")


def _plot_traj_simple(
    ax,
    pred_abs,
    gt_abs,
    idx,
    pred_goal_str,
    gt_goal_str,
    understander_state,
    generator_state,
    hist_abs=None,
    fut_token_abs=None,
):
    """轨迹可视化（与 eval_trained_data.py 的风格保持一致）。"""
    pred_abs = np.asarray(pred_abs, dtype=np.float32)
    gt_abs = np.asarray(gt_abs, dtype=np.float32)
    origin = np.zeros((1, pred_abs.shape[1]), dtype=np.float32)
    pred_abs_plot = np.concatenate([origin, pred_abs], axis=0)
    gt_abs_plot = np.concatenate([origin, gt_abs], axis=0)

    if hist_abs is not None and len(hist_abs) > 0:
        hist_abs = np.asarray(hist_abs, dtype=np.float32)
        hist_abs_plot = np.concatenate([hist_abs, origin], axis=0)
        ax.plot(
            hist_abs_plot[:, 0],
            hist_abs_plot[:, 1],
            "-",
            color="hotpink",
            linewidth=2,
            label="History (past actions)",
            marker="D",
            markersize=3,
            alpha=0.7,
        )
        hist_yaw_rad = np.deg2rad(hist_abs[:, 3])
        ax.quiver(
            hist_abs[:, 0],
            hist_abs[:, 1],
            np.cos(hist_yaw_rad),
            np.sin(hist_yaw_rad),
            color="hotpink",
            alpha=0.4,
            angles="xy",
            scale_units="xy",
            scale=15,
            width=0.002,
            headwidth=4,
        )
        ax.scatter(
            hist_abs[0, 0],
            hist_abs[0, 1],
            c="hotpink",
            s=80,
            marker="P",
            edgecolors="black",
            linewidth=1,
            label="Hist Start",
            zorder=6,
        )

    if fut_token_abs is not None and len(fut_token_abs) > 0:
        fut_token_abs = np.asarray(fut_token_abs, dtype=np.float32)
        fut_abs_plot = np.concatenate([origin, fut_token_abs], axis=0)
        ax.plot(
            fut_abs_plot[:, 0],
            fut_abs_plot[:, 1],
            "-",
            color="darkviolet",
            linewidth=1.5,
            label="GT Fut Tokens (quantized)",
            marker="v",
            markersize=3,
            alpha=0.6,
        )

    ax.plot(pred_abs_plot[:, 0], pred_abs_plot[:, 1], "b-", lw=2, label="Predicted", marker="o", ms=4)
    ax.plot(gt_abs_plot[:, 0], gt_abs_plot[:, 1], "r--", lw=2, label="Ground Truth", marker="s", ms=4)

    pred_yaw_rad = np.deg2rad(pred_abs[:, 3])
    ax.quiver(
        pred_abs[:, 0],
        pred_abs[:, 1],
        np.cos(pred_yaw_rad),
        np.sin(pred_yaw_rad),
        color="b",
        alpha=0.5,
        angles="xy",
        scale_units="xy",
        scale=15,
        width=0.002,
        headwidth=4,
    )

    gt_yaw_rad = np.deg2rad(gt_abs[:, 3])
    ax.quiver(
        gt_abs[:, 0],
        gt_abs[:, 1],
        np.cos(gt_yaw_rad),
        np.sin(gt_yaw_rad),
        color="r",
        alpha=0.5,
        angles="xy",
        scale_units="xy",
        scale=15,
        width=0.002,
        headwidth=4,
    )

    ax.scatter(0, 0, c="green", s=100, marker="^", zorder=5, label="Start")
    ax.scatter(pred_abs[-1, 0], pred_abs[-1, 1], c="blue", s=100, marker="*", zorder=5, label="Pred End")
    ax.scatter(gt_abs[-1, 0], gt_abs[-1, 1], c="red", s=100, marker="X", zorder=5, label="GT End")

    if understander_state is not None and generator_state is not None:
        understander_state = np.asarray(understander_state, dtype=np.float32).reshape(-1)
        generator_state = np.asarray(generator_state, dtype=np.float32).reshape(-1)
        if understander_state.shape[0] < 4 or generator_state.shape[0] < 4:
            understander_state = None
            generator_state = None

    if understander_state is not None and generator_state is not None:
        vlm_pt = parse_coordinate_string(pred_goal_str) if isinstance(pred_goal_str, str) and pred_goal_str.strip() else None
        if vlm_pt is not None:
            p = transform_point_from_understander_to_generator(vlm_pt, understander_state, generator_state)
            ax.scatter(
                p[0],
                p[1],
                c="blue",
                s=200,
                marker="*",
                edgecolors="black",
                lw=1.5,
                zorder=10,
                label="Predicted Goal (Text)",
            )

        gt_pt = parse_coordinate_string(gt_goal_str) if isinstance(gt_goal_str, str) and gt_goal_str.strip() else None
        if gt_pt is not None:
            p = transform_point_from_understander_to_generator(gt_pt, understander_state, generator_state)
            ax.scatter(
                p[0],
                p[1],
                c="red",
                s=200,
                marker="X",
                edgecolors="black",
                lw=1.5,
                zorder=10,
                label="GT Goal (Text)",
            )

        rel_understander = understander_state[:2] - generator_state[:2]
        theta1 = np.deg2rad(-generator_state[3])
        R1 = np.array(
            [
                [np.cos(theta1), -np.sin(theta1)],
                [np.sin(theta1), np.cos(theta1)],
            ]
        )
        rel_understander_rot = R1 @ rel_understander
        ax.scatter(
            rel_understander_rot[0],
            rel_understander_rot[1],
            c="purple",
            s=180,
            marker="^",
            edgecolors="black",
            lw=1.5,
            zorder=11,
            label="understander_state (rel)",
        )

    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_title("Trajectory Analysis", fontweight="bold")
    ax.legend(loc="best", fontsize="small")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
