from __future__ import annotations

import logging

import numpy as np
import torch

from enactive.evaluation.open_loop.metrics import (
    DIRECTION_ANGLE_THRESHOLD,
    compute_open_loop_sample_metrics,
    format_geometry_bucket_report,
    format_open_loop_mean,
    record_open_loop_sample_metrics,
)
from enactive.evaluation.open_loop.metrics_plot import (
    compute_summary_f1,
    format_discrete_action_section,
)
from enactive.evaluation.open_loop.types import (
    OpenLoopSampleMetrics as _OpenLoopSampleMetrics,
    SingleEvalSettings as _SingleEvalSettings,
    SingleInference as _SingleInference,
    SingleSample as _SingleSample,
    WorkerRuntime as _WorkerRuntime,
)

logger = logging.getLogger("enactive_traindata_inference")

def _single_compute_metrics(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    all_metrics_stats: dict,
    geometry_bucket_records: list,
    sample: _SingleSample,
    inf: _SingleInference,
    real_idx: int,
    has_text_metrics: bool,
) -> _OpenLoopSampleMetrics | None:
    """Denormalize one sample and record the shared open-loop metrics."""
    if sample.gt_action_normalized is None:
        all_metrics_stats.setdefault("unscorable_action_indices", []).append(real_idx)
        logger.info("Sample %s has no scorable action target", real_idx)
        return None
    normalizer = inf.normalizer if inf.normalizer is not None else rt.normalizer
    action_pred_4d = inf.action_pred_full[..., :st.action_dim].float()
    action_pred_denorm = normalizer.denormalize_action_pred(action_pred_4d)
    gt_action_4d = sample.gt_action_normalized[..., :st.action_dim]
    gt_action_denorm = normalizer.denormalize_action_pred(gt_action_4d)

    understander_state, generator_state = None, None
    if has_text_metrics and sample.gt_goal_str:
        understander_state, generator_state = (
            state.detach().squeeze(0).to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(state, torch.Tensor) else None
            for state in (sample.understander_state, sample.generator_state)
        )

    metrics = compute_open_loop_sample_metrics(
        pred_traj=action_pred_denorm[0].cpu().float().numpy(),
        gt_traj=gt_action_denorm[0].cpu().float().numpy(),
        trajectory_representation=rt.trajectory_representation,
        predicted_goal_text=inf.predicted_understander_goal,
        gt_goal_text=sample.gt_goal_str,
        instruction=sample.instruction,
        sample_id=real_idx,
        enable_text_metrics=has_text_metrics,
        understander_state=understander_state,
        generator_state=generator_state,
    )
    record_open_loop_sample_metrics(all_metrics_stats, metrics, enable_text_metrics=has_text_metrics)
    geometry_bucket_records.append(metrics.geometry_bucket)

    logger.info("Metrics:")
    if has_text_metrics:
        goal_dist = f"{metrics.goal_dist_error:.4f} m" if metrics.goal_dist_error is not None else "N/A"
        goal_angle = f"{metrics.goal_angle_diff:.2f} deg" if metrics.goal_angle_diff is not None else "N/A"
        logger.info("  Goal Distance Error:       %s", goal_dist)
        logger.info("  Goal Direction Diff:       %s", goal_angle)
    logger.info("  Average Displacement Error:%.4f m", metrics.ade_score)
    logger.info("  Final Displacement Error:  %.4f m", metrics.fde_score)
    logger.info("  Half-way FDE (Step %s):    %.4f m", metrics.midpoint_step, metrics.fde_half_score)
    logger.info("  Trajectory Length Ratio:   %.2f (Pred/GT)", metrics.length_ratio)
    return metrics

def _single_write_sample_log(
    st: _SingleEvalSettings,
    metrics_log_path: str,
    real_idx: int,
    sample: _SingleSample,
    inf: _SingleInference,
    m: _OpenLoopSampleMetrics,
    has_text_metrics: bool,
    gt_summary: str | None,
    generated_summary: str | None,
) -> None:
    """Phase G1: 逐样本详细指标写入文件（单进程独有的逐条 append 格式）。"""
    with open(metrics_log_path, "a", encoding="utf-8") as f:
        f.write(f"Sample {real_idx}:\n")
        f.write(f"  Instruction: {sample.instruction}\n")

        if has_text_metrics:
            f.write(f"  Predicted Understander Goal Text: {inf.predicted_understander_goal if inf.predicted_understander_goal is not None else 'N/A'}\n")
            f.write(f"  GT Understander Goal Text:        {sample.gt_goal_str if sample.gt_goal_str is not None else 'N/A'}\n")

            if m.pred_goal_pt is not None:
                f.write(f"  Parsed Pred Goal (x, y, z): [{m.pred_goal_pt[0]:.4f}, {m.pred_goal_pt[1]:.4f}, {m.pred_goal_pt[2]:.4f}]\n")
            else:
                f.write("  Parsed Pred Goal: None (Parsing Failed)\n")

            if m.gt_goal_pt is not None:
                f.write(f"  Parsed GT Goal (x, y, z):   [{m.gt_goal_pt[0]:.4f}, {m.gt_goal_pt[1]:.4f}, {m.gt_goal_pt[2]:.4f}]\n")
            else:
                f.write("  Parsed GT Goal: None\n")

            if m.goal_dist_error is not None:
                f.write(f"  Goal Distance Error:       {m.goal_dist_error:.4f} m\n")
                f.write(f"  Goal Direction Difference: {m.goal_angle_diff:.2f} deg\n")
            elif m.gt_goal_pt is not None:
                f.write("  Goal Distance Error:       N/A (Parse Fail)\n")

        f.write(f"  Average Displacement Error:{m.ade_score:.4f} m\n")
        f.write(f"  Final Displacement Error:  {m.fde_score:.4f} m\n")

        # =========================================================
        # 写入单条样本的具体表现
        # =========================================================
        f.write(f"  First-Half ADE ({m.midpoint_step}/{len(m.displacement_errors)} steps): {m.ade_half_score:.4f} m\n")
        f.write(f"  Midpoint FDE (Step {m.midpoint_step}):    {m.fde_half_score:.4f} m\n")
        f.write(f"  Pred/GT Length Ratio:      {m.length_ratio:.2f} (Pred:{m.pred_length:.2f}m / GT:{m.gt_length:.2f}m)\n")

        # --- 打印机器人的绝对轨迹序列 ---
        f.write("\n  [Trajectory Dump (X, Y, Yaw)]\n")
        f.write("  Step | Pred_Trajectory (m, m, deg)   | GT_Trajectory (m, m, deg)\n")
        for step_idx in range(len(m.pred_abs_path)):
            px, py, _, pyaw = m.pred_abs_path[step_idx]
            gx, gy, _, gyaw = m.gt_abs_path[step_idx]
            f.write(f"  {step_idx:4d} | ({px:6.3f}, {py:6.3f}, {pyaw:7.2f}) | ({gx:6.3f}, {gy:6.3f}, {gyaw:7.2f})\n")

        if has_text_metrics and m.gt_goal_pt is not None:
            f.write(f"  > Goal Success (<20cm):    {'YES' if m.is_goal_success else 'NO'}\n")
            f.write(f"  > Direction Match (<{int(DIRECTION_ANGLE_THRESHOLD)}deg): {'YES' if m.is_dir_success else 'NO'}\n")
            f.write(f"  > Strict Understander Succ (Dist+Angle): {'YES' if m.is_strict_understander_success else 'NO'}\n")
        f.write(f"  > Trajectory Success (FDE):{'YES' if m.is_traj_success else 'NO'} (Strict match with Teacher)\n")
        f.write(f"  > Half-Trajectory Success: {'YES' if m.is_traj_success_half else 'NO'}\n")
        if st.enable_summary and gt_summary:
            _sf1 = compute_summary_f1(generated_summary or "", gt_summary) if generated_summary else 0
            f.write(f"  > Summary GT:  {gt_summary or '(empty/no <summary> tag)'}\n")
            f.write(f"  > Summary Gen: {generated_summary or '(empty/no <summary> tag)'}\n")
            f.write(f"  > Summary F1:  {_sf1:.3f}\n")
        f.write("-" * 70 + "\n")

def _single_write_final_summary(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    all_metrics_stats: dict,
    geometry_bucket_records: list,
    summary_stats: dict,
    metrics_log_path: str,
    has_text_metrics: bool,
) -> None:
    """Phase H: 最终汇总计算 (全名 & 百分比) + tabulate 报表打印/落盘。

    与 batch 的 _batch_eval_main 汇总段的区别：tabulate 表格格式、文本指标
    条件化、summary 生成质量章节。
    """
    logger.info(f"\n{'='*80}")
    logger.info("Calculating Final Statistics...")

    total_samples = len(all_metrics_stats["traj_success_20cm"])
    length_ratios = all_metrics_stats["length_ratio"]
    median_length_ratio = f"{np.median(length_ratios):.2f}" if length_ratios else "N/A"

    def _avg(key, format_spec=".4f", unit=" m"):
        return format_open_loop_mean(all_metrics_stats[key], format_spec, unit)

    def _rate(key):
        return format_open_loop_mean(all_metrics_stats[key], ".1%")

    try:
        from tabulate import tabulate as _tabulate
        _HAS_TABULATE = True
    except ImportError:
        _HAS_TABULATE = False

    _rows_err = []
    if has_text_metrics:
        _rows_err += [
            ["[Text]Goal Distance Error", _avg("goal_dist"), "VLM 预测目标点与 GT 目标点的距离误差"],
            ["[Text]Pred→Goal Dist", _avg("pred_to_goal_dist"), "预测终点到 GT 目标的距离"],
            ["[Text]Teacher→Goal Dist", _avg("teacher_to_goal_dist"), "教师终点到 GT 目标的距离（参考基线）"],
        ]
    _rows_err += [
        ["ADE", _avg("ade"), "全轨迹平均位移误差（越低越好）"],
        ["FDE", _avg("fde"), "终点位移误差"],
        ["First-Half ADE", _avg("ade_half"), "前半段平均误差（短期预测质量）"],
        ["Midpoint FDE", _avg("fde_half"), "horizon/2 处终点误差"],
        ["Mean Length Ratio", _avg("length_ratio", ".2f", ""), "预测/GT 路径长度均值比（1.0 最佳，>1 过冲）"],
        ["Median Length Ratio", median_length_ratio, "路径长度比中位数（比均值更稳健）"],
    ]

    _rows_succ = []
    if has_text_metrics:
        _rows_succ += [
            ["[Text]Goal Success (<20cm)", _rate("goal_success_20cm"), "VLM 坐标预测误差 <20cm 的样本占比"],
            [
                "[Text]Strict Understander Success",
                _rate("strict_understander_success"),
                "坐标误差 <20cm 且方向误差 <30° 的占比",
            ],
            ["[Text]Goal Direction (<15°)", _rate("goal_dir_success"), "VLM 预测方向误差 <15° 的占比"],
            ["[Text]Goal Reaching Rate", _rate("traj_reach_goal_20cm"), "预测轨迹终点距投影后的 GT 目标 <20cm 的占比"],
            ["[Text]Better/Equal to Teacher", _rate("traj_better_than_teacher"), "预测终点比教师终点更接近目标的占比"],
        ]
    _rows_succ += [
        ["Traj Endpoint (<20cm)", _rate("traj_success_20cm"), "预测终点距 GT 终点 <20cm 的占比"],
        ["Mid Traj Endpoint (<20cm)", _rate("traj_success_half_20cm"), "horizon/2 处轨迹误差 <20cm 的占比"],
    ]

    _headers = ["指标", "值", "说明"]

    if _HAS_TABULATE:
        _table_err  = _tabulate(_rows_err,  headers=_headers, tablefmt="simple")
        _table_succ = _tabulate(_rows_succ, headers=_headers, tablefmt="simple")
    else:
        _table_err  = "\n".join(f"  {r[0]:<26} {r[1]:<12} {r[2]}" for r in _rows_err)
        _table_succ = "\n".join(f"  {r[0]:<26} {r[1]:<12} {r[2]}" for r in _rows_succ)

    _mode_note = f"  context_mix={rt.runtime_context_mix}"
    if has_text_metrics:
        _mode_note += (
            f"  Goal references: {len(all_metrics_stats['goal_success_20cm'])}"
            f"  Valid parses: {len(all_metrics_stats['goal_dist'])}"
            f"  Projectable goals: {len(all_metrics_stats['pred_to_goal_dist'])}"
        )
    else:
        _mode_note += "  (text metrics skipped)"

    _discrete_action_section = format_discrete_action_section(all_metrics_stats, np.mean)
    _geometry_bucket_section = format_geometry_bucket_report(geometry_bucket_records) if total_samples else ""
    unscorable_indices = all_metrics_stats.get("unscorable_action_indices", [])
    skipped = (
        f"Samples without scorable action targets ({len(unscorable_indices)}): {unscorable_indices}\n"
        if unscorable_indices else ""
    )

    # Summary quality table
    _summary_section = ""
    if st.enable_summary and len(summary_stats["gen_texts"]) > 0:
        _s_total = len(summary_stats["gen_texts"])
        _s_gt_n = summary_stats["gt_count"]
        _s_gen_n = summary_stats["generated_count"]
        _s_no_gt_n = _s_total - _s_gt_n
        # Recall: generated when GT has summary
        _s_recall_n = sum(1 for _, g, gt in summary_stats["gen_texts"] if g and gt)
        _s_recall = _s_recall_n / _s_gt_n if _s_gt_n > 0 else 0
        # False positive: generated when GT has no summary
        _s_fp_n = sum(1 for _, g, gt in summary_stats["gen_texts"] if g and not gt)
        _s_fp_rate = _s_fp_n / _s_no_gt_n if _s_no_gt_n > 0 else 0
        _s_avg_f1 = np.mean(summary_stats["f1"]) if summary_stats["f1"] else 0
        _s_avg_em = np.mean(summary_stats["exact_match"]) if summary_stats["exact_match"] else 0
        _rows_summary = [
            ["Total Evaluated",   f"{_s_total}",                "评估的总样本数"],
            ["GT Has Summary",    f"{_s_gt_n}",                 "有 GT summary 的样本数"],
            ["Recall",            f"{_s_recall:.1%}",           f"GT有summary时生成率 ({_s_recall_n}/{_s_gt_n})"],
            ["False Positive",    f"{_s_fp_rate:.1%}",          f"GT无summary时误生成率 ({_s_fp_n}/{_s_no_gt_n})"],
            ["Token F1 (paired)", f"{_s_avg_f1:.3f}",           "GT+Gen都有时的 token-level F1"],
            ["Exact Match",       f"{_s_avg_em:.1%}",           "生成与 GT 完全一致的比例"],
        ]
        if _HAS_TABULATE:
            _table_summary = _tabulate(_rows_summary, headers=_headers, tablefmt="simple")
        else:
            _table_summary = "\n".join(f"  {r[0]:<26} {r[1]:<12} {r[2]}" for r in _rows_summary)

        _summary_detail_lines = []
        for _sd_idx, _sd_gen, _sd_gt in summary_stats["gen_texts"]:
            _sd_f1 = compute_summary_f1(_sd_gen or "", _sd_gt or "") if _sd_gen else 0
            _summary_detail_lines.append(
                f"  Sample {_sd_idx}: F1={_sd_f1:.3f}\n"
                f"    GT:  {_sd_gt or '(empty/no <summary> tag)'}\n"
                f"    Gen: {_sd_gen or '(empty/no <summary> tag)'}"
            )
        _summary_detail = "\n".join(_summary_detail_lines)
        _summary_section = (
            f"\n【Summary 生成质量】\n{_table_summary}\n"
            f"\n  逐样本对比:\n{_summary_detail}\n"
        )

    summary_text = (
        f"\n\n{'='*72}\n"
        f"FINAL EVALUATION SUMMARY  (Total: {total_samples}{_mode_note})\n"
        f"{'='*72}\n"
        f"{skipped}"
        f"\n【误差指标 — 越低越好】\n{_table_err}\n"
        f"\n【成功率指标 — 越高越好】\n{_table_succ}\n"
        f"{_discrete_action_section}"
        f"{_geometry_bucket_section}"
        f"{_summary_section}"
        f"{'='*72}\n"
    )

    # 打印并保存
    print(summary_text)

    with open(metrics_log_path, "a", encoding="utf-8") as f:
        f.write(summary_text)

    logger.info(f"Full metrics saved to: {metrics_log_path}")
    logger.info("✅ Testing completed!")
