from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np
import torch

from enactive.runtime.inference.common.policy_execution import extract_action_pred_full, run_policy_inference
from enactive.evaluation.open_loop.runtime import select_eval_normalizer
from enactive.evaluation.open_loop.metrics_plot import (
    DISCRETE_ACTION_NAMES,
    compute_summary_f1,
    record_discrete_action_metric,
)
from enactive.evaluation.open_loop.types import (
    SingleEvalSettings as _SingleEvalSettings,
    SingleInference as _SingleInference,
    SingleSample as _SingleSample,
    WorkerRuntime as _WorkerRuntime,
)
from enactive.runtime.inference.navigation.summary_generation import extract_summary_text


logger = logging.getLogger("enactive_traindata_inference")


def _single_get_action(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    batch: Mapping,
    sample: _SingleSample,
    prompt_mod: Any,
    vlm_inputs: dict,
    visual_memory_inputs: dict,
    visual_modes: Any,
) -> _SingleInference:
    """Run one sample through the shared evaluation policy call."""
    normalizer = select_eval_normalizer(
        rt.normalizer, sample.action_input, device=rt.device,
        action_targets=batch.get("eval_action_targets"),
    )
    world_state = batch.get("world_state_m", {})
    generator_state, understander_state = (
        value.to(rt.device) if isinstance(value, torch.Tensor) else value
        for value in (world_state.get("generator_state"), world_state.get("understander_state"))
    )
    result = run_policy_inference(
        rt,
        vars(st),
        prompt_mod,
        batch,
        vlm_inputs,
        visual_memory_inputs,
        visual_modes,
        generator_images=sample.generator_images,
        action_input=sample.action_input,
        generator_state=generator_state,
        understander_state=understander_state,
        batch_size=1,
        num_inference_steps=st.num_inference_steps,
        action_dim=st.action_dim,
        normalizer=normalizer,
    )
    goal = result.get("raw_text")
    return _SingleInference(
        action_pred_full=extract_action_pred_full(result),
        predicted_understander_goal=str(goal) if goal is not None and str(goal).strip() else None,
        result=result,
        normalizer=normalizer,
    )


def _single_record_inference_debug(
    st: _SingleEvalSettings,
    all_metrics_stats: dict,
    sample: _SingleSample,
    inf: _SingleInference,
) -> None:
    """Phase D: 离散动作头指标记录 + 推理结果 debug 输出（单进程独有 debug）。"""
    result = inf.result
    _dap = result.get("discrete_action_pred") if isinstance(result, dict) else None
    _dat = sample.action_input.get("discrete_action_target") if hasattr(sample.action_input, "get") else None
    if _dap is not None and _dat is not None:
        try:
            pred_action = int(_dap.detach().long().cpu().reshape(-1)[0])
        except Exception:
            pred_action = int(np.asarray(_dap, dtype=np.int64).reshape(-1)[0])
        try:
            gt_action = int(_dat.detach().long().cpu().reshape(-1)[0])
        except Exception:
            gt_action = int(np.asarray(_dat, dtype=np.int64).reshape(-1)[0])
        record_discrete_action_metric(all_metrics_stats, pred_action, gt_action)
        if 0 <= pred_action < len(DISCRETE_ACTION_NAMES) and 0 <= gt_action < len(DISCRETE_ACTION_NAMES):
            logger.info(
                "  discrete_action_classifier: pred=%s gt=%s correct=%s",
                DISCRETE_ACTION_NAMES[pred_action],
                DISCRETE_ACTION_NAMES[gt_action],
                pred_action == gt_action,
            )

    # ── Debug: 打印推理结果 ──────────────────────────────────────
    logger.info("─── [DEBUG] 推理结果 ───")
    condition = result.get("understander_condition") if isinstance(result, dict) else None
    if isinstance(condition, dict):
        logger.info("  hist_injected = %s", condition.get("_hist_injected", False))
    logger.info(f"  action_pred shape = {inf.action_pred_full.shape}")
    logger.info(f"  action_pred[0,:3] (normalized) = {inf.action_pred_full[0, :3].tolist()}")
    logger.info("─── [DEBUG] End ─────────────────────────────────────────────")


def _single_eval_summary_quality(
    rt: _WorkerRuntime,
    st: _SingleEvalSettings,
    vlm_inputs: dict,
    sample: _SingleSample,
    real_idx: int,
    summary_stats: dict,
) -> tuple[str | None, str | None]:
    """Phase E: summary 生成质量评估（单进程独有；batch 路径仅做文本解析）。

    GT summary: parse from goal_texts (format: <summary>...</summary><think>...</think>)
    Generated summary: use model._generate_coord_sequences() (same as get_action internal path)
    """
    model = rt.model
    processor = rt.processor
    generated_summary = None
    gt_summary = None
    if not st.enable_summary:
        return gt_summary, generated_summary

    # Parse GT summary from goal_texts (may be empty at this timestep)
    if sample.gt_goal_str:
        gt_summary = extract_summary_text(sample.gt_goal_str) or ""
    if gt_summary:
        summary_stats["gt_count"] += 1

    # Optionally attempt generation to evaluate model's summary output capability.
    # NOTE: <summary>/</ summary> are special tokens → skip_special_tokens=True strips them.
    #       We need skip_special_tokens=False to detect them in generated text.
    if not st.summary_generation:
        summary_stats["gen_texts"].append((real_idx, None, gt_summary))
        logger.info(f"  Summary GT:  {gt_summary or '(empty at this timestep)'}")
        logger.info("  Summary Gen: skipped (EVAL_SUMMARY_GENERATION=0)")
        return gt_summary, generated_summary

    try:
        _gen_seqs, _, _s_raw_texts, _ = model._generate_coord_sequences(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs["attention_mask"],
            pixel_values=vlm_inputs.get("pixel_values"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
        )
        _s_raw = _s_raw_texts[0] if _s_raw_texts else ""
        # Re-decode with skip_special_tokens=False to preserve <summary> tags
        _s_new_tokens = _gen_seqs[:, vlm_inputs["input_ids"].shape[1] :]
        _s_raw_full = processor.tokenizer.decode(_s_new_tokens[0], skip_special_tokens=False)
        _s_text = extract_summary_text(_s_raw_full)
        if _s_text is not None:
            generated_summary = _s_text
            summary_stats["generated_count"] += 1

        # Compute F1 only when both GT and generated summary exist
        if gt_summary and generated_summary:
            _s_f1 = compute_summary_f1(generated_summary, gt_summary)
            _s_em = 1 if generated_summary.lower() == gt_summary.lower() else 0
            summary_stats["f1"].append(_s_f1)
            summary_stats["exact_match"].append(_s_em)

        summary_stats["gen_texts"].append((real_idx, generated_summary, gt_summary))
        logger.info(f"  Summary GT:  {gt_summary or '(empty at this timestep)'}")
        logger.info(f"  Summary Gen: {generated_summary or '(no <summary> tag in output)'}")
        if gt_summary and generated_summary:
            logger.info(f"  Summary F1:  {summary_stats['f1'][-1]:.3f}")
        logger.info(f"  VLM raw (no special skip): {_s_raw_full[:300]}")
        logger.info(f"  VLM raw (skip special):    {_s_raw[:300]}")
    except Exception as _s_exc:
        logger.warning(f"  Summary generation failed: {_s_exc}")
        summary_stats["gen_texts"].append((real_idx, None, gt_summary))
    return gt_summary, generated_summary
