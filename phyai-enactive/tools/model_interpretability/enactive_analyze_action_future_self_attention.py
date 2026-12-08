#!/usr/bin/env python3
"""Eval-time action self-attention ablations for layerwise action-flow generators.

This diagnostic tests whether late action-token dominance is specifically a
bidirectional/future-action attention effect, or a broader action-prior effect.
It does not modify the trained checkpoint or training code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import BatchFeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_eval_attention import (  # noqa: E402
    classify_sample,
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive.evaluation.open_loop.metrics import compute_geometry_bucket_record, summarize_geometry_buckets  # noqa: E402
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.models.common.state_input import uses_gen_state  # noqa: E402
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import make_attn_mask, repeat_kv  # noqa: E402
from sample_sources import IndexedIterableDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Action self-attention inference ablation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--sample_ids", default="", help="Comma-separated dataset positions")
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--layers", default="0,13,27")
    p.add_argument("--denoise_steps", default="0,3")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--late_layers",
        default="20:27",
        help="Inclusive late layer range for late-only action self-attention ablations.",
    )
    p.add_argument("--late_offdiag_scale", type=float, default=0.5)
    p.add_argument(
        "--variants",
        default="causal_action_self,block_action_offdiag,scale_late_action_offdiag,block_late_action_offdiag",
        help="Comma-separated variants to run.",
    )
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/action_self_attention_ablation"),
    )
    return p.parse_args()


def _parse_layers(spec: str) -> list[int]:
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _parse_layer_range(spec: str, num_layers: int) -> set[int]:
    spec = str(spec).strip()
    if not spec:
        return set()
    if ":" in spec:
        left, right = spec.split(":", 1)
        start = int(left) if left else 0
        end = int(right) if right else num_layers - 1
        return set(range(max(0, start), min(num_layers - 1, end) + 1))
    return set(_parse_layers(spec))


def _move_action_input(batch: dict[str, Any], device: str) -> BatchFeature:
    out = {}
    for key, value in batch.get("action_input", {}).items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return BatchFeature(out)


def _und_context_from_batch(model, batch: dict[str, Any], action_input: BatchFeature, device: str, dtype: torch.dtype):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    pixel_values = batch.get("pixel_values")
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=device, dtype=dtype)
    pixel_values_videos = batch.get("pixel_values_videos")
    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.to(device=device, dtype=dtype)
    image_grid_thw = batch.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)
    video_grid_thw = batch.get("video_grid_thw")
    if video_grid_thw is not None:
        video_grid_thw = video_grid_thw.to(device)

    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            past_actions=action_input.get("past_actions"),
        )
    nav_emb = condition_result["understander_condition"]
    if isinstance(nav_emb, BatchFeature):
        return nav_emb
    if isinstance(nav_emb, dict):
        return BatchFeature(nav_emb)
    return model.generator.flow_model._get_und_context(nav_emb)


def _state_from_action_input(flow_model, action_input: BatchFeature, device: str, dtype: torch.dtype) -> torch.Tensor:
    state = action_input.get("state")
    if state is None:
        state_dim = flow_model.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
    elif state.ndim == 2:
        state = state.unsqueeze(0)
    return state.to(device=device, dtype=dtype)


def _action_rows_and_cols(und_len: int, gen_len: int, has_state: bool) -> tuple[list[int], list[int], int]:
    if has_state and gen_len > 1:
        rows = list(range(1, gen_len))
        cols = list(range(und_len + 1, und_len + gen_len))
        state_col = und_len
    else:
        rows = list(range(gen_len))
        cols = list(range(und_len, und_len + gen_len))
        state_col = -1
    return rows, cols, state_col


def _make_variant_mask(
    full_mask: torch.Tensor,
    *,
    und_len: int,
    gen_len: int,
    has_state: bool,
    layer_idx: int,
    late_layers: set[int],
    variant: str,
) -> torch.Tensor:
    if variant == "baseline":
        return full_mask
    rows, cols, _state_col = _action_rows_and_cols(und_len, gen_len, has_state)
    if not rows or not cols:
        return full_mask
    mask = full_mask.clone()
    late_only = variant in {"scale_late_action_offdiag", "block_late_action_offdiag"}
    if late_only and layer_idx not in late_layers:
        return mask
    row_tensor = torch.tensor(rows, device=mask.device, dtype=torch.long)
    col_tensor = torch.tensor(cols, device=mask.device, dtype=torch.long)
    if variant in {"block_action_offdiag", "block_late_action_offdiag"}:
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                if i != j:
                    mask[:, row, col] = False
    elif variant == "causal_action_self":
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                if j > i:
                    mask[:, row, col] = False
    elif variant == "block_action_future":
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                if j > i:
                    mask[:, row, col] = False
    else:
        # Scaling variants keep the same boolean mask and are handled in score space.
        _ = row_tensor, col_tensor
    return mask


def _apply_score_scaling(
    scores: torch.Tensor,
    *,
    und_len: int,
    gen_len: int,
    has_state: bool,
    layer_idx: int,
    late_layers: set[int],
    variant: str,
    late_offdiag_scale: float,
) -> torch.Tensor:
    if variant != "scale_late_action_offdiag" or layer_idx not in late_layers:
        return scores
    rows, cols, _state_col = _action_rows_and_cols(und_len, gen_len, has_state)
    if not rows or not cols:
        return scores
    out = scores.clone()
    log_scale = math.log(max(float(late_offdiag_scale), 1e-6))
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            if i != j:
                out[:, :, row, col] = out[:, :, row, col] + log_scale
    return out


def _manual_gen_forward(
    flow_model,
    und_context: BatchFeature,
    und_cache,
    gen_tokens: torch.Tensor,
    gen_input_mask: torch.Tensor,
    gen_position_ids: torch.Tensor,
    adarms_cond: torch.Tensor,
    *,
    collect_layers: set[int],
    variant: str,
    late_layers: set[int],
    late_offdiag_scale: float,
    has_state: bool,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], int]:
    decoder = flow_model._decoder()
    und_pad_mask = und_context["und_pad_mask"]
    gen_len = gen_tokens.shape[1]
    und_len = und_pad_mask.shape[1]

    und_attn_mask = und_pad_mask[:, None, :].expand(-1, gen_len, -1).clone()
    gen_ar = torch.zeros_like(gen_input_mask)
    gen_ar[:, 0] = 1
    gen_attn_mask = make_attn_mask(gen_input_mask, gen_ar)
    full_mask_base = torch.cat([und_attn_mask, gen_attn_mask], dim=-1)

    gen_position_embeddings = decoder.rotary_embeddings(
        flow_model.generator_model,
        gen_tokens,
        gen_position_ids,
    )
    gen_hidden = gen_tokens
    attn_weights: dict[int, torch.Tensor] = {}

    for layer_idx, (gen_layer, (und_k, und_v)) in enumerate(
        zip(decoder.layers(flow_model.generator_model), und_cache, strict=True)
    ):
        gen_residual = gen_hidden
        use_split_adarms = flow_model._use_split_adarms()
        if use_split_adarms:
            gen_normed, gate_attn = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_input_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            q_s, k_s, v_s = decoder.compute_qkv_from_normed(
                gen_layer,
                gen_normed,
                gen_position_embeddings,
            )
            scale_ffn = shift_ffn = gate_ffn = None
        else:
            scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn = flow_model._fused_adarms_chunks(
                layer_idx, adarms_cond
            )
            q_s, k_s, v_s = flow_model._compute_qkv(
                gen_layer,
                gen_hidden,
                gen_position_embeddings,
                adarms_scale=scale_attn,
                adarms_shift=shift_attn,
            )

        k_all = torch.cat([und_k, k_s], dim=2)
        v_all = torch.cat([und_v, v_s], dim=2)
        num_groups = decoder.num_key_value_groups(gen_layer)
        k_expanded = repeat_kv(k_all, num_groups)
        v_expanded = repeat_kv(v_all, num_groups)
        full_mask = _make_variant_mask(
            full_mask_base,
            und_len=und_len,
            gen_len=gen_len,
            has_state=has_state,
            layer_idx=layer_idx,
            late_layers=late_layers,
            variant=variant,
        )

        needs_manual = layer_idx in collect_layers or variant != "baseline"
        if needs_manual:
            scale = 1.0 / math.sqrt(q_s.shape[-1])
            scores = torch.matmul(q_s, k_expanded.transpose(-2, -1)) * scale
            scores = _apply_score_scaling(
                scores,
                und_len=und_len,
                gen_len=gen_len,
                has_state=has_state,
                layer_idx=layer_idx,
                late_layers=late_layers,
                variant=variant,
                late_offdiag_scale=late_offdiag_scale,
            )
            attn_bias = torch.zeros_like(scores)
            attn_bias.masked_fill_(~full_mask[:, None, :, :], torch.finfo(scores.dtype).min)
            weights = torch.softmax((scores + attn_bias).float(), dim=-1).to(scores.dtype)
            if layer_idx in collect_layers:
                attn_weights[layer_idx] = weights.detach().cpu()
            attn_output = torch.matmul(weights, v_expanded).transpose(1, 2).contiguous()
        else:
            attn_output = flow_model._suffix_attention(gen_layer, q_s, k_all, v_all, full_mask)

        attn_output = attn_output.reshape(gen_hidden.shape[0], gen_len, -1)
        if use_split_adarms:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.raw_attention_output(gen_layer, attn_output)
            residual2 = gen_hidden
            pre_ffn, gate_ffn_split = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_post_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            gen_hidden = residual2 + gate_ffn_split.unsqueeze(1) * decoder.raw_mlp(gen_layer, pre_ffn)
        else:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.attention_output(gen_layer, attn_output)
            pre_ffn = decoder.post_attention_norm(gen_layer, gen_hidden)
            pre_ffn = pre_ffn * (1 + scale_ffn.unsqueeze(1)) + shift_ffn.unsqueeze(1)
            gen_hidden = gen_hidden + gate_ffn.unsqueeze(1) * decoder.mlp(gen_layer, pre_ffn)

    if flow_model._use_split_adarms():
        gen_out = flow_model._split_gen_final_norm(gen_hidden, adarms_cond)
    else:
        gen_out = decoder.final_norm(flow_model.generator_model, gen_hidden)
    return gen_out, attn_weights, und_len


def _predict(
    flow_model,
    und_context: BatchFeature,
    state: torch.Tensor,
    *,
    num_inference_steps: int,
    seed: int,
    collect_layers: set[int],
    collect_denoise_steps: set[int],
    variant: str,
    late_layers: set[int],
    late_offdiag_scale: float,
    has_state: bool,
) -> tuple[torch.Tensor, dict[int, dict[str, Any]]]:
    und_cache, _, _ = flow_model._encode_prefix(und_context)
    batch_size = state.shape[0]
    device, dtype = state.device, state.dtype
    torch.manual_seed(seed)
    actions = torch.randn(
        batch_size,
        flow_model.config.action_horizon,
        flow_model.config.action_dim,
        dtype=dtype,
        device=device,
    )
    dt_val = -1.0 / float(num_inference_steps)
    time_val = 1.0
    step_idx = 0
    collected: dict[int, dict[str, Any]] = {}

    while time_val >= -dt_val / 2:
        t = max(0.0, min(1.0, time_val))
        time_tensor = torch.full((batch_size,), t, device=device, dtype=torch.float32)
        action_features, adarms_cond = flow_model._build_action_gen(actions, time_tensor)
        gen_tokens, gen_input_mask, gen_position_ids = flow_model._build_gen_tokens(
            und_context=und_context,
            state=state,
            action_features=action_features,
        )
        step_layers = collect_layers if step_idx in collect_denoise_steps else set()
        gen_out, attn_weights, und_len = _manual_gen_forward(
            flow_model,
            und_context,
            und_cache,
            gen_tokens,
            gen_input_mask,
            gen_position_ids,
            adarms_cond,
            collect_layers=step_layers,
            variant=variant,
            late_layers=late_layers,
            late_offdiag_scale=late_offdiag_scale,
            has_state=has_state,
        )
        action_start = 1 if has_state else 0
        pred_velocity = flow_model._project_action_output(gen_out[:, action_start:, :])
        actions = actions + dt_val * pred_velocity
        if attn_weights:
            collected[step_idx] = {
                "time": t,
                "und_len": und_len,
                "gen_len": gen_tokens.shape[1],
                "weights": attn_weights,
            }
        time_val += dt_val
        step_idx += 1
    return actions, collected


def _traj(actions: torch.Tensor) -> np.ndarray:
    arr = actions[0, :, :4].detach().float().cpu().numpy()
    return relative_action_to_trajectory(np.zeros(4, dtype=np.float64), arr, degree=True)


def _path_len(traj: np.ndarray) -> float:
    if len(traj) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1).sum())


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _trajectory_metrics(
    pred_actions: torch.Tensor, gt_actions: torch.Tensor | None, instruction: str, sample_id: int
) -> dict[str, Any]:
    pred_traj = _traj(pred_actions)
    gt_traj = _traj(gt_actions) if gt_actions is not None else None
    if gt_traj is None:
        return {
            "ade": None,
            "fde": None,
            "yaw_err_last16": None,
            "length_ratio": None,
            "pred_length": _path_len(pred_traj),
            "gt_length": None,
            "quality": "unknown",
        }
    h = min(len(pred_traj), len(gt_traj))
    pred_traj = pred_traj[:h]
    gt_traj = gt_traj[:h]
    disp = np.linalg.norm(pred_traj[:, :2] - gt_traj[:, :2], axis=1)
    pred_len = _path_len(pred_traj)
    gt_len = _path_len(gt_traj)
    yaw_err = np.abs(_wrap_deg(pred_traj[:, 3] - gt_traj[:, 3]))
    metrics = {
        "sample_id": int(sample_id),
        "instruction": instruction or "",
        "ade": float(disp.mean()),
        "fde": float(disp[-1]),
        "yaw_err_last16": float(yaw_err[max(0, h - 16) :].mean()),
        "length_ratio": float(pred_len / max(gt_len, 1e-6)),
        "pred_length": pred_len,
        "gt_length": gt_len,
        "pred_endpoint_x": float(pred_traj[-1, 0]),
        "pred_endpoint_y": float(pred_traj[-1, 1]),
        "pred_endpoint_yaw": float(pred_traj[-1, 3]),
        "gt_endpoint_x": float(gt_traj[-1, 0]),
        "gt_endpoint_y": float(gt_traj[-1, 1]),
        "gt_endpoint_yaw": float(gt_traj[-1, 3]),
        "gt_abs_endpoint_yaw": float(abs(gt_traj[-1, 3])),
        "gt_abs_endpoint_y": float(abs(gt_traj[-1, 1])),
    }
    geom = compute_geometry_bucket_record(
        sample_id=sample_id,
        instruction=instruction,
        ade=metrics["ade"],
        fde=metrics["fde"],
        length_ratio=metrics["length_ratio"],
        pred_length=pred_len,
        gt_length=gt_len,
        pred_abs_path=pred_traj,
        gt_abs_path=gt_traj,
        success=metrics["fde"] < 0.2,
    )
    metrics.update({k: v for k, v in geom.items() if k not in {"sample_id", "instruction"}})
    metrics["quality"] = classify_sample(metrics)
    return metrics


def _delta_metrics(candidate: torch.Tensor, baseline: torch.Tensor) -> dict[str, float]:
    cand = _traj(candidate)
    base = _traj(baseline)
    h = min(len(cand), len(base))
    disp = np.linalg.norm(cand[:h, :2] - base[:h, :2], axis=1)
    dyaw = _wrap_deg(cand[:h, 3] - base[:h, 3])
    return {
        "delta_ade_vs_baseline": float(disp.mean()),
        "delta_fde_vs_baseline": float(disp[-1]),
        "mean_abs_dyaw_delta_deg": float(np.mean(np.abs(dyaw))),
        "endpoint_delta_m": float(np.linalg.norm(cand[h - 1, :2] - base[h - 1, :2])),
    }


def _attention_decomp(weights: torch.Tensor, und_len: int, gen_len: int, has_state: bool) -> dict[str, Any]:
    avg = weights.float().mean(dim=(0, 1))
    rows, cols, state_col = _action_rows_and_cols(und_len, gen_len, has_state)
    if not rows:
        return {}
    und_mass = float(avg[rows, :und_len].sum(dim=-1).mean().item())
    state_mass = float(avg[rows, state_col].mean().item()) if state_col >= 0 else 0.0
    total_action = float(avg[rows][:, cols].sum(dim=-1).mean().item()) if cols else 0.0
    diag_vals = [float(avg[row, cols[i]].item()) for i, row in enumerate(rows)]
    self_diag = float(np.mean(diag_vals)) if diag_vals else 0.0
    past_vals = []
    future_vals = []
    other_vals = []
    for i, row in enumerate(rows):
        past_cols = cols[:i]
        future_cols = cols[i + 1 :]
        past_vals.append(float(avg[row, past_cols].sum().item()) if past_cols else 0.0)
        future_vals.append(float(avg[row, future_cols].sum().item()) if future_cols else 0.0)
        other_cols = cols[:i] + cols[i + 1 :]
        other_vals.append(float(avg[row, other_cols].sum().item()) if other_cols else 0.0)
    past = float(np.mean(past_vals)) if past_vals else 0.0
    future = float(np.mean(future_vals)) if future_vals else 0.0
    other = float(np.mean(other_vals)) if other_vals else 0.0
    return {
        "action_to_und": und_mass,
        "action_to_state": state_mass,
        "action_to_action_total": total_action,
        "action_to_action_self_diag": self_diag,
        "action_to_action_other": other,
        "action_to_action_past": past,
        "action_to_action_future": future,
        "future_over_action_other": future / max(other, 1e-12),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    return float(np.mean(vals)) if vals else 0.0


def _summarize(
    records: list[dict[str, Any]], variants: list[str], layers: list[int], steps: list[int]
) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records), "baseline": {}, "variants": {}, "attention": {}, "buckets": {}}
    base_rows = [r["baseline_metrics"] for r in records]
    for key in ("ade", "fde", "yaw_err_last16", "length_ratio", "pred_length", "gt_length"):
        out["baseline"][key] = _mean(base_rows, key)
    out["baseline"]["success_20cm"] = _mean(base_rows, "success")
    for key in ("endpoint_fail", "yaw_large", "sign_mismatch", "length_overshoot", "stop_overshoot"):
        out["baseline"][key] = _mean(base_rows, key)
    out["buckets"]["baseline"] = summarize_geometry_buckets(base_rows)

    for variant in variants:
        rows = [r["variants"][variant] for r in records if variant in r.get("variants", {})]
        out["variants"][variant] = {
            "ade": _mean(rows, "ade"),
            "fde": _mean(rows, "fde"),
            "yaw_err_last16": _mean(rows, "yaw_err_last16"),
            "length_ratio": _mean(rows, "length_ratio"),
            "success_20cm": _mean(rows, "success"),
            "endpoint_fail": _mean(rows, "endpoint_fail"),
            "yaw_large": _mean(rows, "yaw_large"),
            "sign_mismatch": _mean(rows, "sign_mismatch"),
            "delta_ade_vs_baseline": _mean(rows, "delta_ade_vs_baseline"),
            "delta_fde_vs_baseline": _mean(rows, "delta_fde_vs_baseline"),
            "mean_abs_dyaw_delta_deg": _mean(rows, "mean_abs_dyaw_delta_deg"),
            "endpoint_delta_m": _mean(rows, "endpoint_delta_m"),
        }
        out["buckets"][variant] = summarize_geometry_buckets(rows)

    for step in steps:
        out["attention"][str(step)] = {}
        for layer in layers:
            rows = [
                r.get("attention", {}).get(str(step), {}).get(str(layer), {})
                for r in records
                if r.get("attention", {}).get(str(step), {}).get(str(layer))
            ]
            if not rows:
                continue
            out["attention"][str(step)][str(layer)] = {
                "action_to_und": _mean(rows, "action_to_und"),
                "action_to_state": _mean(rows, "action_to_state"),
                "action_to_action_total": _mean(rows, "action_to_action_total"),
                "action_to_action_self_diag": _mean(rows, "action_to_action_self_diag"),
                "action_to_action_other": _mean(rows, "action_to_action_other"),
                "action_to_action_past": _mean(rows, "action_to_action_past"),
                "action_to_action_future": _mean(rows, "action_to_action_future"),
                "future_over_action_other": _mean(rows, "future_over_action_other"),
            }

    groups = {
        "straight": lambda m: (
            abs(float(m.get("gt_endpoint_yaw", 0.0))) < 10.0 and float(m.get("gt_abs_endpoint_y", 0.0)) < 0.10
        ),
        "turn": lambda m: (
            abs(float(m.get("gt_endpoint_yaw", 0.0))) >= 10.0 or float(m.get("gt_abs_endpoint_y", 0.0)) >= 0.10
        ),
        "bad_baseline": lambda m: float(m.get("fde", 0.0)) >= 0.6,
    }
    out["groups"] = {}
    for group, pred in groups.items():
        selected = [r for r in records if pred(r["baseline_metrics"])]
        out["groups"][group] = {"n": len(selected), "variants": {}}
        for variant in ["baseline", *variants]:
            key = "baseline_metrics" if variant == "baseline" else None
            rows = (
                [r[key] for r in selected]
                if key
                else [r["variants"][variant] for r in selected if variant in r["variants"]]
            )
            out["groups"][group]["variants"][variant] = {
                "ade": _mean(rows, "ade"),
                "fde": _mean(rows, "fde"),
                "yaw_err_last16": _mean(rows, "yaw_err_last16"),
                "success_20cm": _mean(rows, "success"),
                "sign_mismatch": _mean(rows, "sign_mismatch"),
                "delta_ade_vs_baseline": _mean(rows, "delta_ade_vs_baseline") if variant != "baseline" else 0.0,
                "delta_fde_vs_baseline": _mean(rows, "delta_fde_vs_baseline") if variant != "baseline" else 0.0,
            }
    return out


def _select_dataset(vla_dataset, indices: list[int]):
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if is_streaming_vla_dataset(vla_dataset):
        return IndexedIterableDataset(vla_dataset, indices)
    return Subset(vla_dataset, indices)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = _parse_layers(args.layers)
    steps = _parse_layers(args.denoise_steps)
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    num_layers = len(list(flow_model._decoder().layers(flow_model.generator_model)))
    late_layers = _parse_layer_range(args.late_layers, num_layers)
    state_mode = getattr(flow_model.config, "state_input_mode", getattr(model.config, "state_input_mode", "gen"))
    has_state = uses_gen_state(state_mode)
    print(f"[info] state_input_mode={state_mode} has_gen_state={has_state}")
    print(f"[info] layers={layers} denoise_steps={steps} late_layers={min(late_layers)}:{max(late_layers)}")
    print(f"[info] variants={variants}")

    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)
    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    else:
        indices = list(range(min(args.num_samples, len(vla_dataset))))
    if not indices:
        raise ValueError("No samples selected")
    loader = DataLoader(
        _select_dataset(vla_dataset, indices), batch_size=1, shuffle=False, collate_fn=collator, num_workers=0
    )

    records: list[dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if i >= len(indices):
            break
        sample_id = indices[i]
        instruction = batch.get("instruction", [""])[0]
        print(f"\n[sample {i + 1}/{len(indices)}] id={sample_id}")
        action_input = _move_action_input(batch, args.device)
        und_context = _und_context_from_batch(model, batch, action_input, args.device, dtype)
        state = _state_from_action_input(flow_model, action_input, args.device, dtype)
        gt_actions = action_input.get("action")

        with torch.no_grad():
            baseline_norm, attn_data = _predict(
                flow_model,
                und_context,
                state,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + i,
                collect_layers=set(layers),
                collect_denoise_steps=set(steps),
                variant="baseline",
                late_layers=late_layers,
                late_offdiag_scale=args.late_offdiag_scale,
                has_state=has_state,
            )
        baseline = normalizer.denormalize_action_pred(baseline_norm[..., :4])
        gt_eval = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        base_metrics = _trajectory_metrics(baseline, gt_eval, instruction, sample_id)
        print(
            f"  baseline ADE={base_metrics['ade']:.4f} FDE={base_metrics['fde']:.4f} "
            f"yaw={base_metrics['yaw_err_last16']:.1f} sign={base_metrics.get('sign_mismatch')}"
        )

        attention: dict[str, dict[str, Any]] = {}
        for step, step_data in attn_data.items():
            attention[str(step)] = {}
            for layer, weights in step_data["weights"].items():
                attention[str(step)][str(layer)] = _attention_decomp(
                    weights,
                    int(step_data["und_len"]),
                    int(step_data["gen_len"]),
                    has_state,
                )

        variant_results: dict[str, Any] = {}
        for variant in variants:
            with torch.no_grad():
                pred_norm, _ = _predict(
                    flow_model,
                    und_context,
                    state,
                    num_inference_steps=args.num_inference_steps,
                    seed=args.seed + i,
                    collect_layers=set(),
                    collect_denoise_steps=set(),
                    variant=variant,
                    late_layers=late_layers,
                    late_offdiag_scale=args.late_offdiag_scale,
                    has_state=has_state,
                )
            pred = normalizer.denormalize_action_pred(pred_norm[..., :4])
            metrics = _trajectory_metrics(pred, gt_eval, instruction, sample_id)
            metrics.update(_delta_metrics(pred, baseline))
            variant_results[variant] = metrics
            print(
                f"  {variant}: ADE={metrics['ade']:.4f} FDE={metrics['fde']:.4f} "
                f"yaw={metrics['yaw_err_last16']:.1f} dADE={metrics['delta_ade_vs_baseline']:.4f} "
                f"dYaw={metrics['mean_abs_dyaw_delta_deg']:.1f}"
            )

        records.append(
            {
                "sample_id": sample_id,
                "instruction": instruction,
                "baseline_metrics": base_metrics,
                "attention": attention,
                "variants": variant_results,
            }
        )

    summary = _summarize(records, variants, layers, steps)
    output = {
        "checkpoint": args.checkpoint,
        "dataset_config": args.dataset_config,
        "state_input_mode": str(state_mode),
        "has_gen_state": bool(has_state),
        "layers": layers,
        "denoise_steps": steps,
        "late_layers": sorted(late_layers),
        "num_inference_steps": args.num_inference_steps,
        "late_offdiag_scale": args.late_offdiag_scale,
        "summary": summary,
        "records": records,
    }
    out_json = output_dir / "action_self_attention_ablation_summary.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    lines = [
        "Action Self-Attention Ablation Report",
        f"checkpoint: {args.checkpoint}",
        f"samples: {len(records)}",
        f"variants: {', '.join(variants)}",
        f"late_layers: {min(late_layers)}:{max(late_layers)}",
        "",
        "Baseline:",
        json.dumps(summary["baseline"], indent=2, ensure_ascii=False),
        "",
        "Baseline attention:",
        json.dumps(summary["attention"], indent=2, ensure_ascii=False),
        "",
        "Variant means:",
        json.dumps(summary["variants"], indent=2, ensure_ascii=False),
        "",
        "Groups:",
        json.dumps(summary["groups"], indent=2, ensure_ascii=False),
    ]
    (output_dir / "report.txt").write_text("\n".join(lines))
    print(f"\n[save] {out_json}")
    print(f"[save] {output_dir / 'report.txt'}")


if __name__ == "__main__":
    main()
