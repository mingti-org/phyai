#!/usr/bin/env python3
"""Probe whether gen-stream state token causes late action-prior dominance.

This is an evaluation-only diagnostic. It does not modify the model or the
training loop. It answers two concrete questions:

1. In action-generator self-attention, do action tokens attend mostly to the
   gen state token or to other action trajectory tokens?
2. If the gen state is zeroed or action->state attention is blocked during
   inference, does the predicted trajectory change materially?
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
from torch.utils.data import DataLoader
from transformers import BatchFeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_eval_attention import (  # noqa: E402
    classify_sample,
    compute_trajectory_metrics,
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.models.common.state_input import uses_gen_state  # noqa: E402
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import make_attn_mask, repeat_kv  # noqa: E402
from sample_sources import IndexedIterableDataset, select_eval_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze gen state-token dependency")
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
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--layers", default="0,13,27")
    p.add_argument("--denoise_steps", default="0,3")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=str(PROJECT_ROOT / "outputs/model_analysis/gen_state_dependency"))
    return p.parse_args()


def _move_action_input(batch: dict[str, Any], device: str) -> BatchFeature:
    action_input = batch.get("action_input", {})
    out = {}
    for key, value in action_input.items():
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
    understander_condition = condition_result["understander_condition"]
    if isinstance(understander_condition, BatchFeature):
        return understander_condition
    if isinstance(understander_condition, dict):
        return BatchFeature(understander_condition)
    return model.generator.flow_model._get_und_context(understander_condition)


def _state_from_action_input(model, action_input: BatchFeature, device: str, dtype: torch.dtype) -> torch.Tensor:
    state = action_input.get("state")
    if state is None:
        state_dim = model.generator.flow_model.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
    elif state.ndim == 2:
        state = state.unsqueeze(0)
    return state.to(device=device, dtype=dtype)


def _manual_gen_forward(
    flow_model,
    und_context: BatchFeature,
    und_cache,
    gen_tokens: torch.Tensor,
    gen_input_mask: torch.Tensor,
    gen_position_ids: torch.Tensor,
    adarms_cond: torch.Tensor,
    *,
    collect_layers: set[int] | None = None,
    block_action_to_state: bool = False,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], int]:
    """Run generation forward and optionally collect attention weights.

    When ``block_action_to_state`` is true, action-token queries cannot attend
    to the generation state token at any layer. This is an inference-only causal
    probe, not a proposed runtime setting.
    """

    collect_layers = collect_layers or set()
    decoder = flow_model._decoder()
    und_pad_mask = und_context["und_pad_mask"]
    gen_len = gen_tokens.shape[1]
    und_len = und_pad_mask.shape[1]

    und_attn_mask = und_pad_mask[:, None, :].expand(-1, gen_len, -1).clone()
    gen_ar = torch.zeros_like(gen_input_mask)
    gen_ar[:, 0] = 1
    gen_attn_mask = make_attn_mask(gen_input_mask, gen_ar)
    full_mask = torch.cat([und_attn_mask, gen_attn_mask], dim=-1)
    if block_action_to_state and gen_len > 1:
        full_mask[:, 1:, und_len] = False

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

        if layer_idx in collect_layers:
            num_groups = decoder.num_key_value_groups(gen_layer)
            k_expanded = repeat_kv(k_all, num_groups)
            v_expanded = repeat_kv(v_all, num_groups)
            scale = 1.0 / math.sqrt(q_s.shape[-1])
            scores = torch.matmul(q_s, k_expanded.transpose(-2, -1)) * scale
            attn_bias = torch.zeros_like(scores)
            attn_bias.masked_fill_(~full_mask[:, None, :, :], torch.finfo(scores.dtype).min)
            weights = torch.softmax((scores + attn_bias).float(), dim=-1).to(scores.dtype)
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
    collect_layers: set[int] | None = None,
    collect_denoise_steps: set[int] | None = None,
    variant: str = "baseline",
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
    collect_layers = collect_layers or set()
    collect_denoise_steps = collect_denoise_steps or set()

    use_zero_state_input = variant == "zero_state_input"
    use_zero_state_token = variant == "zero_state_token"
    use_block_action_to_state = variant == "block_action_to_state_attention"
    state_for_gen = torch.zeros_like(state) if use_zero_state_input else state

    while time_val >= -dt_val / 2:
        t = max(0.0, min(1.0, time_val))
        time_tensor = torch.full((batch_size,), t, device=device, dtype=torch.float32)
        action_features, adarms_cond = flow_model._build_action_gen(actions, time_tensor)
        gen_tokens, gen_input_mask, gen_position_ids = flow_model._build_gen_tokens(
            und_context=und_context,
            state=state_for_gen,
            action_features=action_features,
        )
        if use_zero_state_token and gen_tokens.shape[1] > 1:
            gen_tokens = gen_tokens.clone()
            gen_tokens[:, 0, :] = 0

        step_collect_layers = collect_layers if step_idx in collect_denoise_steps else set()
        gen_out, attn_weights, und_len = _manual_gen_forward(
            flow_model,
            und_context,
            und_cache,
            gen_tokens,
            gen_input_mask,
            gen_position_ids,
            adarms_cond,
            collect_layers=step_collect_layers,
            block_action_to_state=use_block_action_to_state,
        )
        action_start = 1 if uses_gen_state(getattr(flow_model.config, "state_input_mode", "gen")) else 0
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


def _decompose_gen_attention(weights: torch.Tensor, und_len: int, gen_len: int, has_state: bool) -> dict[str, Any]:
    avg = weights.float().mean(dim=(0, 1))  # [gen_len, und_len + gen_len]
    und_cols = slice(0, und_len)
    gen_base = und_len

    if has_state and gen_len > 1:
        action_rows = list(range(1, gen_len))
        state_row = 0
        state_col = gen_base
        action_cols = list(range(gen_base + 1, gen_base + gen_len))
    else:
        action_rows = list(range(gen_len))
        state_row = None
        state_col = None
        action_cols = list(range(gen_base, gen_base + gen_len))

    action_attn = avg[action_rows, :] if action_rows else avg[:0, :]
    action_to_und = float(action_attn[:, und_cols].sum(dim=-1).mean().item()) if action_rows else 0.0
    action_to_action_total = (
        float(action_attn[:, action_cols].sum(dim=-1).mean().item()) if action_rows and action_cols else 0.0
    )
    action_to_state = float(action_attn[:, state_col].mean().item()) if action_rows and state_col is not None else 0.0
    action_self_diag = 0.0
    if action_rows:
        diag_vals = [avg[row, gen_base + row].item() for row in action_rows]
        action_self_diag = float(np.mean(diag_vals))
    action_to_action_other = max(0.0, action_to_action_total - action_self_diag)

    result = {
        "action_to_und": action_to_und,
        "action_to_state": action_to_state,
        "action_to_action_total": action_to_action_total,
        "action_to_action_self_diag": action_self_diag,
        "action_to_action_other": action_to_action_other,
        "action_self_total": action_to_state + action_to_action_total,
        "action_to_state_over_self": (
            action_to_state / (action_to_state + action_to_action_total)
            if (action_to_state + action_to_action_total) > 1e-12
            else 0.0
        ),
        "per_action_to_state": (
            [float(avg[row, state_col].item()) for row in action_rows] if state_col is not None else []
        ),
    }

    if state_row is not None:
        state_attn = avg[state_row, :]
        result.update(
            {
                "state_query_to_und": float(state_attn[und_cols].sum().item()),
                "state_query_to_state": float(state_attn[state_col].item()),
                "state_query_to_action": float(state_attn[action_cols].sum().item()) if action_cols else 0.0,
            }
        )
    return result


def _traj_xy(actions: torch.Tensor) -> np.ndarray:
    arr = actions[0, :, :4].detach().float().cpu().numpy()
    return relative_action_to_trajectory(np.array([0, 0, 0, 0], dtype=np.float64), arr, degree=True)[:, :2]


def _delta_metrics(candidate: torch.Tensor, baseline: torch.Tensor) -> dict[str, float]:
    cand = _traj_xy(candidate)
    base = _traj_xy(baseline)
    h = min(len(cand), len(base))
    disp = np.linalg.norm(cand[:h] - base[:h], axis=1)
    dyaw = candidate[0, :h, 3].detach().float().cpu().numpy() - baseline[0, :h, 3].detach().float().cpu().numpy()
    return {
        "delta_ade_vs_baseline": float(disp.mean()),
        "delta_fde_vs_baseline": float(disp[-1]),
        "mean_abs_dyaw_delta_deg": float(np.mean(np.abs(dyaw))),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    return float(np.mean(vals)) if vals else 0.0


def _summarize(records: list[dict[str, Any]], layers: list[int], denoise_steps: list[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n": len(records), "attention": {}, "ablations": {}}
    for step in denoise_steps:
        step_key = str(step)
        summary["attention"][step_key] = {}
        for layer in layers:
            rows = []
            for rec in records:
                item = rec.get("attention", {}).get(step_key, {}).get(str(layer))
                if item:
                    rows.append(item)
            if not rows:
                continue
            summary["attention"][step_key][str(layer)] = {
                "action_to_und": _mean(rows, "action_to_und"),
                "action_to_state": _mean(rows, "action_to_state"),
                "action_to_action_total": _mean(rows, "action_to_action_total"),
                "action_to_action_self_diag": _mean(rows, "action_to_action_self_diag"),
                "action_to_action_other": _mean(rows, "action_to_action_other"),
                "action_to_state_over_self": _mean(rows, "action_to_state_over_self"),
                "state_query_to_und": _mean(rows, "state_query_to_und"),
                "state_query_to_state": _mean(rows, "state_query_to_state"),
                "state_query_to_action": _mean(rows, "state_query_to_action"),
            }
    variants = ["zero_state_input", "zero_state_token", "block_action_to_state_attention"]
    for variant in variants:
        rows = [rec["ablations"][variant] for rec in records if variant in rec.get("ablations", {})]
        summary["ablations"][variant] = {
            "delta_ade_vs_baseline": _mean(rows, "delta_ade_vs_baseline"),
            "delta_fde_vs_baseline": _mean(rows, "delta_fde_vs_baseline"),
            "mean_abs_dyaw_delta_deg": _mean(rows, "mean_abs_dyaw_delta_deg"),
            "ade_vs_gt": _mean(rows, "ade_vs_gt"),
            "fde_vs_gt": _mean(rows, "fde_vs_gt"),
        }
    summary["baseline"] = {
        "ade_vs_gt": _mean([rec["baseline_metrics"] for rec in records], "ade"),
        "fde_vs_gt": _mean([rec["baseline_metrics"] for rec in records], "fde"),
        "yaw_err_last16": _mean([rec["baseline_metrics"] for rec in records], "yaw_err_last16"),
        "state_abs_mean": _mean([rec["state_stats"] for rec in records], "abs_mean"),
        "state_abs_max": _mean([rec["state_stats"] for rec in records], "abs_max"),
    }
    return summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    denoise_steps = [int(x) for x in args.denoise_steps.split(",") if x.strip()]

    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    state_mode = getattr(flow_model.config, "state_input_mode", getattr(model.config, "state_input_mode", "gen"))
    has_gen_state = uses_gen_state(state_mode)
    print(f"[info] state_input_mode={state_mode}, has_gen_state={has_gen_state}")

    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)
    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    else:
        indices = list(range(min(args.num_samples, len(vla_dataset))))
    if not indices:
        raise ValueError("No samples selected")
    if is_streaming_vla_dataset(vla_dataset):
        test_dataset = IndexedIterableDataset(vla_dataset, indices)
    else:
        test_dataset = select_eval_dataset(vla_dataset, indices)
    loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    records: list[dict[str, Any]] = []
    variants = ["zero_state_input", "zero_state_token", "block_action_to_state_attention"]
    for i, batch in enumerate(loader):
        if i >= len(indices):
            break
        sample_id = indices[i]
        print(f"\n[sample {i + 1}/{len(indices)}] {sample_id}")
        action_input = _move_action_input(batch, args.device)
        und_context = _und_context_from_batch(model, batch, action_input, args.device, dtype)
        state = _state_from_action_input(model, action_input, args.device, dtype)
        gt_actions = action_input.get("action")

        state_f = state.detach().float()
        state_stats = {
            "abs_mean": float(state_f.abs().mean().item()),
            "abs_max": float(state_f.abs().max().item()),
            "first4": [float(x) for x in state_f.reshape(-1)[:4].cpu().tolist()],
        }
        print(
            f"  state abs_mean={state_stats['abs_mean']:.6f}, abs_max={state_stats['abs_max']:.6f}, first4={state_stats['first4']}"
        )

        with torch.no_grad():
            baseline_norm, attn_data = _predict(
                flow_model,
                und_context,
                state,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + i,
                collect_layers=set(layers),
                collect_denoise_steps=set(denoise_steps),
                variant="baseline",
            )
        baseline = normalizer.denormalize_action_pred(baseline_norm[..., :4])
        gt_eval = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        baseline_metrics = compute_trajectory_metrics(baseline, gt_eval)
        print(
            "  baseline "
            f"ADE={baseline_metrics['ade']:.4f} FDE={baseline_metrics['fde']:.4f} "
            f"yaw={baseline_metrics['yaw_err_last16']:.2f}"
        )

        attention: dict[str, dict[str, Any]] = {}
        for step, step_data in attn_data.items():
            step_key = str(step)
            attention[step_key] = {}
            for layer, weights in step_data["weights"].items():
                attention[step_key][str(layer)] = _decompose_gen_attention(
                    weights,
                    und_len=int(step_data["und_len"]),
                    gen_len=int(step_data["gen_len"]),
                    has_state=has_gen_state,
                )

        ablations: dict[str, Any] = {}
        for variant in variants:
            if variant != "zero_state_input" and not has_gen_state:
                continue
            with torch.no_grad():
                pred_norm, _ = _predict(
                    flow_model,
                    und_context,
                    state,
                    num_inference_steps=args.num_inference_steps,
                    seed=args.seed + i,
                    variant=variant,
                )
            pred = normalizer.denormalize_action_pred(pred_norm[..., :4])
            delta = _delta_metrics(pred, baseline)
            metrics = compute_trajectory_metrics(pred, gt_eval)
            ablations[variant] = {
                **delta,
                "ade_vs_gt": metrics["ade"],
                "fde_vs_gt": metrics["fde"],
                "yaw_err_last16": metrics["yaw_err_last16"],
            }
            print(
                f"  {variant}: dADE={delta['delta_ade_vs_baseline']:.4f} "
                f"dFDE={delta['delta_fde_vs_baseline']:.4f} "
                f"dYaw={delta['mean_abs_dyaw_delta_deg']:.2f} "
                f"ADEgt={metrics['ade']:.4f}"
            )

        records.append(
            {
                "sample_id": sample_id,
                "instruction": batch.get("instruction", [""])[0],
                "quality": classify_sample(baseline_metrics),
                "state_stats": state_stats,
                "baseline_metrics": baseline_metrics,
                "attention": attention,
                "ablations": ablations,
            }
        )

    summary = _summarize(records, layers, denoise_steps)
    output = {
        "checkpoint": args.checkpoint,
        "dataset_config": args.dataset_config,
        "state_input_mode": str(state_mode),
        "has_gen_state": bool(has_gen_state),
        "layers": layers,
        "denoise_steps": denoise_steps,
        "num_inference_steps": args.num_inference_steps,
        "summary": summary,
        "records": records,
    }
    out_json = output_dir / "gen_state_dependency_summary.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    report = output_dir / "report.txt"
    lines = [
        "Generation State Dependency Report",
        f"checkpoint: {args.checkpoint}",
        f"state_input_mode: {state_mode}",
        f"samples: {len(records)}",
        "",
        "Baseline:",
        json.dumps(summary["baseline"], indent=2, ensure_ascii=False),
        "",
        "Attention means:",
        json.dumps(summary["attention"], indent=2, ensure_ascii=False),
        "",
        "Ablation means:",
        json.dumps(summary["ablations"], indent=2, ensure_ascii=False),
    ]
    report.write_text("\n".join(lines))

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[saved] {out_json}")
    print(f"[saved] {report}")


if __name__ == "__main__":
    main()
