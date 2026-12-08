#!/usr/bin/env python3
"""Eval-time und segment ablations for layerwise action-flow generators.

This diagnostic asks which already-built understanding channel causally affects the
generator: visual tokens, instruction/text tokens, or injected history-action
tokens. It zeroes selected understanding embeddings after VLM/video_vit encoding and
before the action-flow generator. It is an analysis-only probe, not a runtime setting.
"""

from __future__ import annotations

import argparse
import json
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

from enactive_analyze_action_future_self_attention import (  # noqa: E402
    _delta_metrics,
    _move_action_input,
    _select_dataset,
    _state_from_action_input,
    _trajectory_metrics,
)
from enactive_analyze_eval_attention import (  # noqa: E402
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
    segment_und_tokens_hist,
)
from enactive.evaluation.open_loop.metrics import summarize_geometry_buckets  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Und segment embedding ablation")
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
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--variants",
        default="zero_vision,zero_text,zero_hist_action,zero_cot,zero_nonvisual",
        help="Comma-separated ablations.",
    )
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/und_segment_ablation"),
    )
    return p.parse_args()


def _move_batch_inputs(batch: dict[str, Any], device: str, dtype: torch.dtype) -> dict[str, Any]:
    keys = (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
    )
    out = {}
    for key in keys:
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            if key in {"pixel_values", "pixel_values_videos"}:
                out[key] = value.to(device=device, dtype=dtype)
            else:
                out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _build_und_and_segments(model, processor, batch: dict[str, Any], action_input: BatchFeature, device: str, dtype: torch.dtype):
    tensors = _move_batch_inputs(batch, device, dtype)
    input_ids = tensors["input_ids"]
    segments = segment_und_tokens_hist(input_ids, processor)
    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=input_ids,
            attention_mask=tensors["attention_mask"],
            pixel_values=tensors.get("pixel_values"),
            image_grid_thw=tensors.get("image_grid_thw"),
            pixel_values_videos=tensors.get("pixel_values_videos"),
            video_grid_thw=tensors.get("video_grid_thw"),
            past_actions=action_input.get("past_actions"),
        )
    understander_condition = condition_result["understander_condition"]
    if isinstance(understander_condition, BatchFeature):
        und_context = understander_condition
    elif isinstance(understander_condition, dict):
        und_context = BatchFeature(understander_condition)
    else:
        und_context = model.generator.flow_model._get_und_context(understander_condition)

    und_len = int(und_context["inputs_embeds"].shape[1])
    if und_len != len(segments):
        orig_len = len(segments)
        new_segments: dict[int, str] = {}
        vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        ids_list = input_ids[0].tolist()
        positions = [j for j, tid in enumerate(ids_list) if tid == vision_end_id]
        inject_pos = positions[-1] + 1 if positions else 0
        num_hist = und_len - orig_len
        for pos, seg in segments.items():
            if pos < inject_pos:
                new_segments[pos] = seg
            else:
                new_segments[pos + num_hist] = seg
        for h in range(max(0, num_hist)):
            new_segments[inject_pos + h] = "hist_action"
        segments = new_segments
    return und_context, segments


def _clone_und_context(und_context: BatchFeature) -> BatchFeature:
    cloned = {}
    for key, value in und_context.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.clone()
        else:
            cloned[key] = value
    return BatchFeature(cloned)


def _positions_for_variant(segments: dict[int, str], und_len: int, variant: str) -> list[int]:
    if variant == "baseline":
        return []
    wanted: set[str]
    if variant == "zero_vision":
        wanted = {"image", "video"}
    elif variant == "zero_text":
        wanted = {"text"}
    elif variant == "zero_hist_action":
        wanted = {"hist_action"}
    elif variant == "zero_cot":
        wanted = {"cot"}
    elif variant == "zero_nonvisual":
        wanted = {"text", "cot", "hist_action"}
    elif variant == "zero_all_und":
        wanted = {"image", "video", "text", "cot", "hist_action"}
    else:
        raise ValueError(f"Unknown und segment ablation variant: {variant}")
    return sorted(pos for pos, seg in segments.items() if pos < und_len and seg in wanted)


def _ablate_und(und_context: BatchFeature, segments: dict[int, str], variant: str) -> tuple[BatchFeature, dict[str, Any]]:
    ctx = _clone_und_context(und_context)
    embeds = ctx["inputs_embeds"].clone()
    und_len = int(embeds.shape[1])
    positions = _positions_for_variant(segments, und_len, variant)
    if positions:
        pos_tensor = torch.tensor(positions, device=embeds.device, dtype=torch.long)
        embeds[:, pos_tensor, :] = 0
    ctx["inputs_embeds"] = embeds
    counts: dict[str, int] = {}
    for pos, seg in segments.items():
        if pos < und_len:
            counts[seg] = counts.get(seg, 0) + 1
    return ctx, {"zeroed_positions": len(positions), "segment_counts": counts}


def _predict(flow_model, und_context: BatchFeature, action_input: BatchFeature, *, num_inference_steps: int, seed: int):
    torch.manual_seed(seed)
    with torch.no_grad():
        return flow_model.get_action(
            condition=BatchFeature({"nav_embeddings": und_context, "pi_und_context": und_context}),
            observation=BatchFeature({}),
            action_input=action_input,
            num_inference_steps=num_inference_steps,
        )["action_pred"][..., :4]


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    return float(np.mean(vals)) if vals else 0.0


def _summarize(records: list[dict[str, Any]], variants: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n": len(records), "baseline": {}, "variants": {}, "buckets": {}}
    base_rows = [r["baseline_metrics"] for r in records]
    for key in ("ade", "fde", "yaw_err_last16", "length_ratio", "pred_length", "gt_length"):
        summary["baseline"][key] = _mean(base_rows, key)
    summary["baseline"]["success_20cm"] = _mean(base_rows, "success")
    for key in ("endpoint_fail", "yaw_large", "sign_mismatch", "length_overshoot", "stop_overshoot"):
        summary["baseline"][key] = _mean(base_rows, key)
    summary["buckets"]["baseline"] = summarize_geometry_buckets(base_rows)

    for variant in variants:
        rows = [r["variants"][variant] for r in records if variant in r.get("variants", {})]
        summary["variants"][variant] = {
            "ade": _mean(rows, "ade"),
            "fde": _mean(rows, "fde"),
            "yaw_err_last16": _mean(rows, "yaw_err_last16"),
            "success_20cm": _mean(rows, "success"),
            "endpoint_fail": _mean(rows, "endpoint_fail"),
            "yaw_large": _mean(rows, "yaw_large"),
            "sign_mismatch": _mean(rows, "sign_mismatch"),
            "delta_ade_vs_baseline": _mean(rows, "delta_ade_vs_baseline"),
            "delta_fde_vs_baseline": _mean(rows, "delta_fde_vs_baseline"),
            "mean_abs_dyaw_delta_deg": _mean(rows, "mean_abs_dyaw_delta_deg"),
            "endpoint_delta_m": _mean(rows, "endpoint_delta_m"),
            "zeroed_positions": _mean(rows, "zeroed_positions"),
        }
        summary["buckets"][variant] = summarize_geometry_buckets(rows)
    segment_counts: dict[str, list[float]] = {}
    for rec in records:
        for key, val in rec.get("segment_counts", {}).items():
            segment_counts.setdefault(key, []).append(float(val))
    summary["segment_counts_mean"] = {
        key: float(np.mean(vals)) for key, vals in sorted(segment_counts.items())
    }
    return summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)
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
    loader = DataLoader(_select_dataset(vla_dataset, indices), batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    records: list[dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if i >= len(indices):
            break
        sample_id = indices[i]
        instruction = batch.get("instruction", [""])[0]
        print(f"\n[sample {i + 1}/{len(indices)}] id={sample_id}")
        action_input = _move_action_input(batch, args.device)
        und_context, segments = _build_und_and_segments(model, processor, batch, action_input, args.device, dtype)
        state = _state_from_action_input(flow_model, action_input, args.device, dtype)
        action_input["state"] = state
        gt_actions = action_input.get("action")

        baseline_norm = _predict(
            flow_model,
            und_context,
            action_input,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed + i,
        )
        baseline = normalizer.denormalize_action_pred(baseline_norm[..., :4])
        gt_eval = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        base_metrics = _trajectory_metrics(baseline, gt_eval, instruction, sample_id)
        print(
            f"  baseline ADE={base_metrics['ade']:.4f} FDE={base_metrics['fde']:.4f} "
            f"yaw={base_metrics['yaw_err_last16']:.1f}"
        )

        segment_counts: dict[str, int] = {}
        und_len = int(und_context["inputs_embeds"].shape[1])
        for pos, seg in segments.items():
            if pos < und_len:
                segment_counts[seg] = segment_counts.get(seg, 0) + 1

        variant_results: dict[str, Any] = {}
        for variant in variants:
            ablated_ctx, ablation_info = _ablate_und(und_context, segments, variant)
            pred_norm = _predict(
                flow_model,
                ablated_ctx,
                action_input,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + i,
            )
            pred = normalizer.denormalize_action_pred(pred_norm[..., :4])
            metrics = _trajectory_metrics(pred, gt_eval, instruction, sample_id)
            metrics.update(_delta_metrics(pred, baseline))
            metrics["zeroed_positions"] = int(ablation_info["zeroed_positions"])
            variant_results[variant] = metrics
            print(
                f"  {variant}: zeroed={metrics['zeroed_positions']} "
                f"dADE={metrics['delta_ade_vs_baseline']:.4f} "
                f"dFDE={metrics['delta_fde_vs_baseline']:.4f} "
                f"dYaw={metrics['mean_abs_dyaw_delta_deg']:.2f}"
            )

        records.append(
            {
                "sample_id": sample_id,
                "instruction": instruction,
                "segment_counts": segment_counts,
                "baseline_metrics": base_metrics,
                "variants": variant_results,
            }
        )

    summary = _summarize(records, variants)
    output = {
        "checkpoint": args.checkpoint,
        "dataset_config": args.dataset_config,
        "num_inference_steps": args.num_inference_steps,
        "variants": variants,
        "summary": summary,
        "records": records,
    }
    out_json = output_dir / "und_segment_ablation_summary.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    report = output_dir / "report.txt"
    lines = [
        "Und Segment Ablation Report",
        f"checkpoint: {args.checkpoint}",
        f"samples: {len(records)}",
        f"variants: {', '.join(variants)}",
        "",
        "Segment counts mean:",
        json.dumps(summary["segment_counts_mean"], indent=2, ensure_ascii=False),
        "",
        "Baseline:",
        json.dumps(summary["baseline"], indent=2, ensure_ascii=False),
        "",
        "Variant means:",
        json.dumps(summary["variants"], indent=2, ensure_ascii=False),
    ]
    report.write_text("\n".join(lines))
    print(f"\n[save] {out_json}")
    print(f"[save] {report}")


if __name__ == "__main__":
    main()
