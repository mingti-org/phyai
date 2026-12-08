#!/usr/bin/env python3
"""Probe whether VGGT geometry tokens affect layerwise action-flow action prediction.

This script is intentionally causal-first:

1. Build the normal eval und through the same collator/model path used by
   eval_trained_data.py, including ``geometry_memory_pixel_values`` and
   ``geometry_token_spans``.
2. Measure gradient saliency of the PI action output with respect to und
   embeddings, grouped by text/current-image/history-action/VGGT-geometry.
3. Re-run the same denoising seed after zeroing, masking, or shuffling the
   geometry span. If the action changes, the geometry path is not dead.
4. Optionally collect action-flow generator attention mass by segment.

The resulting JSON and plots are meant to answer: "VGGT tokens are present, but
does the policy actually use them?"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import BatchFeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from enactive_analyze_eval_attention import (  # noqa: E402
    classify_sample,
    compute_trajectory_metrics,
    extract_attention_cached_inference,
    load_eval_dataloader,
    load_model,
    segment_und_tokens_hist,
)
from enactive_visualize_generator_attention import (  # noqa: E402
    _run_denoising_loop,
    compute_gradient_saliency,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/model_analysis/vggt_geometry_usage"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze VGGT geometry-token usage in layerwise action-flow")
    p.add_argument("--checkpoint", required=True, help="VGGT layerwise action-flow checkpoint path")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--sample_ids", default=None, help="Comma-separated dataset indices")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--num_grad_seeds", type=int, default=1)
    p.add_argument("--ablation_seed", type=int, default=42)
    p.add_argument("--attention_layers", default="0,14,27")
    p.add_argument("--attention_denoise_steps", default="0")
    p.add_argument("--skip_attention", action="store_true")
    p.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    return p.parse_args()


def _move_tensor(value: Any, *, device: str, dtype: torch.dtype | None = None) -> Any:
    if not isinstance(value, torch.Tensor):
        return value
    if dtype is not None and value.is_floating_point():
        return value.to(device=device, dtype=dtype)
    return value.to(device=device)


def _move_action_input(action_input: dict[str, Any], *, device: str, dtype: torch.dtype) -> BatchFeature:
    moved = {}
    for key, value in action_input.items():
        moved[key] = _move_tensor(value, device=device, dtype=dtype)
    return BatchFeature(moved)


def _batch_to_nav_kwargs(batch: dict[str, Any], *, device: str, dtype: torch.dtype) -> dict[str, Any]:
    float_keys = {
        "pixel_values",
        "pixel_values_videos",
        "visual_memory_pixel_values_videos",
    }
    keys = [
        "input_ids",
        "attention_mask",
        "prompt_input_ids",
        "prompt_attention_mask",
        "pixel_values",
        "image_grid_thw",
        "video_grid_thw",
        "pixel_values_videos",
        "visual_memory_pixel_values_videos",
        "visual_memory_video_grid_thw",
        "visual_memory_pose_delta",
        "visual_memory_frame_gaps",
        "visual_memory_global_step",
        "geometry_memory_pixel_values",
        "geometry_memory_pose_delta",
        "geometry_memory_frame_gaps",
        "geometry_memory_arc_gap_m",
        "geometry_memory_intrinsics",
        "geometry_token_spans",
        "prompt_geometry_token_spans",
    ]
    kwargs = {}
    for key in keys:
        if key not in batch:
            continue
        value = batch.get(key)
        if value is None:
            continue
        kwargs[key] = _move_tensor(value, device=device, dtype=dtype if key in float_keys else None)
    return kwargs


def _clone_und_context(und_context: BatchFeature) -> BatchFeature:
    cloned = {}
    for key, value in und_context.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.clone()
        elif isinstance(value, list):
            cloned[key] = [v.clone() if isinstance(v, torch.Tensor) else v for v in value]
        else:
            cloned[key] = value
    return BatchFeature(cloned)


def _expanded_geometry_span(
    geometry_token_spans: torch.Tensor,
    *,
    geometry_token_count: int,
) -> tuple[int, int, int]:
    marker_start = int(geometry_token_spans[0, 0].item())
    marker_end = int(geometry_token_spans[0, 1].item())
    marker_len = marker_end - marker_start
    return marker_start, marker_start + int(geometry_token_count), marker_len


def _align_segments_with_geometry(
    original_segments: dict[int, str],
    *,
    marker_start: int,
    marker_end: int,
    geometry_token_count: int,
) -> dict[int, str]:
    shift = int(geometry_token_count) - int(marker_end - marker_start)
    aligned: dict[int, str] = {}
    for pos, seg in original_segments.items():
        if pos < marker_start:
            aligned[pos] = seg
        elif pos >= marker_end:
            aligned[pos + shift] = seg
    for pos in range(marker_start, marker_start + int(geometry_token_count)):
        aligned[pos] = "geometry"
    return aligned


def _segment_saliency_summary(saliency: np.ndarray, segments: dict[int, str]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for pos, seg in segments.items():
        if 0 <= pos < len(saliency):
            totals[seg] += float(saliency[pos])
            counts[seg] += 1
    total = sum(totals.values())
    out = {}
    for seg in sorted(totals):
        out[f"{seg}_sum"] = totals[seg]
        out[f"{seg}_pct"] = totals[seg] / total if total > 0 else 0.0
        out[f"{seg}_mean"] = totals[seg] / max(1, counts[seg])
        out[f"{seg}_count"] = counts[seg]
    out["total_sum"] = total
    return out


def _attention_segment_summary(
    attn_weights: torch.Tensor,
    segments: dict[int, str],
    *,
    und_len: int,
) -> dict[str, float]:
    # attn_weights: [B, heads, gen_len, und_len + gen_len]
    avg = attn_weights.float().mean(dim=(0, 1, 2))
    und = avg[:und_len]
    gen = avg[und_len:]

    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for pos, seg in segments.items():
        if 0 <= pos < und_len:
            totals[seg] += float(und[pos].item())
            counts[seg] += 1
    cross_total = sum(totals.values())
    self_total = float(gen.sum().item())

    out = {
        "cross_total": cross_total,
        "self_total": self_total,
        "self_pct_total": self_total / (self_total + cross_total) if (self_total + cross_total) > 0 else 0.0,
    }
    for seg in sorted(totals):
        out[f"{seg}_cross_sum"] = totals[seg]
        out[f"{seg}_cross_pct"] = totals[seg] / cross_total if cross_total > 0 else 0.0
        out[f"{seg}_per_token"] = totals[seg] / max(1, counts[seg])
        out[f"{seg}_count"] = counts[seg]
    return out


def _apply_geometry_ablation(
    und_context: BatchFeature,
    span: tuple[int, int],
    mode: str,
    *,
    seed: int,
) -> BatchFeature:
    ctx = _clone_und_context(und_context)
    start, end = span
    if mode == "zero":
        ctx["inputs_embeds"][:, start:end, :] = 0
    elif mode == "mask":
        ctx["und_pad_mask"][:, start:end] = False
    elif mode == "shuffle":
        gen = torch.Generator(device=ctx["inputs_embeds"].device)
        gen.manual_seed(int(seed))
        perm = torch.randperm(end - start, generator=gen, device=ctx["inputs_embeds"].device)
        ctx["inputs_embeds"][:, start:end, :] = ctx["inputs_embeds"][:, start:end, :][:, perm, :]
    else:
        raise ValueError(f"Unsupported ablation mode: {mode}")
    return ctx


def _trajectory_delta(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    diff = (a.float() - b.float())[0]
    return {
        "mean_l2": float(diff.norm(dim=-1).mean().item()),
        "max_l2": float(diff.norm(dim=-1).max().item()),
        "endpoint_l2": float(diff[-1].norm().item()),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _plot_summary(results: list[dict[str, Any]], output_dir: Path) -> None:
    if not results:
        return
    segments = ["geometry", "image", "hist_action", "text", "video", "cot"]
    saliency_means = []
    for seg in segments:
        vals = [r["saliency"].get(f"{seg}_pct", 0.0) for r in results]
        saliency_means.append(float(np.mean(vals)) if vals else 0.0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(segments, saliency_means, color=["#d95f02", "#1b9e77", "#e6ab02", "#7570b3", "#66a61e", "#a6761d"])
    ax.set_ylabel("Gradient saliency share")
    ax.set_ylim(0, max(0.05, max(saliency_means) * 1.25))
    ax.set_title("Und gradient saliency by segment")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "geometry_saliency_share.png", dpi=160)
    plt.close(fig)

    modes = ["zero", "mask", "shuffle"]
    mode_means = []
    for mode in modes:
        vals = [r["ablations"][mode]["delta_vs_baseline"]["endpoint_l2"] for r in results if mode in r["ablations"]]
        mode_means.append(float(np.mean(vals)) if vals else 0.0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(modes, mode_means, color="#d95f02")
    ax.set_ylabel("Endpoint action delta vs baseline")
    ax.set_title("Causal effect of geometry-token ablations")
    fig.tight_layout()
    fig.savefig(output_dir / "geometry_ablation_action_delta.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, dtype = load_model(args.checkpoint, args.device)
    if args.device == "cpu":
        # Some submodules (geometry projector, head LN) load as fp32 while the
        # understander is bf16 from ckpt. Force the whole model to fp32 on CPU so
        # nn.Linear inputs/weights agree.
        model = model.to(torch.float32)
        dtype = torch.float32
    geometry_cfg = getattr(model.config, "geometry_memory", None)
    if not (isinstance(geometry_cfg, dict) and geometry_cfg.get("enabled", False)):
        raise RuntimeError("This checkpoint does not have geometry_memory.enabled=true")

    flow_model = model.generator.flow_model
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)

    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    streaming = is_streaming_vla_dataset(vla_dataset)
    if streaming:
        indices = list(range(min(args.num_samples, len(vla_dataset))))
        if args.sample_ids:
            print("[warn] --sample_ids ignored for streaming dataset")
        loader = DataLoader(vla_dataset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)
    else:
        if args.sample_ids:
            indices = [int(x) for x in args.sample_ids.split(",") if x.strip()]
        else:
            np.random.seed(42)
            indices = np.random.choice(len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False).tolist()
        loader = DataLoader(Subset(vla_dataset, indices), batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    attn_layers = [int(x) for x in args.attention_layers.split(",") if x.strip()]
    attn_steps = [int(x) for x in args.attention_denoise_steps.split(",") if x.strip()]
    print(f"[info] samples={indices}")
    print(f"[info] checkpoint={args.checkpoint}")
    print(f"[info] output_dir={output_dir}")

    rows: list[dict[str, Any]] = []

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= len(indices):
            break
        sample_id = indices[batch_idx]
        print(f"\n{'=' * 72}\nSample {sample_id} ({batch_idx + 1}/{len(indices)})\n{'=' * 72}")

        nav_kwargs = _batch_to_nav_kwargs(batch, device=args.device, dtype=dtype)
        geometry_spans = nav_kwargs.get("geometry_token_spans")
        if geometry_spans is None:
            raise RuntimeError("Batch has no geometry_token_spans; check prompt/collator geometry config")
        geom_pixels = nav_kwargs.get("geometry_memory_pixel_values")
        if geom_pixels is None:
            raise RuntimeError("Batch has no geometry_memory_pixel_values; geometry encoder would be bypassed")

        action_input = _move_action_input(batch.get("action_input", {}), device=args.device, dtype=dtype)
        state = action_input.get("state")
        if state is None:
            state_dim = flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=args.device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=args.device, dtype=dtype)

        with torch.no_grad():
            condition_result = model.build_understander_condition(
                **nav_kwargs,
                past_actions=None,
                generator_prompt_only=False,
                infer_generate=False,
            )
        und_context = condition_result["understander_condition"]
        if not isinstance(und_context, BatchFeature):
            und_context = BatchFeature(und_context)

        # Paper-aligned encoder emits 16 registers per frame, plus an optional
        # text_alignment_embedding when the 256-text checkpoint is loaded.
        num_frames = int(geom_pixels.shape[1]) if geom_pixels.ndim >= 5 else int(geom_pixels.shape[0])
        geom_count = 16 * num_frames + (1 if bool(geometry_cfg.get("use_text_alignment_embedding", True)) else 0)
        geom_start, geom_end, marker_len = _expanded_geometry_span(
            geometry_spans,
            geometry_token_count=geom_count,
        )
        actual_und_len = int(und_context["inputs_embeds"].shape[1])
        if geom_end > actual_und_len:
            raise RuntimeError(
                f"Expanded geometry span ({geom_start}, {geom_end}) exceeds und length {actual_und_len}"
            )

        segments0 = segment_und_tokens_hist(nav_kwargs["input_ids"], processor)
        marker_start = int(geometry_spans[0, 0].item())
        marker_end = int(geometry_spans[0, 1].item())
        segments = _align_segments_with_geometry(
            segments0,
            marker_start=marker_start,
            marker_end=marker_end,
            geometry_token_count=geom_count,
        )

        seg_counts = defaultdict(int)
        for seg in segments.values():
            seg_counts[seg] += 1
        print(
            f"  und={actual_und_len}, geometry_span=({geom_start},{geom_end}), "
            + " ".join(f"{k}:{v}" for k, v in sorted(seg_counts.items()))
        )

        saliency_result = compute_gradient_saliency(
            flow_model,
            und_context,
            state,
            num_inference_steps=args.num_inference_steps,
            num_seeds=args.num_grad_seeds,
        )
        saliency = saliency_result["saliency"]
        saliency_summary = _segment_saliency_summary(saliency, segments)
        print(
            "  gradient share: "
            f"geometry={saliency_summary.get('geometry_pct', 0.0) * 100:.2f}% "
            f"image={saliency_summary.get('image_pct', 0.0) * 100:.2f}% "
            f"text={saliency_summary.get('text_pct', 0.0) * 100:.2f}%"
        )

        baseline_action = _run_denoising_loop(
            flow_model,
            und_context,
            state,
            num_inference_steps=args.num_inference_steps,
            seed=args.ablation_seed,
        )
        gt_actions = action_input.get("action")
        baseline_metrics = compute_trajectory_metrics(baseline_action, gt_actions)
        quality = classify_sample(baseline_metrics)

        ablations = {}
        for mode in ("zero", "mask", "shuffle"):
            ablated_ctx = _apply_geometry_ablation(
                und_context,
                (geom_start, geom_end),
                mode,
                seed=args.ablation_seed + batch_idx,
            )
            ablated_action = _run_denoising_loop(
                flow_model,
                ablated_ctx,
                state,
                num_inference_steps=args.num_inference_steps,
                seed=args.ablation_seed,
            )
            ablations[mode] = {
                "delta_vs_baseline": _trajectory_delta(ablated_action, baseline_action),
                "traj_metrics": compute_trajectory_metrics(ablated_action, gt_actions),
            }
            print(
                f"  ablate/{mode}: endpoint_delta="
                f"{ablations[mode]['delta_vs_baseline']['endpoint_l2']:.4f}, "
                f"fde={ablations[mode]['traj_metrics'].get('fde')}"
            )

        attention_summary = {}
        if not args.skip_attention:
            with torch.no_grad():
                attn = extract_attention_cached_inference(
                    flow_model,
                    und_context,
                    state,
                    num_inference_steps=args.num_inference_steps,
                    target_layers=attn_layers,
                    target_denoise_steps=attn_steps,
                )
            for step, step_data in attn.items():
                if step == "action_pred":
                    continue
                step_key = str(step)
                attention_summary[step_key] = {"time": step_data["time"], "layers": {}}
                for layer_idx, weights in step_data["weights"].items():
                    attention_summary[step_key]["layers"][str(layer_idx)] = _attention_segment_summary(
                        weights,
                        segments,
                        und_len=int(step_data["und_len"]),
                    )
            if attention_summary:
                first_step = next(iter(attention_summary.values()))
                last_layer = str(attn_layers[-1])
                layer_sum = first_step["layers"].get(last_layer, {})
                print(
                    "  attention cross share "
                    f"L{last_layer}: geometry={layer_sum.get('geometry_cross_pct', 0.0) * 100:.2f}% "
                    f"image={layer_sum.get('image_cross_pct', 0.0) * 100:.2f}%"
                )

        instruction = batch.get("instruction", [""])[0]
        rows.append({
            "sample_id": int(sample_id),
            "instruction": instruction,
            "und_len": actual_und_len,
            "geometry_span": [geom_start, geom_end],
            "geometry_marker_len": marker_len,
            "segment_counts": dict(seg_counts),
            "traj_metrics": baseline_metrics,
            "quality": quality,
            "saliency": saliency_summary,
            "ablations": ablations,
            "attention": attention_summary,
        })

    json_path = output_dir / "vggt_geometry_usage.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(rows), f, indent=2, ensure_ascii=False)

    csv_path = output_dir / "vggt_geometry_usage_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "quality",
                "ade",
                "fde",
                "geometry_saliency_pct",
                "image_saliency_pct",
                "text_saliency_pct",
                "zero_endpoint_delta",
                "mask_endpoint_delta",
                "shuffle_endpoint_delta",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "sample_id": row["sample_id"],
                "quality": row["quality"],
                "ade": row["traj_metrics"].get("ade"),
                "fde": row["traj_metrics"].get("fde"),
                "geometry_saliency_pct": row["saliency"].get("geometry_pct", 0.0),
                "image_saliency_pct": row["saliency"].get("image_pct", 0.0),
                "text_saliency_pct": row["saliency"].get("text_pct", 0.0),
                "zero_endpoint_delta": row["ablations"]["zero"]["delta_vs_baseline"]["endpoint_l2"],
                "mask_endpoint_delta": row["ablations"]["mask"]["delta_vs_baseline"]["endpoint_l2"],
                "shuffle_endpoint_delta": row["ablations"]["shuffle"]["delta_vs_baseline"]["endpoint_l2"],
            })

    _plot_summary(rows, output_dir)
    print(f"\n[save] {json_path}")
    print(f"[save] {csv_path}")
    print(f"[save] {output_dir / 'geometry_saliency_share.png'}")
    print(f"[save] {output_dir / 'geometry_ablation_action_delta.png'}")


if __name__ == "__main__":
    main()
