#!/usr/bin/env python3
"""Ablate history-video visual content while keeping the current image intact.

This keeps the prompt/token layout unchanged, so it tests information removal
rather than token-count removal. It is useful for checking whether historical
visual frames causally influence a policy beyond the final current image.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from enactive_analyze_eval_attention import load_eval_dataloader, load_model, resolve_prompt_path
from enactive_prove_visual_info_transfer import (
    _to_pil_safe,
    action_ade,
    build_und_context,
    make_ablated_images,
    run_action_inference,
)
from sample_sources import select_eval_dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", required=True)
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--metadata", default="")
    p.add_argument("--context_mix", default="none=1.0")
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--sample_ids", default="")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--output_dir", default="outputs/model_analysis/history_video_context_ablation")
    return p.parse_args()


def resolve_metadata_path(checkpoint_path: str, metadata_arg: str | None) -> str:
    if metadata_arg:
        return metadata_arg if os.path.isabs(metadata_arg) else os.path.join(PROJECT_ROOT, metadata_arg)
    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if metadata_path:
        return metadata_path
    raise FileNotFoundError(f"No vla_metadata.json found near checkpoint {checkpoint_path}")


def mask_history_video_keep_current(pil_images: list[Image.Image]) -> list[Image.Image]:
    if len(pil_images) <= 1:
        return pil_images
    gray_hist = make_ablated_images(pil_images[:-1], "gray")
    return gray_hist + [pil_images[-1]]


def cumulative_xy_yaw(actions: torch.Tensor) -> np.ndarray:
    arr = actions[0, :, :4].float().cpu().numpy()
    xy = np.cumsum(arr[:, :2], axis=0)
    yaw = np.cumsum(arr[:, 3], axis=0)
    return np.concatenate([xy, yaw[:, None]], axis=1)


def yaw_stats(actions: torch.Tensor) -> dict[str, float]:
    traj = cumulative_xy_yaw(actions)
    yaw = traj[:, 2]
    dyaw = actions[0, :, 3].float().cpu().numpy()
    path = float(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1).sum())
    direct = float(np.linalg.norm(traj[-1, :2] - traj[0, :2])) if len(traj) > 1 else 0.0
    return {
        "yaw_range": float(np.max(yaw) - np.min(yaw)),
        "abs_dyaw": float(np.sum(np.abs(dyaw))),
        "max_step_abs_dyaw": float(np.max(np.abs(dyaw))),
        "path_len": path,
        "direct_len": direct,
        "sinuosity": path / max(direct, 1e-6),
    }


def mean(rows: list[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows]
    return float(np.mean(vals)) if vals else float("nan")




def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    model, dtype = load_model(args.checkpoint, device)
    flow_model = model.generator.flow_model

    prompt_path = resolve_prompt_path(args.checkpoint, args.prompt_path)
    loader_args = SimpleNamespace(
        device=args.device,
        dataset_config=args.dataset_config,
        dataset_backend="auto",
        prompt_path=prompt_path,
        metadata=args.metadata,
        context_mix=args.context_mix,
    )
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, loader_args)

    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer

    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=device,
        dtype=torch.bfloat16 if "cuda" in device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    streaming_dataset = is_streaming_vla_dataset(vla_dataset)
    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    elif streaming_dataset:
        indices = list(range(min(args.num_samples, len(vla_dataset))))
    else:
        np.random.seed(42)
        n = min(args.num_samples, len(vla_dataset))
        indices = np.random.choice(len(vla_dataset), size=n, replace=False).tolist()

    test_loader = DataLoader(
        select_eval_dataset(vla_dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    rows = []
    for i, batch in enumerate(test_loader):
        sample_id = indices[i]
        print(f"[{i + 1}/{len(indices)}] sample={sample_id}")
        action_input = batch.get("action_input", {})
        action_input_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in action_input.items()
        }
        action_input_dev = BatchFeature(action_input_dev)

        gt_actions = action_input_dev.get("action")
        past_actions_t = action_input_dev.get("past_actions")
        instruction = batch.get("instruction", [""])[0]
        summary_contexts = batch.get("cot_summary_contexts", [""])
        summary_context = summary_contexts[0] if isinstance(summary_contexts, (list, tuple)) and summary_contexts else ""

        understander_images = batch.get("understander_images")
        if understander_images is None:
            continue
        pil_images = [_to_pil_safe(understander_images[0, f_idx]) for f_idx in range(understander_images.shape[1])]
        if not pil_images:
            continue

        state = action_input_dev.get("state")
        if state is None:
            state_dim = flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=device, dtype=dtype)

        cond_images = {
            "original": pil_images,
            "history_gray_current_real": mask_history_video_keep_current(pil_images),
            "all_gray": make_ablated_images(pil_images, "gray"),
        }

        pred_denorm = {}
        for name, images in cond_images.items():
            und = build_und_context(
                model,
                processor,
                images,
                instruction,
                past_actions_t,
                prompt_path,
                device,
                summary_context=summary_context,
            )
            pred = run_action_inference(flow_model, und, state, args.num_inference_steps, seed=42 + i)
            pred_denorm[name] = normalizer.denormalize_action_pred(pred[..., :4])

        gt_denorm = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        gt_yaw = yaw_stats(gt_denorm) if gt_denorm is not None else {}
        yaw_stats(pred_denorm["original"])
        yaw_stats(pred_denorm["history_gray_current_real"])
        yaw_stats(pred_denorm["all_gray"])

        row = {
            "sample_id": sample_id,
            "instruction": instruction,
            "gt_yaw_range": gt_yaw.get("yaw_range", float("nan")),
            "gt_abs_dyaw": gt_yaw.get("abs_dyaw", float("nan")),
        }
        for name in ("original", "history_gray_current_real", "all_gray"):
            ys = yaw_stats(pred_denorm[name])
            row[f"{name}_ade_gt"] = action_ade(pred_denorm[name], gt_denorm) if gt_denorm is not None else float("nan")
            row[f"{name}_fde_gt"] = float(np.linalg.norm(cumulative_xy_yaw(pred_denorm[name])[-1, :2] - cumulative_xy_yaw(gt_denorm)[-1, :2])) if gt_denorm is not None else float("nan")
            row[f"{name}_yaw_range"] = ys["yaw_range"]
            row[f"{name}_abs_dyaw"] = ys["abs_dyaw"]
            row[f"{name}_yaw_ratio"] = ys["yaw_range"] / max(row["gt_yaw_range"], 1e-6)
            row[f"{name}_sinuosity"] = ys["sinuosity"]
        row["delta_ade_history_gray"] = row["history_gray_current_real_ade_gt"] - row["original_ade_gt"]
        row["delta_yaw_ratio_history_gray"] = row["history_gray_current_real_yaw_ratio"] - row["original_yaw_ratio"]
        rows.append(row)

    summary = {
        "checkpoint": args.checkpoint,
        "prompt_path": prompt_path,
        "sample_ids": indices,
        "n": len(rows),
        "means": {},
    }
    for key in [
        "original_ade_gt",
        "history_gray_current_real_ade_gt",
        "all_gray_ade_gt",
        "original_fde_gt",
        "history_gray_current_real_fde_gt",
        "all_gray_fde_gt",
        "gt_yaw_range",
        "original_yaw_range",
        "history_gray_current_real_yaw_range",
        "all_gray_yaw_range",
        "original_yaw_ratio",
        "history_gray_current_real_yaw_ratio",
        "all_gray_yaw_ratio",
        "delta_ade_history_gray",
        "delta_yaw_ratio_history_gray",
    ]:
        summary["means"][key] = mean(rows, key)

    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    lines = [
        "# History-Video Context Ablation",
        "",
        f"Checkpoint: `{args.checkpoint}`",
        f"Prompt: `{prompt_path}`",
        f"Samples: `{','.join(map(str, indices))}`",
        "",
        "This masks history-video frames to gray while preserving the final current image.",
        "The token layout is unchanged; this removes history-video visual information but does not remove video tokens.",
        "",
        "| Condition | ADE vs GT | FDE vs GT | pred yaw range | yaw ratio vs GT |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = [
        ("original", "original"),
        ("history_gray_current_real", "history gray + current real"),
        ("all_gray", "all gray"),
    ]
    for key, label in labels:
        lines.append(
            f"| {label} | {summary['means'][f'{key}_ade_gt']:.4f} | "
            f"{summary['means'][f'{key}_fde_gt']:.4f} | "
            f"{summary['means'][f'{key}_yaw_range']:.1f}deg | "
            f"{summary['means'][f'{key}_yaw_ratio']:.3f} |"
        )
    lines.extend([
        "",
        f"Mean GT yaw range: `{summary['means']['gt_yaw_range']:.1f}deg`",
        f"Delta ADE(history-gray - original): `{summary['means']['delta_ade_history_gray']:+.4f}`",
        f"Delta yaw ratio(history-gray - original): `{summary['means']['delta_yaw_ratio_history_gray']:+.3f}`",
        "",
        "## Per Sample",
        "",
        "| sample | GT yaw | orig ADE | hist-gray ADE | orig yaw ratio | hist-gray yaw ratio |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['sample_id']} | {row['gt_yaw_range']:.1f} | "
            f"{row['original_ade_gt']:.4f} | {row['history_gray_current_real_ade_gt']:.4f} | "
            f"{row['original_yaw_ratio']:.3f} | {row['history_gray_current_real_yaw_ratio']:.3f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:18]))
    print(f"\n[saved] {out_dir / 'summary.md'}")
    print(f"[saved] {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
