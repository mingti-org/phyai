#!/usr/bin/env python3
"""Causal probes for video_vit visual memory.

This complements ``enactive_visualize_video_vit_attention.py``. Attention shows where a
temporal block routes information; this script asks whether changing an input
frame changes the final action prediction.

For each sample it runs:

* one-frame gray occlusion: replace exactly one raw understander frame with gray;
* only-one-frame: keep one raw understander frame and gray all others;
* frame-level gradient mass: backprop final normalized action MSE to the
  processor-produced video/current-image pixel tensors.

Outputs are written under ``outputs/model_analysis`` by default: per-sample PNGs plus
``video_vit_causality_summary.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BatchFeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_eval_attention import (  # noqa: E402
    compute_trajectory_metrics,
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive_visualize_video_vit_attention import _move_batch_to_device, _to_pil_safe  # noqa: E402
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.models.common.state_input import uses_gen_state  # noqa: E402
from sample_sources import IndexedIterableDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run causal video_vit frame probes")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__seg_ce_r2r_rxr_plus_minti_all__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="", help="Optional single dataset path override")
    p.add_argument("--eval_data_config", default="", help="Optional dataset config override with --eval_dataset_path")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--sample_ids", default="", help="Comma-separated dataset indices")
    p.add_argument("--num_samples", type=int, default=2)
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_gradient", action="store_true", help="Only run forward ablations")
    p.add_argument("--output_dir", default=str(PROJECT_ROOT / "outputs/model_analysis/video_vit_causality"))
    return p.parse_args()


def _clone_feature(feature: dict[str, Any]) -> dict[str, Any]:
    cloned: dict[str, Any] = {}
    for key, value in feature.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.clone()
        elif isinstance(value, BatchFeature):
            cloned[key] = BatchFeature(
                {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in value.items()}
            )
        elif isinstance(value, dict):
            cloned[key] = {
                k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in value.items()
            }
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def _gray_like_frame(frame: torch.Tensor) -> torch.Tensor:
    gray = torch.empty_like(frame)
    if torch.is_floating_point(frame) and float(frame.max().item()) <= 1.0:
        gray.fill_(0.5)
    else:
        gray.fill_(128)
    return gray


def _perturb_feature(feature: dict[str, Any], mode: str, frame_idx: int) -> dict[str, Any]:
    out = _clone_feature(feature)
    understander = out["understander_images"].clone()
    if understander.ndim != 5:
        raise ValueError(f"Expected understander_images [B,T,C,H,W], got {tuple(understander.shape)}")
    T = int(understander.shape[1])
    frame_idx = max(0, min(T - 1, int(frame_idx)))
    gray = _gray_like_frame(understander[:, frame_idx])
    if mode == "occlude_one":
        understander[:, frame_idx] = gray
    elif mode == "only_one":
        for i in range(T):
            if i != frame_idx:
                understander[:, i] = _gray_like_frame(understander[:, i])
    else:
        raise ValueError(f"Unknown perturb mode: {mode}")
    out["understander_images"] = understander
    return out


def _state_from_action_input(model, action_input: BatchFeature, device: str, dtype: torch.dtype) -> torch.Tensor:
    state = action_input.get("state")
    if state is None:
        state_dim = model.generator.flow_model.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
    elif state.ndim == 2:
        state = state.unsqueeze(0)
    return state.to(device=device, dtype=dtype)


def _predict_norm_from_batch(
    *,
    model,
    batch: dict[str, Any],
    device: str,
    dtype: torch.dtype,
    num_inference_steps: int,
    seed: int,
    grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    action_input, tensors = _move_batch_to_device(batch, device, dtype)
    state = _state_from_action_input(model, action_input, device, dtype)

    if grad:
        for key in ("pixel_values", "visual_memory_pixel_values_videos"):
            value = tensors.get(key)
            if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
                tensors[key] = value.detach().clone().requires_grad_(True)

    fn = model.build_understander_condition
    if grad and hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__.__get__(model, type(model))

    condition_result = fn(
        input_ids=tensors["input_ids"],
        attention_mask=tensors["attention_mask"],
        pixel_values=tensors["pixel_values"],
        image_grid_thw=tensors["image_grid_thw"],
        visual_memory_pixel_values_videos=tensors["visual_memory_pixel_values_videos"],
        visual_memory_video_grid_thw=tensors["visual_memory_video_grid_thw"],
        visual_memory_pose_delta=tensors["visual_memory_pose_delta"],
        visual_memory_frame_gaps=tensors["visual_memory_frame_gaps"],
        past_actions=action_input.get("past_actions"),
    )
    und_context = condition_result["understander_condition"]
    flow_model = model.generator.flow_model

    if not grad:
        with torch.no_grad():
            pred = flow_model.get_action(
                condition=BatchFeature({"nav_embeddings": und_context, "pi_und_context": und_context}),
                observation=BatchFeature({}),
                action_input=action_input,
                num_inference_steps=num_inference_steps,
            )["action_pred"][..., :4]
        return pred, action_input.get("action")[..., :4], tensors

    und_cache, _, fa2_unmasked_eligible = flow_model._encode_prefix(und_context)
    B = state.shape[0]
    torch.manual_seed(seed)
    actions = torch.randn(
        B,
        flow_model.config.action_horizon,
        flow_model.config.action_dim,
        dtype=state.dtype,
        device=state.device,
    )
    dt_val = -1.0 / num_inference_steps
    time_val = 1.0
    while time_val >= -dt_val / 2:
        t = max(0.0, min(1.0, time_val))
        t_tensor = torch.full((B,), t, device=state.device, dtype=torch.float32)
        action_features, adarms = flow_model._build_action_gen(actions, t_tensor)
        suf_tok, suf_mask, suf_pos = flow_model._build_gen_tokens(
            und_context=und_context,
            state=state,
            action_features=action_features,
        )
        suf_out = flow_model._read_suffix(
            und_context=und_context,
            und_cache=und_cache,
            gen_tokens=suf_tok,
            gen_input_mask=suf_mask,
            gen_position_ids=suf_pos,
            adarms_cond=adarms,
            fa2_unmasked_eligible=fa2_unmasked_eligible,
        )
        action_start = 1 if uses_gen_state(getattr(flow_model.config, "state_input_mode", "gen")) else 0
        pred_v = flow_model._project_action_output(suf_out[:, action_start:, :])
        actions = actions + dt_val * pred_v
        time_val += dt_val
    return actions[..., :4], action_input.get("action")[..., :4], tensors


def _batch_from_feature(collator, feature: dict[str, Any]) -> dict[str, Any]:
    return collator([feature])


def _traj_xy(actions: torch.Tensor) -> np.ndarray:
    arr = actions[0, :, :4].detach().float().cpu().numpy()
    return relative_action_to_trajectory(np.array([0, 0, 0, 0], dtype=np.float64), arr, degree=True)[:, :2]


def _action_delta_metrics(candidate: torch.Tensor, baseline: torch.Tensor) -> dict[str, float]:
    cand = _traj_xy(candidate)
    base = _traj_xy(baseline)
    H = min(len(cand), len(base))
    disp = np.linalg.norm(cand[:H] - base[:H], axis=1)
    dyaw = candidate[0, :H, 3].detach().float().cpu().numpy() - baseline[0, :H, 3].detach().float().cpu().numpy()
    return {
        "delta_ade_vs_baseline": float(disp.mean()),
        "delta_fde_vs_baseline": float(disp[-1]),
        "mean_abs_dyaw_delta_deg": float(np.mean(np.abs(dyaw))),
    }


def _temporal_mass_from_video_grad(tensor: torch.Tensor | None, grid_thw: torch.Tensor | None) -> list[float]:
    if tensor is None or tensor.grad is None or grid_thw is None:
        return []
    grad = tensor.grad.detach().float()
    row_mass = grad.reshape(grad.shape[0], -1).norm(dim=1)
    masses: list[float] = []
    offset = 0
    for t, h, w in grid_thw.detach().cpu().tolist():
        t, h, w = int(t), int(h), int(w)
        n = t * h * w
        rows = row_mass[offset : offset + n]
        if n <= 0 or rows.numel() == 0:
            continue
        per_t = rows.reshape(t, h * w).sum(dim=1)
        masses.extend([float(x) for x in per_t.cpu().tolist()])
        offset += n
    total = sum(masses)
    return [float(x / total) for x in masses] if total > 0 else masses


def _raw_groups(num_raw: int, temporal_steps: int) -> list[list[int]]:
    if temporal_steps <= 0:
        return []
    groups: list[list[int]] = []
    for t in range(temporal_steps):
        start = int(round(t * num_raw / temporal_steps))
        end = int(round((t + 1) * num_raw / temporal_steps))
        end = max(end, start + 1)
        groups.append(list(range(start, min(end, num_raw))))
    return groups


def _expand_temporal_mass_to_raw(mass: list[float], num_raw: int) -> tuple[list[float], list[list[int]]]:
    if not mass:
        return [], []
    groups = _raw_groups(num_raw, len(mass))
    raw = [0.0 for _ in range(num_raw)]
    for t, raw_idxs in enumerate(groups):
        for i in raw_idxs:
            raw[i] = float(mass[t]) / max(1, len(raw_idxs))
    return raw, groups


def _plot_sample(
    *,
    out_path: Path,
    sample_id: int,
    instruction: str,
    pil_images: list[Image.Image],
    gt: torch.Tensor,
    baseline: torch.Tensor,
    occlude_rows: list[dict[str, float]],
    only_rows: list[dict[str, float]],
    gradient_raw_mass: list[float],
    raw_groups: list[list[int]],
) -> None:
    n = len(pil_images)
    fig = plt.figure(figsize=(max(12, n * 2.1), 12))
    gs = fig.add_gridspec(4, max(n, 4), height_ratios=[1.0, 1.1, 1.1, 1.25], hspace=0.42, wspace=0.18)

    for i, img in enumerate(pil_images):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        g = gradient_raw_mass[i] if i < len(gradient_raw_mass) else float("nan")
        ax.set_title(f"frame {i}\ngrad={g:.2f}", fontsize=9)
        ax.axis("off")
    for j in range(n, max(n, 4)):
        fig.add_subplot(gs[0, j]).axis("off")

    xs = np.arange(n)
    ax1 = fig.add_subplot(gs[1, :])
    ax1.bar(xs - 0.18, [r["metrics"]["ade"] for r in occlude_rows], width=0.36, label="occlude-one ADE vs GT")
    ax1.bar(xs + 0.18, [r["delta_ade_vs_baseline"] for r in occlude_rows], width=0.36, label="occlude-one action delta")
    ax1.set_xticks(xs)
    ax1.set_xlabel("raw frame index")
    ax1.set_ylabel("meters")
    ax1.set_title("One-frame gray occlusion: larger bars mean the frame causally affects prediction")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_subplot(gs[2, :])
    ax2.bar(xs - 0.18, [r["metrics"]["ade"] for r in only_rows], width=0.36, label="only-one ADE vs GT")
    ax2.bar(xs + 0.18, [r["delta_ade_vs_baseline"] for r in only_rows], width=0.36, label="only-one action delta")
    if gradient_raw_mass:
        ax2.plot(xs, gradient_raw_mass, "o-", color="tab:red", label="gradient mass share")
    ax2.set_xticks(xs)
    ax2.set_xlabel("raw frame index")
    ax2.set_ylabel("meters / grad share")
    ax2.set_title("Only-one-frame test and gradient mass")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[3, : max(4, n // 2)])
    gt_xy = _traj_xy(gt)
    base_xy = _traj_xy(baseline)
    ax3.plot(gt_xy[:, 0], gt_xy[:, 1], "k-", label="GT")
    ax3.plot(base_xy[:, 0], base_xy[:, 1], "b-", label="baseline")
    worst = max(occlude_rows, key=lambda r: r["delta_ade_vs_baseline"])
    best_only = min(only_rows, key=lambda r: r["metrics"]["ade"])
    ax3.plot(
        _traj_xy(worst["pred"])[:, 0], _traj_xy(worst["pred"])[:, 1], "r--", label=f"occlude worst f{worst['frame']}"
    )
    ax3.plot(
        _traj_xy(best_only["pred"])[:, 0],
        _traj_xy(best_only["pred"])[:, 1],
        "g--",
        label=f"only best f{best_only['frame']}",
    )
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_title("Predicted trajectory changes")
    ax3.legend()
    ax3.grid(alpha=0.25)

    ax4 = fig.add_subplot(gs[3, max(4, n // 2) :])
    ax4.axis("off")
    base_metrics = compute_trajectory_metrics(baseline, gt)
    text = [
        f"sample={sample_id}",
        f"baseline ADE={base_metrics['ade']:.4f}, FDE={base_metrics['fde']:.4f}, yaw={base_metrics['yaw_err_last16']:.2f}",
        f"worst occlusion frame={worst['frame']}, deltaADE={worst['delta_ade_vs_baseline']:.4f}",
        f"best only-frame={best_only['frame']}, ADE={best_only['metrics']['ade']:.4f}",
        f"raw groups by temporal step={raw_groups}",
        "",
        instruction[:900],
    ]
    ax4.text(0, 1, "\n".join(text), va="top", ha="left", fontsize=10, wrap=True)

    fig.suptitle("video_vit causality: frame occlusion / single-frame / gradient", fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, dtype = load_model(args.checkpoint, args.device)
    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)
    metadata_path = resolve_metadata_path(args.checkpoint, args.metadata)
    normalizer = MetadataNormalizer(
        metadata_path,
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    streaming_dataset = is_streaming_vla_dataset(vla_dataset)
    if args.sample_ids.strip():
        indices = [int(x) for x in args.sample_ids.split(",") if x.strip()]
    elif streaming_dataset:
        indices = list(range(min(args.num_samples, len(vla_dataset))))
    else:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False).tolist()

    records: list[dict[str, Any]] = []
    if streaming_dataset:
        sample_iter = zip(indices, IndexedIterableDataset(vla_dataset, indices), strict=False)
    else:
        sample_iter = ((sample_id, vla_dataset[sample_id]) for sample_id in indices)

    for i, (sample_id, feature) in enumerate(sample_iter):
        print(f"[sample {i + 1}/{len(indices)}] {sample_id}")
        batch = _batch_from_feature(collator, feature)
        instruction = str(batch.get("instruction", [""])[0])
        pil_images = [
            _to_pil_safe(batch["understander_images"][0, j]) for j in range(batch["understander_images"].shape[1])
        ]
        num_frames = len(pil_images)

        with torch.no_grad():
            pred_norm, gt_norm, _ = _predict_norm_from_batch(
                model=model,
                batch=batch,
                device=args.device,
                dtype=dtype,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
            )
        baseline = normalizer.denormalize_action_pred(pred_norm)
        gt = normalizer.denormalize_action_pred(gt_norm)
        base_metrics = compute_trajectory_metrics(baseline, gt)

        occlude_rows = []
        only_rows = []
        for frame_idx in range(num_frames):
            for mode, rows in (("occlude_one", occlude_rows), ("only_one", only_rows)):
                p_feature = _perturb_feature(feature, mode, frame_idx)
                p_batch = _batch_from_feature(collator, p_feature)
                with torch.no_grad():
                    p_norm, _, _ = _predict_norm_from_batch(
                        model=model,
                        batch=p_batch,
                        device=args.device,
                        dtype=dtype,
                        num_inference_steps=args.num_inference_steps,
                        seed=args.seed,
                    )
                pred = normalizer.denormalize_action_pred(p_norm)
                metrics = compute_trajectory_metrics(pred, gt)
                row = {
                    "frame": frame_idx,
                    "mode": mode,
                    "metrics": metrics,
                    **_action_delta_metrics(pred, baseline),
                    "pred": pred.detach().cpu(),
                }
                rows.append(row)

        gradient_temporal_mass: list[float] = []
        gradient_raw_mass: list[float] = []
        raw_groups: list[list[int]] = []
        grad_loss = None
        if not args.skip_gradient:
            model.zero_grad(set_to_none=True)
            g_pred_norm, g_gt_norm, g_tensors = _predict_norm_from_batch(
                model=model,
                batch=batch,
                device=args.device,
                dtype=dtype,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
                grad=True,
            )
            grad_loss_t = F.mse_loss(g_pred_norm, g_gt_norm)
            grad_loss_t.backward()
            grad_loss = float(grad_loss_t.detach().float().cpu().item())
            gradient_temporal_mass = _temporal_mass_from_video_grad(
                g_tensors.get("visual_memory_pixel_values_videos"),
                g_tensors.get("visual_memory_video_grid_thw"),
            )
            gradient_raw_mass, raw_groups = _expand_temporal_mass_to_raw(gradient_temporal_mass, num_frames)
            model.zero_grad(set_to_none=True)

        plot_path = out_dir / f"sample{sample_id}_video_vit_causality.png"
        _plot_sample(
            out_path=plot_path,
            sample_id=sample_id,
            instruction=instruction,
            pil_images=pil_images,
            gt=gt.detach().cpu(),
            baseline=baseline.detach().cpu(),
            occlude_rows=occlude_rows,
            only_rows=only_rows,
            gradient_raw_mass=gradient_raw_mass,
            raw_groups=raw_groups,
        )

        def _json_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            keep = []
            for row in rows:
                keep.append({k: v for k, v in row.items() if k != "pred"})
            return keep

        records.append(
            {
                "sample_id": sample_id,
                "instruction": instruction,
                "plot": str(plot_path),
                "baseline_metrics": base_metrics,
                "occlude_one": _json_rows(occlude_rows),
                "only_one": _json_rows(only_rows),
                "gradient_loss": grad_loss,
                "gradient_temporal_mass": gradient_temporal_mass,
                "gradient_raw_mass": gradient_raw_mass,
                "raw_frame_groups_by_temporal_step": raw_groups,
            }
        )
        print(f"  wrote {plot_path}")

    summary = {
        "checkpoint": args.checkpoint,
        "dataset_config": args.dataset_config,
        "eval_dataset_path": args.eval_dataset_path,
        "eval_data_config": args.eval_data_config,
        "sample_ids": indices,
        "records": records,
    }
    summary_path = out_dir / "video_vit_causality_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {summary_path}")


if __name__ == "__main__":
    main()
