#!/usr/bin/env python3
"""Probe Enactive history, instruction, progress, and STOP sensitivity.

This script is intentionally causal/ablative rather than attention-only.  For
each dataset sample or closed-loop snapshot it re-runs the same Enactive inference
path while changing one input factor at a time:

* history frames: current-only, gray history, shuffled history, reversed history;
* history action tokens: disabled, zeroed, shuffled, reversed;
* instruction text: empty, generic, simple left/right/forward/stop, and clauses
  extracted from long VLN instructions;
* current frame: gray/noise for visual grounding comparison.

It writes per-sample JSON/CSV and compact plots so closed-loop failures can be
attributed to "history ignored", "history-action shortcut", "instruction
not causally controlling", "long-instruction stage ambiguity", or "short
trajectory STOP proxy".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_reduce_action_horizon_stats  # noqa: E402
from enactive.runtime.simulator.habitat_utils import trajectory_to_discrete_actions_close_to_goal  # noqa: E402
from enactive_analyze_eval_attention import (  # noqa: E402
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive_analyze_text_image_shuffle_occlusion import (  # noqa: E402
    _empty_state,
    _extract_block_table,
    _move_action_input,
    _parse_list_field,
    _parse_scalar_field,
    _predict_denorm,
    _state_from_action_input,
    _understander_images_from_closed_loop,
)
from enactive_prove_visual_info_transfer import _to_pil_safe, make_ablated_images  # noqa: E402
from sample_sources import (  # noqa: E402
    IndexedIterableDataset,
    select_closed_loop_snapshot_paths as _pick_closed_loop_txt_paths,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Enactive causal probe for history frames/action tokens, instruction control, "
            "long-instruction progress ambiguity, and STOP behavior."
        )
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--source", choices=("dataset", "closed_loop"), required=True)
    p.add_argument("--closed_loop_dir", default="")
    p.add_argument("--steps", default="auto", help="closed_loop: auto or episode:step / infer_*.txt list")
    p.add_argument("--dataset_config", default=None)
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default="scripts/configs/prompts/cot_10img.py")
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--sample_ids", default="", help="dataset source: comma-separated dataset positions")
    p.add_argument("--max_samples", type=int, default=12)
    p.add_argument("--random_sample", action="store_true")
    p.add_argument(
        "--streaming_random_pool_size",
        type=int,
        default=0,
        help=(
            "dataset source only: for streaming datasets, sample randomly from the first N positions. "
            "Default is max(512, max_samples * 16). This avoids scanning to huge random global indices."
        ),
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--max_actions", type=int, default=8)
    p.add_argument("--positive_yaw_action", type=int, default=2)
    p.add_argument(
        "--manual_instructions",
        default=(
            "Go straight forward.|Turn left now.|Turn right now.|Turn around.|"
            "Stop now.|Move forward through the doorway."
        ),
        help="Pipe-separated short instructions to test on every sample.",
    )
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def _parse_table(text: str, key: str) -> list[list[float]]:
    rows = _extract_block_table(text, key)
    return rows if rows else []


def _load_closed_loop_samples(args: argparse.Namespace, flow_model, dtype: torch.dtype) -> list[dict[str, Any]]:
    if not args.closed_loop_dir:
        raise ValueError("--source closed_loop requires --closed_loop_dir")
    samples: list[dict[str, Any]] = []
    paths = _pick_closed_loop_txt_paths(args.closed_loop_dir, args.steps, args.max_samples)
    for i, txt_path in enumerate(paths):
        text = txt_path.read_text(errors="ignore")
        instruction = _parse_scalar_field(text, "instruction")
        episode = _parse_scalar_field(text, "episode_id") or txt_path.parent.name.split("_", 1)[0]
        step_s = _parse_scalar_field(text, "step_id")
        step_id = int(step_s) if step_s.isdigit() else i
        understander_indices = [
            int(x)
            for x in (_parse_list_field(text, "understander_indices") or [])
            if str(x).strip().lstrip("-").isdigit()
        ]
        pil_images = _understander_images_from_closed_loop(txt_path, understander_indices)
        if not pil_images:
            print(f"[warn] skip closed-loop snapshot without real understander frames: {txt_path}")
            continue

        state = _empty_state(flow_model, args.device, dtype)
        state_norm = _parse_list_field(text, "state_norm") or []
        for j, value in enumerate(state_norm[:4]):
            state[0, 0, j] = float(value)

        past_rows = _parse_table(text, "past_actions_interp_16")
        past_actions = (
            torch.tensor(past_rows, device=args.device, dtype=torch.float32).unsqueeze(0)
            if past_rows
            else None
        )
        if understander_indices:
            gaps = np.asarray(understander_indices, dtype=np.int64) - int(understander_indices[-1])
            frame_gaps = torch.from_numpy(gaps).long().unsqueeze(0)
        else:
            frame_gaps = torch.arange(len(pil_images)).long().unsqueeze(0) - (len(pil_images) - 1)

        debug = {
            "stop_reason_recorded": _parse_scalar_field(text, "stop_reason"),
            "pred_endpoint_dist_m_recorded": _parse_scalar_field(text, "pred_endpoint_dist_m"),
            "planner_actions_discrete_recorded": _parse_scalar_field(text, "planner_actions_discrete"),
            "student_actions_discrete_recorded": _parse_scalar_field(text, "student_actions_discrete"),
            "discrete_head_action_recorded": _parse_scalar_field(text, "discrete_head_action"),
            "discrete_head_probs_recorded": _parse_scalar_field(text, "discrete_head_probs"),
            "state_norm_recorded": state_norm,
            "txt_path": str(txt_path),
        }
        samples.append(
            {
                "sample_id": f"cl_ep{episode}_step{step_id:05d}",
                "source_kind": "closed_loop",
                "episode_id": episode,
                "step_id": step_id,
                "instruction": instruction,
                "pil_images": pil_images,
                "past_actions": past_actions,
                "state": state,
                "gt_action": None,
                "visual_memory_pose_delta": torch.zeros((1, len(pil_images), 4), dtype=torch.float32),
                "visual_memory_frame_gaps": frame_gaps,
                "seed": args.seed + 10000 + i,
                "debug": debug,
            }
        )
    if not samples:
        raise RuntimeError(f"No usable closed-loop samples under {args.closed_loop_dir}")
    return samples


def _load_dataset_samples(args: argparse.Namespace, model, flow_model, dtype, normalizer) -> list[dict[str, Any]]:
    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    is_streaming = is_streaming_vla_dataset(vla_dataset)
    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    else:
        n = min(args.max_samples, len(vla_dataset))
        if args.random_sample:
            rng = np.random.RandomState(args.seed)
            if is_streaming:
                pool_size = int(args.streaming_random_pool_size or max(512, args.max_samples * 16))
                pool_size = max(n, min(pool_size, len(vla_dataset)))
                print(
                    f"[load] streaming dataset random sample uses first {pool_size} positions "
                    f"(set --streaming_random_pool_size to override)"
                )
                indices = sorted(rng.choice(pool_size, size=n, replace=False).tolist())
            else:
                indices = sorted(rng.choice(len(vla_dataset), size=n, replace=False).tolist())
        else:
            indices = list(range(n))
    if not indices:
        raise ValueError("No dataset samples selected")

    dataset_obj = IndexedIterableDataset(vla_dataset, indices) if is_streaming else Subset(vla_dataset, indices)
    loader = DataLoader(dataset_obj, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)
    samples: list[dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if i >= len(indices):
            break
        action_input = _move_action_input(batch, args.device)
        understander_images = batch.get("understander_images")
        pil_images: list[Image.Image] = []
        if understander_images is not None:
            for f_idx in range(understander_images.shape[1]):
                pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        if not pil_images:
            continue
        gt_actions = action_input.get("action")
        gt_denorm = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        samples.append(
            {
                "sample_id": f"ds_{indices[i]:06d}",
                "source_kind": "dataset",
                "dataset_index": int(indices[i]),
                "instruction": batch.get("instruction", [""])[0],
                "pil_images": pil_images,
                "past_actions": action_input.get("past_actions"),
                "state": _state_from_action_input(flow_model, action_input, args.device, dtype),
                "gt_action": gt_denorm,
                "visual_memory_pose_delta": batch.get("visual_memory_pose_delta"),
                "visual_memory_frame_gaps": batch.get("visual_memory_frame_gaps"),
                "seed": args.seed + i,
                "debug": {},
            }
        )
    if not samples:
        raise RuntimeError("No usable dataset samples")
    return samples


def _gray_images(images: list[Image.Image]) -> list[Image.Image]:
    return make_ablated_images(images, "gray")


def _noise_images(images: list[Image.Image]) -> list[Image.Image]:
    return make_ablated_images(images, "noise")


def _history_variants(sample: dict[str, Any]) -> dict[str, tuple[list[Image.Image], torch.Tensor | None, torch.Tensor | None]]:
    imgs = list(sample["pil_images"])
    current = imgs[-1]
    hist = imgs[:-1]
    past = sample.get("past_actions")
    gaps = sample.get("visual_memory_frame_gaps")
    variants: dict[str, tuple[list[Image.Image], torch.Tensor | None, torch.Tensor | None]] = {
        "history_original": (imgs, past, gaps),
        "history_current_only": ([current for _ in imgs], None, gaps),
        "history_frames_gray": (_gray_images(hist) + [current], past, gaps),
        "history_frames_reverse": (list(reversed(hist)) + [current], past, gaps),
        "history_frames_shuffle": (hist[1::2] + hist[0::2] + [current] if len(hist) > 1 else imgs, past, gaps),
        "current_gray": (hist + _gray_images([current]), past, gaps),
        "current_noise": (hist + _noise_images([current]), past, gaps),
    }
    if isinstance(past, torch.Tensor):
        variants["history_action_zero"] = (imgs, torch.zeros_like(past), gaps)
        variants["history_action_reverse"] = (imgs, torch.flip(past, dims=[1]), gaps)
        if past.shape[1] > 2:
            order = list(range(past.shape[1]))
            shuffled = order[1::2] + order[0::2]
            variants["history_action_shuffle"] = (imgs, past[:, shuffled, :], gaps)
        variants["history_frames_original_no_action_tokens"] = (imgs, None, gaps)
    return variants


def _manual_instructions(args: argparse.Namespace, instruction: str) -> list[tuple[str, str]]:
    out = [(f"manual_{i}", text.strip()) for i, text in enumerate(args.manual_instructions.split("|")) if text.strip()]
    clauses = _split_instruction_clauses(instruction)
    for i, clause in enumerate(clauses[:8]):
        out.append((f"clause_{i}", clause))
    if clauses:
        out.append(("first_clause_only", clauses[0]))
        out.append(("last_clause_only", clauses[-1]))
    no_stop = re.sub(r"\b(stop|wait)\b.*?(?:[.!?]|$)", "", instruction, flags=re.IGNORECASE).strip()
    if no_stop and no_stop != instruction:
        out.append(("remove_stop_wait_clause", no_stop))
    out.append(("empty_instruction", ""))
    out.append(("generic_instruction", "Navigate to the goal."))
    return out


def _split_instruction_clauses(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    parts = re.split(
        r"(?:[.;!?]+|\bthen\b|\band then\b|\bafter that\b|\bnext\b)",
        normalized,
        flags=re.IGNORECASE,
    )
    clauses = [p.strip(" ,") for p in parts if p.strip(" ,")]
    if len(clauses) <= 1:
        clauses = [p.strip(" ,") for p in re.split(r",\s+", normalized) if p.strip(" ,")]
    return clauses


def _action_to_np(action_tensor: torch.Tensor) -> np.ndarray:
    arr = action_tensor.detach().float().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    return arr[:, :4]


def _traj_from_action(action_tensor: torch.Tensor) -> np.ndarray:
    return relative_action_to_trajectory(np.zeros(4, dtype=np.float64), _action_to_np(action_tensor), degree=True)


def _action_summary(action_tensor: torch.Tensor, *, max_actions: int, positive_yaw_action: int) -> dict[str, Any]:
    traj = _traj_from_action(action_tensor)
    endpoint = traj[-1]
    path_xy = traj[:, :2]
    seg = np.diff(np.vstack([np.zeros((1, 2)), path_xy]), axis=0)
    path_len = float(np.linalg.norm(seg, axis=1).sum())
    actions = trajectory_to_discrete_actions_close_to_goal(
        traj,
        max_actions=max_actions,
        positive_yaw_action=positive_yaw_action,
    )
    if not actions:
        action_seq = [0]
        stop_reason_proxy = "planner_empty_or_short_trajectory"
    else:
        action_seq = [int(a) for a in actions]
        stop_reason_proxy = "planner_actions"
    turn_balance = int(action_seq.count(2) - action_seq.count(3))
    return {
        "endpoint_x": float(endpoint[0]),
        "endpoint_y": float(endpoint[1]),
        "endpoint_yaw_deg": float(endpoint[3]),
        "path_length_m": path_len,
        "endpoint_dist_m": float(np.linalg.norm(endpoint[:2])),
        "mean_abs_y": float(np.mean(np.abs(path_xy[:, 1]))),
        "max_abs_yaw_deg": float(np.max(np.abs(traj[:, 3]))),
        "discrete_actions": action_seq,
        "discrete_first": int(action_seq[0]) if action_seq else 0,
        "discrete_len": int(len(action_seq)),
        "discrete_stop": bool(action_seq == [0]),
        "discrete_turn_balance_left_minus_right": int(turn_balance),
        "stop_reason_proxy": stop_reason_proxy,
    }


def _delta_summary(action_tensor: torch.Tensor, baseline: torch.Tensor) -> dict[str, float]:
    a = _action_to_np(action_tensor)
    b = _action_to_np(baseline)
    traj_a = _traj_from_action(action_tensor)
    traj_b = _traj_from_action(baseline)
    diff_xy = traj_a[:, :2] - traj_b[:, :2]
    return {
        "delta_action_l2": float(np.linalg.norm(a - b)),
        "delta_ade_m": float(np.linalg.norm(diff_xy, axis=1).mean()),
        "delta_fde_m": float(np.linalg.norm(diff_xy[-1])),
        "delta_endpoint_x": float(traj_a[-1, 0] - traj_b[-1, 0]),
        "delta_endpoint_y": float(traj_a[-1, 1] - traj_b[-1, 1]),
        "delta_endpoint_yaw_deg": float(traj_a[-1, 3] - traj_b[-1, 3]),
    }


def _predict(
    *,
    args: argparse.Namespace,
    model,
    flow_model,
    normalizer,
    processor,
    sample: dict[str, Any],
    images: list[Image.Image],
    instruction: str,
    past_actions,
    frame_gaps,
    dtype: torch.dtype,
    seed_offset: int = 0,
) -> torch.Tensor:
    return _predict_denorm(
        model=model,
        flow_model=flow_model,
        normalizer=normalizer,
        processor=processor,
        pil_images=images,
        instruction=instruction,
        past_actions=past_actions,
        state=sample["state"],
        prompt_path=args.prompt_path,
        device=args.device,
        dtype=dtype,
        visual_memory_pose_delta=sample.get("visual_memory_pose_delta"),
        visual_memory_frame_gaps=frame_gaps,
        num_inference_steps=args.num_inference_steps,
        seed=int(sample["seed"]) + int(seed_offset),
    )


def _plot_sample(record: dict[str, Any], out_path: Path) -> None:
    variants = record["variants"]
    base = record["baseline_action"]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.5], width_ratios=[1.1, 1.0])
    ax_img = fig.add_subplot(gs[0, 0])
    img = Image.open(record["preview_image_path"]) if record.get("preview_image_path") else None
    if img is not None:
        ax_img.imshow(img)
    ax_img.set_title("current frame")
    ax_img.axis("off")

    ax_bar = fig.add_subplot(gs[0, 1])
    top = sorted(
        [(name, float(v.get("delta_fde_m", 0.0))) for name, v in variants.items() if name != "baseline"],
        key=lambda x: x[1],
        reverse=True,
    )[:18]
    ax_bar.barh([x[0] for x in top][::-1], [x[1] for x in top][::-1], color="#4e79a7")
    ax_bar.set_xlabel("delta FDE vs baseline (m)")
    ax_bar.set_title("largest causal input effects")

    ax = fig.add_subplot(gs[1, :])
    def plot_action(action_list, label, color, lw=2.0):
        arr = torch.tensor(action_list, dtype=torch.float32).unsqueeze(0)
        tr = _traj_from_action(arr)
        ax.plot(tr[:, 0], tr[:, 1], "-o", color=color, linewidth=lw, markersize=3, label=label)
    plot_action(base, "baseline", "#1f77b4", lw=3.0)
    colors = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    for idx, (name, _score) in enumerate(top[:7]):
        variant = variants.get(name) or {}
        if variant.get("action") is None:
            continue
        plot_action(variant["action"], name, colors[idx % len(colors)], lw=1.5)
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.axvline(0, color="#999", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("local x / forward m")
    ax.set_ylabel("local y / +left m")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.suptitle(f"{record['sample_id']} | {record['instruction'][:180]}", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _write_preview_image(sample: dict[str, Any], out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "current_frame.png"
    sample["pil_images"][-1].save(path)
    return str(path)


def _analyze_sample(args, model, flow_model, normalizer, processor, dtype, sample, out_dir: Path) -> dict[str, Any]:
    base = _predict(
        args=args,
        model=model,
        flow_model=flow_model,
        normalizer=normalizer,
        processor=processor,
        sample=sample,
        images=sample["pil_images"],
        instruction=sample["instruction"],
        past_actions=sample.get("past_actions"),
        frame_gaps=sample.get("visual_memory_frame_gaps"),
        dtype=dtype,
    )
    base_info = _action_summary(base, max_actions=args.max_actions, positive_yaw_action=args.positive_yaw_action)
    variants: dict[str, dict[str, Any]] = {
        "baseline": {
            **base_info,
            "delta_action_l2": 0.0,
            "delta_ade_m": 0.0,
            "delta_fde_m": 0.0,
            "action": _action_to_np(base).tolist(),
        }
    }

    for name, (images, past_actions, frame_gaps) in _history_variants(sample).items():
        if name == "history_original":
            continue
        pred = _predict(
            args=args,
            model=model,
            flow_model=flow_model,
            normalizer=normalizer,
            processor=processor,
            sample=sample,
            images=images,
            instruction=sample["instruction"],
            past_actions=past_actions,
            frame_gaps=frame_gaps,
            dtype=dtype,
        )
        variants[name] = {
            **_action_summary(pred, max_actions=args.max_actions, positive_yaw_action=args.positive_yaw_action),
            **_delta_summary(pred, base),
            "action": _action_to_np(pred).tolist(),
        }

    for name, instruction in _manual_instructions(args, sample["instruction"]):
        pred = _predict(
            args=args,
            model=model,
            flow_model=flow_model,
            normalizer=normalizer,
            processor=processor,
            sample=sample,
            images=sample["pil_images"],
            instruction=instruction,
            past_actions=sample.get("past_actions"),
            frame_gaps=sample.get("visual_memory_frame_gaps"),
            dtype=dtype,
        )
        variants[f"instruction_{name}"] = {
            **_action_summary(pred, max_actions=args.max_actions, positive_yaw_action=args.positive_yaw_action),
            **_delta_summary(pred, base),
            "manual_instruction": instruction,
            "action": _action_to_np(pred).tolist(),
        }

    record = {
        "sample_id": sample["sample_id"],
        "source_kind": sample.get("source_kind"),
        "episode_id": sample.get("episode_id"),
        "step_id": sample.get("step_id"),
        "dataset_index": sample.get("dataset_index"),
        "instruction": sample["instruction"],
        "instruction_clauses": _split_instruction_clauses(sample["instruction"]),
        "debug": sample.get("debug", {}),
        "baseline": base_info,
        "baseline_action": _action_to_np(base).tolist(),
        "variants": variants,
        "preview_image_path": _write_preview_image(sample, out_dir),
    }
    _plot_sample(record, out_dir / "probe_summary.png")
    return record


def _mean(records: list[dict[str, Any]], variant: str, key: str) -> float | None:
    vals = []
    for r in records:
        v = ((r.get("variants") or {}).get(variant) or {}).get(key)
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({k for r in records for k in (r.get("variants") or {}).keys() if k != "baseline"})
    summary = {"n": len(records), "variants": {}, "baseline": {}}
    if not records:
        return summary
    for key in ("endpoint_dist_m", "path_length_m", "max_abs_yaw_deg", "discrete_stop"):
        vals = [float((r.get("baseline") or {}).get(key, 0.0)) for r in records]
        summary["baseline"][key] = float(np.mean(vals))
    for variant in variants:
        summary["variants"][variant] = {
            "delta_fde_m": _mean(records, variant, "delta_fde_m"),
            "delta_ade_m": _mean(records, variant, "delta_ade_m"),
            "delta_endpoint_y": _mean(records, variant, "delta_endpoint_y"),
            "delta_endpoint_yaw_deg": _mean(records, variant, "delta_endpoint_yaw_deg"),
            "stop_rate": _mean(records, variant, "discrete_stop"),
        }
    return summary


def _write_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    rows = []
    for r in records:
        for name, v in (r.get("variants") or {}).items():
            rows.append(
                {
                    "sample_id": r.get("sample_id"),
                    "episode_id": r.get("episode_id"),
                    "step_id": r.get("step_id"),
                    "variant": name,
                    "delta_fde_m": v.get("delta_fde_m"),
                    "delta_ade_m": v.get("delta_ade_m"),
                    "delta_endpoint_y": v.get("delta_endpoint_y"),
                    "delta_endpoint_yaw_deg": v.get("delta_endpoint_yaw_deg"),
                    "endpoint_x": v.get("endpoint_x"),
                    "endpoint_y": v.get("endpoint_y"),
                    "path_length_m": v.get("path_length_m"),
                    "discrete_first": v.get("discrete_first"),
                    "discrete_stop": v.get("discrete_stop"),
                    "discrete_actions": json.dumps(v.get("discrete_actions", [])),
                    "manual_instruction": v.get("manual_instruction", ""),
                }
            )
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["sample_id"])
        writer.writeheader()
        writer.writerows(rows)


def _write_report(records: list[dict[str, Any]], summary: dict[str, Any], out_path: Path) -> None:
    variants = summary.get("variants", {})
    def g(name, key):
        v = (variants.get(name) or {}).get(key)
        return "NA" if v is None else f"{float(v):.4f}"
    lines = [
        "# Enactive 历史帧 / 指令 / 阶段 / STOP 因果探针",
        "",
        f"- 样本数：{summary.get('n', 0)}",
        "",
        "## 关键均值",
        "",
        "| 变体 | ΔFDE(m) | ΔADE(m) | Δendpoint_y | Δyaw(deg) | stop率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(variants):
        lines.append(
            f"| `{name}` | {g(name,'delta_fde_m')} | {g(name,'delta_ade_m')} | "
            f"{g(name,'delta_endpoint_y')} | {g(name,'delta_endpoint_yaw_deg')} | {g(name,'stop_rate')} |"
        )
    lines.extend(
        [
            "",
            "## 读法",
            "",
            "- `history_current_only` 大：10 帧历史图像有因果影响；小：主要 Markov 或主要靠当前帧/文本/动作 token。",
            "- `history_frames_*` 小但 `history_action_*` 大：不是图像历史在起作用，而是 FAST 历史动作 token 在驱动。",
            "- `instruction_manual_*` 小：短指令不能稳定控制 16 horizon；大但方向不符合指令：语义到动作方向映射错。",
            "- `instruction_clause_*` 没有明显分组或随机跳：长指令阶段没有被稳定定位。",
            "- `remove_stop_wait_clause` 明显改变 STOP / endpoint：STOP 受文本 stop/wait 子句影响；不变则更多来自短轨迹/动作先验。",
            "- `current_gray/noise` 大：当前视觉有因果控制；小：视觉闭环纠偏弱。",
            "",
            "## 单样本输出",
            "",
            "每个 `samples/<sample_id>/probe_summary.png` 展示当前帧、最大 causal effect 和不同变体轨迹。",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(args.prompt_path).is_absolute():
        args.prompt_path = str(PROJECT_ROOT / args.prompt_path)

    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    _dataset, _collator, processor = load_eval_dataloader(model, args.checkpoint, args)
    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
            args.checkpoint,
        ),
    )

    if args.source == "closed_loop":
        samples = _load_closed_loop_samples(args, flow_model, dtype)
    else:
        samples = _load_dataset_samples(args, model, flow_model, dtype, normalizer)

    records = []
    for i, sample in enumerate(samples):
        print(f"[probe] {i + 1}/{len(samples)} {sample['sample_id']}")
        sample_dir = out_dir / "samples" / str(sample["sample_id"])
        records.append(_analyze_sample(args, model, flow_model, normalizer, processor, dtype, sample, sample_dir))

    summary = _summarize(records)
    payload = {
        "checkpoint": args.checkpoint,
        "source": args.source,
        "closed_loop_dir": args.closed_loop_dir,
        "steps": args.steps,
        "prompt_path": args.prompt_path,
        "summary": summary,
        "records": records,
    }
    (out_dir / "history_instruction_progress_probe.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    _write_csv(records, out_dir / "history_instruction_progress_probe.csv")
    _write_report(records, summary, out_dir / "README.md")
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
