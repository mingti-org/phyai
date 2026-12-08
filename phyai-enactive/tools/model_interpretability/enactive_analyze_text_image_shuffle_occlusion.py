#!/usr/bin/env python3
"""Text/image shuffle and pixel occlusion diagnostics for Enactive actions.

This eval-only tool compares how much a checkpoint's predicted trajectory
changes when we perturb the instruction text, replace images, or locally gray
out image patches. It is meant to test whether closed-loop failures are more
consistent with weak visual correction or with instruction/text conditioning.
"""

from __future__ import annotations

import argparse
import ast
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
from transformers import BatchFeature
from enactive.core.prompt.config import load_prompt_adapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_action_future_self_attention import (  # noqa: E402
    _delta_metrics,
    _trajectory_metrics,
)
from enactive_analyze_eval_attention import (  # noqa: E402
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive_prove_visual_info_transfer import (  # noqa: E402
    _to_pil_safe,
    make_ablated_images,
    run_action_inference,
)
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes  # noqa: E402
from sample_sources import (  # noqa: E402
    IndexedIterableDataset,
    closed_loop_frame_paths,
    parse_snapshot_scalar as _parse_scalar_field,
    select_closed_loop_snapshot_paths as _pick_closed_loop_replay_paths,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Enactive text/image shuffle and pixel occlusion diagnostic. Pass exactly one explicit source: "
            "--source dataset with --dataset_config, or --source closed_loop with --closed_loop_dir."
        )
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--source",
        choices=("dataset", "closed_loop"),
        required=True,
        help=(
            "Explicit sample source. 'dataset' reads Enactive/gr00t data through --dataset_config; "
            "'closed_loop' reads saved eval_canary closed_loop snapshots through --closed_loop_dir."
        ),
    )
    p.add_argument("--dataset_config", default="scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default="scripts/configs/prompts/cot_10img.py")
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--sample_ids", default="", help="Comma-separated dataset positions")
    p.add_argument("--max_samples", type=int, default=8, help="Maximum samples to analyze for either source.")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--random_sample",
        action="store_true",
        help="Use a deterministic random subset when no --sample_ids are provided.",
    )
    p.add_argument("--occlusion_grid", type=int, default=2, help="NxN patches; 0 disables pixel occlusion")
    p.add_argument(
        "--occlusion_frame_mode",
        choices=("current", "all"),
        default="current",
        help="Occlude only the current/final understander frame or every understander frame.",
    )
    p.add_argument("--closed_loop_dir", default="", help="Required for --source closed_loop; optional summary path for dataset source.")
    p.add_argument(
        "--steps",
        dest="closed_loop_replay_steps",
        metavar="STEPS",
        default="auto",
        help=(
            "closed_loop source: use 'auto' to sample infer_*.txt snapshots from --closed_loop_dir, "
            "or pass comma-separated episode:step / infer_*.txt paths. Total count is capped by --max_samples."
        ),
    )
    p.add_argument("--closed_loop_replay_steps", dest="closed_loop_replay_steps", help=argparse.SUPPRESS)
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/model_interpretability/text_image_shuffle_occlusion"),
    )
    return p.parse_args()


def _select_dataset(vla_dataset, indices: list[int]):
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if is_streaming_vla_dataset(vla_dataset):
        return IndexedIterableDataset(vla_dataset, indices)
    return Subset(vla_dataset, indices)


def _move_action_input(batch: dict[str, Any], device: str) -> BatchFeature:
    out = {}
    for key, value in batch.get("action_input", {}).items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return BatchFeature(out)


def _state_from_action_input(flow_model, action_input: BatchFeature, device: str, dtype: torch.dtype) -> torch.Tensor:
    state = action_input.get("state")
    if state is None:
        state_dim = flow_model.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
    elif state.ndim == 2:
        state = state.unsqueeze(0)
    return state.to(device=device, dtype=dtype)


def _empty_state(flow_model, device: str, dtype: torch.dtype) -> torch.Tensor:
    state_dim = flow_model.state_proj.in_features
    return torch.zeros(1, 1, state_dim, device=device, dtype=dtype)


def _to_abs_traj(action_tensor: torch.Tensor) -> np.ndarray:
    action_np = action_tensor[0].detach().float().cpu().numpy()
    return relative_action_to_trajectory(np.array([0.0, 0.0, 0.0, 0.0]), action_np[:, :4], degree=True)


def _patch_gray(img: Image.Image, row: int, col: int, grid: int) -> Image.Image:
    out = img.convert("RGB").copy()
    arr = np.asarray(out, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    y0 = int(round(row * h / grid))
    y1 = int(round((row + 1) * h / grid))
    x0 = int(round(col * w / grid))
    x1 = int(round((col + 1) * w / grid))
    arr[y0:y1, x0:x1, :] = 128
    return Image.fromarray(arr)


def _sample_id_json_value(sample_id: Any) -> int | str:
    try:
        return int(sample_id)
    except (TypeError, ValueError):
        return str(sample_id)


def _sample_output_stem(sample_id: Any) -> str:
    text = str(sample_id)
    if text.isdigit():
        return f"sample_{int(text):06d}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return f"sample_{safe or 'unknown'}"


def _predict_denorm(
    *,
    model,
    flow_model,
    normalizer: MetadataNormalizer,
    processor,
    pil_images: list[Image.Image],
    instruction: str,
    past_actions,
    state: torch.Tensor,
    prompt_path: str,
    device: str,
    dtype: torch.dtype,
    visual_memory_pose_delta: torch.Tensor | None,
    visual_memory_frame_gaps: torch.Tensor | None,
    num_inference_steps: int,
    seed: int,
) -> torch.Tensor:
    prompt_adapter = load_prompt_adapter(prompt_path)

    visual_modes = resolve_visual_memory_modes(getattr(model, "config", None), num_understander_frames=len(pil_images))
    rendered = prompt_adapter.render_sample(
        processor=processor,
        instruction=instruction,
        frames=pil_images,
        use_video_mode=visual_modes.use_video_mode,
        current_image_only=(
            visual_modes.use_video_vit_memory
            or visual_modes.geometry_current_image_only
        ),
        geometry_tokens_enabled=visual_modes.geometry_memory_enabled,
        inference=True,
    )
    processor_images = rendered.images
    processor_videos = rendered.videos
    formatted_texts = [rendered.prompt_text]
    if processor_videos:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[processor_images] if processor_images else None,
            videos=processor_videos,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
    else:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[processor_images] if processor_images else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
    vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}

    visual_memory_inputs = {}
    if visual_modes.use_video_vit_memory:
        visual_memory_inputs = processor(
            text=[""],
            videos=[pil_images],
            return_tensors="pt",
            padding=True,
        )
        visual_memory_inputs = {k: v.to(device) for k, v in visual_memory_inputs.items()}
    pixel_values = vlm_inputs.get("pixel_values")
    if pixel_values is not None:
        pixel_values = pixel_values.to(dtype=dtype)
    pixel_values_videos = vlm_inputs.get("pixel_values_videos")
    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.to(dtype=dtype)
    vm_pixel_values_videos = visual_memory_inputs.get("pixel_values_videos")
    if vm_pixel_values_videos is not None:
        vm_pixel_values_videos = vm_pixel_values_videos.to(dtype=dtype)

    if isinstance(visual_memory_pose_delta, torch.Tensor):
        visual_memory_pose_delta = visual_memory_pose_delta.to(device)
    if isinstance(visual_memory_frame_gaps, torch.Tensor):
        visual_memory_frame_gaps = visual_memory_frame_gaps.to(device)
    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs["attention_mask"],
            prompt_input_ids=vlm_inputs["input_ids"],
            prompt_attention_mask=vlm_inputs["attention_mask"],
            pixel_values=pixel_values,
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            visual_memory_pixel_values_videos=vm_pixel_values_videos,
            visual_memory_video_grid_thw=visual_memory_inputs.get("video_grid_thw"),
            visual_memory_pose_delta=visual_memory_pose_delta,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
            past_actions=past_actions,
            generator_prompt_only=True,
            infer_generate=False,
        )
    understander_condition = condition_result["understander_condition"]
    if isinstance(understander_condition, BatchFeature):
        und = understander_condition
    elif isinstance(understander_condition, dict):
        und = BatchFeature(understander_condition)
    else:
        und = model.generator.flow_model._get_und_context(understander_condition)
    pred_norm = run_action_inference(
        flow_model,
        und,
        state,
        num_inference_steps=num_inference_steps,
        seed=seed,
    )
    return normalizer.denormalize_action_pred(pred_norm[..., :4])


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else 0.0


def _mean_optional(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _choose_swap_sample(samples: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if len(samples) <= 1:
        return samples[index]
    this = samples[index]
    this_instruction = str(this.get("instruction", ""))
    half = max(1, len(samples) // 2)
    for offset in list(range(half, len(samples))) + list(range(1, half)):
        cand = samples[(index + offset) % len(samples)]
        if str(cand.get("instruction", "")) != this_instruction:
            return cand
    return samples[(index + half) % len(samples)]


def _plot_sample(record: dict[str, Any], output_path: Path) -> None:
    variants = record["variant_actions"]
    gt = record.get("gt_action")

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.3], width_ratios=[1.2, 1.2, 1.0])

    ax_img = fig.add_subplot(gs[0, 0])
    current_img = record["preview_image"]
    ax_img.imshow(current_img)
    ax_img.set_title("current understander frame")
    ax_img.axis("off")

    ax_occ = fig.add_subplot(gs[0, 1])
    occ = np.asarray(record.get("occlusion_map") or [], dtype=np.float32)
    ax_occ.imshow(current_img)
    if occ.size:
        ax_occ.imshow(occ, cmap="jet", alpha=0.55, extent=(0, current_img.size[0], current_img.size[1], 0))
    ax_occ.set_title(
        "pixel occlusion delta"
        if occ.size
        else "pixel occlusion disabled"
    )
    ax_occ.axis("off")

    ax_bar = fig.add_subplot(gs[0, 2])
    labels = []
    vals = []
    for name, metrics in record["variant_metrics"].items():
        if name == "baseline":
            continue
        labels.append(name)
        vals.append(float(metrics.get("delta_ade_vs_baseline", 0.0) or 0.0))
    ax_bar.barh(labels, vals, color="#377eb8")
    ax_bar.set_xlabel("delta ADE vs baseline (m)")
    ax_bar.set_title("input perturbation effect")

    ax_traj = fig.add_subplot(gs[1, :])
    colors = {
        "baseline": "#1f77b4",
        "gray_image": "#7f7f7f",
        "noise_image": "#8c564b",
        "image_shuffle": "#ff7f0e",
        "text_shuffle": "#d62728",
    }
    if gt is not None:
        gt_traj = _to_abs_traj(gt)
        ax_traj.plot(gt_traj[:, 0], gt_traj[:, 1], "--", color="black", linewidth=2, label="GT")
        ax_traj.scatter(gt_traj[-1, 0], gt_traj[-1, 1], marker="x", color="black")
    for name, action in variants.items():
        traj = _to_abs_traj(action)
        ax_traj.plot(traj[:, 0], traj[:, 1], color=colors.get(name), label=name)
        ax_traj.scatter(traj[-1, 0], traj[-1, 1], s=30, color=colors.get(name))
    ax_traj.scatter([0], [0], marker="^", color="green", label="start")
    ax_traj.axis("equal")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.set_title(
        f"sample={record['sample_id']} | {record['instruction'][:120]}"
    )
    ax_traj.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _extract_block_table(text: str, header: str) -> list[list[float]]:
    marker = f"[{header}]"
    idx = text.find(marker)
    if idx < 0:
        return []
    tail = text[idx + len(marker):]
    lines = tail.splitlines()
    rows: list[list[float]] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_table:
                break
            continue
        if stripped.startswith("[") and in_table:
            break
        if stripped.startswith("step,"):
            in_table = True
            continue
        if not in_table:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 5:
            break
        try:
            rows.append([float(v) for v in parts[1:5]])
        except ValueError:
            break
    return rows


def _parse_list_field(text: str, key: str) -> list[Any] | None:
    match = re.search(rf"^{re.escape(key)}:\s*(\[.*?\])\s*$", text, flags=re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def _understander_images_from_closed_loop(txt_path: Path, understander_indices: list[int]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in closed_loop_frame_paths(txt_path, understander_indices)]


def _load_closed_loop_replay_samples(
    *,
    closed_loop_dir: str,
    spec: str,
    limit: int,
    flow_model,
    device: str,
    dtype: torch.dtype,
    seed: int,
) -> list[dict[str, Any]]:
    paths = _pick_closed_loop_replay_paths(closed_loop_dir, spec, limit)
    samples: list[dict[str, Any]] = []
    for i, txt_path in enumerate(paths):
        text = txt_path.read_text(errors="ignore")
        instruction = _parse_scalar_field(text, "instruction")
        episode_id = _parse_scalar_field(text, "episode_id") or txt_path.parent.name.split("_", 1)[0]
        step_id_s = _parse_scalar_field(text, "step_id")
        step_id = int(step_id_s) if step_id_s.isdigit() else i
        understander_indices = _parse_list_field(text, "understander_indices") or []
        understander_indices = [int(x) for x in understander_indices if str(x).strip().lstrip("-").isdigit()]
        pil_images = _understander_images_from_closed_loop(txt_path, understander_indices)
        if not pil_images:
            print(f"[warn] skip closed-loop snapshot {txt_path}: no snapshot frames")
            continue

        state = _empty_state(flow_model, device, dtype)
        state_norm = _parse_list_field(text, "state_norm") or []
        for j, value in enumerate(state_norm[:4]):
            state[0, 0, j] = float(value)

        past_rows = _extract_block_table(text, "past_actions_interp_16")
        past_actions = None
        if past_rows:
            past_actions = torch.tensor(past_rows, device=device, dtype=torch.float32).unsqueeze(0)

        frame_gaps = None
        pose_delta = None
        if understander_indices:
            gaps = np.asarray(understander_indices, dtype=np.int64) - int(understander_indices[-1])
            frame_gaps = torch.from_numpy(gaps).long().unsqueeze(0)
            pose_delta = torch.zeros((1, len(understander_indices), 4), dtype=torch.float32)

        samples.append(
            {
                "sample_id": f"cl_ep{episode_id}_step{step_id:05d}",
                "source_kind": "closed_loop_replay",
                "closed_loop_txt": str(txt_path),
                "episode_id": episode_id,
                "step_id": step_id,
                "instruction": instruction,
                "pil_images": pil_images,
                "past_actions": past_actions,
                "state": state,
                "gt_action": None,
                "visual_memory_pose_delta": pose_delta,
                "visual_memory_frame_gaps": frame_gaps,
                "seed": seed + 10000 + i,
            }
        )
    return samples


def _closed_loop_summary(path: str) -> dict[str, Any]:
    if not path:
        return {}
    root = Path(path)
    if not root.exists():
        return {"error": f"closed_loop_dir not found: {path}"}
    out: dict[str, Any] = {"path": str(root)}
    summary_path = root / "summary.json"
    if summary_path.exists():
        try:
            out["summary"] = json.loads(summary_path.read_text())
        except Exception as exc:
            out["summary_error"] = str(exc)
    step_path = root / "step_metrics.jsonl"
    if step_path.exists():
        rows = []
        for line in step_path.read_text(errors="ignore").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        if rows:
            out["step_metrics"] = {
                "n": len(rows),
                "episodes": sorted({str(r.get("episode_id")) for r in rows}),
                "distance_to_goal_start": float(rows[0].get("distance_to_goal", 0.0)),
                "distance_to_goal_end": float(rows[-1].get("distance_to_goal", 0.0)),
                "min_distance": float(min(float(r.get("min_distance", r.get("distance_to_goal", 0.0))) for r in rows)),
            }
    server_log = root / "server.log"
    if server_log.exists():
        text = server_log.read_text(errors="ignore")
        out["server_log_counts"] = {
            "planner_actions": text.count("Out | Actions Seq"),
            "stop_actions": text.count("Out | Actions Seq: [0]"),
            "physical_move_zero": text.count("Physical Move: 0.0000m"),
            "discrete_planner_first8": text.count("Discrete planner uses first 8 waypoints"),
        }
    prompt_payloads = sorted(root.glob("enactive_server_snapshots/*/enactive_prompts/step_*/enactive_prompt_payload.json"))
    out["prompt_payload_count"] = len(prompt_payloads)
    if prompt_payloads:
        examples = []
        for payload_path in prompt_payloads[:3]:
            try:
                payload = json.loads(payload_path.read_text())
            except Exception:
                continue
            examples.append(
                {
                    "path": str(payload_path),
                    "episode_id": payload.get("episode_id"),
                    "step_id": payload.get("step_id"),
                    "instruction": payload.get("instruction", "")[:200],
                    "num_understander_frames": payload.get("num_understander_frames"),
                }
            )
        out["prompt_payload_examples"] = examples
    return out


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    variant_names = [k for k in records[0]["variant_metrics"].keys() if k != "baseline"] if records else []
    summary: dict[str, Any] = {
        "n": len(records),
        "baseline": {},
        "variants": {},
        "occlusion": {},
        "shuffle_validity": {},
        "diagnosis": {},
    }
    if not records:
        return summary
    base_rows = [r["baseline_metrics"] for r in records]
    for key in ("ade", "fde", "yaw_err_last16", "length_ratio", "pred_length", "gt_length"):
        summary["baseline"][key] = _mean_optional(base_rows, key)
    for variant in variant_names:
        rows = [r["variant_metrics"][variant] for r in records if variant in r["variant_metrics"]]
        summary["variants"][variant] = {
            "delta_ade_vs_baseline": _mean(rows, "delta_ade_vs_baseline"),
            "delta_fde_vs_baseline": _mean(rows, "delta_fde_vs_baseline"),
            "mean_abs_dyaw_delta_deg": _mean(rows, "mean_abs_dyaw_delta_deg"),
            "endpoint_delta_m": _mean(rows, "endpoint_delta_m"),
            "ade_vs_gt": _mean_optional(rows, "ade"),
            "fde_vs_gt": _mean_optional(rows, "fde"),
            "gt_ade_degradation": _mean_optional(rows, "gt_ade_degradation"),
            "gt_fde_degradation": _mean_optional(rows, "gt_fde_degradation"),
        }
    occ_rows = [r["occlusion"] for r in records if r.get("occlusion")]
    if occ_rows:
        summary["occlusion"] = {
            "max_delta_ade_mean": _mean(occ_rows, "max_delta_ade"),
            "mean_delta_ade_mean": _mean(occ_rows, "mean_delta_ade"),
            "p95_delta_ade_mean": _mean(occ_rows, "p95_delta_ade"),
        }
    summary["shuffle_validity"] = {
        "text_changed_count": int(sum(bool(r.get("text_shuffle_changed_instruction")) for r in records)),
        "image_changed_count": int(sum(bool(r.get("image_shuffle_changed_sample")) for r in records)),
    }
    image_effect = max(
        summary["variants"].get("gray_image", {}).get("delta_ade_vs_baseline", 0.0),
        summary["variants"].get("noise_image", {}).get("delta_ade_vs_baseline", 0.0),
        summary["variants"].get("image_shuffle", {}).get("delta_ade_vs_baseline", 0.0),
        summary["occlusion"].get("max_delta_ade_mean", 0.0),
    )
    text_effect = summary["variants"].get("text_shuffle", {}).get("delta_ade_vs_baseline", 0.0)
    summary["diagnosis"] = {
        "image_effect_max_m": float(image_effect),
        "text_shuffle_effect_m": float(text_effect),
        "text_over_image_ratio": float(text_effect / max(image_effect, 1e-6)),
        "evidence": _diagnose_effect_pattern(summary),
    }
    return summary


def _diagnose_effect_pattern(summary: dict[str, Any]) -> str:
    variants = summary.get("variants") or {}
    occlusion = summary.get("occlusion") or {}
    gray = float((variants.get("gray_image") or {}).get("delta_ade_vs_baseline") or 0.0)
    noise = float((variants.get("noise_image") or {}).get("delta_ade_vs_baseline") or 0.0)
    image_shuffle = float((variants.get("image_shuffle") or {}).get("delta_ade_vs_baseline") or 0.0)
    text = float((variants.get("text_shuffle") or {}).get("delta_ade_vs_baseline") or 0.0)
    occ = float(occlusion.get("max_delta_ade_mean") or 0.0)
    full_image = max(gray, noise, image_shuffle)
    if text > 2.0 * max(full_image, occ, 1e-6):
        return "text_dominates_visual_perturbations"
    if full_image > 2.0 * max(text, 1e-6) and occ < 0.25 * max(full_image, 1e-6):
        return "global_visual_sensitive_but_local_occlusion_weak"
    if max(full_image, occ) > 2.0 * max(text, 1e-6):
        return "visual_perturbations_dominate_text_shuffle"
    return "visual_and_text_effects_comparable"


def _analyze_samples(
    *,
    samples: list[dict[str, Any]],
    model,
    flow_model,
    normalizer: MetadataNormalizer,
    processor,
    prompt_path: Path,
    args: argparse.Namespace,
    dtype: torch.dtype,
    output_dir: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        print(f"[sample {i + 1}/{len(samples)}] id={sample['sample_id']}")
        swap_sample = _choose_swap_sample(samples, i)
        text_changed = str(swap_sample.get("instruction", "")) != str(sample.get("instruction", ""))
        image_changed = str(swap_sample["sample_id"]) != str(sample["sample_id"])
        baseline = _predict_denorm(
            model=model,
            flow_model=flow_model,
            normalizer=normalizer,
            processor=processor,
            pil_images=sample["pil_images"],
            instruction=sample["instruction"],
            past_actions=sample["past_actions"],
            state=sample["state"],
            prompt_path=str(prompt_path),
            device=args.device,
            dtype=dtype,
            visual_memory_pose_delta=sample.get("visual_memory_pose_delta"),
            visual_memory_frame_gaps=sample.get("visual_memory_frame_gaps"),
            num_inference_steps=args.num_inference_steps,
            seed=sample["seed"],
        )
        gt_eval = sample["gt_action"]
        baseline_metrics = _trajectory_metrics(baseline, gt_eval, sample["instruction"], 0)
        baseline_metrics["sample_id"] = _sample_id_json_value(sample["sample_id"])
        variant_actions: dict[str, torch.Tensor] = {"baseline": baseline}
        variant_metrics: dict[str, dict[str, Any]] = {"baseline": baseline_metrics}

        variants = {
            "gray_image": (make_ablated_images(sample["pil_images"], "gray"), sample["instruction"]),
            "noise_image": (make_ablated_images(sample["pil_images"], "noise"), sample["instruction"]),
            "image_shuffle": (swap_sample["pil_images"], sample["instruction"]),
            "text_shuffle": (sample["pil_images"], swap_sample["instruction"]),
        }
        for variant_name, (variant_images, variant_instruction) in variants.items():
            pred = _predict_denorm(
                model=model,
                flow_model=flow_model,
                normalizer=normalizer,
                processor=processor,
                pil_images=variant_images,
                instruction=variant_instruction,
                past_actions=sample["past_actions"],
                state=sample["state"],
                prompt_path=str(prompt_path),
                device=args.device,
                dtype=dtype,
                visual_memory_pose_delta=sample.get("visual_memory_pose_delta"),
                visual_memory_frame_gaps=sample.get("visual_memory_frame_gaps"),
                num_inference_steps=args.num_inference_steps,
                seed=sample["seed"],
            )
            metrics = _trajectory_metrics(pred, gt_eval, sample["instruction"], 0)
            metrics["sample_id"] = _sample_id_json_value(sample["sample_id"])
            metrics.update(_delta_metrics(pred, baseline))
            if baseline_metrics.get("ade") is not None and metrics.get("ade") is not None:
                metrics["gt_ade_degradation"] = float(metrics["ade"] - baseline_metrics["ade"])
                metrics["gt_fde_degradation"] = float(metrics["fde"] - baseline_metrics["fde"])
            variant_actions[variant_name] = pred
            variant_metrics[variant_name] = metrics
            print(
                f"  {variant_name}: dADE={metrics['delta_ade_vs_baseline']:.4f} "
                f"dFDE={metrics['delta_fde_vs_baseline']:.4f} "
                f"dYaw={metrics['mean_abs_dyaw_delta_deg']:.2f}"
            )

        occlusion_info: dict[str, Any] = {}
        occlusion_map = None
        if args.occlusion_grid > 0:
            frame_indices = (
                list(range(len(sample["pil_images"])))
                if args.occlusion_frame_mode == "all"
                else [len(sample["pil_images"]) - 1]
            )
            deltas = []
            current_map = np.zeros((args.occlusion_grid, args.occlusion_grid), dtype=np.float32)
            for frame_idx in frame_indices:
                for row in range(args.occlusion_grid):
                    for col in range(args.occlusion_grid):
                        patched = list(sample["pil_images"])
                        patched[frame_idx] = _patch_gray(patched[frame_idx], row, col, args.occlusion_grid)
                        pred = _predict_denorm(
                            model=model,
                            flow_model=flow_model,
                            normalizer=normalizer,
                            processor=processor,
                            pil_images=patched,
                            instruction=sample["instruction"],
                            past_actions=sample["past_actions"],
                            state=sample["state"],
                            prompt_path=str(prompt_path),
                            device=args.device,
                            dtype=dtype,
                            visual_memory_pose_delta=sample.get("visual_memory_pose_delta"),
                            visual_memory_frame_gaps=sample.get("visual_memory_frame_gaps"),
                            num_inference_steps=args.num_inference_steps,
                            seed=sample["seed"],
                        )
                        delta = _delta_metrics(pred, baseline)["delta_ade_vs_baseline"]
                        deltas.append(float(delta))
                        if frame_idx == len(sample["pil_images"]) - 1:
                            current_map[row, col] = float(delta)
            if deltas:
                deltas_np = np.asarray(deltas, dtype=np.float32)
                occlusion_info = {
                    "frame_mode": args.occlusion_frame_mode,
                    "grid": int(args.occlusion_grid),
                    "num_patches": int(len(deltas)),
                    "max_delta_ade": float(np.max(deltas_np)),
                    "mean_delta_ade": float(np.mean(deltas_np)),
                    "p95_delta_ade": float(np.percentile(deltas_np, 95)),
                }
                occlusion_map = current_map
                print(
                    f"  occlusion: max={occlusion_info['max_delta_ade']:.4f} "
                    f"mean={occlusion_info['mean_delta_ade']:.4f}"
                )

        record = {
            "sample_id": _sample_id_json_value(sample["sample_id"]),
            "source_kind": sample.get("source_kind", "dataset"),
            "instruction": sample["instruction"],
            "text_shuffle_instruction": swap_sample["instruction"],
            "text_shuffle_changed_instruction": bool(text_changed),
            "image_shuffle_sample_id": _sample_id_json_value(swap_sample["sample_id"]),
            "image_shuffle_changed_sample": bool(image_changed),
            "baseline_metrics": baseline_metrics,
            "variant_metrics": variant_metrics,
            "occlusion": occlusion_info,
            "variant_actions": variant_actions,
            "gt_action": gt_eval,
            "preview_image": sample["pil_images"][-1],
            "occlusion_map": occlusion_map.tolist() if occlusion_map is not None else None,
        }
        for key in ("closed_loop_txt", "episode_id", "step_id"):
            if key in sample:
                record[key] = sample[key]
        _plot_sample(record, output_dir / f"{_sample_output_stem(sample['sample_id'])}_shuffle_occlusion.png")
        record["variant_actions"] = {
            name: action.detach().float().cpu().tolist()
            for name, action in variant_actions.items()
        }
        record["gt_action"] = gt_eval.detach().float().cpu().tolist() if isinstance(gt_eval, torch.Tensor) else None
        record.pop("preview_image", None)
        records.append(record)
    return records


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = Path(args.prompt_path)
    if not prompt_path.is_absolute():
        prompt_path = PROJECT_ROOT / prompt_path

    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)
    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    raw_samples: list[dict[str, Any]] = []
    replay_samples: list[dict[str, Any]] = []
    indices: list[int] = []
    if args.source == "dataset":
        if args.sample_ids:
            indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
        else:
            n = min(args.max_samples, len(vla_dataset))
            if args.random_sample:
                rng = np.random.RandomState(args.seed)
                indices = sorted(rng.choice(len(vla_dataset), size=n, replace=False).tolist())
            else:
                indices = list(range(n))
        if not indices:
            raise ValueError("--source dataset selected no samples")

        loader = DataLoader(
            _select_dataset(vla_dataset, indices),
            batch_size=1,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )

        for i, batch in enumerate(loader):
            if i >= len(indices):
                break
            sample_id = indices[i]
            action_input = _move_action_input(batch, args.device)
            understander_images = batch.get("understander_images")
            pil_images = []
            if understander_images is not None:
                for f_idx in range(understander_images.shape[1]):
                    pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
            if not pil_images:
                print(f"[warn] skip sample {sample_id}: no understander_images")
                continue
            state = _state_from_action_input(flow_model, action_input, args.device, dtype)
            gt_actions = action_input.get("action")
            gt_eval = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
            raw_samples.append(
                {
                    "sample_id": sample_id,
                    "source_kind": "dataset",
                    "instruction": batch.get("instruction", [""])[0],
                    "pil_images": pil_images,
                    "past_actions": action_input.get("past_actions"),
                    "state": state,
                    "gt_action": gt_eval,
                    "visual_memory_pose_delta": batch.get("visual_memory_pose_delta"),
                    "visual_memory_frame_gaps": batch.get("visual_memory_frame_gaps"),
                    "seed": args.seed + i,
                }
            )
        if not raw_samples:
            raise RuntimeError("No usable dataset samples with understander_images")
    else:
        if not args.closed_loop_dir:
            raise ValueError("--source closed_loop requires --closed_loop_dir")
        replay_samples = _load_closed_loop_replay_samples(
            closed_loop_dir=args.closed_loop_dir,
            spec=args.closed_loop_replay_steps,
            limit=args.max_samples,
            flow_model=flow_model,
            device=args.device,
            dtype=dtype,
            seed=args.seed,
        )
        if not replay_samples:
            raise RuntimeError(f"No usable closed-loop snapshot samples under {args.closed_loop_dir}")
        print(f"[load] closed-loop snapshot samples: {len(replay_samples)}")

    records = _analyze_samples(
        samples=raw_samples if args.source == "dataset" else replay_samples,
        model=model,
        flow_model=flow_model,
        normalizer=normalizer,
        processor=processor,
        prompt_path=prompt_path,
        args=args,
        dtype=dtype,
        output_dir=output_dir,
    )

    summary = _summarize(records)
    summaries_by_source = {
        source: _summarize([r for r in records if r.get("source_kind") == source])
        for source in sorted({str(r.get("source_kind", "dataset")) for r in records})
    }
    closed_loop = _closed_loop_summary(args.closed_loop_dir)
    output = {
        "checkpoint": args.checkpoint,
        "source": args.source,
        "dataset_config": args.dataset_config,
        "eval_dataset_path": args.eval_dataset_path,
        "eval_data_config": args.eval_data_config,
        "prompt_path": str(prompt_path),
        "num_inference_steps": args.num_inference_steps,
        "sample_ids": indices,
        "closed_loop_replay_steps": args.closed_loop_replay_steps,
        "summary": summary,
        "summaries_by_source": summaries_by_source,
        "closed_loop": closed_loop,
        "records": records,
    }
    out_json = output_dir / "text_image_shuffle_occlusion_summary.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    lines = [
        "Text/Image Shuffle + Pixel Occlusion Report",
        f"checkpoint: {args.checkpoint}",
        f"samples: {len(records)}",
        f"output_dir: {output_dir}",
        "",
        "Baseline:",
        json.dumps(summary["baseline"], indent=2, ensure_ascii=False),
        "",
        "Perturbation means:",
        json.dumps(summary["variants"], indent=2, ensure_ascii=False),
        "",
        "Pixel occlusion:",
        json.dumps(summary["occlusion"], indent=2, ensure_ascii=False),
        "",
        "Diagnosis:",
        json.dumps(summary["diagnosis"], indent=2, ensure_ascii=False),
    ]
    if summaries_by_source:
        lines.extend(["", "Summaries by source:", json.dumps(summaries_by_source, indent=2, ensure_ascii=False)])
    if closed_loop:
        lines.extend(["", "Closed-loop reference:", json.dumps(closed_loop, indent=2, ensure_ascii=False)[:6000]])
    report = output_dir / "report.txt"
    report.write_text("\n".join(lines))
    print(f"[save] {out_json}")
    print(f"[save] {report}")


if __name__ == "__main__":
    main()
