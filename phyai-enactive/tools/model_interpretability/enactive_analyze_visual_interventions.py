#!/usr/bin/env python3
"""Causal visual intervention probes for Enactive closed-loop snapshot states.

This script answers a narrower set of questions than the generic shuffle /
occlusion diagnostic:

* occlude semantic-proxy current-frame regions;
* replace only the current frame while keeping history fixed;
* shuffle/reverse only history frames while keeping current fixed;
* run current-only inference with no history frames.

The default "semantic" regions are geometric proxies. They are not detector
labels; use ``--semantic_region_json`` for manually annotated door / junction /
goal boxes when available.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_action_future_self_attention import _delta_metrics, _trajectory_metrics  # noqa: E402
from enactive_analyze_eval_attention import load_eval_dataloader, load_model, resolve_metadata_path  # noqa: E402
from enactive_analyze_text_image_shuffle_occlusion import (  # noqa: E402
    _load_closed_loop_replay_samples,
    _move_action_input,
    _predict_denorm,
    _sample_id_json_value,
    _state_from_action_input,
    _to_abs_traj,
)
from sample_sources import IndexedIterableDataset  # noqa: E402
from enactive_prove_visual_info_transfer import _to_pil_safe  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402


@dataclass(frozen=True)
class RegionSpec:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Enactive causal visual intervention probe. Pass exactly one explicit source: "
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
    p.add_argument("--dataset_config", default="scripts/configs/data/enactive__upload_125cm_30deg_vln_ce_pose_only__h16.yaml")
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
    p.add_argument("--closed_loop_dir", default="", help="Required for --source closed_loop")
    p.add_argument(
        "--steps",
        dest="closed_loop_replay_steps",
        metavar="STEPS",
        default="auto",
        help="closed_loop source: auto or episode:step/path list; total count is capped by --max_samples.",
    )
    p.add_argument("--closed_loop_replay_steps", dest="closed_loop_replay_steps", help=argparse.SUPPRESS)
    p.add_argument("--semantic_region_json", default="", help="Optional JSON mapping sample_id to normalized boxes")
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def _select_dataset(vla_dataset, indices: list[int]):
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if is_streaming_vla_dataset(vla_dataset):
        return IndexedIterableDataset(vla_dataset, indices)
    from torch.utils.data import Subset

    return Subset(vla_dataset, indices)


def _safe_stem(text: Any) -> str:
    raw = str(text)
    if raw.isdigit():
        return f"sample_{int(raw):06d}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "sample"


def _auto_regions() -> list[RegionSpec]:
    return [
        RegionSpec("semantic_proxy_center_doorway", 0.32, 0.18, 0.68, 0.78),
        RegionSpec("semantic_proxy_left_exit", 0.00, 0.16, 0.48, 0.86),
        RegionSpec("semantic_proxy_right_exit", 0.52, 0.16, 1.00, 0.86),
        RegionSpec("semantic_proxy_far_center", 0.24, 0.00, 0.76, 0.52),
        RegionSpec("semantic_proxy_floor_path", 0.22, 0.48, 0.78, 1.00),
    ]


def _load_region_json(path: str) -> dict[str, list[RegionSpec]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text())
    out: dict[str, list[RegionSpec]] = {}
    for sample_id, rows in payload.items():
        specs: list[RegionSpec] = []
        for i, row in enumerate(rows):
            name = str(row.get("name") or f"manual_region_{i}")
            box = row.get("box") or row
            specs.append(
                RegionSpec(
                    name=name,
                    x0=float(box["x0"]),
                    y0=float(box["y0"]),
                    x1=float(box["x1"]),
                    y1=float(box["y1"]),
                )
            )
        out[str(sample_id)] = specs
    return out


def _patch_region(img: Image.Image, spec: RegionSpec) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    x0 = int(round(max(0.0, min(1.0, spec.x0)) * w))
    x1 = int(round(max(0.0, min(1.0, spec.x1)) * w))
    y0 = int(round(max(0.0, min(1.0, spec.y0)) * h))
    y1 = int(round(max(0.0, min(1.0, spec.y1)) * h))
    arr[y0:y1, x0:x1, :] = 128
    return Image.fromarray(arr)


def _gray_image_like(img: Image.Image) -> Image.Image:
    return Image.new("RGB", img.size, (128, 128, 128))


def _noise_image_like(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = rng.integers(0, 256, (img.height, img.width, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def _zeros_pose_delta(n: int) -> torch.Tensor:
    return torch.zeros((1, n, 4), dtype=torch.float32)


def _zero_frame_gaps(n: int) -> torch.Tensor:
    if n <= 1:
        return torch.zeros((1, n), dtype=torch.long)
    gaps = np.arange(n, dtype=np.int64) - (n - 1)
    return torch.from_numpy(gaps).long().unsqueeze(0)


def _variant_temporal_meta(sample: dict[str, Any], num_images: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    base_pose = sample.get("visual_memory_pose_delta")
    base_gaps = sample.get("visual_memory_frame_gaps")
    if isinstance(base_pose, torch.Tensor) and base_pose.shape[1] == num_images:
        pose = base_pose
    else:
        pose = _zeros_pose_delta(num_images)
    if isinstance(base_gaps, torch.Tensor) and base_gaps.shape[1] == num_images:
        gaps = base_gaps
    else:
        gaps = _zero_frame_gaps(num_images)
    return pose, gaps


def _predict_variant(
    *,
    sample: dict[str, Any],
    images: list[Image.Image],
    model,
    flow_model,
    normalizer: MetadataNormalizer,
    processor,
    prompt_path: Path,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> torch.Tensor:
    pose_delta, frame_gaps = _variant_temporal_meta(sample, len(images))
    return _predict_denorm(
        model=model,
        flow_model=flow_model,
        normalizer=normalizer,
        processor=processor,
        pil_images=images,
        instruction=sample["instruction"],
        past_actions=sample["past_actions"],
        state=sample["state"],
        prompt_path=str(prompt_path),
        device=args.device,
        dtype=dtype,
        visual_memory_pose_delta=pose_delta,
        visual_memory_frame_gaps=frame_gaps,
        num_inference_steps=args.num_inference_steps,
        seed=sample["seed"],
    )


def _first_action_metrics(pred: torch.Tensor, baseline: torch.Tensor) -> dict[str, float]:
    p = pred[0, 0, :4].detach().float().cpu().numpy()
    b = baseline[0, 0, :4].detach().float().cpu().numpy()
    diff = p - b
    return {
        "first_action_l2": float(np.linalg.norm(diff)),
        "first_xy_l2": float(np.linalg.norm(diff[:2])),
        "first_dyaw_delta_deg": float(diff[3]),
        "first_abs_dyaw_delta_deg": float(abs(diff[3])),
    }


def _build_variants(
    *,
    sample: dict[str, Any],
    swap_sample: dict[str, Any],
    regions: list[RegionSpec],
    rng: np.random.Generator,
) -> dict[str, list[Image.Image]]:
    images = sample["pil_images"]
    current = images[-1]
    variants: dict[str, list[Image.Image]] = {}
    for spec in regions:
        patched = list(images)
        patched[-1] = _patch_region(current, spec)
        variants[spec.name] = patched

    patched = list(images)
    patched[-1] = _gray_image_like(current)
    variants["current_gray"] = patched

    patched = list(images)
    patched[-1] = _noise_image_like(current, rng)
    variants["current_noise"] = patched

    if len(images) > 1:
        patched = list(images)
        patched[-1] = images[0]
        variants["current_from_early_history"] = patched

        variants["history_reverse_keep_current"] = list(reversed(images[:-1])) + [current]

        order = list(range(len(images) - 1))
        rng.shuffle(order)
        variants["history_shuffle_keep_current"] = [images[i] for i in order] + [current]

        variants["history_gray_keep_current"] = [_gray_image_like(img) for img in images[:-1]] + [current]

    if swap_sample is not sample and swap_sample.get("pil_images"):
        patched = list(images)
        patched[-1] = swap_sample["pil_images"][-1].copy().resize(current.size)
        variants["current_from_wrong_sample"] = patched

    variants["current_only_single_frame"] = [current]
    return variants


def _choose_swap(samples: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if len(samples) <= 1:
        return samples[index]
    this = samples[index]
    this_ep = str(this.get("episode_id", ""))
    for offset in range(1, len(samples)):
        cand = samples[(index + offset) % len(samples)]
        if str(cand.get("episode_id", "")) != this_ep:
            return cand
    return samples[(index + 1) % len(samples)]


def _plot_record(record: dict[str, Any], out_path: Path) -> None:
    current = Image.open(record["current_image_path"]).convert("RGB") if record.get("current_image_path") else None
    variants = record["variants"]
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25])

    ax_img = fig.add_subplot(gs[0, 0])
    if current is not None:
        ax_img.imshow(current)
    ax_img.set_title("current frame")
    ax_img.axis("off")

    ax_sem = fig.add_subplot(gs[0, 1])
    if current is not None:
        ax_sem.imshow(current)
        for region in record.get("semantic_regions", []):
            w, h = current.size
            x0 = region["x0"] * w
            y0 = region["y0"] * h
            x1 = region["x1"] * w
            y1 = region["y1"] * h
            ax_sem.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=1.5))
            ax_sem.text(x0, y0, region["name"].replace("semantic_proxy_", ""), color="yellow", fontsize=7)
    ax_sem.set_title("semantic-proxy regions")
    ax_sem.axis("off")

    ax_bar = fig.add_subplot(gs[0, 2])
    names = list(variants.keys())
    vals = [float(variants[n]["first_action_l2"]) for n in names]
    ax_bar.barh(names, vals, color="#4C78A8")
    ax_bar.set_title("first-action delta vs baseline")
    ax_bar.set_xlabel("L2")
    ax_bar.tick_params(axis="y", labelsize=7)

    ax_traj = fig.add_subplot(gs[1, :])
    base = np.asarray(record["baseline_action"], dtype=np.float32)
    ax_traj.plot(_to_abs_traj(torch.tensor(base).unsqueeze(0))[:, 0], _to_abs_traj(torch.tensor(base).unsqueeze(0))[:, 1], color="black", lw=2, label="baseline")
    for name in names:
        if name.startswith("semantic_proxy") or name in {
            "current_gray",
            "current_from_wrong_sample",
            "history_shuffle_keep_current",
            "current_only_single_frame",
        }:
            action = torch.tensor(variants[name]["action"], dtype=torch.float32).unsqueeze(0)
            traj = _to_abs_traj(action)
            ax_traj.plot(traj[:, 0], traj[:, 1], label=name)
    ax_traj.scatter([0], [0], c="green", marker="^", label="start")
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.legend(fontsize=8, loc="best")
    ax_traj.set_title("selected predicted trajectories")

    fig.suptitle(f"{record['sample_id']} | {record['instruction'][:140]}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"samples": len(records), "variants": {}, "groups": {}}
    if not records:
        return summary
    names = sorted({name for record in records for name in record["variants"]})
    for name in names:
        rows = [r["variants"][name] for r in records if name in r["variants"]]
        summary["variants"][name] = {
            "first_action_l2_mean": float(np.mean([float(x["first_action_l2"]) for x in rows])),
            "first_action_l2_max": float(np.max([float(x["first_action_l2"]) for x in rows])),
            "endpoint_delta_m_mean": float(np.mean([float(x["endpoint_delta_m"]) for x in rows])),
            "mean_abs_dyaw_delta_deg": float(np.mean([float(x["mean_abs_dyaw_delta_deg"]) for x in rows])),
        }
    groups = {
        "semantic_occlusion": [n for n in names if n.startswith("semantic_")],
        "current_frame_replacement": [n for n in names if n.startswith("current_") and n != "current_only_single_frame"],
        "history_order_or_removal": [n for n in names if n.startswith("history_")],
        "current_only": [n for n in names if n == "current_only_single_frame"],
    }
    for group, group_names in groups.items():
        vals = []
        endpoints = []
        for name in group_names:
            v = summary["variants"].get(name)
            if v:
                vals.append(float(v["first_action_l2_mean"]))
                endpoints.append(float(v["endpoint_delta_m_mean"]))
        summary["groups"][group] = {
            "variants": group_names,
            "first_action_l2_mean_over_variants": float(np.mean(vals)) if vals else None,
            "endpoint_delta_m_mean_over_variants": float(np.mean(endpoints)) if endpoints else None,
        }
    return summary


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    indices: list[int] = []
    if args.source == "dataset":
        if args.sample_ids:
            indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
        else:
            indices = list(range(min(args.max_samples, len(vla_dataset))))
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
            sample_id = indices[i]
            action_input = _move_action_input(batch, args.device)
            understander_images = batch.get("understander_images")
            pil_images = []
            if understander_images is not None:
                for f_idx in range(understander_images.shape[1]):
                    pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
            if not pil_images:
                continue
            gt_actions = action_input.get("action")
            raw_samples.append(
                {
                    "sample_id": sample_id,
                    "source_kind": "dataset",
                    "instruction": batch.get("instruction", [""])[0],
                    "pil_images": pil_images,
                    "past_actions": action_input.get("past_actions"),
                    "state": _state_from_action_input(flow_model, action_input, args.device, dtype),
                    "gt_action": normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None,
                    "visual_memory_pose_delta": batch.get("visual_memory_pose_delta"),
                    "visual_memory_frame_gaps": batch.get("visual_memory_frame_gaps"),
                    "seed": args.seed + i,
                }
            )

    replay_samples: list[dict[str, Any]] = []
    if args.source == "closed_loop":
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
    samples = raw_samples if args.source == "dataset" else replay_samples
    if not samples:
        raise RuntimeError(f"No samples selected for source={args.source}")

    manual_regions = _load_region_json(args.semantic_region_json)
    records: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        print(f"[sample {i + 1}/{len(samples)}] {sample['sample_id']}")
        rng = np.random.default_rng(args.seed + i)
        regions = manual_regions.get(str(sample["sample_id"])) or _auto_regions()
        swap = _choose_swap(samples, i)
        baseline = _predict_variant(
            sample=sample,
            images=sample["pil_images"],
            model=model,
            flow_model=flow_model,
            normalizer=normalizer,
            processor=processor,
            prompt_path=prompt_path,
            args=args,
            dtype=dtype,
        )
        gt_eval = sample.get("gt_action")
        baseline_metrics = _trajectory_metrics(baseline, gt_eval, sample["instruction"], 0)
        variants = _build_variants(sample=sample, swap_sample=swap, regions=regions, rng=rng)

        record_variants: dict[str, Any] = {}
        for name, images in variants.items():
            pred = _predict_variant(
                sample=sample,
                images=images,
                model=model,
                flow_model=flow_model,
                normalizer=normalizer,
                processor=processor,
                prompt_path=prompt_path,
                args=args,
                dtype=dtype,
            )
            metrics = _trajectory_metrics(pred, gt_eval, sample["instruction"], 0)
            metrics.update(_delta_metrics(pred, baseline))
            metrics.update(_first_action_metrics(pred, baseline))
            record_variants[name] = {
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None},
                "action": pred[0].detach().float().cpu().tolist(),
            }
            print(
                f"  {name}: firstL2={record_variants[name]['first_action_l2']:.4f} "
                f"endpoint={record_variants[name]['endpoint_delta_m']:.4f}"
            )

        current_preview = out_dir / f"{_safe_stem(sample['sample_id'])}_current.png"
        sample["pil_images"][-1].save(current_preview)
        record = {
            "sample_id": _sample_id_json_value(sample["sample_id"]),
            "source_kind": sample.get("source_kind", "dataset"),
            "episode_id": sample.get("episode_id"),
            "step_id": sample.get("step_id"),
            "instruction": sample["instruction"],
            "current_image_path": str(current_preview),
            "semantic_regions": [region.__dict__ for region in regions],
            "baseline_metrics": baseline_metrics,
            "baseline_action": baseline[0].detach().float().cpu().tolist(),
            "variants": record_variants,
        }
        records.append(record)
        _plot_record(record, out_dir / f"{_safe_stem(sample['sample_id'])}_visual_interventions.png")

    summary = _summarize(records)
    payload = {
        "checkpoint": args.checkpoint,
        "source": args.source,
        "closed_loop_dir": args.closed_loop_dir,
        "closed_loop_replay_steps": args.closed_loop_replay_steps,
        "dataset_config": args.dataset_config,
        "prompt_path": str(prompt_path),
        "summary": summary,
        "records": records,
    }
    (out_dir / "enactive_visual_interventions_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    lines = [
        "Enactive Visual Interventions Report",
        f"checkpoint: {args.checkpoint}",
        f"samples: {len(records)}",
        f"output_dir: {out_dir}",
        "",
        json.dumps(summary, indent=2, ensure_ascii=False),
        "",
        "Notes:",
        "- semantic_* boxes are geometric proxy regions unless --semantic_region_json was provided.",
        "- current_only_single_frame changes the number of understander frames to one and resets video-memory frame gaps.",
        "- history_shuffle_keep_current keeps the current frame fixed and shuffles only history frames.",
    ]
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"[save] {out_dir / 'enactive_visual_interventions_summary.json'}")
    print(f"[save] {out_dir / 'report.txt'}")


if __name__ == "__main__":
    main()
