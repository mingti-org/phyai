#!/usr/bin/env python3
"""Run fixed-noise visual/text counterfactuals on selected UE snapshots.

This is an offline diagnostic.  It reuses the exact snapshot replay runtime,
never contacts a simulator, and never adds or removes prompt image slots.  Each
variant changes one existing input factor while state, action history, pose,
checkpoint, and the saved initial Gaussian noise remain fixed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter

from tools.model_interpretability.enactive_replay_snapshot_attention import (
    SnapshotAttentionRuntime,
    _history_states,
    _parse_literal,
    _parse_table,
    _snapshot_step,
)


LOGGER = logging.getLogger("snapshot_counterfactuals")

VARIANT_NAMES = (
    "baseline",
    "native_front_full_blur_control",
    "fused_front_full_blur",
    "fused_front_lower_blur",
    "fused_front_left_lower_blur",
    "fused_front_right_lower_blur",
    "fused_front_last_lower_blur",
    "fused_front_history9_lower_blur",
    "left_lower_blur",
    "right_lower_blur",
    "fused_left_pair_lower_blur",
    "fused_right_pair_lower_blur",
    "swap_left_right_views",
    "rear_lower_blur",
    "instruction_swap_left_right",
)


@dataclass(frozen=True)
class VariantInputs:
    instruction_override: str | None = None
    current_view_transform: Any = None
    history_transform: Any = None
    intervention_applied: bool = True


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _blur_region(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    result = image.copy()
    crop = image.crop(box)
    radius = max(4.0, min(crop.size) / 12.0)
    result.paste(crop.filter(ImageFilter.GaussianBlur(radius=radius)), box)
    return result


def _region_box(image: Image.Image, region: str) -> tuple[int, int, int, int]:
    width, height = image.size
    if region == "full":
        return (0, 0, width, height)
    if region == "lower":
        return (0, height // 2, width, height)
    if region == "left_lower":
        return (0, height // 2, width // 2, height)
    if region == "right_lower":
        return (width - width // 2, height // 2, width, height)
    raise ValueError(f"unknown image region: {region}")


def _blur_current_regions(
    regions: dict[str, str],
):
    def transform(names: tuple[str, ...], images: list[Image.Image]) -> list[Image.Image]:
        if set(regions) - set(names):
            raise ValueError(f"snapshot lacks required current views: {sorted(set(regions) - set(names))}")
        output = []
        for name, image in zip(names, images, strict=True):
            region = regions.get(name)
            output.append(_blur_region(image, _region_box(image, region)) if region else image.copy())
        return output

    return transform


def _swap_side_views(names: tuple[str, ...], images: list[Image.Image]) -> list[Image.Image]:
    by_name = {name: image for name, image in zip(names, images, strict=True)}
    if "left" not in by_name or "right" not in by_name:
        raise ValueError("snapshot lacks left/right current views")
    by_name["left"], by_name["right"] = by_name["right"], by_name["left"]
    return [by_name[name].copy() for name in names]


def _blur_history_region(region: str, frame_scope: str = "all"):
    def transform(images: list[Image.Image]) -> list[Image.Image]:
        output = []
        for index, image in enumerate(images):
            selected = (
                frame_scope == "all"
                or (frame_scope == "last" and index == len(images) - 1)
                or (frame_scope == "history9" and index < len(images) - 1)
            )
            output.append(_blur_region(image, _region_box(image, region)) if selected else image.copy())
        return output

    return transform


def swap_left_right_words(text: str) -> str:
    placeholders = {"left": "__ENACTIVE_LEFT__", "right": "__ENACTIVE_RIGHT__"}

    def replace(match: re.Match[str]) -> str:
        return placeholders[match.group(0).lower()]

    swapped = re.sub(r"\b(left|right)\b", replace, text, flags=re.IGNORECASE)
    return swapped.replace(placeholders["left"], "right").replace(placeholders["right"], "left")


def variant_inputs(name: str, instruction: str) -> VariantInputs:
    if name == "baseline":
        return VariantInputs(intervention_applied=False)
    region_variants = {
        "native_front_full_blur_control": {"front": "full"},
        "left_lower_blur": {"left": "lower"},
        "right_lower_blur": {"right": "lower"},
        "rear_lower_blur": {"rear": "lower"},
    }
    if name in region_variants:
        return VariantInputs(current_view_transform=_blur_current_regions(region_variants[name]))
    if name == "swap_left_right_views":
        return VariantInputs(current_view_transform=_swap_side_views)
    fused_regions = {
        "fused_front_full_blur": ("full", "all"),
        "fused_front_lower_blur": ("lower", "all"),
        "fused_front_left_lower_blur": ("left_lower", "all"),
        "fused_front_right_lower_blur": ("right_lower", "all"),
        "fused_front_last_lower_blur": ("lower", "last"),
        "fused_front_history9_lower_blur": ("lower", "history9"),
    }
    if name in fused_regions:
        region, frame_scope = fused_regions[name]
        return VariantInputs(history_transform=_blur_history_region(region, frame_scope))
    if name == "fused_left_pair_lower_blur":
        return VariantInputs(
            current_view_transform=_blur_current_regions({"left": "lower"}),
            history_transform=_blur_history_region("left_lower"),
        )
    if name == "fused_right_pair_lower_blur":
        return VariantInputs(
            current_view_transform=_blur_current_regions({"right": "lower"}),
            history_transform=_blur_history_region("right_lower"),
        )
    if name == "instruction_swap_left_right":
        swapped = swap_left_right_words(instruction)
        return VariantInputs(
            instruction_override=swapped,
            intervention_applied=swapped != instruction,
        )
    raise ValueError(f"unknown counterfactual variant: {name}")


def _direction(value: float) -> str:
    if value > 0.0:
        return "left"
    if value < 0.0:
        return "right"
    return "center"


def _trajectory_metrics(trajectory: np.ndarray, horizon: int) -> dict[str, Any]:
    usable = np.asarray(trajectory[:horizon, :4], dtype=np.float64)
    if usable.ndim != 2 or usable.shape[0] == 0:
        raise ValueError(f"trajectory does not contain h{horizon}: {trajectory.shape}")
    endpoint = usable[-1]
    points = np.vstack((np.zeros((1, 2), dtype=np.float64), usable[:, :2]))
    return {
        "horizon": horizon,
        "endpoint_x_m": float(endpoint[0]),
        "endpoint_y_m": float(endpoint[1]),
        "endpoint_z_m": float(endpoint[2]),
        "endpoint_yaw_deg": float(endpoint[3]),
        "endpoint_distance_m": float(np.linalg.norm(endpoint[:2])),
        "path_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        "lateral_direction": _direction(float(endpoint[1])),
    }


def _action_record(action_plan: Any, stop_threshold_m: float | None) -> dict[str, Any]:
    trajectory = np.asarray(action_plan.full_trajectory, dtype=np.float64)
    h8 = _trajectory_metrics(trajectory, 8)
    h16 = _trajectory_metrics(trajectory, 16)
    proposed_stop = bool(
        stop_threshold_m is not None and h16["endpoint_distance_m"] <= float(stop_threshold_m)
    )
    return {
        "h8": h8,
        "h16": h16,
        "proposed_stop": proposed_stop,
        "stop_endpoint_threshold_m": stop_threshold_m,
        "full_trajectory": trajectory[:, :4].tolist(),
    }


def _with_baseline_deltas(record: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    result = dict(record)
    for horizon in ("h8", "h16"):
        current = record["action"][horizon]
        original = baseline["action"][horizon]
        result[f"delta_{horizon}_x_m"] = float(current["endpoint_x_m"] - original["endpoint_x_m"])
        result[f"delta_{horizon}_y_m"] = float(current["endpoint_y_m"] - original["endpoint_y_m"])
        result[f"delta_{horizon}_yaw_deg"] = float(
            current["endpoint_yaw_deg"] - original["endpoint_yaw_deg"]
        )
        result[f"delta_{horizon}_endpoint_l2_m"] = float(
            np.linalg.norm(
                np.asarray([current["endpoint_x_m"], current["endpoint_y_m"]])
                - np.asarray([original["endpoint_x_m"], original["endpoint_y_m"]])
            )
        )
        result[f"{horizon}_lateral_sign_flip"] = (
            current["lateral_direction"] != original["lateral_direction"]
        )
    result["proposed_stop_flip"] = record["action"]["proposed_stop"] != baseline["action"]["proposed_stop"]
    oracle = str(record.get("oracle_direction") or "")
    if oracle in {"left", "right"}:
        baseline_same = baseline["action"]["h8"]["lateral_direction"] == oracle
        variant_same = record["action"]["h8"]["lateral_direction"] == oracle
        result["h8_oracle_alignment_change"] = int(variant_same) - int(baseline_same)
    else:
        result["h8_oracle_alignment_change"] = None
    return result


def _stats(values: list[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(finite),
        "mean": mean(finite),
        "median": median(finite),
        "min": min(finite),
        "max": max(finite),
    }


def summarize(records: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for variant in variants:
        rows = [row for row in records if row["variant"] == variant]
        applied = [row for row in rows if row["intervention_applied"] or variant == "baseline"]
        summary[variant] = {
            "records": len(rows),
            "applied_records": len(applied),
            "h8_endpoint_l2_delta_m": _stats(
                [float(row["delta_h8_endpoint_l2_m"]) for row in applied]
            ),
            "h16_endpoint_l2_delta_m": _stats(
                [float(row["delta_h16_endpoint_l2_m"]) for row in applied]
            ),
            "h8_abs_lateral_delta_m": _stats([abs(float(row["delta_h8_y_m"])) for row in applied]),
            "h16_abs_lateral_delta_m": _stats([abs(float(row["delta_h16_y_m"])) for row in applied]),
            "h8_lateral_sign_flips": sum(bool(row["h8_lateral_sign_flip"]) for row in applied),
            "h16_lateral_sign_flips": sum(bool(row["h16_lateral_sign_flip"]) for row in applied),
            "proposed_stop_flips": sum(bool(row["proposed_stop_flip"]) for row in applied),
            "h8_oracle_alignment_improved": sum(
                row.get("h8_oracle_alignment_change") == 1 for row in applied
            ),
            "h8_oracle_alignment_worsened": sum(
                row.get("h8_oracle_alignment_change") == -1 for row in applied
            ),
        }
    return summary


def _load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _selected_variants(raw: str) -> tuple[str, ...]:
    requested = tuple(value.strip() for value in raw.split(",") if value.strip())
    variants = requested or VARIANT_NAMES
    unknown = sorted(set(variants) - set(VARIANT_NAMES))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}; valid={list(VARIANT_NAMES)}")
    if "baseline" not in variants:
        variants = ("baseline", *variants)
    return variants


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve(strict=True)
    snapshot_root = args.snapshot_root.resolve(strict=True)
    manifest = _read_json(args.manifest.resolve(strict=True))
    selected_steps = list(manifest.get("steps") or [])
    if args.max_steps > 0:
        selected_steps = selected_steps[: args.max_steps]
    if not selected_steps:
        raise ValueError("counterfactual manifest contains no selected steps")
    variants = _selected_variants(args.variants)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    records = _load_existing(records_path)
    completed = {(str(row["episode_id"]), int(row["step_id"]), str(row["variant"])) for row in records}
    runtime = SnapshotAttentionRuntime(checkpoint, args.device)
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)

    for selection_index, selected in enumerate(selected_steps):
        episode_id = str(selected["episode_id"])
        step_id = int(selected["step_id"])
        relative = Path(str(selected["source_snapshot_relative"]))
        snapshot_path = (snapshot_root / relative).resolve(strict=True)
        if snapshot_root not in snapshot_path.parents:
            raise ValueError(f"snapshot escaped root: {relative}")
        if _snapshot_step(snapshot_path) != step_id:
            raise ValueError(f"manifest step mismatch for {snapshot_path}")
        episode_dir = snapshot_path.parent
        payload_path = episode_dir / "enactive_prompts" / f"step_{step_id:05d}" / "enactive_prompt_payload.json"
        payload = _read_json(payload_path)
        if str(payload.get("episode_id")) != episode_id:
            raise ValueError(f"manifest episode mismatch for {snapshot_path}")
        snapshots = sorted(episode_dir.glob("infer_*.txt"), key=_snapshot_step)
        snapshot_index = snapshots.index(snapshot_path)
        history_states = _history_states(snapshots)[: snapshot_index + 1]
        text = snapshot_path.read_text(encoding="utf-8", errors="replace")
        stop_threshold = _parse_literal(text, "stop_endpoint_threshold_m", None)
        stop_threshold = float(stop_threshold) if stop_threshold is not None else None
        baseline_key = (episode_id, step_id, "baseline")
        baseline = next(
            (row for row in records if (row["episode_id"], int(row["step_id"]), row["variant"]) == baseline_key),
            None,
        )

        for variant in variants:
            key = (episode_id, step_id, variant)
            if key in completed:
                continue
            settings = variant_inputs(variant, str(payload["instruction"]))
            prepared = runtime._prepare_inputs(
                snapshot_path,
                text,
                payload,
                history_states,
                instruction_override=settings.instruction_override,
                current_view_transform=settings.current_view_transform,
                history_transform=settings.history_transform,
            )
            result, action_plan = runtime.infer_prepared(prepared, return_intermediates=False)
            record = {
                "selection_index": selection_index,
                "category": selected.get("category"),
                "reason": selected.get("reason"),
                "episode_id": episode_id,
                "step_id": step_id,
                "variant": variant,
                "intervention_applied": settings.intervention_applied,
                "oracle_direction": selected.get("oracle_direction"),
                "original_h8_direction": selected.get("h8_direction"),
                "reference_deviation_m": selected.get("reference_deviation_m"),
                "goal_distance_m": selected.get("goal_distance_m"),
                "noise_sha256_match": prepared["noise_hash"] == prepared["expected_noise_hash"],
                "action": _action_record(action_plan, stop_threshold),
            }
            if variant == "baseline":
                saved_prompt = (
                    episode_dir
                    / "enactive_prompts"
                    / f"step_{step_id:05d}"
                    / "enactive_formatted_prompt.txt"
                ).read_text(encoding="utf-8")
                recorded = torch.tensor(_parse_table(text, "action_pred_normalized"), dtype=torch.float32)
                replayed = result["action_pred"][0, :, : runtime.action_dim].detach().float().cpu()
                record["prompt_exact_match"] = prepared["formatted_prompt"] == saved_prompt
                record["action_max_abs_error"] = float((recorded - replayed).abs().max().item())
                record["exact_replay"] = bool(
                    record["prompt_exact_match"]
                    and record["noise_sha256_match"]
                    and record["action_max_abs_error"] <= float(args.tolerance)
                )
                if not record["exact_replay"]:
                    raise RuntimeError(f"baseline exact replay failed: {record}")
                baseline = record
            if baseline is None:
                raise RuntimeError(f"baseline must run before variant {variant}")
            record = _with_baseline_deltas(record, baseline)
            _append_jsonl(records_path, record)
            records.append(record)
            completed.add(key)
            if variant == "baseline":
                baseline = record
            LOGGER.info(
                "step %d/%d %s:%d variant=%s h8_dy=%+.4f h16_dy=%+.4f",
                selection_index + 1,
                len(selected_steps),
                episode_id,
                step_id,
                variant,
                record["delta_h8_y_m"],
                record["delta_h16_y_m"],
            )
            del prepared, result, action_plan

    expected = len(selected_steps) * len(variants)
    selected_keys = {(str(row["episode_id"]), int(row["step_id"])) for row in selected_steps}
    relevant_records = [
        row
        for row in records
        if (str(row["episode_id"]), int(row["step_id"])) in selected_keys and row["variant"] in variants
    ]
    if len(relevant_records) != expected:
        raise RuntimeError(f"counterfactual coverage mismatch: records={len(relevant_records)} expected={expected}")
    peak_memory_gib = None
    if runtime.device.type == "cuda":
        peak_memory_gib = float(torch.cuda.max_memory_allocated(runtime.device) / (1024**3))
    summary = {
        "schema": "enactive_snapshot_counterfactuals",
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "snapshot_root": str(snapshot_root),
        "manifest": str(args.manifest.resolve()),
        "device": str(runtime.device),
        "selected_steps": len(selected_steps),
        "variants": list(variants),
        "records": len(relevant_records),
        "baseline_exact_replays": sum(
            row["variant"] == "baseline" and bool(row.get("exact_replay")) for row in relevant_records
        ),
        "peak_torch_memory_allocated_gib": peak_memory_gib,
        "variant_summary": summarize(relevant_records, variants),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variants", default="")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(parse_args())
    LOGGER.info(
        "completed counterfactuals: steps=%d variants=%d records=%d peak_torch_gib=%s",
        summary["selected_steps"],
        len(summary["variants"]),
        summary["records"],
        summary["peak_torch_memory_allocated_gib"],
    )


if __name__ == "__main__":
    main()
