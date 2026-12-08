#!/usr/bin/env python3
"""Summarize InternVLA-N1 visual perturbation transfer into pixel/trajectory/actions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TEXT_VARIANTS = {
    "wrong_instruction",
    "empty_instruction",
    "generic_instruction",
    "opposite_instruction",
}
VISUAL_VARIANTS = {
    "image_shuffle",
    "gray_image",
    "noise_image",
    "current_gray",
    "current_noise",
    "current_from_early_history",
}
TEMPORAL_VARIANTS = {
    "history_shuffle_keep_current",
    "history_reverse_keep_current",
    "history_gray_keep_current",
    "current_only_single_frame",
}
SEMANTIC_VARIANTS = {
    "semantic_proxy_center_doorway",
    "semantic_proxy_left_exit",
    "semantic_proxy_right_exit",
    "semantic_proxy_far_center",
    "semantic_proxy_floor_path",
}


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", payload)
    if not isinstance(records, list):
        raise ValueError(f"missing records list in {path}")
    return records


def _collect(records: list[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for record in records:
        metrics = record.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for variant, values in metrics.items():
            if not isinstance(values, dict):
                continue
            bucket = out.setdefault(
                str(variant),
                {
                    "pixel_delta_px": [],
                    "traj_endpoint_delta_m": [],
                    "action_edit_distance": [],
                    "latent_l2": [],
                    "latent_cos_delta": [],
                    "max_pixel_delta_px": [],
                    "max_traj_endpoint_delta_m": [],
                    "max_action_edit_distance": [],
                },
            )
            for key in bucket:
                value = values.get(key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    bucket[key].append(float(value))
    return out


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _variant_summary(values: dict[str, list[float]]) -> dict[str, float | None]:
    return {key: _mean(vals) for key, vals in values.items()}


def _group_score(variants: dict[str, dict[str, float | None]], names: set[str]) -> dict[str, float | None]:
    keys = [
        "pixel_delta_px",
        "traj_endpoint_delta_m",
        "action_edit_distance",
        "latent_l2",
        "latent_cos_delta",
        "max_pixel_delta_px",
        "max_traj_endpoint_delta_m",
        "max_action_edit_distance",
    ]
    out: dict[str, float | None] = {}
    for key in keys:
        vals = [float(variants[name][key]) for name in names if name in variants and variants[name][key] is not None]
        out[key] = _mean(vals)
    return out


def summarize(paths: list[Path]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(_load_records(path))
    raw = _collect(records)
    variants = {name: _variant_summary(values) for name, values in sorted(raw.items())}
    groups = {
        "text": _group_score(variants, TEXT_VARIANTS),
        "visual_global_or_current": _group_score(variants, VISUAL_VARIANTS),
        "temporal_history": _group_score(variants, TEMPORAL_VARIANTS),
        "semantic_proxy": _group_score(variants, SEMANTIC_VARIANTS),
        "occlusion_grid": _group_score(variants, {"occlusion"}),
    }
    visual_score = max(
        float(groups["visual_global_or_current"].get("traj_endpoint_delta_m") or 0.0),
        float(groups["visual_global_or_current"].get("action_edit_distance") or 0.0),
        float(groups["semantic_proxy"].get("traj_endpoint_delta_m") or 0.0),
        float(groups["semantic_proxy"].get("action_edit_distance") or 0.0),
        float(groups["occlusion_grid"].get("max_traj_endpoint_delta_m") or 0.0),
        float(groups["occlusion_grid"].get("max_action_edit_distance") or 0.0),
    )
    text_score = max(
        float(groups["text"].get("traj_endpoint_delta_m") or 0.0),
        float(groups["text"].get("action_edit_distance") or 0.0),
    )
    return {
        "input_files": [str(p) for p in paths],
        "num_records": len(records),
        "variants": variants,
        "groups": groups,
        "diagnosis": {
            "basis": "traj_endpoint_delta_m and action_edit_distance, with occlusion max metrics when present",
            "visual_transfer_score": visual_score,
            "text_transfer_score": text_score,
            "text_over_visual_ratio": text_score / max(visual_score, 1e-9),
            "interpretation": (
                "visual_path_stronger"
                if visual_score > text_score * 1.5
                else "text_path_stronger"
                if text_score > visual_score * 1.5
                else "visual_text_comparable_or_weak"
            ),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="InternVLA-N1 *_summary.json files.")
    p.add_argument("--output", required=True, help="Output transfer summary JSON path.")
    args = p.parse_args()

    summary = summarize([Path(x) for x in args.inputs])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
