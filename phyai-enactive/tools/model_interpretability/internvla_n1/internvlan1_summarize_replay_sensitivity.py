#!/usr/bin/env python3
"""Summarize InternVLA-N1 closed-loop snapshot perturbation JSON outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", payload)
    if not isinstance(records, list):
        raise ValueError(f"missing records list in {path}")
    return records


def _mean(values: list[float]) -> float | None:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(finite)) if finite else None


def summarize(paths: list[Path]) -> dict[str, Any]:
    variant_values: dict[str, dict[str, list[float]]] = {}
    total_samples = 0
    for path in paths:
        records = _load_records(path)
        total_samples += len(records)
        for record in records:
            for variant, metrics in record.get("metrics", {}).items():
                if variant == "baseline" or not isinstance(metrics, dict):
                    continue
                bucket = variant_values.setdefault(
                    variant,
                    {
                        "pixel_delta_px": [],
                        "traj_endpoint_delta_m": [],
                        "action_edit_distance": [],
                        "latent_cos_delta": [],
                    },
                )
                for key in bucket:
                    value = metrics.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        bucket[key].append(float(value))
    variants = {
        variant: {
            key: _mean(values)
            for key, values in metrics.items()
        }
        for variant, metrics in sorted(variant_values.items())
    }
    return {
        "input_files": [str(p) for p in paths],
        "num_record_rows": total_samples,
        "variants": variants,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="InternVLA-N1 *_summary.json files.")
    p.add_argument("--output", required=True, help="Output summary JSON path.")
    args = p.parse_args()

    summary = summarize([Path(x) for x in args.inputs])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
