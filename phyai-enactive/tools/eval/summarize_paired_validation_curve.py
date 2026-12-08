#!/usr/bin/env python3
"""Summarize paired closed-loop validation metrics across checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(summary: dict[str, Any], threshold: str, key: str) -> float | None:
    metrics = summary.get("metrics_by_threshold") or {}
    row = metrics.get(threshold) or {}
    value = row[key] if key in row else row[key.lower()]
    return float(value) if value is not None else None


def _summary_path(path: Path) -> Path:
    if path.is_dir():
        candidate = path / "metrics_summary.json"
        if candidate.exists():
            return candidate
        candidate = path / "summary.json"
        if candidate.exists():
            return candidate
    return path


def _read_label_path(text: str) -> tuple[str, Path]:
    if "=" in text:
        label, path = text.split("=", 1)
        return label.strip(), Path(path.strip())
    path = Path(text)
    return path.parent.name or path.stem, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "runs",
        nargs="+",
        help="LABEL=path/to/metrics_summary.json or LABEL=validation_dir",
    )
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    baseline: dict[str, Any] | None = None
    for spec in args.runs:
        label, path = _read_label_path(spec)
        summary = _load_summary(_summary_path(path))
        record = {
            "label": label,
            "path": str(path),
            "episodes": int(summary.get("completed_total", summary.get("episodes", summary.get("length", 0)))),
            "missing": len(summary.get("missing_episode_ids", [])),
            "duplicates": len(summary.get("duplicate_episode_ids", [])),
            "sr_1m": _metric(summary, "1m", "SR"),
            "spl_1m": _metric(summary, "1m", "SPL"),
            "os_1m": _metric(summary, "1m", "OS"),
            "ne_1m": _metric(summary, "1m", "NE"),
            "sr_3m": _metric(summary, "3m", "SR"),
            "spl_3m": _metric(summary, "3m", "SPL"),
            "os_3m": _metric(summary, "3m", "OS"),
            "ne_3m": _metric(summary, "3m", "NE"),
            "avg_steps": float(summary.get("avg_steps", 0.0)),
            "stopped_frac": float(summary.get("stopped_frac", 0.0)),
            "max_steps_frac": float(summary.get("max_steps_frac", 0.0)),
        }
        if baseline is None:
            baseline = dict(record)
        for key in ("sr_1m", "spl_1m", "os_1m", "ne_1m", "sr_3m", "spl_3m", "os_3m", "ne_3m"):
            record[f"delta_{key}"] = (
                float(record[key]) - float(baseline[key])
                if record[key] is not None and baseline[key] is not None
                else None
            )
        records.append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "paired_validation_curve.csv"
    json_path = args.out_dir / "paired_validation_curve.json"
    md_path = args.out_dir / "paired_validation_curve.md"
    fieldnames = list(records[0].keys()) if records else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Paired Validation Curve",
        "",
        "| label | episodes | SR@1m | dSR@1m | SPL@1m | OS@1m | NE | SR@3m | dSR@3m | max-step |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        cells = [str(row["label"]), str(row["episodes"])]
        for key, spec in (
            ("sr_1m", ".4f"), ("delta_sr_1m", "+.4f"),
            ("spl_1m", ".4f"), ("os_1m", ".4f"), ("ne_1m", ".3f"),
            ("sr_3m", ".4f"), ("delta_sr_3m", "+.4f"), ("max_steps_frac", ".4f"),
        ):
            cells.append("N/A" if row[key] is None else format(row[key], spec))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path)


if __name__ == "__main__":
    main()
