#!/usr/bin/env python3
"""Consolidate sharded closed-loop Habitat evaluation outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

from enactive.evaluation.online.habitat_results import (
    habitat_terminal_status,
    merge_habitat_results,
    metrics_at_threshold,
    read_result_rows,
)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _threshold_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Return the legacy uppercase view of the canonical Habitat metrics.

    The old 8-shard CLI is still consumed by a few offline reports, so its
    field names remain stable. The result-row contract and metric calculation
    are owned by ``enactive.evaluation.online.habitat_results``.
    """
    metrics = metrics_at_threshold(rows, threshold)
    return {key.upper() if key in {"sr", "spl", "os", "ne"} else key: value
            for key, value in metrics.items()}


def _parse_expected_ids(raw_out: Path, fallback_count: int) -> tuple[list[str], str | None]:
    shard_ids_path = raw_out / "shard_ids.txt"
    if not shard_ids_path.exists():
        return [str(i) for i in range(1, fallback_count + 1)], None
    ids: list[str] = []
    for line in shard_ids_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("["):
            continue
        ids.extend(part.strip() for part in text.split(",") if part.strip())
    if not ids:
        return [str(i) for i in range(1, fallback_count + 1)], None
    return ids, str(shard_ids_path)


def _id_sort_key(text: str) -> tuple[int, str]:
    try:
        return int(text), text
    except ValueError:
        return 10**12, text


def consolidate(
    raw_out: Path,
    final_out: Path,
    checkpoint: str,
    expected: int,
    num_shards: int,
) -> dict[str, Any]:
    final_out.mkdir(parents=True, exist_ok=True)
    raw_out.mkdir(parents=True, exist_ok=True)

    shard_counts: dict[str, int] = {}
    result_paths: list[Path] = []
    raw_rows: list[dict[str, Any]] = []
    duplicates: set[str] = set()
    for shard in range(num_shards):
        path = raw_out / f"shard_{shard}" / "result.json"
        diagnostics: dict[str, Any] = {}
        shard_rows = read_result_rows([path], diagnostics=diagnostics)
        shard_counts[f"shard_{shard}"] = diagnostics["input_count"]
        duplicates.update(eid for _, eid in diagnostics["duplicate_episode_keys"])
        if path.is_file():
            result_paths.append(path)
        raw_rows.extend(shard_rows)

    seen: dict[tuple[str, str], int] = {}
    for row in raw_rows:
        eid = str(row.get("episode_id", ""))
        key = (str(row.get("scene_id", "")), eid)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 2:
            duplicates.add(eid)
    expected_ids, expected_ids_file = _parse_expected_ids(raw_out, expected)
    missing = sorted(set(expected_ids) - {eid for _, eid in seen}, key=_id_sort_key)

    # The canonical owner performs terminal-status validation, resumed-episode
    # de-duplication, stable ordering, and atomic result publication.  Keep the
    # two historical output locations, but do not maintain a second merge path.
    native_threshold = next(
        (
            float(row["success_distance"])
            for row in raw_rows
            if habitat_terminal_status(row) == "completed" and "success_distance" in row
        ),
        1.0,
    )
    rows = merge_habitat_results(
        result_paths,
        raw_out,
        native_success_distance_m=native_threshold,
    )
    merge_habitat_results(
        result_paths,
        final_out,
        native_success_distance_m=native_threshold,
    )
    canonical_summary = json.loads((raw_out / "metrics_summary.json").read_text(encoding="utf-8"))

    step_files = [raw_out / f"shard_{shard}" / "step_metrics.jsonl" for shard in range(num_shards)]
    step_line_count = 0
    for target in (raw_out / "step_metrics.jsonl", final_out / "step_metrics.jsonl"):
        with target.open("w", encoding="utf-8") as dst:
            for path in step_files:
                if not path.exists():
                    continue
                with path.open("r", encoding="utf-8", errors="ignore") as src:
                    for line in src:
                        dst.write(line)
                        step_line_count += 1

    completed_rows = [
        row for row in rows if habitat_terminal_status(row) == "completed"
    ]
    steps = [_f(row.get("steps")) for row in completed_rows]
    stopped = [bool(row["stopped"]) for row in completed_rows]
    final_dists = [float(row["ne"]) for row in completed_rows]
    finite_distances = all(map(math.isfinite, final_dists))
    summary = {
        **canonical_summary,
        "checkpoint": checkpoint,
        "raw_out": str(raw_out),
        "final_out": str(final_out),
        "expected_episodes": len(expected_ids),
        "expected_episode_ids_file": expected_ids_file,
        "num_shards": num_shards,
        "episodes": len(rows),
        "missing_episode_ids": missing,
        "duplicate_episode_ids": sorted(duplicates, key=_id_sort_key),
        "shard_counts": shard_counts,
        "step_metrics_lines": step_line_count // 2,
        "thresholds_m": [1.0, 2.0, 3.0],
        "metrics_by_threshold": {
            "1m": _threshold_metrics(completed_rows, 1.0),
            "2m": _threshold_metrics(completed_rows, 2.0),
            "3m": _threshold_metrics(completed_rows, 3.0),
        },
        "avg_steps": sum(steps) / len(steps) if steps else 0.0,
        "median_steps": median(steps) if steps else 0.0,
        "stopped_frac": sum(stopped) / len(stopped) if stopped else 0.0,
        "max_steps_frac": sum(1 for value in steps if value >= 498.0) / len(steps) if steps else 0.0,
        "ne_mean": (sum(final_dists) / len(final_dists) if final_dists else 0.0) if finite_distances else None,
        "ne_median": (median(final_dists) if final_dists else 0.0) if finite_distances else None,
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    for out in (raw_out / "metrics_summary.json", final_out / "metrics_summary.json"):
        out.write_text(summary_text, encoding="utf-8")
    compact = {
        "ckpt": Path(checkpoint).name,
        "episodes": len(rows),
        "metrics_by_threshold": summary["metrics_by_threshold"],
        "avg_steps": summary["avg_steps"],
        "stopped_frac": summary["stopped_frac"],
        "source_layout": str(raw_out),
        "missing_episode_ids": missing,
        "duplicate_episode_ids": summary["duplicate_episode_ids"],
    }
    compact_text = json.dumps(compact, ensure_ascii=False, indent=2) + "\n"
    for out in (raw_out / "summary.json", final_out / "summary.json"):
        out.write_text(compact_text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-out", type=Path, required=True)
    parser.add_argument("--final-out", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected", type=int, default=1839)
    parser.add_argument("--num-shards", type=int, default=8)
    args = parser.parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")

    summary = consolidate(args.raw_out, args.final_out, args.checkpoint, args.expected, args.num_shards)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
