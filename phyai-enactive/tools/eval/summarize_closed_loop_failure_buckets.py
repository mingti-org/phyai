#!/usr/bin/env python3
"""Summarize closed-loop navigation failures into actionable buckets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from enactive.evaluation.online.habitat_results import habitat_terminal_status


def _read_jsonl_or_json(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        rows = json.loads(text)
        return [r for r in rows if isinstance(r, dict)]
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            if isinstance(row, dict):
                out.append(row)
    return out


def _float(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        value = row.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return default


def _int(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _bucket(row: dict[str, Any], success_dist: float) -> str:
    success = _float(row, "success") >= 0.5
    min_dist = _float(row, "min_distance", "min_distance_to_goal", "nearest_distance", "ne")
    if success:
        return "success"
    if min_dist <= success_dist:
        return "late_stop_reached_1m"
    if min_dist <= 2.0:
        return "near_miss_1_to_2m"
    if min_dist <= 3.0:
        return "near_miss_2_to_3m"
    return "never_within_3m"


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": float(mean(values)),
        "median": float(median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _fmt_pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "-"


def _top(counter: Counter[str], n: int = 12) -> list[dict[str, Any]]:
    total = sum(counter.values())
    return [
        {"name": name, "count": count, "fraction": count / total if total else 0.0}
        for name, count in counter.most_common(n)
    ]


def summarize(rows: list[dict[str, Any]], success_dist: float) -> dict[str, Any]:
    resolved_total = len(rows)
    statuses = [habitat_terminal_status(row) for row in rows]
    unavailable_reasons = Counter(
        str(row.get("termination_reason") or "unknown")
        for row, status in zip(rows, statuses)
        if status == "accepted_teacher_unavailable"
    )
    rows = [row for row, status in zip(rows, statuses) if status == "completed"]
    total = len(rows)
    records: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bucket = _bucket(row, success_dist)
        min_dist = _float(row, "min_distance", "min_distance_to_goal", "nearest_distance", "ne")
        final_dist = _float(row, "final_distance_to_goal", "ne")
        scene = str(row.get("scene_id", "unknown"))
        episode = str(row.get("episode_id", "unknown"))
        rec = {
            "scene_id": scene,
            "episode_id": episode,
            "bucket": bucket,
            "success": _float(row, "success"),
            "os": _float(row, "os"),
            "spl": _float(row, "spl"),
            "min_distance": min_dist,
            "final_distance": final_dist,
            "steps": _int(row, "steps"),
            "stopped": bool(row.get("stopped", _int(row, "last_action", -1) == 0)),
            "instruction": str(row.get("episode_instruction") or row.get("dataset_episode_instruction") or ""),
        }
        records.append(rec)
        buckets[bucket].append(rec)

    failures = [r for r in records if r["bucket"] != "success"]
    bucket_order = [
        "success",
        "late_stop_reached_1m",
        "near_miss_1_to_2m",
        "near_miss_2_to_3m",
        "never_within_3m",
    ]
    bucket_stats: dict[str, Any] = {}
    for name in bucket_order:
        items = buckets.get(name, [])
        scene_counter = Counter(str(r["scene_id"]) for r in items)
        bucket_stats[name] = {
            "count": len(items),
            "fraction_all": len(items) / total if total else 0.0,
            "fraction_failures": len(items) / len(failures) if failures and name != "success" else None,
            "min_distance": _summary([float(r["min_distance"]) for r in items]),
            "final_distance": _summary([float(r["final_distance"]) for r in items]),
            "steps": _summary([float(r["steps"]) for r in items]),
            "top_scenes": _top(scene_counter),
        }

    never3 = buckets.get("never_within_3m", [])
    never3_bins = {
        "3_to_5m": sum(1 for r in never3 if float(r["min_distance"]) <= 5.0),
        "5_to_10m": sum(1 for r in never3 if 5.0 < float(r["min_distance"]) <= 10.0),
        "over_10m": sum(1 for r in never3 if float(r["min_distance"]) > 10.0),
    }
    examples: dict[str, list[dict[str, Any]]] = {}
    for name in bucket_order[1:]:
        items = buckets.get(name, [])
        key = "min_distance"
        reverse = name == "never_within_3m"
        chosen = sorted(items, key=lambda r: float(r[key]), reverse=reverse)[:12]
        examples[name] = [
            {
                "scene_id": r["scene_id"],
                "episode_id": r["episode_id"],
                "min_distance": r["min_distance"],
                "final_distance": r["final_distance"],
                "steps": r["steps"],
                "instruction": r["instruction"][:180],
            }
            for r in chosen
        ]

    return {
        "total": total,
        "resolved_total": resolved_total,
        "teacher_unavailable_total": sum(unavailable_reasons.values()),
        "teacher_unavailable_by_reason": dict(sorted(unavailable_reasons.items())),
        "success_distance": success_dist,
        "failures": len(failures),
        "bucket_order": bucket_order,
        "bucket_stats": bucket_stats,
        "never_within_3m_min_distance_bins": never3_bins,
        "examples": examples,
        "records": records,
    }


def write_outputs(summary: dict[str, Any], out_dir: Path, source: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = summary["records"]
    json_payload = {k: v for k, v in summary.items() if k != "records"}
    (out_dir / "failure_buckets.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "failure_buckets.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "scene_id",
            "episode_id",
            "bucket",
            "success",
            "os",
            "spl",
            "min_distance",
            "final_distance",
            "steps",
            "stopped",
            "instruction",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    total = int(summary["total"])
    failures = int(summary["failures"])
    lines = [
        "# Closed-loop Failure Buckets",
        "",
        f"- Source: `{source}`",
        f"- Completed episodes: `{total}`",
        f"- Teacher unavailable: `{summary['teacher_unavailable_total']}`",
        f"- Failures @ {summary['success_distance']:.1f}m: `{failures}`",
        "",
        "## Bucket Summary",
        "",
        "| bucket | count | % all | % failures | min_dist mean/median | final_dist mean/median | steps mean/median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in summary["bucket_order"]:
        stats = summary["bucket_stats"][name]
        count = int(stats["count"])
        fail_pct = "-" if name == "success" else _fmt_pct(count, failures)
        cells = [name, str(count), _fmt_pct(count, total), fail_pct]
        for field, digits in (("min_distance", 2), ("final_distance", 2), ("steps", 1)):
            cells.append("/".join(
                "N/A" if value is None else f"{value:.{digits}f}"
                for value in (stats[field]["mean"], stats[field]["median"])
            ))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Never Within 3m Breakdown",
        "",
        "| min distance bin | count | % never_within_3m |",
        "|---|---:|---:|",
    ]
    never_total = int(summary["bucket_stats"]["never_within_3m"]["count"])
    for name, count in summary["never_within_3m_min_distance_bins"].items():
        lines.append(f"| {name} | {count} | {_fmt_pct(int(count), never_total)} |")

    lines += ["", "## Top Scenes By Bucket", ""]
    for name in summary["bucket_order"][1:]:
        top = summary["bucket_stats"][name]["top_scenes"]
        parts = [f"{row['name']}={row['count']}" for row in top[:8]]
        lines.append(f"- `{name}`: " + (", ".join(parts) if parts else "-"))

    lines += ["", "## Representative Episodes", ""]
    for name, examples in summary["examples"].items():
        lines += [
            f"### {name}",
            "",
            "| scene | episode | min_dist | final_dist | steps | instruction |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in examples:
            instruction = str(row["instruction"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {row['scene_id']} | {row['episode_id']} | "
                f"{float(row['min_distance']):.2f} | {float(row['final_distance']):.2f} | "
                f"{int(row['steps'])} | {instruction} |"
            )
        lines.append("")

    (out_dir / "failure_buckets.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--success-distance", type=float, default=1.0)
    args = parser.parse_args()

    rows = _read_jsonl_or_json(args.result_json)
    summary = summarize(rows, args.success_distance)
    out_dir = args.out_dir or args.result_json.parent
    write_outputs(summary, out_dir, args.result_json)
    print(out_dir / "failure_buckets.md")


if __name__ == "__main__":
    main()
