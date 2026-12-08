#!/usr/bin/env python3
"""Diagnose the gap between open-loop metrics and Habitat closed-loop metrics.

This script only reads existing artifacts:

* eval_trained_data detailed metrics
* Habitat JSONL results
* eval_sim server snapshot text files
* optional temporal ViT weight audit JSON

It is intentionally lightweight so the diagnosis can be rerun after each
Habitat eval without loading the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare teacher-forced eval metrics with Habitat closed-loop behavior."
    )
    p.add_argument(
        "--label",
        default="model",
        help="Short model/run label used only in the generated report title.",
    )
    p.add_argument(
        "--open_loop",
        type=Path,
        required=True,
        help="Path to eval_trained_data inference_metrics_detailed.txt.",
    )
    p.add_argument(
        "--habitat_result",
        type=Path,
        required=True,
        help="Path to Habitat merged/result.json JSONL file.",
    )
    p.add_argument(
        "--snapshot_root",
        type=Path,
        required=True,
        help="Habitat eval directory containing shard*/enactive_server_snapshots.",
    )
    p.add_argument(
        "--weight_audit",
        type=Path,
        default=None,
        help="Optional temporal ViT weight_audit.json from analyze_temporal_vit_weights.py.",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/eval/analysis/open_loop_vs_habitat_gap",
        help="Directory for summary.json and report.md.",
    )
    return p.parse_args()


def _float_match(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_open_loop(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    buckets: dict[str, dict[str, Any]] = {}
    bucket_re = re.compile(
        r"^(endpoint_fail|length_overshoot|stop_overshoot|yaw_large|sign_mismatch)\s+"
        r"(\d+)/(\d+) \(([0-9.]+)%\)\s+"
        r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)°\s+([0-9.]+)%",
        re.MULTILINE,
    )
    for m in bucket_re.finditer(text):
        name, n, total, rate, ade, fde, length, yaw, success = m.groups()
        buckets[name] = {
            "n": int(n),
            "total": int(total),
            "rate_pct": float(rate),
            "mean_ade_m": float(ade),
            "mean_fde_m": float(fde),
            "mean_length_ratio": float(length),
            "mean_yaw_error_deg": float(yaw),
            "success_pct": float(success),
        }

    return {
        "path": str(path),
        "total_samples": int(_float_match(r"Total:\s+(\d+)", text) or 0),
        "ade_m": _float_match(r"(?m)^ADE\s+([0-9.]+) m", text),
        "fde_m": _float_match(r"(?m)^FDE\s+([0-9.]+) m", text),
        "first_half_ade_m": _float_match(r"(?m)^First-Half ADE\s+([0-9.]+) m", text),
        "midpoint_fde_m": _float_match(r"(?m)^Midpoint FDE\s+([0-9.]+) m", text),
        "mean_length_ratio": _float_match(r"(?m)^Mean Length Ratio\s+([0-9.]+)", text),
        "median_length_ratio": _float_match(r"(?m)^Median Length Ratio\s+([0-9.]+)", text),
        "endpoint_success_20cm_pct": _float_match(r"(?m)^Traj Endpoint \(<20cm\)\s+([0-9.]+)%", text),
        "mid_endpoint_success_20cm_pct": _float_match(r"(?m)^Mid Traj Endpoint \(<20cm\)\s+([0-9.]+)%", text),
        "failure_buckets": buckets,
    }


def _safe_mean(vals: list[float]) -> float | None:
    return mean(vals) if vals else None


def _safe_median(vals: list[float]) -> float | None:
    return median(vals) if vals else None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def summarize_habitat(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    ne = [float(r["ne"]) for r in rows if r.get("ne") is not None]
    steps = [float(r["steps"]) for r in rows if r.get("steps") is not None]
    return {
        "path": str(path),
        "n": len(rows),
        "sr_recorded_pct": 100.0 * _safe_mean([float(r.get("success", 0.0)) for r in rows]) if rows else None,
        "spl_recorded": _safe_mean([float(r.get("spl", 0.0)) for r in rows]),
        "os_recorded_pct": 100.0 * _safe_mean([float(r.get("os", 0.0)) for r in rows]) if rows else None,
        "sr_at_1m_from_final_ne_pct": 100.0 * sum(v <= 1.0 for v in ne) / len(ne) if ne else None,
        "sr_at_2m_from_final_ne_pct": 100.0 * sum(v <= 2.0 for v in ne) / len(ne) if ne else None,
        "sr_at_3m_from_final_ne_pct": 100.0 * sum(v <= 3.0 for v in ne) / len(ne) if ne else None,
        "final_ne_mean_m": _safe_mean(ne),
        "final_ne_median_m": _safe_median(ne),
        "final_ne_min_m": min(ne) if ne else None,
        "final_ne_max_m": max(ne) if ne else None,
        "steps_mean": _safe_mean(steps),
        "steps_median": _safe_median(steps),
        "worst_by_ne": sorted(
            (
                {
                    "episode_id": r.get("episode_id"),
                    "ne": r.get("ne"),
                    "steps": r.get("steps"),
                    "success": r.get("success"),
                    "os": r.get("os"),
                    "instruction": r.get("episode_instruction", "")[:120],
                }
                for r in rows
            ),
            key=lambda x: float(x["ne"] or 0.0),
            reverse=True,
        )[:8],
    }


def _parse_debug_scalar(text: str, name: str) -> float | None:
    m = re.search(rf"^{re.escape(name)}:\s*([-+0-9.eE]+)", text, re.MULTILINE)
    return float(m.group(1)) if m else None


def _parse_debug_bool(text: str, name: str) -> bool | None:
    m = re.search(rf"^{re.escape(name)}:\s*(True|False)", text, re.MULTILINE)
    if not m:
        return None
    return m.group(1) == "True"


def _parse_debug_list_len(text: str, name: str) -> int | None:
    m = re.search(rf"^{re.escape(name)}:\s*\[([^\]]*)\]", text, re.MULTILINE)
    if not m:
        return None
    body = m.group(1).strip()
    if not body:
        return 0
    return len([x for x in body.split(",") if x.strip()])


def _parse_stop_reason(text: str) -> str | None:
    m = re.search(r"^stop_reason:\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def summarize_snapshots(root: Path) -> dict[str, Any]:
    files = sorted(root.glob("shard*/enactive_server_snapshots/*/infer_*.txt"))
    records: list[dict[str, Any]] = []
    per_episode = Counter()
    for path in files:
        text = path.read_text(errors="replace")
        rec = {
            "episode_dir": path.parent.name,
            "step_id": _parse_debug_scalar(text, "step_id"),
            "pred_endpoint_dist_m": _parse_debug_scalar(text, "pred_endpoint_dist_m"),
            "physical_move_m": _parse_debug_scalar(text, "physical_move_m"),
            "stagnation_count": _parse_debug_scalar(text, "stagnation_count"),
            "n_planner_actions": _parse_debug_list_len(text, "planner_final_actions"),
            "progress_force_stop": _parse_debug_bool(text, "progress_force_stop"),
            "stop_predicted": _parse_debug_bool(text, "stop_predicted"),
            "stop_allowed": _parse_debug_bool(text, "stop_allowed"),
            "stop_reason": _parse_stop_reason(text),
        }
        records.append(rec)
        per_episode[path.parent.name] += 1

    endpoint = [r["pred_endpoint_dist_m"] for r in records if r["pred_endpoint_dist_m"] is not None]
    physical = [r["physical_move_m"] for r in records if r["physical_move_m"] is not None]
    n_actions = [r["n_planner_actions"] for r in records if r["n_planner_actions"] is not None]
    return {
        "root": str(root),
        "n_snapshot_queries": len(records),
        "n_episode_dirs": len(per_episode),
        "pred_endpoint_mean_m": _safe_mean(endpoint),
        "pred_endpoint_median_m": _safe_median(endpoint),
        "pred_endpoint_p10_m": float(sorted(endpoint)[int(0.10 * (len(endpoint) - 1))]) if endpoint else None,
        "pred_endpoint_p90_m": float(sorted(endpoint)[int(0.90 * (len(endpoint) - 1))]) if endpoint else None,
        "queries_endpoint_lt_025": sum(v < 0.25 for v in endpoint),
        "queries_endpoint_lt_015": sum(v < 0.15 for v in endpoint),
        "physical_move_mean_m": _safe_mean(physical),
        "physical_move_median_m": _safe_median(physical),
        "physical_move_p90_m": float(sorted(physical)[int(0.90 * (len(physical) - 1))]) if physical else None,
        "planner_actions_mean": _safe_mean([float(v) for v in n_actions]),
        "planner_actions_median": _safe_median([float(v) for v in n_actions]),
        "progress_force_stop_count": sum(r["progress_force_stop"] is True for r in records),
        "stop_predicted_count": sum(r["stop_predicted"] is True for r in records),
        "stop_allowed_count": sum(r["stop_allowed"] is True for r in records),
        "stop_reason_counts": Counter(r["stop_reason"] or "missing" for r in records),
        "longest_episode_dirs": per_episode.most_common(8),
    }


def summarize_weights(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False}
    if not path.exists():
        return {"path": str(path), "exists": False}
    data = json.loads(path.read_text())
    pose = data.get("pose_proj", [])
    attn = data.get("temporal_attn_vs_spatial", [])
    norm = data.get("temporal_norm_vs_spatial", [])
    return {
        "path": str(path),
        "exists": True,
        "temporal_layers": data.get("temporal_layers", []),
        "pose_proj_weight_l2_mean": _safe_mean([float(x["weight_l2"]) for x in pose]),
        "pose_proj_weight_l2_min": min([float(x["weight_l2"]) for x in pose]) if pose else None,
        "attn_cosine_mean": _safe_mean([float(x["cosine"]) for x in attn]),
        "attn_rel_diff_mean": _safe_mean([float(x["rel_diff"]) for x in attn]),
        "attn_rel_diff_max": max([float(x["rel_diff"]) for x in attn]) if attn else None,
        "norm_rel_diff_mean": _safe_mean([float(x["rel_diff"]) for x in norm]),
        "norm_rel_diff_max": max([float(x["rel_diff"]) for x in norm]) if norm else None,
    }


def write_report(summary: dict[str, Any], path: Path, label: str) -> None:
    open_loop = summary["open_loop"]
    habitat = summary["habitat"]
    snapshots = summary["snapshots"]
    weights = summary["temporal_weights"]

    lines = [
        f"# {label} open-loop vs Habitat closed-loop diagnosis",
        "",
        "## Conclusion",
        "",
        (
            "The open-loop eval_trained_data success measures teacher-forced "
            "short-horizon endpoint matching under dataset states/history. Habitat "
            "closed-loop evaluation additionally tests repeated execution, progress "
            "tracking, collision recovery, and stopping."
        ),
        "",
        (
            "Use the snapshot statistics below to separate local trajectory quality "
            "from closed-loop policy quality. A model can look strong on 16-step "
            "local imitation while still failing Habitat if it repeatedly predicts "
            "non-stop chunks, does not make progress after collisions, or reaches "
            "the goal region without issuing a valid stop."
        ),
        "",
        "## Open-loop local imitation",
        "",
        f"- Endpoint <20cm: {open_loop['endpoint_success_20cm_pct']}%",
        f"- ADE/FDE: {open_loop['ade_m']} / {open_loop['fde_m']} m",
        f"- Mean/median length ratio: {open_loop['mean_length_ratio']} / {open_loop['median_length_ratio']}",
        f"- Failure buckets: {open_loop['failure_buckets']}",
        "",
        "## Habitat closed-loop",
        "",
        f"- Episodes: {habitat['n']}",
        f"- Recorded SR/SPL/OS: {habitat['sr_recorded_pct']}% / {habitat['spl_recorded']} / {habitat['os_recorded_pct']}%",
        f"- Final NE <=1m/2m/3m: {habitat['sr_at_1m_from_final_ne_pct']}% / {habitat['sr_at_2m_from_final_ne_pct']}% / {habitat['sr_at_3m_from_final_ne_pct']}%",
        f"- Final NE mean/median: {habitat['final_ne_mean_m']} / {habitat['final_ne_median_m']} m",
        f"- Steps mean/median: {habitat['steps_mean']} / {habitat['steps_median']}",
        "",
        "## Server snapshot behavior",
        "",
        f"- Snapshot queries: {snapshots['n_snapshot_queries']} across {snapshots['n_episode_dirs']} episode dirs",
        f"- Predicted endpoint mean/median: {snapshots['pred_endpoint_mean_m']} / {snapshots['pred_endpoint_median_m']} m",
        f"- Predicted endpoint p10/p90: {snapshots['pred_endpoint_p10_m']} / {snapshots['pred_endpoint_p90_m']} m",
        f"- Queries with endpoint <0.25m / <0.15m: {snapshots['queries_endpoint_lt_025']} / {snapshots['queries_endpoint_lt_015']}",
        f"- Planner actions mean/median: {snapshots['planner_actions_mean']} / {snapshots['planner_actions_median']}",
        f"- Stop predicted/allowed/progress-force: {snapshots['stop_predicted_count']} / {snapshots['stop_allowed_count']} / {snapshots['progress_force_stop_count']}",
        f"- Longest episode dirs: {snapshots['longest_episode_dirs']}",
        "",
        "## Temporal video_vit weights",
        "",
        f"- Temporal layers: {weights.get('temporal_layers')}",
        f"- Pose projection L2 mean/min: {weights.get('pose_proj_weight_l2_mean')} / {weights.get('pose_proj_weight_l2_min')}",
        f"- Temporal/spatial attention cosine mean: {weights.get('attn_cosine_mean')}",
        f"- Temporal/spatial attention relative diff mean/max: {weights.get('attn_rel_diff_mean')} / {weights.get('attn_rel_diff_max')}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "open_loop": parse_open_loop(args.open_loop),
        "habitat": summarize_habitat(args.habitat_result),
        "snapshots": summarize_snapshots(args.snapshot_root),
        "temporal_weights": summarize_weights(args.weight_audit),
    }
    json_path = args.output_dir / "summary.json"
    report_path = args.output_dir / "report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    write_report(summary, report_path, args.label)
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
