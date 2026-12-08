#!/usr/bin/env python3
"""Lightweight post-run inspection for Enactive UE RL outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enactive.training.rl import load_plan, print_json


def _count_files(root: Path, pattern: str) -> int:
    if not root.exists():
        return 0
    return sum(1 for _ in root.rglob(pattern))


def collect_outcome_rows(outcome_dir: Path) -> list[dict]:
    rows = []
    if not outcome_dir.exists():
        return rows
    for path in sorted(outcome_dir.rglob("*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid outcome JSON in {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"outcome row must be an object in {path}:{line_number}")
            rows.append(row)
    return rows


def summarize_run_outputs(*, outcome_dir: Path, video_dir: Path | None) -> dict:
    rows = collect_outcome_rows(outcome_dir)
    mp4_count = _count_files(video_dir, "*.mp4") if video_dir else 0
    workers: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for row in rows:
        worker_id = str(row.get("worker_id") or row.get("env_id") or "unknown")
        worker = workers.setdefault(
            worker_id,
            {
                "outcome_rows": 0,
                "assignment_ids": [],
                "executed_action_count": 0,
            },
        )
        worker["outcome_rows"] += 1
        assignment_id = str(row.get("assignment_id", "")).strip()
        if assignment_id:
            worker["assignment_ids"].append(assignment_id)
        worker["executed_action_count"] += int(row.get("executed_action_count", 0) or 0)

        group_id = str(row.get("group_id", "unknown"))
        group = groups.setdefault(
            group_id,
            {
                "outcome_rows": 0,
                "reset_state_ids": set(),
                "assignment_ids": [],
            },
        )
        group["outcome_rows"] += 1
        reset_state_id = row.get("reset_state_id")
        if reset_state_id is not None:
            group["reset_state_ids"].add(int(reset_state_id))
        if assignment_id:
            group["assignment_ids"].append(assignment_id)

    normalized_groups = {}
    for group_id, group in groups.items():
        normalized_groups[group_id] = {
            "outcome_rows": group["outcome_rows"],
            "reset_state_ids": sorted(group["reset_state_ids"]),
            "assignment_ids": group["assignment_ids"],
        }
    return {
        "outcome_rows": len(rows),
        "outcome_jsonl_files": _count_files(outcome_dir, "*.jsonl"),
        "mp4_files": mp4_count,
        "missing_video_count": max(0, len(rows) - mp4_count),
        "workers": workers,
        "groups": normalized_groups,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Optional explicit output run directory.")
    args = parser.parse_args()
    plan = load_plan(args.config)
    run_dir = args.run_dir or (plan.output_dir / plan.experiment_name)
    outcome_dir = run_dir / "ue_outcomes"
    video_dir = Path(plan.video_base_dir) if plan.video_base_dir else None
    summary = summarize_run_outputs(outcome_dir=outcome_dir, video_dir=video_dir)
    payload = {
        "ok": True,
        "config": str(plan.config_path),
        "run_dir": str(run_dir),
        "run_dir_exists": run_dir.exists(),
        "outcome_dir": str(outcome_dir),
        "video_dir": str(video_dir) if video_dir else None,
        **summary,
    }
    manifest = run_dir / "run_manifest.json"
    if manifest.is_file():
        try:
            payload["run_manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            payload["run_manifest_error"] = str(exc)
    print_json(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
