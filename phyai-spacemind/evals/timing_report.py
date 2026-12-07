"""Unified mission wall-clock and duty-cycle report (merges where_the_clock_went + duty_cycle, L6)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List


def analyze_payload(payload: Dict[str, Any], path: str = "") -> Dict[str, Any]:
    """Compute wall-clock breakdown and duty-cycle ratios for one mission JSON payload."""
    mission = payload.get("mission") or {}
    wall = float(mission.get("elapsed_s") or 0.0)
    plans = mission.get("plans") or []
    plan_s = sum(float(p.get("elapsed_s") or 0.0) for p in plans)
    motion = propose = locate = supervise = verify = note = 0.0
    cycles = proposes = locates = supervises = steps = alerts = 0

    for sub in mission.get("subgoals") or []:
        verify += float((sub.get("verdict") or {}).get("elapsed_s") or 0.0)
        note += float((sub.get("note") or {}).get("elapsed_s") or 0.0)
        alerts += len(sub.get("alerts") or [])
        for cyc in sub.get("cycles") or []:
            cycles += 1
            timing = cyc.get("timing") or {}
            if timing:
                motion += float(timing.get("motion_s") or 0.0)
                propose += float(timing.get("propose_s") or 0.0)
                locate += float(timing.get("locate_s") or 0.0)
                supervise += float(timing.get("supervise_s") or 0.0)
                proposes += int(timing.get("propose_calls") or 0)
                locates += int(timing.get("locate_calls") or 0)
                supervises += int(timing.get("supervise_calls") or 0)
            steps += len(cyc.get("steps") or cyc.get("receipts") or [])

    if cycles == 0 and mission.get("total_cycles"):
        cycles = int(mission.get("total_cycles") or 0)

    model_s = plan_s + propose + locate + supervise + verify + note
    goal = (payload.get("ground_truth_end") or {}).get("goal") or []
    conj_done = sum(1 for item in goal if item.get("true"))
    conj_total = len(goal)
    return {
        "name": os.path.basename(path).replace(".json", "") if path else "mission",
        "passed": bool((payload.get("task_success") or {}).get("passed")),
        "status": str(mission.get("status") or ""),
        "conjuncts": conj_done,
        "of": conj_total,
        "wall_s": wall,
        "motion_s": motion,
        "model_s": model_s,
        "other_s": max(0.0, wall - model_s - motion),
        "idle": 1.0 - (motion / wall if wall > 0.0 else 0.0),
        "plan_s": plan_s,
        "propose_s": propose,
        "locate_s": locate,
        "supervise_s": supervise,
        "verify_s": verify,
        "note_s": note,
        "cycles": cycles,
        "steps": steps,
        "calls": proposes + locates + supervises,
        "calls_per_motion_s": (proposes + locates + supervises) / motion
        if motion > 0.0
        else 0.0,
        "replans": int(mission.get("replans") or max(0, len(plans) - 1)),
        "alerts": alerts,
    }


def analyze_file(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return analyze_payload(json.load(handle), path)


def _expand_inputs(inputs: List[str]) -> List[str]:
    files: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            files.extend(sorted(glob.glob(os.path.join(item, "*.json"))))
        else:
            files.extend(sorted(glob.glob(item)))
    return files


def render_table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "| run | status | passed | conj | cycles | steps | wall s | motion s | idle | calls | calls/motion s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['status']} | {row['passed']} | {row['conjuncts']}/{row['of']} | "
            f"{row['cycles']} | {row['steps']} | {row['wall_s']:.1f} | {row['motion_s']:.1f} | "
            f"{row['idle']:.0%} | {row['calls']} | {row['calls_per_motion_s']:.2f} |"
        )
    if len(rows) > 1:
        mean_wall = sum(r["wall_s"] for r in rows) / len(rows)
        mean_motion = sum(r["motion_s"] for r in rows) / len(rows)
        passed = sum(1 for r in rows if r["passed"])
        lines.append("")
        lines.append(
            f"{len(rows)} runs: mean wall {mean_wall:.1f}s, mean motion {mean_motion:.1f}s, "
            f"mean idle {1.0 - (mean_motion / mean_wall if mean_wall > 0 else 0.0):.0%}, {passed} passed."
        )
    return "\n".join(lines)


def render_detailed(rows: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for r in rows:
        w = r["wall_s"]
        mp = (100.0 * r["motion_s"] / w) if w > 0 else 0.0
        mm = (100.0 * r["model_s"] / w) if w > 0 else 0.0
        mo = (100.0 * r["other_s"] / w) if w > 0 else 0.0
        lines.append(
            f"== {r['name']}  {r['status']}  passed={r['passed']}  conjuncts={r['conjuncts']}/{r['of']}"
        )
        lines.append(
            f"   wall {w:7.1f}s   motion {r['motion_s']:6.1f}s ({mp:.0f}%)   "
            f"model {r['model_s']:6.1f}s ({mm:.0f}%)   other {r['other_s']:6.1f}s ({mo:.0f}%)"
        )
        lines.append(
            f"   roles: plan {r['plan_s']:.1f}s  propose {r['propose_s']:.1f}s  locate {r['locate_s']:.1f}s  "
            f"supervise {r['supervise_s']:.1f}s  verify {r['verify_s']:.1f}s  note {r['note_s']:.1f}s  "
            f"alerts={r['alerts']}"
        )
        lines.append(
            f"   cycles={r['cycles']}  steps={r['steps']}  calls={r['calls']}  "
            f"calls/motion_s={r['calls_per_motion_s']:.2f}  replans={r['replans']}"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mission wall-clock and duty-cycle report"
    )
    parser.add_argument(
        "inputs", nargs="+", help="Run JSON files, globs, or directories"
    )
    parser.add_argument(
        "--table", action="store_true", help="Emit compact markdown summary table"
    )
    args = parser.parse_args(argv)
    rows: List[Dict[str, Any]] = []
    for path in _expand_inputs(args.inputs):
        try:
            rows.append(analyze_file(path))
        except (OSError, ValueError, TypeError) as exc:
            print(f"{path}: unreadable ({exc})", file=sys.stderr)
    print(render_table(rows) if args.table else render_detailed(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
