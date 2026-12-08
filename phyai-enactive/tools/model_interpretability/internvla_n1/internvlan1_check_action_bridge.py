#!/usr/bin/env python3
"""Check InternVLA-N1 text action, pixel-goal, and NavDP action bridge consistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", payload)
    if not isinstance(records, list):
        raise ValueError(f"missing records list in {path}")
    return records


def _first_or_none(values: list[int] | None) -> int | None:
    return int(values[0]) if values else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="InternVLA-N1 perturbation summary JSON files.")
    p.add_argument("--output", required=True, help="Output bridge report JSON path.")
    args = p.parse_args()

    rows: list[dict[str, Any]] = []
    mismatch = 0
    comparable = 0
    missing_pixel_goal = 0
    for input_path in [Path(x) for x in args.inputs]:
        for record in _load_records(input_path):
            baseline = record.get("predictions", {}).get("baseline", {})
            text_actions = baseline.get("text_discrete_actions")
            navdp_actions = baseline.get("discrete_actions")
            pixel_yx = baseline.get("pixel_yx")
            text_first = _first_or_none(text_actions)
            navdp_first = _first_or_none(navdp_actions)
            if pixel_yx is None:
                missing_pixel_goal += 1
            if text_first is not None and navdp_first is not None:
                comparable += 1
                mismatch += int(text_first != navdp_first)
            rows.append(
                {
                    "input_file": str(input_path),
                    "sample_id": record.get("sample_id"),
                    "episode_id": record.get("episode_id"),
                    "step_id": record.get("step_id"),
                    "pixel_yx": pixel_yx,
                    "text_first_action": text_first,
                    "navdp_first_action": navdp_first,
                    "text_actions": text_actions,
                    "navdp_actions": navdp_actions,
                    "output_text": baseline.get("output_text"),
                }
            )
    report = {
        "num_rows": len(rows),
        "comparable_rows": comparable,
        "first_action_mismatch_rate": mismatch / comparable if comparable else None,
        "missing_pixel_goal_rate": missing_pixel_goal / len(rows) if rows else None,
        "rows": rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
