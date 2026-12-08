#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _find_inputs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_file():
            out.append(path)
            continue
        candidates = sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/all_samples.jsonl"))
        candidates += sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl"))
        candidates += sorted(path.glob("**/dagger_samples/all_samples.jsonl"))
        seen = set()
        for candidate in candidates:
            if candidate not in seen:
                out.append(candidate)
                seen.add(candidate)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge DAgger JSONL shards.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--correction-only", action="store_true")
    parser.add_argument("--min-corrections", type=int, default=0)
    args = parser.parse_args()

    input_files = _find_inputs(args.inputs)
    if not input_files:
        raise FileNotFoundError("No DAgger JSONL inputs found.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    corrections = 0
    by_type = Counter()
    seen_keys = set()
    with open(args.output, "w", encoding="utf-8") as out:
        for path in input_files:
            for rec in _iter_jsonl(path):
                total += 1
                key = (
                    rec.get("episode_id"),
                    rec.get("step_id"),
                    rec.get("image_path"),
                    tuple(rec.get("teacher_actions_discrete") or []),
                    rec.get("failure_type"),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                is_correction = float(rec.get("correction_weight", 0.0) or 0.0) > 0.0
                if args.correction_only and not is_correction:
                    continue
                kept += 1
                corrections += int(is_correction)
                by_type[str(rec.get("failure_type", "unknown"))] += 1
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "input_files": [str(p) for p in input_files],
        "total_seen": total,
        "kept": kept,
        "corrections": corrections,
        "by_failure_type": dict(by_type),
        "output": str(args.output),
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.min_corrections and corrections < args.min_corrections:
        raise SystemExit(f"Only {corrections} corrections, below required {args.min_corrections}.")


if __name__ == "__main__":
    main()
