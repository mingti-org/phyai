#!/usr/bin/env python3
"""Join OneVLA attention probe records with closed-loop snapshot perturbation records by sample_id."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_perturbation(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return _load_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", payload)
    if isinstance(records, list):
        return records
    raise ValueError(f"missing records in {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attention-jsonl", required=True, help="onevla_attention_probe.jsonl path.")
    p.add_argument("--perturbation", required=True, help="OneVLA perturbation metrics JSONL/JSON path.")
    p.add_argument("--output", required=True, help="Output joined JSONL path.")
    args = p.parse_args()

    attn_rows = {str(r.get("sample_id")): r for r in _load_jsonl(Path(args.attention_jsonl))}
    perturb_rows = _load_perturbation(Path(args.perturbation))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for row in perturb_rows:
            sample_id = str(row.get("sample_id"))
            joined = {
                "sample_id": sample_id,
                "episode_id": row.get("episode_id"),
                "step": row.get("step"),
                "perturbation_metrics": row.get("metrics", {}),
                "attention": attn_rows.get(sample_id, {}).get("dit_attention", {}),
                "qwen_attention": attn_rows.get(sample_id, {}).get("qwen_attention", {}),
            }
            f.write(json.dumps(joined, ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} joined rows to {out}")


if __name__ == "__main__":
    main()
