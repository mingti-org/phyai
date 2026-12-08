#!/usr/bin/env python3
"""Summarize a fixed episode subset from an existing closed-loop result.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enactive.evaluation.online.habitat_results import read_result_rows
from tools.eval.consolidate_closed_loop_8shard import consolidate


def _read_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".json":
        data = json.loads(text)
        return [str(item) for item in data.get("ids", [])]
    return [part.strip() for part in text.replace("\n", ",").split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    ids = _read_ids(args.ids_file)
    wanted = set(ids)
    rows = [row for row in read_result_rows([args.result]) if str(row.get("episode_id")) in wanted]
    seen = {str(row.get("episode_id")) for row in rows}
    missing = [episode_id for episode_id in ids if episode_id not in seen]
    if missing:
        raise ValueError(f"result is missing requested episode ids: {missing[:20]}")

    raw_out = args.out_dir / "_raw_subset"
    shard = raw_out / "shard_0"
    shard.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (shard / "result.json").write_text(text, encoding="utf-8")
    (raw_out / "shard_ids.txt").write_text(
        "[shard_0]\n" + ",".join(ids) + "\n",
        encoding="utf-8",
    )
    summary = consolidate(
        raw_out=raw_out,
        final_out=args.out_dir,
        checkpoint=args.checkpoint,
        expected=len(ids),
        num_shards=1,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
