#!/usr/bin/env python3
"""Build fixed episode-id manifests for paired closed-loop validation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def _f(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    return default


def _episode_id(row: dict[str, Any]) -> int:
    return int(str(row["episode_id"]))


def _bucket(row: dict[str, Any]) -> str:
    if _f(row, "success") >= 0.5:
        return "success_1m"
    min_dist = _f(row, "min_distance", "min_distance_to_goal", "ne")
    if min_dist <= 1.0:
        return "late_stop_reached_1m"
    if min_dist <= 2.0:
        return "near_miss_1_to_2m"
    if min_dist <= 3.0:
        return "near_miss_2_to_3m"
    return "never_within_3m"


def _round_robin(ids: list[int], num_shards: int) -> dict[int, list[int]]:
    shards = {idx: [] for idx in range(num_shards)}
    for index, episode_id in enumerate(ids):
        shards[index % num_shards].append(episode_id)
    return shards


def _write_shard_ids(path: Path, shards: dict[int, list[int]]) -> None:
    lines: list[str] = []
    for shard in sorted(shards):
        lines.append(f"[shard_{shard}]")
        lines.append(",".join(str(episode_id) for episode_id in shards[shard]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stratified_ids(
    rows: list[dict[str, Any]],
    *,
    count: int,
    exclude_max_id: int,
) -> tuple[list[int], dict[str, int]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        episode_id = _episode_id(row)
        if episode_id <= exclude_max_id:
            continue
        buckets[_bucket(row)].append(row)

    order = [
        "success_1m",
        "late_stop_reached_1m",
        "near_miss_1_to_2m",
        "near_miss_2_to_3m",
        "never_within_3m",
    ]
    weights = {
        "success_1m": 0.25,
        "late_stop_reached_1m": 0.20,
        "near_miss_1_to_2m": 0.20,
        "near_miss_2_to_3m": 0.15,
        "never_within_3m": 0.20,
    }
    targets = {name: int(round(count * weights[name])) for name in order}
    while sum(targets.values()) > count:
        targets[max(targets, key=targets.get)] -= 1
    while sum(targets.values()) < count:
        targets["never_within_3m"] += 1

    selected: list[int] = []
    selected_by_bucket: dict[str, int] = {}
    for name in order:
        items = sorted(
            buckets.get(name, []),
            key=lambda row: (_scene_key(row), _episode_id(row)),
        )
        take = min(targets[name], len(items))
        chosen = _spread(items, take)
        selected.extend(_episode_id(row) for row in chosen)
        selected_by_bucket[name] = len(chosen)

    if len(selected) < count:
        selected_set = set(selected)
        leftovers = [
            row
            for row in sorted(rows, key=lambda row: (_scene_key(row), _episode_id(row)))
            if _episode_id(row) > exclude_max_id and _episode_id(row) not in selected_set
        ]
        selected.extend(_episode_id(row) for row in leftovers[: count - len(selected)])

    return sorted(selected[:count]), selected_by_bucket


def _scene_key(row: dict[str, Any]) -> str:
    return str(row.get("scene_id", ""))


def _spread(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return items
    if count == 1:
        return [items[len(items) // 2]]
    out = []
    last = len(items) - 1
    for i in range(count):
        out.append(items[round(i * last / (count - 1))])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-result", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--exclude-max-id", type=int, default=64)
    parser.add_argument(
        "--ids",
        default=None,
        help="Optional explicit comma-separated IDs; bypasses stratified sampling.",
    )
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")

    rows = _read_jsonl(args.baseline_result)
    row_by_id = {_episode_id(row): row for row in rows}
    if args.ids:
        ids = [int(part.strip()) for part in args.ids.split(",") if part.strip()]
        bucket_counts: dict[str, int] = defaultdict(int)
        for episode_id in ids:
            row = row_by_id.get(episode_id)
            if row is not None:
                bucket_counts[_bucket(row)] += 1
        ids = ids[: args.count]
    else:
        ids, bucket_counts = _stratified_ids(
            rows,
            count=args.count,
            exclude_max_id=args.exclude_max_id,
        )
    if len(ids) != args.count:
        raise ValueError(f"selected {len(ids)} ids, expected {args.count}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards = _round_robin(ids, args.num_shards)
    shard_path = args.out_dir / f"{args.name}_{args.count}ids_{args.num_shards}shard.txt"
    ids_path = args.out_dir / f"{args.name}_{args.count}ids.txt"
    json_path = args.out_dir / f"{args.name}_{args.count}ids.json"
    ids_path.write_text(",".join(str(episode_id) for episode_id in ids) + "\n", encoding="utf-8")
    _write_shard_ids(shard_path, shards)
    manifest = {
        "name": args.name,
        "count": args.count,
        "num_shards": args.num_shards,
        "baseline_result": str(args.baseline_result),
        "exclude_max_id": args.exclude_max_id,
        "ids": ids,
        "bucket_counts": dict(bucket_counts),
        "shard_ids": str(shard_path),
        "ids_file": str(ids_path),
    }
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
