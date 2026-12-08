#!/usr/bin/env python3
"""Download and verify the official OpenPI LIBERO LeRobot v2 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import pyarrow.parquet as pq


DATASET_REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
RESOLVE_ROOT = (
    "https://huggingface.co/datasets/physical-intelligence/libero/resolve/"
    f"{DATASET_REVISION}"
)
OPENPI_NORM_STATS_URL = (
    "https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/"
    "assets/physical-intelligence/libero/norm_stats.json"
)
PALIGEMMA_TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
META_FILES = ("info.json", "stats.json", "tasks.jsonl", "episodes.jsonl")


def _download_file(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with urlopen(url, timeout=120) as response:  # noqa: S310 - fixed official HTTPS URLs
        partial.write_bytes(response.read())
    partial.replace(destination)


def ensure_assets(root: Path) -> None:
    for name in META_FILES:
        _download_file(f"{RESOLVE_ROOT}/meta/{name}", root / "meta" / name)
    _download_file(OPENPI_NORM_STATS_URL, root / "meta" / "openpi_norm_stats.json")
    _download_file(PALIGEMMA_TOKENIZER_URL, root.parent / "paligemma_tokenizer.model")


def _episodes(root: Path) -> list[dict]:
    path = root / "meta" / "episodes.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _episode_path(root: Path, episode_index: int) -> Path:
    return root / "data" / f"chunk-{episode_index // 1000:03d}" / f"episode_{episode_index:06d}.parquet"


def _valid_parquet(path: Path, expected_rows: int) -> bool:
    try:
        return path.is_file() and pq.ParquetFile(path).metadata.num_rows == expected_rows
    except Exception:
        return False


def write_aria2_input(root: Path, output: Path) -> int:
    lines: list[str] = []
    for episode in _episodes(root):
        episode_index = int(episode["episode_index"])
        destination = _episode_path(root, episode_index)
        if _valid_parquet(destination, int(episode["length"])):
            continue
        relative = destination.relative_to(root).as_posix()
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines.extend(
            (
                f"{RESOLVE_ROOT}/{relative}",
                f"  dir={destination.parent}",
                f"  out={destination.name}",
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines) // 3


def verify(root: Path) -> tuple[int, int, int]:
    missing_or_invalid: list[Path] = []
    total_rows = 0
    episodes = _episodes(root)
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        expected_rows = int(episode["length"])
        path = _episode_path(root, episode_index)
        if not _valid_parquet(path, expected_rows):
            missing_or_invalid.append(path)
            continue
        total_rows += expected_rows
    if missing_or_invalid:
        raise RuntimeError(
            f"LIBERO verification failed for {len(missing_or_invalid)} episode files; "
            f"first: {missing_or_invalid[0]}"
        )
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    if len(episodes) != int(info["total_episodes"]) or total_rows != int(info["total_frames"]):
        raise RuntimeError(
            f"LIBERO totals mismatch: episodes={len(episodes)} rows={total_rows}, "
            f"expected episodes={info['total_episodes']} rows={info['total_frames']}"
        )
    total_bytes = sum(_episode_path(root, int(item["episode_index"])).stat().st_size for item in episodes)
    return len(episodes), total_rows, total_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets/openpi/libero")
    parser.add_argument("--aria2-input", default="/tmp/openpi-libero-aria2.txt")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--connections-per-file", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    aria2_input = Path(args.aria2_input).expanduser().resolve()
    if args.download:
        ensure_assets(root)
    pending = write_aria2_input(root, aria2_input)
    print(f"revision={DATASET_REVISION}")
    print(f"pending_episodes={pending}")
    print(f"aria2_input={aria2_input}")
    if args.download and pending:
        connections = max(1, args.connections_per_file)
        subprocess.run(
            [
                "aria2c",
                f"--input-file={aria2_input}",
                f"--max-concurrent-downloads={max(1, args.jobs)}",
                f"--split={connections}",
                f"--max-connection-per-server={connections}",
                "--continue=true",
                "--auto-file-renaming=false",
                "--allow-overwrite=true",
                "--max-tries=20",
                "--retry-wait=2",
                "--timeout=120",
                "--summary-interval=30",
                "--console-log-level=warn",
            ],
            check=True,
        )
    if args.verify:
        episode_count, frame_count, total_bytes = verify(root)
        print(f"verified_episodes={episode_count}")
        print(f"verified_frames={frame_count}")
        print(f"verified_bytes={total_bytes}")


if __name__ == "__main__":
    main()
