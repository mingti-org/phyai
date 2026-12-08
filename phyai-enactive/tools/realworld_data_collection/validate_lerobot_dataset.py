#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "annotation.human.action.task_description",
    "observation.state",
    "action",
    "frame_index",
    "timestamp",
    "index",
    "episode_index",
    "task_index",
    "extra.cot",
    "extra.cot2",
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _video_probe_errors(video_path: Path, episode_index: int) -> list[str]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.exists():
        return []
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        payload = json.loads(subprocess.check_output(cmd, text=True))
    except Exception as exc:  # noqa: BLE001
        return [f"episode {episode_index} ffprobe failed: {exc}"]
    streams = payload.get("streams") or []
    if not streams:
        return [f"episode {episode_index} video has no stream: {video_path}"]
    stream = streams[0]
    errors: list[str] = []
    if stream.get("codec_name") != "h264":
        errors.append(f"episode {episode_index} video codec={stream.get('codec_name')}, expected h264")
    if stream.get("pix_fmt") != "yuv420p":
        errors.append(f"episode {episode_index} video pix_fmt={stream.get('pix_fmt')}, expected yuv420p")
    if int(stream.get("width", 0)) != 640 or int(stream.get("height", 0)) != 480:
        errors.append(
            f"episode {episode_index} video shape={stream.get('width')}x{stream.get('height')}, expected 640x480"
        )
    if stream.get("r_frame_rate") not in {"10/1", "10/1.0"}:
        errors.append(f"episode {episode_index} video fps={stream.get('r_frame_rate')}, expected 10/1")
    return errors


def validate(root: Path) -> list[str]:
    errors: list[str] = []
    meta = root / "meta"
    for name in ("info.json", "modality.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl", "episodes_extras.jsonl"):
        if not (meta / name).exists():
            errors.append(f"missing meta/{name}")
    if errors:
        return errors

    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1":
        errors.append("info.codebase_version must be v2.1")
    if int(info.get("fps", 0)) != 10:
        errors.append("info.fps must be 10")
    features = info.get("features", {})
    for key in ("video.front", "observation.state", "action", "annotation.human.action.task_description"):
        if key not in features:
            errors.append(f"missing feature {key}")
    video_info = features.get("video.front", {}).get("info", {})
    if video_info.get("video.codec") != "h264":
        errors.append("video.front codec should be h264")
    if video_info.get("video.pix_fmt") != "yuv420p":
        errors.append("video.front pix_fmt should be yuv420p")

    episodes = _read_jsonl(meta / "episodes.jsonl")
    tasks = _read_jsonl(meta / "tasks.jsonl")
    if len(tasks) < len(episodes):
        errors.append(f"tasks.jsonl has fewer rows ({len(tasks)}) than episodes ({len(episodes)})")
    for ep in episodes:
        episode_index = int(ep["episode_index"])
        chunk = episode_index // int(info.get("chunks_size", 1000))
        parquet_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
        video_path = root / info["video_path"].format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key="video.front",
        )
        if not parquet_path.exists():
            errors.append(f"missing parquet for episode {episode_index}: {parquet_path}")
            continue
        if not video_path.exists():
            errors.append(f"missing video for episode {episode_index}: {video_path}")
        else:
            errors.extend(_video_probe_errors(video_path, episode_index))
        df = pd.read_parquet(parquet_path)
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            errors.append(f"episode {episode_index} missing columns: {missing}")
            continue
        if len(df) != int(ep.get("length", -1)):
            errors.append(f"episode {episode_index} length mismatch parquet={len(df)} meta={ep.get('length')}")
        if len(df) == 0:
            errors.append(f"episode {episode_index} is empty")
            continue
        for col, width in (("observation.state", 7), ("action", 7), ("annotation.human.action.task_description", 1)):
            got = len(df[col].iloc[0])
            if got != width:
                errors.append(f"episode {episode_index} {col} width {got}, expected {width}")
        if float(df["timestamp"].iloc[0]) != 0.0:
            errors.append(f"episode {episode_index} timestamp must start at 0")
        if list(df["frame_index"].astype(int).to_numpy()) != list(range(len(df))):
            errors.append(f"episode {episode_index} frame_index is not contiguous 0..N-1")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a Go2 collected LeRobot upload-format dataset.")
    parser.add_argument("dataset_root", type=Path)
    args = parser.parse_args()
    errors = validate(args.dataset_root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {args.dataset_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
