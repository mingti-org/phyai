#!/usr/bin/env python3
"""Materialize a rotation-primitive bootstrap dataset.

This script builds a new LeRobot-style dataset root by extracting the initial
pure-rotation segment from existing VLN-CE exp rollouts. The resulting dataset
is useful as a bootstrap for closed-loop rotation training, but it is not a
substitute for a clean Habitat-collected primitive dataset.

The output keeps large assets as symlinks and rewrites only the selected
episode parquet files plus the task/episode metadata needed for loading.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd


STATE_COL = "observation.state"
ACTION_COL = "action"
TASK_COL = "annotation.human.action.task_description"
TASK_INDEX_COL = "task_index"
FRAME_INDEX_COL = "frame_index"
SUMMARY_COL = "extra.cot_summary"


@dataclass(frozen=True)
class PrimitiveEpisode:
    episode_index: int
    task_index: int
    rows_len: int
    total_yaw: float
    primitive_text: str
    source_file: str


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    out = str(text).replace("\n", " ").strip()
    while "  " in out:
        out = out.replace("  ", " ")
    return out


def _read_task_index(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return _read_task_index(value[0])
    try:
        return int(value)
    except Exception:
        return None


def _wrap_deg(value: float) -> float:
    return ((float(value) + 180.0) % 360.0) - 180.0


def _to_vec4(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(v) for v in value[:4]]


def _pure_rotation_transition(
    state_a: Any,
    state_b: Any,
    action: Any | None = None,
    trans_eps: float = 1e-3,
    yaw_eps: float = 1e-2,
    action_trans_eps: float = 1e-4,
    action_yaw_eps: float = 1e-2,
) -> bool:
    a = _to_vec4(state_a)
    b = _to_vec4(state_b)
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    dyaw = _wrap_deg(b[3] - a[3])
    if math.sqrt(dx * dx + dy * dy + dz * dz) > trans_eps:
        return False
    if abs(dyaw) < yaw_eps:
        return False
    if action is not None:
        act = _to_vec4(action)
        if math.sqrt(act[0] * act[0] + act[1] * act[1] + act[2] * act[2]) > action_trans_eps:
            return False
        if abs(act[3]) < action_yaw_eps:
            return False
    return True


def _direction_from_yaw(total_yaw: float) -> str:
    if abs(total_yaw) >= 150.0:
        return "turn around"
    return "turn left" if total_yaw > 0 else "turn right"


def _primitive_target(total_yaw: float, min_deg: int, max_deg: int) -> int:
    deg = int(round(abs(total_yaw) / 15.0) * 15)
    deg = max(min_deg, deg)
    deg = min(max_deg, deg)
    if abs(total_yaw) >= 150.0:
        return max(180, deg)
    return deg


def _format_progress(direction: str, progress_deg: int) -> str:
    if progress_deg <= 0:
        if direction == "turn around":
            return "started turning around."
        return f"started turning {'left' if direction == 'turn left' else 'right'}."
    if direction == "turn around":
        return f"turned around about {progress_deg} degrees."
    return f"turned {'left' if direction == 'turn left' else 'right'} about {progress_deg} degrees."


def _format_remaining(direction: str, remaining_deg: int) -> str:
    if remaining_deg <= 0:
        return "complete the rotation and stop."
    if direction == "turn around":
        return f"continue turning around about {remaining_deg} degrees."
    return f"continue turning {'left' if direction == 'turn left' else 'right'} about {remaining_deg} degrees."


def _summary_text(direction: str, progress_deg: int, remaining_deg: int, stop_allowed: bool) -> str:
    return (
        "Task scope: rotation primitive\n"
        f"Progress so far: {_format_progress(direction, progress_deg)}\n"
        f"Remaining task: {_format_remaining(direction, remaining_deg)}\n"
        f"Stop allowed now: {'yes' if stop_allowed else 'no'}"
    )


def _canonical_task(direction: str, target_deg: int) -> str:
    if direction == "turn around":
        return "Turn around about 180 degrees."
    return f"{direction.capitalize()} about {target_deg} degrees."


def _load_tasks(path: Path) -> dict[int, str]:
    tasks: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tasks[int(rec["task_index"])] = _clean_text(rec.get("task", ""))
    return tasks


def _load_jsonl_map(path: Path, key_name: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec[key_name])] = rec
    return out


def _episode_initial_segment_info(
    parquet_path: Path,
    min_segment_steps: int,
    min_total_yaw_deg: int,
    max_total_yaw_deg: int,
) -> PrimitiveEpisode | None:
    df = pd.read_parquet(parquet_path, columns=[STATE_COL, ACTION_COL, TASK_INDEX_COL, FRAME_INDEX_COL])
    if len(df) < min_segment_steps + 1:
        return None

    segment_end = -1
    for row_idx in range(len(df) - 1):
        action = df[ACTION_COL].iloc[row_idx] if ACTION_COL in df.columns else None
        if not _pure_rotation_transition(df[STATE_COL].iloc[row_idx], df[STATE_COL].iloc[row_idx + 1], action):
            break
        segment_end = row_idx

    if segment_end + 1 < min_segment_steps:
        return None
    if segment_end + 1 >= len(df):
        return None

    start = _to_vec4(df[STATE_COL].iloc[0])
    target = _to_vec4(df[STATE_COL].iloc[segment_end + 1])
    total_yaw = _wrap_deg(target[3] - start[3])
    target_deg = _primitive_target(total_yaw, min_total_yaw_deg, max_total_yaw_deg)
    if target_deg < min_total_yaw_deg:
        return None

    direction = _direction_from_yaw(total_yaw)
    primitive_text = _canonical_task(direction, target_deg)
    task_index = _read_task_index(df[TASK_INDEX_COL].iloc[0]) if TASK_INDEX_COL in df.columns else None
    if task_index is None:
        return None

    episode_index = int(df["episode_index"].iloc[0]) if "episode_index" in df.columns else int(parquet_path.stem.split("_")[-1])
    return PrimitiveEpisode(
        episode_index=episode_index,
        task_index=task_index,
        # Include the state reached after the final rotation action. That final
        # row is rewritten to a terminal stop action so horizon clipping does
        # not repeat the last turn forever.
        rows_len=int(segment_end + 2),
        total_yaw=float(total_yaw),
        primitive_text=primitive_text,
        source_file=str(parquet_path),
    )


def _filtered_summary_series(
    df: pd.DataFrame,
    rows_len: int,
    total_yaw: float,
    min_total_yaw_deg: int,
    max_total_yaw_deg: int,
) -> list[str]:
    direction = _direction_from_yaw(total_yaw)
    target_deg = _primitive_target(total_yaw, min_total_yaw_deg, max_total_yaw_deg)
    summaries: list[str] = []
    start_yaw = _to_vec4(df[STATE_COL].iloc[0])[3]
    for row_idx in range(rows_len):
        curr_yaw = _to_vec4(df[STATE_COL].iloc[row_idx])[3]
        progress = int(round(abs(_wrap_deg(curr_yaw - start_yaw)) / 15.0) * 15)
        progress = min(progress, target_deg)
        remaining = max(0, target_deg - progress)
        stop_allowed = row_idx == rows_len - 1 or remaining <= 0
        summaries.append(_summary_text(direction, progress, remaining, stop_allowed))
    return summaries


def _rewrite_rotation_actions(df: pd.DataFrame, total_yaw: float) -> pd.DataFrame:
    if ACTION_COL not in df.columns or len(df) == 0:
        return df
    start_yaw = _to_vec4(df[STATE_COL].iloc[0])[3]
    target_yaw = start_yaw + float(total_yaw)
    rewritten: list[list[float]] = []
    for row_idx, value in enumerate(df[ACTION_COL].tolist()):
        if hasattr(value, "tolist"):
            value = value.tolist()
        values = [float(v) for v in value]
        if len(values) < 8:
            values = values + [0.0] * (8 - len(values))
        curr_yaw = _to_vec4(df[STATE_COL].iloc[row_idx])[3]
        remaining_yaw = _wrap_deg(target_yaw - curr_yaw)
        # Keep the supervised one-step delta in the first four dimensions, but
        # make the understander goal dimensions a pure remaining-rotation target.
        values[4:8] = [0.0, 0.0, 0.0, remaining_yaw]
        if row_idx == len(df) - 1:
            values = [0.0] * len(values)
        rewritten.append(values)
    df[ACTION_COL] = rewritten
    return df


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.symlink_to(os.path.relpath(src, dst.parent))


def _materialize_dataset(
    src_dataset: Path,
    dst_dataset: Path,
    min_segment_steps: int,
    min_total_yaw_deg: int,
    max_total_yaw_deg: int,
    limit_files: int,
    workers: int,
    overwrite: bool,
) -> dict[str, Any]:
    if dst_dataset.exists() and overwrite:
        shutil.rmtree(dst_dataset)
    dst_dataset.mkdir(parents=True, exist_ok=True)

    meta = src_dataset / "meta"
    dst_meta = dst_dataset / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)

    episodes = _load_jsonl_map(meta / "episodes.jsonl", "episode_index")
    episodes_extras = _load_jsonl_map(meta / "episodes_extras.jsonl", "episode_index")
    episodes_stats = _load_jsonl_map(meta / "episodes_stats.jsonl", "episode_index")

    files = sorted((src_dataset / "data").glob("chunk-*/*.parquet"))
    if limit_files > 0:
        files = files[:limit_files]

    selected: list[PrimitiveEpisode] = []
    worker = partial(
        _episode_initial_segment_info,
        min_segment_steps=min_segment_steps,
        min_total_yaw_deg=min_total_yaw_deg,
        max_total_yaw_deg=max_total_yaw_deg,
    )
    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for idx, item in enumerate(executor.map(worker, files, chunksize=64), 1):
            if item is not None:
                selected.append(item)
            if idx % 500 == 0 or idx == len(files):
                print(f"[{src_dataset.name}] scanned {idx}/{len(files)} files, selected={len(selected)}")

    selected.sort(key=lambda x: x.episode_index)
    selected_task_indices = {item.task_index for item in selected}
    selected_episode_indices = {item.episode_index for item in selected}

    print(f"[{src_dataset.name}] selected episodes: {len(selected)}")

    if not selected:
        return {
            "dataset": src_dataset.name,
            "selected": 0,
            "frames": 0,
        }

    data_out = dst_dataset / "data"
    data_out.mkdir(parents=True, exist_ok=True)

    file_list = [Path(item.source_file) for item in selected]
    if limit_files > 0:
        file_list = file_list[:limit_files]

    # Rebuild tasks / episodes metadata.
    new_tasks: list[dict[str, Any]] = []
    new_episodes: list[dict[str, Any]] = []
    new_episodes_extras: list[dict[str, Any]] = []
    new_episodes_stats: list[dict[str, Any]] = []
    total_frames = 0

    for new_task_index, item in enumerate(selected):
        src_parquet = Path(item.source_file)
        rel = src_parquet.relative_to(src_dataset / "data")
        dst_parquet = data_out / rel
        dst_parquet.parent.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(src_parquet)
        segment_df = df.iloc[: item.rows_len].copy()
        if TASK_INDEX_COL in segment_df.columns:
            segment_df[TASK_INDEX_COL] = int(new_task_index)
        if TASK_COL in segment_df.columns:
            segment_df[TASK_COL] = [[int(new_task_index)] for _ in range(len(segment_df))]
        segment_df[SUMMARY_COL] = _filtered_summary_series(
            segment_df,
            item.rows_len,
            item.total_yaw,
            min_total_yaw_deg,
            max_total_yaw_deg,
        )
        segment_df = _rewrite_rotation_actions(segment_df, item.total_yaw)
        segment_df.to_parquet(dst_parquet, index=False)
        total_frames += len(segment_df)

        new_tasks.append(
            {
                "task_index": int(new_task_index),
                "task": _canonical_task(_direction_from_yaw(item.total_yaw), _primitive_target(item.total_yaw, min_total_yaw_deg, max_total_yaw_deg)),
            }
        )

        episode_meta = dict(episodes.get(item.episode_index, {}))
        episode_meta["episode_index"] = int(item.episode_index)
        episode_meta["tasks"] = [new_tasks[-1]["task"]]
        episode_meta["length"] = int(item.rows_len)
        new_episodes.append(episode_meta)

        extra_meta = dict(episodes_extras.get(item.episode_index, {"episode_index": int(item.episode_index)}))
        extra_meta["episode_index"] = int(item.episode_index)
        new_episodes_extras.append(extra_meta)

        stats_meta = dict(episodes_stats.get(item.episode_index, {"episode_index": int(item.episode_index)}))
        stats_meta["episode_index"] = int(item.episode_index)
        new_episodes_stats.append(stats_meta)

    # Keep only the files that were selected; the rest are simply absent.
    # Large shared assets stay as symlinks.
    _symlink(src_dataset / "videos", dst_dataset / "videos")

    # Rebuild selected metadata files.
    _write_jsonl(dst_meta / "tasks.jsonl", sorted(new_tasks, key=lambda x: x["task_index"]))
    _write_jsonl(dst_meta / "episodes.jsonl", sorted(new_episodes, key=lambda x: x["episode_index"]))
    _write_jsonl(dst_meta / "episodes_extras.jsonl", sorted(new_episodes_extras, key=lambda x: x["episode_index"]))
    _write_jsonl(dst_meta / "episodes_stats.jsonl", sorted(new_episodes_stats, key=lambda x: x["episode_index"]))

    # Copy static metadata and leave normalization stats untouched for the bootstrap.
    for name in [
        "modality.json",
        "relative_pose.json",
        "traj_stats.json",
        "stats.json",
        "post_transform_action_stats.json",
        "post_transform_action_stats.json.lock",
    ]:
        src_file = meta / name
        if src_file.exists():
            _symlink(src_file, dst_meta / name)

    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    info["total_episodes"] = len(new_episodes)
    info["total_frames"] = total_frames
    info["total_tasks"] = len(new_tasks)
    info["total_videos"] = len(new_episodes)
    info["total_chunks"] = len({Path(item.source_file).parent.name for item in selected})
    (dst_meta / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "dataset": src_dataset.name,
        "source": str(src_dataset),
        "destination": str(dst_dataset),
        "selected_episodes": len(new_episodes),
        "selected_tasks": len(new_tasks),
        "selected_frames": total_frames,
        "generated_task_indices": len(new_tasks),
        "source_task_indices": len(selected_task_indices),
        "unique_episode_indices": len(selected_episode_indices),
    }
    (dst_dataset / "rotation_primitives_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src_root",
        type=Path,
        default=Path("datasets/InternData-N1/exp"),
        help="Source exp root containing VLN-CE-r2r / VLN-CE-rxr.",
    )
    parser.add_argument(
        "--dst_root",
        type=Path,
        default=Path("datasets/InternData-N1/rotation_primitives_v1"),
        help="Destination root for the materialized bootstrap dataset.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["VLN-CE-r2r", "VLN-CE-rxr"],
        help="Dataset subdirectories to materialize.",
    )
    parser.add_argument("--min_segment_steps", type=int, default=3)
    parser.add_argument("--min_total_yaw_deg", type=int, default=30)
    parser.add_argument("--max_total_yaw_deg", type=int, default=180)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit_files", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports: list[dict[str, Any]] = []
    args.dst_root.mkdir(parents=True, exist_ok=True)

    for dataset_name in args.datasets:
        src_dataset = args.src_root / dataset_name
        dst_dataset = args.dst_root / dataset_name
        if not src_dataset.exists():
            raise FileNotFoundError(src_dataset)
        report = _materialize_dataset(
            src_dataset=src_dataset,
            dst_dataset=dst_dataset,
            min_segment_steps=args.min_segment_steps,
            min_total_yaw_deg=args.min_total_yaw_deg,
            max_total_yaw_deg=args.max_total_yaw_deg,
            limit_files=args.limit_files,
            workers=args.workers,
            overwrite=args.overwrite,
        )
        reports.append(report)

    (args.dst_root / "rotation_primitives_report.json").write_text(
        json.dumps({"datasets": reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    readme = (
        "# rotation_primitives_v1\n\n"
        "Bootstrap rotation-primitive dataset materialized from existing VLN-CE exp rollouts.\n\n"
        "This version extracts the initial pure-rotation segment of each selected episode and rewrites the task text into a canonical rotation primitive.\n"
        "It is useful for debugging and warm-starting rotation control, but the final clean version should still be collected directly in Habitat.\n"
    )
    (args.dst_root / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"datasets": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
