#!/usr/bin/env python3
"""Materialize progress-style extra.cot_summary labels for VLN-CE datasets.

The script creates a new LeRobot-style dataset directory. It rewrites only
data/*.parquet so that extra.cot_summary contains a structured progress state,
and symlinks large unchanged assets such as videos.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


SUMMARY_COL = "extra.cot_summary"
TASK_COL = "annotation.human.action.task_description"
TASK_INDEX_COL = "task_index"
FRAME_INDEX_COL = "frame_index"


@dataclass(frozen=True)
class SubTask:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class TaskInfo:
    task_index: int
    full_task: str
    sub_tasks: tuple[SubTask, ...]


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


def _parse_task_payload(raw: Any) -> tuple[str, tuple[SubTask, ...]]:
    text = _clean_text(raw)
    if not text:
        return "", ()
    if not text.startswith("{"):
        return text, ()

    try:
        payload = json.loads(text)
    except Exception:
        return text, ()
    if not isinstance(payload, dict):
        return text, ()

    full_task = _clean_text(payload.get("task", text))
    sub_tasks: list[SubTask] = []
    for item in payload.get("sub_tasks", []) or []:
        if not isinstance(item, dict):
            continue
        rng = item.get("range")
        task = _clean_text(item.get("task", ""))
        if (
            isinstance(rng, list)
            and len(rng) == 2
            and all(isinstance(v, int) for v in rng)
            and task
        ):
            start, end = int(rng[0]), int(rng[1])
            if end < start:
                start, end = end, start
            sub_tasks.append(SubTask(start=start, end=end, text=task))
    return full_task, tuple(sub_tasks)


def load_tasks(path: Path) -> dict[int, TaskInfo]:
    tasks: dict[int, TaskInfo] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            task_index = int(rec["task_index"])
            full_task, sub_tasks = _parse_task_payload(rec.get("task", ""))
            tasks[task_index] = TaskInfo(
                task_index=task_index,
                full_task=full_task,
                sub_tasks=sub_tasks,
            )
    return tasks


def _format_summary(scope: str, progress: str, remaining: str, stop_allowed: bool) -> str:
    progress = _clean_text(progress) or "none"
    remaining = _clean_text(remaining) or "continue following the instruction."
    return (
        f"Task scope: {scope}\n"
        f"Progress so far: {progress}\n"
        f"Remaining task: {remaining}\n"
        f"Stop allowed now: {'yes' if stop_allowed else 'no'}"
    )


def _subtask_for_step(sub_tasks: tuple[SubTask, ...], step: int) -> tuple[int, SubTask] | tuple[None, None]:
    for idx, subtask in enumerate(sub_tasks):
        if subtask.start <= step <= subtask.end:
            return idx, subtask
    for idx, subtask in enumerate(sub_tasks):
        if step < subtask.start:
            return idx, subtask
    if sub_tasks:
        return len(sub_tasks) - 1, sub_tasks[-1]
    return None, None


def make_full_summary(info: TaskInfo, step: int, episode_len: int) -> str:
    sub_tasks = info.sub_tasks
    if not sub_tasks:
        margin = min(3, max(1, math.ceil(0.08 * max(episode_len, 1))))
        stop_allowed = step >= max(0, episode_len - margin)
        progress = "none" if step == 0 else "made progress along the instruction."
        remaining = info.full_task or "continue following the instruction."
        return _format_summary("full instruction", progress, remaining, stop_allowed)

    completed = [s.text for s in sub_tasks if s.end < step]
    remaining_items = [s.text for s in sub_tasks if s.end >= step]
    final_end = max(max(s.end for s in sub_tasks), episode_len - 1)
    margin = min(3, max(1, math.ceil(0.08 * max(episode_len, 1))))
    stop_allowed = step >= max(0, final_end - margin)

    progress = "none" if not completed else "completed: " + " Then ".join(completed)
    if remaining_items:
        remaining = " Then ".join(remaining_items)
    elif stop_allowed:
        remaining = "stop at the final target if the current observation confirms it."
    else:
        remaining = info.full_task or "continue following the instruction."
    return _format_summary("full instruction", progress, remaining, stop_allowed)


def make_segmented_summary(info: TaskInfo, step: int) -> str:
    sub_tasks = info.sub_tasks
    idx, subtask = _subtask_for_step(sub_tasks, step)
    if subtask is None:
        return _format_summary(
            "current sub-task",
            "none" if step == 0 else "made progress on the current sub-task.",
            info.full_task or "continue following the current sub-task.",
            False,
        )

    length = max(1, subtask.end - subtask.start)
    local_progress = (step - subtask.start) / length
    margin = min(2, max(1, math.ceil(0.1 * length)))
    stop_allowed = step >= subtask.end - margin

    if step <= subtask.start:
        progress = "none"
        remaining = subtask.text
        stop_allowed = False
    elif local_progress < 0.75:
        progress = "partially completed the current sub-task."
        remaining = "continue: " + subtask.text
    elif not stop_allowed:
        progress = "mostly completed the current sub-task."
        remaining = "finish: " + subtask.text
    else:
        progress = "completed or nearly completed the current sub-task: " + subtask.text
        remaining = "stop at the current sub-task target if the current observation confirms it."

    return _format_summary("current sub-task", progress, remaining, stop_allowed)


def _relative_to_data(path: Path, data_root: Path) -> Path:
    return path.relative_to(data_root)


def process_parquet(
    src_file: str,
    src_data_root: str,
    dst_data_root: str,
    mode: str,
    task_records: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    src_path = Path(src_file)
    rel = _relative_to_data(src_path, Path(src_data_root))
    dst_path = Path(dst_data_root) / rel
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = {
        int(k): TaskInfo(
            task_index=int(v["task_index"]),
            full_task=v["full_task"],
            sub_tasks=tuple(SubTask(**item) for item in v["sub_tasks"]),
        )
        for k, v in task_records.items()
    }

    df = pd.read_parquet(src_path)
    if SUMMARY_COL not in df.columns:
        df[SUMMARY_COL] = ""

    task_indices = df[TASK_INDEX_COL] if TASK_INDEX_COL in df.columns else df[TASK_COL]
    frame_indices = df[FRAME_INDEX_COL] if FRAME_INDEX_COL in df.columns else range(len(df))
    episode_len = len(df)
    summaries: list[str] = []
    missing_task_count = 0
    stop_yes_count = 0

    for row_idx, (task_value, frame_value) in enumerate(zip(task_indices, frame_indices)):
        task_index = _read_task_index(task_value)
        if task_index is None:
            task_index = _read_task_index(df[TASK_COL].iloc[row_idx]) if TASK_COL in df.columns else None
        info = tasks.get(task_index) if task_index is not None else None
        if info is None:
            missing_task_count += 1
            raw_inst = df[TASK_COL].iloc[row_idx] if TASK_COL in df.columns else ""
            full_task, sub_tasks = _parse_task_payload(raw_inst)
            info = TaskInfo(
                task_index=task_index if task_index is not None else -1,
                full_task=full_task,
                sub_tasks=sub_tasks,
            )

        try:
            step = int(frame_value)
        except Exception:
            step = row_idx

        if mode == "full":
            summary = make_full_summary(info, step=step, episode_len=episode_len)
        elif mode == "segmented":
            summary = make_segmented_summary(info, step=step)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        if summary.rstrip().endswith("yes"):
            stop_yes_count += 1
        summaries.append(summary)

    df[SUMMARY_COL] = summaries
    df.to_parquet(dst_path, index=False)

    return {
        "file": str(src_path),
        "rows": int(episode_len),
        "missing_task_rows": int(missing_task_count),
        "stop_yes_rows": int(stop_yes_count),
    }


def _task_records_for_workers(tasks: dict[int, TaskInfo]) -> dict[int, dict[str, Any]]:
    return {
        idx: {
            "task_index": info.task_index,
            "full_task": info.full_task,
            "sub_tasks": [
                {"start": sub.start, "end": sub.end, "text": sub.text}
                for sub in info.sub_tasks
            ],
        }
        for idx, info in tasks.items()
    }


def symlink_or_copy_meta(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    src_meta = src / "meta"
    dst_meta = dst / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_meta.iterdir()):
        target = dst_meta / item.name
        if target.exists() or target.is_symlink():
            continue
        os.symlink(os.path.relpath(item, target.parent), target)

    videos = dst / "videos"
    if not videos.exists() and not videos.is_symlink():
        os.symlink(os.path.relpath(src / "videos", dst), videos)


def write_report(dst: Path, args: argparse.Namespace, file_reports: list[dict[str, Any]]) -> None:
    total_rows = sum(int(r["rows"]) for r in file_reports)
    stop_yes_rows = sum(int(r["stop_yes_rows"]) for r in file_reports)
    missing_task_rows = sum(int(r["missing_task_rows"]) for r in file_reports)
    report = {
        "src": str(args.src),
        "dst": str(args.dst),
        "mode": args.mode,
        "llm_mode": args.llm_mode,
        "files": len(file_reports),
        "rows": total_rows,
        "stop_yes_rows": stop_yes_rows,
        "stop_yes_ratio": stop_yes_rows / total_rows if total_rows else 0.0,
        "missing_task_rows": missing_task_rows,
    }
    (dst / "annotation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.llm_mode != "none":
        raise NotImplementedError(
            "Only --llm_mode none is implemented in this materializer. "
            "Use the rule-based version first; add LLM rewrite after validation."
        )
    if not args.src.exists():
        raise FileNotFoundError(args.src)
    if not (args.src / "data").exists():
        raise FileNotFoundError(args.src / "data")
    if not (args.src / "meta" / "tasks.jsonl").exists():
        raise FileNotFoundError(args.src / "meta" / "tasks.jsonl")
    if args.dst.exists() and not args.overwrite:
        raise FileExistsError(f"Destination exists: {args.dst}. Pass --overwrite to replace it.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--mode", choices=["segmented", "full"], required=True)
    parser.add_argument("--seg_meta", type=Path, default=None)
    parser.add_argument("--llm_mode", choices=["none", "rewrite", "repair"], default="none")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit_files", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)

    if args.overwrite and args.dst.exists():
        shutil.rmtree(args.dst)

    task_path = args.seg_meta if args.seg_meta is not None else args.src / "meta" / "tasks.jsonl"
    tasks = load_tasks(task_path)
    task_records = _task_records_for_workers(tasks)

    symlink_or_copy_meta(args.src, args.dst)
    src_data_root = args.src / "data"
    dst_data_root = args.dst / "data"
    files = sorted(src_data_root.glob("chunk-*/*.parquet"))
    if args.limit_files > 0:
        files = files[: args.limit_files]

    print(f"Source: {args.src}")
    print(f"Destination: {args.dst}")
    print(f"Mode: {args.mode}")
    print(f"Tasks: {len(tasks)} from {task_path}")
    print(f"Parquet files: {len(files)}")

    reports: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                process_parquet,
                str(path),
                str(src_data_root),
                str(dst_data_root),
                args.mode,
                task_records,
            )
            for path in files
        ]
        for idx, future in enumerate(as_completed(futures), 1):
            reports.append(future.result())
            if idx % 500 == 0 or idx == len(futures):
                rows = sum(int(r["rows"]) for r in reports)
                print(f"Processed {idx}/{len(futures)} files, rows={rows}")

    write_report(args.dst, args, reports)
    print(f"Wrote report: {args.dst / 'annotation_report.json'}")


if __name__ == "__main__":
    main()
