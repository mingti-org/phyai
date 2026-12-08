#!/usr/bin/env python3
"""为单任务 LeRobot v3 数据集注入 prompt，并校验 task_index 映射。"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq


@dataclass(frozen=True)
class DatasetFiles:
    root: Path
    tasks: Path
    episodes: tuple[Path, ...]
    data: tuple[Path, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="LeRobot v3 数据集根目录。")
    parser.add_argument("--prompt", help="要写入的单任务 prompt。")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="只校验现有映射；传 --prompt 时还会校验文本是否完全一致。",
    )
    return parser.parse_args()


def discover_files(root: Path) -> DatasetFiles:
    root = root.expanduser().resolve()
    tasks = root / "meta" / "tasks.parquet"
    episodes = tuple(sorted((root / "meta" / "episodes").rglob("*.parquet")))
    data = tuple(sorted((root / "data").rglob("*.parquet")))

    if not tasks.is_file():
        raise FileNotFoundError(f"Missing task table: {tasks}")
    if not episodes:
        raise FileNotFoundError(f"No episode metadata parquet files under {root / 'meta/episodes'}")
    if not data:
        raise FileNotFoundError(f"No frame parquet files under {root / 'data'}")
    return DatasetFiles(root=root, tasks=tasks, episodes=episodes, data=data)


def load_single_task_table(path: Path) -> tuple[pd.DataFrame, str]:
    tasks = pd.read_parquet(path)
    if len(tasks) != 1 or "task_index" not in tasks.columns:
        raise ValueError(f"{path}: expected exactly one row with a task_index column")
    if int(tasks.iloc[0]["task_index"]) != 0:
        raise ValueError(f"{path}: single-task injection requires task_index=0")

    if tasks.index.name == "task":
        prompt = str(tasks.index[0])
    elif "task" in tasks.columns:
        prompt = str(tasks.iloc[0]["task"])
    else:
        raise ValueError(f"{path}: expected task text as the index or a task column")
    return tasks, prompt


def load_episode_tables(files: DatasetFiles) -> list[tuple[Path, pd.DataFrame]]:
    tables: list[tuple[Path, pd.DataFrame]] = []
    for path in files.episodes:
        episodes = pd.read_parquet(path)
        if "tasks" not in episodes.columns:
            raise ValueError(f"{path}: missing tasks column")
        tables.append((path, episodes))
    return tables


def frame_task_indices(files: DatasetFiles) -> set[int]:
    values: set[int] = set()
    for path in files.data:
        schema = pq.read_schema(path)
        if "task_index" not in schema.names:
            raise ValueError(f"{path}: missing task_index column")
        table = pq.read_table(path, columns=["task_index"])
        values.update(int(value) for value in pc.unique(table["task_index"]).to_pylist())
    return values


def episode_task_values(tables: list[tuple[Path, pd.DataFrame]]) -> set[tuple[str, ...]]:
    values: set[tuple[str, ...]] = set()
    for path, episodes in tables:
        for row in episodes["tasks"]:
            if row is None:
                raise ValueError(f"{path}: found null episode tasks")
            values.add(tuple(str(value) for value in row))
    return values


def verify(
    files: DatasetFiles,
    expected_prompt: str | None = None,
    episode_tables: list[tuple[Path, pd.DataFrame]] | None = None,
) -> str:
    _, prompt = load_single_task_table(files.tasks)
    frame_indices = frame_task_indices(files)
    if frame_indices != {0}:
        raise ValueError(
            f"Single-task injection requires every frame to use task_index=0; found {sorted(frame_indices)}"
        )

    tables = episode_tables if episode_tables is not None else load_episode_tables(files)
    episode_tasks = episode_task_values(tables)
    if episode_tasks != {(prompt,)}:
        raise ValueError(
            "Episode task text does not match meta/tasks.parquet: "
            f"task={prompt!r}, episode_tasks={sorted(episode_tasks)!r}"
        )
    if expected_prompt is not None and prompt != expected_prompt:
        raise ValueError(f"Prompt mismatch: expected {expected_prompt!r}, found {prompt!r}")

    print(f"Dataset: {files.root}")
    print(f"Prompt: {prompt!r}")
    print("Frame task_index values: [0]")
    print(f"Episode metadata files: {len(files.episodes)}")
    print("Prompt validation: OK")
    return prompt


def write_parquet_atomic(frame: pd.DataFrame, path: Path, *, index: bool | None) -> None:
    temporary = path.with_name(f".{path.name}.prompt-tmp-{os.getpid()}")
    try:
        frame.to_parquet(temporary, index=index)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def backup_metadata(files: DatasetFiles) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    backup_root = files.root / "meta" / "prompt_backups" / stamp
    backup_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(files.tasks, backup_root / "tasks.parquet")
    for source in files.episodes:
        relative = source.relative_to(files.root / "meta" / "episodes")
        destination = backup_root / "episodes" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return backup_root


def inject_prompt(files: DatasetFiles, prompt: str) -> None:
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty")

    tasks, _ = load_single_task_table(files.tasks)
    tables = load_episode_tables(files)
    indices = frame_task_indices(files)
    if indices != {0}:
        raise ValueError(
            f"Single-task injection requires every frame to use task_index=0; found {sorted(indices)}"
        )

    backup_root = backup_metadata(files)

    if tasks.index.name == "task":
        tasks.index = pd.Index([prompt], name="task")
    else:
        tasks.loc[:, "task"] = prompt
    write_parquet_atomic(tasks, files.tasks, index=None)

    for path, episodes in tables:
        episodes.loc[:, "tasks"] = pd.Series(
            [[prompt] for _ in range(len(episodes))],
            index=episodes.index,
            dtype=object,
        )
        write_parquet_atomic(episodes, path, index=False)

    verify(files, expected_prompt=prompt)
    print(f"Metadata backup: {backup_root}")


def main() -> int:
    args = parse_args()
    files = discover_files(args.dataset)
    prompt = args.prompt.strip() if args.prompt is not None else None

    if args.verify_only:
        verify(files, expected_prompt=prompt)
        return 0
    if prompt is None:
        raise ValueError("--prompt is required unless --verify-only is used")

    inject_prompt(files, prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
