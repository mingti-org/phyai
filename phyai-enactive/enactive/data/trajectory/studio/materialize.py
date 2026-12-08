"""Materialize a Studio annotation overlay as a new LeRobot v3 dataset."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any

import av
import imageio_ffmpeg
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .source import LeRobotStudioSource


def materialize_lerobot_v3_episode(
    source: LeRobotStudioSource,
    episode_index: int,
    annotation: dict[str, Any],
    output_root: str | Path,
) -> Path:
    """Write one cropped, semantically-labelled episode without touching its source."""
    if source.version_major != 3:
        raise ValueError("Studio materialization currently requires a LeRobot v3 source")
    bundle = source.materialization_assets(int(episode_index))
    crop = annotation["crop"]
    start = int(crop["start_frame"])
    end = int(crop["end_frame"])
    length = end - start + 1
    if length <= 0:
        raise ValueError("Crop range is empty")
    task = str(annotation.get("task") or "").strip()
    if not task:
        raise ValueError("A non-empty episode task is required before materialization")

    task_labels, task_indices = _semantic_task_indices(annotation, start=start, end=end, fallback_task=task)
    destination = _destination_path(
        Path(output_root).expanduser().resolve(),
        source.root.name,
        bundle.view.episode_id,
        int(annotation.get("revision", 0)),
    )
    if destination.exists():
        raise FileExistsError(f"Curated dataset already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    ) as staging:
        temporary = Path(staging) / "dataset"
        _write_materialized_dataset(
            source,
            bundle,
            annotation,
            temporary,
            start=start,
            end=end,
            length=length,
            episode_task=task,
            task_labels=task_labels,
            task_indices=task_indices,
        )
        os.replace(temporary, destination)
    return destination


def _write_materialized_dataset(
    source: LeRobotStudioSource,
    bundle: Any,
    annotation: dict[str, Any],
    root: Path,
    *,
    start: int,
    end: int,
    length: int,
    episode_task: str,
    task_labels: list[str],
    task_indices: list[int],
) -> None:
    data_dir = root / "data" / "chunk-000"
    episode_meta_dir = root / "meta" / "episodes" / "chunk-000"
    data_dir.mkdir(parents=True)
    episode_meta_dir.mkdir(parents=True)

    table = bundle.table.slice(start, length)
    table = _replace_column(table, "timestamp", np.arange(length, dtype=np.float32) / float(source.fps))
    table = _replace_column(table, "frame_index", np.arange(length, dtype=np.int64))
    table = _replace_column(table, "episode_index", np.zeros(length, dtype=np.int64))
    table = _replace_column(table, "index", np.arange(length, dtype=np.int64))
    table = _replace_column(table, "task_index", np.asarray(task_indices, dtype=np.int64))
    pq.write_table(table, data_dir / "file-000.parquet", compression="zstd")

    video_rows: dict[str, Any] = {}
    for camera in bundle.view.cameras:
        if camera.source_kind != "video":
            raise ValueError(
                f"Materialization requires video-backed cameras; {camera.key!r} is {camera.source_kind!r}"
            )
        source_path = bundle.video_paths[camera.key]
        output_path = root / "videos" / camera.key / "chunk-000" / "file-000.mp4"
        source_offset = int(bundle.video_frame_offsets.get(camera.key, 0))
        _slice_video(
            source_path,
            output_path,
            start_frame=source_offset + start,
            end_frame=source_offset + end,
            fps=float(source.fps),
        )
        prefix = f"videos/{camera.key}"
        video_rows.update(
            {
                f"{prefix}/chunk_index": 0,
                f"{prefix}/file_index": 0,
                f"{prefix}/from_timestamp": 0.0,
                f"{prefix}/to_timestamp": length / float(source.fps),
            }
        )

    episode_row = {
        "episode_index": 0,
        "task": episode_task,
        "tasks": task_labels,
        "length": length,
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": length,
        **video_rows,
    }
    pq.write_table(pa.Table.from_pylist([episode_row]), episode_meta_dir / "file-000.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(
            [{"task_index": index, "task": label} for index, label in enumerate(task_labels)]
        ),
        root / "meta" / "tasks.parquet",
        compression="zstd",
    )

    info = deepcopy(source.info)
    info.update(
        {
            "codebase_version": "v3.0",
            "total_episodes": 1,
            "total_frames": length,
            "total_tasks": len(task_labels),
            "total_videos": len(bundle.view.cameras),
            "total_chunks": 1,
            "splits": {"train": "0:1"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        }
    )
    _write_json(root / "meta" / "info.json", info)
    _write_json(root / "meta" / "stats.json", _table_stats(table))
    _write_json(root / "meta" / "studio_annotation.json", annotation)
    _write_json(
        root / "meta" / "materialization.json",
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset": str(source.root),
            "source_episode_index": int(bundle.actual_episode_index),
            "source_frame_range_inclusive": [start, end],
            "output_frame_count": length,
            "annotation_revision": int(annotation.get("revision", 0)),
            "semantic_tasks": task_labels,
        },
    )


def _semantic_task_indices(
    annotation: dict[str, Any],
    *,
    start: int,
    end: int,
    fallback_task: str,
) -> tuple[list[str], list[int]]:
    subtasks = annotation.get("subtasks") or []
    segments = annotation.get("segments") or []
    if not subtasks and not segments:
        return [fallback_task], [0] * (end - start + 1)
    by_id = {str(item["id"]): str(item.get("label") or "").strip() for item in subtasks}
    if not by_id or any(not label for label in by_id.values()):
        raise ValueError("Every semantic subtask must have a non-empty label")
    labels = list(dict.fromkeys(by_id.values()))
    label_indices = {label: index for index, label in enumerate(labels)}
    assignment = [-1] * (end - start + 1)
    for segment in segments:
        label = by_id.get(str(segment.get("track_id")))
        if label is None:
            raise ValueError(f"Segment {segment.get('id')!r} refers to an unknown subtask")
        lo = max(start, int(segment["start_frame"]))
        hi = min(end, int(segment["end_frame"]))
        if lo > hi:
            continue
        for source_frame in range(lo, hi + 1):
            output_frame = source_frame - start
            if assignment[output_frame] != -1:
                raise ValueError(
                    f"Semantic subtask segments overlap at source frame {source_frame + 1}"
                )
            assignment[output_frame] = label_indices[label]
    missing = [index + start for index, value in enumerate(assignment) if value < 0]
    if missing:
        first = missing[0]
        raise ValueError(
            f"Semantic subtask segments must cover the full crop without gaps; "
            f"first uncovered source frame is {first + 1}"
        )
    used = list(dict.fromkeys(assignment))
    remap = {old_index: new_index for new_index, old_index in enumerate(used)}
    return [labels[index] for index in used], [remap[index] for index in assignment]


def _replace_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    array = pa.array(values)
    if name in table.column_names:
        index = table.schema.get_field_index(name)
        return table.set_column(index, name, array)
    return table.append_column(name, array)


def _slice_video(
    source: Path,
    destination: Path,
    *,
    start_frame: int,
    end_frame: int,
    fps: float,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    frame_count = end_frame - start_frame + 1
    filter_graph = f"trim=start_frame={start_frame}:end_frame={end_frame + 1},setpts=PTS-STARTPTS"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        filter_graph,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{fps:g}",
        "-g",
        str(max(1, round(fps))),
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Video materialization failed for {source.name}: {result.stderr.strip()}")
    with av.open(str(destination)) as container:
        actual = sum(1 for _ in container.decode(video=0))
    if actual != frame_count:
        raise RuntimeError(
            f"Video frame-count mismatch for {source.name}: expected {frame_count}, got {actual}"
        )


def _table_stats(table: pa.Table) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        if key not in table.column_names:
            continue
        values = np.asarray(table[key].to_pylist(), dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        result[key] = {
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0).tolist(),
            "count": [int(values.shape[0])],
            "q01": np.quantile(values, 0.01, axis=0).tolist(),
            "q10": np.quantile(values, 0.10, axis=0).tolist(),
            "q50": np.quantile(values, 0.50, axis=0).tolist(),
            "q90": np.quantile(values, 0.90, axis=0).tolist(),
            "q99": np.quantile(values, 0.99, axis=0).tolist(),
        }
    return result


def _destination_path(root: Path, dataset_name: str, episode_id: str, revision: int) -> Path:
    safe_dataset = "".join(char if char.isalnum() or char in "._-" else "-" for char in dataset_name)
    safe_episode = "".join(char if char.isalnum() or char in "._-" else "-" for char in str(episode_id))
    return root / f"{safe_dataset}__episode-{safe_episode}__r{revision}"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


__all__ = ["materialize_lerobot_v3_episode"]
