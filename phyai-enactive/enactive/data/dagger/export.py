from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enactive.data.vla import (
    trajectory_storage_executions,
    detect_trajectory_storage_execution,
)
from enactive.core.geometry.coordinate import relative_pose_4d
from enactive.core.common.video_codec import transcode_mp4_to_h264

from .replay import resolve_dagger_jsonl
from .record_io import append_record, iter_records
from .schema import is_gt_dense_mode
from .utils import to_jsonable


def detect_demonstration_dataset_format(path: Path | None) -> str:
    """Best-effort execution detection for a demonstration dataset root/config."""
    return detect_trajectory_storage_execution(path) or "both"


@dataclass
class DatasetViewWriter:
    """Write lightweight JSONL index views over canonical DAgger records.

    The canonical JSONL remains the source of truth.  These files are not raw
    LeRobot map or sharded sources; use
    :func:`export_sharded_pose_dataset_from_dagger` when a materialized sharded
    LeRobot directory is required.
    """

    root: Path
    dataset_format: str = "both"
    demonstration_dataset: Path | None = None

    def __post_init__(self) -> None:
        fmt = self.dataset_format
        if fmt == "auto":
            fmt = detect_demonstration_dataset_format(self.demonstration_dataset)
        executions = trajectory_storage_executions()
        if fmt not in {"both", "jsonl", *executions}:
            raise ValueError(
                "DAgger dataset_format must be one of: auto, both, jsonl, "
                + ", ".join(executions)
            )
        self.dataset_format = fmt

    def write(self, record: dict[str, Any]) -> None:
        if self.dataset_format == "jsonl":
            return
        targets = list(trajectory_storage_executions()) if self.dataset_format == "both" else [self.dataset_format]
        for execution in targets:
            view_root = self.root / "formats" / execution
            meta_dir = view_root / "meta"
            data_dir = view_root / "data"
            meta_dir.mkdir(parents=True, exist_ok=True)
            data_dir.mkdir(parents=True, exist_ok=True)
            info = {
                "schema": "enactive_dagger_dataset_view_v1",
                "kind": "trajectory",
                "execution": execution,
                "source_schema": record.get("schema", "enactive_dagger_v1"),
                "source_records": os.path.relpath(self.root / "all_samples.jsonl", meta_dir),
                "note": (
                    "Lightweight DAgger JSONL view, not a raw backend dataset. "
                    "Canonical samples/images stay in the parent dagger directory. "
                    "Run `enactive dagger export-sharded-dataset` to materialize a "
                    "LeRobot v2.1 pose-only dataset."
                ),
            }
            with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)
            out_record = {
                "kind": "trajectory",
                "execution": execution,
                "source_schema": record.get("schema", "enactive_dagger_v1"),
                "episode_id": record.get("episode_id"),
                "step_id": record.get("step_id"),
                "instruction": record.get("instruction"),
                "image_path": record.get("image_path"),
                "current_view_image_paths": record.get("current_view_image_paths", {}),
                "understander_image_paths": record.get("understander_image_paths", []),
                "state_xyzyaw": record.get("state_xyzyaw"),
                "teacher_action_chunk": record.get("teacher_action_chunk"),
                **{field: record[field] for field in ("trajectory_representation", "teacher_action_contract") if field in record},
                "student_action_chunk": record.get("student_action_chunk"),
                "intervene_flags": record.get("intervene_flags"),
                "loss_weights": record.get("loss_weights"),
                "label_source": record.get("label_source"),
                "dagger_mode": record.get("dagger_mode"),
                "beta": record.get("beta"),
                "failure_type": record.get("failure_type"),
                "correction_weight": record.get("correction_weight"),
                "source_record": record.get("episode_sample_path"),
            }
            append_record(data_dir / "samples.jsonl", out_record)


def _record_step_id(record: dict[str, Any], fallback: int) -> int:
    try:
        return int(record.get("step_id"))
    except Exception:
        return int(fallback)


def _record_episode_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("episode_id") or ""),
        str(record.get("scene_id") or ""),
        str(record.get("instruction") or ""),
    )


def _is_gt_dense_record(record: dict[str, Any]) -> bool:
    mode = str(record.get("dagger_mode") or "")
    label = str(record.get("label_source") or "").lower()
    # Mode equality goes through the shared authority; label_source values
    # like "habitat_gt_dense" legitimately use substring matching.
    return is_gt_dense_mode(mode) or "gt_dense" in label


def _group_ordered_records(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_key: tuple[str, str, str] | None = None
    last_step: int | None = None
    for idx, record in enumerate(records):
        key = _record_episode_key(record)
        step_id = _record_step_id(record, idx)
        starts_new = (
            current_key is None
            or key != current_key
            or (last_step is not None and step_id < last_step)
        )
        if starts_new and current:
            episodes.append(current)
            current = []
        current.append(record)
        current_key = key
        last_step = step_id
    if current:
        episodes.append(current)
    return episodes


def _yaw_deg_to_quat_xyzw(yaw_deg: float) -> list[float]:
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_euler("ZYX", [float(yaw_deg), 0.0, 0.0], degrees=True).as_quat()
    return [float(x) for x in quat]


def _pose4_to_pose7_xyzw(pose4: np.ndarray) -> list[float]:
    pose = np.asarray(pose4, dtype=np.float32).reshape(-1)
    quat = _yaw_deg_to_quat_xyzw(float(pose[3]))
    return [float(pose[0]), float(pose[1]), float(pose[2]), *quat]


def _record_pose4(record: dict[str, Any], *, prefer_global: bool) -> np.ndarray | None:
    candidates = (
        ("global_state_xyzyaw", "state_xyzyaw")
        if prefer_global
        else ("state_xyzyaw", "global_state_xyzyaw")
    )
    for key in candidates:
        value = record.get(key)
        if value is None:
            continue
        try:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if arr.shape[0] >= 4 and np.all(np.isfinite(arr[:4])):
            return arr[:4].copy()
    return None


def _reorigin_poses(poses: list[np.ndarray]) -> list[np.ndarray]:
    if not poses:
        return []
    origin = np.asarray(poses[0], dtype=np.float32).reshape(4)
    return [
        relative_pose_4d(origin, np.asarray(pose, dtype=np.float32).reshape(4), degree=True).astype(np.float32)
        for pose in poses
    ]


def _load_rgb_image(path: str | Path) -> np.ndarray:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _write_mp4(video_path: Path, frames: list[np.ndarray], *, fps: int) -> tuple[int, int]:
    import cv2
    from PIL import Image

    if not frames:
        raise ValueError(f"No frames to write: {video_path}")
    first = np.asarray(frames[0], dtype=np.uint8)
    height, width = int(first.shape[0]), int(first.shape[1])
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {video_path}")
    try:
        for frame in frames:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[-1] != 3:
                raise ValueError(f"Expected RGB frame HxWx3, got {arr.shape}")
            if arr.shape[0] != height or arr.shape[1] != width:
                arr = np.asarray(
                    Image.fromarray(arr).resize((width, height), Image.BILINEAR),
                    dtype=np.uint8,
                )
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    transcode_mp4_to_h264(video_path)
    return height, width


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")


def _sanitize_task(text: Any) -> str:
    out = str(text or "").replace("\n", " ").strip()
    while "  " in out:
        out = out.replace("  ", " ")
    return out


def _write_pose_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            pa.field("annotation.human.action.task_description", pa.list_(pa.int32())),
            pa.field("observation.state", pa.list_(pa.float32())),
            pa.field("action", pa.list_(pa.float32())),
            pa.field("frame_index", pa.int64()),
            pa.field("timestamp", pa.float64()),
            pa.field("index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("task_index", pa.int64()),
        ]
    )
    columns = {
        "annotation.human.action.task_description": [
            [int(x) for x in row["annotation.human.action.task_description"]]
            for row in rows
        ],
        "observation.state": [
            [float(np.float32(x)) for x in row["observation.state"]]
            for row in rows
        ],
        "action": [
            [float(np.float32(x)) for x in row["action"]]
            for row in rows
        ],
        "frame_index": [int(row["frame_index"]) for row in rows],
        "timestamp": [float(row["timestamp"]) for row in rows],
        "index": [int(row["index"]) for row in rows],
        "episode_index": [int(row["episode_index"]) for row in rows],
        "task_index": [int(row["task_index"]) for row in rows],
    }
    table = pa.Table.from_pydict(columns, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def export_sharded_pose_dataset_from_dagger(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    fps: int = 10,
    prefer_global_state: bool = True,
    reorigin: bool = True,
    require_gt_dense: bool = True,
    overwrite: bool = False,
    min_episode_frames: int = 2,
) -> dict[str, Any]:
    """Materialize GT-dense DAgger records as a LeRobot v2.1 pose-only dataset.

    The exported directory matches what the ``sharded trajectory`` backend reads:
    ``data/chunk-000/episode_XXXXXX.parquet``, ``videos/chunk-000/video.front``,
    and ``meta/info.json`` / ``episodes.jsonl`` / ``tasks.jsonl``.  This is only
    semantically correct for GT/oracle dense rollouts (``ENACTIVE_DAGGER_MODE=
    gt_dense``) where every recorded future pose IS the teacher trajectory.
    Hard-failure DAgger corrections must NOT use this path — they mix student
    error states that pose-only parquet cannot mask; mix them via
    ``dagger_jsonl`` (per-step teacher_action_chunk + loss_weights) instead.
    """

    src_jsonl = resolve_dagger_jsonl(input_path)
    dst = Path(output_dir)
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Output dataset already exists: {dst}")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    raw_records = list(iter_records(src_jsonl))
    valid_records: list[dict[str, Any]] = []
    skipped_non_gt_dense = 0
    skipped_missing_image = 0
    for record in raw_records:
        if record.get("schema") != "enactive_dagger_v1":
            continue
        if require_gt_dense and not _is_gt_dense_record(record):
            skipped_non_gt_dense += 1
            continue
        image_path = record.get("image_path")
        if not image_path or not Path(image_path).is_file():
            skipped_missing_image += 1
            continue
        valid_records.append(record)

    grouped = _group_ordered_records(valid_records)

    # The sharded trajectory loader resolves files via
    # ``chunk_idx = episode_index // chunks_size`` + the info.json templates,
    # so episodes must actually be sharded into chunk-{idx:03d} directories.
    chunks_size = 1000
    meta_dir = dst / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    episodes_extras: list[dict[str, Any]] = []
    total_frames = 0
    exported_episodes = 0
    skipped_short_episodes = 0
    skipped_pose_records = 0
    video_height = 0
    video_width = 0

    for episode_records in grouped:
        episode_records = sorted(
            episode_records,
            key=lambda r: (_record_step_id(r, 0), str(r.get("created_at") or "")),
        )
        poses: list[np.ndarray] = []
        frames: list[np.ndarray] = []
        kept: list[dict[str, Any]] = []
        for record in episode_records:
            pose = _record_pose4(record, prefer_global=prefer_global_state)
            if pose is None:
                skipped_pose_records += 1
                continue
            try:
                frame = _load_rgb_image(record["image_path"])
            except Exception:
                skipped_missing_image += 1
                continue
            poses.append(pose)
            frames.append(frame)
            kept.append(record)

        if len(kept) < int(min_episode_frames):
            skipped_short_episodes += 1
            continue
        if reorigin:
            poses = _reorigin_poses(poses)

        episode_index = exported_episodes
        task_index = exported_episodes
        instruction = _sanitize_task(kept[0].get("instruction"))
        tasks.append({"task_index": int(task_index), "task": instruction})

        parquet_rows: list[dict[str, Any]] = []
        for frame_idx, (record, pose4) in enumerate(zip(kept, poses, strict=True)):
            pose7 = _pose4_to_pose7_xyzw(pose4)
            parquet_rows.append(
                {
                    "annotation.human.action.task_description": [int(task_index)],
                    "observation.state": pose7,
                    # Current pose-only upload datasets store action as a copy
                    # of observation.state; sharded trajectory derives the training
                    # action target from future observation.state windows.
                    "action": list(pose7),
                    "frame_index": int(frame_idx),
                    "timestamp": float(frame_idx) / float(fps),
                    "index": int(total_frames + frame_idx),
                    "episode_index": int(episode_index),
                    "task_index": int(task_index),
                }
            )
        chunk_name = f"chunk-{episode_index // chunks_size:03d}"
        _write_pose_parquet(
            dst / "data" / chunk_name / f"episode_{episode_index:06d}.parquet", parquet_rows
        )
        h, w = _write_mp4(
            dst / "videos" / chunk_name / "video.front" / f"episode_{episode_index:06d}.mp4",
            frames,
            fps=fps,
        )
        video_height = video_height or h
        video_width = video_width or w

        episodes.append(
            {
                "episode_index": int(episode_index),
                "tasks": [instruction],
                "length": len(kept),
            }
        )
        first = kept[0]
        episodes_extras.append(
            {
                "episode_index": int(episode_index),
                "source_dagger_jsonl": str(src_jsonl),
                "source_episode_id": str(first.get("episode_id") or ""),
                "scene_id": str(first.get("scene_id") or ""),
                "dagger_mode": str(first.get("dagger_mode") or ""),
                "label_source": str(first.get("label_source") or ""),
                "frame_count": len(kept),
                "reorigin": bool(reorigin),
                "prefer_global_state": bool(prefer_global_state),
                "video.front.K": [
                    float(video_width) * 0.5,
                    float(video_width) * 0.5,
                    float(video_width) * 0.5,
                    float(video_height) * 0.5,
                ],
                "video.front.body_from_camera": [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        )

        total_frames += len(kept)
        exported_episodes += 1

    features = {
        "annotation.human.action.task_description": {"dtype": "int32", "shape": [1], "names": None},
        "observation.state": {
            "dtype": "float32",
            "shape": [7],
            "names": {"axes": ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]},
        },
        "video.front": {
            "dtype": "video",
            "shape": [int(video_height), int(video_width), 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": int(video_height),
                "video.width": int(video_width),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": int(fps),
                "video.channels": 3,
                "has_audio": False,
            },
        },
        "action": {
            "dtype": "float32",
            "shape": [7],
            "names": {"axes": ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]},
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "go2",
        "fps": int(fps),
        "total_episodes": int(exported_episodes),
        "total_frames": int(total_frames),
        "total_tasks": len(tasks),
        "total_videos": int(exported_episodes),
        "total_chunks": -(-exported_episodes // chunks_size) if exported_episodes else 0,
        "chunks_size": chunks_size,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
        "splits": {"train": f"0:{exported_episodes}"},
    }

    _write_jsonl(meta_dir / "tasks.jsonl", tasks)
    _write_jsonl(meta_dir / "episodes.jsonl", episodes)
    _write_jsonl(meta_dir / "episodes_extras.jsonl", episodes_extras)
    (meta_dir / "info.json").write_text(json.dumps(to_jsonable(info), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    recommended_config = {
        "kind": "trajectory",
        "storage": "lerobot",
        "execution": "sharded",
        "profile": "HABITAT_POSE_ONLY",
        "path": str(dst),
        "weight": 1.0,
    }
    summary = {
        "source_jsonl": str(src_jsonl),
        "output_dir": str(dst),
        "raw_records": len(raw_records),
        "valid_records": len(valid_records),
        "exported_episodes": exported_episodes,
        "exported_frames": total_frames,
        "skipped_non_gt_dense": skipped_non_gt_dense,
        "skipped_missing_image": skipped_missing_image,
        "skipped_pose_records": skipped_pose_records,
        "skipped_short_episodes": skipped_short_episodes,
        "fps": int(fps),
        "video_height": int(video_height),
        "video_width": int(video_width),
        "format": "trajectory_lerobot_pose_only_v2_1",
        "recommended_dataset_config": recommended_config,
        "note": (
            "Use this export as a sharded trajectory/HABITAT_POSE_ONLY dataset "
            "only for GT/oracle dense rollouts. Use dagger_jsonl for hard-failure "
            "corrections with intervention masks."
        ),
    }
    (dst / "export_summary.json").write_text(
        json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if exported_episodes == 0:
        raise ValueError(f"No episodes exported from {src_jsonl}; summary={summary}")
    return summary
