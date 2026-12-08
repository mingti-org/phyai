from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


FPS = 10
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
CHUNKS_SIZE = 1000
DATA_PATH_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH_TEMPLATE = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def sanitize_dataset_name(text: str) -> str:
    out = []
    for ch in str(text).strip():
        if ch.isalnum() or ch in "-_.":
            out.append(ch)
        elif ch.isspace():
            out.append("_")
    name = "".join(out).strip("_")
    return name or "go2-realworld"


def yaw_to_quat_z_w(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return 0.0, 0.0, math.sin(half), math.cos(half)


def wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def resize_rgb(rgb: np.ndarray, width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3:
        raise ValueError(f"RGB frame must be HxWxC, got {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"RGB frame must have 3 channels, got {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size and float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    return cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)


def _stats_for_array(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0:
        return {
            "min": [],
            "max": [],
            "mean": [],
            "std": [],
            "count": [0],
        }
    return {
        "min": arr.min(axis=0).astype(float).tolist(),
        "max": arr.max(axis=0).astype(float).tolist(),
        "mean": arr.mean(axis=0).astype(float).tolist(),
        "std": arr.std(axis=0).astype(float).tolist(),
        "count": [int(arr.shape[0])],
    }


def _video_rgb_stats(frames: list[np.ndarray]) -> dict[str, Any]:
    if not frames:
        return _stats_for_array(np.zeros((0, 3), dtype=np.float32))
    sums = np.zeros(3, dtype=np.float64)
    sq_sums = np.zeros(3, dtype=np.float64)
    mins = np.ones(3, dtype=np.float64)
    maxs = np.zeros(3, dtype=np.float64)
    count = 0
    for frame in frames:
        arr = np.asarray(frame, dtype=np.float32) / 255.0
        flat = arr.reshape(-1, 3)
        sums += flat.sum(axis=0)
        sq_sums += (flat * flat).sum(axis=0)
        mins = np.minimum(mins, flat.min(axis=0))
        maxs = np.maximum(maxs, flat.max(axis=0))
        count += flat.shape[0]
    mean = sums / max(count, 1)
    var = np.maximum(sq_sums / max(count, 1) - mean * mean, 0.0)
    return {
        "min": mins.astype(float).tolist(),
        "max": maxs.astype(float).tolist(),
        "mean": mean.astype(float).tolist(),
        "std": np.sqrt(var).astype(float).tolist(),
        "count": [len(frames)],
    }


@dataclass
class EpisodeFrame:
    rgb: np.ndarray
    timestamp: float
    state: np.ndarray
    raw_odom: dict[str, Any]


@dataclass
class EpisodeRecord:
    episode_index: int
    task_index: int
    instruction: str
    frames: list[EpisodeFrame]
    camera_k: list[float]
    body_from_camera: list[list[float]]
    scene_id: str = "go2-realworld"


class LeRobotDatasetWriter:
    """Write a minimal LeRobot v2.1 dataset compatible with Enactive upload data."""

    def __init__(self, root: Path, *, fps: int = FPS, chunks_size: int = CHUNKS_SIZE):
        self.root = Path(root)
        self.fps = int(fps)
        self.chunks_size = int(chunks_size)
        self.meta_dir = self.root / "meta"
        self.data_dir = self.root / "data"
        self.video_dir = self.root / "videos"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)

    def existing_episode_count(self) -> int:
        path = self.meta_dir / "episodes.jsonl"
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def next_episode_index(self) -> int:
        return self.existing_episode_count()

    def write_episode(self, record: EpisodeRecord) -> dict[str, Any]:
        if not record.frames:
            raise ValueError("cannot write empty episode")
        episode_index = int(record.episode_index)
        task_index = int(record.task_index)
        chunk = episode_index // self.chunks_size
        parquet_path = self.root / DATA_PATH_TEMPLATE.format(
            episode_chunk=chunk,
            episode_index=episode_index,
        )
        video_path = self.root / VIDEO_PATH_TEMPLATE.format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key="video.front",
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.parent.mkdir(parents=True, exist_ok=True)

        frames = [resize_rgb(frame.rgb) for frame in record.frames]
        self._write_video(video_path, frames)

        states = [np.asarray(frame.state, dtype=np.float32).reshape(7) for frame in record.frames]
        rows = []
        for idx, state in enumerate(states):
            rows.append(
                {
                    "annotation.human.action.task_description": np.asarray([task_index], dtype=np.int32),
                    "observation.state": state.astype(np.float32),
                    "action": state.astype(np.float32),
                    "frame_index": np.int64(idx),
                    "timestamp": np.float64(idx / float(self.fps)),
                    "index": np.int64(idx),
                    "episode_index": np.int64(episode_index),
                    "task_index": np.int64(task_index),
                    "extra.cot": "",
                    "extra.cot2": "",
                }
            )
        pd.DataFrame(rows).to_parquet(parquet_path, index=False)

        task_payload = {
            "task": record.instruction,
            "sub_tasks": [
                {
                    "range": [0, len(record.frames)],
                    "task": record.instruction,
                }
            ],
        }
        task_json = json.dumps(task_payload, ensure_ascii=False)
        self._append_jsonl(self.meta_dir / "tasks.jsonl", {"task_index": task_index, "task": task_json})
        self._append_jsonl(
            self.meta_dir / "episodes.jsonl",
            {"episode_index": episode_index, "tasks": [task_json], "length": len(record.frames)},
        )
        self._append_jsonl(
            self.meta_dir / "episodes_extras.jsonl",
            {
                "video.front.K": [float(v) for v in record.camera_k],
                "video.front.body_from_camera": record.body_from_camera,
                "episode_index": episode_index,
            },
        )
        stats = {
            "observation.state": _stats_for_array(np.stack(states, axis=0)),
            "video.front": _video_rgb_stats(frames),
            "action": _stats_for_array(np.stack(states, axis=0)),
        }
        self._append_jsonl(
            self.meta_dir / "episodes_stats.jsonl",
            {"episode_index": episode_index, "stats": stats},
        )
        self._write_dataset_meta()
        return {
            "episode_index": episode_index,
            "task_index": task_index,
            "length": len(record.frames),
            "parquet_path": str(parquet_path),
            "video_path": str(video_path),
        }

    def _write_video(self, path: Path, frames: list[np.ndarray]) -> None:
        if not frames:
            raise ValueError("cannot write empty video")
        h, w = frames[0].shape[:2]
        tmp = path.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"failed to open video writer: {tmp}")
        for frame in frames:
            frame = resize_rgb(frame, w, h)
            writer.write(np.ascontiguousarray(frame[..., ::-1]))
        writer.release()
        self._transcode_h264(tmp, path)

    @staticmethod
    def _transcode_h264(src: Path, dst: Path) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            src.replace(dst)
            return
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-movflags",
            "+faststart",
            str(dst),
        ]
        try:
            subprocess.run(cmd, check=True)
            src.unlink(missing_ok=True)
        except Exception:
            src.replace(dst)

    def _write_dataset_meta(self) -> None:
        episodes = self._read_jsonl(self.meta_dir / "episodes.jsonl")
        total_episodes = len(episodes)
        total_frames = sum(int(item.get("length", 0)) for item in episodes)
        total_chunks = max(1, math.ceil(total_episodes / self.chunks_size))
        info = {
            "codebase_version": "v2.1",
            "robot_type": "lerobot",
            "fps": self.fps,
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": total_episodes,
            "total_videos": total_episodes,
            "total_chunks": total_chunks,
            "chunks_size": self.chunks_size,
            "data_path": DATA_PATH_TEMPLATE,
            "video_path": VIDEO_PATH_TEMPLATE,
            "features": {
                "annotation.human.action.task_description": {
                    "dtype": "int32",
                    "shape": [1],
                    "names": None,
                },
                "observation.state": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": {"axes": ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]},
                },
                "video.front": {
                    "dtype": "video",
                    "shape": [VIDEO_HEIGHT, VIDEO_WIDTH, 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        "video.height": VIDEO_HEIGHT,
                        "video.width": VIDEO_WIDTH,
                        "video.codec": "h264",
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "video.fps": self.fps,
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
                "extra.cot": {"dtype": "string", "shape": [1], "names": None},
                "extra.cot2": {"dtype": "string", "shape": [1], "names": None},
            },
            "splits": {"train": f"0:{total_episodes}"},
        }
        modality = {
            "state": {"drone": {"start": 0, "end": 7}},
            "action": {"state": {"start": 0, "end": 7, "absolute": True}},
            "video": {"front": {"original_key": "video.front"}},
            "annotation": {"human.action.task_description": {}},
            "extra": ["extra.cot", "extra.cot2"],
        }
        (self.meta_dir / "info.json").write_text(
            json.dumps(info, indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (self.meta_dir / "modality.json").write_text(
            json.dumps(modality, indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _append_jsonl(path: Path, item: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out
