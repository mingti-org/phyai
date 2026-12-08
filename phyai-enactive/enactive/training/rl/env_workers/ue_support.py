"""Slot, assignment, and video-recording helpers for the UE RL environment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from enactive.core.common.artifacts import safe_path_part as _safe_path_part

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LogicalSlot:
    global_slot_index: int
    physical_worker_index: int
    slot_index: int
    env_id: str
    worker_url: str
    worker: dict[str, Any]


@dataclass(frozen=True)
class _SampleUnit:
    sample_index: int
    group_id: int
    group_rollout_index: int
    reset_state_id: int
    task: dict[str, Any]
    scene_key: str
    group_key: str


class _AssignmentVideoRecorder:
    def __init__(self, *, enabled: bool, base_dir: Path, fps: int) -> None:
        self.enabled = bool(enabled)
        self.base_dir = Path(base_dir)
        self.fps = int(fps)
        self._frames_by_assignment: dict[str, list[Any]] = {}
        self._paths_by_assignment: dict[str, Path] = {}
        self._flushed_assignment_ids: set[str] = set()

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "_AssignmentVideoRecorder":
        enabled = bool(cfg.get("save_video", False))
        base_dir = Path(str(cfg.get("video_base_dir", ""))).expanduser()
        fps = int(cfg.get("fps", 10))
        if enabled and not str(base_dir).strip():
            raise ValueError("video_cfg.video_base_dir must be non-empty")
        return cls(enabled=enabled, base_dir=base_dir, fps=fps)

    def append(self, assignment: dict[str, Any], frames: list[Any]) -> None:
        if not self.enabled or not frames:
            return
        assignment_id = str(assignment.get("assignment_id", "")).strip()
        if not assignment_id or assignment_id in self._flushed_assignment_ids:
            return
        self._paths_by_assignment.setdefault(
            assignment_id,
            self._path_for_assignment(assignment),
        )
        self._frames_by_assignment.setdefault(assignment_id, []).extend(frames)

    def flush(self, assignment: dict[str, Any]) -> Path | None:
        if not self.enabled:
            return None
        assignment_id = str(assignment.get("assignment_id", "")).strip()
        if not assignment_id or assignment_id in self._flushed_assignment_ids:
            return None
        frames = self._frames_by_assignment.pop(assignment_id, [])
        path = self._paths_by_assignment.pop(
            assignment_id,
            self._path_for_assignment(assignment),
        )
        self._flushed_assignment_ids.add(assignment_id)
        if not frames:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        import imageio.v2 as imageio

        with imageio.get_writer(path, fps=max(1, self.fps)) as writer:
            for frame in frames:
                writer.append_data(_frame_to_numpy(frame))
        return path

    def _path_for_assignment(self, assignment: dict[str, Any]) -> Path:
        assignment_id = _safe_path_part(str(assignment.get("assignment_id", "")))
        task_id = _safe_path_part(str(assignment.get("task_id", "unknown_task")))
        run_metadata = assignment.get("run_metadata")
        if not isinstance(run_metadata, dict):
            run_metadata = {}
        worker_index = int(run_metadata.get("physical_worker_index", 0) or 0)
        slot_index = int(assignment.get("slot_index", run_metadata.get("slot_index", 0)) or 0)
        return (
            self.base_dir
            / task_id
            / f"worker_{worker_index:02d}"
            / f"slot_{slot_index:02d}-{assignment_id}.mp4"
        )



def _config_to_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    try:
        from omegaconf import OmegaConf

        value = OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        value = dict(cfg)
    if not isinstance(value, dict):
        raise ValueError("UE environment config must be a mapping")
    return value


def _extract_rgb_frames(observation: dict[str, Any]) -> list[Any]:
    frames = observation.get("rgb_frames")
    if isinstance(frames, list) and frames:
        return list(frames)
    image = observation.get("image")
    return [image] if image else []


def _frame_to_numpy(frame: Any):
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image

    value = frame
    if isinstance(value, dict):
        value = value.get("image") or value.get("rgb") or value.get("data")
    if isinstance(value, str):
        value = Image.open(BytesIO(base64.b64decode(value))).convert("RGB")
    if hasattr(value, "convert"):
        value = value.convert("RGB")
    array = np.asarray(value)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array



def _scene_key(task: dict[str, Any]) -> str:
    scene_ref = str(task.get("scene_ref", "")).strip()
    if not scene_ref:
        raise ValueError(f"UE task {task.get('task_id', '')} is missing scene_ref")
    return scene_ref


def _wire_assignment(assignment: dict[str, Any]) -> dict[str, Any]:
    payload = dict(assignment)
    payload.pop("worker_url", None)
    payload.pop("scene_key", None)
    return payload


def _dispatch_assignment(assignment: dict[str, Any]) -> dict[str, Any]:
    payload = dict(assignment)
    payload.pop("scene_key", None)
    return payload


def _expand_logical_slots(workers: list[dict[str, Any]]) -> list[_LogicalSlot]:
    slots: list[_LogicalSlot] = []
    for worker_index, worker in enumerate(workers):
        env_id = _required_text(worker, "env_id")
        worker_url = _required_text(worker, "url").rstrip("/")
        slot_count = int(worker.get("slots_per_worker", 1) or 1)
        if slot_count <= 0:
            raise ValueError("worker.slots_per_worker must be positive")
        normalized_worker = dict(worker)
        normalized_worker["url"] = worker_url
        normalized_worker["slots_per_worker"] = slot_count
        for slot_index in range(slot_count):
            slots.append(
                _LogicalSlot(
                    global_slot_index=len(slots),
                    physical_worker_index=worker_index,
                    slot_index=slot_index,
                    env_id=f"{env_id}-slot{slot_index:02d}",
                    worker_url=worker_url,
                    worker=normalized_worker,
                )
            )
    return slots


def _dedupe_physical_workers(workers: Any) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for worker in workers:
        worker_url = str(worker.get("url", "")).strip().rstrip("/")
        if not worker_url or worker_url in seen:
            continue
        seen.add(worker_url)
        result.append(dict(worker))
    return result


def _episode_tensor_count(episode: dict[str, Any]) -> int:
    for value in episode.values():
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
    return 0


def _required_text(mapping: dict[str, Any], key: str) -> str:
    value = str(mapping.get(key, "")).strip()
    if not value:
        raise ValueError(f"each Windows worker requires {key}")
    return value


def _chunk_step_limit(max_action_steps: int, action_horizon: int) -> int:
    if max_action_steps <= 0:
        return 0
    horizon = max(1, int(action_horizon))
    return max(1, (int(max_action_steps) + horizon - 1) // horizon)
