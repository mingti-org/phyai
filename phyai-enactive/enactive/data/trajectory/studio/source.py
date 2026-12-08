"""Trajectory Studio sources for LeRobot datasets and the built-in demo."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from .camera import (
    attach_registered_camera,
    attach_camera_to_trajectory,
    build_camera_calibration,
    canonicalize_camera_calibration,
    match_registered_camera,
    normalize_camera_specs,
)
from .contract import (
    CameraCalibration,
    CameraChannel,
    EpisodeView,
    RawField,
    SignalChannel,
    SourceSummary,
    TrajectoryChannel,
)
from .kinematics import KINEMATIC_MODEL_REGISTRY, derive_kinematic_scene
from enactive.core.geometry.robot_description import load_dataset_kinematic_models
from .formatting import (
    FieldMapping,
    camera_features,
    canonicalize_support_frame,
    format_numeric_channels,
    normalize_coordinate_spec,
    normalize_format_spec,
)
from enactive.data.common.lerobot_metadata import feature_axis_labels
from enactive.data.common.video import PyAVTimestampReader


_HOUSEKEEPING_COLUMNS = frozenset({"timestamp", "index", "episode_index", "task_index", "frame_index"})
_MAX_VIDEO_READERS = 3
_VIDEO_DECODE_SLOTS = threading.BoundedSemaphore(_MAX_VIDEO_READERS)


def _version_major(value: Any) -> int:
    match = str(value or "").lstrip("vV").split(".", 1)[0]
    return int(match) if match.isdigit() else 2


@dataclass
class _EpisodeBundle:
    table: Any
    view: EpisodeView
    actual_episode_index: int
    video_frame_offsets: dict[str, int]


@dataclass(frozen=True)
class LeRobotEpisodeAssets:
    """Validated raw assets exposed to source-neutral materializers."""

    table: Any
    view: EpisodeView
    actual_episode_index: int
    video_frame_offsets: dict[str, int]
    video_paths: dict[str, Path]


class StudioSource:
    id: str

    def summary(self) -> SourceSummary:
        raise NotImplementedError

    def episodes(self, *, offset: int = 0, limit: int = 200, query: str = "") -> dict[str, Any]:
        raise NotImplementedError

    def episode(self, episode_index: int) -> EpisodeView:
        raise NotImplementedError

    def frame(self, episode_index: int, camera_id: str, frame_index: int) -> bytes:
        raise NotImplementedError

    def video(self, episode_index: int, camera_id: str) -> Path:
        raise ValueError(f"Source {self.id!r} does not expose native video")

    def close(self) -> None:
        pass

    def annotation_key(self) -> str:
        """Stable workspace namespace for this source."""
        return self.id


class LeRobotStudioSource(StudioSource):
    """Read complete LeRobot v2.x/v3.x episodes without training transforms."""

    def __init__(
        self,
        root: str | Path,
        *,
        source_id: str,
        profile: str = "auto",
        label: str = "",
        format_spec: dict[str, Any] | None = None,
        cache_size: int = 2,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.id = str(source_id)
        self.profile = str(profile or "auto")
        self._label = label.strip() or self.root.name
        self._format_spec: dict[str, FieldMapping] = normalize_format_spec(format_spec)
        self._coordinate_spec = normalize_coordinate_spec(format_spec)
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, _EpisodeBundle] = OrderedDict()
        self._lock = threading.RLock()

        meta = self.root / "meta"
        info_path = meta / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"LeRobot dataset is missing meta/info.json: {self.root}")
        self.info = _read_json(info_path)
        self._version_major = _version_major(self.info.get("codebase_version"))
        self.robot_type = str(self.info.get("robot_type") or "unknown")
        self.fps = float(self.info.get("fps") or 1.0)
        self._chunks_size = int(self.info.get("chunks_size") or 1000)
        self._data_path_template = str(
            self.info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        )
        self._video_path_template = str(self.info.get("video_path") or "")
        self._camera_features = camera_features(self.info)
        self._camera_specs = normalize_camera_specs(format_spec, info=self.info)
        dataset_models = load_dataset_kinematic_models(self.root, self.info)
        self._kinematic_models = dataset_models or KINEMATIC_MODEL_REGISTRY

        episodes_path = meta / "episodes.jsonl"
        if episodes_path.is_file():
            self._episodes = _read_jsonl(episodes_path)
        else:
            episode_files = sorted((meta / "episodes").glob("chunk-*/file-*.parquet"))
            if not episode_files:
                raise FileNotFoundError(
                    f"LeRobot dataset is missing episode metadata: {self.root}"
                )
            self._episodes = [
                row
                for episode_file in episode_files
                for row in pq.read_table(episode_file).to_pylist()
            ]
        for index, episode in enumerate(self._episodes):
            episode.setdefault("episode_index", index)
        tasks_path = meta / "tasks.jsonl"
        task_rows = _read_jsonl(tasks_path) if tasks_path.is_file() else []
        tasks_parquet = meta / "tasks.parquet"
        if not task_rows and tasks_parquet.is_file():
            task_rows = pq.read_table(tasks_parquet).to_pylist()
        self._tasks = {}
        for item in task_rows:
            task = item.get("task") or item.get("__index_level_0__") or ""
            self._tasks[int(item["task_index"])] = str(task)
        if self._version_major >= 3:
            available_episode_indices = self._available_v3_episode_indices()
            self._episodes = [
                episode
                for episode in self._episodes
                if self._episode_assets_available(episode, available_episode_indices)
            ]
        self._modality = _read_json(meta / "modality.json") if (meta / "modality.json").is_file() else {}

    def summary(self) -> SourceSummary:
        features = self.info.get("features") or {}
        keys = list(features)
        for feature in features.values():
            keys.extend(feature_axis_labels(feature))
        from .formatting import infer_task_type

        task_type = infer_task_type(robot_type=self.robot_type, keys=keys, profile=self.profile)
        return SourceSummary(
            id=self.id,
            label=self._label,
            path=self.root.name,
            profile=self.profile,
            robot_type=self.robot_type,
            episode_count=len(self._episodes),
            camera_count=len(self._camera_features),
            task_type=task_type,
        )

    def annotation_key(self) -> str:
        digest = hashlib.sha256(str(self.root).encode("utf-8")).hexdigest()[:12]
        return f"{self.root.name}-{digest}"

    @property
    def version_major(self) -> int:
        return self._version_major

    def materialization_assets(self, episode_index: int) -> LeRobotEpisodeAssets:
        """Return validated source assets without exposing mutable cache internals."""
        with self._lock:
            bundle = self._bundle(episode_index)
            video_paths = {}
            for camera in bundle.view.cameras:
                if camera.source_kind != "video":
                    continue
                path = self._video_path(bundle.actual_episode_index, camera.key).resolve()
                if not path.is_relative_to(self.root) or not path.is_file():
                    raise FileNotFoundError(path)
                video_paths[camera.key] = path
            return LeRobotEpisodeAssets(
                table=bundle.table,
                view=bundle.view,
                actual_episode_index=bundle.actual_episode_index,
                video_frame_offsets=dict(bundle.video_frame_offsets),
                video_paths=video_paths,
            )

    def episodes(self, *, offset: int = 0, limit: int = 200, query: str = "") -> dict[str, Any]:
        query_folded = query.strip().casefold()
        items = []
        for slot, episode in enumerate(self._episodes):
            actual_index = int(episode.get("episode_index", slot))
            instruction = self._episode_instruction(episode, actual_index)
            searchable = f"{actual_index} {instruction}".casefold()
            if query_folded and query_folded not in searchable:
                continue
            items.append(
                {
                    "index": slot,
                    "episode_id": str(actual_index),
                    "label": f"#{actual_index:06d}",
                    "instruction": instruction,
                    "frame_count": int(episode.get("length") or 0),
                    "_motion_score": _episode_motion_score(episode),
                }
            )
        return _episode_page(items, offset=offset, limit=limit)

    def episode(self, episode_index: int) -> EpisodeView:
        with self._lock:
            return self._bundle(episode_index).view

    def frame(self, episode_index: int, camera_id: str, frame_index: int) -> bytes:
        with self._lock:
            bundle = self._bundle(episode_index)
            camera = next((item for item in bundle.view.cameras if item.id == camera_id), None)
            if camera is None:
                raise KeyError(f"Unknown camera {camera_id!r}")
            index = max(0, min(int(frame_index), bundle.view.frame_count - 1))
            if camera.source_kind == "image":
                cell = bundle.table[camera.key][index].as_py()
            elif camera.source_kind == "video":
                video_path = self._video_path(bundle.actual_episode_index, camera.key)
                video_index = bundle.video_frame_offsets.get(camera.key, 0) + index
            else:
                raise ValueError(f"Unsupported camera source kind: {camera.source_kind}")
        if camera.source_kind == "image":
            image = _decode_image_cell(cell, root=self.root)
        else:
            image = Image.fromarray(_decode_video_frame(video_path, video_index, fps=self.fps))
        return _jpeg_bytes(image)

    def video(self, episode_index: int, camera_id: str) -> Path:
        with self._lock:
            bundle = self._bundle(episode_index)
            camera = next((item for item in bundle.view.cameras if item.id == camera_id), None)
            if camera is None:
                raise KeyError(f"Unknown camera {camera_id!r}")
            if camera.source_kind != "video":
                raise ValueError(f"Camera {camera_id!r} is not backed by native video")
            path = self._video_path(bundle.actual_episode_index, camera.key).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise FileNotFoundError(path)
            return path

    def close(self) -> None:
        with self._lock:
            self._cache.clear()

    def _bundle(self, episode_index: int) -> _EpisodeBundle:
        slot = int(episode_index)
        if slot < 0 or slot >= len(self._episodes):
            raise IndexError(f"Episode slot {slot} out of range 0..{len(self._episodes) - 1}")
        cached = self._cache.pop(slot, None)
        if cached is not None:
            self._cache[slot] = cached
            return cached

        episode_meta = self._episodes[slot]
        actual_index = int(episode_meta.get("episode_index", slot))
        parquet_path = self._parquet_path(episode_meta, actual_index)
        table = pq.read_table(parquet_path)
        if self._version_major >= 3 and "episode_index" in table.column_names:
            table = table.filter(pc.equal(table["episode_index"], actual_index))
        frame_count = int(table.num_rows)
        if frame_count == 0:
            raise ValueError(f"Episode {actual_index} has no frames in {parquet_path.name}")
        numeric_columns: dict[str, np.ndarray] = {}
        for key in table.column_names:
            if key in _HOUSEKEEPING_COLUMNS or key in {item[0] for item in self._camera_features}:
                continue
            array = _column_to_numeric(table[key].to_pylist())
            if array is not None and array.shape[0] == frame_count:
                numeric_columns[key] = array

        camera_pose_fields = {
            spec.source_from_camera_field
            for spec in self._camera_specs.values()
            if spec.source_from_camera_field
        }
        formatted_columns = {
            key: value for key, value in numeric_columns.items() if key not in camera_pose_fields
        }
        kinematic_scene = derive_kinematic_scene(
            formatted_columns,
            features=self.info.get("features") or {},
            robot_type=self.robot_type,
            models=self._kinematic_models,
        )
        trajectories, signals, raw_fields, task_type = format_numeric_channels(
            formatted_columns,
            info=self.info,
            profile=self.profile,
            format_spec=self._format_spec,
            kinematic_scene=kinematic_scene,
        )
        trajectories, support_frame = canonicalize_support_frame(
            trajectories,
            coordinate_spec=self._coordinate_spec,
        )
        video_frame_offsets = {
            key: int(round(float(episode_meta.get(f"videos/{key}/from_timestamp") or 0.0) * self.fps))
            for key, _ in self._camera_features
        }
        cameras = []
        for key, kind in self._camera_features:
            spec = self._camera_specs[key]
            registered_camera = match_registered_camera(key, kinematic_scene.cameras)
            calibration, registered_label = attach_registered_camera(
                key,
                build_camera_calibration(
                    spec,
                    columns=numeric_columns,
                    support_frame=support_frame,
                    frame_count=frame_count,
                ),
                kinematic_scene.cameras,
                support_frame=support_frame,
            )
            calibration = attach_camera_to_trajectory(
                spec,
                calibration,
                trajectories,
            )
            cameras.append(
                CameraChannel(
                    id=_channel_id(key),
                    key=key,
                    label=registered_label or _camera_label(key),
                    source_kind=kind,
                    image_size=spec.image_size,
                    calibration=calibration,
                    native_video=kind == "video",
                    video_start_seconds=video_frame_offsets.get(key, 0) / max(self.fps, 1e-6),
                    attachment_role=(
                        spec.attachment_role
                        or (registered_camera.attachment_role if registered_camera else "")
                    ),
                )
            )
        feature_map = self.info.get("features") or {}
        for key, kind in self._camera_features:
            shape = tuple(int(item) for item in (feature_map.get(key, {}).get("shape") or ()))
            raw_fields.append(RawField(key=key, dtype=kind, shape=(frame_count, *shape), detected_as="camera"))
        for key in sorted(camera_pose_fields):
            if key in numeric_columns:
                raw_fields.append(
                    RawField(
                        key=key,
                        dtype="float64",
                        shape=tuple(int(item) for item in numeric_columns[key].shape),
                        detected_as="camera_pose",
                    )
                )
        instruction = self._episode_instruction(episode_meta, actual_index, table=table)
        view = EpisodeView(
            source_id=self.id,
            episode_index=slot,
            episode_id=str(actual_index),
            instruction=instruction,
            task_type=task_type,
            robot_type=self.robot_type,
            frame_count=frame_count,
            fps=self.fps,
            support_frame=support_frame,
            cameras=cameras,
            trajectories=trajectories,
            signals=signals,
            raw_fields=sorted(raw_fields, key=lambda item: item.key),
            metadata={
                "dataset_name": self.root.name,
                "profile": self.profile,
                "codebase_version": self.info.get("codebase_version"),
                "actual_episode_index": actual_index,
                "kinematic_models": [model.name for model in self._kinematic_models],
            },
        )
        bundle = _EpisodeBundle(
            table=table,
            view=view,
            actual_episode_index=actual_index,
            video_frame_offsets=video_frame_offsets,
        )
        self._cache[slot] = bundle
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return bundle

    def _episode_instruction(self, episode: dict[str, Any], actual_index: int, table=None) -> str:
        for key in ("task", "instruction", "task_description"):
            if episode.get(key):
                return str(episode[key])
        task_indices = episode.get("tasks") or episode.get("task_indices")
        if isinstance(task_indices, list) and task_indices:
            first = task_indices[0]
            if isinstance(first, dict):
                if first.get("task"):
                    return str(first["task"])
                first = first.get("task_index")
            if isinstance(first, str) and not first.strip().isdigit():
                try:
                    structured = json.loads(first)
                except (TypeError, ValueError):
                    return first
                if isinstance(structured, dict) and structured.get("task"):
                    return str(structured["task"])
                return first
            if first is not None and int(first) in self._tasks:
                return self._tasks[int(first)]
        if table is not None and "task_index" in table.column_names and table.num_rows:
            task_index = int(table["task_index"][0].as_py())
            if task_index in self._tasks:
                return self._tasks[task_index]
        return f"Episode {actual_index}"

    def _parquet_path(self, episode: dict[str, Any], episode_index: int) -> Path:
        return self.root / self._data_path_template.format(
            episode_chunk=episode_index // self._chunks_size,
            episode_index=episode_index,
            chunk_index=int(episode.get("data/chunk_index") or 0),
            file_index=int(episode.get("data/file_index") or 0),
        )

    def _video_path(self, episode_index: int, key: str) -> Path:
        if not self._video_path_template:
            raise FileNotFoundError(f"Dataset does not define video_path for {key!r}")
        episode = next(
            item for item in self._episodes if int(item.get("episode_index", -1)) == episode_index
        )
        return self.root / self._video_path_template.format(
            episode_chunk=episode_index // self._chunks_size,
            episode_index=episode_index,
            video_key=key,
            chunk_index=int(episode.get(f"videos/{key}/chunk_index") or 0),
            file_index=int(episode.get(f"videos/{key}/file_index") or 0),
        )

    def _episode_assets_available(
        self, episode: dict[str, Any], episode_indices_by_path: dict[Path, set[int]],
    ) -> bool:
        episode_index = int(episode.get("episode_index") or 0)
        if episode_index not in episode_indices_by_path[self._parquet_path(episode, episode_index)]:
            return False
        if not self._video_path_template:
            return True
        return all(
            (
                self.root
                / self._video_path_template.format(
                    episode_chunk=episode_index // self._chunks_size,
                    episode_index=episode_index,
                    video_key=key,
                    chunk_index=int(episode.get(f"videos/{key}/chunk_index") or 0),
                    file_index=int(episode.get(f"videos/{key}/file_index") or 0),
                )
            ).is_file()
            for key, _ in self._camera_features
        )

    def _available_v3_episode_indices(self) -> dict[Path, set[int]]:
        indices_by_path: dict[Path, set[int]] = {}
        for episode in self._episodes:
            episode_index = int(episode.get("episode_index") or 0)
            path = self._parquet_path(episode, episode_index)
            if path in indices_by_path:
                continue
            indices_by_path[path] = set()
            if not path.is_file() or "episode_index" not in pq.read_schema(path).names:
                continue
            table = pq.read_table(path, columns=["episode_index"])
            indices_by_path[path] = {int(value) for value in table["episode_index"].unique().to_pylist()}
        return indices_by_path


class _PyAvVideoReader:
    """Accurate single-thread random access with explicitly bounded lifetime."""

    def __init__(self, path: str | Path, *, fps: float) -> None:
        self.path = Path(path)
        self.fps = max(float(fps), 1e-6)
        self._reader = PyAVTimestampReader.open(self.path)

    def __getitem__(self, index: int) -> np.ndarray:
        target_seconds = max(0, int(index)) / self.fps
        frame = self._reader.read(target_seconds, 0.5 / self.fps, seek_to_target=True)
        if frame is None:
            raise IndexError(f"Video has no frame at index {index}: {self.path}")
        return frame

    def close(self) -> None:
        self._reader.close()


@dataclass
class _VideoReaderEntry:
    reader: _PyAvVideoReader
    lock: Any


_VIDEO_READERS: OrderedDict[tuple[Path, float], _VideoReaderEntry] = OrderedDict()
_VIDEO_READERS_LOCK = threading.Lock()


def _decode_video_frame(path: str | Path, index: int, *, fps: float) -> np.ndarray:
    with _VIDEO_DECODE_SLOTS:
        key = (Path(path).resolve(), float(fps))
        with _VIDEO_READERS_LOCK:
            entry = _VIDEO_READERS.pop(key, None)
            if entry is not None:
                entry.lock.acquire()
            else:
                if len(_VIDEO_READERS) >= _MAX_VIDEO_READERS:
                    for stale_key, stale in list(_VIDEO_READERS.items()):
                        if stale.lock.acquire(blocking=False):
                            _VIDEO_READERS.pop(stale_key)
                            try:
                                stale.reader.close()
                            finally:
                                stale.lock.release()
                            break
                    else:
                        raise RuntimeError("Trajectory Studio video reader cache is busy")
                entry = _VideoReaderEntry(
                    reader=_PyAvVideoReader(key[0], fps=key[1]),
                    lock=threading.Lock(),
                )
                entry.lock.acquire()
            _VIDEO_READERS[key] = entry
        try:
            return entry.reader[index]
        finally:
            entry.lock.release()


def close_video_readers() -> None:
    with _VIDEO_READERS_LOCK:
        while _VIDEO_READERS:
            _, entry = _VIDEO_READERS.popitem(last=False)
            with entry.lock:
                entry.reader.close()


class SyntheticStudioSource(StudioSource):
    """Immediate, dependency-free demo covering navigation, manipulation and whole-body data."""

    def __init__(self, source_id: str = "demo") -> None:
        self.id = source_id
        self._views = [_demo_navigation(self.id), _demo_manipulation(self.id), _demo_whole_body(self.id)]

    def summary(self) -> SourceSummary:
        return SourceSummary(
            id=self.id,
            label="多形态演示",
            path="builtin://trajectory-studio-demo",
            profile="studio_demo",
            robot_type="multi",
            episode_count=len(self._views),
            camera_count=4,
            task_type="mixed",
        )

    def episodes(self, *, offset: int = 0, limit: int = 200, query: str = "") -> dict[str, Any]:
        items = [
            {
                "index": index,
                "episode_id": view.episode_id,
                "label": view.metadata["label"],
                "instruction": view.instruction,
                "frame_count": view.frame_count,
            }
            for index, view in enumerate(self._views)
            if not query or query.casefold() in f"{view.metadata['label']} {view.instruction}".casefold()
        ]
        return _episode_page(items, offset=offset, limit=limit)

    def episode(self, episode_index: int) -> EpisodeView:
        return self._views[int(episode_index)]

    def frame(self, episode_index: int, camera_id: str, frame_index: int) -> bytes:
        view = self.episode(episode_index)
        camera = next((item for item in view.cameras if item.id == camera_id), None)
        if camera is None:
            raise KeyError(camera_id)
        return _demo_camera_frame(view, camera, int(frame_index))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _episode_motion_score(episode: dict[str, Any]) -> float | None:
    """Estimate realized motion from LeRobot episode statistics without loading samples."""
    for low_suffix, high_suffix in (("q01", "q99"), ("min", "max")):
        low = episode.get(f"stats/observation.state/{low_suffix}")
        high = episode.get(f"stats/observation.state/{high_suffix}")
        score = _range_score(low, high)
        if score is not None:
            return score
    for low_suffix, high_suffix in (("q01", "q99"), ("min", "max")):
        low = episode.get(f"stats/action/{low_suffix}")
        high = episode.get(f"stats/action/{high_suffix}")
        score = _range_score(low, high)
        if score is not None:
            return score
    return None


def _range_score(low: Any, high: Any) -> float | None:
    try:
        low_values = np.asarray(low, dtype=np.float64).reshape(-1)
        high_values = np.asarray(high, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if not low_values.size or low_values.shape != high_values.shape:
        return None
    ranges = high_values - low_values
    finite = np.isfinite(ranges)
    if not finite.any():
        return None
    return float(np.maximum(ranges[finite], 0.0).sum())


def _episode_page(
    items: list[dict[str, Any]],
    *,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    total = len(items)
    start = max(0, int(offset))
    page_limit = max(1, min(int(limit), 500))
    page = items[start : start + page_limit]
    default_index = None
    if page:
        recommended = max(
            page,
            key=lambda item: (
                item.get("_motion_score") is not None,
                float(item.get("_motion_score") or 0.0),
                int(item.get("frame_count") or 0),
            ),
        )
        default_index = int(recommended["index"])
    public_items = []
    for item in page:
        public = {key: value for key, value in item.items() if not key.startswith("_")}
        public["recommended"] = public["index"] == default_index
        public_items.append(public)
    return {
        "items": public_items,
        "total": total,
        "offset": start,
        "limit": page_limit,
        "default_index": default_index,
    }


def _column_to_numeric(values: list[Any]) -> np.ndarray | None:
    if not values:
        return None
    first = next((item for item in values if item is not None), None)
    if first is None or isinstance(first, (str, bytes, dict)):
        return None
    try:
        if isinstance(first, (list, tuple, np.ndarray)):
            return np.stack([np.asarray(item, dtype=np.float64) for item in values])
        return np.asarray(values, dtype=np.float64)[:, None]
    except (TypeError, ValueError):
        return None


def _decode_image_cell(value: Any, *, root: Path) -> Image.Image:
    if isinstance(value, dict):
        if value.get("bytes"):
            return Image.open(BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            path = Path(value["path"])
            return Image.open(path if path.is_absolute() else root / path).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(BytesIO(value)).convert("RGB")
    if isinstance(value, str):
        path = Path(value)
        return Image.open(path if path.is_absolute() else root / path).convert("RGB")
    array = np.asarray(value)
    if array.ndim == 3:
        return Image.fromarray(np.asarray(array, dtype=np.uint8)).convert("RGB")
    raise ValueError(f"Unsupported image cell: {type(value).__name__}")


def _jpeg_bytes(image: Image.Image) -> bytes:
    image = image.convert("RGB")
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    return buffer.getvalue()


def _channel_id(key: str) -> str:
    return "".join(char if char.isalnum() else "-" for char in key.casefold()).strip("-")


def _camera_label(key: str) -> str:
    text = key.casefold()
    if "left" in text and "wrist" in text:
        return "左腕相机"
    if "right" in text and "wrist" in text:
        return "右腕相机"
    if "wrist" in text:
        return "腕部相机"
    if "overhead" in text or "top" in text:
        return "俯视相机"
    if "rear" in text:
        return "后视相机"
    if "left" in text:
        return "左侧相机"
    if "right" in text:
        return "右侧相机"
    if "head" in text:
        return "头部相机"
    return "主相机"


def _demo_track(
    channel_id: str,
    label: str,
    role: str,
    positions: np.ndarray,
    *,
    source_type: str = "state",
    comparison_group: str = "",
) -> TrajectoryChannel:
    indices = np.arange(len(positions), dtype=np.int64)
    deltas = np.gradient(positions, axis=0)
    norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    directions = deltas / np.maximum(norms, 1e-8)
    rounded_positions = np.asarray(positions).round(6)
    return TrajectoryChannel(
        id=channel_id,
        key=f"demo.{channel_id}",
        label=label,
        role=role,
        source_type=source_type,
        category=_demo_category(role),
        comparison_group=comparison_group or channel_id,
        positions=rounded_positions.tolist(),
        frame_indices=indices.tolist(),
        directions=directions.round(6).tolist(),
        source_shape=positions.shape,
        line_style="dashed" if source_type == "action" else "solid",
    )


def _demo_category(role: str) -> str:
    if "gripper" in role:
        return "gripper"
    if role.startswith("left_"):
        return "left_eef"
    if role.startswith("right_"):
        return "right_eef"
    if role in {"base", "root", "center"}:
        return "center"
    if role == "planned":
        return "planned"
    return "eef"


def _demo_signal(key: str, label: str, values: np.ndarray, labels: list[str]) -> SignalChannel:
    return SignalChannel(
        id=f"signal-{key}",
        key=key,
        label=label,
        values=values.round(6).tolist(),
        frame_indices=list(range(len(values))),
        dimension_labels=labels,
        source_shape=values.shape,
    )


def _demo_navigation(source_id: str) -> EpisodeView:
    frames = 180
    t = np.linspace(0.0, 1.0, frames)
    base = np.column_stack([5.4 * t, 1.4 * np.sin(t * math.pi * 1.7), 0.08 * np.sin(t * math.pi * 4)])
    plan = np.column_stack([5.4 * t, 1.5 * np.sin(t * math.pi * 1.7 + 0.08), np.zeros(frames)])
    cameras = [
        _demo_camera("front", "前视相机", base + [0.0, 0.0, 0.55], [1.0, 0.0, -0.08], 78.0, "base"),
        _demo_camera("left", "左侧相机", base + [0.0, 0.18, 0.42], [0.85, 0.5, -0.08], 72.0, "base"),
        _demo_camera("right", "右侧相机", base + [0.0, -0.18, 0.42], [0.85, -0.5, -0.08], 72.0, "base"),
        _demo_camera("rear", "后视相机", base + [-0.25, 0.0, 0.45], [-1.0, 0.0, -0.05], 70.0, "base"),
    ]
    yaw = np.arctan2(np.gradient(base[:, 1]), np.gradient(base[:, 0]))[:, None]
    trajectories = [
        _demo_track("base", "机体中心状态", "base", base, comparison_group="navigation-path"),
        _demo_track(
            "planned",
            "任务路径动作",
            "planned",
            plan,
            source_type="action",
            comparison_group="navigation-path",
        ),
    ]
    trajectories, support_frame = canonicalize_support_frame(trajectories)
    cameras = _canonicalize_demo_cameras(cameras, support_frame)
    return EpisodeView(
        source_id=source_id,
        episode_index=0,
        episode_id="demo-navigation",
        instruction="沿走廊前进，在开放区域左转并停在门口",
        task_type="navigation",
        robot_type="mobile_base",
        frame_count=frames,
        fps=10.0,
        support_frame=support_frame,
        cameras=cameras,
        trajectories=trajectories,
        signals=[_demo_signal("base_control", "底盘控制", np.column_stack([np.gradient(base[:, 0]), yaw]), ["速度", "偏航角"])],
        raw_fields=[],
        metadata={"label": "导航 · 多镜头", "profile": "studio_demo_navigation"},
    )


def _demo_manipulation(source_id: str) -> EpisodeView:
    frames = 150
    t = np.linspace(0.0, 1.0, frames)
    center = np.zeros((frames, 3))
    left = np.column_stack([0.35 + 0.24 * t, 0.22 - 0.1 * t, 0.72 + 0.12 * np.sin(t * math.pi)])
    right = np.column_stack([0.34 + 0.18 * t, -0.24 + 0.14 * t, 0.7 + 0.18 * np.sin(t * math.pi * 0.9)])
    cameras = [
        _demo_camera("base", "主相机", np.repeat([[0.0, 0.0, 1.1]], frames, axis=0), [1.0, 0.0, -0.35], 74.0, "center"),
        _demo_camera("left-wrist", "左腕相机", left, [1.0, -0.08, -0.22], 86.0, "left_eef"),
        _demo_camera("right-wrist", "右腕相机", right, [1.0, 0.08, -0.22], 86.0, "right_eef"),
        _demo_camera("overhead", "俯视相机", np.repeat([[0.45, 0.0, 1.65]], frames, axis=0), [0.0, 0.0, -1.0], 66.0),
    ]
    joints = np.column_stack([np.sin(t * math.pi * (1 + index * 0.05) + index * 0.2) for index in range(14)])
    trajectories = [
        _demo_track("center", "机体中心", "center", center),
        _demo_track("left-eef", "左末端", "left_eef", left),
        _demo_track("right-eef", "右末端", "right_eef", right),
    ]
    trajectories, support_frame = canonicalize_support_frame(trajectories)
    cameras = _canonicalize_demo_cameras(cameras, support_frame)
    return EpisodeView(
        source_id=source_id,
        episode_index=1,
        episode_id="demo-manipulation",
        instruction="双臂协同拿起容器并放到工作台中央",
        task_type="manipulation",
        robot_type="dual_arm",
        frame_count=frames,
        fps=15.0,
        support_frame=support_frame,
        cameras=cameras,
        trajectories=trajectories,
        signals=[_demo_signal("arm_joints", "双臂关节", joints, [f"J{index + 1}" for index in range(14)])],
        raw_fields=[],
        metadata={"label": "操作 · 双臂协同", "profile": "studio_demo_manipulation"},
    )


def _demo_whole_body(source_id: str) -> EpisodeView:
    frames = 210
    t = np.linspace(0.0, 1.0, frames)
    root = np.column_stack([1.8 * t, 0.12 * np.sin(t * math.pi * 3), 0.92 + 0.03 * np.sin(t * math.pi * 4)])
    left_hand = root + np.column_stack([0.25 + 0.18 * np.sin(t * math.pi), np.full(frames, 0.32), 0.28 + 0.15 * t])
    right_hand = root + np.column_stack([0.28 + 0.22 * np.sin(t * math.pi * 0.8), np.full(frames, -0.31), 0.2 + 0.24 * t])
    tracks = [
        _demo_track("root", "身体中心", "root", root),
        _demo_track("left-hand", "左臂末端", "left_eef", left_hand),
        _demo_track("right-hand", "右臂末端", "right_eef", right_hand),
    ]
    for track_index, (hand, sign) in enumerate(((left_hand, 1.0), (right_hand, -1.0)), start=1):
        points, edges, labels = _demo_five_finger_skeleton(hand, t=t, lateral_sign=sign)
        tracks[track_index] = replace(
            tracks[track_index],
            articulation_points=points.round(6).tolist(),
            articulation_edges=[list(edge) for edge in edges],
            articulation_labels=labels,
        )
    cameras = [
        _demo_camera("head", "头部相机", root + [0.08, 0.0, 0.62], [1.0, 0.0, -0.1], 82.0, "root"),
        _demo_camera("left-wrist", "左腕相机", left_hand, [1.0, -0.1, -0.2], 88.0, "left_eef"),
        _demo_camera("right-wrist", "右腕相机", right_hand, [1.0, 0.1, -0.2], 88.0, "right_eef"),
    ]
    joints = np.column_stack([0.7 * np.sin(t * math.pi * (1.5 + index * 0.025) + index * 0.18) for index in range(32)])
    tracks, support_frame = canonicalize_support_frame(tracks)
    cameras = _canonicalize_demo_cameras(cameras, support_frame)
    return EpisodeView(
        source_id=source_id,
        episode_index=2,
        episode_id="demo-whole-body",
        instruction="向前移动并用双手完成精细装配",
        task_type="whole_body",
        robot_type="humanoid_dexterous",
        frame_count=frames,
        fps=20.0,
        support_frame=support_frame,
        cameras=cameras,
        trajectories=tracks,
        signals=[_demo_signal("whole_body_joints", "全身与灵巧手关节", joints, [f"q{index + 1}" for index in range(32)])],
        raw_fields=[],
        metadata={"label": "全身 · 灵巧手", "profile": "studio_demo_whole_body"},
    )


def _demo_five_finger_skeleton(
    palms: np.ndarray,
    *,
    t: np.ndarray,
    lateral_sign: float,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...], list[str]]:
    points = np.zeros((len(palms), 16, 3), dtype=np.float64)
    points[:, 0] = palms
    edges: list[tuple[int, int]] = []
    labels = ["掌心"]
    finger_names = ("拇指", "食指", "中指", "无名指", "小指")
    lateral_offsets = (-0.048, -0.027, -0.009, 0.012, 0.032)
    for finger, (name, offset) in enumerate(zip(finger_names, lateral_offsets, strict=True)):
        base = 1 + finger * 3
        curl = 0.75 + 0.55 * np.sin(t * math.pi * 2.2 + finger * 0.31)
        for segment in range(3):
            length = 0.031 * (segment + 1)
            points[:, base + segment] = palms + np.column_stack(
                [
                    length * np.cos(curl * (segment + 1) / 3),
                    np.full(len(t), lateral_sign * offset),
                    -length * np.sin(curl * (segment + 1) / 3),
                ]
            )
            edges.append((0 if segment == 0 else base + segment - 1, base + segment))
            labels.append(f"{name}{'指尖' if segment == 2 else f'关节 {segment + 1}'}")
    return points, tuple(edges), labels


def _demo_camera_frame(view: EpisodeView, camera: CameraChannel, frame_index: int) -> bytes:
    width, height = 640, 360
    progress = max(0.0, min(1.0, frame_index / max(1, view.frame_count - 1)))
    palette = {
        "navigation": ((19, 31, 34), (90, 190, 174)),
        "manipulation": ((34, 28, 24), (232, 145, 84)),
        "whole_body": ((28, 30, 36), (131, 178, 255)),
    }
    background, accent = palette.get(view.task_type, ((28, 30, 32), (94, 190, 175)))
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    horizon = int(height * (0.54 + 0.04 * math.sin(progress * math.pi * 2)))
    draw.rectangle((0, horizon, width, height), fill=tuple(max(0, item - 7) for item in background))
    for line in range(8):
        x = int(width * line / 7)
        draw.line((width // 2, horizon, x, height), fill=(62, 68, 69), width=1)
    for line in range(5):
        y = horizon + int((height - horizon) * line / 5)
        draw.line((0, y, width, y), fill=(55, 60, 61), width=1)
    cx = int(width * (0.18 + 0.64 * progress))
    cy = int(horizon - 55 - 28 * math.sin(progress * math.pi))
    draw.ellipse((cx - 28, cy - 28, cx + 28, cy + 28), fill=accent)
    draw.line((cx, cy, cx + 58, cy - 30), fill=(237, 239, 235), width=5)
    draw.rectangle((22, height - 19, width - 22, height - 14), fill=(56, 67, 64))
    draw.rectangle(
        (22, height - 19, 22 + int((width - 44) * progress), height - 14),
        fill=accent,
    )
    return _jpeg_bytes(image)


def _demo_camera(
    key: str,
    label: str,
    positions: np.ndarray,
    forward: list[float],
    horizontal_fov_deg: float,
    attachment_role: str = "",
) -> CameraChannel:
    positions = np.asarray(positions, dtype=np.float64)
    forward_vector = np.asarray(forward, dtype=np.float64)
    forward_vector /= np.linalg.norm(forward_vector)
    forward_vectors = np.repeat(forward_vector[None], len(positions), axis=0)
    up_vector = np.asarray([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward_vector, up_vector))) > 0.95:
        up_vector = np.asarray([1.0, 0.0, 0.0])
    up_vector -= forward_vector * np.dot(forward_vector, up_vector)
    up_vector /= np.linalg.norm(up_vector)
    up_vectors = np.repeat(up_vector[None], len(positions), axis=0)
    vertical_fov_deg = math.degrees(
        2.0 * math.atan(math.tan(math.radians(horizontal_fov_deg) / 2.0) / (16.0 / 9.0))
    )
    return CameraChannel(
        id=key,
        key=key,
        label=label,
        source_kind="synthetic",
        calibration=CameraCalibration(
            positions=positions.round(6).tolist(),
            forward_vectors=forward_vectors.round(6).tolist(),
            up_vectors=up_vectors.round(6).tolist(),
            frame_indices=list(range(len(positions))),
            horizontal_fov_deg=horizontal_fov_deg,
            vertical_fov_deg=vertical_fov_deg,
            position_quality="synthetic",
            orientation_quality="synthetic",
            fov_quality="synthetic",
        ),
        image_size=(640, 360),
        attachment_role=attachment_role,
    )


def _canonicalize_demo_cameras(
    cameras: list[CameraChannel],
    support_frame,
) -> list[CameraChannel]:
    result = []
    for camera in cameras:
        calibration = camera.calibration
        if calibration is None:
            result.append(camera)
            continue
        transformed = canonicalize_camera_calibration(
            np.asarray(calibration.positions, dtype=np.float64),
            np.asarray(calibration.forward_vectors, dtype=np.float64),
            np.asarray(calibration.up_vectors, dtype=np.float64),
            frame_indices=np.asarray(calibration.frame_indices, dtype=np.int64),
            support_frame=support_frame,
            horizontal_fov_deg=calibration.horizontal_fov_deg,
            vertical_fov_deg=calibration.vertical_fov_deg,
            position_quality=calibration.position_quality,
            orientation_quality=calibration.orientation_quality,
            fov_quality=calibration.fov_quality,
        )
        result.append(
            CameraChannel(
                id=camera.id,
                key=camera.key,
                label=camera.label,
                source_kind=camera.source_kind,
                image_size=camera.image_size,
                calibration=transformed,
                attachment_role=camera.attachment_role,
            )
        )
    return result


__all__ = ["LeRobotStudioSource", "StudioSource", "SyntheticStudioSource"]
