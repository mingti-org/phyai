"""LeRobot v3 joint-position trajectory dataset."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from enactive.core.common.joint_action import (
    JointPositionActionContract,
    joint_vector_identity,
    normalize_joint_action_representation,
    openpi_bimanual_joint_delta_mask,
    resolve_joint_action_coordinates,
    validate_joint_anchor_axes,
    validate_joint_delta_mask,
)
from enactive.core.common.action_representation import ABSOLUTE_TARGET, CHUNK_ANCHOR
from enactive.core.common.understander_sampling import sample_history_indices
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    validate_physical_history_config,
    validate_visual_history_views,
)
from enactive.data.adapters import JOINT_POSITION_ACTION_CONTRACT, get_dataset_adapter, source_frame_block_size
from enactive.data.common.frame_sampling import build_frame_sampler
from enactive.data.common.lerobot_metadata import (
    feature_axis_labels,
    feature_image_channels,
    feature_image_size,
)
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    FiniteMixtureDataset,
    normalize_sampling_mode,
    source_sample_fraction,
)
from enactive.data.common.result import VLADataBuildResult
from enactive.data.common.video import PyAVTimestampReader, VideoReaderCache
from enactive.data.trajectory.post_transform_stats import (
    aggregate_post_transform_delta_pose_stats,
)
from enactive.core.common.json_utils import load_json_object as _read_json


logger = logging.getLogger(__name__)
JOINT_POSITION_PHYSICAL_CONTRACT = "joint_position_physical_v1"
_REQUIRED_CANONICAL_VIEWS = frozenset({"base", "left_wrist"})



def _load_task_lookup(meta_dir: Path) -> dict[int, str]:
    task_files = []
    direct = meta_dir / "tasks.parquet"
    if direct.is_file():
        task_files.append(direct)
    task_files.extend(sorted((meta_dir / "tasks").glob("chunk-*/file-*.parquet")))
    lookup: dict[int, str] = {}
    for path in task_files:
        for row in pq.read_table(path).to_pylist():
            task = str(row.get("task") or row.get("__index_level_0__") or "").strip()
            if not task:
                continue
            task_index = int(row["task_index"])
            previous = lookup.get(task_index)
            if previous is not None and previous != task:
                raise ValueError(
                    f"LeRobot task_index={task_index} maps to conflicting labels: "
                    f"{previous!r} versus {task!r}"
                )
            lookup[task_index] = task
    return lookup


def _version_major(value: Any) -> int:
    raw = str(value or "").strip().lower().removeprefix("v")
    try:
        return int(raw.split(".", 1)[0])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid LeRobot codebase_version: {value!r}") from exc


def _feature_width(info: dict[str, Any], key: str) -> int:
    feature = (info.get("features") or {}).get(key)
    shape = feature.get("shape") if isinstance(feature, dict) else None
    if not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int:
        raise ValueError(f"LeRobot feature {key!r} must have a one-dimensional shape")
    width = int(shape[0])
    if width <= 0:
        raise ValueError(f"LeRobot feature {key!r} has invalid shape {shape!r}")
    return width


def _feature_dimension_names(info: dict[str, Any], key: str, width: int) -> list[str]:
    feature = (info.get("features") or {}).get(key)
    names = feature_axis_labels(feature)
    if len(names) == width and all(names):
        return list(names)
    if feature.get("names") is not None:
        raise ValueError(f"LeRobot feature {key!r} must name all {width} axes")
    return [f"d{index}" for index in range(width)]


def _joint_vector_modalities(info: dict, action_contract: JointPositionActionContract) -> dict:
    width = action_contract.action_dim
    state = {"shape": [width], "absolute": True, "continuous": True,
             "dimension_names": _feature_dimension_names(info, "observation.state", width)}
    action = action_contract.action_metadata()
    for vector, key in ((state, "observation.state"), (action, "action")):
        feature = info["features"][key]
        for field in ("gripper_unit", "gripper_convention"):
            if field in feature and (not isinstance(feature[field], str) or not feature[field].strip()):
                raise ValueError(f"Recorded {key}.{field} must be a nonempty string")
        vector.update({field: feature[field] for field in ("units", "gripper_unit", "gripper_convention")
                       if field in feature})
    return {"state": {"joint_position": state}, "action": {"joint_position": action}}


def _source_action_contract(
    info: dict[str, Any], *, valid_action_dim: int, trajectory_representation: str,
    delta_action_mask: list[bool] | tuple[bool, ...] | None, action_reference_frame: str | None,
    normalized_grippers: tuple[int, ...], action_coordinates: dict | None = None,
) -> JointPositionActionContract:
    width = _feature_width(info, "action")
    if width != int(valid_action_dim):
        raise ValueError(f"Dataset action width {width} does not match valid_action_dim={valid_action_dim}")
    if _feature_width(info, "observation.state") != width:
        raise ValueError("Joint-position targets require equal state/action widths")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature.get("continuous", True) is not True:
            raise ValueError(f"Joint-position reader requires a continuous {key} vector")
        if (
            feature.get("absolute", True) is not True
            or feature.get("representation", ABSOLUTE_TARGET) != ABSOLUTE_TARGET
            or ("delta_mask" in feature and any(validate_joint_delta_mask(feature["delta_mask"], action_dim=width)))
        ):
            raise ValueError(f"Joint-position reader requires recorded absolute {key} values")
    if info["features"]["observation.state"].get("reference_frame", "robot") != "robot":
        raise ValueError("Joint-position observations require robot-frame proprioception")
    frame = info["features"]["action"].get("reference_frame", action_reference_frame or "robot")
    if action_reference_frame is not None and frame != action_reference_frame:
        raise ValueError("Data action_reference_frame conflicts with recorded action reference_frame")
    representation = normalize_joint_action_representation(trajectory_representation)
    if delta_action_mask is None:
        mask = openpi_bimanual_joint_delta_mask(width) if representation == CHUNK_ANCHOR else (False,) * width
    else:
        mask = validate_joint_delta_mask(delta_action_mask, action_dim=width)
        if representation == ABSOLUTE_TARGET and any(mask):
            raise ValueError("datasets[].delta_action_mask is only valid when trajectory_representation=chunk_anchor")
    contract = JointPositionActionContract(
        action_dim=width, representation=representation, delta_mask=mask,
        dimension_names=tuple(_feature_dimension_names(info, "action", width)),
        reference_frame=frame,
    )
    modalities = _joint_vector_modalities(info, contract)
    state = joint_vector_identity(modalities["state"]["joint_position"], width)
    coordinates = resolve_joint_action_coordinates(action_coordinates, contract) if action_coordinates is not None else None
    action = joint_vector_identity(modalities["action"]["joint_position"], width, coordinates=coordinates)
    validate_joint_anchor_axes(state, action, mask, normalized_grippers=normalized_grippers)
    return contract


def _summarize(values: np.ndarray) -> dict[str, Any]:
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Joint-position statistics require a non-empty matrix, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Joint-position state/action values must be finite")
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        # Some robot joints can be constant inside the physical width. The
        # explicit width keeps online normalization from mistaking them for
        # trailing model padding.
        "valid_dim": int(values.shape[1]),
    }


def _pad_stats(stats: dict[str, Any], width: int = 32) -> dict[str, Any]:
    valid_dim = int(stats["valid_dim"])
    if valid_dim > int(width):
        raise ValueError(f"Cannot pad {valid_dim} physical dimensions to width {int(width)}")
    result = dict(stats)
    for key in ("min", "max", "mean", "std", "q01", "q99"):
        values = list(result[key])
        result[key] = [*values, *([0.0] * (int(width) - len(values)))]
    return result


def _checkpoint_metadata(
    *,
    info: dict[str, Any],
    image_views: dict[str, str],
    norm_stats: dict[str, dict[str, Any]],
    action_contract: JointPositionActionContract,
    action_coordinates: dict | None = None,
) -> dict[str, Any]:
    video = {}
    features = info.get("features") or {}
    for canonical, source in image_views.items():
        feature = features[source]
        size = feature_image_size(feature)
        channels = feature_image_channels(feature)
        # Older joint datasets use unnamed CHW even when a small image makes
        # the channel axis ambiguous. Named/encoded geometry takes precedence.
        shape = feature.get("shape")
        if not feature_axis_labels(feature) and isinstance(shape, (list, tuple)) and len(shape) == 3:
            if size is None:
                size = (int(shape[2]), int(shape[1]))
            if channels is None:
                channels = int(shape[0])
        if size is None or channels is None or min(*size, channels) <= 0:
            raise ValueError(f"LeRobot video feature {source!r} requires positive width, height and channels")
        video[canonical] = {
            "source_key": source,
            "resolution": list(size),
            "channels": channels,
            "fps": float(info["fps"]),
        }
    return {
        "joint_position": {
            **({"action_coordinates": resolve_joint_action_coordinates(action_coordinates, action_contract)}
               if action_coordinates is not None else {}),
            "statistics": {
                "state": {"joint_position": norm_stats["state"]},
                "action": {"joint_position": norm_stats["action"]},
            },
            "modalities": {"video": video, **_joint_vector_modalities(info, action_contract)},
            "embodiment_tag": "joint_position",
            "robot_type": str(info.get("robot_type") or "unknown"),
        }
    }


@dataclass(frozen=True)
class _VideoSlice:
    path: Path
    from_timestamp: float


@dataclass(frozen=True)
class _Episode:
    episode_index: int
    length: int
    data_path: Path
    dataset_from_index: int
    dataset_to_index: int
    instruction: str
    videos: dict[str, _VideoSlice]


@dataclass
class _DataFile:
    columns: dict[str, list[Any]]
    first_index: int


class LeRobotV3JointPositionDataset(Dataset):
    """Map-style physical joint dataset backed by LeRobot v3 files.

    A source override or explicit episode ``task`` takes precedence over legacy
    ``tasks[0]`` for the instruction. Frame labels come from ``task_index``.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        image_views: dict[str, str],
        action_horizon: int,
        valid_action_dim: int,
        trajectory_representation: str = ABSOLUTE_TARGET,
        delta_action_mask: list[bool] | tuple[bool, ...] | None = None,
        action_reference_frame: str | None = None,
        normalized_gripper_indices: tuple[int, ...] = (),
        action_coordinates: dict | None = None,
        require_all_episodes: bool = True,
        data_file_cache_size: int = 2,
        video_file_cache_size: int = 3,
        video_decode_threads: int = 1,
        instruction_override: str | None = None,
        visual_memory: dict[str, Any] | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.instruction_override = (
            str(instruction_override).strip()
            if instruction_override is not None
            else None
        )
        if self.instruction_override == "":
            self.instruction_override = None
        self.meta_dir = self.root / "meta"
        self.info = _read_json(self.meta_dir / "info.json")
        if _version_major(self.info.get("codebase_version")) != 3:
            raise ValueError("joint_position currently requires a LeRobot v3 dataset")
        self._task_lookup = _load_task_lookup(self.meta_dir)

        self.action_horizon = int(action_horizon)
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        self.state_dim = _feature_width(self.info, "observation.state")
        self.action_contract = _source_action_contract(
            self.info, valid_action_dim=valid_action_dim, trajectory_representation=trajectory_representation,
            delta_action_mask=delta_action_mask, action_reference_frame=action_reference_frame,
            normalized_grippers=normalized_gripper_indices, action_coordinates=action_coordinates,
        )
        self.action_dim = self.action_contract.action_dim
        if self.state_dim > 32 or self.action_dim > 32:
            raise ValueError(
                f"Pi0.5 joint-position data supports at most 32 state/action dimensions, got "
                f"state={self.state_dim}, action={self.action_dim}"
            )
        self.trajectory_representation = self.action_contract.representation
        self.delta_action_mask = self.action_contract.delta_mask
        self.normalized_gripper_indices = tuple(normalized_gripper_indices)
        if any(
            type(index) is not int or not 0 <= index < self.action_dim
            for index in self.normalized_gripper_indices
        ):
            raise ValueError("Normalized gripper indices must be within the physical action width")

        self.image_views = {str(name): str(key) for name, key in image_views.items()}
        missing_views = _REQUIRED_CANONICAL_VIEWS.difference(self.image_views)
        if missing_views:
            raise ValueError(
                "joint_position image_views must map base and left_wrist; missing "
                f"{sorted(missing_views)}"
            )
        features = self.info.get("features") or {}
        for canonical, source in self.image_views.items():
            feature = features.get(source)
            if not isinstance(feature, dict) or feature.get("dtype") != "video":
                raise ValueError(
                    f"image_views.{canonical} must reference a video feature, got {source!r}"
                )

        memory_config = normalize_visual_memory_config(visual_memory)
        validate_physical_history_config(memory_config)
        self.visual_memory_history = (
            memory_config.get("history") if memory_config["type"] == "video_vit" else None
        )
        if self.visual_memory_history is not None:
            views = validate_visual_history_views(
                memory_config,
                current_views=[view for view in ("base", "left_wrist", "right_wrist") if view in self.image_views],
                history_views=self.image_views,
            )
            self.visual_memory_history = {**self.visual_memory_history, "views": list(views)}

        self.fps = float(self.info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"Invalid LeRobot fps: {self.fps!r}")
        self._data_path_template = str(self.info["data_path"])
        self._video_path_template = str(self.info["video_path"])
        self.data_file_cache_size = max(1, int(data_file_cache_size))
        self.video_file_cache_size = max(1, int(video_file_cache_size))
        self.video_decode_threads = int(video_decode_threads)
        if self.video_decode_threads <= 0:
            raise ValueError("video_decode_threads must be positive")
        self._data_cache: OrderedDict[Path, _DataFile] = OrderedDict()
        self._video_cache = VideoReaderCache[PyAVTimestampReader](self.video_file_cache_size)

        episodes = self._load_episodes()
        selected: list[_Episode] = []
        missing: list[Path] = []
        for episode in episodes:
            required_paths = [episode.data_path, *(item.path for item in episode.videos.values())]
            absent = [path for path in required_paths if not path.is_file()]
            if absent:
                missing.extend(absent)
                continue
            selected.append(episode)
        if require_all_episodes and missing:
            raise FileNotFoundError(
                f"LeRobot v3 joint-position dataset is incomplete: {len(missing)} required files "
                f"are missing; first missing file: {missing[0]}"
            )
        if not selected:
            raise FileNotFoundError(f"No complete episodes found under {self.root}")

        self._episodes = selected
        self._cumulative_lengths: list[int] = []
        total = 0
        for episode in selected:
            total += episode.length
            self._cumulative_lengths.append(total)
        self._length = total
        self.missing_file_count = len(missing)
        self.norm_stats, self._norm_stats_counts = self._compute_norm_stats()

    def _load_episodes(self) -> list[_Episode]:
        metadata_files = sorted((self.meta_dir / "episodes").glob("chunk-*/file-*.parquet"))
        if not metadata_files:
            raise FileNotFoundError(
                f"LeRobot v3 episode metadata was not found under {self.meta_dir / 'episodes'}"
            )
        rows: list[dict[str, Any]] = []
        for path in metadata_files:
            rows.extend(pq.read_table(path).to_pylist())
        rows.sort(key=lambda item: int(item["episode_index"]))

        episodes: list[_Episode] = []
        for row in rows:
            episode_index = int(row["episode_index"])
            data_chunk = int(row["data/chunk_index"])
            data_file = int(row["data/file_index"])
            data_path = self.root / self._data_path_template.format(
                chunk_index=data_chunk,
                file_index=data_file,
            )
            episode_task = row.get("task")
            instruction = episode_task.strip() if isinstance(episode_task, str) else ""
            if not instruction:
                tasks = row.get("tasks")
                if tasks and tasks[0] is not None:
                    instruction = str(tasks[0]).strip()
            if not instruction:
                raise ValueError(f"LeRobot v3 episode {episode_index} has no instruction task")
            videos: dict[str, _VideoSlice] = {}
            for canonical, source in self.image_views.items():
                prefix = f"videos/{source}"
                video_path = self.root / self._video_path_template.format(
                    video_key=source,
                    chunk_index=int(row[f"{prefix}/chunk_index"]),
                    file_index=int(row[f"{prefix}/file_index"]),
                )
                videos[canonical] = _VideoSlice(
                    path=video_path,
                    from_timestamp=float(row[f"{prefix}/from_timestamp"]),
                )
            dataset_from = int(row["dataset_from_index"])
            dataset_to = int(row["dataset_to_index"])
            length = int(row["length"])
            if dataset_to - dataset_from != length or length <= 0:
                raise ValueError(
                    f"LeRobot v3 episode {episode_index} has inconsistent offsets/length"
                )
            episodes.append(
                _Episode(
                    episode_index=episode_index,
                    length=length,
                    data_path=data_path,
                    dataset_from_index=dataset_from,
                    dataset_to_index=dataset_to,
                    instruction=self.instruction_override or instruction,
                    videos=videos,
                )
            )
        return episodes

    def _load_data_file(self, path: Path) -> _DataFile:
        cached = self._data_cache.pop(path, None)
        if cached is not None:
            self._data_cache[path] = cached
            return cached
        names = (
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        )
        table = pq.read_table(path, columns=list(names))
        columns = {name: table[name].to_pylist() for name in names}
        if not columns["index"]:
            raise ValueError(f"LeRobot v3 data file is empty: {path}")
        loaded = _DataFile(columns=columns, first_index=int(columns["index"][0]))
        self._data_cache[path] = loaded
        while len(self._data_cache) > self.data_file_cache_size:
            self._data_cache.popitem(last=False)
        return loaded

    def _compute_norm_stats(self) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
        state_parts: list[np.ndarray] = []
        action_parts: list[np.ndarray] = []
        for episode in self._episodes:
            data = self._load_data_file(episode.data_path)
            start = episode.dataset_from_index - data.first_index
            stop = start + episode.length
            states = np.asarray(data.columns["observation.state"][start:stop], dtype=np.float32)
            absolute_actions = np.asarray(data.columns["action"][start:stop], dtype=np.float32)
            if states.ndim != 2 or absolute_actions.ndim != 2 or states.shape[1] != self.state_dim or absolute_actions.shape[1] != self.action_dim:
                raise ValueError(
                    "LeRobot feature metadata does not match parquet values: "
                    f"state={states.shape}, action={absolute_actions.shape}"
                )
            for field, values in (("state", states), ("action", absolute_actions)):
                grippers = values[:, self.normalized_gripper_indices]
                if np.any((grippers < 0.0) | (grippers > 1.0)):
                    raise ValueError(f"Joint-position {field} normalized gripper values must be in [0, 1]")
            state_parts.append(states)
            if self.action_contract.is_absolute_target:
                action_parts.append(absolute_actions)
            else:
                # Match the actual valid H-step training targets. Padded tail
                # steps are excluded because the feature adapter masks them.
                for step in range(min(self.action_horizon, episode.length)):
                    action_parts.append(
                        self._relative_action_rows(
                            absolute_actions[step:],
                            states[: episode.length - step],
                        )
                    )
        state = np.concatenate(state_parts, axis=0)
        action = np.concatenate(action_parts, axis=0)
        return (
            {
                "state": _pad_stats(_summarize(state)),
                "action": _pad_stats(_summarize(action)),
            },
            {"state": len(state), "action": len(action)},
        )

    def _relative_action_rows(
        self,
        absolute_actions: np.ndarray,
        anchor_states: np.ndarray,
    ) -> np.ndarray:
        actions = np.asarray(absolute_actions, dtype=np.float32)
        states = np.asarray(anchor_states, dtype=np.float32)
        if actions.shape != states.shape or actions.ndim != 2:
            raise ValueError(
                "Chunk-anchor joint-position statistics require matching action/state rows, "
                f"got action={actions.shape} state={states.shape}"
            )
        converted = actions.copy()
        mask = np.asarray(self.delta_action_mask, dtype=np.bool_)
        converted[:, mask] -= states[:, mask]
        return np.ascontiguousarray(converted, dtype=np.float32)

    def _video_reader(self, path: Path) -> PyAVTimestampReader:
        return self._video_cache.get_or_open(path, lambda: PyAVTimestampReader.open(path, self.video_decode_threads))

    def _decode_video_frame(self, source: _VideoSlice, timestamp: float) -> np.ndarray:
        target = float(source.from_timestamp) + float(timestamp)
        try:
            frame = self._video_reader(source.path).read(target, 0.5 / self.fps)
            if frame is None:
                raise ValueError(f"Could not decode frame at {target:.6f}s from {source.path}")
            return np.ascontiguousarray(frame, dtype=np.uint8)
        except BaseException:
            self._video_cache.discard(source.path)
            raise

    def clear_runtime_caches(self) -> None:
        self._data_cache.clear()
        self._video_cache.clear()

    def _validate_reviewed_rows(self, episode: _Episode, first_frame: int, last_frame: int) -> None:
        data = self._load_data_file(episode.data_path)
        start = episode.dataset_from_index - data.first_index
        for frame in range(first_frame, last_frame + 1):
            row = start + frame
            if (
                not 0 <= row < len(data.columns["index"])
                or data.columns["episode_index"][row] != episode.episode_index
                or data.columns["frame_index"][row] != frame
            ):
                raise ValueError(f"Annotated action row mismatch at episode {episode.episode_index} frame {frame}")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_data_cache"] = OrderedDict()
        return state

    def __del__(self) -> None:
        try:
            self.clear_runtime_caches()
        except Exception:
            pass

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        episode_slot = bisect_right(self._cumulative_lengths, index)
        episode_start = 0 if episode_slot == 0 else self._cumulative_lengths[episode_slot - 1]
        frame_index = int(index - episode_start)
        episode = self._episodes[episode_slot]
        data = self._load_data_file(episode.data_path)
        row_index = episode.dataset_from_index - data.first_index + frame_index
        if row_index < 0 or row_index >= len(data.columns["index"]):
            raise IndexError(
                f"Episode {episode.episode_index} frame {frame_index} falls outside {episode.data_path}"
            )
        if int(data.columns["episode_index"][row_index]) != episode.episode_index:
            raise ValueError(
                f"Episode metadata/data mismatch at {episode.episode_index}:{frame_index}"
            )

        timestamp = float(data.columns["timestamp"][row_index])
        rgb_views = {
            name: self._decode_video_frame(source, timestamp)
            for name, source in episode.videos.items()
        }
        state = np.asarray(data.columns["observation.state"][row_index], dtype=np.float32)
        action_rows = []
        action_is_pad = []
        for step in range(self.action_horizon):
            source_frame = min(frame_index + step, episode.length - 1)
            source_row = episode.dataset_from_index - data.first_index + source_frame
            action_rows.append(data.columns["action"][source_row])
            action_is_pad.append(frame_index + step >= episode.length)
        actions = np.asarray(action_rows, dtype=np.float32)
        actions = self.action_contract.to_model_space(actions, state)
        task_index = int(data.columns["task_index"][row_index])
        resolved_subtask = self._task_lookup.get(task_index)
        subtask = resolved_subtask or episode.instruction
        result = {
            "rgb_views": rgb_views,
            "state": state,
            "actions": actions,
            "instruction": episode.instruction,
            # The shared training stack calls this field CoT. For Pi0.5 it is
            # the frame-level semantic subtask resolved from LeRobot metadata.
            "cot": subtask,
            "sample_meta": {
                "source": "joint_position_trajectory",
                "episode_index": episode.episode_index,
                "frame_index": int(data.columns["frame_index"][row_index]),
                "task_index": task_index,
                "instruction": episode.instruction,
                "subtask": subtask,
                "subtask_source": (
                    "task_index" if resolved_subtask is not None else "episode_instruction_fallback"
                ),
                "trajectory_representation": self.trajectory_representation,
                "action_is_pad": np.asarray(action_is_pad, dtype=np.bool_),
            },
        }
        history = self.visual_memory_history
        if history is not None:
            start = episode.dataset_from_index - data.first_index
            timestamps = np.asarray(data.columns["timestamp"][start:row_index + 1], dtype=np.float64)
            if start < 0 or len(timestamps) != frame_index + 1 or any(
                int(value) != episode.episode_index
                for value in data.columns["episode_index"][start:row_index + 1]
            ):
                raise ValueError(f"Episode metadata/data history mismatch at {episode.episode_index}:{frame_index}")
            sampling = dict(history.get("sampling") or {"mode": "timestamp"})
            sampling.setdefault("num_frames", history["num_frames"])
            sampling.setdefault("interval_seconds", history["interval_seconds"])
            indices = sample_history_indices(timestamps=timestamps, config=sampling)
            history_by_view = {}
            for view in history["views"]:
                # Reuse the current RGB and decode each boundary-padded row once.
                decoded = {frame_index: rgb_views[view]}
                for history_index in np.unique(indices):
                    if int(history_index) not in decoded:
                        decoded[int(history_index)] = self._decode_video_frame(
                            episode.videos[view], float(timestamps[history_index])
                        )
                history_by_view[view] = [decoded[int(i)] for i in indices]
            result["visual_memory_frames"] = history_by_view
            result["visual_memory_frame_gaps"] = np.asarray(
                (timestamps[indices] - timestamp) / history["interval_seconds"], dtype=np.float32
            )
            result["sample_meta"]["visual_memory_indices"] = indices
            result["sample_meta"]["visual_memory_view_names"] = list(history["views"])
        return result


class JointPositionMixtureDataset(FiniteMixtureDataset):
    """Finite mixture exposing the joint-position physical eval contract."""

    sample_contract = JOINT_POSITION_PHYSICAL_CONTRACT
    metadata_key = "joint_position"

    @classmethod
    def inspect_replay_metadata(cls, entry: dict, representation: str) -> dict:
        """Inspect recorded vector identity without opening videos, Parquet or computing statistics."""
        info = _read_json(Path(entry["path"]).expanduser() / "meta" / "info.json")
        if _version_major(info.get("codebase_version")) != 3:
            raise ValueError("joint_position currently requires a LeRobot v3 dataset")
        adapter = get_dataset_adapter(entry["adapter"])
        action = _source_action_contract(
            info, valid_action_dim=adapter.action_dim, trajectory_representation=representation,
            delta_action_mask=entry.get("delta_action_mask"), action_reference_frame=entry.get("action_reference_frame"),
            normalized_grippers=adapter.normalized_gripper_indices,
        )
        return {cls.metadata_key: {"robot_type": info.get("robot_type"), "modalities": _joint_vector_modalities(info, action)}}

    def __init__(self, components, *, reference, seed: int, sampling_mode: str, shuffle_indices: bool = True):
        super().__init__(components, seed=seed, sampling_mode=sampling_mode, shuffle_indices=shuffle_indices)
        self.action_dim = reference.action_dim
        self.state_dim = reference.state_dim
        self.action_contract = reference.action_contract
        self.trajectory_representation = reference.trajectory_representation
        self.delta_action_mask = reference.delta_action_mask
        self.image_views = reference.image_views
        self.info = reference.info
        self.root = reference.root
        self.fps = reference.fps

    def iter_episode_indices(
        self, *, step: int, frame_intervals: Mapping[int, tuple[int, int]] | None = None
    ) -> Iterator[int]:
        """Yield existing mixture indices in source/episode/frame order.

        Select the next available frame at least ``step`` frames later, while
        retaining each source's configured subset. An annotated inclusive interval
        fixes the first anchor and its stride and verifies every action row's
        stored episode and frame before yielding anchors for that interval.
        """
        if step < 1:
            raise ValueError("Episode sample step must be positive")
        for component_idx, (component, _) in enumerate(self.components):
            subset = component if isinstance(component, DeterministicFractionDataset) else None
            dataset = subset.dataset if subset is not None else component
            episode_start = 0
            for episode in dataset._episodes:
                interval = (
                    (0, episode.length - 1)
                    if frame_intervals is None
                    else frame_intervals.get(episode.episode_index)
                )
                if interval is None:
                    episode_start += episode.length
                    continue
                frame, last = interval
                if not 0 <= frame <= last < episode.length:
                    raise ValueError(f"Annotated frame interval exceeds episode {episode.episode_index}")
                if frame_intervals is not None:
                    dataset._validate_reviewed_rows(episode, frame, last)
                while frame <= last:
                    source_index = episode_start + frame
                    sample_index = (
                        subset.index_for_source(source_index) if subset is not None else source_index
                    )
                    if sample_index is None:
                        frame += 1 if frame_intervals is None else step
                        continue
                    yield self.index_for_component(component_idx, sample_index)
                    frame += step
                episode_start += episode.length

    def iter_reviewed_episode_indices(self, *, step: int, frame_intervals: Mapping[int, tuple[int, int]]) -> Iterator[int]:
        """Verify every recorded row of each reviewed interval, not just sampled anchors."""
        return self.iter_episode_indices(step=step, frame_intervals=frame_intervals)

    def reviewed_absolute_actions(self, sample: dict) -> np.ndarray:
        if sample["sample_meta"].get("trajectory_representation") != self.action_contract.representation:
            raise ValueError("Reviewed sample action representation differs from the admitted reader")
        return self.action_contract.to_absolute(sample["actions"], sample["state"])

    def clear_runtime_caches(self) -> None:
        for dataset, _ in self.components:
            child = getattr(dataset, "dataset", dataset)
            clear = getattr(child, "clear_runtime_caches", None)
            if callable(clear):
                clear()


def _merge_joint_norm_stats(datasets: list[LeRobotV3JointPositionDataset]) -> dict:
    merged = {}
    for field in ("state", "action"):
        block = aggregate_post_transform_delta_pose_stats(
            [(dataset.norm_stats[field], dataset._norm_stats_counts[field]) for dataset in datasets]
        )
        if block is None:
            raise ValueError(f"Could not merge joint-position {field} statistics")
        valid_dims = {int(dataset.norm_stats[field]["valid_dim"]) for dataset in datasets}
        if len(valid_dims) != 1:
            raise ValueError(
                f"joint_position sources have incompatible {field} valid dimensions: "
                f"{sorted(valid_dims)}"
            )
        block["valid_dim"] = valid_dims.pop()
        merged[field] = block
    return merged


def _mixture_identity(dataset: LeRobotV3JointPositionDataset, *, require_named_axes: bool) -> tuple:
    info = dataset.info
    robot = info.get("robot_type")
    if require_named_axes:
        if not isinstance(robot, str) or robot.strip().lower() in ("", "unknown"):
            raise ValueError("Mixtures with joint_action_coordinates require an explicit robot_type on every source")
        for key in ("action", "observation.state"):
            names = feature_axis_labels(info["features"][key])
            if (len(set(names)) != dataset.action_dim or len(names) != dataset.action_dim
                    or any(not name or (name.startswith("d") and name[1:].isdigit()) for name in names)):
                raise ValueError(f"Mixtures with joint_action_coordinates require explicit, unique {key} axes")
    return robot, _joint_vector_modalities(info, dataset.action_contract), dataset.normalized_gripper_indices


def build_joint_position_trajectory_data(
    *,
    config: dict[str, Any],
    training_args,
    action_horizon: int,
    world_size: int,
    rank: int,
    is_main_process: bool,
    traj_repr: str,
    inspect_sample: bool = True,
    data_args=None,
    **_: Any,
) -> VLADataBuildResult:
    entries = config.get("datasets", [])
    if not entries:
        raise ValueError("joint_position requires at least one dataset entry")
    sampling_mode = normalize_sampling_mode(config.get("sampling"))
    block_frames = source_frame_block_size(entries)
    datasets = []
    components = []
    state_layouts = []
    mixture_identity = None
    seed = int(config.get("seed", getattr(training_args, "seed", 42)))
    for entry_index, entry in enumerate(entries):
        image_views = entry.get("image_views")
        if not isinstance(image_views, dict):
            raise ValueError("joint_position requires datasets[].image_views")
        adapter = get_dataset_adapter(entry.get("adapter"))
        if adapter.action_contract != JOINT_POSITION_ACTION_CONTRACT or adapter.action_dim is None:
            raise ValueError(f"Adapter {adapter.name!r} does not declare a joint-position action contract")
        if traj_repr not in adapter.action_representations:
            raise ValueError(
                f"Adapter {adapter.name!r} allows only {sorted(adapter.action_representations)}; "
                f"got trajectory_representation={traj_repr!r}"
            )
        child = LeRobotV3JointPositionDataset(
            entry["path"],
            image_views=image_views,
            action_horizon=action_horizon,
            valid_action_dim=int(adapter.action_dim),
            trajectory_representation=traj_repr,
            delta_action_mask=entry.get("delta_action_mask"),
            action_reference_frame=entry.get("action_reference_frame"),
            normalized_gripper_indices=adapter.normalized_gripper_indices,
            action_coordinates=config.get("joint_action_coordinates"),
            require_all_episodes=bool(entry.get("require_all_episodes", True)),
            data_file_cache_size=int(entry.get("data_file_cache_size", 2)),
            video_file_cache_size=int(entry.get("video_file_cache_size", len(image_views))),
            video_decode_threads=int(entry.get("video_decode_threads", 1)),
            instruction_override=entry.get("instruction_override"),
            visual_memory=getattr(data_args, "visual_memory_config", None),
        )
        if len(entries) > 1:
            identity = _mixture_identity(child, require_named_axes="joint_action_coordinates" in config)
            if datasets and (identity != mixture_identity or child.image_views != datasets[0].image_views
                             or child.fps != datasets[0].fps):
                raise ValueError(
                    "joint_position dataset sources have incompatible physical contracts: "
                    f"{datasets[0].root} versus {child.root}"
                )
            mixture_identity = identity
        datasets.append(child)
        axis_names = _feature_dimension_names(child.info, "observation.state", child.state_dim)
        state_layouts.append(tuple((name, 1) for name in axis_names))
        component = child
        sample_fraction = source_sample_fraction(entry)
        if sample_fraction < 1.0:
            component = DeterministicFractionDataset(
                child,
                sample_fraction=sample_fraction,
                seed=seed + entry_index,
            )
        components.append((component, str(child.root)))
    reference = datasets[0]
    dataset = JointPositionMixtureDataset(
        components,
        reference=reference,
        seed=seed,
        sampling_mode=sampling_mode,
        shuffle_indices=block_frames is None,
    )
    norm_stats = _merge_joint_norm_stats(datasets)
    if inspect_sample:
        sample = dataset[0]
        if sample["actions"].shape != (action_horizon, dataset.action_dim):
            raise ValueError("joint_position sample failed the physical action contract")
        dataset.clear_runtime_caches()
    sampler = build_frame_sampler(
        dataset, config=config, training_args=training_args, world_size=world_size, rank=rank, block_frames=block_frames,
    )
    if is_main_process:
        logger.info(
            "LeRobot v3 joint-position dataset ready: frames=%d episodes=%d state_dim=%d "
            "action_dim=%d representation=%s delta_dims=%d views=%s missing_files=%d "
            "sources=%d mixture=%s",
            len(dataset),
            sum(len(child._episodes) for child in datasets),
            reference.state_dim,
            reference.action_dim,
            reference.trajectory_representation,
            sum(reference.delta_action_mask),
            sorted(reference.image_views),
            sum(child.missing_file_count for child in datasets),
            len(datasets),
            dataset.component_summary(),
        )
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        sample_contract=JOINT_POSITION_PHYSICAL_CONTRACT,
        train_sampler=sampler,
        checkpoint_metadata=_checkpoint_metadata(
            info=reference.info,
            image_views=reference.image_views,
            norm_stats=norm_stats,
            action_contract=reference.action_contract,
            action_coordinates=config.get("joint_action_coordinates"),
        ),
        state_layouts=tuple(state_layouts),
    )


build_joint_position_trajectory_data.replay_reader = JointPositionMixtureDataset


__all__ = [
    "JOINT_POSITION_PHYSICAL_CONTRACT",
    "LeRobotV3JointPositionDataset",
    "JointPositionMixtureDataset",
    "build_joint_position_trajectory_data",
]
