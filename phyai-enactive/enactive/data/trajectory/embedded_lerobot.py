"""Shared LeRobot v2 embedded-image physical observation/action reader."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterator
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.utils.data import Dataset

from enactive.core.common.quantiles import NORMALIZATION_ARITHMETICS
from enactive.core.common.understander_sampling import sample_history_indices
from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    validate_physical_history_config,
    validate_visual_history_views,
)
from enactive.data.common.result import VLADataBuildResult, physical_state_layout
from enactive.data.common.frame_sampling import build_frame_sampler
from enactive.data.common.lerobot_metadata import feature_axis_labels
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    source_sample_fraction,
)
from enactive.core.common.json_utils import load_json_object as _read_json

logger = logging.getLogger(__name__)
_IMAGE_VIEWS = {"base": "image", "left_wrist": "wrist_image"}



def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _decode_image(value: dict) -> np.ndarray:
    if not isinstance(value, dict) or not value.get("bytes"):
        raise ValueError("OpenPI LIBERO image cells must contain embedded image bytes")
    with Image.open(BytesIO(value["bytes"])) as image:
        uint8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
    # LeRobot's FP32 /255 -> *255 -> uint8 round-trip is exactly the identity
    # for all 256 uint8 values. Keep decoded pixels unchanged and defer actual
    # preprocessing to the model device instead of doing arithmetic here.
    return np.ascontiguousarray(uint8)


def _parquet_has_expected_rows(path: Path, expected_rows: int) -> bool:
    if not path.is_file() or path.with_suffix(path.suffix + ".aria2").exists():
        return False
    try:
        return pq.ParquetFile(path).metadata.num_rows == int(expected_rows)
    except (OSError, pyarrow.ArrowException, ValueError, TypeError) as exc:
        logger.debug("Unable to inspect parquet metadata for %s: %s", path, exc)
        return False


def _recorded_control_mode(info: dict, expected: str | None) -> str | None:
    action = (info.get("features") or {}).get("actions") or {}
    if (action.get("representation", "step_delta") != "step_delta" or action.get("absolute", False) is not False
            or action.get("action_contract", "control_command") != "control_command" or "delta_mask" in action):
        raise ValueError("Embedded-image replay requires recorded step_delta controller commands")
    modes = [mode for mode in (expected, info.get("control_mode"), action.get("control_mode")) if mode is not None]
    if modes and (any(not isinstance(mode, str) or not mode.strip() for mode in modes) or len(set(modes)) != 1):
        raise ValueError("Recorded control_mode differs from the reader")
    return modes[0] if modes else None


def _vector_modalities(features: dict, norm_stats: dict, control_mode: str | None) -> dict:
    modalities = {}
    for modality, source in (("state", "state"), ("action", "actions")):
        feature = features.get(source) or {}
        if feature.get("continuous", True) is not True:
            raise ValueError(f"Physical feature {source!r} must be continuous")
        shape = feature.get("shape")
        stats = norm_stats.get(source, {})
        if shape is None:
            shape = [stats.get("valid_dim", len(stats.get("q01", ())))]
        if not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0:
            raise ValueError(f"Physical feature {source!r} must declare a positive vector shape")
        if stats and any(len(stats[key]) < shape[0] for key in ("q01", "q99")):
            raise ValueError(f"{source!r} statistics do not cover its {shape[0]} physical dimensions")
        vector = {"source_key": source, "shape": shape, "continuous": True}
        names = feature_axis_labels(feature)
        if names:
            if len(names) != shape[0] or not all(names) or len(set(names)) != len(names):
                raise ValueError(f"Physical feature {source!r} needs one distinct name for each declared axis")
            vector["dimension_names"] = list(names)
        vector.update({key: feature[key] for key in ("absolute", "representation", "delta_mask", "units",
                       "reference_frame", "gripper_unit", "gripper_convention") if key in feature})
        modalities[modality] = {source: vector}
    if control_mode is not None:
        modalities["action"]["actions"].update(
            representation="step_delta", control_mode=control_mode, action_contract="control_command",
        )
    return modalities


class EmbeddedImageLeRobotDataset(Dataset):
    """Map-style embedded-image source emitting physical, model-neutral samples."""

    versions = ("v2.0",)
    source_name = "libero_trajectory"
    expected_state_dim = None
    expected_action_dim = None
    default_supervise_repeated_action_tail = False
    default_normalization_arithmetic = "float32"
    default_norm_relative_path = "meta/openpi_norm_stats.json"

    @classmethod
    def inspect_replay_metadata(cls, entry: dict, representation: str) -> dict:
        root = Path(entry["path"]).expanduser()
        info = _read_json(root / "meta/info.json")
        if str(info.get("codebase_version")) not in cls.versions or representation != "step_delta":
            raise ValueError(f"{cls.sample_contract} requires step_delta commands in LeRobot {cls.versions}")
        features = info.get("features") or {}
        control_mode = _recorded_control_mode(info, cls.control_mode)
        for key, width in (("state", cls.expected_state_dim), ("actions", cls.expected_action_dim)):
            if width is not None and (features.get(key) or {}).get("shape") != [width]:
                raise ValueError(f"{cls.sample_contract} requires {key} shape [{width}]")
        stats = {}
        if any(not (features.get(key) or {}).get("shape") for key in ("state", "actions")):
            payload = _read_json(Path(entry.get("norm_stats_path", root / cls.default_norm_relative_path)).expanduser())
            stats = payload.get("norm_stats", payload)
        block = {"modalities": _vector_modalities(features, stats, control_mode),
                 "robot_type": str(info.get("robot_type") or "unknown")}
        if control_mode is not None:
            block["control_mode"] = control_mode
        return {cls.metadata_key: block}

    def __init__(
        self,
        root: str | Path,
        *,
        norm_stats_path: str | Path | None = None,
        action_horizon: int = 10,
        require_all_episodes: bool = True,
        episode_cache_size: int = 2,
        visual_memory: dict | None = None,
        seed: int = 42,
        supervise_repeated_action_tail: bool | None = None,
        normalization_arithmetic: str | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.seed = int(seed)
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.meta_dir = self.root / "meta"
        self.info = _read_json(self.meta_dir / "info.json")
        if str(self.info.get("codebase_version")) not in self.versions:
            raise ValueError(f"{self.source_name} requires LeRobot version in {self.versions}")
        self.supervise_repeated_action_tail = (
            self.default_supervise_repeated_action_tail
            if supervise_repeated_action_tail is None
            else supervise_repeated_action_tail
        )
        if type(self.supervise_repeated_action_tail) is not bool:
            raise ValueError("supervise_repeated_action_tail must be a boolean")
        self.normalization_arithmetic = (
            self.default_normalization_arithmetic if normalization_arithmetic is None else normalization_arithmetic
        )
        if self.normalization_arithmetic not in NORMALIZATION_ARITHMETICS:
            raise ValueError(f"normalization_arithmetic must be {' or '.join(NORMALIZATION_ARITHMETICS)}")
        for name, expected in (("state", self.expected_state_dim), ("actions", self.expected_action_dim)):
            if expected is not None and (self.info.get("features", {}).get(name, {}).get("shape") != [expected]):
                raise ValueError(f"{self.source_name} requires {name} shape [{expected}]")
        memory = normalize_visual_memory_config(visual_memory)
        validate_physical_history_config(memory)
        self.visual_memory_history = memory.get("history") if memory["type"] == "video_vit" else None
        if self.visual_memory_history is not None:
            views = validate_visual_history_views(memory, current_views=_IMAGE_VIEWS, history_views=_IMAGE_VIEWS)
            self.visual_memory_history = {**self.visual_memory_history, "views": list(views)}
        self.action_horizon = int(action_horizon)
        self.episode_cache_size = max(1, int(episode_cache_size))
        self._episode_cache: OrderedDict[int, dict[str, list | pyarrow.ChunkedArray]] = OrderedDict()
        self._data_path_template = str(self.info["data_path"])
        self._chunks_size = int(self.info["chunks_size"])

        stats_path = (
            Path(norm_stats_path).expanduser().resolve()
            if norm_stats_path is not None
            else self.root / self.default_norm_relative_path
        )
        stats_payload = _read_json(stats_path)
        self.norm_stats = stats_payload.get("norm_stats", stats_payload)
        if not all(key in self.norm_stats for key in ("state", "actions")):
            raise ValueError(f"OpenPI norm stats must contain state and actions: {stats_path}")

        for name, expected in (("state", self.expected_state_dim), ("actions", self.expected_action_dim)):
            if expected is not None:
                stats = dict(self.norm_stats[name])
                for key in ("q01", "q99"):
                    values = np.asarray(stats.get(key), dtype=np.float64)
                    if values.shape != (expected,) or not np.isfinite(values).all():
                        raise ValueError(f"{self.source_name} {name}.{key} requires {expected} finite values")
                if np.any(np.asarray(stats["q99"]) < np.asarray(stats["q01"])):
                    raise ValueError(f"{self.source_name} {name} quantiles are decreasing")
                if (
                    stats.get("normalization_arithmetic", self.normalization_arithmetic)
                    != self.normalization_arithmetic
                ):
                    raise ValueError("Source normalization_arithmetic conflicts with normalization statistics")
                stats.update(valid_dim=expected, normalization_arithmetic=self.normalization_arithmetic)
                self.norm_stats[name] = stats

        tasks = _read_jsonl(self.meta_dir / "tasks.jsonl")
        self.tasks = {int(item["task_index"]): str(item["task"]) for item in tasks}
        episodes = _read_jsonl(self.meta_dir / "episodes.jsonl")
        selected: list[tuple[int, int, Path]] = []
        missing: list[Path] = []
        for item in episodes:
            episode_index = int(item["episode_index"])
            path = self._episode_path(episode_index)
            length = int(item["length"])
            if _parquet_has_expected_rows(path, length):
                selected.append((episode_index, length, path))
            else:
                missing.append(path)
        if require_all_episodes and missing:
            raise FileNotFoundError(
                f"OpenPI LIBERO dataset is incomplete: {len(missing)} episode parquet files are missing; "
                f"first missing file: {missing[0]}"
            )
        if not selected:
            raise FileNotFoundError(f"No LIBERO episode parquet files found under {self.root / 'data'}")

        if self.expected_state_dim is not None:
            episode_ids = [episode for episode, _, _ in selected]
            if len(set(episode_ids)) != len(episode_ids):
                raise ValueError("Episode catalogue contains duplicate episode indices")
            if require_all_episodes and (
                len(selected) != self.info.get("total_episodes")
                or sum(length for _, length, _ in selected) != self.info.get("total_frames")
            ):
                raise ValueError("Episode catalogue does not cover declared total_episodes/total_frames")
        self._episodes = selected
        self._cumulative_lengths: list[int] = []
        total = 0
        for _, length, _ in self._episodes:
            total += length
            self._cumulative_lengths.append(total)
        self._length = total
        self.missing_episode_count = len(missing)

    def _episode_path(self, episode_index: int) -> Path:
        episode_chunk = int(episode_index) // self._chunks_size
        relative = self._data_path_template.format(
            episode_chunk=episode_chunk,
            episode_index=int(episode_index),
        )
        return self.root / relative

    def _load_episode(self, episode_index: int, path: Path) -> dict[str, list | pyarrow.ChunkedArray]:
        cached = self._episode_cache.pop(episode_index, None)
        if cached is not None:
            self._episode_cache[episode_index] = cached
            return cached
        columns = ["image", "wrist_image", "state", "actions", "task_index", "frame_index"]
        if self.visual_memory_history is not None:
            if "timestamp" not in pq.read_schema(path).names:
                raise ValueError(f"LIBERO visual history requires recorded timestamp values: {path}")
            columns.append("timestamp")
        table = pq.read_table(path, columns=columns)
        episode = {
            name: table[name] if name in _IMAGE_VIEWS.values() else table[name].to_pylist()
            for name in table.column_names
        }
        if self.expected_state_dim is not None and episode["frame_index"] != list(range(len(episode["frame_index"]))):
            raise ValueError("Episode frame_index must be contiguous and start at zero")
        self._episode_cache[episode_index] = episode
        while len(self._episode_cache) > self.episode_cache_size:
            self._episode_cache.popitem(last=False)
        return episode

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        """Keep sample RNG identities current in persistent reader workers."""
        self._shared_epoch.fill_(int(epoch))

    def iter_episode_indices(self, *, step: int) -> Iterator[int]:
        """Yield existing sample indices in episode/frame order without decoding images."""
        if type(step) is not int or step < 1:
            raise ValueError("Episode sample step must be a positive integer")
        offsets = [0, *self._cumulative_lengths[:-1]]
        for (_, length, _), start in sorted(zip(self._episodes, offsets), key=lambda item: item[0][0]):
            yield from range(start, start + length, step)

    def clear_runtime_caches(self) -> None:
        self._episode_cache.clear()

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        episode_slot = bisect_right(self._cumulative_lengths, index)
        episode_start = 0 if episode_slot == 0 else self._cumulative_lengths[episode_slot - 1]
        frame = index - episode_start
        episode_index, episode_length, episode_path = self._episodes[episode_slot]
        episode = self._load_episode(episode_index, episode_path)

        rgb_views = {canonical: _decode_image(episode[source][frame].as_py()) for canonical, source in _IMAGE_VIEWS.items()}
        state = np.asarray(episode["state"][frame], dtype=np.float32)

        action_indices = [min(frame + step, episode_length - 1) for step in range(self.action_horizon)]
        actions = np.asarray([episode["actions"][idx] for idx in action_indices], dtype=np.float32)
        if self.expected_state_dim is not None and state.shape != (self.expected_state_dim,):
            raise ValueError(f"Physical state width disagrees with metadata: {state.shape}")
        if self.expected_action_dim is not None and actions.shape != (self.action_horizon, self.expected_action_dim):
            raise ValueError(f"Physical action width disagrees with metadata: {actions.shape}")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError("Physical state/actions must contain only finite values")

        task_index = int(episode["task_index"][frame])
        prompt = self.tasks[task_index]
        result = {
            "rgb_views": rgb_views,
            "state": state,
            "actions": actions,
            "instruction": prompt,
            "sample_meta": {
                "source": self.source_name,
                "supervise_repeated_action_tail": self.supervise_repeated_action_tail,
                "normalization_arithmetic": self.normalization_arithmetic,
                "episode_index": episode_index,
                "frame_index": int(episode["frame_index"][frame]),
                "task_index": task_index,
                "instruction": prompt,
                "action_is_pad": np.asarray(
                    [frame + step >= episode_length for step in range(self.action_horizon)],
                    dtype=np.bool_,
                ),
                TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                    training_seed=self.seed,
                    logical_epoch=int(self._shared_epoch.item()),
                    component_name="trajectory",
                    component_index=0,
                    source_identity={"episode_index": episode_index, "frame_index": int(episode["frame_index"][frame])},
                    sampling_cycle=0,
                ),
            },
        }
        history = self.visual_memory_history
        if history is not None:
            timestamps = np.asarray(episode["timestamp"][: frame + 1], dtype=np.float64)
            sampling = {
                **(history.get("sampling") or {"mode": "timestamp"}),
                "num_frames": history["num_frames"],
                "interval_seconds": history["interval_seconds"],
            }
            indices = sample_history_indices(timestamps=timestamps, config=sampling)
            history_by_view = {}
            for view in history["views"]:
                decoded = {frame: rgb_views[view]}
                for index in np.unique(indices):
                    if int(index) not in decoded:
                        decoded[int(index)] = _decode_image(episode[_IMAGE_VIEWS[view]][index].as_py())
                history_by_view[view] = [decoded[int(index)] for index in indices]
            result["visual_memory_frames"] = history_by_view
            result["visual_memory_frame_gaps"] = np.asarray(
                (timestamps[indices] - timestamps[-1]) / history["interval_seconds"],
                dtype=np.float32,
            )
            result["sample_meta"]["visual_memory_indices"] = indices
            result["sample_meta"]["visual_memory_view_names"] = list(history["views"])
        return result


def build_embedded_trajectory_data(
    *,
    dataset_type,
    metadata_key: str,
    sample_contract: str,
    control_mode: str | None = None,
    config: dict[str, Any],
    training_args,
    action_horizon: int,
    world_size: int,
    rank: int,
    is_main_process: bool,
    inspect_sample: bool = True,
    data_args: Any = None,
    **_: Any,
) -> VLADataBuildResult:
    entries = config.get("datasets", [])
    if len(entries) != 1:
        raise ValueError("Embedded-image physical sources require exactly one dataset entry")
    entry = entries[0]
    seed = int(config.get("seed", getattr(training_args, "seed", 42)))
    dataset = dataset_type(
        entry["path"],
        norm_stats_path=entry.get("norm_stats_path"),
        action_horizon=action_horizon,
        require_all_episodes=bool(entry.get("require_all_episodes", True)),
        episode_cache_size=int(entry.get("episode_cache_size", 2)),
        visual_memory=getattr(data_args, "visual_memory_config", None),
        seed=seed,
        supervise_repeated_action_tail=entry.get("supervise_repeated_action_tail"),
        normalization_arithmetic=entry.get("normalization_arithmetic"),
    )
    if inspect_sample:
        sample = dataset[0]
        if sample["actions"].shape[0] != action_horizon or sample["state"].ndim != 1:
            raise ValueError("libero_trajectory sample failed the physical LIBERO contract")
        dataset.clear_runtime_caches()
    source_dataset = dataset
    sample_fraction = source_sample_fraction(entry)
    if sample_fraction < 1.0:
        dataset = DeterministicFractionDataset(
            source_dataset,
            sample_fraction=sample_fraction,
            seed=seed,
        )
    sampler = build_frame_sampler(
        dataset, config=config, training_args=training_args, world_size=world_size, rank=rank,
        block_frames=entry.get("shuffle_block_frames"),
    )
    if is_main_process:
        logger.info(
            "Embedded-image dataset ready: frames=%d episodes=%d missing_episodes=%d",
            len(dataset),
            len(source_dataset._episodes),
            source_dataset.missing_episode_count,
        )
    norm_stats = {
        "action": source_dataset.norm_stats["actions"],
        "state": source_dataset.norm_stats["state"],
    }
    features = source_dataset.info.get("features") or {}
    modalities: dict[str, Any] = {"video": {}}
    for canonical, source in _IMAGE_VIEWS.items():
        video = {"source_key": source, "channels": 3}
        shape = (features.get(source) or {}).get("shape")
        if shape is not None:
            if len(shape) != 3 or int(shape[2]) != 3:
                raise ValueError(f"LIBERO image feature {source!r} must declare an HWC RGB shape")
            video["resolution"] = [int(shape[1]), int(shape[0])]
        if source_dataset.info.get("fps") is not None:
            video["fps"] = float(source_dataset.info["fps"])
        modalities["video"][canonical] = video
    control_mode = _recorded_control_mode(source_dataset.info, control_mode)
    modalities.update(_vector_modalities(features, source_dataset.norm_stats, control_mode))
    checkpoint_metadata = {
        metadata_key: {
            "statistics": {"state": {"state": norm_stats["state"]}, "action": {"actions": norm_stats["action"]}},
            "modalities": modalities,
            "embodiment_tag": metadata_key,
            "robot_type": str(source_dataset.info.get("robot_type") or "unknown"),
        }
    }
    if control_mode is not None:
        checkpoint_metadata[metadata_key].update(
            control_mode=control_mode,
            normalization_arithmetic=source_dataset.normalization_arithmetic,
            supervise_repeated_action_tail=source_dataset.supervise_repeated_action_tail,
        )
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        sample_contract=sample_contract,
        train_sampler=sampler,
        checkpoint_metadata=checkpoint_metadata,
        state_layouts=(physical_state_layout(checkpoint_metadata[metadata_key]),),
    )


__all__ = ["EmbeddedImageLeRobotDataset", "build_embedded_trajectory_data"]
