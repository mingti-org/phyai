"""Current-frame physical samples from ManuFacet's per-episode LeRobot v2.1 releases."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
import json
import math
import operator
import os
from pathlib import Path
from typing import Any
from weakref import WeakSet

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from enactive.core.common.json_utils import load_json_object, require_positive_int
from enactive.core.common.quantiles import NORMALIZATION_ARITHMETICS
from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key
from enactive.data.common.lerobot_metadata import feature_axis_labels, feature_image_channels, feature_image_size
from enactive.data.common.video import OpenCVFrameReader, VideoReaderCache


_ACTION_AXES = ("x", "y", "z", "rx", "ry", "rz", "gripper")
_STATE_AXES = (*_ACTION_AXES, "fx", "fy", "fz", "tx", "ty", "tz")
_IMAGE_VIEWS = {
    "base": "observation.images.view1",
    "left_wrist": "observation.images.hand",
    "right_wrist": "observation.images.view2",
}
_OPEN_DATASETS: WeakSet[ManuFacetDataset] = WeakSet()


def _check_stats_releases(path: Path, payload: dict[str, Any], release_infos: dict[str, dict[str, Any]]) -> None:
    if "releases" not in payload:
        return
    releases = payload["releases"]
    if not isinstance(releases, dict):
        raise ValueError(f"{path}: releases must map release names to episode and frame counts")
    if releases.keys() != release_infos.keys():
        missing = sorted(releases.keys() - release_infos.keys())
        extra = sorted(release_infos.keys() - releases.keys())
        raise ValueError(f"{path}: selected root differs from statistics releases (missing={missing}, extra={extra})")
    for name, counts in releases.items():
        if not isinstance(counts, dict):
            raise ValueError(f"{path}: missing episode and frame counts for {name}")
        for key in ("episodes", "frames"):
            count = require_positive_int(counts.get(key), field=f"{path}: releases.{name}.{key}")
            actual = release_infos[name][f"total_{key}"]
            if count != actual:
                raise ValueError(f"{path}: statistics declare {count} {key} for {name}, catalogue gives {actual}")
    for key in ("total_episodes", "total_frames"):
        if key in payload:
            count = require_positive_int(payload[key], field=f"{path}: {key}")
            actual = sum(info[key] for info in release_infos.values())
            if count != actual:
                raise ValueError(f"{path}: statistics declare {key}={count}, catalogues give {actual}")


def _load_stats(path: Path, arithmetic: str, release_infos: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    payload = load_json_object(path)
    _check_stats_releases(path, payload, release_infos)
    stats = payload.get("norm_stats")
    if not isinstance(stats, dict):
        raise ValueError(f"{path} requires a physical norm_stats mapping")
    result = {}
    for name, width in (("state", len(_STATE_AXES)), ("actions", len(_ACTION_AXES))):
        entry = stats.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"{path} requires norm_stats.{name}")
        bounds = []
        for key in ("q01", "q99"):
            values = np.asarray(entry.get(key))
            if values.shape != (width,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                raise ValueError(f"{path}: {name}.{key} requires {width} finite numbers")
            bounds.append(values)
        if np.any(bounds[1] < bounds[0]):
            raise ValueError(f"{path}: {name}.q99 must be at least q01 on every axis")
        if require_positive_int(entry.get("valid_dim", width), field=f"{name}.valid_dim") != width:
            raise ValueError(f"{path}: {name}.valid_dim must be {width}")
        if entry.get("normalization_arithmetic", arithmetic) != arithmetic:
            raise ValueError(f"{path}: {name}.normalization_arithmetic conflicts with {arithmetic!r}")
        result[name] = {**entry, "valid_dim": width, "normalization_arithmetic": arithmetic}
    return result


def _release_roots(root: Path) -> list[Path]:
    if (root / "meta" / "info.json").is_file():
        return [root]
    releases = [path for path in root.glob("Facet0-*") if path.is_dir()]
    if not releases:
        raise FileNotFoundError(f"No ManuFacet release or Facet0-* release directories under {root}")

    def release_order(path: Path) -> tuple[float | int, str]:
        suffix = path.name.removeprefix("Facet0-")
        return (int(suffix) if suffix.isdecimal() else math.inf, path.name)

    return sorted(releases, key=release_order)


def _camera_shapes(root: Path, info: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"{root} requires LeRobot codebase_version v2.1")
    fps = info.get("fps")
    if type(fps) not in (float, int) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{root}: fps must be positive and finite")
    features = info["features"]
    for key, axes in (("observation.state", _STATE_AXES), ("action", _ACTION_AXES)):
        feature = features.get(key, {})
        if feature.get("shape") != [len(axes)] or feature.get("dtype") not in ("float32", "float64"):
            raise ValueError(f"{root}: {key} requires a floating-point vector of width {len(axes)}")
        if feature.get("names") is not None and feature_axis_labels(feature) != axes:
            raise ValueError(f"{root}: {key} requires dimension names in publisher order {axes}")
        if feature.get("names") is None:
            feature["names"] = list(axes)

    shapes = {}
    for view, key in _IMAGE_VIEWS.items():
        feature = features.get(key, {})
        size = feature_image_size(feature)
        if feature.get("dtype") != "video" or size is None or feature_image_channels(feature) != 3:
            raise ValueError(f"{root}: {key} requires an RGB video feature with declared resolution")
        width, height = size
        if feature.get("shape") not in ([height, width, 3], [3, height, width]):
            raise ValueError(f"{root}: {key} shape disagrees with its RGB video geometry")
        shapes[view] = (height, width, 3)
    return shapes


@dataclass(frozen=True, slots=True)
class _Episode:
    root: Path
    index: int
    length: int
    instruction: str
    task_index: int
    demo_timestamp: str | None
    view2_source: str | None


def _read_catalog(root: Path, info: dict[str, Any]) -> list[_Episode]:
    chunk_size = require_positive_int(info.get("chunks_size"), field=f"{root}: chunks_size")
    for key in ("data_path", "video_path"):
        if not isinstance(info.get(key), str) or not info[key]:
            raise ValueError(f"{root}: missing {key} template")
    episodes = {}
    path = root / "meta" / "episodes.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = row.get("episode_index")
            if type(index) is not int or index < 0 or index in episodes:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate episode_index {index!r}")
            length = require_positive_int(row.get("length"), field=f"{path}:{line_number}: length")
            instruction = row.get("language_instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"{path}:{line_number}: missing language_instruction")
            task_index = row.get("task_index")
            if type(task_index) is not int or task_index < 0:
                raise ValueError(f"{path}:{line_number}: invalid task_index {task_index!r}")
            episodes[index] = _Episode(
                root, index, length, instruction, task_index, row.get("demo_timestamp"), row.get("view2_source")
            )
    totals = {
        "total_episodes": len(episodes),
        "total_frames": sum(episode.length for episode in episodes.values()),
        "total_videos": len(episodes) * len(_IMAGE_VIEWS),
        "total_chunks": len({index // chunk_size for index in episodes}),
        "total_tasks": len({episode.task_index for episode in episodes.values()}),
    }
    for key, actual in totals.items():
        if key in ("total_episodes", "total_frames") or key in info:
            declared = require_positive_int(info.get(key), field=f"{root}: {key}")
            if declared != actual:
                raise ValueError(f"{root}: declared {key}={declared}, episode catalogue gives {actual}")
    return [episodes[index] for index in sorted(episodes)]


def _vector_column(table: pa.Table, key: str, width: int, path: Path) -> np.ndarray:
    column = table[key].combine_chunks()
    if not isinstance(column, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)):
        raise ValueError(f"{path}: {key} must contain vectors")
    if column.null_count or not np.all(pc.list_value_length(column).to_numpy() == width):
        raise ValueError(f"{path}: every {key} row must have {width} values")
    values = column.flatten()
    if values.null_count or not (pa.types.is_floating(values.type) or pa.types.is_integer(values.type)):
        raise ValueError(f"{path}: {key} must contain numeric values")
    matrix = values.to_numpy().astype(np.float32, copy=False).reshape(table.num_rows, width)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: {key} must contain finite physical values")
    return matrix


@dataclass(slots=True)
class _EpisodeData:
    states: np.ndarray
    actions: np.ndarray
    videos: dict[str, Path]


class ManuFacetDataset(Dataset):
    """Index current RGB views, 13-D state and a horizon of recorded 7-D absolute EEF targets.

    Releases are ordered by numeric suffix, then by episode_index and frame_index.
    The episode catalogue owns language and task IDs. Recorded tasks must match
    the catalogue before its instruction can supervise the episode.
    Media and Parquet payloads are opened and checked on first access per worker.
    For a parent root, info reports the shared physical features and release-local
    totals summed across releases. release_infos is keyed by release directory name.
    """

    source_name = "manufacet_eef_action"
    state_dim = len(_STATE_AXES)
    action_dim = len(_ACTION_AXES)

    def __init__(
        self,
        root: str | Path,
        *,
        norm_stats_path: str | Path,
        action_horizon: int,
        seed: int = 42,
        episode_cache_size: int = 2,
        video_file_cache_size: int = 3,
        video_decode_threads: int = 1,
        normalization_arithmetic: str = "float32",
        supervise_repeated_action_tail: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.seed = int(seed)
        self.action_horizon = require_positive_int(action_horizon, field="action_horizon")
        self.episode_cache_size = require_positive_int(episode_cache_size, field="episode_cache_size")
        self.video_file_cache_size = require_positive_int(video_file_cache_size, field="video_file_cache_size")
        self.video_decode_threads = require_positive_int(video_decode_threads, field="video_decode_threads")
        if normalization_arithmetic not in NORMALIZATION_ARITHMETICS:
            raise ValueError(f"normalization_arithmetic must be one of {NORMALIZATION_ARITHMETICS}")
        if type(supervise_repeated_action_tail) is not bool:
            raise ValueError("supervise_repeated_action_tail must be a boolean")
        self.normalization_arithmetic = normalization_arithmetic
        self.supervise_repeated_action_tail = supervise_repeated_action_tail
        self.image_views = dict(_IMAGE_VIEWS)
        self.release_infos = {}
        self._episodes: list[_Episode] = []
        self._ends: list[int] = []
        end = 0
        for release in _release_roots(self.root):
            info = load_json_object(release / "meta" / "info.json")
            shapes = _camera_shapes(release, info)
            if self.release_infos:
                if shapes != self._shapes or info["fps"] != self.fps or info["robot_type"] != self.info["robot_type"]:
                    raise ValueError(f"{release}: incompatible camera shapes, fps or robot_type across releases")
            else:
                self._shapes = shapes
                self.fps = float(info["fps"])
                self.info = {key: info[key] for key in ("codebase_version", "robot_type", "fps", "features")}
            self.release_infos[release.name] = info
            for episode in _read_catalog(release, info):
                self._episodes.append(episode)
                end += episode.length
                self._ends.append(end)
        self.release_names = tuple(self.release_infos)
        self.release_count = len(self.release_names)
        self.episode_count = len(self._episodes)
        self.norm_stats = _load_stats(Path(norm_stats_path).expanduser(), normalization_arithmetic, self.release_infos)
        if self.release_count == 1:
            self.info = next(iter(self.release_infos.values()))
        else:
            for key in ("total_episodes", "total_frames", "total_videos", "total_chunks", "total_tasks"):
                if all(key in info for info in self.release_infos.values()):
                    self.info[key] = sum(info[key] for info in self.release_infos.values())

        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._action_offsets = np.arange(self.action_horizon, dtype=np.intp)
        self._episode_cache: OrderedDict[int, _EpisodeData] = OrderedDict()
        self._video_cache = VideoReaderCache[OpenCVFrameReader](self.video_file_cache_size)
        _OPEN_DATASETS.add(self)

    def __len__(self) -> int:
        return self._ends[-1]

    def set_epoch(self, epoch: int) -> None:
        self._shared_epoch.fill_(operator.index(epoch))

    def iter_episode_indices(self, *, step: int) -> Iterator[int]:
        """Yield sample indices at the requested stride, restarting at each episode."""
        step = require_positive_int(step, field="step")
        start = 0
        for end in self._ends:
            yield from range(start, end, step)
            start = end

    def clear_runtime_caches(self) -> None:
        self._episode_cache.clear()
        self._video_cache.clear()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_episode_cache": OrderedDict()}

    def _load_episode(self, slot: int, episode: _Episode) -> _EpisodeData:
        if slot in self._episode_cache:
            self._episode_cache.move_to_end(slot)
            return self._episode_cache[slot]
        info = self.release_infos[episode.root.name]
        location = {"episode_index": episode.index, "episode_chunk": episode.index // info["chunks_size"]}
        path = episode.root / info["data_path"].format(**location)
        columns = ["frame_index", "episode_index", "task_index", "observation.state", "action"]
        table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
        if table.num_rows != episode.length or set(table.column_names) != set(columns):
            raise ValueError(f"{path}: expected {episode.length} rows with columns {columns}, got {table.shape}")
        for key in columns[:3]:
            if not pa.types.is_integer(table[key].type) or table[key].null_count:
                raise ValueError(f"{path}: {key} must contain integer indices")
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(episode.length)):
            raise ValueError(f"{path}: frame_index must be contiguous and start at zero")
        if not np.all(table["episode_index"].to_numpy() == episode.index):
            raise ValueError(f"{path}: episode_index disagrees with the episode catalogue")
        task_ids = table["task_index"].to_numpy()
        if not np.all(task_ids == episode.task_index):
            raise ValueError(f"{path}: task_index disagrees with the episode instruction catalogue")
        data = _EpisodeData(
            _vector_column(table, "observation.state", self.state_dim, path),
            _vector_column(table, "action", self.action_dim, path),
            {
                view: episode.root / info["video_path"].format(**location, video_key=key)
                for view, key in self.image_views.items()
            },
        )
        if len(self._episode_cache) == self.episode_cache_size:
            self._episode_cache.popitem(last=False)
        self._episode_cache[slot] = data
        return data

    def _read_rgb(self, path: Path, frame: int, length: int, shape: tuple[int, int, int]) -> np.ndarray:
        reader = self._video_cache.get_or_open(
            path,
            lambda: OpenCVFrameReader(
                path, apiPreference=cv2.CAP_FFMPEG, params=[cv2.CAP_PROP_N_THREADS, self.video_decode_threads],
            ),
        )
        try:
            if reader.frame_count != length:
                raise ValueError(f"{path}: video has {reader.frame_count:g} frames, episode catalogue declares {length}")
            bgr = reader.read(frame)
            if bgr.shape != shape or bgr.dtype != np.uint8:
                raise ValueError(f"{path}: expected uint8 frame {shape}, got {bgr.dtype} {bgr.shape}")
            rgb = np.empty(shape, dtype=np.uint8)
            rgb[..., 0] = bgr[..., 2]
            rgb[..., 1] = bgr[..., 1]
            rgb[..., 2] = bgr[..., 0]
            return rgb
        except BaseException:
            self._video_cache.discard(path)
            raise

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect_right(self._ends, index)
        episode = self._episodes[slot]
        frame = index - (self._ends[slot] - episode.length)
        data = self._load_episode(slot, episode)
        steps = frame + self._action_offsets
        identity = {"release": episode.root.name, "episode_index": episode.index, "frame_index": frame}
        return {
            "rgb_views": {
                view: self._read_rgb(path, frame, episode.length, self._shapes[view])
                for view, path in data.videos.items()
            },
            "state": data.states[frame].copy(),
            "actions": data.actions[np.minimum(steps, episode.length - 1)],
            "instruction": episode.instruction,
            "sample_meta": {
                **identity,
                "source": self.source_name,
                "task_index": episode.task_index,
                "demo_timestamp": episode.demo_timestamp,
                "view2_source": episode.view2_source,
                "instruction": episode.instruction,
                "action_is_pad": steps >= episode.length,
                "normalization_arithmetic": self.normalization_arithmetic,
                "supervise_repeated_action_tail": self.supervise_repeated_action_tail,
                TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                    training_seed=self.seed,
                    logical_epoch=int(self._shared_epoch.item()),
                    component_name="trajectory",
                    component_index=0,
                    source_identity=identity,
                    sampling_cycle=0,
                ),
            },
        }


def _clear_episode_caches_before_fork() -> None:
    for dataset in list(_OPEN_DATASETS):
        dataset._episode_cache.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_clear_episode_caches_before_fork)
