"""Layer 1: Episode loading — abstract interface + LeRobot v2.1 implementation."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd

from enactive.data.common.video import DecordFrameReader, VideoReaderCache

logger = logging.getLogger(__name__)


class EpisodeDataError(RuntimeError):
    """Raised when a single episode is internally inconsistent or unreadable."""


# ---------------------------------------------------------------------------
# EpisodeData — abstract episode data interface
# ---------------------------------------------------------------------------

# Keys to exclude from parquet when building the key list
_LEROBOT_EXCLUDED_COLUMNS = frozenset(
    {"timestamp", "index", "episode_index", "task_index", "frame_index"}
)


class EpisodeData(ABC):
    """Abstract container for a single episode.

    Users (step extractors) access data exclusively through :meth:`keys`
    and :meth:`frames`.  The underlying storage format is hidden.

    Dataset iterators manage resource lifetime through :class:`EpisodeCache`;
    direct loader callers must close the returned episode themselves. Step
    extractors should **never** call :meth:`close` themselves.
    """

    episode_index: int
    length: int

    @abstractmethod
    def keys(self) -> list[str]:
        """Return all available data keys."""

    @abstractmethod
    def frames(
        self, key: str, indices: list[int] | np.ndarray
    ) -> Union[np.ndarray, list[str]]:
        """Fetch data for *key* at the given frame *indices*.

        - Numeric/array data → ``np.ndarray`` with shape ``(len(indices), ...)``.
        - String data → ``list[str]`` of length ``len(indices)``.
        """

    # -- lifecycle ----------------------------------------------------------
    # EpisodeData 的生命周期由持有它的 EpisodeCache 或直接调用者管理：
    #   1. EpisodeCache 调用 loader.load_episode() 创建并缓存 EpisodeData
    #   2. step extractor 通过 frames() 读取数据（无需关心释放）
    #   3. cache 淘汰条目或 iterator 结束/异常/提前关闭时释放资源
    #
    # step extractor 不自行关闭 episode。直接 loader 调用者使用
    # __enter__/__exit__ 或 try/finally 管理自己的 episode。

    def close(self):
        """释放内部缓存，由 EpisodeCache 或直接调用者负责调用。"""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# LeRobot v2.1 EpisodeData
# ---------------------------------------------------------------------------


class LeRobotEpisodeData(EpisodeData):
    """Concrete :class:`EpisodeData` for LeRobot v2.1 format.

    Keys exposed:
    - All parquet columns except timestamp/index/episode_index/task_index/frame_index
    - ``"task"`` — resolved task description string
    - ``"video.xxx"`` — video frame data
    - episodes_extras 中与该 episode 对应的字段（per-episode，每帧值相同）
    """

    def __init__(
        self,
        parquet: pd.DataFrame,
        episode_index: int,
        video_paths: dict[str, Path],
        tasks_map: dict[int, str],
        extras: dict[str, Any] | None = None,
        *,
        video_size: tuple[int, int] | None = None,
    ):
        self.episode_index = episode_index
        self.length = len(parquet)
        self._df = parquet
        self._video_paths = video_paths
        self._tasks_map = tasks_map
        self._video_size = video_size

        # per-episode extras (broadcast to every frame)
        self._extras: dict[str, np.ndarray] = {}
        if extras:
            for k, v in extras.items():
                if k == "episode_index":
                    continue
                try:
                    self._extras[k] = np.array(v, dtype=np.float32)
                except (TypeError, ValueError):
                    # Some upload datasets keep bookkeeping strings such as
                    # session_id/export_mode in episodes_extras.jsonl.  These
                    # are not model inputs and should not make episode loading
                    # fail for otherwise compatible pose datasets.
                    continue

        # caches (internal, not exposed)
        self._col_cache: dict[str, np.ndarray | list[str]] = {}
        self._video_readers = VideoReaderCache[DecordFrameReader](4)
        # Shared across views, bounded independently of episode duration.
        self._frame_cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._frame_cache_bytes = 0
        self._frame_cache_limit = 64 * 1024 * 1024

        # build key list (set for O(1) lookup, list for ordered iteration)
        self._parquet_keys = [
            c for c in parquet.columns if c not in _LEROBOT_EXCLUDED_COLUMNS
        ]
        self._parquet_keys_set = frozenset(self._parquet_keys)
        self._extras_keys_set = frozenset(self._extras.keys())
        self._video_keys = list(video_paths.keys())
        self._all_keys = (
            self._parquet_keys
            + ["task"]
            + list(self._extras.keys())
            + self._video_keys
        )

    def keys(self) -> list[str]:
        return list(self._all_keys)

    def frames(
        self, key: str, indices: list[int] | np.ndarray
    ) -> Union[np.ndarray, list[str]]:
        indices = list(indices)

        if key == "task":
            return self._get_task(indices)
        elif key in self._extras_keys_set:
            return self._get_extras(key, indices)
        elif key in self._video_paths:
            return self._get_video(key, indices)
        elif key in self._parquet_keys_set:
            return self._get_column(key, indices)
        else:
            raise KeyError(
                f"Key {key!r} not found. Available: {self._all_keys}"
            )

    # -- internal getters ---------------------------------------------------

    def _get_column(self, key: str, indices: list[int]) -> np.ndarray | list[str]:
        """Get parquet column data, caching the full column on first access."""
        if key not in self._col_cache:
            col = self._df[key]
            dtype = col.dtype

            if dtype == np.dtype(object):
                # object dtype: could be strings or list/array-valued cells
                values = col.values
                if len(values) == 0 or isinstance(values[0], str) or values[0] is None:
                    self._col_cache[key] = [
                        str(v) if v is not None else "" for v in values
                    ]
                else:
                    # list/array column — stack to numpy
                    self._col_cache[key] = np.stack(
                        [np.array(v.tolist() if isinstance(v, np.ndarray) and v.dtype == object else v,
                                  dtype=np.float32) for v in values]
                    )
            else:
                # numeric scalar column
                self._col_cache[key] = col.to_numpy(dtype=np.float32)

        cached = self._col_cache[key]
        idx_arr = np.asarray(indices, dtype=np.intp)
        self._validate_cached_indices(key, cached, idx_arr)
        if isinstance(cached, list):
            return [cached[i] for i in indices]
        else:
            return cached[idx_arr]

    def _get_task(self, indices: list[int]) -> list[str]:
        """Resolve task strings from task_index column + tasks map."""
        if "task" not in self._col_cache:
            task_indices = self._df["task_index"].values
            self._col_cache["task"] = [
                self._tasks_map.get(int(ti), "") for ti in task_indices
            ]
        self._validate_cached_indices(
            "task",
            self._col_cache["task"],
            np.asarray(indices, dtype=np.intp),
        )
        return [self._col_cache["task"][i] for i in indices]

    def _get_extras(self, key: str, indices: list[int]) -> np.ndarray:
        """Return per-episode extras, broadcast to each requested frame."""
        val = self._extras[key]  # shape e.g. (4,) or (4, 4)
        return np.stack([val for _ in indices])  # (len(indices), ...)

    def _get_video(self, key: str, indices: list[int]) -> np.ndarray:
        """Decode requested frames only; retain a byte-bounded LRU across calls."""
        idx_arr = np.asarray(indices, dtype=np.intp)

        def open_reader() -> DecordFrameReader:
            resize = {} if self._video_size is None else dict(width=self._video_size[0], height=self._video_size[1])
            return DecordFrameReader(self._video_paths[key], num_threads=2, **resize)

        try:
            reader = self._video_readers.get_or_open(key, open_reader)
        except Exception as exc:
            raise EpisodeDataError(
                "failed to open episode video: "
                f"dataset_episode={self.episode_index} key={key!r} "
                f"path={self._video_paths[key]} error={type(exc).__name__}: {exc}"
            ) from exc
        reader_len = len(reader)
        if reader_len < self.length:
            self._video_readers.discard(key)
            raise EpisodeDataError(
                "episode video shorter than metadata/parquet length: "
                f"dataset_episode={self.episode_index} key={key!r} "
                f"video_frames={reader_len} episode_length={self.length}"
            )
        self._validate_index_bounds(key, idx_arr, reader_len)
        requested: dict[int, np.ndarray] = {}
        missing = []
        for index in sorted(set(indices)):
            cache_key = (key, index)
            if cache_key in self._frame_cache:
                requested[index] = self._frame_cache[cache_key]
                self._frame_cache.move_to_end(cache_key)
            else:
                missing.append(index)
        try:
            if not indices:
                return reader.read_indices([])
            if missing:
                decoded = reader.read_indices(missing)
                for index, frame in zip(missing, decoded):
                    # Copy avoids retaining the whole decoded batch via a view.
                    frame = frame.copy()
                    requested[index] = frame
                    if frame.nbytes <= self._frame_cache_limit:
                        while self._frame_cache_bytes + frame.nbytes > self._frame_cache_limit:
                            _, retired = self._frame_cache.popitem(last=False)
                            self._frame_cache_bytes -= retired.nbytes
                        self._frame_cache[(key, index)] = frame
                        self._frame_cache_bytes += frame.nbytes
        except Exception as exc:
            self._video_readers.discard(key)
            raise EpisodeDataError(
                "failed to decode episode video frames: "
                f"dataset_episode={self.episode_index} key={key!r} "
                f"path={self._video_paths[key]} indices={idx_arr.tolist()} "
                f"error={type(exc).__name__}: {exc}"
            ) from exc
        # Stack also isolates cached frames from in-place caller transforms.
        return np.stack([requested[index] for index in indices])

    def _validate_cached_indices(
        self,
        key: str,
        cached: np.ndarray | list[str],
        indices: np.ndarray,
    ) -> None:
        length = len(cached)
        self._validate_index_bounds(key, indices, length)

    def _validate_index_bounds(
        self,
        key: str,
        indices: np.ndarray,
        length: int,
    ) -> None:
        if indices.size == 0:
            return
        min_idx = int(indices.min())
        max_idx = int(indices.max())
        if min_idx < 0 or max_idx >= int(length):
            raise EpisodeDataError(
                "episode frame index out of bounds: "
                f"dataset_episode={self.episode_index} key={key!r} "
                f"requested=[{min_idx},{max_idx}] available={int(length)} "
                f"episode_length={int(self.length)}"
            )

    def close(self):
        # 由 EpisodeCache 或直接调用者关闭 episode 时调用，释放:
        #   - _col_cache: 缓存的 numpy 数组 / 字符串列表
        #   - _video_readers: 打开的 decord VideoReader 文件句柄
        self._col_cache.clear()
        self._video_readers.clear()
        self._frame_cache.clear()
        self._frame_cache_bytes = 0


# ---------------------------------------------------------------------------
# Abstract EpisodeLoader
# ---------------------------------------------------------------------------


class EpisodeLoader(ABC):
    """Abstract interface for loading episode data from a dataset."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return dataset metadata (must contain at least ``'fps'``)."""

    @property
    @abstractmethod
    def num_episodes(self) -> int:
        """Total number of episodes."""

    @property
    @abstractmethod
    def episode_lengths(self) -> np.ndarray:
        """1-D int array of length per episode."""

    @abstractmethod
    def load_episode(self, episode_index: int, *, video_size: tuple[int, int] | None = None) -> EpisodeData:
        """Load a full episode. Returns an :class:`EpisodeData` instance."""


class EpisodeCache:
    """Iterator-local LRU shared by sources, including across segment boundaries.

    Eight episodes each retain at most 64 MiB of decoded frames. Decoder
    internals, parquet columns and arrays already returned to callers are not
    included in that frame-cache bound. No decoder crosses a worker boundary.
    """

    def __init__(self, capacity: int = 8):
        if capacity < 1:
            raise ValueError("episode cache capacity must be positive")
        self.capacity = capacity
        self._episodes: OrderedDict[tuple[EpisodeLoader, int, tuple[int, int] | None], EpisodeData] = OrderedDict()

    def get(self, loader: EpisodeLoader, index: int, video_size: tuple[int, int] | None) -> EpisodeData:
        key = (loader, index, video_size)
        if key not in self._episodes:
            if len(self._episodes) >= self.capacity:
                _, retired = self._episodes.popitem(last=False)
                retired.close()
            self._episodes[key] = loader.load_episode(index, video_size=video_size)
        self._episodes.move_to_end(key)
        return self._episodes[key]

    def close(self) -> None:
        while self._episodes:
            _, episode = self._episodes.popitem(last=False)
            episode.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# LeRobot v2.1 implementation
# ---------------------------------------------------------------------------


class LeRobotEpisodeLoader(EpisodeLoader):
    """Load episodes from a LeRobot v2.1 dataset directory.

    Args:
        dataset_path: Root directory of the dataset.
    """

    def __init__(self, dataset_path: str | Path):
        self._root = Path(dataset_path)
        meta = self._root / "meta"

        # ---- info.json ----
        with open(meta / "info.json") as f:
            self._info: dict = json.load(f)

        self._chunks_size: int = self._info["chunks_size"]
        self._data_path_tpl: str = self._info["data_path"]
        self._video_path_tpl: str | None = self._info.get("video_path")

        # ---- episodes.jsonl ----
        episodes_raw: list[dict] = []
        with open(meta / "episodes.jsonl") as f:
            for line_idx, line in enumerate(f):
                obj = json.loads(line)
                if "episode_index" not in obj:
                    obj["episode_index"] = line_idx
                episodes_raw.append(obj)
        self._episodes = episodes_raw
        self._episode_indices = np.array(
            [int(e["episode_index"]) for e in episodes_raw],
            dtype=np.int64,
        )
        self._lengths = np.array([e["length"] for e in episodes_raw], dtype=np.int64)

        # ---- tasks.jsonl ----
        self._tasks: dict[int, str] = {}
        tasks_path = meta / "tasks.jsonl"
        if tasks_path.exists():
            with open(tasks_path) as f:
                for line in f:
                    obj = json.loads(line)
                    self._tasks[obj["task_index"]] = obj["task"]

        # ---- modality.json ----
        modality_path = meta / "modality.json"
        self._modality: dict = {}
        if modality_path.exists():
            with open(modality_path) as f:
                self._modality = json.load(f)

        # ---- stats.json ----
        stats_path = meta / "stats.json"
        self._stats: dict = {}
        if stats_path.exists():
            with open(stats_path) as f:
                self._stats = json.load(f)

        # ---- episodes_extras.jsonl (optional) ----
        extras_path = meta / "episodes_extras.jsonl"
        self._episodes_extras: dict[int, dict] | None = None
        if extras_path.exists():
            self._episodes_extras = {}
            with open(extras_path) as f:
                for line in f:
                    obj = json.loads(line)
                    self._episodes_extras[obj["episode_index"]] = obj

        # ---- build video key list from modality.json / info.json ----
        self._video_keys: list[str] = []
        if "video" in self._modality:
            for short_key, meta_v in self._modality["video"].items():
                original = meta_v.get("original_key", f"video.{short_key}")
                self._video_keys.append(original)
        else:
            features = self._info.get("features", {}) or {}
            for key, spec in features.items():
                if isinstance(spec, dict) and spec.get("dtype") == "video":
                    self._video_keys.append(key)

    # -- abstract interface -------------------------------------------------

    def metadata(self) -> dict[str, Any]:
        return {"fps": self._info.get("fps")}

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def episode_lengths(self) -> np.ndarray:
        return self._lengths

    def load_episode(self, episode_index: int, *, video_size: tuple[int, int] | None = None) -> LeRobotEpisodeData:
        # Schedulers address episodes by their compact row position in
        # episodes.jsonl.  Some uploaded LeRobot datasets have gaps in the real
        # episode_index sequence, so file paths must use the stored index.
        actual_episode_index = int(self._episode_indices[int(episode_index)])
        chunk_idx = actual_episode_index // self._chunks_size
        pq_path = self._root / self._data_path_tpl.format(
            episode_chunk=chunk_idx, episode_index=actual_episode_index
        )
        df = pd.read_parquet(pq_path)

        # resolve video paths
        video_paths: dict[str, Path] = {}
        if self._video_path_tpl:
            for vkey in self._video_keys:
                vp = self._root / self._video_path_tpl.format(
                    episode_chunk=chunk_idx,
                    video_key=vkey,
                    episode_index=actual_episode_index,
                )
                try:
                    video_exists = vp.exists()
                except OSError as exc:
                    logger.warning(
                        "Skipping optional LeRobot video path after stat failed: "
                        "dataset=%s episode_index=%s video_key=%s path=%s error=%r",
                        self._root,
                        actual_episode_index,
                        vkey,
                        vp,
                        exc,
                    )
                    video_exists = False
                if video_exists:
                    video_paths[vkey] = vp

        # per-episode extras (keyed by episode_index)
        extras: dict[str, Any] | None = None
        if self._episodes_extras and actual_episode_index in self._episodes_extras:
            extras = self._episodes_extras[actual_episode_index]

        return LeRobotEpisodeData(
            parquet=df,
            episode_index=actual_episode_index,
            video_paths=video_paths,
            tasks_map=self._tasks,
            extras=extras,
            video_size=video_size,
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    DATA_PATH = os.environ.get("ENACTIVE_SMOKE_DATA_PATH")
    if not DATA_PATH:
        raise SystemExit("Set ENACTIVE_SMOKE_DATA_PATH to a LeRobot VLN-CE dataset root.")
    loader = LeRobotEpisodeLoader(DATA_PATH)

    print(f"num_episodes: {loader.num_episodes}")
    print(f"episode_lengths[:5]: {loader.episode_lengths[:5]}")
    print(f"metadata: {loader.metadata()}")

    ep = loader.load_episode(0)
    print("\n--- Episode 0 ---")
    print(f"keys: {ep.keys()}")
    print(f"length: {ep.length}")

    # numeric column
    state = ep.frames("observation.state", [0, 1, 2])
    print(f"\nframes('observation.state', [0,1,2]): shape={state.shape}, dtype={state.dtype}")

    action = ep.frames("action", [10, 11])
    print(f"frames('action', [10,11]): shape={action.shape}, dtype={action.dtype}")

    # string column
    cot = ep.frames("extra.cot", [0, 1])
    print(f"frames('extra.cot', [0,1]): {cot}")

    # task
    task = ep.frames("task", [0])
    print(f"frames('task', [0]): {task}")

    # extras (per-episode, broadcast to each frame)
    K = ep.frames("video.front.K", [0, 5])
    print(f"frames('video.front.K', [0,5]): shape={K.shape}, dtype={K.dtype}")
    print(f"  values: {K}")

    bfc = ep.frames("video.front.body_from_camera", [0])
    print(f"frames('video.front.body_from_camera', [0]): shape={bfc.shape}, dtype={bfc.dtype}")

    # video
    vid = ep.frames("video.front", [0, 1, 2])
    print(f"frames('video.front', [0,1,2]): shape={vid.shape}, dtype={vid.dtype}")

    ep.close()
    print("\nSmoke test passed!")
