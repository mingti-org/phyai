"""Shard-based 调度基础设施。

本模块提供 shard 规划和 DDP/worker 有限分片能力。
具体的 Dataset 类（ShardedEpisodeDataset、MixtureDataset）在 dataset.py 中实现。

核心组件：
  - ``plan_shards()``: 将 (episode_idx, step_idx) 按 episode 打包进 shard
  - ``ShardScheduler``: 封装 shard 规划 + DDP/worker 分片 + epoch 管理

扩展方式：
  - 自定义 shard 规划策略：替换 ``plan_shards`` 或 subclass ``ShardScheduler``
"""

from __future__ import annotations

import logging
import numpy as np
from torch.utils.data import get_worker_info

from enactive.data.common.mixtures import (
    affine_permutation,
    effective_sample_count,
    source_sample_fraction,
    worker_partition_bounds,
)

from .step_index import load_step_index

from .sequence import TrajectorySequenceConfig

logger = logging.getLogger(__name__)

# Shard 的类型：list of (episode_idx, step_idx)
ShardPlan = list[tuple[int, int]]


# ---------------------------------------------------------------------------
# Shard planning
# ---------------------------------------------------------------------------


def plan_shards(
    episode_lengths: np.ndarray,
    shard_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
    step_selection: str = "all",
    *,
    sample_fraction: float = 1.0,
    selection_seed: int = 42,
    selected_anchors: np.ndarray | None = None,
    sequence_config: TrajectorySequenceConfig | None = None,
) -> list[ShardPlan]:
    """将选中的 (episode_idx, step_idx) 对打包进固定大小的 shard。

    关键约束：同一 episode 选中的 step 在同一个 shard 中，不跨 shard 切分。
    这保证了加载 shard 时每个 episode 只需读一次磁盘。

    算法：
      1. 打乱 episode 顺序（每个 epoch seed 不同 → 不同的 shard 分配）
      2. 按 step_selection 将 episode 的全部 step 或最后一步填入当前 shard
      3. 当前 shard 满了就开始新 shard
      4. shard 内部再打乱 step 顺序（训练随机性）
    """
    num_episodes = len(episode_lengths)
    step_selection = str(step_selection).strip().lower()
    if step_selection not in {"all", "stop"}:
        raise ValueError(f"Unsupported step_selection={step_selection!r}")
    sequence_config = TrajectorySequenceConfig.from_value(sequence_config)
    if sequence_config is not None:
        if step_selection != "all":
            raise ValueError("trajectory sequence mode requires step_selection='all'")
        if selected_anchors is not None:
            raise ValueError("trajectory sequence mode does not support step_index_path")
    sample_fraction = source_sample_fraction({"sample_fraction": sample_fraction})
    lengths = np.asarray(episode_lengths, dtype=np.int64)
    if selected_anchors is not None:
        if step_selection != "all" or sample_fraction != 1.0:
            raise ValueError("step_index requires step_selection=all and sample_fraction=1")
        starts = np.searchsorted(selected_anchors[:, 0], np.arange(num_episodes + 1))
    if sequence_config is not None:
        window_counts = np.asarray(
            [len(sequence_config.window_starts(int(length))) for length in lengths],
            dtype=np.int64,
        )
        source_size = int(window_counts.sum())
        episode_offsets = np.concatenate(
            (
                np.zeros(1, dtype=np.int64),
                np.cumsum(window_counts[:-1], dtype=np.int64),
            )
        )
        stop_ordinals = None
    elif step_selection == "all":
        source_size = int(lengths.sum())
        episode_offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(lengths[:-1], dtype=np.int64))
        )
        stop_ordinals = None
    else:
        nonempty = lengths > 0
        source_size = int(np.count_nonzero(nonempty))
        episode_offsets = None
        stop_ordinals = np.cumsum(nonempty, dtype=np.int64) - 1
    selected_size = effective_sample_count(source_size, sample_fraction)
    if selected_size == 0:
        return []
    selection_multiplier, selection_offset = affine_permutation(
        source_size,
        np.random.SeedSequence([int(selection_seed), 0x53554253]),
    )
    selection_inverse = (
        0
        if source_size == 1
        else pow(selection_multiplier, -1, source_size)
    )

    def _selected(raw_indices: np.ndarray) -> np.ndarray:
        if selected_size == source_size:
            return np.ones(raw_indices.shape, dtype=bool)
        selection_positions = (
            selection_inverse * (raw_indices - selection_offset)
        ) % source_size
        return selection_positions < selected_size

    order = rng.permutation(num_episodes) if shuffle else np.arange(num_episodes)

    shards: list[ShardPlan] = []
    current_shard: ShardPlan = []
    current_cost = 0

    for ep_idx in order:
        ep_len = int(episode_lengths[ep_idx])
        if selected_anchors is not None:
            ep_steps = [tuple(map(int, pair)) for pair in selected_anchors[starts[ep_idx]:starts[ep_idx + 1]]]
        elif sequence_config is not None and ep_len > 0:
            window_starts = sequence_config.window_starts(ep_len)
            raw_indices = int(episode_offsets[ep_idx]) + np.arange(
                len(window_starts), dtype=np.int64
            )
            selected_windows = np.flatnonzero(_selected(raw_indices)).tolist()
            ep_steps = [
                (int(ep_idx), int(window_starts[window_idx]))
                for window_idx in selected_windows
            ]
        elif step_selection == "all" and ep_len > 0:
            raw_indices = int(episode_offsets[ep_idx]) + np.arange(ep_len, dtype=np.int64)
            selected_steps = np.flatnonzero(_selected(raw_indices)).tolist()
            ep_steps = [(int(ep_idx), int(step_idx)) for step_idx in selected_steps]
        elif step_selection == "stop" and ep_len > 0:
            raw_index = np.asarray([int(stop_ordinals[ep_idx])], dtype=np.int64)
            ep_steps = [(int(ep_idx), ep_len - 1)] if bool(_selected(raw_index)[0]) else []
        else:
            ep_steps = []
        if not ep_steps:
            continue

        if current_shard and current_cost + len(ep_steps) > shard_size:
            shards.append(current_shard)
            current_shard = []
            current_cost = 0

        current_shard.extend(ep_steps)
        current_cost += len(ep_steps)

        if current_shard and current_cost >= shard_size:
            shards.append(current_shard)
            current_shard = []
            current_cost = 0

    if current_shard:
        shards.append(current_shard)

    if shuffle:
        for shard in shards:
            rng.shuffle(shard)

    return shards


def _shard_cost(shard: ShardPlan, episode_lengths: np.ndarray) -> int:
    """Approximate per-shard compute cost for rank balancing."""
    if not shard:
        return 0
    episode_ids = {ep_idx for ep_idx, _ in shard}
    return len(shard) + int(sum(int(episode_lengths[ep_idx]) for ep_idx in episode_ids))


def group_shards_by_cost(
    shards: list[ShardPlan],
    episode_lengths: np.ndarray,
    *,
    world_size: int,
    bucket_count: int,
    rng: np.random.Generator,
) -> list[ShardPlan]:
    """Sortish grouping so adjacent ranks receive shards with similar cost."""
    if world_size <= 1 or len(shards) <= world_size:
        return shards

    bucket_size = max(world_size, int(bucket_count) * world_size)
    grouped: list[ShardPlan] = []
    for start in range(0, len(shards), bucket_size):
        bucket = shards[start:start + bucket_size]
        bucket.sort(key=lambda shard: (_shard_cost(shard, episode_lengths), len(shard)))
        for group_start in range(0, len(bucket), world_size):
            group = bucket[group_start:group_start + world_size]
            if len(group) == world_size:
                rng.shuffle(group)
            grouped.extend(group)
    return grouped


# ---------------------------------------------------------------------------
# ShardScheduler
# ---------------------------------------------------------------------------


class ShardScheduler:
    """封装 shard 规划、DDP/worker 分片、epoch 管理。

    Dataset 持有一个 ShardScheduler，并在每个 epoch 穷尽
    :meth:`worker_shards` 返回的有限计划。

    Args:
        episode_lengths: 每个 episode 的长度。
        shard_size: 每个 shard 的目标 step 数。
        shuffle: 是否打乱顺序。
        seed: 随机种子基数。
        rank: DDP rank。
        world_size: DDP world size。
        step_selection: ``all`` 调度全部 step；``stop`` 仅调度每个 episode 的最后一步。
    """

    def __init__(
        self,
        episode_lengths: np.ndarray,
        shard_size: int = 2048,
        shuffle: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        group_by_length: bool = False,
        length_group_bucket_count: int = 64,
        pad_across_ranks: bool = False,
        local_batch_size: int = 0,
        step_selection: str = "all",
        step_index_path: str | None = None,
        sequence_config: TrajectorySequenceConfig | None = None,
        sample_fraction: float = 1.0,
    ):
        self._ep_lengths = episode_lengths
        self.shard_size = shard_size
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.group_by_length = bool(group_by_length)
        self.length_group_bucket_count = max(1, int(length_group_bucket_count))
        self.pad_across_ranks = bool(pad_across_ranks)
        self.local_batch_size = max(0, int(local_batch_size))
        self.step_selection = str(step_selection).strip().lower()
        if self.step_selection not in {"all", "stop"}:
            raise ValueError(f"Unsupported step_selection={self.step_selection!r}")

        self.sequence_config = TrajectorySequenceConfig.from_value(sequence_config)
        if self.sequence_config is not None:
            if self.step_selection != "all":
                raise ValueError("trajectory sequence mode requires step_selection='all'")
            if step_index_path is not None:
                raise ValueError("trajectory sequence mode does not support step_index_path")
        self.sample_fraction = source_sample_fraction(
            {"sample_fraction": sample_fraction}
        )
        self._selected_anchors = load_step_index(step_index_path, episode_lengths) if step_index_path else None
        if step_index_path and (self.step_selection != "all" or self.sample_fraction != 1.0):
            raise ValueError("step_index requires step_selection=all and sample_fraction=1")
        self._epoch = 0
        self._rank_epoch_size = 0
        lengths = np.asarray(episode_lengths, dtype=np.int64)
        self._raw_global_epoch_size = (
            int(lengths.sum())
            if self.step_selection == "all"
            else int(np.count_nonzero(lengths > 0))
        )
        if self.sequence_config is not None:
            self._raw_global_epoch_size = sum(
                len(self.sequence_config.window_starts(int(length))) for length in lengths
            )
        if self._selected_anchors is not None:
            self._raw_global_epoch_size = len(self._selected_anchors)
        self._global_epoch_size = effective_sample_count(
            self._raw_global_epoch_size,
            self.sample_fraction,
        )
        self._padding_size = 0
        self._shard_plans = self._build_shards()

    # -- epoch management ---------------------------------------------------

    def set_epoch(self, epoch: int):
        self._epoch = epoch
        self._shard_plans = self._build_shards()

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def rank_epoch_size(self) -> int:
        """Number of samples yielded by this rank in one finite epoch."""
        return self._rank_epoch_size

    @property
    def global_epoch_size(self) -> int:
        """Number of unique source samples before distributed tail padding."""
        return self._global_epoch_size

    @property
    def raw_global_epoch_size(self) -> int:
        """Number of source samples before applying sample_fraction."""
        return self._raw_global_epoch_size

    @property
    def padding_size(self) -> int:
        """Number of deterministic padding samples assigned to this rank."""
        return self._padding_size

    # -- shard access -------------------------------------------------------

    def worker_shards(self) -> list[ShardPlan]:
        """返回当前 DataLoader worker 应处理的 shard 子集。"""
        info = get_worker_info()
        if info is None:
            return self._shard_plans
        start, stop = worker_partition_bounds(self._rank_epoch_size, self.local_batch_size, info.id, info.num_workers)
        worker_plan: ShardPlan = []
        cursor = 0
        for shard in self._shard_plans:
            shard_stop = cursor + len(shard)
            overlap_start = max(start, cursor)
            overlap_stop = min(stop, shard_stop)
            if overlap_start < overlap_stop:
                worker_plan.extend(
                    shard[overlap_start - cursor:overlap_stop - cursor]
                )
            cursor = shard_stop
            if cursor >= stop:
                break
        return [
            worker_plan[index:index + self.shard_size]
            for index in range(0, len(worker_plan), self.shard_size)
        ]

    # -- internal -----------------------------------------------------------

    def _build_shards(self) -> list[ShardPlan]:
        """规划 shard 并按 DDP rank 分片。"""
        rng = np.random.default_rng(self.seed + self._epoch)
        all_shards = plan_shards(
            self._ep_lengths,
            self.shard_size,
            rng,
            self.shuffle,
            self.step_selection,
            sample_fraction=self.sample_fraction,
            selection_seed=self.seed,
            selected_anchors=self._selected_anchors,
            sequence_config=self.sequence_config,
        )
        if self.group_by_length:
            all_shards = group_shards_by_cost(
                all_shards,
                self._ep_lengths,
                world_size=self.world_size,
                bucket_count=self.length_group_bucket_count,
                rng=rng,
            )
        if not all_shards:
            self._rank_epoch_size = 0
            self._padding_size = 0
            return []

        # Slice the shuffled global plan into contiguous rank spans. Training
        # opts into equal-size tail padding; offline statistics keep a unique
        # partition so repeated tail samples cannot bias normalization.
        source_size = sum(len(shard) for shard in all_shards)
        rank_order = list(range(self.world_size))
        if self.shuffle:
            rng.shuffle(rank_order)
        span_index = rank_order.index(self.rank)
        quotient, remainder = divmod(source_size, self.world_size)
        if self.pad_across_ranks:
            target_size = quotient + int(remainder > 0)
            start = span_index * target_size
            stop = start + target_size
        else:
            target_size = quotient + int(span_index < remainder)
            start = span_index * quotient + min(span_index, remainder)
            stop = start + target_size

        rank_plan: ShardPlan = []
        cursor = 0
        source_stop = min(stop, source_size)
        for shard in all_shards:
            shard_stop = cursor + len(shard)
            overlap_start = max(start, cursor)
            overlap_stop = min(source_stop, shard_stop)
            if overlap_start < overlap_stop:
                rank_plan.extend(shard[overlap_start - cursor:overlap_stop - cursor])
            cursor = shard_stop
            if cursor >= source_stop:
                break

        padding_needed = max(0, stop - source_size)
        if padding_needed:
            for shard in all_shards:
                take = min(padding_needed, len(shard))
                rank_plan.extend(shard[:take])
                padding_needed -= take
                if padding_needed == 0:
                    break
        rank_shards = [
            rank_plan[index:index + self.shard_size]
            for index in range(0, len(rank_plan), self.shard_size)
        ]
        self._rank_epoch_size = target_size
        self._padding_size = (
            max(0, stop - source_size) - max(0, start - source_size)
            if self.pad_across_ranks else 0
        )
        return rank_shards
