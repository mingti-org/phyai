"""Dataset 实现：ShardedEpisodeDataset（单数据集）和 MixtureDataset（多数据集混合）。

利用 scheduler.py 中的 ShardScheduler 基础设施实现 IO 高效的 IterableDataset。
"""

from __future__ import annotations

import copy
import logging
import random
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from contextlib import closing
from itertools import islice
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key
from enactive.data.common.mixtures import (
    normalize_batch_mixing_config,
    normalize_sampling_mode,
    sampling_cycle_epoch,
    stamp_sequence_rng,
    training_source_identity_from_meta,
    worker_partition_bounds,
)
from enactive.data.common.resume import SkippedSample

from .embodiments import EmbodimentId
from .episode_loader import EpisodeCache, EpisodeDataError, EpisodeLoader
from .scheduler import ShardPlan, ShardScheduler
from .sequence import TrajectorySequenceConfig, build_sequence_masks, parse_sequence_config
from .stats import RunningStats, load_norm_stats, save_norm_stats
from .step_extractor import StepExtractor
from .transforms import NormalizeTransform, Transform
from enactive.data.common.discrete_action import (
    discrete_action_forward_threshold_m,
    discrete_action_positive_yaw_action,
    discrete_action_turn_threshold_deg,
    infer_discrete_action_from_pose_pair,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ShardedEpisodeDataset — 单数据集 shard reader
# ---------------------------------------------------------------------------


class ShardedEpisodeDataset(IterableDataset):
    """基于 shard 的 IterableDataset，用于单个数据集。

    每个有限 epoch 穷尽当前 rank 的 shard；epoch 边界由 trainer 调用
    ``set_epoch`` 推进，不在数据层用 ``max_steps`` 截断或重复样本。

    每个 yield 的 step dict 会自动注入：
      - metadata 中的所有字段（如 fps）
      - embodiment_id（int）

    如果传入 ``norm_stats_path``，会自动加载统计量并设置到 transforms
    中的 NormalizeTransform 上（通过 ``set_metadata``）。

    Args:
        loader: EpisodeLoader 实例。
        step_extractor: StepExtractor 实例。
        embodiment_id: 该数据集的 embodiment 类型。
        transforms: dict→dict 变换列表。如果为 None，
            尝试从 registry 获取该 embodiment 对应的 train_transforms。
        norm_stats_path: norm stats JSON 路径。自动加载并注入到 transforms。
        shard_size: 每个 shard 的目标 step 数。
        shuffle: 是否打乱 episode/step 顺序。
        seed: 随机种子基数。
        rank: DDP rank。
        world_size: DDP world size。
        step_selection: ``all`` 调度全部 step；``stop`` 仅调度每个 episode 的最后一步。
    """

    def __init__(
        self,
        loader: EpisodeLoader,
        step_extractor: StepExtractor,
        embodiment_id: EmbodimentId = EmbodimentId.DRONE,
        transforms: list[Callable[[dict], dict]] | None = None,
        norm_stats_path: str | None = None,
        shard_size: int = 2048,
        shuffle: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        group_by_length: bool = False,
        length_group_bucket_count: int = 64,
        pad_across_ranks: bool = True,
        local_batch_size: int = 0,
        step_selection: str = "all",
        step_index_path: str | None = None,
        sample_fraction: float = 1.0,
        transform_metadata: dict[str, Any] | None = None,
        forward_keep_rate: float = 1.0,
        sequence_config: TrajectorySequenceConfig | None = None,
    ):
        super().__init__()
        self.loader = loader
        self.step_extractor = copy.deepcopy(step_extractor)
        self.embodiment_id = int(embodiment_id)

        self._meta = loader.metadata()
        self._norm_stats_path = norm_stats_path
        self._transform_metadata = dict(transform_metadata or {})
        self.sequence_config = parse_sequence_config(sequence_config)
        if self.sequence_config is not None:
            if str(step_selection).strip().lower() != "all":
                raise ValueError("trajectory sequence mode requires step_selection='all'")
            if step_index_path is not None:
                raise ValueError("trajectory sequence mode does not support step_index_path")
            if float(forward_keep_rate) != 1.0:
                raise ValueError("trajectory sequence mode requires forward_keep_rate=1.0")

        # Forward-action subsampling: stream-drop a fraction of samples whose
        # IMMEDIATE action is FORWARD to rebalance the action distribution toward
        # STOP/turn (Qwen-RobotNav style). 1.0 = off (no-op). Needs the discrete
        # action pose window (offset[0,1]).
        self._seed = int(seed)
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.forward_keep_rate = float(forward_keep_rate)
        self._forward_subsample = self.forward_keep_rate < 1.0
        if self._forward_subsample and not any(
            field.name == "discrete_action_pose_window" for field in getattr(self.step_extractor, "fields", ())
        ):
            raise ValueError("forward_keep_rate < 1 requires the discrete action pose window")

        # deepcopy transforms 避免多实例共享状态
        if transforms is not None:
            self.transforms: list[Callable] = copy.deepcopy(transforms)
        else:
            # 从 registry 获取默认 transforms
            self.transforms = self._load_default_transforms()

        # 如果有 norm_stats_path，加载 stats 并注入到 transforms
        self._norm_stats: dict | None = None
        if self._transform_metadata.get("navigation_normalization") is not None:
            self._norm_stats = self._transform_metadata["norm_stats"]
        elif norm_stats_path:
            self._load_and_set_norm_stats(norm_stats_path)

        if self._transform_metadata:
            self._set_metadata_on_transforms(self._transform_metadata)

        # Decode original pixels; the model rank owns every numerical image transform.
        self._decode_video_size = None

        # 调度器
        self.scheduler = ShardScheduler(
            episode_lengths=loader.episode_lengths,
            shard_size=shard_size,
            shuffle=shuffle,
            seed=seed,
            rank=rank,
            world_size=world_size,
            group_by_length=group_by_length,
            length_group_bucket_count=length_group_bucket_count,
            pad_across_ranks=pad_across_ranks,
            local_batch_size=local_batch_size,
            step_selection=step_selection,
            step_index_path=step_index_path,
            sequence_config=self.sequence_config,
            sample_fraction=sample_fraction,
        )

    # -- public API ---------------------------------------------------------

    @property
    def metadata(self) -> dict[str, Any]:
        return self._meta

    def set_epoch(self, epoch: int):
        self._shared_epoch.fill_(int(epoch))
        self.scheduler.set_epoch(epoch)

    def __len__(self) -> int:
        return self.scheduler.rank_epoch_size

    def denormalize(self, key: str, value: np.ndarray) -> np.ndarray:
        """反归一化（推理时使用）。查找 transforms 中处理该 key 的 NormalizeTransform。"""
        for t in self.transforms:
            if isinstance(t, NormalizeTransform) and t.has_stats and key in t.keys:
                return t.denormalize(key, value)
        return value

    def __iter__(self) -> Iterator[dict]:
        """Iterate this worker's finite shard assignment once."""
        epoch = int(self._shared_epoch.item())
        self.scheduler.set_epoch(epoch)
        rng = None
        if self._forward_subsample:
            winfo = get_worker_info()
            wid = winfo.id if winfo is not None else 0
            # per-worker deterministic RNG so workers make independent skip
            # decisions and the run is reproducible for a given seed.
            rng = random.Random((self._seed * 1_000_003) ^ (wid + 1))
            fwd_thr = discrete_action_forward_threshold_m()
            turn_thr = discrete_action_turn_threshold_deg()
            pos_yaw = discrete_action_positive_yaw_action()
        for shard_plan in self.scheduler.worker_shards():
            raw_shard = self._load_shard_raw(shard_plan)
            for sample in raw_shard:
                # Forward-action subsampling (stream rejection, BEFORE transforms
                # so dropped samples skip their transform CPU). The class comes
                # from the raw discrete-action pose window so the dropped class ==
                # the model's discrete_action_target (0=STOP/1=FWD/2,3=turn).
                if rng is not None and self._should_skip_forward(
                    sample.get("discrete_action_pose_window"),
                    rng,
                    self.forward_keep_rate,
                    forward_threshold_m=fwd_thr,
                    turn_threshold_deg=turn_thr,
                    positive_yaw_action=pos_yaw,
                ):
                    continue
                sample = self._transform_sample(sample)
                meta = dict(sample["sample_meta"])
                meta[TRAINING_RNG_KEY_FIELD] = make_training_rng_key(
                    training_seed=self._seed,
                    logical_epoch=epoch,
                    component_name="trajectory",
                    component_index=0,
                    source_identity=training_source_identity_from_meta(meta),
                    sampling_cycle=0,
                )
                sample["sample_meta"] = meta
                stamp_sequence_rng(sample)
                yield sample

    @staticmethod
    def _should_skip_forward(
        poses,
        rng: random.Random,
        keep_rate: float,
        *,
        forward_threshold_m: float,
        turn_threshold_deg: float,
        positive_yaw_action: int,
    ) -> bool:
        """True iff this sample's immediate action is FORWARD and the RNG rejects
        it (keep with prob ``keep_rate``). STOP / turn / missing-pose → never
        skipped. Class is the same one the discrete head supervises."""
        if poses is None:
            return False
        arr = np.asarray(poses, dtype=np.float64)
        if arr.ndim < 2 or arr.shape[0] < 2:
            return False
        cls = infer_discrete_action_from_pose_pair(
            arr[0],
            arr[1],
            forward_threshold_m=forward_threshold_m,
            turn_threshold_deg=turn_threshold_deg,
            positive_yaw_action=positive_yaw_action,
        )
        return cls == 1 and rng.random() > keep_rate

    # -- internal -----------------------------------------------------------

    def _load_default_transforms(self) -> list[Callable]:
        """从 registry 获取该 embodiment 的 train_transforms（deepcopy）。"""
        try:
            from .registry import get_dataset_type

            emb_name = EmbodimentId(self.embodiment_id).name
            config = get_dataset_type(emb_name)
            return copy.deepcopy(config.train_transforms)
        except (KeyError, ValueError):
            return []

    def _load_and_set_norm_stats(self, path: str) -> None:
        """加载 norm stats 并通过 set_metadata 注入到所有 Transform。"""
        all_stats = load_norm_stats(path)
        emb_name = EmbodimentId(self.embodiment_id).name
        if emb_name not in all_stats:
            logger.warning(
                f"Embodiment {emb_name!r} not found in {path}, "
                f"available: {list(all_stats.keys())}. Skipping normalization."
            )
            return
        self._norm_stats = all_stats[emb_name]
        self._set_metadata_on_transforms({"norm_stats": self._norm_stats})

    def _set_metadata_on_transforms(self, metadata: dict) -> None:
        """对所有 Transform 子类调 set_metadata。"""
        for t in self.transforms:
            if isinstance(t, Transform):
                t.set_metadata(metadata)

    def _build_sample_meta(self, ep_idx: int, step_idx: int, episode_length: int | None = None) -> dict[str, Any]:
        root = getattr(self.loader, "_root", None)
        source = root.name if root is not None else self._meta.get("dataset_name", "trajectory")
        try:
            embodiment = EmbodimentId(self.embodiment_id).name
        except Exception:
            embodiment = str(self.embodiment_id)
        meta = {
            "kind": "trajectory",
            "execution": "sharded",
            "source": source,
            "dataset_path": str(root) if root is not None else "",
            "episode_index": int(ep_idx),
            "step_index": int(step_idx),
            "embodiment_id": int(self.embodiment_id),
            "embodiment": embodiment,
        }
        if episode_length is not None:
            meta["episode_length"] = int(episode_length)
        if self._meta.get("fps") is not None:
            meta["fps"] = self._meta.get("fps")
        return meta

    def _transform_sample(self, sample: dict) -> dict:
        """Apply the existing step transforms to a step or every valid sequence slot."""

        if self.sequence_config is None:
            sample_meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else None
            for transform in self.transforms:
                sample = transform(sample)
            if sample_meta is not None and "sample_meta" not in sample:
                sample["sample_meta"] = sample_meta
            return sample

        steps = sample.get("sequence_steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("trajectory sequence sample requires non-empty sequence_steps")
        valid_length = int(sample.get("sample_meta", {}).get("valid_length", len(steps)))
        if len(steps) != valid_length:
            raise ValueError(
                "raw trajectory sequence must contain only its valid steps: "
                f"steps={len(steps)}, valid_length={valid_length}"
            )

        transformed_steps: list[MutableMapping[str, Any]] = []
        for step in steps:
            step_meta = step.get("sample_meta") if isinstance(step.get("sample_meta"), dict) else None
            transformed = step
            for transform in self.transforms:
                transformed = transform(transformed)
            if not isinstance(transformed, MutableMapping):
                raise TypeError("trajectory step transforms must return a mutable mapping")
            if step_meta is not None and "sample_meta" not in transformed:
                transformed["sample_meta"] = step_meta
            transformed_steps.append(transformed)

        padded_length = int(sample["sample_meta"]["sequence_length"])
        while len(transformed_steps) < padded_length:
            transformed_steps.append(copy.deepcopy(transformed_steps[-1]))
        if len(transformed_steps) != padded_length:
            raise ValueError(
                f"trajectory sequence transform produced too many steps: {len(transformed_steps)} > {padded_length}"
            )
        return {**sample, "sequence_steps": transformed_steps}

    def _load_sample(self, ep_idx: int, step_idx: int, cache: EpisodeCache) -> dict:
        if self.sequence_config is None:
            return self._load_step(ep_idx, step_idx, cache)
        episode_length = int(self.loader.episode_lengths[ep_idx])
        valid_length = self.sequence_config.valid_length(episode_length, step_idx)
        padded_length = self.sequence_config.padded_length(episode_length)
        if valid_length <= 0:
            raise RuntimeError("scheduler produced an empty trajectory sequence window")
        steps = [self._load_step(ep_idx, index, cache) for index in range(step_idx, step_idx + valid_length)]
        return {
            "sequence_steps": steps,
            **build_sequence_masks(length=padded_length, valid_length=valid_length),
            "sample_meta": {
                **steps[0]["sample_meta"],
                "kind": "trajectory_sequence",
                "window_start": step_idx,
                "valid_length": valid_length,
                "sequence_length": padded_length,
                "sequence_mode": self.sequence_config.mode,
                "episode_length": episode_length,
            },
        }

    def _load_step(self, ep_idx: int, step_idx: int, cache: EpisodeCache) -> dict:
        try:
            ep_data = cache.get(self.loader, ep_idx, self._decode_video_size)
            sample = self.step_extractor(ep_data, step_idx)
        except EpisodeDataError as exc:
            raise EpisodeDataError(
                "sharded trajectory epoch cannot skip a broken sample: "
                f"ep_idx={ep_idx}, step_idx={step_idx}, "
                f"cause={type(exc).__name__}: {exc}"
            ) from exc
        existing_meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
        sample["sample_meta"] = {
            **self._build_sample_meta(
                int(getattr(ep_data, "episode_index", ep_idx)),
                step_idx,
                episode_length=sample.get("episode_length", self.loader.episode_lengths[ep_idx]),
            ),
            **existing_meta,
        }
        sample.update({**self._meta, "embodiment_id": self.embodiment_id})
        return sample

    def _iter_shard_raw_chunks(
        self,
        shard_plan: ShardPlan,
        *,
        chunk_size: int,
        max_samples: int | None = None,
    ) -> Iterator[list[dict]]:
        """Bound raw chunks and retain an LRU of lazily decoded episodes."""
        chunk_size = max(1, int(chunk_size))
        sample_limit = None if max_samples is None else max(1, int(max_samples))
        results: list[dict] = []
        yielded = 0
        with EpisodeCache() as cache:
            for ep_idx, step_idx in shard_plan:
                results.append(self._load_sample(ep_idx, step_idx, cache))
                reached_limit = sample_limit is not None and yielded + len(results) >= sample_limit
                if len(results) >= chunk_size or reached_limit:
                    if reached_limit:
                        cache.close()
                    yielded += len(results)
                    yield results
                    results = []
                    if reached_limit:
                        return
            if results:
                cache.close()
                yield results

    def _load_shard_raw(self, shard_plan: ShardPlan) -> list[dict]:
        """Load one complete raw shard for non-interleaved callers."""
        results: list[dict] = []
        for chunk in self._iter_shard_raw_chunks(
            shard_plan,
            chunk_size=max(1, len(shard_plan)),
            max_samples=max(1, len(shard_plan)),
        ):
            results.extend(chunk)
        return results


# ---------------------------------------------------------------------------
# MixtureDataset — finite, exhaustive multi-dataset epoch
# ---------------------------------------------------------------------------


class MixtureDataset(IterableDataset):
    """将多个 :class:`ShardedEpisodeDataset` 按 exhaustive 合同混合。

    这是最终对接训练框架的 Dataset。

    构造时自动合并同 embodiment_id 子 dataset 的 norm stats（通过
    RunningStats.merge 做直方图级精确合并），并更新各子 dataset 的 transforms。

    Args:
        datasets: 子 dataset 列表。
        seed: 随机种子。
    """

    def __init__(
        self,
        datasets: list[ShardedEpisodeDataset],
        seed: int = 42,
        batch_mixing: dict[str, Any] | bool | None = None,
        sampling_mode: str = "exhaustive",
        *,
        local_batch_size: int = 0,
    ):
        super().__init__()
        if not datasets:
            raise ValueError("MixtureDataset requires at least one source")
        self.datasets = list(datasets)
        self.sampling_mode = normalize_sampling_mode({"mode": sampling_mode})
        source_lengths = [dataset.scheduler.rank_epoch_size for dataset in self.datasets]
        if any(int(length) <= 0 for length in source_lengths):
            raise ValueError("MixtureDataset sources must be non-empty on every rank")
        self.component_epoch_counts = np.asarray(source_lengths, dtype=np.int64)
        if int(self.component_epoch_counts.sum()) <= 0:
            raise ValueError("MixtureDataset requires at least one non-empty source")
        self.interleave_proportions = self.component_epoch_counts.astype(np.float64)
        self.interleave_proportions /= self.interleave_proportions.sum()
        self.seed = seed
        self._epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.batch_mixing = normalize_batch_mixing_config(batch_mixing)
        self.local_batch_size = int(local_batch_size)
        self._resume_prefix = None

        # 自动合并同 embodiment 的 norm stats
        self._merge_norm_stats()

    def __len__(self) -> int:
        return int(self.component_epoch_counts.sum())

    def worker_epoch_sample_count(self, *, worker: tuple[int, int] | None = None) -> int:
        """Count samples for the active worker or plan resume for (worker id, worker count)."""
        return sum(
            self._worker_sample_count(
                int(epoch_samples),
                dataset.scheduler.local_batch_size,
                worker=worker,
            )
            for dataset, epoch_samples in zip(
                self.datasets,
                self.component_epoch_counts,
            )
        )

    def set_epoch(self, epoch: int):
        self._epoch = epoch
        self._shared_epoch.fill_(int(epoch))
        for d in self.datasets:
            d.set_epoch(epoch)

    def __iter__(self) -> Iterator[dict | SkippedSample]:
        yield from self.iter_sampling_cycle(int(self._shared_epoch.item()), 0)

    def ordered_eval_subset(self, positions: Sequence[int]) -> Dataset:
        """Plan logical positions in the rank's current epoch before starting workers."""
        if get_worker_info() is not None:
            raise RuntimeError("ordered evaluation positions must be selected outside DataLoader workers")
        selected = []
        previous = -1
        epoch_size = len(self)
        with closing(self._iter_ordered_references()) as references:
            for position in positions:
                if not previous < position < epoch_size:
                    raise ValueError("ordered evaluation positions must be strictly increasing and within the epoch")
                reference = next(islice(references, position - previous - 1, None), None)
                if reference is None:
                    raise RuntimeError(f"sharded evaluation epoch ended before logical position {position}")
                selected.append(reference)
                previous = position
        return _OrderedMixtureSamples(self, selected, self._epoch)

    def iter_sampling_cycle(
        self, epoch: int, cycle: int, *, skip_payload: Callable[[], bool] | None = None,
    ) -> Iterator[dict | SkippedSample]:
        """Iterate a deterministic cycle, allowing an enclosing mixture to skip payloads."""
        child_epoch = sampling_cycle_epoch(int(epoch), int(cycle))
        self._epoch = child_epoch
        for dataset in self.datasets:
            dataset.set_epoch(child_epoch)
        skip = 0
        info = get_worker_info()
        worker = info.id if info else 0
        prefix = self._resume_prefix
        if prefix is not None and int(epoch) == prefix[0] and int(cycle) == 0:
            skip = prefix[1][worker]
        started = time.monotonic()
        if skip:
            print(f"[resume-data] worker={worker} advance {skip} sample references", flush=True)
        # Mixing only needs source/episode identities. Do expensive extraction
        # and transforms for the next output sample, never for the lookahead.
        with EpisodeCache() as cache, closing(self._iter_ordered_references()) as ordered:
            for offset, reference in enumerate(ordered):
                if offset < skip:
                    if (offset + 1) % max(1, skip // 4) == 0 or offset + 1 == skip:
                        print(
                            f"[resume-data] worker={worker} references={offset + 1}/{skip} "
                            f"elapsed={time.monotonic() - started:.1f}s",
                            flush=True,
                        )
                    yield SkippedSample()
                    continue
                if skip_payload is not None and skip_payload():
                    yield SkippedSample()
                    continue
                yield self._load_reference(reference, cache, epoch=epoch, cycle=cycle)

    def _iter_ordered_references(self) -> Iterator[dict]:
        episode_cfg = self.batch_mixing.get("episode_interleave") or {}
        with closing(self._iter_exhaustive_references()) as references:
            if self.batch_mixing.get("enabled") and episode_cfg.get("enabled"):
                yield from self._iter_episode_interleaved_batches(references)
            else:
                yield from references

    def _load_reference(self, reference: dict, cache: EpisodeCache, *, epoch: int, cycle: int) -> dict:
        ds_idx, ep_idx, step_idx = reference["sample_ref"]
        dataset = self.datasets[ds_idx]
        sample = dataset._transform_sample(dataset._load_sample(ep_idx, step_idx, cache))
        meta = dict(sample["sample_meta"])
        meta.update(
            {
                key: value
                for key, value in reference["sample_meta"].items()
                if key.startswith("batch_mixing") or key == "data_mixture_sampling_cycle"
            }
        )
        meta[TRAINING_RNG_KEY_FIELD] = make_training_rng_key(
            training_seed=self.seed,
            logical_epoch=int(epoch),
            component_name="trajectory",
            component_index=ds_idx,
            source_identity=training_source_identity_from_meta(meta),
            sampling_cycle=int(cycle),
        )
        sample["sample_meta"] = meta
        stamp_sequence_rng(sample)
        return sample

    def _iter_exhaustive_references(self) -> Iterator[dict]:
        """Original finite source scheduling, without opening episode data."""
        active_target = min(
            len(self.datasets),
            int(self.batch_mixing.get("active_datasets", 4)),
        )
        samples_per_dataset = int(self.batch_mixing.get("samples_per_dataset", 32))
        annotate = bool(self.batch_mixing.get("annotate_sample_meta", True))
        worker_targets = [
            self._worker_sample_count(int(epoch_samples), dataset.scheduler.local_batch_size)
            for dataset, epoch_samples in zip(self.datasets, self.component_epoch_counts)
        ]
        plan_iterators = [iter(dataset.scheduler.worker_shards()) for dataset in self.datasets]
        current_plans: list[ShardPlan | None] = [None] * len(self.datasets)
        plan_cursors = [0] * len(self.datasets)
        emitted = [0] * len(self.datasets)
        exhausted = np.asarray([target <= 0 for target in worker_targets], dtype=bool)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._epoch, 0x45504F43]))
        source_deficits = rng.random(len(self.datasets)) * 1e-6

        def _next_segment(ds_idx: int) -> Iterator[dict] | None:
            while True:
                remaining = worker_targets[ds_idx] - emitted[ds_idx]
                if remaining <= 0:
                    exhausted[ds_idx] = True
                    return None
                plan = current_plans[ds_idx]
                cursor = plan_cursors[ds_idx]
                if plan is None or cursor >= len(plan):
                    try:
                        plan = next(plan_iterators[ds_idx])
                    except StopIteration:
                        exhausted[ds_idx] = True
                        return None
                    current_plans[ds_idx] = plan
                    cursor = 0
                stop = min(
                    len(plan),
                    cursor + samples_per_dataset,
                    cursor + remaining,
                )
                segment = plan[cursor:stop]
                plan_cursors[ds_idx] = stop
                if segment:
                    break

            ds = self.datasets[ds_idx]

            def _samples() -> Iterator[dict]:
                for ep_idx, step_idx in segment:
                    emitted[ds_idx] += 1
                    yield {
                        "sample_ref": (ds_idx, ep_idx, step_idx),
                        "sample_meta": ds._build_sample_meta(
                            ep_idx,
                            step_idx,
                            episode_length=int(ds.scheduler._ep_lengths[ep_idx]),
                        ),
                    }

            return _samples()

        def _new_slot(excluded: set[int]) -> dict[str, Any] | None:
            while True:
                available = ~exhausted
                for ds_idx in excluded:
                    available[ds_idx] = False
                if not np.any(available):
                    return None
                probs = self.interleave_proportions * available
                probs /= probs.sum()
                source_deficits[available] += probs[available]
                scores = np.where(available, source_deficits, -np.inf)
                ds_idx = int(np.argmax(scores))
                source_deficits[ds_idx] -= 1.0
                segment = _next_segment(ds_idx)
                if segment is not None:
                    return {
                        "ds_idx": ds_idx,
                        "iterator": segment,
                        "deficit": float(rng.random() * 1e-6),
                    }

        slots: list[dict[str, Any]] = []
        while len(slots) < active_target:
            slot = _new_slot({int(item["ds_idx"]) for item in slots})
            if slot is None:
                break
            slots.append(slot)

        try:
            while slots:
                active_weights = np.asarray(
                    [self.interleave_proportions[int(slot["ds_idx"])] for slot in slots],
                    dtype=np.float64,
                )
                active_weights /= active_weights.sum()
                for slot, weight in zip(slots, active_weights):
                    slot["deficit"] = float(slot["deficit"]) + float(weight)
                slot_idx = max(
                    range(len(slots)),
                    key=lambda index: float(slots[index]["deficit"]),
                )
                slot = slots[slot_idx]
                slot["deficit"] = float(slot["deficit"]) - 1.0
                ds_idx = int(slot["ds_idx"])
                try:
                    sample = next(slot["iterator"])
                except StopIteration:
                    close = getattr(slot["iterator"], "close", None)
                    if close is not None:
                        close()
                    excluded = {int(item["ds_idx"]) for index, item in enumerate(slots) if index != slot_idx}
                    replacement = _new_slot(excluded)
                    if replacement is None:
                        slots.pop(slot_idx)
                    else:
                        slots[slot_idx] = replacement
                    continue
                if annotate and isinstance(sample, MutableMapping):
                    meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
                    sample["sample_meta"] = {
                        **meta,
                        "batch_mixing": "exhaustive_interleave",
                        "batch_mixing_dataset_index": ds_idx,
                        "data_mixture_sampling_cycle": 0,
                    }
                yield sample
        finally:
            for slot in slots:
                close = getattr(slot["iterator"], "close", None)
                if close is not None:
                    close()
            for dataset in self.datasets:
                dataset.set_epoch(self._epoch)

    @staticmethod
    def _worker_sample_count(length: int, local_batch_size: int, *, worker: tuple[int, int] | None = None) -> int:
        if worker is None:
            info = get_worker_info()
            if info is None:
                return length
            worker = (info.id, info.num_workers)
        start, stop = worker_partition_bounds(length, local_batch_size, *worker)
        return stop - start

    def sampling_contract(self) -> dict[str, Any]:
        return {
            "mode": self.sampling_mode,
            "epoch_size": len(self),
            "components": [
                {
                    "source_size": int(dataset.scheduler.raw_global_epoch_size),
                    "sample_fraction": float(dataset.scheduler.sample_fraction),
                    "effective_size": int(dataset.scheduler.global_epoch_size),
                    "rank_size": int(dataset.scheduler.rank_epoch_size),
                    "epoch_samples": int(epoch_samples),
                }
                for dataset, epoch_samples in zip(
                    self.datasets,
                    self.component_epoch_counts,
                )
            ],
        }

    # -- internal -----------------------------------------------------------

    def _iter_episode_interleaved_batches(self, samples: Iterator[dict]) -> Iterator[dict]:
        """Reorder the mixed sample stream so each local batch has unique episodes.

        PyTorch DataLoader workers collate consecutive samples from an
        IterableDataset. This wrapper therefore emits samples in fixed-size
        blocks matching the per-device batch size and enforces an upper bound on
        repeated episode identities inside each block.
        """
        cfg = self.batch_mixing.get("episode_interleave") or {}
        batch_size = self.local_batch_size
        if batch_size <= 1:
            logger.warning(
                "batch_mixing.episode_interleave is enabled but local_batch_size is not set; "
                "skipping local-batch episode interleave"
            )
            yield from samples
            return

        max_per_episode = int(cfg.get("max_samples_per_episode_per_batch", 1))
        buffer_size = max(batch_size, int(cfg.get("buffer_size", 256)))
        max_fill_attempts = int(cfg.get("max_fill_attempts", 2048))
        strict = bool(cfg.get("strict", True))
        annotate = bool(self.batch_mixing.get("annotate_sample_meta", True))
        identity_fields = tuple(cfg.get("identity_fields", ("source", "episode")))

        stream = iter(samples)
        buffer: list[dict] = []
        exhausted = False
        block_index = 0

        def _fill_one() -> bool:
            nonlocal exhausted
            if exhausted:
                return False
            try:
                buffer.append(next(stream))
                return True
            except StopIteration:
                exhausted = True
                return False

        def _fill_to_target() -> None:
            while len(buffer) < buffer_size and _fill_one():
                pass

        _fill_to_target()
        while buffer:
            block: list[tuple[dict, tuple[str, ...]]] = []
            episode_counts: dict[tuple[str, ...], int] = defaultdict(int)
            fill_attempts = 0

            while len(block) < batch_size:
                pick_idx = None
                pick_key: tuple[str, ...] | None = None
                for idx, sample in enumerate(buffer):
                    key = self._sample_episode_key(sample, identity_fields)
                    if episode_counts[key] < max_per_episode:
                        pick_idx = idx
                        pick_key = key
                        break

                if pick_idx is not None and pick_key is not None:
                    sample = buffer.pop(pick_idx)
                    episode_counts[pick_key] += 1
                    block.append((sample, pick_key))
                    if len(buffer) < buffer_size:
                        _fill_one()
                    continue

                if not exhausted and fill_attempts < max_fill_attempts:
                    filled = _fill_one()
                    fill_attempts += 1
                    if filled:
                        continue

                if strict:
                    if exhausted:
                        while buffer and len(block) < batch_size:
                            sample = buffer.pop(0)
                            key = self._sample_episode_key(sample, identity_fields)
                            episode_counts[key] += 1
                            block.append((sample, key))
                        break
                    counts_preview = {
                        self._format_episode_key(key): count for key, count in list(episode_counts.items())[:16]
                    }
                    buffer_keys_preview = [
                        self._format_episode_key(self._sample_episode_key(sample, identity_fields))
                        for sample in buffer[:16]
                    ]
                    raise RuntimeError(
                        "Unable to build an episode-interleaved local batch: "
                        f"batch_size={batch_size}, max_per_episode={max_per_episode}, "
                        f"buffer_size={buffer_size}, max_fill_attempts={max_fill_attempts}, "
                        f"partial_counts={counts_preview}, buffer_head={buffer_keys_preview}"
                    )

                if buffer:
                    sample = buffer.pop(0)
                    key = self._sample_episode_key(sample, identity_fields)
                    episode_counts[key] += 1
                    block.append((sample, key))
                    continue
                break

            for slot_idx, (sample, key) in enumerate(block):
                if annotate and isinstance(sample, MutableMapping):
                    meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
                    sample["sample_meta"] = {
                        **meta,
                        "batch_mixing_episode_interleave": "local_batch",
                        "batch_mixing_local_batch_index": int(block_index),
                        "batch_mixing_local_batch_slot": int(slot_idx),
                        "batch_mixing_episode_key": self._format_episode_key(key),
                    }
                yield sample
            block_index += 1
            _fill_to_target()

    @staticmethod
    def _sample_episode_key(sample: Any, identity_fields: tuple[str, ...]) -> tuple[str, ...]:
        meta = sample.get("sample_meta") if isinstance(sample, Mapping) else None
        if not isinstance(meta, Mapping):
            return ("missing_meta",)

        parts: list[str] = []
        for field in identity_fields:
            normalized = str(field).strip().lower()
            if normalized in {"episode", "episode_index"}:
                value = meta.get("episode_index")
                if value is None:
                    value = meta.get("trajectory_id")
            elif normalized == "trajectory_id":
                value = meta.get("trajectory_id")
                if value is None:
                    value = meta.get("episode_index")
            elif normalized == "source":
                value = (
                    meta.get("source")
                    or meta.get("dataset_name")
                    or meta.get("dataset")
                    or meta.get("dataset_path")
                    or meta.get("path")
                )
            elif normalized in {"dataset_path", "path"}:
                value = meta.get("dataset_path") or meta.get("path")
            else:
                value = meta.get(field)
            parts.append(str(value) if value is not None else "unknown")
        return tuple(parts)

    @staticmethod
    def _format_episode_key(key: tuple[str, ...]) -> str:
        return "::".join(str(part) for part in key)

    def _merge_norm_stats(self) -> None:
        """按 embodiment_id 分组，合并 norm stats 并更新 transforms。

        使用 RunningStats.merge 做全局直方图范围下的近似 q01/q99 合并。
        """
        # 按 embodiment_id 分组
        by_emb: dict[int, list[ShardedEpisodeDataset]] = defaultdict(list)
        for ds in self.datasets:
            if ds._transform_metadata.get("navigation_normalization") is not None:
                # Resolved task bounds are immutable; never merge by embodiment.
                continue
            if ds._norm_stats is not None:
                by_emb[ds.embodiment_id].append(ds)

        for emb_id, ds_list in by_emb.items():
            if len(ds_list) <= 1:
                continue

            # The builder installs one contract-addressed premerged runtime
            # artifact for every source. Reusing it avoids loading/merging 231
            # source histograms independently on every training rank.
            stats_paths = {ds._norm_stats_path for ds in ds_list}
            if len(stats_paths) == 1 and None not in stats_paths:
                merged_stats = ds_list[0]._norm_stats
                for ds in ds_list:
                    ds._norm_stats = merged_stats
                    ds._set_metadata_on_transforms({"norm_stats": merged_stats})
                logger.info(
                    "Using premerged norm stats for embodiment %s across %d datasets: %s",
                    EmbodimentId(emb_id).name,
                    len(ds_list),
                    next(iter(stats_paths)),
                )
                continue

            # 获取所有 field names（取并集）
            all_fields = set()
            for ds in ds_list:
                all_fields.update(ds._norm_stats.keys())

            merged_stats: dict[str, dict] = {}
            for field in all_fields:
                # 收集该 field 的 RunningStats（从 _running_state 恢复）
                rs_list = []
                for ds in ds_list:
                    field_stats = ds._norm_stats.get(field)
                    if field_stats and "_running_state" in field_stats:
                        rs = RunningStats.from_state_dict(field_stats["_running_state"])
                        rs_list.append(rs)
                    elif field_stats:
                        logger.warning(
                            f"Field {field!r} missing _running_state in dataset "
                            f"(embodiment={EmbodimentId(emb_id).name}). "
                            f"Cannot merge precisely, using first available stats."
                        )

                if len(rs_list) < 2:
                    # 不需要合并或无法合并，保留原值
                    for ds in ds_list:
                        if field in ds._norm_stats:
                            merged_stats[field] = ds._norm_stats[field]
                            break
                    continue

                # 统一直方图范围后近似合并 quantile。
                merged_rs = RunningStats.merge(*rs_list)
                merged_stats[field] = merged_rs.get_statistics()
                merged_stats[field]["_running_state"] = merged_rs.state_dict()

            # 用合并后的 stats 更新每个子 dataset 的 transforms
            for ds in ds_list:
                ds._norm_stats = merged_stats
                ds._set_metadata_on_transforms({"norm_stats": merged_stats})

            logger.info(
                f"Merged norm stats for embodiment {EmbodimentId(emb_id).name}: "
                f"{len(ds_list)} datasets, fields={list(merged_stats.keys())}"
            )


class _OrderedMixtureSamples(Dataset):
    """Read preselected references with a lazy, worker-local episode cache."""

    def __init__(self, mixture: MixtureDataset, references: list[dict], epoch: int):
        self._mixture = mixture
        self._references = references
        self._epoch = epoch
        self._cache: EpisodeCache | None = None

    def __len__(self) -> int:
        return len(self._references)

    def __getitem__(self, index: int) -> dict:
        if self._cache is None:
            self._cache = EpisodeCache()
        return self._mixture._load_reference(self._references[index], self._cache, epoch=self._epoch, cycle=0)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_cache": None}

    def __del__(self) -> None:
        if self._cache is not None:
            self._cache.close()


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import time

    from .episode_loader import LeRobotEpisodeLoader
    from .step_extractor import FieldExtractor, FieldSpec, offset

    DATA_PATH = os.environ.get("ENACTIVE_SMOKE_DATA_PATH")
    if not DATA_PATH:
        raise SystemExit("Set ENACTIVE_SMOKE_DATA_PATH to a LeRobot VLN-CE dataset root.")
    loader = LeRobotEpisodeLoader(DATA_PATH)

    fast_fields = [
        FieldSpec("state", "observation.state", offset([0])),
        FieldSpec("action", "action", offset(list(range(0, 64, 2))), columns=slice(0, 7)),
        FieldSpec("task", "task", offset([0])),
    ]
    fast_extractor = FieldExtractor(fast_fields)

    # --- Without norm stats (passthrough) ---
    print("--- ShardedEpisodeDataset (no norm stats, take 500) ---")
    ds = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=fast_extractor,
        embodiment_id=EmbodimentId.DRONE,
        transforms=[],  # explicit empty, no registry lookup
        shard_size=256,
        shuffle=True,
        seed=0,
    )

    t0 = time.time()
    count = 0
    for step in ds:
        count += 1
        if count == 1:
            print(f"  keys: {list(step.keys())}")
            print(f"  state shape: {step['state'].shape}")
            print(f"  action shape: {step['action'].shape}")
        if count >= 500:
            break
    elapsed = time.time() - t0
    print(f"  {count} steps in {elapsed:.2f}s ({count / elapsed:.0f} steps/s)")

    # --- With norm stats ---
    # First compute stats in-package. Keep this smoke test independent from
    # optional offline tooling.
    print("\n--- Computing norm stats for test (2000 steps) ---")
    import tempfile
    from pathlib import Path

    stats_path = str(Path(tempfile.gettempdir()) / "test_dataset_norm.json")
    stats_running = {"state": RunningStats(), "action": RunningStats()}
    stats_count = 0
    for step in ShardedEpisodeDataset(
        loader=loader,
        step_extractor=fast_extractor,
        embodiment_id=EmbodimentId.DRONE,
        transforms=[],
        shard_size=256,
        shuffle=False,
        seed=0,
    ):
        stats_running["state"].update(step["state"])
        stats_running["action"].update(step["action"])
        stats_count += 1
        if stats_count >= 2000:
            break
    stats_payload = {"DRONE": {}}
    for key, running in stats_running.items():
        stats = running.get_statistics()
        stats["_running_state"] = running.state_dict()
        stats_payload["DRONE"][key] = stats
    save_norm_stats(stats_payload, stats_path)
    print(f"  Saved to {stats_path}")

    print("\n--- ShardedEpisodeDataset (with norm stats, take 500) ---")
    ds_norm = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=fast_extractor,
        embodiment_id=EmbodimentId.DRONE,
        norm_stats_path=stats_path,
        shard_size=256,
        shuffle=True,
        seed=0,
    )

    t0 = time.time()
    count = 0
    for step in ds_norm:
        count += 1
        if count == 1:
            print(f"  keys: {list(step.keys())}")
            print(f"  state (normalized): {step['state']}")
            print(f"  action[0] (normalized): {step['action'][0]}")
            # denormalize round-trip
            raw_state = ds_norm.denormalize("state", step["state"])
            print(f"  state (denormalized): {raw_state}")
        if count >= 500:
            break
    elapsed = time.time() - t0
    print(f"  {count} steps in {elapsed:.2f}s ({count / elapsed:.0f} steps/s)")

    # --- MixtureDataset with auto merge ---
    print("\n--- MixtureDataset (exhaustive epoch, auto merge) ---")
    ds_a = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=fast_extractor,
        embodiment_id=EmbodimentId.DRONE,
        norm_stats_path=stats_path,
        shard_size=256,
        shuffle=True,
        seed=0,
    )
    ds_b = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=fast_extractor,
        embodiment_id=EmbodimentId.DRONE,
        norm_stats_path=stats_path,
        shard_size=256,
        shuffle=True,
        seed=1,
    )
    mixture = MixtureDataset([ds_a, ds_b], seed=42)

    t0 = time.time()
    count = 0
    for step in mixture:
        count += 1
    elapsed = time.time() - t0
    print(f"  {count} steps in {elapsed:.2f}s ({count / elapsed:.0f} steps/s)")
    assert count == 500

    print("\nSmoke test passed!")
