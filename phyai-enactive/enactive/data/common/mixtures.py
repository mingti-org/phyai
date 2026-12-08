# -*- coding: utf-8 -*-
"""Dataset mixing and sampling utilities shared by training data builders."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Iterator, List

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler, Subset, get_worker_info

from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key
from enactive.data.common.resume import SkippedSample


SAMPLING_MODE_EXHAUSTIVE = "exhaustive"
SAMPLING_MODES = frozenset({SAMPLING_MODE_EXHAUSTIVE})


def worker_partition_bounds(length: int, batch_size: int, worker_id: int, num_workers: int) -> tuple[int, int]:
    """Split a rank's samples into contiguous worker ranges, with any batch tail on worker zero."""
    unit = max(1, batch_size)
    full, tail = divmod(length, unit)
    per_worker, extra = divmod(full, num_workers)
    start = (worker_id * per_worker + min(worker_id, extra)) * unit
    count = (per_worker + int(worker_id < extra)) * unit
    if worker_id > 0:
        start += tail
    else:
        count += tail
    return start, start + count


def training_source_identity_from_meta(existing_meta: dict) -> str:
    """Encode a source-local sample position, never its storage or display name."""
    identity_fields = (
        "sample_index",
        "episode_index", "step_index", "trajectory_id", "base_index",
    )
    identity = {
        field: existing_meta[field]
        for field in identity_fields
        if existing_meta.get(field) is not None
    }
    if not any(
        field in identity
        for field in ("sample_index", "episode_index", "step_index", "trajectory_id", "base_index")
    ):
        raise KeyError("iterable training sample metadata must provide a stable source position")
    return json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stamp_sequence_rng(sample: dict) -> None:
    """Derive temporal RNG keys from the final sample draw and physical step."""
    if "sequence_steps" not in sample:
        return
    parent = sample["sample_meta"][TRAINING_RNG_KEY_FIELD]
    draw = {key: value for key, value in parent.items() if key not in {"version", "source_identity"}}
    steps = []
    for step in sample["sequence_steps"]:
        meta = dict(step["sample_meta"])
        meta[TRAINING_RNG_KEY_FIELD] = make_training_rng_key(
            **draw,
            source_identity={
                "sequence": parent["source_identity"],
                "step": training_source_identity_from_meta(meta),
            },
        )
        steps.append({**step, "sample_meta": meta})
    sample["sequence_steps"] = steps


def normalize_sampling_mode(value: object) -> str:
    """Normalize the public data sampling mode."""

    if isinstance(value, dict):
        unknown = sorted(set(value) - {"mode"})
        if unknown:
            raise ValueError(f"Unknown sampling fields: {unknown}")
        value = value.get("mode", SAMPLING_MODE_EXHAUSTIVE)
    elif value is None:
        value = SAMPLING_MODE_EXHAUSTIVE
    else:
        raise ValueError("sampling must be a mapping")
    mode = str(value).strip().lower()
    if mode not in SAMPLING_MODES:
        raise ValueError(
            f"sampling.mode must be one of {sorted(SAMPLING_MODES)}, got {value!r}"
        )
    return mode


def normalize_batch_mixing_config(value: Any) -> dict:
    """Resolve sharded interleave options without accepting runtime batch size."""
    if value is False:
        return {"enabled": False}
    if value is True or value is None:
        value = {"episode_interleave": True}
    if not isinstance(value, dict):
        raise ValueError("batch_mixing must be a mapping, bool, or null")
    if "raw_buffer_size" in value:
        raise ValueError("batch_mixing.raw_buffer_size was removed: mixing now buffers sample references")
    allowed = {"enabled", "active_datasets", "samples_per_dataset", "annotate_sample_meta", "episode_interleave"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"Unsupported batch_mixing fields: {unknown}")
    episode = value.get("episode_interleave")
    if episode is False or episode is None:
        episode = {"enabled": False}
    elif episode is True:
        episode = {}
    if not isinstance(episode, dict):
        raise ValueError("batch_mixing.episode_interleave must be a mapping, bool, or null")
    episode_allowed = {"enabled", "max_samples_per_episode_per_batch", "buffer_size", "max_fill_attempts", "strict", "identity_fields"}
    unknown = sorted(set(episode) - episode_allowed)
    if unknown:
        raise ValueError(f"Unsupported batch_mixing.episode_interleave fields: {unknown}")

    def boolean(options: dict, key: str, default: bool) -> bool:
        selected = options.get(key, default)
        if type(selected) is not bool:
            raise ValueError(f"batch_mixing {key} must be a boolean")
        return selected

    def positive(options: dict, key: str, default: int) -> int:
        selected = options.get(key, default)
        if type(selected) is not int or selected < 1:
            raise ValueError(f"batch_mixing {key} must be a positive integer")
        return selected

    fields = episode.get("identity_fields", ("source", "episode"))
    if not isinstance(fields, (list, tuple)) or not fields or any(not isinstance(field, str) or not field for field in fields):
        raise ValueError("batch_mixing.episode_interleave.identity_fields must be a non-empty list of strings")
    return {
        "enabled": boolean(value, "enabled", True),
        "active_datasets": positive(value, "active_datasets", 4),
        "samples_per_dataset": positive(value, "samples_per_dataset", 32),
        "annotate_sample_meta": boolean(value, "annotate_sample_meta", True),
        "episode_interleave": {
            "enabled": boolean(episode, "enabled", True),
            "max_samples_per_episode_per_batch": positive(episode, "max_samples_per_episode_per_batch", 1),
            "buffer_size": positive(episode, "buffer_size", 256),
            "max_fill_attempts": positive(episode, "max_fill_attempts", 2048),
            "strict": boolean(episode, "strict", True),
            "identity_fields": tuple(fields),
        },
    }


def validate_batch_mixing_config(value: Any) -> None:
    """Reject unsupported sharded mixing options at a source config boundary."""
    normalize_batch_mixing_config(value)


def sharded_sampler_option_errors(config: dict[str, Any], *, has_sharded_reader: bool) -> dict[str, str]:
    """Validate sharded sampling options and check root reader applicability."""
    errors: dict[str, str] = {}
    if "forward_keep_rate" in config:
        errors["forward_keep_rate"] = "forward_keep_rate is retired. Exhaustive epochs include all forward steps"
    if not has_sharded_reader:
        fields = (
            "shard_size",
            "group_by_length",
            "length_group_bucket_count",
            "batch_mixing",
            "cot_source_key",
        )
        errors.update({
            field: f"{field} requires a canonical sharded trajectory source" for field in fields if field in config
        })
        return errors

    for field in ("shard_size", "length_group_bucket_count"):
        if field in config and (type(config[field]) is not int or config[field] < 1):
            errors[field] = f"{field} must be a positive integer"
    if "group_by_length" in config and type(config["group_by_length"]) is not bool:
        errors["group_by_length"] = "group_by_length must be a boolean"
    if "length_group_bucket_count" in config and "length_group_bucket_count" not in errors:
        if config.get("group_by_length") is not True:
            errors["length_group_bucket_count"] = "length_group_bucket_count requires group_by_length: true"
    if "batch_mixing" in config:
        try:
            validate_batch_mixing_config(config["batch_mixing"])
        except ValueError as exc:
            errors["batch_mixing"] = str(exc)
    return errors


def dagger_base_exclusion_error(value: object, *, has_base: bool, has_replay: bool) -> str | None:
    if type(value) is not bool:
        return "dagger_exclude_base_trajectory must be a boolean"
    if value and not (has_base and has_replay):
        return "dagger_exclude_base_trajectory requires both base trajectory and dagger_replay sources"
    return None


def source_sample_fraction(entry: dict) -> float:
    """Validate one source's fixed-subset fraction."""

    value = entry.get("sample_fraction", 1.0)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not 0.0 < float(value) <= 1.0
    ):
        raise ValueError("datasets[].sample_fraction must be a finite number in (0, 1]")
    return float(value)


def effective_sample_count(source_size: int, sample_fraction: float) -> int:
    """Return the exact size of a non-empty fixed source subset."""

    size = int(source_size)
    if size < 0:
        raise ValueError("source_size must be non-negative")
    fraction = source_sample_fraction({"sample_fraction": sample_fraction})
    if size == 0:
        return 0
    return max(1, int(math.floor(size * fraction)))


def sampling_cycle_epoch(epoch: int, cycle: int) -> int:
    """Return a deterministic child epoch for repeated source traversal."""

    if int(cycle) == 0:
        return int(epoch)
    return (int(epoch) + 1) * 1_000_003 + int(cycle)


def affine_permutation(length: int, seed_sequence: np.random.SeedSequence, *, shuffle: bool = True) -> tuple[int, int]:
    """Return O(1)-memory parameters for a deterministic permutation."""
    if int(length) <= 0:
        raise ValueError("Permutation length must be positive")
    if not shuffle:
        return 1, 0
    rng = np.random.default_rng(seed_sequence)
    multiplier = int(rng.integers(1, length + 1))
    while math.gcd(multiplier, length) != 1:
        multiplier = multiplier % length + 1
    return multiplier, int(rng.integers(0, length))


class DeterministicFractionDataset(Dataset):
    """Fixed deterministic subset of a finite map-style dataset."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        sample_fraction: float,
        seed: int,
        effective_size: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.source_size = int(len(dataset))
        self.sample_fraction = source_sample_fraction(
            {"sample_fraction": sample_fraction}
        )
        expected_size = effective_sample_count(self.source_size, self.sample_fraction)
        self.effective_size = (
            expected_size if effective_size is None else int(effective_size)
        )
        if not 0 < self.effective_size <= self.source_size:
            raise ValueError(
                "DeterministicFractionDataset effective_size must be in "
                f"[1, {self.source_size}], got {self.effective_size}"
            )
        self.seed = int(seed)
        self._selection_multiplier, self._selection_offset = affine_permutation(
            self.source_size,
            np.random.SeedSequence([self.seed, 0x53554253]),
        )

    def __len__(self) -> int:
        return self.effective_size

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __getitem__(self, index: int):
        index = int(index)
        if index < 0:
            index += self.effective_size
        if not 0 <= index < self.effective_size:
            raise IndexError(index)
        source_index = int(
            (self._selection_multiplier * index + self._selection_offset)
            % self.source_size
        )
        return self.dataset[source_index]

    def index_for_source(self, source_index: int) -> int | None:
        """Return a source sample's subset index, or None when it is excluded."""
        source_index = int(source_index)
        if not 0 <= source_index < self.source_size:
            raise IndexError(source_index)
        index = (
            (source_index - self._selection_offset)
            * pow(self._selection_multiplier, -1, self.source_size)
        ) % self.source_size
        return index if index < self.effective_size else None

    def sampling_contract(self) -> dict:
        return {
            "source_size": self.source_size,
            "sample_fraction": self.sample_fraction,
            "effective_size": self.effective_size,
            "seed": self.seed,
        }


class FiniteMixtureDataset(Dataset):
    """Finite deterministic epochs; component names label diagnostics, not RNG."""

    def __init__(
        self,
        components: list[tuple[Dataset, str]],
        *,
        seed: int = 42,
        sampling_mode: str = SAMPLING_MODE_EXHAUSTIVE,
        shuffle_indices: bool = True,
    ):
        valid = []
        for dataset, name in components:
            if len(dataset) > 0:
                valid.append((dataset, name))
        if not valid:
            raise ValueError("FiniteMixtureDataset requires at least one non-empty component")
        self.components = valid
        self.shuffle_indices = shuffle_indices
        self.seed = int(seed)
        self.sampling_mode = normalize_sampling_mode({"mode": sampling_mode})
        self.epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        component_lengths = np.asarray(
            [len(dataset) for dataset, _ in self.components], dtype=np.int64
        )
        self.component_epoch_counts = component_lengths
        self.length = int(self.component_epoch_counts.sum())
        self.probs = self.component_epoch_counts.astype(np.float64) / self.length
        self._cumulative_counts = np.cumsum(self.component_epoch_counts)
        self._permutation_multiplier = 1
        self._permutation_offset = 0
        self._component_permutations: dict[tuple[int, int], tuple[int, int]] = {}
        self._local_epoch: int | None = None
        self._refresh_schedule(0)

    def __len__(self) -> int:
        return self.length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._refresh_schedule(self.epoch)
        self._shared_epoch.fill_(self.epoch)
        self._local_epoch = self.epoch
        for dataset, _ in self.components:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)

    def _refresh_schedule(self, epoch: int) -> None:
        self._permutation_multiplier, self._permutation_offset = affine_permutation(
            self.length,
            np.random.SeedSequence([self.seed, int(epoch), 0x4D4150]),
            shuffle=self.shuffle_indices,
        )
        self._component_permutations.clear()

    def _ensure_epoch(self) -> None:
        current_epoch = int(self._shared_epoch.item())
        if self._local_epoch == current_epoch:
            return
        self.epoch = current_epoch
        self._local_epoch = current_epoch
        self._refresh_schedule(current_epoch)
        for dataset, _ in self.components:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(current_epoch)

    def _component_permutation(self, component_idx: int, cycle: int) -> tuple[int, int]:
        permutation = self._component_permutations.get((component_idx, cycle))
        if permutation is None:
            permutation = affine_permutation(
                len(self.components[component_idx][0]),
                np.random.SeedSequence(
                    [self.seed, self.epoch, component_idx, cycle, 0x434F4D50]
                ),
                shuffle=self.shuffle_indices,
            )
            if len(self._component_permutations) >= 4096:
                self._component_permutations.pop(next(iter(self._component_permutations)))
            self._component_permutations[(component_idx, cycle)] = permutation
        return permutation

    def index_for_component(self, component_idx: int, sample_idx: int) -> int:
        """Return a component sample's index in the current exhaustive epoch."""
        self._ensure_epoch()
        component_idx = int(component_idx)
        sample_idx = int(sample_idx)
        if not 0 <= component_idx < len(self.components):
            raise IndexError(component_idx)
        dataset_length = len(self.components[component_idx][0])
        if not 0 <= sample_idx < dataset_length:
            raise IndexError(sample_idx)
        multiplier, offset = self._component_permutation(component_idx, 0)
        component_position = (
            (sample_idx - offset) * pow(multiplier, -1, dataset_length)
        ) % dataset_length
        component_start = (
            0 if component_idx == 0 else int(self._cumulative_counts[component_idx - 1])
        )
        return (
            (component_start + component_position - self._permutation_offset)
            * pow(self._permutation_multiplier, -1, self.length)
        ) % self.length

    def __getitem__(self, index: int):
        self._ensure_epoch()
        index = int(index)
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        permuted_index = (
            self._permutation_multiplier * index + self._permutation_offset
        ) % self.length
        component_idx = int(
            np.searchsorted(self._cumulative_counts, permuted_index, side="right")
        )
        dataset, component_name = self.components[component_idx]
        component_start = (
            0 if component_idx == 0 else int(self._cumulative_counts[component_idx - 1])
        )
        component_position = int(permuted_index - component_start)
        dataset_length = len(dataset)
        cycle, cycle_position = divmod(component_position, dataset_length)
        multiplier, offset = self._component_permutation(component_idx, cycle)
        sample_idx = int((multiplier * cycle_position + offset) % dataset_length)
        sample = dataset[sample_idx]
        if isinstance(sample, dict):
            existing_meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
            sample = dict(sample)
            sample["sample_meta"] = {
                **existing_meta,
                "mixture_component": component_name,
                "mixture_component_index": int(component_idx),
                "mixture_sample_index": int(sample_idx),
                "mixture_sampling_cycle": int(cycle),
                TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                    training_seed=self.seed,
                    logical_epoch=self.epoch,
                    component_name="mixture",
                    component_index=component_idx,
                    source_identity=f"sample-index:{sample_idx}",
                    sampling_cycle=cycle,
                ),
            }
            stamp_sequence_rng(sample)
        return sample

    def component_summary(self) -> str:
        return ", ".join(
            f"{name}: len={len(dataset)}, samples={int(count)}, share={prob:.3f}"
            for (dataset, name), count, prob in zip(
                self.components,
                self.component_epoch_counts,
                self.probs,
            )
        )

    def sampling_contract(self) -> dict:
        return {
            "mode": self.sampling_mode,
            "epoch_size": self.length,
            "seed": self.seed,
            "components": [
                {
                    "name": name,
                    "source_size": len(dataset),
                    "epoch_samples": int(epoch_samples),
                }
                for (dataset, name), epoch_samples in zip(
                    self.components, self.component_epoch_counts
                )
            ],
        }


class IterableMixtureDataset(IterableDataset):
    """Finite distributed mixture with exhaustive epoch semantics."""

    def __init__(
        self,
        components: list[tuple[object, str]],
        *,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        local_batch_size: int = 0,
        sampling_mode: str = SAMPLING_MODE_EXHAUSTIVE,
    ):
        super().__init__()
        self.rank = int(rank)
        self.world_size = int(world_size)
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"Invalid distributed mixture identity: rank={rank}, world_size={world_size}"
            )
        self.global_sampling_components = tuple(components)
        valid = []
        self._component_slots: list[int] = []
        self._map_permutation_algorithm: str | None = None
        global_slot = 0
        rank_local_predecessor = False
        for dataset, name in self.global_sampling_components:
            try:
                dataset_len = len(dataset)  # type: ignore[arg-type]
            except TypeError:
                dataset_len = None
            empty = dataset_len is not None and dataset_len <= 0
            rank_local = self.world_size > 1 and isinstance(dataset, IterableDataset)
            if empty and not rank_local:
                continue
            if not empty:
                valid.append((dataset, str(name)))
                self._component_slots.append(global_slot)
            if rank_local:
                rank_local_predecessor = True
            elif rank_local_predecessor:
                self._map_permutation_algorithm = "global_component_slot_v1"
            global_slot += 1
        if not valid:
            raise ValueError("IterableMixtureDataset requires at least one non-empty component")
        self.components = valid
        self.seed = int(seed)
        self.sampling_mode = normalize_sampling_mode({"mode": sampling_mode})
        self._component_positions: list[range | None] = []
        self._component_source_lengths: list[int] = []
        self._component_lengths: list[int] = []
        # Partition map-style sources before interleaving. Rotating remainder
        # ownership across components keeps rank totals balanced without
        # padding a source by repeating one of its samples.
        remainder_cursor = 0
        for dataset, _ in self.components:
            source_length = int(len(dataset))
            self._component_source_lengths.append(source_length)
            if isinstance(dataset, IterableDataset):
                self._component_positions.append(None)
                self._component_lengths.append(source_length)
                continue
            shift = remainder_cursor % self.world_size
            first_position = (self.rank - shift) % self.world_size
            positions = range(first_position, source_length, self.world_size)
            self._component_positions.append(positions)
            self._component_lengths.append(len(positions))
            remainder_cursor += source_length % self.world_size
        self.component_epoch_counts = np.asarray(self._component_lengths, dtype=np.int64)
        self.length = int(self.component_epoch_counts.sum())
        self.epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.probs = self.component_epoch_counts.astype(np.float64)
        if self.length:
            self.probs /= self.length
        self.local_batch_size = max(0, int(local_batch_size or 0))
        self._resume_prefix: tuple[int, list[int]] | None = None

    def __len__(self) -> int:
        return self.length

    def worker_epoch_sample_count(self, *, worker: tuple[int, int] | None = None) -> int | None:
        """Count samples for the active worker or plan resume for (worker id, worker count)."""
        total = 0
        for component_idx, (dataset, _) in enumerate(self.components):
            if isinstance(dataset, IterableDataset):
                resolver = getattr(dataset, "worker_epoch_sample_count", None)
                if worker is None:
                    child_count = resolver() if callable(resolver) else None
                else:
                    if not callable(resolver) or not callable(getattr(dataset, "iter_sampling_cycle", None)):
                        raise TypeError(f"Fast resume does not support iterable component {type(dataset).__name__}")
                    child_count = resolver(worker=worker)
                    if child_count is None:
                        raise TypeError(
                            f"Fast resume requires a worker sample count for iterable component {type(dataset).__name__}"
                        )
                if child_count is None:
                    return None
                total += int(child_count)
                continue
            component_epoch_samples = int(self.component_epoch_counts[component_idx])
            start, stop = self._worker_bounds(
                component_epoch_samples,
                self.local_batch_size,
                worker=worker,
            )
            total += stop - start
        return total

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._shared_epoch.fill_(self.epoch)
        for dataset, _ in self.components:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)

    def component_summary(self) -> str:
        parts = []
        for (dataset, name), count, prob in zip(
            self.components,
            self.component_epoch_counts,
            self.probs,
        ):
            try:
                dataset_len = str(len(dataset))  # type: ignore[arg-type]
            except TypeError:
                dataset_len = "stream"
            parts.append(
                f"{name}: len={dataset_len}, samples={int(count)}, share={prob:.3f}"
            )
        return ", ".join(parts)

    def sampling_contract(self) -> dict:
        components = []
        for (dataset, name), source_size, epoch_samples in zip(
            self.components,
            self._component_source_lengths,
            self.component_epoch_counts,
        ):
            components.append(
                {
                    "name": name,
                    "source_size": int(source_size),
                    "epoch_samples": int(epoch_samples),
                    "iterable": isinstance(dataset, IterableDataset),
                }
            )
        contract = {
            "mode": self.sampling_mode,
            "epoch_size": self.length,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "components": components,
        }
        if self._map_permutation_algorithm is not None:
            contract["map_permutation_algorithm"] = self._map_permutation_algorithm
        return contract

    @staticmethod
    def _worker_bounds(length: int, batch_size: int, *, worker: tuple[int, int] | None = None) -> tuple[int, int]:
        if worker is None:
            info = get_worker_info()
            if info is None:
                return 0, length
            worker = (info.id, info.num_workers)
        return worker_partition_bounds(length, batch_size, *worker)

    def _annotate_sample(
        self,
        sample,
        component_name: str,
        component_idx: int,
        sample_idx: int | None,
        *,
        logical_epoch: int,
        sampling_cycle: int,
    ):
        if not isinstance(sample, dict):
            return sample
        existing_meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
        source_identity = self._source_identity(existing_meta, sample_idx=sample_idx)
        annotated = dict(sample)
        annotated["sample_meta"] = {
            **existing_meta,
            "data_mixture": True,
            "data_mixture_component": component_name,
            "data_mixture_component_index": int(component_idx),
            TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                training_seed=self.seed,
                logical_epoch=logical_epoch,
                component_name="mixture",  # Display names may contain storage paths.
                component_index=component_idx,
                source_identity=source_identity,
                sampling_cycle=sampling_cycle,
            ),
        }
        if sample_idx is not None:
            annotated["sample_meta"]["data_mixture_sample_index"] = int(sample_idx)
        stamp_sequence_rng(annotated)
        return annotated

    @staticmethod
    def _source_identity(existing_meta: dict, *, sample_idx: int | None):
        if sample_idx is not None:
            return f"sample-index:{int(sample_idx)}"
        nested_key = existing_meta.get(TRAINING_RNG_KEY_FIELD)
        if isinstance(nested_key, dict):
            # Keep child component indices even when diagnostic annotations are
            # disabled. Native producers use path-independent keys as well.
            return json.dumps(
                nested_key,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        return training_source_identity_from_meta(existing_meta)

    def __iter__(self):
        yield from self.iter_sampling_cycle(int(self._shared_epoch.item()), 0)

    def iter_sampling_cycle(self, epoch: int, cycle: int, *, skip_payload: Callable[[], bool] | None = None) -> Iterator:
        """Iterate a finite cycle, deferring payloads while an enclosing mixture skips batches."""
        logical_epoch = int(epoch)
        child_epoch = sampling_cycle_epoch(logical_epoch, int(cycle))
        if logical_epoch != self.epoch:
            self.epoch = logical_epoch
            for dataset, _ in self.components:
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(logical_epoch)
        info = get_worker_info()
        worker_id = int(info.id) if info is not None else 0
        prefix = self._resume_prefix
        skip = prefix[1][worker_id] if prefix is not None and logical_epoch == prefix[0] and int(cycle) == 0 else 0
        local_index = 0
        if skip:
            started = last_report = time.monotonic()
            print(f"[resume-data] mixed worker={worker_id} advance {skip} sample references", flush=True)

        def skipping() -> bool:
            return local_index < skip or (skip_payload is not None and skip_payload())

        advancing_prefix = skipping if skip or skip_payload is not None else None

        def _component_iterator(component_idx: int) -> Iterator:
            dataset, component_name = self.components[component_idx]
            if isinstance(dataset, IterableDataset):
                # Iterable children own their rank/worker partition. Repartitioning
                # their aggregate length here can disagree with nested per-source
                # batch rounding and either truncate or overrun one worker.
                resolver = getattr(dataset, "worker_epoch_sample_count", None)
                worker_samples = resolver() if callable(resolver) else None
                emitted = 0
                iterator_factory = getattr(dataset, "iter_sampling_cycle", None)
                if advancing_prefix is not None:
                    iterator = iterator_factory(child_epoch, 0, skip_payload=advancing_prefix)
                elif callable(iterator_factory):
                    iterator = iterator_factory(child_epoch, 0)
                else:
                    iterator = iter(dataset)
                for sample in iterator:
                    emitted += 1
                    if worker_samples is not None and emitted > int(worker_samples):
                        raise RuntimeError(
                            f"Exhaustive component {component_name!r} yielded more than "
                            f"the expected {int(worker_samples)} samples for this worker"
                        )
                    yield self._annotate_sample(
                        sample,
                        component_name,
                        component_idx,
                        None,
                        logical_epoch=logical_epoch,
                        sampling_cycle=int(cycle),
                    )
                if worker_samples is not None and emitted != int(worker_samples):
                    raise RuntimeError(
                        f"Exhaustive component {component_name!r} yielded {emitted} "
                        f"samples; expected {int(worker_samples)} for this worker"
                    )
                return

            component_epoch_samples = int(self.component_epoch_counts[component_idx])
            start, stop = self._worker_bounds(
                component_epoch_samples,
                self.local_batch_size,
            )
            if stop <= start:
                return
            dataset_len = len(dataset)  # type: ignore[arg-type]
            positions = self._component_positions[component_idx]
            if positions is None:
                raise RuntimeError(
                    f"Missing map partition for non-iterable component {component_name!r}"
                )
            map_component_slot = self._component_slots[component_idx]
            active_cycle = -1
            multiplier = 1
            offset = 0
            for local_position in range(start, stop):
                global_position = positions[local_position]
                source_cycle, cycle_position = divmod(global_position, dataset_len)
                if source_cycle != active_cycle:
                    active_cycle = source_cycle
                    multiplier, offset = affine_permutation(
                        dataset_len,
                        np.random.SeedSequence(
                            [
                                self.seed,
                                child_epoch,
                                map_component_slot,
                                source_cycle,
                                0x494E4458,
                            ]
                        ),
                    )
                sample_idx = (multiplier * cycle_position + offset) % dataset_len
                if advancing_prefix is not None and advancing_prefix():
                    yield SkippedSample()
                    continue
                sample = dataset[int(sample_idx)]  # type: ignore[index]
                annotated = self._annotate_sample(
                    sample,
                    component_name,
                    map_component_slot,
                    int(sample_idx),
                    logical_epoch=logical_epoch,
                    sampling_cycle=int(cycle) * 1_000_003 + int(source_cycle),
                )
                if isinstance(annotated, dict):
                    meta = annotated.get("sample_meta") or {}
                    annotated["sample_meta"] = {
                        **meta,
                        "data_mixture_sampling_cycle": int(source_cycle),
                    }
                yield annotated

        iterators = [_component_iterator(index) for index in range(len(self.components))]
        active = np.ones(len(iterators), dtype=bool)
        deficits = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, child_epoch, self.rank, worker_id, 0x4D4958]
            )
        ).random(len(iterators)) * 1e-6
        try:
            while np.any(active):
                active_probs = self.probs * active
                active_weight = active_probs.sum()
                if active_weight == 0:
                    break
                active_probs /= active_weight
                deficits[active] += active_probs[active]
                deficits[~active] = -np.inf
                component_idx = int(np.argmax(deficits))
                deficits[component_idx] -= 1.0
                try:
                    sample = next(iterators[component_idx])
                except StopIteration:
                    active[component_idx] = False
                    continue
                if isinstance(sample, dict):
                    meta = sample.get("sample_meta") if isinstance(sample.get("sample_meta"), dict) else {}
                    sample["sample_meta"] = {
                        **meta,
                        "data_mixture_worker_index": local_index,
                    }
                local_index += 1
                if skip and local_index <= skip:
                    now = time.monotonic()
                    if now - last_report >= 10 or local_index == skip:
                        elapsed = now - started
                        remaining = (skip - local_index) * elapsed / local_index
                        print(
                            f"[resume-data] mixed worker={worker_id} references={local_index}/{skip} "
                            f"elapsed={elapsed:.1f}s remaining={remaining:.1f}s",
                            flush=True,
                        )
                        last_report = now
                yield sample
        finally:
            for iterator in iterators:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()


def _resolve_subset_index(dataset, index: int):
    while isinstance(dataset, Subset):
        index = int(dataset.indices[index])
        dataset = dataset.dataset
    return dataset, int(index)


def _episode_length_score(dataset, trajectory_id: int) -> int:
    cache = getattr(dataset, "_enactive_episode_length_scores", None)
    if cache is None:
        cache = {}
        episode_path = getattr(dataset, "dataset_path", None)
        if episode_path is not None:
            episode_path = Path(episode_path) / "meta" / "episodes.jsonl"
            if episode_path.exists():
                with open(episode_path, "r", encoding="utf-8") as f:
                    for line in f:
                        ep = json.loads(line)
                        text = " ".join(str(x) for x in ep.get("tasks", []))
                        cache[int(ep["episode_index"])] = len(text) + int(ep.get("length", 0))
        setattr(dataset, "_enactive_episode_length_scores", cache)
    return int(cache.get(int(trajectory_id), 1024))


def estimate_vla_sample_length(dataset, index: int, epoch: int) -> int:
    dataset, index = _resolve_subset_index(dataset, index)
    if hasattr(dataset, "sample_step"):
        old_epoch = getattr(dataset, "epoch", None)
        try:
            dataset.set_epoch(epoch)
            sample_step = dataset.sample_step(index)
            single_dataset, trajectory_id = sample_step[0], sample_step[1]
        finally:
            if old_epoch is not None:
                dataset.set_epoch(old_epoch)
        return _episode_length_score(single_dataset, int(trajectory_id))
    if hasattr(dataset, "all_steps"):
        trajectory_id, _ = dataset.all_steps[index]
        return _episode_length_score(dataset, int(trajectory_id))
    return 1024


class DistributedLengthGroupedBatchSampler(Sampler[List[int]]):
    """DDP-aware sortish sampler that groups similar VLA lengths without full-epoch scans."""

    def __init__(
        self,
        dataset,
        per_device_batch_size: int,
        num_replicas: int,
        rank: int,
        seed: int = 42,
        bucket_count: int = 50,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.per_device_batch_size = int(per_device_batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.bucket_count = max(1, int(bucket_count))
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.global_batch_size = self.per_device_batch_size * self.num_replicas
        self.chunk_size = self.global_batch_size * 64

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(self.epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.global_batch_size
        return math.ceil(len(self.dataset) / self.global_batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        n = len(self.dataset)
        indices = torch.randperm(n, generator=generator).tolist()
        if self.drop_last:
            usable = (n // self.global_batch_size) * self.global_batch_size
            indices = indices[:usable]
        else:
            total_size = math.ceil(n / self.num_replicas) * self.num_replicas
            padding = total_size - n
            if padding:
                repeats = math.ceil(padding / max(1, n))
                indices.extend((indices * repeats)[:padding])

        for chunk_start in range(0, len(indices), self.chunk_size):
            chunk = indices[chunk_start:chunk_start + self.chunk_size]
            chunk.sort(key=lambda i: (estimate_vla_sample_length(self.dataset, i, self.epoch), i))

            for start in range(0, len(chunk), self.global_batch_size):
                global_batch = chunk[start:start + self.global_batch_size]
                if len(global_batch) < self.global_batch_size and self.drop_last:
                    continue
                perm = torch.randperm(len(global_batch), generator=generator).tolist()
                global_batch = [global_batch[i] for i in perm]
                local_size = len(global_batch) // self.num_replicas
                rank_start = self.rank * local_size
                yield global_batch[rank_start:rank_start + local_size]
