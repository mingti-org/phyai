"""Collate independent variable-length trajectories by timestep on CPU."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Callable

import torch

_DROP_KEYS = ("long_sample_dropped_indices", "batch_memory_budget_dropped_indices")
_IDENTITY_KEYS = ("source", "dataset_path", "episode_index", "step_index")
_EPISODE_IDENTITY_KEYS = ("source", "dataset_path", "episode_index")
_WINDOW_META_KEYS = (*_EPISODE_IDENTITY_KEYS, "step_index", "window_start", "valid_length", "sequence_length")


class TrajectorySequenceCollator:
    """Transpose B independent episodes; repeat only the inactive tail carrier."""

    def __init__(
        self,
        base_collator: Callable[[list[dict[str, Any]]], Mapping[str, Any]],
        *,
        tbptt_segment_length: int,
    ) -> None:
        if not callable(base_collator):
            raise TypeError("base_collator must be callable")
        if (
            not isinstance(tbptt_segment_length, int)
            or isinstance(tbptt_segment_length, bool)
            or tbptt_segment_length <= 0
        ):
            raise ValueError("sequence TBPTT segment length must be a positive integer")
        self.base_collator = base_collator
        self.tbptt_segment_length = int(tbptt_segment_length)

    def set_navigation_normalization(self, stats: dict) -> None:
        self.base_collator.set_navigation_normalization(stats)

    def for_worker(self):
        prepare = getattr(self.base_collator, "for_worker", None)
        return type(self)(
            prepare() if callable(prepare) else self.base_collator, tbptt_segment_length=self.tbptt_segment_length
        )

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("trajectory sequence batch must be non-empty")
        lengths = []
        masks = {"step_mask": [], "action_loss_mask": []}
        for row_index, feature in enumerate(features):
            if not isinstance(feature, Mapping):
                raise TypeError("trajectory sequence features must be mappings")
            steps = feature.get("sequence_steps")
            if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not steps:
                raise ValueError("trajectory sequence feature requires non-empty sequence_steps")
            lengths.append(len(steps))
            for key in masks:
                mask = torch.as_tensor(feature.get(key), dtype=torch.bool)
                if mask.ndim != 1 or len(mask) != len(steps):
                    raise ValueError(f"trajectory sequence {key} must match sequence_steps shape [T]")
                masks[key].append(mask)
            meta = feature.get("sample_meta")
            if not isinstance(meta, Mapping) or meta.get("kind") != "trajectory_sequence":
                raise ValueError("trajectory sequence requires trajectory_sequence sample_meta")
            self._validate_contiguous_sequence_identity(feature, masks["step_mask"][-1], row_index=row_index)
            if torch.any(masks["action_loss_mask"][-1] & ~masks["step_mask"][-1]):
                raise ValueError("action_loss_mask must be a subset of step_mask")
            if meta.get("sequence_mode") == "full_episode":
                if meta["window_start"] != 0 or meta["valid_length"] != len(steps):
                    raise ValueError("full_episode must contain every step starting at zero")
                if int(meta.get("episode_length", -1)) != len(steps):
                    raise ValueError("full_episode sequence_length must match episode_length")
                if not torch.equal(masks["action_loss_mask"][-1], masks["step_mask"][-1]):
                    raise ValueError("full_episode requires supervision at every valid timestep")

        sequence_length = max(lengths)
        padded_masks = {}
        for key, rows in masks.items():
            result = torch.zeros((len(features), sequence_length), dtype=torch.bool)
            for row_index, mask in enumerate(rows):
                result[row_index, : len(mask)] = mask
            padded_masks[key] = result

        sequence_steps = []
        for step_index in range(sequence_length):
            step_features = [
                feature["sequence_steps"][min(step_index, length - 1)] for feature, length in zip(features, lengths)
            ]
            batch = self.base_collator(step_features)
            if not isinstance(batch, Mapping):
                raise TypeError("base trajectory collator must return a mapping")
            dropped = [key for key in _DROP_KEYS if key in batch]
            if dropped:
                raise RuntimeError(
                    f"trajectory sequence collation cannot drop rows independently by timestep: {dropped}"
                )
            self._validate_row_identity(step_features, batch, step_index=step_index)
            deferred = batch.get("_deferred_collation")
            if deferred is not None:
                # Repeat the identity/drop guard after rank-local processing.
                deferred.require_row_identity = True
            sequence_steps.append(batch)
        return {
            "sequence_steps": sequence_steps,
            **padded_masks,
            "sequence_tbptt_segment_length": self.tbptt_segment_length,
            "sequence_sample_meta": [dict(feature["sample_meta"]) for feature in features],
        }

    @staticmethod
    def _identity(value: Any) -> tuple[str, ...]:
        meta = value if isinstance(value, Mapping) else {}
        return tuple(str(meta.get(key)) for key in _IDENTITY_KEYS)

    @staticmethod
    def _required_int(meta: Mapping[str, Any], key: str, *, row_index: int) -> int:
        value = meta[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"trajectory sequence row {row_index} sample_meta.{key} must be an integer")
        return int(value)

    @classmethod
    def _validate_contiguous_sequence_identity(
        cls,
        feature: dict[str, Any],
        row_mask: torch.Tensor,
        *,
        row_index: int,
    ) -> None:
        sequence_length = int(row_mask.shape[0])
        top_meta = feature["sample_meta"]
        missing = [key for key in _WINDOW_META_KEYS if key not in top_meta]
        if missing:
            raise ValueError(f"trajectory sequence row {row_index} sample_meta is missing identity fields: {missing}")

        window_start = cls._required_int(top_meta, "window_start", row_index=row_index)
        top_step_index = cls._required_int(top_meta, "step_index", row_index=row_index)
        valid_length = cls._required_int(top_meta, "valid_length", row_index=row_index)
        declared_length = cls._required_int(top_meta, "sequence_length", row_index=row_index)
        if window_start < 0 or top_step_index != window_start:
            raise ValueError(
                f"trajectory sequence row {row_index} window_start must equal non-negative sample_meta.step_index"
            )
        if declared_length != sequence_length:
            raise ValueError(
                f"trajectory sequence row {row_index} sample_meta.sequence_length must be {sequence_length}"
            )
        if valid_length <= 0 or valid_length > sequence_length:
            raise ValueError(f"trajectory sequence row {row_index} valid_length must be in [1, {sequence_length}]")
        expected_mask = torch.arange(sequence_length, device=row_mask.device) < valid_length
        if not torch.equal(row_mask, expected_mask):
            raise ValueError(f"trajectory sequence row {row_index} step_mask must be a non-empty contiguous prefix")

        steps = feature["sequence_steps"]
        top_episode_identity = tuple(str(top_meta[key]) for key in _EPISODE_IDENTITY_KEYS)
        last_valid_identity: tuple[str, ...] | None = None
        for timestep, step in enumerate(steps):
            step_meta = cls._step_meta(step, row_index=row_index, timestep=timestep)
            step_episode_identity = tuple(str(step_meta[key]) for key in _EPISODE_IDENTITY_KEYS)
            if step_episode_identity != top_episode_identity:
                raise ValueError(
                    f"trajectory sequence row {row_index} crosses source, dataset, or episode at timestep {timestep}"
                )
            step_index = cls._required_int(step_meta, "step_index", row_index=row_index)
            step_identity = (*step_episode_identity, str(step_index))
            if timestep < valid_length:
                expected_step_index = window_start + timestep
                if step_index != expected_step_index:
                    raise ValueError(
                        "trajectory sequence row "
                        f"{row_index} timestep {timestep} must use contiguous step_index={expected_step_index}"
                    )
                last_valid_identity = step_identity
            elif step_identity != last_valid_identity:
                raise ValueError(
                    f"trajectory sequence row {row_index} timestep {timestep} padding must reuse final valid identity"
                )

    @classmethod
    def _step_meta(cls, step: Any, *, row_index: int, timestep: int) -> Mapping[str, Any]:
        if not isinstance(step, Mapping):
            raise ValueError(f"trajectory sequence row {row_index} timestep {timestep} must be a mapping")
        step_meta = step.get("sample_meta")
        if not isinstance(step_meta, Mapping):
            raise ValueError(f"trajectory sequence row {row_index} timestep {timestep} requires mapping sample_meta")
        missing = [key for key in _IDENTITY_KEYS if key not in step_meta]
        if missing:
            raise ValueError(
                f"trajectory sequence row {row_index} timestep {timestep} "
                f"sample_meta is missing identity fields: {missing}"
            )
        return step_meta

    @classmethod
    def _validate_row_identity(
        cls,
        step_features: list[dict[str, Any]],
        batch: Mapping[str, Any],
        *,
        step_index: int,
    ) -> None:
        output_meta = batch.get("sample_meta")
        if not isinstance(output_meta, Sequence) or isinstance(output_meta, (str, bytes)):
            raise RuntimeError("base trajectory collator must preserve sample_meta row identity")
        if len(output_meta) != len(step_features):
            raise RuntimeError(
                "base trajectory collator changed sequence batch size at timestep "
                f"{step_index}: expected={len(step_features)}, got={len(output_meta)}"
            )
        expected = [cls._identity(feature.get("sample_meta")) for feature in step_features]
        actual = [cls._identity(meta) for meta in output_meta]
        if actual != expected:
            raise RuntimeError(f"base trajectory collator changed row identity or ordering at timestep {step_index}")


__all__ = ["TrajectorySequenceCollator"]
