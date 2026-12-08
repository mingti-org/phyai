from __future__ import annotations

import json
from array import array
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import BatchFeature

from enactive.core.common.action_representation import CHUNK_ANCHOR, STEP_DELTA, normalize_navigation_action_representation
from enactive.core.common.navigation_normalization import normalize_state
from enactive.core.common.decoded_images import DecodedImageSequence

from enactive.data.dagger.replay import (
    has_positive_loss,
    is_correction_record,
    resolve_dagger_jsonl,
)
from enactive.data.dagger.record_io import iter_record_offsets, read_record_at, map_resource_paths
from enactive.data.dagger.index_cache import cached_offsets
from enactive.data.dagger.evtbench_replay_teacher import (
    EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
    EVTBENCH_STT_NATIVE_CONTROL,
)
from enactive.core.common.trajectory_ops import compute_understander_pose_delta_local
from enactive.data.trajectory.map.embodiment_tags import EMBODIMENT_TAG_MAPPING, EmbodimentTag
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS


def load_dagger_normalization_stats(
    path: str | Path,
    *,
    valid_action_dim: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load an existing checkpoint or sharded normalization sidecar for replay."""

    stats_path = Path(path).expanduser()
    if not stats_path.is_file():
        raise FileNotFoundError(f"DAgger normalization sidecar does not exist: {stats_path}")
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"DAgger normalization sidecar must be a mapping: {stats_path}")

    runtime = payload.get("DRONE", payload)
    if not isinstance(runtime, dict):
        raise ValueError(f"DAgger normalization sidecar has invalid DRONE stats: {stats_path}")
    action = runtime.get("action", runtime.get("actions"))
    state = runtime.get("state")
    if not isinstance(action, dict) or not isinstance(state, dict):
        raise ValueError(f"DAgger normalization sidecar requires action and state statistics: {stats_path}")

    action_q01 = _reduce_stat_vector(
        action.get("q01", action.get("min")),
        name="action.q01",
        dim=valid_action_dim,
        reducer="min",
    )
    action_q99 = _reduce_stat_vector(
        action.get("q99", action.get("max")),
        name="action.q99",
        dim=valid_action_dim,
        reducer="abs_max" if "DRONE" in payload else "max",
    )
    state_min = _reduce_stat_vector(
        state.get("min", state.get("q01")),
        name="state.min",
        dim=4,
        reducer="min",
    )
    state_max = _reduce_stat_vector(
        state.get("max", state.get("q99")),
        name="state.max",
        dim=4,
        reducer="max",
    )
    if np.any(action_q99 < action_q01):
        raise ValueError("DAgger action normalization q99 must be >= q01")
    if np.any(state_max < state_min):
        raise ValueError("DAgger state normalization max must be >= min")

    normalized = {
        "action": {
            "min": action_q01.tolist(),
            "max": action_q99.tolist(),
            "q01": action_q01.tolist(),
            "q99": action_q99.tolist(),
        },
        "state": {
            "min": state_min.tolist(),
            "max": state_max.tolist(),
            "q01": state_min.tolist(),
            "q99": state_max.tolist(),
        },
    }
    checkpoint_runtime = {
        name: {key: value for key, value in block.items() if key != "_running_state"}
        if isinstance(block, dict)
        else block
        for name, block in runtime.items()
        if not str(name).startswith("__")
    }
    checkpoint_stats = {"DRONE": checkpoint_runtime} if "DRONE" in payload else checkpoint_runtime
    return normalized, checkpoint_stats


def _reduce_stat_vector(
    value: Any,
    *,
    name: str,
    dim: int,
    reducer: str,
) -> np.ndarray:
    if value is None:
        raise ValueError(f"DAgger normalization sidecar is missing {name}")
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0 or array.shape[-1] < dim:
        raise ValueError(f"DAgger normalization {name} needs at least {dim} dimensions, got {array.shape}")
    array = array[..., :dim]
    if array.ndim > 1:
        axes = tuple(range(array.ndim - 1))
        if reducer == "min":
            array = array.min(axis=axes)
        elif reducer == "abs_max":
            array = np.abs(array).max(axis=axes)
        else:
            array = array.max(axis=axes)
    elif reducer == "abs_max":
        array = np.abs(array)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"DAgger normalization {name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float32)


def _iter_usable_record_offsets(
    jsonl: Path,
    *,
    correction_only: bool,
    resolve_resources: bool = True,
    trajectory_representation: str | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    found = False
    for offset, rec in iter_record_offsets(jsonl, resolve_resources=resolve_resources):
        if rec.get("schema") != "enactive_dagger_v1":
            continue
        if rec.get("teacher_action_chunk") is None:
            continue
        if not has_positive_loss(rec):
            continue
        if correction_only and not is_correction_record(rec):
            continue
        if rec.get("label_source") == EVTBENCH_REPLAY_TEACHER_LABEL_MODE:
            contract = rec.get("teacher_action_contract")
            if not isinstance(contract, dict):
                raise ValueError("EVTBench replay requires teacher_action_contract with physical units")
            for key, expected in {
                "translation_unit": "m",
                "yaw_unit": "deg",
                "trajectory_representation": "step_delta",
                "action_horizon": 16,
                "valid_action_dim": 4,
            }.items():
                if contract.get(key) != expected:
                    raise ValueError(f"EVTBench teacher_action_contract.{key} must be {expected!r}")
            control = contract.get("nominal_control")
            if not isinstance(control, dict):
                raise ValueError("EVTBench teacher_action_contract requires nominal_control")
            for key, expected in EVTBENCH_STT_NATIVE_CONTROL.items():
                if control.get(key) != expected:
                    raise ValueError(f"EVTBench nominal_control.{key} must be {expected}")
            chunk = np.asarray(rec["teacher_action_chunk"], dtype=np.float64)
            if chunk.shape != (16, 4) or not np.all(np.isfinite(chunk)):
                raise ValueError("STT replay target must be finite with shape [16,4]")
            if (
                rec.get("action_horizon") != 16
                or rec.get("valid_action_dim") != 4
                or rec.get("trajectory_representation") != "step_delta"
            ):
                raise ValueError("STT replay record must declare H16, 4D step_delta")
        representation = normalize_navigation_action_representation(rec.get("trajectory_representation", STEP_DELTA))
        contract = rec.get("teacher_action_contract", {})
        if not isinstance(contract, dict):
            raise ValueError("DAgger teacher_action_contract must be a mapping")
        teacher_representation = contract.get("trajectory_representation")
        if representation == CHUNK_ANCHOR and teacher_representation is None:
            raise ValueError("Unverified legacy DAgger chunk_anchor teacher labels: recollect or explicitly migrate the replay")
        if teacher_representation is not None and teacher_representation != representation:
            raise ValueError("DAgger teacher_action_contract.trajectory_representation differs from the record")
        if trajectory_representation is not None and representation != trajectory_representation:
            raise ValueError(f"DAgger replay trajectory_representation={representation!r} differs from Data {trajectory_representation!r}")
        found = True
        yield offset, rec
    if not found:
        raise ValueError(f"No usable DAgger records found in {jsonl}")


def iter_dagger_records(
    path: str | Path, *, correction_only: bool = False, resolve_resources: bool = True,
    trajectory_representation: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream usable canonical records for statistics without retaining a list."""
    jsonl = resolve_dagger_jsonl(path).absolute()
    for _, record in _iter_usable_record_offsets(
        jsonl, correction_only=correction_only, resolve_resources=resolve_resources,
        trajectory_representation=trajectory_representation,
    ):
        yield record


class DaggerRecordIndex:
    """Random access to a fixed replay file; retain only usable byte offsets.

    Filtering and validation run once in source order. Sampling operates on
    these logical positions, so fractions, seeds and rank/worker splits retain
    their existing meaning. No open file or record dict is stored or pickled.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        correction_only: bool = False,
        validate: Callable[[int, dict[str, Any]], None] | None = None,
        resolve_resources: bool = True,
        validation_contract: dict[str, Any] | None = None,
        trajectory_representation: str | None = None,
    ):
        self.path = resolve_dagger_jsonl(path).absolute()
        self.correction_only = correction_only
        self.sha256: str | None = None

        def build() -> array:
            offsets = array("Q")
            for offset, record in _iter_usable_record_offsets(
                self.path,
                correction_only=correction_only,
                resolve_resources=resolve_resources,
                trajectory_representation=trajectory_representation,
            ):
                if validate is not None:
                    validate(len(offsets), record)
                offsets.append(offset)
            return offsets

        # Arbitrary validation callbacks are never cached implicitly.
        if validation_contract is None:
            self.offsets = build()
        else:
            self.offsets, self.sha256 = cached_offsets(
                self.path,
                {
                    "validation": validation_contract,
                    "correction_only": correction_only,
                    "resolve_resources": resolve_resources,
                    "trajectory_representation": trajectory_representation,
                },
                build,
            )

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return read_record_at(self.path, self.offsets[index])


class DaggerVLADataset(Dataset):
    """Adapt DAgger closed-loop records to the standard Enactive VLA feature schema."""

    def __init__(
        self,
        path: str | Path,
        *,
        action_stats: dict[str, Any],
        state_stats: dict[str, Any],
        action_horizon: int = 16,
        valid_action_dim: int = 4,
        understander_memory_size: int = 10,
        correction_only: bool = False,
        understander_image_size: tuple[int, int] = (480, 270),
        navigation_task: str | None = None,
        normalization_task: str | None = None,
        trajectory_representation: str = STEP_DELTA,
    ):
        representation = normalize_navigation_action_representation(trajectory_representation)
        if navigation_task is not None and representation != STEP_DELTA:
            raise ValueError("Task-normalized DAgger replay requires step_delta")
        self.navigation_task = navigation_task
        self.normalization_task = normalization_task or navigation_task
        self.action_horizon = int(action_horizon)
        self.valid_action_dim = int(valid_action_dim)
        self.understander_memory_size = int(understander_memory_size)
        self.understander_image_size = (int(understander_image_size[0]), int(understander_image_size[1]))
        self.action_q01 = torch.as_tensor(action_stats["q01"], dtype=torch.float32)[: self.valid_action_dim]
        self.action_q99 = torch.as_tensor(action_stats["q99"], dtype=torch.float32)[: self.valid_action_dim]
        self.state_min = torch.as_tensor(state_stats["min"], dtype=torch.float32)[:4]
        self.state_max = torch.as_tensor(state_stats["max"], dtype=torch.float32)[:4]
        self.records = DaggerRecordIndex(
            path,
            correction_only=correction_only,
            validate=self._validate_record,
            resolve_resources=False,
            trajectory_representation=representation,
            validation_contract={
                "version": "dagger_vla_v3",
                "action_horizon": self.action_horizon,
                "valid_action_dim": self.valid_action_dim,
                "understander_memory_size": self.understander_memory_size,
            },
        )

    def _validate_record(self, record_index: int, record: dict[str, Any]) -> None:
        # Retain path-type validation, without constructing absolute paths that
        # will be discarded with this record. __getitem__ resolves them normally.
        def resource_string(value: str) -> str:
            if not isinstance(value, str):
                raise TypeError(f"DAgger resource path must be a string, got {type(value).__name__}")
            return value

        map_resource_paths(record, resource_string)
        if record.get("label_source") == EVTBENCH_REPLAY_TEACHER_LABEL_MODE and (
            self.action_horizon != 16 or self.valid_action_dim != 4
        ):
            raise ValueError("STT spatial replay training requires H16 and 4D actions")
        try:
            self._understander_history(record)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "DAgger replay record is missing the aligned understander pose "
                f"contract at record {record_index}: {exc}. Legacy records that "
                "lack understander_states_xyzyaw cannot be used for strict replay."
            ) from exc

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index % len(self.records)]
        understander = self._load_understander_images(rec)
        current_view_paths = rec.get("current_view_image_paths")
        current_views = None
        if current_view_paths:
            current_views = DecodedImageSequence(
                tuple(self._load_image(current_view_paths[name]) for name in NAVIGATION_RGB_VIEWS),
                self.understander_image_size[::-1],
                "bilinear",
            )
        state = self._normalize_state(torch.as_tensor(rec["state_xyzyaw"], dtype=torch.float32)[:4])
        state_64 = torch.zeros(1, 1, 64, dtype=torch.float32)
        state_64[0, 0, :4] = state

        action_raw = torch.as_tensor(rec["teacher_action_chunk"], dtype=torch.float32)
        action_raw = self._fit_horizon(action_raw[:, : self.valid_action_dim], self.action_horizon)
        action_norm = self._normalize_action(action_raw)
        action = torch.zeros(1, self.action_horizon, 32, dtype=torch.float32)
        action[:, :, : self.valid_action_dim] = action_norm.unsqueeze(0)
        action_mask = torch.zeros_like(action)
        action_mask[:, :, : self.valid_action_dim] = 1.0
        intervene_flags, loss_weights = self._loss_weights(rec)
        action_mask[:, :, : self.valid_action_dim] *= loss_weights.view(1, self.action_horizon, 1)

        past = torch.as_tensor(rec.get("past_actions_interp") or rec.get("past_actions_key") or [], dtype=torch.float32)
        if past.numel() == 0:
            past = torch.zeros(self.action_horizon, 4, dtype=torch.float32)
        past = self._fit_horizon(past[:, :4], self.action_horizon)

        action_input = BatchFeature(
            {
                "state": state_64,
                "action": action,
                "action_mask": action_mask,
                "embodiment_id": torch.tensor([EMBODIMENT_TAG_MAPPING[EmbodimentTag.DRONE.value]], dtype=torch.long),
                "past_actions": past.unsqueeze(0),
                "intervene_flags": intervene_flags.view(1, self.action_horizon),
                "dagger_loss_weights": loss_weights.view(1, self.action_horizon),
            }
        )

        if self.navigation_task is not None:
            action_input["navigation_task"] = [self.navigation_task]
            action_input["normalization_task"] = [self.normalization_task]

        vm_pose, vm_gaps = self._understander_motion(rec)

        sample = {
            "instruction": rec.get("instruction", ""),
            "cot": "",
            "cot_summary": rec.get("summary_active_after_step", "") or "",
            "cot_summary_context": rec.get("summary_used", "") or "",
            "understander_images": understander,
            "action_input": action_input,
            "world_state_m": BatchFeature(
                {
                    "generator_state": torch.zeros(4, dtype=torch.float32),
                    "understander_state": torch.zeros(4, dtype=torch.float32),
                }
            ),
            "visual_memory_pose_delta": vm_pose,
            "visual_memory_frame_gaps": vm_gaps,
            "understander_goal": torch.as_tensor(rec.get("state_xyzyaw", [0, 0, 0, 0])[:4], dtype=torch.float32),
            "dagger_failure_type": rec.get("failure_type", ""),
            "dagger_label_source": rec.get("label_source", ""),
        }
        if current_views is not None:
            sample["understander_current_view_images"] = current_views
        return sample

    def _understander_motion(
        self,
        rec: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        states, indices = self._understander_history(rec)
        pose_delta = compute_understander_pose_delta_local(states)
        frame_gaps = indices.astype(np.int64) - int(indices[-1])
        return (
            torch.from_numpy(pose_delta).unsqueeze(0),
            torch.from_numpy(frame_gaps).long().unsqueeze(0),
        )

    def _understander_history(
        self,
        rec: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        image_paths = list(rec.get("understander_image_paths") or [])
        indices = np.asarray(rec.get("understander_indices"), dtype=np.int64).reshape(-1)
        states = np.asarray(
            rec.get("understander_states_xyzyaw"),
            dtype=np.float32,
        )
        if states.ndim != 2 or states.shape[1] < 4:
            raise ValueError(f"understander_states_xyzyaw must have shape [N, 4], got {states.shape}")
        lengths = {len(image_paths), int(indices.shape[0]), int(states.shape[0])}
        if len(lengths) != 1 or not image_paths:
            raise ValueError(
                "understander images, indices, and poses must be non-empty and aligned: "
                f"images={len(image_paths)} indices={indices.shape[0]} "
                f"poses={states.shape[0]}"
            )
        states = states[:, :4]
        if not np.all(np.isfinite(states)):
            raise ValueError("understander_states_xyzyaw must contain finite values")

        states = states[-self.understander_memory_size :]
        indices = indices[-self.understander_memory_size :]
        pad = self.understander_memory_size - int(states.shape[0])
        if pad > 0:
            states = np.concatenate(
                [np.repeat(states[:1], pad, axis=0), states],
                axis=0,
            )
            indices = np.concatenate(
                [np.repeat(indices[:1], pad), indices],
                axis=0,
            )

        return states, indices

    def _load_understander_images(self, rec: dict[str, Any]) -> DecodedImageSequence:
        paths = list(rec.get("understander_image_paths") or [])
        if not paths and rec.get("image_path"):
            paths = [rec["image_path"]]
        frames = [self._load_image(p) for p in paths[-self.understander_memory_size :]]
        if not frames:
            width, height = self.understander_image_size
            frames = [torch.zeros(3, height, width, dtype=torch.uint8)]
        while len(frames) < self.understander_memory_size:
            frames.insert(0, frames[0].clone())
        return DecodedImageSequence(
            tuple(frames[-self.understander_memory_size :]),
            self.understander_image_size[::-1],
            "bilinear",
        )

    @staticmethod
    def _load_image(path: str | Path) -> torch.Tensor:
        with Image.open(path) as image:
            array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1)

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        if self.navigation_task is not None:
            return normalize_state(state, self.state_min, self.state_max)
        diff = (self.state_max - self.state_min).clamp(min=1e-6)
        return ((state - self.state_min) / diff * 2.0 - 1.0).clamp(-1.0, 1.0)

    def _normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        diff = (self.action_q99 - self.action_q01).clamp(min=1e-6)
        return ((action - self.action_q01) / diff * 2.0 - 1.0).clamp(-1.0, 1.0)

    @staticmethod
    def _fit_horizon(x: torch.Tensor, horizon: int) -> torch.Tensor:
        if x.ndim != 2:
            x = x.reshape(-1, x.shape[-1])
        if x.shape[0] == horizon:
            return x
        if x.shape[0] > horizon:
            return x[:horizon]
        pad = x[-1:].repeat(horizon - x.shape[0], 1) if x.shape[0] else torch.zeros(horizon, x.shape[-1])
        return torch.cat([x, pad], dim=0)

    def _loss_weights(self, rec: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        flags = torch.as_tensor(rec["intervene_flags"], dtype=torch.bool).flatten()
        flags = self._fit_vector(flags, self.action_horizon, fill_value=False).to(torch.bool)
        weights = torch.as_tensor(rec["loss_weights"], dtype=torch.float32).flatten()
        weights = self._fit_vector(weights, self.action_horizon, fill_value=0.0)
        return flags, weights.clamp(min=0.0)

    @staticmethod
    def _fit_vector(x: torch.Tensor, horizon: int, *, fill_value: bool | float) -> torch.Tensor:
        if x.shape[0] == horizon:
            return x
        if x.shape[0] > horizon:
            return x[:horizon]
        pad = torch.full((horizon - x.shape[0],), fill_value, dtype=x.dtype)
        return torch.cat([x, pad], dim=0)


__all__ = [
    "DaggerVLADataset",
    "load_dagger_normalization_stats",
    "DaggerRecordIndex",
    "iter_dagger_records",
]
