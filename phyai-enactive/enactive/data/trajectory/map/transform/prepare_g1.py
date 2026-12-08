# -*- coding: utf-8 -*-
"""Prepare Unitree G1 LeRobot samples for Enactive generator training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import Field, PrivateAttr
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor

from enactive.data.trajectory.map.embodiment_tags import EMBODIMENT_TAG_MAPPING, EmbodimentTag
from enactive.data.trajectory.map.schema import DatasetMetadata
from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform


G1_STATE_ORDER = [
    "left_leg",
    "right_leg",
    "waist",
    "left_arm",
    "left_hand",
    "right_arm",
    "right_hand",
]

G1_ACTION_ORDER = [
    "left_arm",
    "right_arm",
    "left_hand",
    "right_hand",
    "waist",
    "base_height_command",
    "navigate_command",
]


class PrepareEnactiveG1Transform(InvertibleModalityTransform):
    """Build the GR00T/WBC 35D G1 action contract from raw LeRobot fields.

    Output action order:
    left_arm rel, right_arm rel, left_hand abs, right_hand abs, waist abs,
    base_height_command abs, navigate_command abs.
    """

    apply_to: list[str] = Field(default_factory=list, description="Unused.")
    max_state_dim: int = Field(64, description="Maximum padded state dimension.")
    max_action_dim: int = Field(35, description="Maximum padded action dimension.")
    action_horizon: int = Field(30, description="Future action chunk length.")
    generator_memory_size: int = Field(8, description="Generator image count.")
    embodiment_tag_mapping: dict[str, int] = Field(default=EMBODIMENT_TAG_MAPPING)
    embodiment_tag: EmbodimentTag | None = Field(EmbodimentTag.UNITREE_G1)

    _dataset_statistics: Any = PrivateAttr(default=None)
    _relative_stats: dict[str, dict[str, torch.Tensor]] = PrivateAttr(default_factory=dict)

    def prepare_dataset(self, dataset) -> None:
        rel_stats_path = Path(dataset.dataset_path) / "meta" / "relative_stats.json"
        if not rel_stats_path.exists():
            raise FileNotFoundError(f"G1 training requires per-step arm relative stats: {rel_stats_path}")
        with open(rel_stats_path, "r", encoding="utf-8") as f:
            raw_stats = json.load(f)
        self._relative_stats = {
            key: {stat: torch.as_tensor(value, dtype=torch.float32) for stat, value in stats.items()}
            for key, stats in raw_stats.items()
        }

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        super().set_metadata(dataset_metadata)
        self.embodiment_tag = dataset_metadata.embodiment_tag
        self._dataset_statistics = dataset_metadata.statistics
        return self

    def get_embodiment_tag(self) -> int:
        assert self.embodiment_tag is not None, "Embodiment tag not set."
        return self.embodiment_tag_mapping[self.embodiment_tag.value]

    @staticmethod
    def _as_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.float()
        return torch.as_tensor(value, dtype=torch.float32)

    @staticmethod
    def _min_max_normalize(x: torch.Tensor, min_v: torch.Tensor, max_v: torch.Tensor) -> torch.Tensor:
        min_v = min_v.to(device=x.device, dtype=x.dtype)
        max_v = max_v.to(device=x.device, dtype=x.dtype)
        if min_v.ndim == 2 and x.ndim >= 2 and min_v.shape[0] < x.shape[-2]:
            pad_rows = x.shape[-2] - min_v.shape[0]
            min_v = torch.cat([min_v, min_v[-1:].expand(pad_rows, -1)], dim=0)
            max_v = torch.cat([max_v, max_v[-1:].expand(pad_rows, -1)], dim=0)
        diff = max_v - min_v
        valid = diff.abs() > 1e-6
        safe_diff = torch.where(valid, diff, torch.ones_like(diff))
        normalized = (x - min_v) / safe_diff * 2.0 - 1.0
        normalized = torch.where(valid.expand_as(normalized), normalized, torch.zeros_like(normalized))
        return torch.clamp(normalized, -1.0, 1.0)

    def _stats_tensor(self, modality: str, key: str, stat_name: str) -> torch.Tensor:
        assert self._dataset_statistics is not None, "Dataset statistics are not set."
        stats_group = getattr(self._dataset_statistics, modality)
        stats = stats_group[key]
        return torch.as_tensor(getattr(stats, stat_name), dtype=torch.float32)

    def _normalize_key(self, x: torch.Tensor, modality: str, key: str) -> torch.Tensor:
        return self._min_max_normalize(
            x,
            self._stats_tensor(modality, key, "min"),
            self._stats_tensor(modality, key, "max"),
        )

    def _normalize_relative_arm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        if key not in self._relative_stats:
            raise KeyError(f"Missing {key!r} in relative_stats.json")
        stats = self._relative_stats[key]
        return self._min_max_normalize(x, stats["min"], stats["max"])

    def _get_instruction(self, data: dict) -> str:
        raw = data.get("annotation.human.task_description", "")
        if isinstance(raw, (list, tuple)):
            return str(raw[0]) if raw else ""
        return str(raw or "")

    def apply(self, data: dict, **kwargs) -> BatchFeature:
        video = DeferredImageTensor.from_value(data["video.ego_view"])
        if video.ndim == 5 and video.shape[1] == 1:
            video = video.squeeze(1)
        if video.shape[-1] == 3:
            video = video.permute(0, 3, 1, 2)
        images = video.unsqueeze(0).float()
        generator_images = images[:, -self.generator_memory_size :, ...]
        if "understander_images" in data:
            understander_video = DeferredImageTensor.from_value(data["understander_images"])
            if understander_video.shape[-1] == 3:
                understander_video = understander_video.permute(0, 3, 1, 2)
            understander_images = understander_video.unsqueeze(0).float()
        else:
            understander_images = images[:, : -self.generator_memory_size, ...]
            if understander_images.shape[1] == 0:
                understander_images = generator_images[:, :1, ...]

        state_parts = []
        for key in G1_STATE_ORDER:
            raw_state = self._as_tensor(data[f"state.{key}"])
            current_state = raw_state[0] if raw_state.ndim == 2 else raw_state
            state_parts.append(self._normalize_key(current_state, "state", key).reshape(-1))
        state = torch.cat(state_parts, dim=-1)
        state_dim = int(state.shape[-1])
        if state_dim > self.max_state_dim:
            raise ValueError(f"G1 state dim {state_dim} exceeds max_state_dim={self.max_state_dim}")
        state = F.pad(state, (0, self.max_state_dim - state_dim), "constant", 0.0)
        state = state.view(1, 1, self.max_state_dim).float()

        left_arm_current = self._as_tensor(data["state.left_arm"])[0].reshape(1, -1)
        right_arm_current = self._as_tensor(data["state.right_arm"])[0].reshape(1, -1)

        action_parts = []
        left_arm_rel = self._as_tensor(data["action.left_arm"])[: self.action_horizon] - left_arm_current
        right_arm_rel = self._as_tensor(data["action.right_arm"])[: self.action_horizon] - right_arm_current
        action_parts.append(self._normalize_relative_arm(left_arm_rel, "left_arm"))
        action_parts.append(self._normalize_relative_arm(right_arm_rel, "right_arm"))
        for key in ["left_hand", "right_hand", "waist", "base_height_command", "navigate_command"]:
            raw_action = self._as_tensor(data[f"action.{key}"])[: self.action_horizon]
            action_parts.append(self._normalize_key(raw_action, "action", key))
        action = torch.cat(action_parts, dim=-1)
        action_dim = int(action.shape[-1])
        if action.shape[0] != self.action_horizon:
            raise ValueError(f"G1 action horizon {action.shape[0]} != expected {self.action_horizon}")
        if action_dim > self.max_action_dim:
            raise ValueError(f"G1 action dim {action_dim} exceeds max_action_dim={self.max_action_dim}")
        if action_dim < self.max_action_dim:
            action = F.pad(action, (0, self.max_action_dim - action_dim), "constant", 0.0)
        action = action.unsqueeze(0).float()

        action_mask = torch.zeros_like(action)
        action_mask[..., :action_dim] = 1.0
        action_input = BatchFeature(
            {
                "state": state,
                "action": action,
                "action_mask": action_mask,
                "embodiment_id": torch.tensor([self.get_embodiment_tag()], dtype=torch.long),
            }
        )

        world_state_m = BatchFeature(
            {
                "generator_state": torch.cat(
                    [self._as_tensor(data[f"state.{k}"])[0].reshape(-1) for k in G1_STATE_ORDER]
                ).float(),
                "understander_state": torch.cat(
                    [self._as_tensor(data[f"state.{k}"])[0].reshape(-1) for k in G1_STATE_ORDER]
                ).float(),
            }
        )

        result = {
            "instruction": self._get_instruction(data),
            "cot": "",
            "cot_summary": "",
            "cot_summary_context": "",
            "generator_images": generator_images,
            "understander_images": understander_images,
            "action_input": action_input,
            "world_state_m": world_state_m,
        }
        if "understander_current_view_images" in data:
            current_views = DeferredImageTensor.from_value(data["understander_current_view_images"])
            if current_views.shape[-1] == 3:
                current_views = current_views.permute(0, 3, 1, 2)
            result["understander_current_view_images"] = current_views.unsqueeze(0).float()
        if "fps" in data:
            result["fps"] = data["fps"]
        return BatchFeature(result)

    def unapply(self, data, **kwargs):
        return data
