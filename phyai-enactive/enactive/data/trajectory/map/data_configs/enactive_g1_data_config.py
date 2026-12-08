# -*- coding: utf-8 -*-
"""Unitree G1 data config for Enactive GR00T/WBC action-chunk training."""
from __future__ import annotations

from typing import Dict

import numpy as np

from enactive.core.common.understander_sampling import sample_understander_indices

from enactive.data.trajectory.map.data_configs.base_data_config import DataConfig
from enactive.data.trajectory.map.dataset import Delta, ModalityConfig
from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.trajectory.map.transform.state_action import StateActionToTensor
from enactive.data.trajectory.map.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from enactive.data.trajectory.map.transform import (
    ExtractUnderstanderImagesTransform,
    NumpyResizeTransform,
    PrepareEnactiveG1Transform,
)
from enactive.data.common.understander_multiview import (
    available_multiview_load_keys,
    normalize_understander_multiview_config,
    understander_current_view_extract_kwargs,
)


class G1ImageDelta(Delta):
    def __init__(
        self,
        generator_memory_size: int = 8,
        understander_memory_size: int = 2,
        memory_step: int = 2,
        understander_sampling: dict | None = None,
    ):
        super().__init__()
        self.generator_memory_size = int(generator_memory_size)
        self.understander_memory_size = int(understander_memory_size)
        self.memory_step = int(memory_step)
        self.understander_sampling = understander_sampling

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        understander_indices = sample_understander_indices(
            current_index=base_index, max_length=max_length,
            num_frames=self.understander_memory_size, config=self.understander_sampling,
        )
        start = base_index - (self.generator_memory_size - 1) * self.memory_step
        generator_indices = np.arange(start, base_index + 1, self.memory_step, dtype=int)
        if len(generator_indices) > self.generator_memory_size:
            generator_indices = generator_indices[-self.generator_memory_size :]
        indices = np.concatenate([understander_indices, generator_indices])
        return np.clip(indices, 0, max_length - 1)

    def get_max_delta(self) -> int:
        return 0


class G1CurrentStateDelta(Delta):
    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        return np.array([np.clip(base_index, 0, max_length - 1)], dtype=int)

    def get_max_delta(self) -> int:
        return 0


class G1FutureActionDelta(Delta):
    def __init__(self, action_horizon: int = 30):
        super().__init__()
        self.action_horizon = int(action_horizon)

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        indices = np.arange(base_index, base_index + self.action_horizon, dtype=int)
        return np.clip(indices, 0, max_length - 1)

    def get_max_delta(self) -> int:
        return max(0, self.action_horizon - 1)


class EnactiveG1DataConfig(DataConfig):
    action_horizon: int = 30
    embodiment_tag = EmbodimentTag.UNITREE_G1

    @property
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        action_horizon = int(self.metadata.get("action_horizon", self.action_horizon))
        self.action_horizon = action_horizon
        generator_memory_size = int(self.metadata.get("generator_memory_size", self.metadata.get("memory_size", 8)))
        understander_memory_size = int(self.metadata.get("understander_memory_size", 2))
        memory_step = int(self.metadata.get("memory_step", 2))
        mv_cfg = normalize_understander_multiview_config(self.metadata.get("understander_multiview"))
        available_video_keys = self.metadata.get("understander_multiview_available_video_keys")
        video_keys = available_multiview_load_keys(
            mv_cfg,
            available_video_keys=set(available_video_keys) if available_video_keys else None,
        )

        state_keys = [
            "state.left_leg",
            "state.right_leg",
            "state.waist",
            "state.left_arm",
            "state.left_hand",
            "state.right_arm",
            "state.right_hand",
        ]
        action_keys = [
            "action.left_arm",
            "action.right_arm",
            "action.left_hand",
            "action.right_hand",
            "action.waist",
            "action.base_height_command",
            "action.navigate_command",
        ]

        return {
            "video": ModalityConfig(
                delta_indices=G1ImageDelta(
                    generator_memory_size=generator_memory_size,
                    understander_memory_size=understander_memory_size,
                    memory_step=memory_step,
                    understander_sampling=self.metadata["understander_sampling"],
                ),
                modality_keys=video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=G1CurrentStateDelta(),
                modality_keys=state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=G1FutureActionDelta(action_horizon=action_horizon),
                modality_keys=action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.task_description"],
            ),
        }

    @property
    def transforms(self) -> ComposedModalityTransform:
        modality_configs = self.modality_configs
        image_size = int(self.metadata.get("image_size", 224))
        generator_memory_size = int(self.metadata.get("generator_memory_size", self.metadata.get("memory_size", 8)))
        understander_image_height = int(self.metadata.get("understander_image_height", 270))
        understander_image_width = int(self.metadata.get("understander_image_width", 480))
        action_horizon = int(self.metadata.get("action_horizon", self.action_horizon))
        max_action_dim = int(self.metadata.get("max_action_dim", 35))
        max_state_dim = int(self.metadata.get("max_state_dim", 64))
        mv_cfg = normalize_understander_multiview_config(self.metadata.get("understander_multiview"))
        multiview_enabled = bool(mv_cfg.get("enabled", False))

        low_dim_keys = modality_configs["state"].modality_keys + modality_configs["action"].modality_keys
        transforms_list = [
            VideoToTensor(apply_to=modality_configs["video"].modality_keys, backend="torchvision"),
            VideoColorJitter(
                apply_to=modality_configs["video"].modality_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
                backend="torchvision",
            ),
            ExtractUnderstanderImagesTransform(
                apply_to=modality_configs["video"].modality_keys,
                generator_memory_size=generator_memory_size,
                **understander_current_view_extract_kwargs(mv_cfg),
            ),
            NumpyResizeTransform(
                apply_to=["understander_images", *(["understander_current_view_images"] if multiview_enabled else [])],
                height=understander_image_height,
                width=understander_image_width,
            ),
            VideoCrop(apply_to=modality_configs["video"].modality_keys, scale=0.95, backend="torchvision"),
            VideoResize(
                apply_to=modality_configs["video"].modality_keys,
                height=image_size,
                width=image_size,
                interpolation="linear",
                backend="torchvision",
            ),
            VideoToNumpy(apply_to=modality_configs["video"].modality_keys),
            StateActionToTensor(apply_to=low_dim_keys),
            PrepareEnactiveG1Transform(
                max_state_dim=max_state_dim,
                max_action_dim=max_action_dim,
                action_horizon=action_horizon,
                generator_memory_size=generator_memory_size,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms_list)
