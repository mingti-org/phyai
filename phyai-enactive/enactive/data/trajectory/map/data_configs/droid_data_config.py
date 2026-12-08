# -*- coding: utf-8 -*-
"""DROID DataConfig for generator training through the unified Enactive pipeline.

Generator training reuses the **standard** ``LeRobotSingleDataset``. DROID-specific
sampling and normalization stay here;
the final training sample is the shared Enactive shape:
``understander_images``, ``generator_images``, ``action_input``,
``world_state_m`` and ``instruction``.

- **3-stride frame sampling** → ``ModalityConfig.delta_indices``
  (video ``[0,3,6,9,12,15,18,21,24]`` = reference per_step_offsets + tail).
- **relative joint_position action** → local chunk-anchor subtraction before
  q99 normalization.
- **language consistency** → automatic: a single LeRobot trajectory is one
  DROID task, and the sampled frames stay within it.
- **prompt template + UMT5 tokenize + video-grid composition** are model-boundary
  concerns and happen inside ``GeneratorModel`` from the unified batch.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from pydantic import Field

from enactive.data.trajectory.map.data_configs.base_data_config import DataConfig
from enactive.data.trajectory.map.dataset import ModalityConfig
from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform, InvertibleModalityTransform
from enactive.data.trajectory.map.transform.video import (
    VideoToTensor,
    VideoCrop,
    VideoResize,
    VideoColorJitter,
    VideoToNumpy,
)
from enactive.data.trajectory.map.transform.state_action import (
    StateActionToTensor,
    StateActionTransform,
)
from enactive.data.trajectory.map.transform.concat import ConcatTransform
from enactive.data.trajectory.map.transform import PrepareEnactiveTransform


DROID_VIDEO_KEYS = [
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
]
DROID_STATE_KEYS = ["state.joint_position", "state.gripper_position"]
DROID_ACTION_KEYS = ["action.joint_position", "action.gripper_position"]

# Reference per-step offsets (3-stride, 8 frames) + tail (+3) → 9 frames for a
# single chunk. VAE 4× temporal downsample → 3 latent frames, satisfying the
# WAN generator invariant action_horizon/(latent_T-1) == num_action_per_block/num_frame_per_block.
DROID_VIDEO_DELTA_INDICES = [0, 3, 6, 9, 12, 15, 18, 21, 24]
DROID_INSTRUCTION_KEYS = [
    "annotation.language.language_instruction",
    "annotation.language.language_instruction_2",
    "annotation.language.language_instruction_3",
]


class RelativeJointActionTransform(InvertibleModalityTransform):
    """Make DROID joint actions chunk-relative before q99 normalization."""

    apply_to: list[str] = Field(default_factory=list)
    chunk_size: int = 24

    def set_metadata(self, dataset_metadata) -> None:
        self._dataset_metadata = dataset_metadata

    def apply(self, data: dict, **_kwargs) -> dict:
        for action_key in self.apply_to:
            if action_key not in data:
                continue
            state_key = action_key.replace("action.", "state.")
            if state_key not in data:
                continue
            action = data[action_key]
            state = data[state_key]
            action_np = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
            state_np = state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)
            if action_np.ndim == 1:
                action_np = action_np[None]
            if state_np.ndim == 1:
                state_np = state_np[None]
            rel = action_np.astype(np.float32).copy()
            n_chunks = max(1, action_np.shape[0] // int(self.chunk_size))
            for idx in range(n_chunks):
                start = idx * int(self.chunk_size)
                end = start + int(self.chunk_size)
                anchor = state_np[min(idx, state_np.shape[0] - 1)]
                rel[start:end] = action_np[start:end] - anchor
            if hasattr(action, "detach"):
                data[action_key] = torch.from_numpy(rel).to(action.device, dtype=action.dtype)
            else:
                data[action_key] = rel
        return data

    def unapply(self, data: dict, **_kwargs) -> dict:
        return data


class DROIDStateContextTransform(InvertibleModalityTransform):
    """Expose state context keys expected by ``PrepareEnactiveTransform``."""

    apply_to: list[str] = Field(default_factory=list)

    def apply(self, data: dict, **_kwargs) -> dict:
        state = data.get("state")
        if state is None:
            return data
        state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state)
        if state_t.ndim == 1:
            state_t = state_t.unsqueeze(0)
        data["generator_state"] = state_t[0]
        data["understander_state"] = state_t[0]
        return data

    def unapply(self, data: dict, **_kwargs) -> dict:
        data.pop("generator_state", None)
        data.pop("understander_state", None)
        return data


class DROIDDataConfig(DataConfig):
    """DROID DataConfig using shared Enactive batch fields."""

    action_horizon: int = 24
    state_horizon: int = 1
    target_h: int = 176
    target_w: int = 320
    embodiment_tag: EmbodimentTag = EmbodimentTag.OXE_DROID

    def set_metadata(self, metadata: Dict) -> None:
        super().set_metadata(metadata)
        raw_tag = metadata.get("embodiment_tag", EmbodimentTag.OXE_DROID.value)
        self.embodiment_tag = raw_tag if isinstance(raw_tag, EmbodimentTag) else EmbodimentTag(str(raw_tag))

    @property
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=list(DROID_VIDEO_DELTA_INDICES),
                modality_keys=DROID_VIDEO_KEYS,
            ),
            "state": ModalityConfig(delta_indices=[0], modality_keys=DROID_STATE_KEYS),
            "action": ModalityConfig(
                delta_indices=list(range(self.action_horizon + 1)),
                modality_keys=DROID_ACTION_KEYS,
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=DROID_INSTRUCTION_KEYS,
            ),
        }

    @property
    def transforms(self) -> ComposedModalityTransform:
        relative_action_keys = self.metadata.get("relative_action_keys", ["action.joint_position"])
        generator_memory_size = int(self.metadata.get("generator_memory_size", len(DROID_VIDEO_DELTA_INDICES)))

        return ComposedModalityTransform(
            transforms=[
                VideoToTensor(apply_to=DROID_VIDEO_KEYS),
                VideoCrop(apply_to=DROID_VIDEO_KEYS, scale=0.95, mode="random"),
                VideoResize(
                    apply_to=DROID_VIDEO_KEYS,
                    height=self.target_h,
                    width=self.target_w,
                    interpolation="linear",
                ),
                VideoColorJitter(
                    apply_to=DROID_VIDEO_KEYS,
                    brightness=0.3,
                    contrast=0.4,
                    saturation=0.5,
                    hue=0.08,
                ),
                VideoToNumpy(apply_to=DROID_VIDEO_KEYS),
                StateActionToTensor(apply_to=DROID_STATE_KEYS),
                StateActionToTensor(apply_to=DROID_ACTION_KEYS),
                # Relative joint_position BEFORE q99 normalization (reference order:
                # _convert_to_relative_action runs on raw action, then transform stats).
                RelativeJointActionTransform(
                    apply_to=relative_action_keys,
                    chunk_size=self.action_horizon,
                ),
                StateActionTransform(
                    apply_to=DROID_STATE_KEYS,
                    normalization_modes={k: "q99" for k in DROID_STATE_KEYS},
                ),
                StateActionTransform(
                    apply_to=DROID_ACTION_KEYS,
                    normalization_modes={k: "q99" for k in DROID_ACTION_KEYS},
                ),
                ConcatTransform(
                    video_concat_order=DROID_VIDEO_KEYS,
                    state_concat_order=DROID_STATE_KEYS,
                    action_concat_order=DROID_ACTION_KEYS,
                ),
                DROIDStateContextTransform(),
                PrepareEnactiveTransform(
                    max_state_dim=64,
                    max_action_dim=32,
                    action_horizon=self.action_horizon,
                    generator_memory_size=generator_memory_size,
                    memory_size=generator_memory_size,
                    understander_memory_size=1,
                    instruction_keys=DROID_INSTRUCTION_KEYS,
                    embodiment_tag=self.embodiment_tag,
                    extract_understander_goal_from_action_tail=False,
                ),
            ],
        )
