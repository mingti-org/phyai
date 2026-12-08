from enactive.data.trajectory.map.data_configs.navigation_transforms import build_navigation_transforms
from typing import Dict

import numpy as np

from enactive.data.trajectory.map.dataset import ModalityConfig
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform, InvertibleModalityTransform
from enactive.data.trajectory.map.transform.state_action import (
    StateActionTransform,
)
from enactive.data.trajectory.map.transform.language import VLN_N1_InstructionTransform
import torch
from pydantic import Field
from enactive.data.common.understander_multiview import (
    available_multiview_load_keys,
    normalize_understander_multiview_config,
)
from enactive.data.trajectory.map.transform.canonical_action import RelativeToAbsoluteActionTransform

from enactive.data.trajectory.map.data_configs.base_data_config import DataConfig
from enactive.data.trajectory.map.transform.sampling import (
    EnactiveSelectImages,
    PointGoalIndices,
    SelectActions,
)


class SeparateHistActionsTransform(InvertibleModalityTransform):
    """Extract history actions for history tokens and strip them from action data.

    N1 actions are already at target granularity (32 steps), so no interpolation
    is needed — the hist segment is extracted raw.
    """
    hist_action_horizon: int = Field(0, description="Number of hist action steps to extract (0=disabled).")

    def apply(self, data: dict, **kwargs) -> dict:
        if self.hist_action_horizon <= 0:
            return data
        for key in self.apply_to:
            if key not in data:
                continue
            arr = data[key]
            is_numpy = isinstance(arr, np.ndarray)
            if is_numpy:
                arr = torch.as_tensor(arr)
            # Extract hist from delta_pose only
            if "delta_pose" in key and "past_actions_raw" not in data:
                hist = arr[:self.hist_action_horizon, :4]
                data["past_actions_raw"] = hist.clone().float()
            # Strip history actions from all action keys.
            stripped = arr[self.hist_action_horizon:]
            data[key] = stripped.numpy() if is_numpy else stripped
        return data

    def unapply(self, data, **kwargs):
        return data


class _N1SelectActions(SelectActions):
    def get_max_delta(self) -> int:
        return 1


class EnactiveN1DataConfig(DataConfig):
    action_horizon: int = 32
    @property
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        memory_size = self.metadata.get("memory_size", 14)
        memory_step = self.metadata.get("memory_step", 2)
        understander_goal_step = self.metadata.get("understander_goal_step", 35)
        understander_memory_size = self.metadata.get("understander_memory_size", 2)
        generator_memory_size = self.metadata.get("generator_memory_size", 8)
        understander_sampling = self.metadata.get("understander_sampling") or {"mode": "frame_ebbinghaus"}
        mv_cfg = normalize_understander_multiview_config(self.metadata.get("understander_multiview"))
        available_video_keys = self.metadata.get("understander_multiview_available_video_keys")
        video_keys = available_multiview_load_keys(
            mv_cfg,
            available_video_keys=set(available_video_keys) if available_video_keys else None,
        )

        generator_vision_end_idx = memory_size

        return {
            "video": ModalityConfig(
                delta_indices=EnactiveSelectImages(
                    generator_vision_end_idx=generator_vision_end_idx,
                    memory_size=memory_size,
                    understander_memory_size=understander_memory_size,
                    generator_memory_size=generator_memory_size,
                    memory_step=memory_step,
                    understander_sampling=understander_sampling,
                ),
                modality_keys=video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=PointGoalIndices(
                    state_indices=[0],
                    memory_size=memory_size,
                    understander_goal_step=understander_goal_step,
                ),
                modality_keys=["state.drone"],
            ),
            "action": ModalityConfig(
                delta_indices=_N1SelectActions(
                    key_action_horizon=self.action_horizon,
                    memory_size=memory_size,
                    hist_action_horizon=self.action_horizon,
                ),
                modality_keys=["action.delta_pose", "action.farthest_point"],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=[
                    "annotation.human.action.task_description",
                    "extra.cot",
                    "extra.cot2",
                    "extra.cot_summary",
                ],
                optional_keys=["extra.cot", "extra.cot2", "extra.cot_summary"],
            ),
        }

    @property
    def transforms(self) -> ComposedModalityTransform:
        modalities = self.modality_configs
        action_key = "action.abs_pose" if str(self.metadata.get("trajectory_representation", "step_delta")).strip().lower() == "chunk_anchor" else "action.delta_pose"
        return build_navigation_transforms(
            modalities, self.metadata, action_horizon=self.action_horizon, action_key=action_key,
            pre_crop_size=None,
            instruction_transforms=[VLN_N1_InstructionTransform(apply_to=["annotation.human.action.task_description"])],
            action_transforms=[
                SeparateHistActionsTransform(apply_to=modalities["action"].modality_keys, hist_action_horizon=self.action_horizon),
                RelativeToAbsoluteActionTransform(apply_to=modalities["action"].modality_keys, preserve_anchor=True),
            ],
            action_normalizer=StateActionTransform(apply_to=[action_key], normalization_modes={action_key: "q99"}),
        )
