from typing import Dict, List

import numpy as np

from enactive.data.trajectory.map.dataset import ModalityConfig, Delta
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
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
from enactive.data.trajectory.map.transform.preprocess import (
    AddPointGoalTransform,
    AddImageGoalTransform,
    ImageToNumpyTransform,
    SelectIndicesTransform,
    PrepareEnactiveDiTTransform,
)

from enactive.data.trajectory.map.data_configs.base_data_config import DataConfig
from enactive.data.trajectory.map.transform.canonical_action import RelativeToAbsoluteActionTransform


class EnactiveDiTSelectImages(Delta):
    def __init__(self, view_indices: List[int], goal_step: int, bias: int = 5, num_goal_images: int = 4):
        self.view_indices = view_indices
        self.goal_step = goal_step
        self.bias = bias
        self.num_goal_images = num_goal_images
        assert num_goal_images >= 2, "num_goal_images should be at least 2"

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        goal_index = base_index + self.goal_step
        offset = np.random.randint(-self.bias, self.bias + 1)
        selected_goal_index = goal_index + offset
        selected_goal_index = np.clip(selected_goal_index, base_index + self.num_goal_images - 1, max_length - 1)
        goal_images_indices = np.linspace(base_index, selected_goal_index, self.num_goal_images, dtype=int)
        view_indices = np.array([idx + base_index for idx in self.view_indices])
        indices = np.concatenate([view_indices, goal_images_indices])
        return indices

    def get_max_delta(self) -> int:
        return self.goal_step + self.bias


class RandomPointGoalDelta(Delta):
    def __init__(self, state_indices: List[int], goal_step: int, bias: int = 5):
        self.state_indices = state_indices
        self.goal_step = goal_step
        self.bias = bias

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        goal_index = base_index + self.goal_step
        offset = np.random.randint(-self.bias, self.bias + 1)
        selected_goal_index = goal_index + offset
        selected_goal_index = np.clip(selected_goal_index, base_index, max_length - 1)
        state_indices = [idx + base_index for idx in self.state_indices]
        indices = np.array(state_indices + [selected_goal_index])
        return indices

    def get_max_delta(self) -> int:
        return self.goal_step + self.bias


class EnactiveDiTN1DataConfig(DataConfig):
    action_horizon: int = 32
    num_goal_images: int = 4
    @property
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        memory_size = self.metadata.get("memory_size", 8)
        memory_step = self.metadata.get("memory_step", 4)
        goal_step = self.metadata.get("goal_step", 38)
        goal_random_bias = self.metadata.get("goal_random_bias", 5)
        
        return {
            "video": ModalityConfig(
                delta_indices= EnactiveDiTSelectImages(view_indices=list(range(-(memory_size - 1) * memory_step, memory_step, memory_step)), goal_step=goal_step, bias=goal_random_bias, num_goal_images=self.num_goal_images),
                modality_keys=["video.ego_view"],
            ),
            "state": ModalityConfig(
                delta_indices=RandomPointGoalDelta(state_indices=[0], goal_step=goal_step, bias=goal_random_bias),
                modality_keys=["state.drone"],
            ),
            "action": ModalityConfig(
                delta_indices=list(range(self.action_horizon)),
                modality_keys=["action.delta_pose"],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.action.task_description"],
            ),
        }

    @property
    def transforms(self) -> ComposedModalityTransform:
        modality_configs = self.modality_configs
        memory_size = self.metadata.get("memory_size", 8)
        image_size = self.metadata.get("image_size", 224)
        use_absolute_trajectory = bool(self.metadata.get("use_absolute_trajectory", False))
        action_model_key = "action.abs_pose" if use_absolute_trajectory else "action.delta_pose"
        
        transforms_list = [
            # instruction transforms
            # We don't need instruction when training EnactiveDiT model
            # VLN_N1_InstructionTransform(
            #     apply_to=modality_configs["language"].modality_keys),
            
            # video transforms
            # this will convert uint8 image to float image (all divided by 255.0)
            VideoToTensor(apply_to=modality_configs["video"].modality_keys, backend="torchvision"),
            VideoCrop(apply_to=modality_configs["video"].modality_keys, scale=0.95, backend="torchvision"),
            VideoResize(apply_to=modality_configs["video"].modality_keys, height=image_size, width=image_size, interpolation="linear", backend="torchvision"),
            VideoColorJitter(apply_to=modality_configs["video"].modality_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08, backend="torchvision"),
            # add image goal
            AddImageGoalTransform(apply_to=modality_configs["video"].modality_keys, num_goal_images=self.num_goal_images),
            # remove goal image from images sequence
            SelectIndicesTransform(apply_to=modality_configs["video"].modality_keys, indices=list(range(memory_size))),
            # convert float image back to uint8 image (all multiplied by 255.0 and casted to uint8)
            ImageToNumpyTransform(apply_to=["image_goal"]),
            VideoToNumpy(apply_to=modality_configs["video"].modality_keys),

            # state transforms
            StateActionToTensor(apply_to=modality_configs["state"].modality_keys),
            # add point goal
            AddPointGoalTransform(apply_to=modality_configs["state"].modality_keys),
            # remove goal state from states sequence
            SelectIndicesTransform(apply_to=modality_configs["state"].modality_keys, indices=[0]),
            StateActionTransform(apply_to=modality_configs["state"].modality_keys, normalization_modes={
                k: "min_max" for k in modality_configs["state"].modality_keys
            }),

            # action transforms
            StateActionToTensor(apply_to=[action_model_key]),
            RelativeToAbsoluteActionTransform(apply_to=modality_configs["action"].modality_keys),
            StateActionTransform(apply_to=[action_model_key], normalization_modes={
                action_model_key: "q99"
            }),

            # ConcatTransform
            ConcatTransform(
                video_concat_order=modality_configs["video"].modality_keys,
                state_concat_order=modality_configs["state"].modality_keys,
                action_concat_order=[action_model_key],
            ),
            PrepareEnactiveDiTTransform(
                max_state_dim=64,
                max_action_dim=32,
                action_horizon=self.action_horizon,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms_list)
