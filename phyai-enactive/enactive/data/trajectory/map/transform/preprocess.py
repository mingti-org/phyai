import torch
import torch.nn.functional as F
import numpy as np
from pydantic import Field
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor

from enactive.data.trajectory.map.schema import DatasetMetadata
from enactive.data.trajectory.map.embodiment_tags import EMBODIMENT_TAG_MAPPING, EmbodimentTag
from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform

from enactive.core.geometry.coordinate import relative_pose_4d


class AddPointGoalTransform(InvertibleModalityTransform):
    """
    Transform to add point goal information to the state modality.
    """

    def apply(self, data: dict, **kwargs) -> dict:
        traj_key = self.apply_to[0]

        # current pose of the drone
        start_pose = data[traj_key][0, :].numpy()
        # point goal is the last pose in the trajectory
        point_goal_pose = data[traj_key][-1, :].numpy()

        # point_goal should be relative to start_pose
        point_goal = relative_pose_4d(start_pose, point_goal_pose, degree=True)
        point_goal = torch.from_numpy(point_goal).float()
        if self.training:
            data["point_goal"] = point_goal
        else:
            # in evaluation, we directly pass the relative goal here
            data["point_goal"] = torch.from_numpy(point_goal_pose).float()
        return data

    def unapply(self, data, **kwargs):
        return data


class AddImageGoalTransform(InvertibleModalityTransform):
    """
    Transform to add image goal information to the video modality.
    """

    num_goal_images: int = Field(2, description="Number of goal images to consider (including the final goal image).")

    def apply(self, data: dict, **kwargs) -> dict:
        assert self.num_goal_images >= 2, "num_goal_images should be at least 2"
        video_key = self.apply_to[0]
        images = data[video_key]
        # from -num_goal_images to the end
        image_goal = images[-self.num_goal_images :, ...]
        data["image_goal"] = image_goal
        return data

    def unapply(self, data, **kwargs):
        return data


class SelectIndicesTransform(InvertibleModalityTransform):
    """
    Select fixed indices along the first axis of each configured modality.
    """

    indices: list[int] = Field(..., description="Ordered indices to select along the first axis.")

    def apply(self, data: dict, **kwargs) -> dict:
        for key in self.apply_to:
            modality_data = data[key]
            chosen_data = modality_data[self.indices]
            data[key] = chosen_data
        return data

    def unapply(self, data, **kwargs):
        return data


class ImageToNumpyTransform(InvertibleModalityTransform):
    """
    Transform to convert image data to numpy array.
    """

    def apply(self, data: dict, **kwargs) -> dict:
        for key in self.apply_to:
            frames = data[key]
            # print(f"frames.shape: {frames.shape}")
            if isinstance(frames, (torch.Tensor, DeferredImageTensor)):
                frames = DeferredImageTensor.from_value(frames).uint8_from_unit()
            data[key] = frames
        return data

    def unapply(self, data, **kwargs):
        for key in self.apply_to:
            if key not in data:
                continue
            frames = data[key]
            if isinstance(frames, np.ndarray):
                frames = torch.as_tensor(frames).float() / 255.0
            data[key] = frames
        return data


class PrepareEnactiveDiTTransform(InvertibleModalityTransform):
    """
    Prepare data for Enactive-DIT model.
    """

    apply_to: list[str] = Field(default_factory=list, description="The keys to apply the transform to (unused).")

    max_state_dim: int = Field(64, description="Maximum state dimension.")
    max_action_dim: int = Field(32, description="Maximum action dimension.")
    action_horizon: int = Field(16, description="Action horizon.")

    embodiment_tag_mapping: dict[str, int] = Field(
        description="The projector index of each embodiment tag.",
        default=EMBODIMENT_TAG_MAPPING,
    )

    embodiment_tag: EmbodimentTag | None = Field(
        EmbodimentTag.DRONE, description="The embodiment tag for this dataset. If None, defaults to Drone"
    )

    # SingleLeRobotDataset will call this when initializing the transform
    def set_metadata(self, dataset_metadata: DatasetMetadata):
        super().set_metadata(dataset_metadata)
        self.embodiment_tag = dataset_metadata.embodiment_tag
        return self

    def get_embodiment_tag(self) -> int:
        """Get the embodiment tag from the data."""
        assert self.embodiment_tag is not None, "Embodiment tag not set. Please call set_metadata first."
        return self.embodiment_tag_mapping[self.embodiment_tag.value]

    def apply(self, data: dict, **kwargs) -> dict:
        # Constants from enactive_dit __main__
        MAX_STATE_DIM = self.max_state_dim
        MAX_ACTION_DIM = self.max_action_dim
        ACTION_HORIZON = self.action_horizon

        # Process video
        # Input: (T, 1, H, W, C) -> Output: (1, T, C, H, W)
        video = DeferredImageTensor.from_value(data["video"])

        # (T, 1, H, W, C) -> (T, H, W, C) -> (T, C, H, W) -> (1, T, C, H, W)
        if video.ndim == 5 and video.shape[1] == 1:
            video = video.squeeze(1)

        # Ensure (T, H, W, C) -> (T, C, H, W)
        if video.shape[-1] == 3:
            video = video.permute(0, 3, 1, 2)

        images = video.unsqueeze(0).float()

        # Process goal
        goal_dict = {}

        point_goal = data["point_goal"]
        if not isinstance(point_goal, torch.Tensor):
            point_goal = torch.as_tensor(point_goal)  # (1, 4)
        goal_dict["point"] = point_goal.unsqueeze(0).float()

        image_goal = DeferredImageTensor.from_value(data["image_goal"])
        # (C, H, W) -> (1, C, H, W)
        goal_dict["image"] = image_goal.unsqueeze(0).float()

        goal = BatchFeature(goal_dict)

        # Process action_input
        state = data["state"]
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state)

        # Pad state dim
        # [T, state_dim] -> [T, MAX_STATE_DIM]
        state_dim = state.shape[-1]
        if state_dim < MAX_STATE_DIM:
            state = F.pad(state, (0, MAX_STATE_DIM - state_dim), "constant", 0.0)

        assert state.dim() == 2 and state.shape[1] == MAX_STATE_DIM, (
            f"Expected state to be 2D tensor with shape[1] == {MAX_STATE_DIM}, but got shape {state.shape}"
        )

        # [T, state_dim] -> [1, T, state_dim]
        state = state.unsqueeze(0).float()

        embodiment_id = torch.tensor([self.get_embodiment_tag()], dtype=torch.long)

        action_input_dict = {"state": state, "embodiment_id": embodiment_id}

        # Process action
        if "action" in data:
            action = data["action"]
            if not isinstance(action, torch.Tensor):
                action = torch.as_tensor(action)

            # Pad action dim
            # [T, action_dim] -> [T, MAX_ACTION_DIM]
            action_dim = action.shape[-1]
            if action_dim < MAX_ACTION_DIM:
                action = F.pad(action, (0, MAX_ACTION_DIM - action_dim), "constant", 0.0)

            # assert action shape is (ACTION_HORIZON, state_dim)
            assert action.shape[0] == ACTION_HORIZON, (
                f"Expected action shape[0] to be {ACTION_HORIZON}, but got {action.shape[0]}"
            )

            # [T, MAX_ACTION_DIM] -> [1, T, MAX_ACTION_DIM]
            action = action.unsqueeze(0).float()

            action_mask = torch.zeros_like(action)
            action_mask[..., :action_dim] = 1.0

            action_input_dict["action"] = action
            action_input_dict["action_mask"] = action_mask
        elif self.training:
            raise ValueError("Action data is missing but required for training.")

        action_input = BatchFeature(action_input_dict)

        return BatchFeature({"goal": goal, "images": images, "action_input": action_input})

    def unapply(self, data, **kwargs):
        return data
