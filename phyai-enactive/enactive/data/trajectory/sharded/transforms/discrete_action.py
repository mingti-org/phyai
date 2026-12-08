"""Auxiliary next-action target derived from raw Habitat pose transitions."""

from __future__ import annotations

from typing import Any

import numpy as np
from enactive.data.common.discrete_action import infer_discrete_action_from_pose_pair

from .base import Transform


class ComputeDiscreteActionTargetTransform(Transform):
    """Set ``sample['discrete_action_target']`` from raw pose horizon[0]."""

    def __init__(
        self,
        *,
        pose_key: str = "discrete_action_pose_window",
        forward_threshold_m: float = 0.05,
        turn_threshold_deg: float = 5.0,
        positive_yaw_action: int = 2,
    ):
        super().__init__()
        self.pose_key = str(pose_key)
        self.forward_threshold_m = float(forward_threshold_m)
        self.turn_threshold_deg = float(turn_threshold_deg)
        self.positive_yaw_action = int(positive_yaw_action)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        poses = sample.pop(self.pose_key, None)
        if poses is None:
            raise ValueError(f"Discrete action target requires {self.pose_key!r}")
        arr = np.asarray(poses, dtype=np.float64)
        if arr.ndim < 2 or arr.shape[0] < 2:
            sample["discrete_action_target"] = -100
            return sample
        sample["discrete_action_target"] = int(
            infer_discrete_action_from_pose_pair(
                arr[0],
                arr[1],
                forward_threshold_m=self.forward_threshold_m,
                turn_threshold_deg=self.turn_threshold_deg,
                positive_yaw_action=self.positive_yaw_action,
            )
        )
        return sample
