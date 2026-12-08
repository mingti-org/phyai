"""Pose-only dataset type registrations (continuous real-world and discrete Habitat-sim)."""

from __future__ import annotations

from ..registry import register_dataset_type
from ._pose_common import CONTINUOUS, DISCRETE, make_pose_only_dataset_type_config

register_dataset_type(
    "CONTINUOUS_POSE_ONLY",
    make_pose_only_dataset_type_config(nature=CONTINUOUS, action_horizon=32, key_action_horizon=16),
)

register_dataset_type(
    "HABITAT_POSE_ONLY",
    make_pose_only_dataset_type_config(nature=DISCRETE, action_horizon=32, key_action_horizon=8),
)
