"""``POINT_NAV_POSE_ONLY`` - point-goal pose-only navigation data.

This type is for LeRobot v2.1 point-navigation datasets whose language labels
are task ids or empty strings rather than natural language instructions. It
shares the ``HABITAT_POSE_ONLY`` pose/action pipeline and renders the instruction
from the current pose to the episode terminal pose, matching the gr00t
``enactive_n1_minti`` point-goal coordinate wording.
"""

from __future__ import annotations

from ..registry import DatasetTypeConfig, register_dataset_type
from ..step_extractor import FieldSpec, offset
from ..transforms import PointGoalInstructionTransform, PoseConversionTransform
from ._pose_common import DISCRETE, make_pose_only_dataset_type_config


def make_point_nav_pose_only_dataset_type_config(
    *,
    action_horizon: int = 32,
    key_action_horizon: int = 8,
    dynamic_pose_window: bool = False,
    dynamic_max_window_frames: int = 128,
    understander_memory_size: int = 4,
    understander_sampling: dict | str | None = None,
    transform_metadata: dict | None = None,
    emit_discrete_action_target: bool = False,
) -> DatasetTypeConfig:
    cfg = make_pose_only_dataset_type_config(
        nature=DISCRETE,
        action_horizon=action_horizon,
        key_action_horizon=key_action_horizon,
        dynamic_pose_window=dynamic_pose_window,
        dynamic_max_window_frames=dynamic_max_window_frames,
        understander_memory_size=understander_memory_size,
        understander_sampling=understander_sampling,
        transform_metadata=transform_metadata,
        emit_discrete_action_target=emit_discrete_action_target,
    )

    goal_field = FieldSpec(
        "goal_state",
        "observation.state",
        offset([10**9]),
        columns=slice(0, 7),
        pad_mode="boundary",
    )
    cfg.train_extractor.fields.append(goal_field)
    state_pose_conversion_idx = next(
        (
            idx
            for idx, transform in enumerate(cfg.train_transforms)
            if isinstance(transform, PoseConversionTransform)
            and "state" in getattr(transform, "keys", ())
        ),
        None,
    )
    if state_pose_conversion_idx is None:
        raise RuntimeError("POINT_NAV_POSE_ONLY requires a state pose conversion transform")
    insert_at = state_pose_conversion_idx + 1
    cfg.train_transforms.insert(
        insert_at,
        PoseConversionTransform(
            ["goal_state"],
            from_repr="xyz_quat_xyzw",
            to_repr="xyz_yaw_deg",
        ),
    )
    cfg.train_transforms.insert(
        insert_at + 1,
        PointGoalInstructionTransform(
            keys=["instruction"],
            state_key="state",
            goal_state_key="goal_state",
            override_nonempty=True,
        ),
    )
    return cfg


register_dataset_type(
    "POINT_NAV_POSE_ONLY",
    make_point_nav_pose_only_dataset_type_config(action_horizon=32, key_action_horizon=8),
)
