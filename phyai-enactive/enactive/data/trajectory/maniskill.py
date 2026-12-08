"""ManiSkill LeRobot v2.1 raw joint-delta controller command contract."""

from typing import Any

from enactive.data.common.result import VLADataBuildResult
from enactive.data.trajectory.embedded_lerobot import (
    EmbeddedImageLeRobotDataset,
    build_embedded_trajectory_data,
)

CONTROL_ACTION_PHYSICAL_CONTRACT = "control_action_physical_v1"


class ManiSkillJointDataset(EmbeddedImageLeRobotDataset):
    """Keep 9-D proprioception and all 8 recorded pd_joint_delta_pos commands."""

    versions = ("v2.1",)
    metadata_key = "control_action"
    sample_contract = CONTROL_ACTION_PHYSICAL_CONTRACT
    control_mode = "pd_joint_delta_pos"
    source_name = "maniskill_joint_action"
    expected_state_dim = 9
    expected_action_dim = 8
    default_supervise_repeated_action_tail = True
    default_normalization_arithmetic = "float64"
    default_norm_relative_path = "norm_stats.json"


def build_maniskill_trajectory_data(**kwargs: Any) -> VLADataBuildResult:
    return build_embedded_trajectory_data(
        dataset_type=ManiSkillJointDataset,
        metadata_key=ManiSkillJointDataset.metadata_key,
        sample_contract=ManiSkillJointDataset.sample_contract,
        control_mode=ManiSkillJointDataset.control_mode,
        **kwargs,
    )


build_maniskill_trajectory_data.replay_reader = ManiSkillJointDataset


__all__ = ["ManiSkillJointDataset", "build_maniskill_trajectory_data", "CONTROL_ACTION_PHYSICAL_CONTRACT"]
