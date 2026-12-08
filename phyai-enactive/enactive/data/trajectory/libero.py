"""LIBERO's physical contract over the shared LeRobot embedded-image reader."""

from enactive.data.trajectory.embedded_lerobot import (
    EmbeddedImageLeRobotDataset,
    build_embedded_trajectory_data,
)

_METADATA_KEY = "libero"
_SAMPLE_CONTRACT = "libero_joint_physical_v1"


class OpenPILiberoDataset(EmbeddedImageLeRobotDataset):
    """LeRobot v2.0 LIBERO observations and recorded controller commands."""

    metadata_key = _METADATA_KEY
    sample_contract = _SAMPLE_CONTRACT
    control_mode = None


def build_libero_trajectory_data(**kwargs):
    return build_embedded_trajectory_data(
        dataset_type=OpenPILiberoDataset,
        metadata_key=_METADATA_KEY,
        sample_contract=_SAMPLE_CONTRACT,
        **kwargs,
    )


build_libero_trajectory_data.replay_reader = OpenPILiberoDataset


__all__ = ["OpenPILiberoDataset", "build_libero_trajectory_data"]
