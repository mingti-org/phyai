"""Isaac matrix poses projected to the existing 4D continuous navigation contract.

Raw ``action`` is explicitly T_world_from_body, in metres, with +x forward,
+y left and +z up. Heading is atan2(R_yx, R_xx); pitch/roll are discarded
before relative navigation transforms. Raw camera calibration is untouched.
"""
from __future__ import annotations

import numpy as np

from ..episode_loader import EpisodeData
from ..registry import register_dataset_type
from ..step_extractor import StepExtractor
from ..transforms.pose import PoseConversionTransform
from ._pose_common import CONTINUOUS, make_pose_only_dataset_type_config


def canonical_matrix_poses(value) -> np.ndarray:
    """Parse rigid world-from-body matrices as canonical heading-only poses."""
    matrices = np.asarray(value, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"Isaac action requires [N,4,4] world-from-body matrices, got {matrices.shape}")
    if not np.isfinite(matrices).all() or not np.allclose(matrices[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Isaac action requires finite homogeneous transforms")
    rotations = matrices[:, :3, :3]
    if (not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-5)):
        raise ValueError("Isaac action rotation must be a proper orthonormal matrix")
    if np.any(np.linalg.norm(rotations[:, :2, 0], axis=1) < 1e-7):
        raise ValueError("Isaac body forward axis must have a defined horizontal heading")
    poses = np.column_stack((matrices[:, :3, 3], np.rad2deg(np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]))))
    return PoseConversionTransform(
        ["state"], from_repr="xyz_yaw_deg", to_repr="xyz_quat_xyzw",
    )({"state": poses})["state"]


class _CanonicalIsaacEpisode(EpisodeData):
    """Borrow raw episode resources; expose only the schema conversion here."""

    def __init__(self, raw):
        self.raw = raw
        self.episode_index, self.length = raw.episode_index, raw.length
        if "action" not in raw.keys():
            raise ValueError("isaac_matrix_pose requires the raw action matrix column")

    def keys(self):
        return list(dict.fromkeys([*self.raw.keys(), "observation.state"]))

    def frames(self, key, indices):
        if key == "observation.state":
            return canonical_matrix_poses(self.raw.frames("action", indices))
        values = self.raw.frames(key, indices)
        if key == "task":
            return [value["task"] if isinstance(value, dict) else value for value in values]
        return values


class _IsaacExtractor(StepExtractor):
    def __init__(self, extractor):
        self.extractor = extractor

    def __call__(self, episode, step_index):
        return self.extractor(_CanonicalIsaacEpisode(episode), step_index)


def make_isaac_matrix_pose_config(**kwargs):
    config = make_pose_only_dataset_type_config(nature=CONTINUOUS, **kwargs)
    config.stats_extractor = _IsaacExtractor(config.stats_extractor)
    config.train_extractor = _IsaacExtractor(config.train_extractor)
    return config


register_dataset_type("ISAAC_MATRIX_POSE", make_isaac_matrix_pose_config())
