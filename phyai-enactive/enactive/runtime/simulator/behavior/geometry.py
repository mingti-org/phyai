"""Robot-base RGB-D geometry for official BEHAVIOR R1Pro observations."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import R1ProCameraPose


class BehaviorGeometryError(ValueError):
    """Raised when public R1Pro calibration data cannot define valid geometry."""


def camera_to_robot_base_matrix(pose: R1ProCameraPose) -> np.ndarray:
    """Match official depth_to_pcd camera-axis correction and base-relative pose."""

    position = np.asarray(pose.position_xyz, dtype=np.float64)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise BehaviorGeometryError(f"camera position must be finite shape (3,), got {position.shape}")
    quaternion = np.asarray(pose.quaternion_xyzw, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)) or np.linalg.norm(quaternion) <= np.finfo(float).eps:
        raise BehaviorGeometryError("camera quaternion must be finite nonzero XYZW")
    camera_rotation = Rotation.from_quat(quaternion).as_matrix()
    camera_axis_correction = np.diag([1.0, -1.0, -1.0])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = camera_rotation @ camera_axis_correction
    transform[:3, 3] = position
    return transform
