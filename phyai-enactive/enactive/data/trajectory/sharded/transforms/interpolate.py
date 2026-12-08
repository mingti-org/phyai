"""Trajectory interpolation: CubicSpline smoothing + arc-length resampling."""

from __future__ import annotations

from typing import Any

import numpy as np

from enactive.core.common.trajectory_ops import smooth_resample_xyz_yaw
from .base import Transform


def _smooth_resample(pts: np.ndarray, target_num_points: int) -> np.ndarray:
    return smooth_resample_xyz_yaw(
        pts,
        target_num_points,
        warning_context="_smooth_resample",
    )


class TrajectoryInterpolateTransform(Transform):
    """CubicSpline smoothing + equal arc-length resampling for trajectories.

    Expects input in xyz_yaw_deg (4D). Pipeline should call PoseConversion
    before this transform.

    Args:
        keys: Keys in sample dict holding (N, 4) trajectories.
        target_points: Number of output points (typically 33: origin + 32 steps).
    """

    def __init__(self, keys: list[str], target_points: int = 33):
        super().__init__()
        self.keys = keys
        self.target_points = target_points

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for key in self.keys:
            if key not in sample:
                continue
            traj = np.asarray(sample[key], dtype=np.float64)
            if traj.ndim != 2 or traj.shape[1] != 4:
                continue
            sample[key] = _smooth_resample(traj, self.target_points).astype(
                np.float32
            )
        return sample
