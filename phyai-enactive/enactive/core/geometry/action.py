from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from enactive.core.geometry.coordinate import body_to_world_pose_4d


# Numerical zero only, not a discrete turn step or a learned-motion deadband.
CONTINUOUS_YAW_ZERO_TOLERANCE_DEG = 1e-3


@dataclass(frozen=True)
class BoundedSE2Command:
    """One normalized body-velocity command selected from a spatial path."""

    velocity: np.ndarray
    target_pose: np.ndarray
    selected_row: float
    path_translation_m: float
    held: bool


def bounded_se2_command_from_spatial_trajectory(
    trajectory: np.ndarray,
    *,
    ctrl_freq: float,
    longitudinal_speed: float,
    lateral_speed: float,
    angular_speed: float,
    hold_translation_m: float = 0.25,
) -> BoundedSE2Command:
    """Retime a cumulative SE(2) path into one reachable native-tick command.

    The input rows are spatial lookahead poses ``[x, y, z, yaw_deg]`` in the
    current body frame. They are not simulator ticks. The returned velocity is
    normalized for Habitat's ``BaseVelNonCylinderAction``.
    """

    points = np.asarray(trajectory, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 4 or not np.all(np.isfinite(points)):
        raise ValueError(f"spatial trajectory must be a non-empty finite [N, 4] array, got {points.shape}")
    limits = np.asarray(
        [
            float(longitudinal_speed) / float(ctrl_freq),
            float(lateral_speed) / float(ctrl_freq),
            float(angular_speed) / float(ctrl_freq),
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(limits)) or np.any(limits <= 0.0):
        raise ValueError("native-tick SE(2) limits must be finite and positive")

    yaw_rad = np.unwrap(np.deg2rad(points[:, 3]))
    points = points.copy()
    points[:, 3] = np.rad2deg(yaw_rad)
    path_xy = np.vstack([np.zeros((1, 2), dtype=np.float64), points[:, :2]])
    path_translation_m = float(np.linalg.norm(np.diff(path_xy, axis=0), axis=1).sum())
    if path_translation_m <= float(hold_translation_m):
        return BoundedSE2Command(
            velocity=np.zeros(3, dtype=np.float32),
            target_pose=np.zeros(4, dtype=np.float32),
            selected_row=0.0,
            path_translation_m=path_translation_m,
            held=True,
        )

    def bounded_command_for(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta = float(np.clip(math.radians(float(pose[3])), -limits[2], limits[2]))
        translation = pose[:2]  # Native VelocityControl translates in the starting body frame.
        velocity = np.asarray(
            [translation[0] / limits[0], translation[1] / limits[1], theta / limits[2]],
            dtype=np.float64,
        )
        actual_pose = pose.copy()
        actual_pose[3] = math.degrees(theta)
        return velocity, actual_pose

    def translation_is_reachable(velocity: np.ndarray) -> bool:
        return bool(float(np.max(np.abs(velocity[:2]))) <= 1.0)

    origin = np.zeros(4, dtype=np.float64)
    selected_pose = origin
    selected_velocity = np.zeros(3, dtype=np.float64)
    selected_row = 0.0
    previous = origin
    for index, point in enumerate(points):
        requested, actual_pose = bounded_command_for(point)
        if translation_is_reachable(requested):
            selected_pose = actual_pose
            selected_velocity = requested
            selected_row = float(index + 1)
            previous = point
            continue

        low = 0.0
        high = 1.0
        for _ in range(32):
            fraction = (low + high) * 0.5
            candidate = previous + fraction * (point - previous)
            candidate_velocity, _ = bounded_command_for(candidate)
            if translation_is_reachable(candidate_velocity):
                low = fraction
            else:
                high = fraction
        selected_velocity, selected_pose = bounded_command_for(previous + low * (point - previous))
        selected_row = float(index) + low
        break

    return BoundedSE2Command(
        velocity=np.clip(selected_velocity, -1.0, 1.0).astype(np.float32),
        target_pose=selected_pose.astype(np.float32),
        selected_row=selected_row,
        path_translation_m=path_translation_m,
        held=False,
    )

def relative_action_to_trajectory(
    base_pose: np.ndarray,
    actions: np.ndarray, degree: bool = True
):
    """Convert relative action to trajectory.

    Args:
        base_pose (np.ndarray): Base pose. Shape (B, 4), where each row is
            [x, y, z, yaw]
        actions (np.ndarray): Relative action of shape (B, N, 4), where each row is
            [dx, dy, dz, dyaw]

    Returns:
        np.ndarray: Trajectory of shape (..., N, 4), where each row is
            [x, y, z, yaw]
    """
    actions = np.asarray(actions)
    actions_ndim = actions.ndim
    if actions_ndim == 2:
        actions = actions[None, ...]
    if actions.ndim != 3 or actions.shape[-1] != 4:
        raise ValueError("actions must have shape [N,4] or [B,N,4]")
    base_poses = np.asarray(base_pose)
    if base_poses.shape == (4,):
        base_poses = np.broadcast_to(base_poses, (actions.shape[0], 4))
    if base_poses.shape != (actions.shape[0], 4):
        raise ValueError("base_pose must be [4] or match the action batch [B,4]")
    res = np.empty(actions.shape, dtype=np.result_type(base_poses.dtype, actions.dtype, np.float32))
    for i, action in enumerate(actions):
        current_pose = base_poses[i].copy()
        for j, point in enumerate(action):
            current_pose = body_to_world_pose_4d(current_pose, point, degree=degree)
            res[i, j] = current_pose
    return res[0] if actions_ndim == 2 else res
