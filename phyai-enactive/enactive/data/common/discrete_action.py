"""Storage-independent auxiliary labels from raw pose transitions."""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation


def discrete_action_forward_threshold_m() -> float:
    try:
        return float(os.environ.get("ENACTIVE_DISCRETE_ACTION_FORWARD_THRESHOLD_M", "0.05"))
    except (TypeError, ValueError):
        return 0.05


def discrete_action_turn_threshold_deg() -> float:
    try:
        return float(os.environ.get("ENACTIVE_DISCRETE_ACTION_TURN_THRESHOLD_DEG", "5.0"))
    except (TypeError, ValueError):
        return 5.0


def discrete_action_positive_yaw_action() -> int:
    try:
        value = int(os.environ.get("ENACTIVE_DISCRETE_ACTION_POSITIVE_YAW_ACTION", "2"))
    except (TypeError, ValueError):
        value = 2
    return value if value in {2, 3} else 2


def _normalize_yaw_deg(yaw: float) -> float:
    return float(((float(yaw) + 180.0) % 360.0) - 180.0)


def _quat_xyzw_to_yaw_deg(quat: np.ndarray) -> float:
    return float(Rotation.from_quat(np.asarray(quat, dtype=np.float64)).as_euler("ZYX", degrees=True)[0])


def infer_discrete_action_from_pose_pair(
    current_pose: np.ndarray,
    next_pose: np.ndarray,
    *,
    forward_threshold_m: float = 0.05,
    turn_threshold_deg: float = 5.0,
    positive_yaw_action: int = 2,
) -> int:
    """Map the first raw Habitat pose transition to STOP/FORWARD/LEFT/RIGHT."""
    current = np.asarray(current_pose, dtype=np.float64).reshape(-1)
    nxt = np.asarray(next_pose, dtype=np.float64).reshape(-1)
    if current.shape[0] < 7 or nxt.shape[0] < 7:
        return -100

    move_m = float(np.linalg.norm(nxt[:3] - current[:3]))
    current_yaw = _quat_xyzw_to_yaw_deg(current[3:7])
    next_yaw = _quat_xyzw_to_yaw_deg(nxt[3:7])
    dyaw = _normalize_yaw_deg(next_yaw - current_yaw)

    if move_m >= float(forward_threshold_m):
        return 1
    if abs(dyaw) >= float(turn_threshold_deg):
        if dyaw > 0.0:
            return int(positive_yaw_action)
        return 2 if int(positive_yaw_action) == 3 else 3
    return 0
