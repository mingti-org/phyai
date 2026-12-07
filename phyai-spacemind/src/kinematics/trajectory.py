"""Cartesian & gripper trajectory interpolation and minimum-jerk profiles (L1)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import Pose

from .transforms import axis_angle_to_matrix, matrix_to_axis_angle, rotation_vector


def quintic_profile(u: float) -> Tuple[float, float]:
    """C2 minimum-jerk profile ``s(u), ds/du`` on ``u in [0, 1]``."""
    x = float(np.clip(u, 0.0, 1.0))
    s = x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
    ds = 30.0 * x * x * (1.0 - x) * (1.0 - x)
    return s, ds


def pose_to_eef7(pose: Pose, gripper: float) -> List[float]:
    """Encode ``Pose`` + normalized gripper opening [0, 1] as 7D ``eef_pose_absolute``."""
    pos = np.asarray(pose.position_m, dtype=float).reshape(3)
    rv = rotation_vector(pose.rotation)
    g = float(np.clip(gripper, 0.0, 1.0))
    return [
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        float(rv[0]),
        float(rv[1]),
        float(rv[2]),
        g,
    ]


def interpolate_poses(
    start: Pose,
    goal: Pose,
    *,
    dt: float = 0.02,
    linear_speed_m_s: float = 0.04,
    angular_speed_rad_s: float = 0.30,
    min_steps: int = 1,
    terminal_speed_m_s: Optional[float] = None,
    terminal_distance_m: float = 0.0,
) -> List[Pose]:
    """Interpolate from ``start`` to ``goal`` respecting linear and angular speed bounds."""
    start_pos = np.asarray(start.position_m, dtype=float)
    start_rot = np.asarray(start.rotation, dtype=float)
    dp = np.asarray(goal.position_m, dtype=float) - start_pos
    dist = float(np.linalg.norm(dp))
    rot_axis, rot_angle = matrix_to_axis_angle(
        np.asarray(goal.rotation, dtype=float) @ start_rot.T
    )

    if (
        terminal_speed_m_s is not None
        and float(terminal_speed_m_s) > 1e-6
        and float(terminal_speed_m_s) < float(linear_speed_m_s)
        and float(terminal_distance_m) > 1e-6
        and dist > 1e-9
    ):
        term_d = float(terminal_distance_m)
        if dist <= term_d:
            linear_speed_m_s = float(terminal_speed_m_s)
        else:
            frac = (dist - term_d) / dist
            mid_p = start_pos + dp * frac
            mid_r = (
                axis_angle_to_matrix(rot_axis, rot_angle * frac) @ start_rot
                if rot_angle > 1e-9
                else start_rot.copy()
            )
            mid = Pose.of(mid_p, mid_r)
            seg1 = interpolate_poses(
                start,
                mid,
                dt=dt,
                linear_speed_m_s=linear_speed_m_s,
                angular_speed_rad_s=angular_speed_rad_s,
            )
            seg2 = interpolate_poses(
                mid,
                goal,
                dt=dt,
                linear_speed_m_s=float(terminal_speed_m_s),
                angular_speed_rad_s=angular_speed_rad_s,
            )
            return seg1 + seg2

    t_lin = dist / max(float(linear_speed_m_s), 1e-6) if dist > 1e-9 else 0.0
    t_ang = (
        abs(float(rot_angle)) / max(float(angular_speed_rad_s), 1e-6)
        if rot_angle > 1e-9
        else 0.0
    )
    base_steps = max(
        int(min_steps), int(math.ceil(max(t_lin, t_ang) / float(dt) - 1e-9))
    )
    # Smooth symmetric trapezoidal ramp (0.24 s accel/decel) eliminates start/stop inertial kick in zero-G
    ramp = (
        min(base_steps // 2, max(0, int(round(0.24 / max(float(dt), 1e-4)))))
        if base_steps >= 6
        else 0
    )
    total_steps = base_steps + ramp
    if ramp > 0:
        weights = np.array(
            [
                min(k, total_steps + 1 - k, ramp) / float(ramp)
                for k in range(1, total_steps + 1)
            ],
            dtype=float,
        )
        fracs = np.cumsum(weights) / float(weights.sum())
    else:
        fracs = np.arange(1, total_steps + 1, dtype=float) / float(total_steps)
    out: List[Pose] = []
    for frac in fracs:
        f = float(frac)
        p = start_pos + dp * f
        r = (
            axis_angle_to_matrix(rot_axis, rot_angle * f) @ start_rot
            if rot_angle > 1e-9
            else start_rot.copy()
        )
        out.append(Pose.of(p, r))
    return out


def interpolate_gripper(
    pose: Pose,
    start_gripper: float,
    target_gripper: float,
    *,
    dt: float = 0.02,
    gripper_rate_per_s: float = 0.25,
    settle_steps: int = 15,
) -> List[List[float]]:
    """Interpolate a normalized gripper opening [0, 1] while holding ``pose``."""
    g0 = float(np.clip(start_gripper, 0.0, 1.0))
    g1 = float(np.clip(target_gripper, 0.0, 1.0))
    travel = abs(g1 - g0)
    move_steps = (
        max(1, int(math.ceil((travel / max(gripper_rate_per_s, 1e-4)) / dt)))
        if travel > 1e-4
        else 0
    )
    rows: List[List[float]] = []
    for idx in range(1, move_steps + 1):
        frac = idx / float(move_steps)
        rows.append(pose_to_eef7(pose, g0 + (g1 - g0) * frac))
    for _ in range(max(0, int(settle_steps))):
        rows.append(pose_to_eef7(pose, g1))
    return rows or [pose_to_eef7(pose, g1)]


def primitive_to_eef7_trajectory(
    start: Pose,
    goal: Pose,
    gripper: float,
    *,
    dt: float = 0.02,
    linear_speed_m_s: float = 0.04,
    angular_speed_rad_s: float = 0.30,
    terminal_speed_m_s: Optional[float] = None,
    terminal_distance_m: float = 0.0,
) -> List[List[float]]:
    """Build 50 Hz 7D EEF rows from ``start`` to ``goal`` holding ``gripper``."""
    poses = interpolate_poses(
        start,
        goal,
        dt=dt,
        linear_speed_m_s=linear_speed_m_s,
        angular_speed_rad_s=angular_speed_rad_s,
        terminal_speed_m_s=terminal_speed_m_s,
        terminal_distance_m=terminal_distance_m,
    )
    return [pose_to_eef7(p, gripper) for p in poses]


def combine_bimanual_rows(
    active_arm: str,
    active_rows: Sequence[Sequence[float]],
    other_hold_row: Sequence[float],
) -> List[List[float]]:
    """Pack active-arm 7D rows and held-arm 7D pose into 14D ``[left_7d, right_7d]``."""
    if active_arm not in ("left", "right"):
        raise ValueError(f"active_arm must be 'left' or 'right', got {active_arm!r}")
    hold = [float(v) for v in other_hold_row]
    if len(hold) != 7:
        raise ValueError("other_hold_row must be 7D")
    out: List[List[float]] = []
    for row in active_rows:
        act = [float(v) for v in row]
        if len(act) != 7:
            raise ValueError("active arm row must be 7D")
        out.append(act + hold if active_arm == "left" else hold + act)
    return out


def chunk_rows(
    rows: Sequence[Sequence[float]], max_chunk: int = 100
) -> List[List[List[float]]]:
    size = max(1, int(max_chunk))
    return [[list(r) for r in rows[i : i + size]] for i in range(0, len(rows), size)]
