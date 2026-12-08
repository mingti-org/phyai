"""Collision-free operating-arm transit helpers between target_panel and service_panel (L5)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.kinematics.serial_chain import SerialChain
from src.kinematics.transforms import orthonormalize, rotvec_to_matrix

OVERHEAD_READY_POS_W = np.array([0.070, 0.0, 0.155], dtype=float)
OVERHEAD_READY_ROT_W = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float
)
TARGET_ELBOW_UP_SEED = np.array([1.30, -0.96, 0.84, -1.45, 1.30, 1.57], dtype=float)

# Service-spacecraft horizontal task deck (cubesat_bus frame, deck at z = 0.005 m, normal = +Z_bus).
# Verified high-clearance elbow-up branch: >= 1.21 rad joint margin across all 4 receiving sites
# and transit Z >= 0.27 m over the entire service deck.
SERVICE_READY_POS_BUS = np.array([0.450, 0.240, 0.280], dtype=float)
SERVICE_READY_ROT_BUS = np.array(
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float
)
SERVICE_ELBOW_UP_SEED = np.array(
    [1.772, -1.439, 1.286, 0.152, -1.571, 0.202], dtype=float
)

DEFAULT_RETRACT_CLEARANCE_M = 0.180


def preserve_worksurface_yaw_rotation(
    source_rot: np.ndarray,
    fallback_rot: np.ndarray,
) -> np.ndarray:
    """Project source worksurface tool jaw axis (+Y_ee) onto destination XY plane with -Z approach."""
    y_xy = np.array(
        [float(source_rot[0, 1]), float(source_rot[1, 1]), 0.0], dtype=float
    )
    norm = float(np.linalg.norm(y_xy))
    if norm < 0.25:
        return fallback_rot.copy()
    y_des = y_xy / norm
    z_des = np.array([0.0, 0.0, -1.0], dtype=float)
    x_des = np.cross(y_des, z_des)
    return orthonormalize(np.column_stack((x_des, y_des, z_des)))


def solve_target_overhead_ready_q(
    chain_w: SerialChain,
    q_ref: np.ndarray,
    *,
    target_rot: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve high-clearance elbow-up IK for the calibrated target_panel overhead ready pose."""
    q_ref_arr = np.asarray(q_ref, dtype=float).reshape(6)
    seeds = [
        TARGET_ELBOW_UP_SEED,
        q_ref_arr,
        np.array([0.2, -0.45, 0.70, -1.80, 0.2, 1.57], dtype=float),
        np.zeros(6, dtype=float),
    ]
    rot_candidates = (
        [OVERHEAD_READY_ROT_W]
        if target_rot is None
        else [target_rot, OVERHEAD_READY_ROT_W]
    )
    for des_rot in rot_candidates:
        for z_standoff in (float(OVERHEAD_READY_POS_W[2]), 0.14, 0.12):
            target_pos = np.array(
                [
                    float(OVERHEAD_READY_POS_W[0]),
                    float(OVERHEAD_READY_POS_W[1]),
                    z_standoff,
                ],
                dtype=float,
            )
            best_q: Optional[np.ndarray] = None
            best_cost = float("inf")
            for seed in seeds:
                q_cand, ep, er = chain_w.solve_pose_ik(
                    seed, target_pos, des_rot, max_iters=80
                )
                if ep < 0.005 and er < 0.03:
                    elbow_down_pen = 8.0 * max(0.0, 0.6 - float(q_cand[0]))
                    elbow_back_pen = 6.0 * max(0.0, -1.5 - float(q_cand[1]))
                    cost = (
                        float(np.linalg.norm(q_cand - TARGET_ELBOW_UP_SEED)) * 1.5
                        + float(np.linalg.norm(q_cand - q_ref_arr)) * 0.5
                        + elbow_down_pen
                        + elbow_back_pen
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_q = q_cand
            if best_q is not None:
                return np.clip(best_q, -3.140, 3.140)
    q_fb, _, _ = chain_w.solve_pose_ik(
        TARGET_ELBOW_UP_SEED,
        np.array(
            [float(OVERHEAD_READY_POS_W[0]), float(OVERHEAD_READY_POS_W[1]), 0.15],
            dtype=float,
        ),
        OVERHEAD_READY_ROT_W,
        max_iters=80,
    )
    return np.clip(q_fb, -3.140, 3.140)


def solve_service_overhead_ready_q(
    chain_bus: SerialChain,
    q_ref: np.ndarray,
    *,
    target_rot: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve high-clearance elbow-up IK for the service_panel overhead ready pose."""
    q_ref_arr = np.asarray(q_ref, dtype=float).reshape(6)
    seeds = [
        SERVICE_ELBOW_UP_SEED,
        q_ref_arr,
        np.array([1.60, -1.40, 1.15, 0.25, -1.57, 0.10], dtype=float),
    ]
    rot_candidates = (
        [SERVICE_READY_ROT_BUS]
        if target_rot is None
        else [target_rot, SERVICE_READY_ROT_BUS]
    )
    for des_rot in rot_candidates:
        for z_standoff in (float(SERVICE_READY_POS_BUS[2]), 0.25, 0.22):
            target_pos = np.array(
                [
                    float(SERVICE_READY_POS_BUS[0]),
                    float(SERVICE_READY_POS_BUS[1]),
                    z_standoff,
                ],
                dtype=float,
            )
            best_q: Optional[np.ndarray] = None
            best_cost = float("inf")
            for seed in seeds:
                q_cand, ep, er = chain_bus.solve_pose_ik(
                    seed, target_pos, des_rot, max_iters=100
                )
                if ep < 0.005 and er < 0.03:
                    margin_pen = 6.0 * max(0.0, float(np.max(np.abs(q_cand))) - 2.30)
                    cost = (
                        float(np.linalg.norm(q_cand - SERVICE_ELBOW_UP_SEED)) * 1.5
                        + float(np.linalg.norm(q_cand - q_ref_arr)) * 0.25
                        + margin_pen
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_q = q_cand
            if best_q is not None:
                return np.clip(best_q, -3.140, 3.140)
    q_fb, _, _ = chain_bus.solve_pose_ik(
        SERVICE_ELBOW_UP_SEED,
        SERVICE_READY_POS_BUS.copy(),
        SERVICE_READY_ROT_BUS,
        max_iters=100,
    )
    return np.clip(q_fb, -3.140, 3.140)


def build_quintic_joint_rows(
    q_start: Sequence[float],
    grip_start: float,
    q_goal: Sequence[float],
    grip_goal: float,
    *,
    dt: float,
    peak_joint_speed_rad_s: float = 0.35,
    settle_steps: int = 20,
) -> List[List[float]]:
    """Build a C2 quintic joint-space trajectory preserving smooth reaction torques."""
    qa = np.clip(np.asarray(q_start, dtype=float).reshape(6), -3.140, 3.140)
    qb = np.clip(np.asarray(q_goal, dtype=float).reshape(6), -3.140, 3.140)
    max_dq = float(np.max(np.abs(qb - qa)))
    move_steps = max(
        40, int(math.ceil(1.875 * max_dq / max(peak_joint_speed_rad_s * dt, 1e-6)))
    )
    rows: List[List[float]] = []
    for i in range(1, move_steps + 1):
        tau = i / float(move_steps)
        s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
        qi = np.clip((1.0 - s) * qa + s * qb, -3.140, 3.140)
        gi = float(
            np.clip((1.0 - s) * float(grip_start) + s * float(grip_goal), 0.0, 1.0)
        )
        rows.append([*(float(v) for v in qi), gi])
    settle = [*(float(v) for v in qb), float(np.clip(grip_goal, 0.0, 1.0))]
    rows.extend([list(settle) for _ in range(max(0, int(settle_steps)))])
    return rows


def build_worksurface_transit_rows(
    chain_from: SerialChain,
    q_start: Sequence[float],
    grip_target: float,
    q_goal: Sequence[float],
    *,
    dt: float,
    retract_clearance_m: float = DEFAULT_RETRACT_CLEARANCE_M,
) -> List[List[float]]:
    """Retract along +Z of current worksurface to safe clearance, then quintic-transit to q_goal."""
    q0 = np.clip(np.asarray(q_start, dtype=float).reshape(6), -3.140, 3.140)
    grip = float(np.clip(grip_target, 0.0, 1.0))
    rows: List[List[float]] = []

    p0, r0 = chain_from.forward(q0)
    q_transit_start = q0
    if float(p0[2]) < float(retract_clearance_m) - 0.005:
        dz = float(retract_clearance_m) - float(p0[2])
        n_retract = max(15, int(math.ceil(dz / max(0.055 * dt, 1e-6))))
        q_cur = q0.copy()
        for i in range(1, n_retract + 1):
            frac = i / float(n_retract)
            p_step = p0 + np.array([0.0, 0.0, dz * frac], dtype=float)
            q_next, pe, re = chain_from.solve_pose_ik(q_cur, p_step, r0, max_iters=40)
            if pe > 0.008 or re > 0.06 or float(np.max(np.abs(q_next - q_cur))) > 0.25:
                break
            q_cur = np.clip(q_next, -3.140, 3.140)
            rows.append([*(float(v) for v in q_cur), grip])
        q_transit_start = q_cur

    rows.extend(
        build_quintic_joint_rows(
            q_transit_start,
            grip,
            q_goal,
            grip,
            dt=dt,
            peak_joint_speed_rad_s=0.35,
            settle_steps=20,
        )
    )
    return rows


def plan_clamp_roll_trim_trajectory(
    cap_chain: SerialChain,
    q_cap: np.ndarray,
    theta_err_rad: float,
    *,
    dt: float,
) -> Optional[Tuple[np.ndarray, List[np.ndarray], float]]:
    """Build a slow quintic capture-arm roll-trim sequence to zero out 1-DoF clamp-axis slip."""
    if abs(theta_err_rad) < math.radians(0.85) or abs(theta_err_rad) > math.radians(
        12.0
    ):
        return None
    p_grip, r_grip = cap_chain.forward(q_cap)
    z_grip = r_grip[:, 2]
    corr = -0.85 * theta_err_rad
    r_goal = orthonormalize(rotvec_to_matrix(corr * z_grip) @ r_grip)
    q_trim, pe, re = cap_chain.solve_pose_ik(q_cap, p_grip, r_goal, max_iters=100)
    if pe > 0.002 or re > 0.005:
        return None
    n_move = max(60, int(math.ceil(1.875 * abs(corr) / max(0.015 * dt, 1e-6))))
    q_seq: List[np.ndarray] = []
    for i in range(1, n_move + 1):
        tau = i / float(n_move)
        s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
        q_seq.append((1.0 - s) * q_cap + s * q_trim)
    q_seq.extend([q_trim.copy() for _ in range(25)])
    return q_trim, q_seq, math.degrees(corr)
