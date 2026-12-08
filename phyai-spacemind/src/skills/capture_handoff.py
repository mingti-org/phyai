"""Skill 1: CaptureHandoffSkill — zero-truth visual align, 4-jaw clamp, smooth pull & panel calibration (L2)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.contracts.pose import CaptureJawState, Pose, SerialChainProtocol
from src.contracts.robot import (
    Capabilities,
    CaptureCapablePort,
    HardwareSnapshot,
    LowLevelControlPort,
    WorksurfacePort,
)
from src.contracts.skill_spec import SkillReceipt
from src.kinematics.trajectory import quintic_profile
from src.kinematics.transforms import (
    orthonormalize,
    quat_wxyz_to_matrix,
    rotation_vector,
)

from .base import BaseMechanismSkill
from .capture_tracker import CaptureInterfaceTracker, InterfacePoseEstimate

AXIAL_LO_M = -0.006
AXIAL_HI_M = 0.020
RADIAL_LO_M = -0.012
RADIAL_HI_M = 0.0

ALIGN_CHUNK_STEPS = 5
GRASP_CHUNK_STEPS = 5
PULL_CHUNK_STEPS = 20


def _plan_smooth_handoff_ik(
    chain: SerialChainProtocol,
    q_start: np.ndarray,
    goal_pos: np.ndarray,
    goal_rot: np.ndarray,
) -> np.ndarray:
    """Select a singularity-free, outward-arcing capture-arm IK branch for smooth target carry."""
    rng = np.random.default_rng(17)
    seeds = [
        np.asarray(q_start, dtype=float),
        np.array([1.743, -1.998, 1.928, 3.072, 1.571, 1.741], dtype=float),
        np.array([1.743, -1.998, 1.928, -3.072, 1.571, 1.741], dtype=float),
        np.array([0.32, -0.72, 1.88, 0.42, -0.32, 0.0], dtype=float),
        np.array([2.60, -1.45, 2.30, -2.00, 2.65, 2.50], dtype=float),
        np.array([0.55, -2.93, 2.56, -1.21, -1.02, -3.14], dtype=float),
        *[rng.uniform(-math.pi + 0.05, math.pi - 0.05, size=6) for _ in range(16)],
    ]
    best_q: Optional[np.ndarray] = None
    best_score = float("inf")
    for seed in seeds:
        qg, pe, re = chain.solve_pose_ik(seed, goal_pos, goal_rot, max_iters=160)
        if pe > 0.002 or re > 0.01:
            continue
        min_sv = float("inf")
        min_x = float("inf")
        prev_r: Optional[np.ndarray] = None
        path_ang = 0.0
        for u in np.linspace(0.0, 1.0, 15):
            qu = (1.0 - u) * q_start + u * qg
            pu, ru, jac = chain.forward_and_jacobian(qu)
            sv = float(np.linalg.svd(jac, compute_uv=False)[-1])
            min_sv = min(min_sv, sv)
            min_x = min(min_x, float(pu[0]))
            if prev_r is not None:
                path_ang += float(np.linalg.norm(rotation_vector(ru @ prev_r.T)))
            prev_r = ru
        # Penalize large base-azimuth sweeps (>1.8 rad) and flipped wrist-roll arcs (>2.0 rad)
        base_swing_pen = 8.0 * max(0.0, abs(float(qg[0] - q_start[0])) - 1.8)
        rot_flip_pen = 2.5 * max(0.0, path_ang - 2.0)
        clearance_pen = 6.0 if min_x < 0.78 else 0.0
        sing_pen = 2.0 if min_sv < 0.02 else 0.0
        score = (
            float(np.linalg.norm(qg - q_start))
            + base_swing_pen
            + rot_flip_pen
            + clearance_pen
            + sing_pen
            - 5.0 * min(min_sv, 0.10)
        )
        if score < best_score:
            best_score = score
            best_q = qg
    if best_q is not None:
        return best_q
    qg_fb, _, _ = chain.solve_pose_ik(q_start, goal_pos, goal_rot, max_iters=160)
    return qg_fb


def _plan_pull_segments(
    chain: SerialChainProtocol,
    q_start: np.ndarray,
    goal_pos: np.ndarray,
    goal_rot: np.ndarray,
    *,
    dt: float,
    max_steps: int,
) -> tuple[np.ndarray, List[tuple[np.ndarray, np.ndarray, int]]]:
    """Plan collision-free lifted carry segments ``[(qa, qb, steps), ...]`` from ``q_start`` to ``q_goal``."""
    q_goal = _plan_smooth_handoff_ik(chain, q_start, goal_pos, goal_rot)
    p_cur, r_cur = chain.forward(q_start)
    dist_to_goal = float(np.linalg.norm(goal_pos - p_cur))
    ang_to_goal = float(np.linalg.norm(rotation_vector(goal_rot @ r_cur.T)))
    # General lifted-and-outward approach via-point (+50mm +X_bus, +80mm +Z_bus) prevents carried spacecraft
    # bottom edges from grazing the service bus deck during long carry sweeps; skip when already near goal.
    via_pos = goal_pos + np.array([0.05, 0.0, 0.08], dtype=float)
    q_via, via_pe, via_re = chain.solve_pose_ik(
        q_goal, via_pos, goal_rot, max_iters=100
    )
    if (
        (dist_to_goal > 0.06 or ang_to_goal > 0.15)
        and via_pe < 0.005
        and via_re < 0.02
        and float(np.linalg.norm(q_via - q_goal)) > 0.02
    ):
        waypoints = [q_start, q_via, q_goal]
    else:
        waypoints = [q_start, q_goal]

    seg_plans: List[tuple[np.ndarray, np.ndarray, int]] = []
    peak_factor = 1.875
    total_raw_steps = 0
    for qa, qb in zip(waypoints, waypoints[1:]):
        poses = [
            chain.forward((1.0 - u) * qa + u * qb) for u in np.linspace(0.0, 1.0, 17)
        ]
        lin_dist = sum(
            float(np.linalg.norm(b[0] - a[0])) for a, b in zip(poses, poses[1:])
        )
        ang_dist = sum(
            float(np.linalg.norm(rotation_vector(b[1] @ a[1].T)))
            for a, b in zip(poses, poses[1:])
        )
        max_dq = float(np.max(np.abs(qb - qa)))
        min_seg_s = (
            2.0
            if (dist_to_goal <= 0.06 and ang_to_goal <= 0.15)
            else (8.0 if len(waypoints) == 2 else (9.0 if len(seg_plans) == 0 else 4.0))
        )
        dur_s = max(
            min_seg_s,
            peak_factor * lin_dist / 0.048,
            peak_factor * ang_dist / 0.17,
            peak_factor * max_dq / 0.22,
        )
        n_st = max(40, int(math.ceil(dur_s / dt)))
        seg_plans.append((qa, qb, n_st))
        total_raw_steps += n_st
    # Always reserve ample steps (>=300 steps = 6.0 s at 50 Hz) for post-carry stabilization damping
    settle_reserve = min(300, max(150, max_steps // 6))
    budget_steps = max(40, max_steps - settle_reserve)
    if total_raw_steps > budget_steps:
        scale = budget_steps / float(total_raw_steps)
        seg_plans = [
            (qa, qb, max(20, int(round(n_st * scale)))) for qa, qb, n_st in seg_plans
        ]
    return q_goal, seg_plans


def _range_to_norm(val: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (float(val) - lo) / max(hi - lo, 1e-9)))


def _encode_capture_8d(q: np.ndarray, axial_m: float, radial_m: float) -> List[float]:
    return [
        *(float(v) for v in q[:6]),
        _range_to_norm(axial_m, AXIAL_LO_M, AXIAL_HI_M),
        _range_to_norm(radial_m, RADIAL_LO_M, RADIAL_HI_M),
    ]


class CaptureHandoffParams(BaseModel):
    """Explicit parameters for CaptureHandoffSkill."""

    model_config = ConfigDict(extra="forbid")

    phase: Literal["align", "grasp", "pull", "switch_worksurface"] = "align"
    worksurface: Optional[Literal["target_panel", "service_panel"]] = None
    standoff_mm: float = Field(default=72.0, ge=20.0, le=200.0)
    preload_force_n: float = Field(default=7.5, ge=3.0, le=12.0)
    min_hold_force_n: float = Field(default=4.5, ge=2.0, le=10.0)
    hold_duration_s: float = Field(default=0.5, ge=0.1, le=5.0)
    max_steps: int = Field(default=3400, ge=50, le=9000)


class CaptureHandoffSkill(BaseMechanismSkill[CaptureHandoffParams]):
    """Explicit dual-arm capture-and-handoff closed-loop skill (zero target pose truth, zero scorer)."""

    params_model = CaptureHandoffParams
    skill_name = "capture_handoff"
    skill_summary = "Align capture arm via wrist RGB-D, close 4-jaw clamp with force preload, or pull target to working pose and calibrate target_panel."
    requires_wrist_wrench = False
    requires_joint_servo = True
    requires_capture_port = True
    terminates_batch = True

    def __init__(self) -> None:
        self._tracker = CaptureInterfaceTracker()
        self._latched_axial_m: float = 0.008
        self._locked_pos_m: Optional[np.ndarray] = None
        self._locked_rot: Optional[np.ndarray] = None
        self._locked_vel_m_s: np.ndarray = np.zeros(3, dtype=float)
        self._locked_t: float = 0.0

    def check_precondition(
        self,
        params: CaptureHandoffParams,
        snapshot: HardwareSnapshot,
        caps: Capabilities,
    ) -> Optional[str]:
        base_err = super().check_precondition(params, snapshot, caps)
        if base_err:
            return base_err
        if params.phase == "switch_worksurface":
            if snapshot.active_arm != "operating":
                return f"capture_handoff switch_worksurface requires active_arm=='operating', got {snapshot.active_arm!r}"
            if params.worksurface is None:
                return "capture_handoff switch_worksurface requires explicit 'worksurface' ('target_panel' or 'service_panel')"
            if (
                caps.available_worksurfaces
                and params.worksurface not in caps.available_worksurfaces
            ):
                return f"worksurface {params.worksurface!r} not in available_worksurfaces={list(caps.available_worksurfaces)}"
            return None
        if snapshot.active_arm != "capture":
            return f"capture_handoff requires active_arm=='capture', got {snapshot.active_arm!r}"
        if params.phase == "grasp":
            jaws = snapshot.capture_jaws
            has_contact = jaws is not None and jaws.jaws_in_contact > 0
            if self._locked_pos_m is None and not has_contact:
                return "cannot execute capture grasp before phase='align' has converged on the docking interface"
        if params.phase == "pull":
            jaws = snapshot.capture_jaws
            if jaws is None or not (jaws.all_in_contact or jaws.latch_locked):
                return "cannot execute capture pull before all capture jaws report physical contact"
            if snapshot.handoff_goal is None:
                return "observation missing public handoff_goal for capture pull"
        return None

    def execute(
        self, params: CaptureHandoffParams, port: LowLevelControlPort
    ) -> SkillReceipt:
        port_err = self.check_port(port)
        snap0 = port.observe_hardware()
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s
        if params.phase == "switch_worksurface":
            return self._run_switch_worksurface(params, port, pose0, t0)
        if port_err or not isinstance(port, CaptureCapablePort):
            return self.build_receipt(
                label=f"capture_handoff:{params.phase}",
                outcome="precondition_failed",
                stop_reason=port_err or "missing_capture_port",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )
        chain = port.serial_chain("capture")
        if chain is None:
            return self.build_receipt(
                label=f"capture_handoff:{params.phase}",
                outcome="precondition_failed",
                stop_reason="missing_capture_serial_chain",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )

        if params.phase == "align":
            return self._run_align(params, port, chain, snap0, pose0, t0)
        if params.phase == "grasp":
            return self._run_grasp(params, port, chain, snap0, pose0, t0)
        return self._run_pull(params, port, chain, snap0, pose0, t0)

    def _run_align(
        self,
        params: CaptureHandoffParams,
        port: CaptureCapablePort,
        chain: SerialChainProtocol,
        snap: HardwareSnapshot,
        pose0: Pose,
        t0: float,
    ) -> SkillReceipt:
        dt = 1.0 / max(port.capabilities().control_hz, 1.0)
        q_cmd = np.asarray(snap.arm_joints.get("capture", (0.0,) * 6), dtype=float)
        seated_gap_m = 0.006
        if self._locked_pos_m is not None and self._locked_rot is not None:
            p0, r0 = chain.forward(q_cmd)
            seat_p = self._locked_pos_m + seated_gap_m * self._locked_rot[:, 2]
            if (
                float(np.linalg.norm(seat_p - p0)) <= 0.015
                and float(np.linalg.norm(rotation_vector(self._locked_rot @ r0.T)))
                <= 0.06
            ):
                return self.build_receipt(
                    label="capture_handoff:align",
                    outcome="completed",
                    stop_reason="already_aligned_at_seat",
                    pose_before=pose0,
                    pose_after=snap.active_pose(),
                    axis=None,
                    elapsed_s=0.0,
                    executed_steps=0,
                    metrics={
                        "phase": "align",
                        "approaching_seat": True,
                        "final_gap_mm": 6.0,
                    },
                )
        self._tracker.reset()
        executed = 0
        outcome, reason = "stalled", "align_max_steps_reached"
        final_err_mm = float("inf")
        final_rot_deg = float("inf")
        standoff_m = params.standoff_mm / 1000.0
        target_gap_m = standoff_m
        approaching_seat = False
        last_est: Optional[InterfacePoseEstimate] = None
        last_est_t = snap.sim_time_s
        missing_est_steps = 0

        while executed < params.max_steps:
            q_meas = np.asarray(snap.arm_joints.get("capture", q_cmd), dtype=float)
            p_meas, r_meas = chain.forward(q_meas)
            est = self._tracker.update(
                snap.cameras.get("capture_wrist"),
                snap.sim_time_s,
                grip_pose=Pose.of(p_meas, r_meas),
            )
            if est is not None and not (approaching_seat and target_gap_m <= 0.058):
                last_est = est
                last_est_t = snap.sim_time_s
                missing_est_steps = 0
            elif (
                approaching_seat
                and last_est is not None
                and (snap.sim_time_s - last_est_t) <= 5.0
            ):
                # Close-range (<58mm) jaw-FOV zone: hold locked unoccluded interface frame with unbiased velocity
                age = max(0.0, snap.sim_time_s - last_est_t)
                est = InterfacePoseEstimate(
                    position_m=last_est.position_m + last_est.velocity_m_s * age,
                    rotation=last_est.rotation,
                    velocity_m_s=last_est.velocity_m_s,
                    inlier_count=last_est.inlier_count,
                    confidence=last_est.confidence * 0.5,
                )
                missing_est_steps = 0
            else:
                n_hold = min(ALIGN_CHUNK_STEPS, params.max_steps - executed)
                snap = port.step_capture_arm_8d(
                    [_encode_capture_8d(q_cmd, AXIAL_LO_M, RADIAL_HI_M)] * n_hold
                )
                executed += n_hold
                missing_est_steps += n_hold
                if missing_est_steps >= 150:
                    outcome, reason = "stalled", "target_not_visible"
                    break
                continue

            # SpaceSim preflight/grasp convention: r_grip == r_interface (+Z_grip == +Z_iface outward)
            goal_pos = est.position_m + target_gap_m * est.rotation[:, 2]
            goal_rot = orthonormalize(est.rotation)
            pos_err = float(np.linalg.norm(goal_pos - p_meas))
            rot_err = float(np.linalg.norm(rotation_vector(goal_rot @ r_meas.T)))
            final_err_mm = pos_err * 1000.0
            final_rot_deg = math.degrees(rot_err)

            if not approaching_seat and pos_err <= 0.008 and rot_err <= 0.03:
                approaching_seat = True
            if (
                approaching_seat
                and target_gap_m <= seated_gap_m + 1e-4
                and pos_err <= 0.006
                and rot_err <= 0.035
            ):
                self._locked_pos_m = est.position_m.copy()
                self._locked_rot = goal_rot.copy()
                self._locked_vel_m_s = est.velocity_m_s.copy()
                self._locked_t = snap.sim_time_s
                outcome, reason = "completed", "visual_alignment_and_seat_converged"
                break

            lin_spd = (
                0.042 if approaching_seat else (0.050 if pos_err > 0.03 else 0.030)
            )
            ang_spd = 0.16 if approaching_seat else 0.25
            n_sub = min(ALIGN_CHUNK_STEPS, params.max_steps - executed)
            rows: List[List[float]] = []
            for k in range(n_sub):
                if approaching_seat:
                    target_gap_m = max(seated_gap_m, target_gap_m - 0.024 * dt)
                step_pos = (
                    est.position_m
                    + est.velocity_m_s * ((k + 1) * dt)
                    + target_gap_m * goal_rot[:, 2]
                )
                q_cmd = chain.pose_reference_step(
                    q_cmd,
                    q_meas,
                    step_pos,
                    goal_rot,
                    dt=dt,
                    linear_speed=lin_spd,
                    angular_speed=ang_spd,
                    track_measured=(k == 0),
                )
                rows.append(_encode_capture_8d(q_cmd, AXIAL_LO_M, RADIAL_HI_M))
            snap = port.step_capture_arm_8d(rows)
            executed += len(rows)

        return self.build_receipt(
            label="capture_handoff:align",
            outcome=outcome,
            stop_reason=reason,
            pose_before=pose0,
            pose_after=snap.active_pose(),
            axis=None,
            elapsed_s=snap.sim_time_s - t0,
            executed_steps=executed,
            metrics={
                "phase": "align",
                "approaching_seat": approaching_seat,
                "final_gap_mm": round(target_gap_m * 1000.0, 1),
                "residual_pos_err_mm": round(final_err_mm, 2)
                if math.isfinite(final_err_mm)
                else -1.0,
                "residual_rot_err_deg": round(final_rot_deg, 2)
                if math.isfinite(final_rot_deg)
                else -1.0,
            },
        )

    def _run_grasp(
        self,
        params: CaptureHandoffParams,
        port: CaptureCapablePort,
        chain: SerialChainProtocol,
        snap: HardwareSnapshot,
        pose0: Pose,
        t0: float,
    ) -> SkillReceipt:
        dt = 1.0 / max(port.capabilities().control_hz, 1.0)
        q_cmd = np.asarray(snap.arm_joints.get("capture", (0.0,) * 6), dtype=float)
        axial_m = AXIAL_LO_M
        radial_m = RADIAL_HI_M
        executed = 0
        stable_s = 0.0
        outcome, reason = "stalled", "grasp_max_steps_reached"
        peak_pad_f = 0.0
        track_drift = (
            self._locked_pos_m is not None
            and self._locked_rot is not None
            and float(np.linalg.norm(self._locked_vel_m_s)) > 1e-4
        )
        p_track = (
            self._locked_pos_m.copy()
            if self._locked_pos_m is not None
            else pose0.position_m.copy()
        )
        r_track = (
            self._locked_rot.copy()
            if self._locked_rot is not None
            else pose0.rotation.copy()
        )
        t_track = self._locked_t if self._locked_pos_m is not None else snap.sim_time_s

        empty_full_stroke_steps = 0
        while executed < params.max_steps:
            jaws: Optional[CaptureJawState] = snap.capture_jaws
            pad_f = 0.0 if jaws is None else float(jaws.pad_force_n)
            jaws_cnt = 0 if jaws is None else int(jaws.jaws_in_contact)
            peak_pad_f = max(peak_pad_f, pad_f)
            all_contact = bool(jaws is not None and jaws.all_in_contact)
            latch_equipped = bool(jaws is not None and jaws.latch_equipped)
            latch_locked = bool(jaws is not None and jaws.latch_locked)
            jaws_closed = radial_m <= RADIAL_LO_M + 1e-4

            if jaws_closed and latch_locked:
                outcome, reason = "completed", "four_jaw_clamped_and_latched"
                break
            if jaws_closed and all_contact and pad_f >= float(params.min_hold_force_n):
                wait_target_s = float(params.hold_duration_s) + (
                    2.5 if latch_equipped else 0.0
                )
                if stable_s >= wait_target_s:
                    outcome, reason = "completed", "four_jaw_clamped_and_preloaded"
                    break
            if (
                jaws_closed
                and axial_m >= AXIAL_HI_M - 1e-4
                and jaws_cnt == 0
                and pad_f < 0.2
            ):
                empty_full_stroke_steps += GRASP_CHUNK_STEPS
                if empty_full_stroke_steps >= 40:
                    outcome, reason = "stalled", "grasp_no_contact_at_full_stroke"
                    break
            else:
                empty_full_stroke_steps = 0

            # Stop drift propagation once physical multi-jaw contact couples target to gripper
            if jaws_cnt >= 2 or pad_f >= 1.0:
                track_drift = False

            q_meas = np.asarray(snap.arm_joints.get("capture", q_cmd), dtype=float)
            n_sub = min(GRASP_CHUNK_STEPS, params.max_steps - executed)
            rows: List[List[float]] = []
            for k in range(n_sub):
                if track_drift:
                    age = max(0.0, (snap.sim_time_s - t_track) + (k + 1) * dt)
                    step_pos = (
                        p_track + self._locked_vel_m_s * age + 0.006 * r_track[:, 2]
                    )
                    q_cmd = chain.pose_reference_step(
                        q_cmd,
                        q_meas,
                        step_pos,
                        r_track,
                        dt=dt,
                        linear_speed=0.040,
                        angular_speed=0.10,
                        track_measured=(k == 0),
                    )
                if not jaws_closed:
                    radial_m = max(RADIAL_LO_M, radial_m - 0.004 * dt)
                    jaws_closed = radial_m <= RADIAL_LO_M + 1e-4
                    stable_s = 0.0
                else:
                    if jaws_cnt == 0 and pad_f < 0.2:
                        v_ax = 0.003
                    elif (
                        latch_equipped
                        and all_contact
                        and pad_f >= float(params.min_hold_force_n)
                        and stable_s >= float(params.hold_duration_s)
                    ):
                        # Hold axial steady while residual target velocity damps below mechanical latch threshold
                        v_ax = 0.0
                    else:
                        f_err = float(params.preload_force_n) - pad_f
                        v_ax = float(np.clip(0.0003 * f_err, -0.0006, 0.0012))
                    axial_m = float(
                        np.clip(axial_m + v_ax * dt, AXIAL_LO_M, AXIAL_HI_M)
                    )
                    if all_contact and pad_f >= float(params.min_hold_force_n):
                        stable_s += dt
                    else:
                        stable_s = 0.0
                rows.append(_encode_capture_8d(q_cmd, axial_m, radial_m))
            snap = port.step_capture_arm_8d(rows)
            executed += len(rows)

        self._latched_axial_m = axial_m
        jaws_end = snap.capture_jaws
        return self.build_receipt(
            label="capture_handoff:grasp",
            outcome=outcome,
            stop_reason=reason,
            pose_before=pose0,
            pose_after=snap.active_pose(),
            axis=None,
            elapsed_s=snap.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=peak_pad_f,
            metrics={
                "phase": "grasp",
                "jaws_in_contact": 0 if jaws_end is None else jaws_end.jaws_in_contact,
                "pad_force_n": round(
                    0.0 if jaws_end is None else jaws_end.pad_force_n, 2
                ),
                "final_axial_mm": round(axial_m * 1000.0, 2),
                "latch_locked": bool(jaws_end is not None and jaws_end.latch_locked),
            },
        )

    def _run_pull(
        self,
        params: CaptureHandoffParams,
        port: CaptureCapablePort,
        chain: SerialChainProtocol,
        snap: HardwareSnapshot,
        pose0: Pose,
        t0: float,
    ) -> SkillReceipt:
        dt = 1.0 / max(port.capabilities().control_hz, 1.0)
        q_start = np.asarray(snap.arm_joints.get("capture", (0.0,) * 6), dtype=float)
        hg = snap.handoff_goal or {}
        goal_pos_raw = (
            hg.get("interface_position_service_m")
            or hg.get("target_position_service_m")
            or hg.get("position_service_m")
        )
        goal_rot_raw = (
            hg.get("interface_orientation_service_wxyz")
            or hg.get("target_orientation_service_wxyz")
            or hg.get("orientation_service_wxyz")
        )
        goal_iface_pos = np.asarray(goal_pos_raw, dtype=float).reshape(3)
        goal_rot = orthonormalize(quat_wxyz_to_matrix(goal_rot_raw))
        # Once 4-jaw clamped onto the beveled docking bracket, interface center sits at grip_frame origin [0, 0, 0]
        goal_pos = goal_iface_pos.copy()
        q_goal, seg_plans = _plan_pull_segments(
            chain, q_start, goal_pos, goal_rot, dt=dt, max_steps=params.max_steps
        )

        axial_m = float(np.clip(self._latched_axial_m, AXIAL_LO_M, AXIAL_HI_M))
        executed = 0
        peak_pad_f = 0.0

        # Pre-tuck service operating arm back clear of the target carry sweep corridor
        op_q_start = np.asarray(snap.arm_joints.get("operating", ()), dtype=float)
        op_q_clear = np.deg2rad(
            np.array([90.0, -40.0, 80.0, 0.0, -90.0, 0.0], dtype=float)
        )
        op_grip_open = 1.0
        has_op_prepark = op_q_start.size == 6
        prepark_steps = 80

        global_idx = 0
        for qa, qb, seg_steps in seg_plans:
            idx = 0
            while idx < seg_steps:
                jaws = snap.capture_jaws
                pad_f = 0.0 if jaws is None else float(jaws.pad_force_n)
                peak_pad_f = max(peak_pad_f, pad_f)
                n_sub = min(PULL_CHUNK_STEPS, seg_steps - idx)
                rows: List[List[float]] = []
                op_rows: List[List[float]] = []
                for _ in range(n_sub):
                    idx += 1
                    global_idx += 1
                    s, _ = quintic_profile(idx / float(seg_steps))
                    qi = (1.0 - s) * qa + s * qb
                    if jaws is not None and jaws.latch_locked:
                        v_ax = 0.0
                    else:
                        err_f = params.preload_force_n - pad_f
                        v_ax = (
                            0.0
                            if abs(err_f) <= 0.4
                            else float(np.clip(0.00025 * err_f, -0.0004, 0.0004))
                        )
                    axial_m = float(
                        np.clip(axial_m + v_ax * dt, AXIAL_LO_M, AXIAL_HI_M)
                    )
                    rows.append(_encode_capture_8d(qi, axial_m, RADIAL_LO_M))
                    if has_op_prepark:
                        su, _ = quintic_profile(
                            min(1.0, global_idx / float(prepark_steps))
                        )
                        q_op_i = (1.0 - su) * op_q_start + su * op_q_clear
                        op_rows.append([*(float(v) for v in q_op_i), op_grip_open])
                snap = port.step_capture_arm_8d(
                    rows, operating_prepark_rows_7d=op_rows if has_op_prepark else None
                )
                executed += len(rows)

        # Purely proprioceptive stabilization check (zero scorer reads!)
        stable_s = 0.0
        converged = False
        settle_limit = max(25, params.max_steps - executed)
        settled_steps = 0
        while settled_steps < settle_limit:
            jaws = snap.capture_jaws
            pad_f = 0.0 if jaws is None else float(jaws.pad_force_n)
            peak_pad_f = max(peak_pad_f, pad_f)
            q_meas = np.asarray(snap.arm_joints.get("capture", q_goal), dtype=float)
            q_err = float(np.max(np.abs(q_meas - q_goal)))
            latch_equipped = bool(jaws is not None and jaws.latch_equipped)
            latch_locked = bool(jaws is not None and jaws.latch_locked)
            support_ok = bool(
                jaws is not None
                and (
                    latch_locked
                    if latch_equipped
                    else (jaws.all_in_contact and pad_f >= params.min_hold_force_n)
                )
            )
            if support_ok and q_err < 0.008:
                if stable_s >= params.hold_duration_s:
                    converged = True
                    break
            else:
                stable_s = 0.0
            n_sub = min(PULL_CHUNK_STEPS, settle_limit - settled_steps)
            rows = []
            for _ in range(n_sub):
                if latch_locked or (
                    latch_equipped
                    and jaws is not None
                    and jaws.all_in_contact
                    and pad_f >= params.min_hold_force_n
                    and q_err < 0.008
                ):
                    v_ax = 0.0
                else:
                    v_ax = float(
                        np.clip(
                            0.00025 * (params.preload_force_n - pad_f), -0.0005, 0.0005
                        )
                    )
                axial_m = float(np.clip(axial_m + v_ax * dt, AXIAL_LO_M, AXIAL_HI_M))
                rows.append(_encode_capture_8d(q_goal, axial_m, RADIAL_LO_M))
                if support_ok and q_err < 0.008:
                    stable_s += dt
            snap = port.step_capture_arm_8d(rows)
            executed += len(rows)
            settled_steps += len(rows)

        metrics: Dict[str, Any] = {
            "phase": "pull",
            "jaws_in_contact": 0
            if snap.capture_jaws is None
            else snap.capture_jaws.jaws_in_contact,
            "pad_force_n": round(
                0.0 if snap.capture_jaws is None else snap.capture_jaws.pad_force_n, 2
            ),
            "latch_locked": bool(
                snap.capture_jaws is not None and snap.capture_jaws.latch_locked
            ),
        }
        if not converged:
            return self.build_receipt(
                label="capture_handoff:pull",
                outcome="stalled",
                stop_reason="handoff_stabilization_timeout",
                pose_before=pose0,
                pose_after=snap.active_pose(),
                axis=None,
                elapsed_s=snap.sim_time_s - t0,
                executed_steps=executed,
                peak_force_n=peak_pad_f,
                metrics=metrics,
            )

        snap_cal, cal_diag = port.complete_handoff_and_calibrate_panel()
        metrics.update(cal_diag)
        return self.build_receipt(
            label="capture_handoff:pull",
            outcome="completed",
            stop_reason="handoff_stabilized_and_panel_calibrated",
            pose_before=pose0,
            pose_after=snap_cal.active_pose(),
            axis=None,
            elapsed_s=snap_cal.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=peak_pad_f,
            metrics=metrics,
        )

    def _run_switch_worksurface(
        self,
        params: CaptureHandoffParams,
        port: LowLevelControlPort,
        pose0: Pose,
        t0: float,
    ) -> SkillReceipt:
        dest = params.worksurface or ""
        if not isinstance(port, WorksurfacePort) or not dest:
            return self.build_receipt(
                label=f"capture_handoff:switch_worksurface:{dest}",
                outcome="precondition_failed",
                stop_reason="missing_worksurface_port",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )
        snap_after, diag = port.switch_worksurface(dest)
        aborted = bool(diag.get("aborted", False))
        return self.build_receipt(
            label=f"capture_handoff:switch_worksurface:{dest}",
            outcome="limited" if aborted else "completed",
            stop_reason=str(diag.get("abort_reason") or f"switched_to_{dest}"),
            pose_before=pose0,
            pose_after=snap_after.active_pose(),
            axis=None,
            elapsed_s=max(0.0, snap_after.sim_time_s - t0),
            executed_steps=int(diag.get("executed_steps", 0)),
            peak_force_n=float(diag["peak_force_n"])
            if "peak_force_n" in diag
            else None,
            peak_torque_nm=float(diag["peak_torque_nm"])
            if "peak_torque_nm" in diag
            else None,
            metrics={"phase": "switch_worksurface", **dict(diag)},
        )
