"""Skill 3: LinearPullPushSkill — compliant axial push/pull with orthogonal wrench relief (L2)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.robot import LowLevelControlPort
from src.contracts.skill_spec import SkillReceipt
from src.kinematics.transforms import axis_angle_to_matrix, rotation_vector

from .base import BaseMechanismSkill
from .compliance import (
    WrenchMonitor,
    WrenchTare,
    admittance_twist,
    detect_grip_slip,
    direction_to_unit_axis,
    unload_wrench_in_place,
)


class LinearPullPushParams(BaseModel):
    """Explicit parameters for compliant axial push/pull (zero hardcoded fixture stroke)."""

    model_config = ConfigDict(extra="forbid")

    direction: Optional[str] = None
    axis: Optional[Tuple[float, float, float]] = None
    max_distance_mm: float = Field(gt=0.0, le=220.0)
    speed_mm_s: float = Field(default=18.0, gt=1.0, le=80.0)
    axial_force_limit_n: float = Field(default=42.0, gt=1.0, le=65.0)
    torque_limit_nm: float = Field(default=8.0, gt=0.1, le=12.0)
    stall_window_s: float = Field(default=0.45, ge=0.1, le=3.0)
    stall_min_progress_mm: float = Field(default=0.8, ge=0.1, le=10.0)
    monitor_grip_slip: bool = True

    @model_validator(mode="after")
    def _require_direction_or_axis(self) -> "LinearPullPushParams":
        if not self.direction and self.axis is None:
            raise ValueError("linear_pull_push requires either 'direction' or 'axis'")
        return self


class LinearPullPushSkill(BaseMechanismSkill[LinearPullPushParams]):
    """Generic compliant linear pull/push along any axis with lateral/moment relief."""

    params_model = LinearPullPushParams
    skill_name = "linear_pull_push"
    skill_summary = "Push or pull smoothly along an axis with lateral/moment compliance, stopping on target distance, force limit, stall, or grip slip."
    requires_wrist_wrench = True
    requires_joint_servo = True
    terminates_batch = True

    @staticmethod
    def _advance_compliant_reference(
        pose0_pos: np.ndarray,
        pose0_rot: np.ndarray,
        p_ref: np.ndarray,
        r_ref: np.ndarray,
        axis: np.ndarray,
        speed_m_s: float,
        f_net: np.ndarray,
        t_net: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute bounded orthogonal-compliant position & rotation reference step."""
        f_orth = f_net - float(np.dot(f_net, axis)) * axis
        v_comp, w_comp = admittance_twist(
            f_orth,
            t_net,
            force_gain_m_s_per_n=0.0032,
            torque_gain_rad_s_per_nm=0.10,
            force_deadband_n=0.6,
            torque_deadband_nm=0.06,
            max_lin_m_s=0.024,
            max_ang_rad_s=0.10,
        )
        lat_vec = (p_ref - pose0_pos) - float(np.dot(p_ref - pose0_pos, axis)) * axis
        lat_spring = 0.65 if float(np.linalg.norm(f_orth)) > 1.5 else 1.4
        v_cmd = axis * speed_m_s + v_comp - lat_spring * lat_vec
        p_next = p_ref + v_cmd * dt
        along_ref = float(np.dot(p_next - pose0_pos, axis))
        lat_next = (p_next - pose0_pos) - along_ref * axis
        lat_norm = float(np.linalg.norm(lat_next))
        if lat_norm > 0.028:
            p_next = pose0_pos + along_ref * axis + lat_next * (0.028 / lat_norm)

        rot_err_vec = rotation_vector(r_ref @ pose0_rot.T)
        rot_spring = 0.9 if float(np.linalg.norm(t_net)) > 0.15 else 1.6
        w_eff = w_comp - rot_spring * rot_err_vec
        w_norm = float(np.linalg.norm(w_eff))
        r_next = r_ref
        if w_norm > 1e-6:
            r_cand = axis_angle_to_matrix(w_eff / w_norm, w_norm * dt) @ r_ref
            cand_vec = rotation_vector(r_cand @ pose0_rot.T)
            cand_ang = float(np.linalg.norm(cand_vec))
            if cand_ang > 0.12:
                r_cand = axis_angle_to_matrix(cand_vec / cand_ang, 0.12) @ pose0_rot
            r_next = r_cand
        return p_next, r_next, v_cmd, w_eff

    def execute(
        self, params: LinearPullPushParams, port: LowLevelControlPort
    ) -> SkillReceipt:
        snap0 = port.observe_hardware(cameras=())
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s
        axis = direction_to_unit_axis(
            params.direction, params.axis, self._direction_table
        )
        chain = port.serial_chain()
        q_ref = np.asarray(snap0.arm_joints.get(snap0.active_arm, ()), dtype=float)
        if chain is None or q_ref.size != chain.dof:
            return self.build_receipt(
                label=f"linear_pull_push {params.direction or 'axis'}",
                outcome="precondition_failed",
                stop_reason="missing_serial_chain"
                if chain is None
                else "missing_joint_state",
                pose_before=pose0,
                pose_after=pose0,
                axis=axis,
                elapsed_s=0.0,
                executed_steps=0,
            )

        caps = port.capabilities()
        dt = 1.0 / max(caps.control_hz, 1.0)

        tare = WrenchTare.from_window(snap0.wrist_wrench)
        monitor = WrenchMonitor(tare)
        initial_opening = snap0.active_gripper().opening_m
        empty_band = caps.arm_spec().gripper_empty_band_m or 0.003

        target_dist_m = params.max_distance_mm / 1000.0
        speed_m_s = params.speed_mm_s / 1000.0
        max_steps = max(
            20, int(math.ceil((target_dist_m / max(speed_m_s, 1e-4) + 2.0) / dt))
        )
        stall_steps = max(5, int(round(params.stall_window_s / dt)))

        p_ref = pose0.position_m.copy()
        r_ref = pose0.rotation.copy()
        floor_z = (
            float(caps.table_z_m) + float(caps.floor_above_table_m or 0.0)
            if caps.has_table and caps.table_z_m is not None
            else None
        )
        ceiling_z = (
            float(caps.table_z_m) + float(caps.ceiling_above_table_m)
            if caps.has_table
            and caps.table_z_m is not None
            and caps.ceiling_above_table_m is not None
            else None
        )
        progress_history: list[float] = []
        executed = 0
        outcome, stop_reason = "completed", "target_reached"
        snap = snap0

        for _ in range(max_steps):
            f_net, t_net = monitor.update(snap.wrist_wrench)
            if params.monitor_grip_slip and detect_grip_slip(
                initial_opening, snap.active_gripper(), empty_band_m=empty_band
            ):
                outcome, stop_reason = "grip_lost", "jaw_slip"
                break
            axial_opposing = float(-np.dot(f_net, axis))
            if (
                axial_opposing >= params.axial_force_limit_n
                or float(np.linalg.norm(f_net)) >= params.axial_force_limit_n * 1.25
            ):
                outcome, stop_reason = "force_limited", "axial_force_limit"
                break
            if float(np.linalg.norm(t_net)) >= params.torque_limit_nm:
                outcome, stop_reason = "force_limited", "torque_limit"
                break

            cur_pose = snap.active_pose()
            along_m = float(np.dot(cur_pose.position_m - pose0.position_m, axis))
            if along_m >= target_dist_m - 0.001:
                outcome, stop_reason = "completed", "target_reached"
                break
            progress_history.append(along_m)
            if len(progress_history) >= stall_steps:
                delta_mm = (
                    progress_history[-1] - progress_history[-stall_steps]
                ) * 1000.0
                if delta_mm < params.stall_min_progress_mm and axial_opposing >= 3.0:
                    outcome, stop_reason = "stalled", "hard_stop_stall"
                    break

            p_ref, r_ref, v_cmd, w_eff = self._advance_compliant_reference(
                pose0.position_m,
                pose0.rotation,
                p_ref,
                r_ref,
                axis,
                speed_m_s,
                f_net,
                t_net,
                dt,
            )
            # Axial anti-windup: keep p_ref within 15 mm of actual TCP along pull/push axis
            along_ref_m = float(np.dot(p_ref - pose0.position_m, axis))
            along_clamped_m = float(
                np.clip(along_ref_m, along_m - 0.005, along_m + 0.015)
            )
            if abs(along_clamped_m - along_ref_m) > 1e-6:
                p_ref = p_ref + (along_clamped_m - along_ref_m) * axis
            if (
                floor_z is not None
                and float(cur_pose.position_m[2]) <= floor_z + 0.001
                and float(axis[2]) < -1e-4
            ):
                outcome, stop_reason = "limited", "hard_floor_limit"
                break
            if (
                ceiling_z is not None
                and float(p_ref[2]) > ceiling_z + 1e-4
                and float(axis[2]) > 1e-4
            ):
                outcome = "completed" if along_m >= 0.06 else "limited"
                stop_reason = (
                    "workspace_ceiling_reached"
                    if along_m >= 0.06
                    else "workspace_ceiling_limit"
                )
                break

            q_meas = np.asarray(
                snap.arm_joints.get(snap.active_arm, q_ref), dtype=float
            )
            # Track bounded p_ref/r_ref directly so lateral (<=12 mm) and tilt (<=0.10 rad) clamps are strictly honored
            q_next = chain.pose_reference_step(
                q_ref,
                q_meas,
                p_ref,
                r_ref,
                dt=dt,
                linear_speed=max(speed_m_s * 1.5, 0.03),
                angular_speed=0.25,
                track_measured=False,
            )
            if float(np.max(np.abs(q_next - q_ref))) > 0.22:
                outcome, stop_reason = "limited", "workspace_or_ik_limit"
                break
            q_ref = q_next
            snap = port.step_joint_targets([q_ref.tolist()])
            executed += 1

        q_ref, u_steps = unload_wrench_in_place(port, chain, q_ref, dt=dt, steps=6)
        executed += u_steps
        snap_end = port.observe_hardware(cameras=())
        grip = snap_end.active_gripper()
        end_force_n = (
            float(np.linalg.norm(snap_end.wrist_wrench.mean_force_n))
            if snap_end.wrist_wrench is not None
            else 0.0
        )
        along_end_m = float(
            np.dot(snap_end.active_pose().position_m - pose0.position_m, axis)
        )
        still_holding = grip.opening_m is None or grip.opening_m > empty_band
        disengaged = bool(
            outcome != "grip_lost"
            and along_end_m >= 0.06
            and monitor.peak_force_n >= 4.0
            and end_force_n < 1.5
            and still_holding
        )
        return self.build_receipt(
            label=f"linear_pull_push {params.direction or 'axis'} {params.max_distance_mm:.0f}mm",
            outcome=outcome,
            stop_reason=stop_reason,
            pose_before=pose0,
            pose_after=snap_end.active_pose(),
            axis=axis,
            elapsed_s=snap_end.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=monitor.peak_force_n,
            peak_torque_nm=monitor.peak_torque_nm,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
            metrics={
                "target_distance_mm": params.max_distance_mm,
                "end_force_n": round(end_force_n, 2),
                "disengaged": disengaged,
            },
        )
