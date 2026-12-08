"""Skill 5: FastenerActuationSkill — generic pitch-adaptive rotation + ratchet and compliant hinge arc (L2)."""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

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


class FastenerActuationParams(BaseModel):
    """Explicit parameters for generic rotary fastener actuation or compliant hinge arc swing."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["axial_rotate", "hinge_arc"] = "axial_rotate"
    rotation_axis: Optional[Tuple[float, float, float]] = None
    direction: Optional[str] = None
    angle_deg: float = Field(default=90.0, gt=0.0, le=2160.0)
    sense: Literal["cw", "ccw"] = "ccw"
    angular_speed_deg_s: float = Field(default=18.0, gt=2.0, le=90.0)
    axial_preload_n: float = Field(default=3.0, ge=-10.0, le=15.0)
    torque_limit_nm: float = Field(default=6.0, gt=0.1, le=10.0)
    force_limit_n: float = Field(default=35.0, gt=2.0, le=55.0)
    allow_ratchet: bool = True
    joint_margin_rad: float = Field(default=0.25, ge=0.05, le=1.0)


class FastenerActuationSkill(BaseMechanismSkill[FastenerActuationParams]):
    """Pitch-adaptive threaded rotation (with zero-load ratchet) and radial-force compliant hinge arc."""

    params_model = FastenerActuationParams
    skill_name = "fastener_actuation"
    skill_summary = "Actuate threaded fasteners via axial-compliant rotation with automatic zero-load ratcheting, or swing hinged rods along an unknown arc radius via radial force compliance."
    requires_wrist_wrench = True
    requires_joint_servo = True
    terminates_batch = True

    def execute(
        self, params: FastenerActuationParams, port: LowLevelControlPort
    ) -> SkillReceipt:
        snap0 = port.observe_hardware(cameras=())
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s
        chain = port.serial_chain()
        if chain is None:
            return self.build_receipt(
                label=f"fastener_actuation:{params.mode}",
                outcome="precondition_failed",
                stop_reason="missing_serial_chain",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )
        if params.mode == "axial_rotate":
            return self._run_axial_rotate(params, port, chain, snap0, pose0, t0)
        return self._run_hinge_arc(params, port, chain, snap0, pose0, t0)

    @staticmethod
    def _ratchet_rewind(
        port: LowLevelControlPort,
        chain,
        q_ref: np.ndarray,
        q_meas: np.ndarray,
        *,
        initial_opening: Optional[float],
        open_span_m: float,
        dt: float,
    ) -> Tuple[object, np.ndarray, int]:
        """Release, rewind wrist joint 180 deg within joint speed limits, and re-grip."""
        q_ref, u_steps = unload_wrench_in_place(port, chain, q_ref, dt=dt, steps=6)
        executed = u_steps
        open_span_mm = open_span_m * 1000.0
        base_mm = (initial_opening * 1000.0) if initial_opening is not None else 35.0
        ratchet_open_mm = min(open_span_mm * 0.94, max(base_mm + 18.0, 56.0))
        ratchet_open_norm = min(
            0.94, max(ratchet_open_mm / max(open_span_mm, 1.0), 0.78)
        )
        port.actuate_gripper("open", width_mm=ratchet_open_mm)
        q_rewind = q_meas.copy()
        q_rewind[-1] = float(
            np.clip(q_meas[-1] - math.copysign(math.pi, float(q_meas[-1])), -2.85, 2.85)
        )
        dq_abs = abs(float(q_rewind[-1] - q_meas[-1]))
        n_rewind = max(12, int(math.ceil(dq_abs / (0.80 * dt))))
        snap = None
        for frac in np.linspace(1.0 / n_rewind, 1.0, n_rewind):
            qi = (1.0 - frac) * q_meas + frac * q_rewind
            snap = port.step_joint_targets(
                [qi.tolist()], gripper_opening_norm=ratchet_open_norm
            )
            executed += 1
        snap = port.actuate_gripper("close")
        q_new = np.asarray(snap.arm_joints.get(snap.active_arm, q_rewind), dtype=float)
        return snap, q_new, executed

    def _run_axial_rotate(
        self,
        params: FastenerActuationParams,
        port: LowLevelControlPort,
        chain,
        snap,
        pose0,
        t0: float,
    ) -> SkillReceipt:
        dt = 1.0 / max(port.capabilities().control_hz, 1.0)
        q_ref = np.asarray(snap.arm_joints.get(snap.active_arm, ()), dtype=float)
        if q_ref.size != chain.dof:
            return self.build_receipt(
                label="fastener_actuation:axial_rotate",
                outcome="precondition_failed",
                stop_reason="missing_joint_state",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )

        default_dir = "up" if params.sense == "ccw" else "down"
        press_axis = direction_to_unit_axis(
            params.direction or default_dir, None, self._direction_table
        )
        rot_axis = (
            direction_to_unit_axis(None, params.rotation_axis, self._direction_table)
            if params.rotation_axis is not None
            else np.array([0.0, 0.0, 1.0], dtype=float)
        )
        sign = 1.0 if params.sense == "ccw" else -1.0
        target_rad = math.radians(params.angle_deg)
        w_rate = math.radians(params.angular_speed_deg_s)

        caps = port.capabilities()
        initial_opening = snap.active_gripper().opening_m
        empty_band = caps.arm_spec().gripper_empty_band_m or 0.003
        tare = WrenchTare.from_window(snap.wrist_wrench)
        monitor = WrenchMonitor(tare)
        net_angle = 0.0
        ratchet_cycles = 0
        executed = 0
        outcome, stop_reason = "completed", "target_angle_reached"
        est_ratchets = max(1, int(math.ceil(target_rad / math.pi)))
        max_steps = max(
            40,
            int(math.ceil((target_rad / max(w_rate, 1e-3) + 8.0) / dt))
            + 8 * est_ratchets,
        )
        open_span_m = caps.arm_spec().gripper_open_span_m or 0.0725
        p_ref = pose0.position_m.copy()
        r_ref = pose0.rotation.copy()
        prev_rot = pose0.rotation.copy()
        prev_pos = pose0.position_m.copy()
        disengage_ticks = 0

        for _ in range(max_steps):
            if net_angle >= target_rad - 1e-3:
                outcome, stop_reason = "completed", "target_angle_reached"
                break
            f_net, t_net = monitor.update(snap.wrist_wrench)
            if detect_grip_slip(
                initial_opening, snap.active_gripper(), empty_band_m=empty_band
            ):
                outcome, stop_reason = "grip_lost", "jaw_slip"
                break
            torque_axial = abs(float(np.dot(t_net, rot_axis)))
            if torque_axial >= params.torque_limit_nm:
                outcome, stop_reason = "force_limited", "torque_limit"
                break
            if float(np.linalg.norm(f_net)) >= params.force_limit_n:
                outcome, stop_reason = "force_limited", "axial_force_limit"
                break

            # Automatic zero-load ratchet when wrist joint approaches joint limit (partial open keeps part centered in zero-G)
            q_meas = np.asarray(
                snap.arm_joints.get(snap.active_arm, q_ref), dtype=float
            )
            if params.allow_ratchet and abs(float(q_meas[-1])) >= (
                math.pi - params.joint_margin_rad
            ):
                snap, q_ref, r_steps = self._ratchet_rewind(
                    port,
                    chain,
                    q_ref,
                    q_meas,
                    initial_opening=initial_opening,
                    open_span_m=open_span_m,
                    dt=dt,
                )
                executed += r_steps
                p_ref = snap.active_pose().position_m.copy()
                r_ref = snap.active_pose().rotation.copy()
                prev_rot, prev_pos = r_ref.copy(), p_ref.copy()
                ratchet_cycles += 1
                continue

            # Negative-feedback axial force preload along press_axis (f_axial = -dot(f_net, press_axis))
            cur_pose = snap.active_pose()
            f_axial = -float(np.dot(f_net, press_axis))
            v_axial = float(
                np.clip(0.0012 * (params.axial_preload_n - f_axial), -0.008, 0.008)
            )
            f_orth = f_net - float(np.dot(f_net, press_axis)) * press_axis
            v_comp, w_comp = admittance_twist(
                f_orth,
                t_net - float(np.dot(t_net, rot_axis)) * rot_axis,
                max_lin_m_s=0.006,
                max_ang_rad_s=0.08,
            )

            v_cmd = press_axis * v_axial + v_comp
            p_ref = p_ref + v_cmd * dt
            # Axial anti-windup + bounded lateral compliance around entry axis
            along_cur = float(
                np.dot(cur_pose.position_m - pose0.position_m, press_axis)
            )
            along_ref = float(np.dot(p_ref - pose0.position_m, press_axis))
            along_clamped = float(
                np.clip(along_ref, along_cur - 0.006, along_cur + 0.010)
            )
            lat_ref = (p_ref - pose0.position_m) - along_ref * press_axis
            lat_n = float(np.linalg.norm(lat_ref))
            if lat_n > 0.010:
                lat_ref = lat_ref * (0.010 / lat_n)
            p_ref = pose0.position_m + along_clamped * press_axis + lat_ref
            r_ref = axis_angle_to_matrix(rot_axis, sign * w_rate * dt) @ r_ref
            q_ref = chain.pose_reference_step(
                q_ref,
                q_meas,
                p_ref,
                r_ref,
                dt=dt,
                linear_speed=0.025,
                angular_speed=w_rate * 1.3,
                track_measured=False,
            )
            snap = port.step_joint_targets([q_ref.tolist()])
            new_pose = snap.active_pose()
            # Accumulate actual measured rotation projected onto commanded rotation direction
            drot_vec = rotation_vector(new_pose.rotation @ prev_rot.T)
            step_ang = max(0.0, float(np.dot(drot_vec, rot_axis * sign)))
            net_angle += step_ang
            rebound_m = (
                float(np.dot(new_pose.position_m - prev_pos, press_axis))
                if params.sense == "ccw"
                else 0.0
            )
            if (
                rebound_m > 0.002
                and torque_axial < 0.08
                and net_angle >= math.radians(20.0)
            ):
                disengage_ticks += 1
                if disengage_ticks >= 3:
                    outcome, stop_reason = "completed", "fastener_disengaged"
                    executed += 1
                    break
            else:
                disengage_ticks = 0
            prev_rot = new_pose.rotation.copy()
            prev_pos = new_pose.position_m.copy()
            executed += 1

        q_ref, u_steps = unload_wrench_in_place(port, chain, q_ref, dt=dt, steps=6)
        executed += u_steps
        snap_end = port.observe_hardware(cameras=())
        grip = snap_end.active_gripper()
        return self.build_receipt(
            label=f"fastener_actuation:axial_rotate {params.sense} {params.angle_deg:.0f}deg",
            outcome=outcome,
            stop_reason=stop_reason,
            pose_before=pose0,
            pose_after=snap_end.active_pose(),
            axis=rot_axis,
            elapsed_s=snap_end.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=monitor.peak_force_n,
            peak_torque_nm=monitor.peak_torque_nm,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
            metrics={
                "mode": "axial_rotate",
                "net_angle_deg": round(math.degrees(net_angle), 1),
                "ratchet_cycles": ratchet_cycles,
            },
        )

    def _run_hinge_arc(
        self,
        params: FastenerActuationParams,
        port: LowLevelControlPort,
        chain,
        snap,
        pose0,
        t0: float,
    ) -> SkillReceipt:
        """Compliant arc swing adapting to unknown hinge radius via 200 Hz radial-force admittance."""
        dt = 1.0 / max(port.capabilities().control_hz, 1.0)
        q_ref = np.asarray(snap.arm_joints.get(snap.active_arm, ()), dtype=float)
        if q_ref.size != chain.dof:
            return self.build_receipt(
                label="fastener_actuation:hinge_arc",
                outcome="precondition_failed",
                stop_reason="missing_joint_state",
                pose_before=pose0,
                pose_after=pose0,
                axis=None,
                elapsed_s=0.0,
                executed_steps=0,
            )

        tangent = direction_to_unit_axis(
            params.direction or "forward", params.rotation_axis, self._direction_table
        )
        sign = (
            1.0
            if params.direction is not None
            else (1.0 if params.sense == "ccw" else -1.0)
        )
        tare = WrenchTare.from_window(snap.wrist_wrench)
        monitor = WrenchMonitor(tare)
        target_rad = math.radians(params.angle_deg)
        w_rate = math.radians(params.angular_speed_deg_s)
        nominal_radius_m = 0.05
        v_tangent = float(np.clip(w_rate * nominal_radius_m, 0.006, 0.030))
        max_steps = max(30, int(math.ceil((target_rad / max(w_rate, 1e-3) + 2.0) / dt)))
        arc_angle = 0.0
        executed = 0
        stall_ticks = 0
        caps = port.capabilities()
        initial_opening = snap.active_gripper().opening_m
        empty_band = caps.arm_spec().gripper_empty_band_m or 0.003
        p_ref = pose0.position_m.copy()
        r_ref = pose0.rotation.copy()
        prev_pose = pose0
        outcome, stop_reason = "completed", "target_angle_reached"

        for _ in range(max_steps):
            if arc_angle >= target_rad - 1e-3:
                outcome, stop_reason = "completed", "target_angle_reached"
                break
            f_net, t_net = monitor.update(snap.wrist_wrench)
            if detect_grip_slip(
                initial_opening, snap.active_gripper(), empty_band_m=empty_band
            ):
                outcome, stop_reason = "grip_lost", "jaw_slip"
                break
            if float(np.linalg.norm(t_net)) >= params.torque_limit_nm:
                outcome, stop_reason = "force_limited", "hinge_endstop_torque"
                break
            if float(np.linalg.norm(f_net)) >= params.force_limit_n:
                outcome, stop_reason = "force_limited", "hinge_endstop_force"
                break

            cur_pose = snap.active_pose()
            # Full 3D radial/constraint force admittance naturally follows the unknown hinge arc
            v_comp, w_comp = admittance_twist(
                f_net,
                t_net,
                force_gain_m_s_per_n=0.0020,
                max_lin_m_s=0.025,
                max_ang_rad_s=0.25,
            )
            v_cmd = tangent * (sign * v_tangent) + v_comp
            p_ref = p_ref + v_cmd * dt
            lead = p_ref - cur_pose.position_m
            lead_n = float(np.linalg.norm(lead))
            if lead_n > 0.012:
                p_ref = cur_pose.position_m + lead * (0.012 / lead_n)
            w_norm = float(np.linalg.norm(w_comp))
            if w_norm > 1e-6:
                r_ref = axis_angle_to_matrix(w_comp / w_norm, w_norm * dt) @ r_ref

            q_meas = np.asarray(
                snap.arm_joints.get(snap.active_arm, q_ref), dtype=float
            )
            q_ref = chain.pose_reference_step(
                q_ref,
                q_meas,
                p_ref,
                r_ref,
                dt=dt,
                linear_speed=0.035,
                angular_speed=0.45,
                track_measured=False,
            )
            snap = port.step_joint_targets([q_ref.tolist()])
            new_pose = snap.active_pose()
            step_rot = float(
                np.linalg.norm(
                    rotation_vector(new_pose.rotation @ prev_pose.rotation.T)
                )
            )
            step_lin = float(np.linalg.norm(new_pose.position_m - prev_pose.position_m))
            step_arc = max(step_rot, step_lin / nominal_radius_m)
            arc_angle += step_arc
            if step_lin < 1e-4 and step_rot < 5e-4:
                stall_ticks += 1
                if stall_ticks >= 15:
                    outcome, stop_reason = "stalled", "hinge_no_motion_progress"
                    executed += 1
                    break
            else:
                stall_ticks = 0
            prev_pose = new_pose
            executed += 1

        q_ref, u_steps = unload_wrench_in_place(port, chain, q_ref, dt=dt, steps=6)
        executed += u_steps
        snap_end = port.observe_hardware(cameras=())
        grip = snap_end.active_gripper()
        return self.build_receipt(
            label=f"fastener_actuation:hinge_arc {params.angle_deg:.0f}deg",
            outcome=outcome,
            stop_reason=stop_reason,
            pose_before=pose0,
            pose_after=snap_end.active_pose(),
            axis=tangent,
            elapsed_s=snap_end.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=monitor.peak_force_n,
            peak_torque_nm=monitor.peak_torque_nm,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
            metrics={
                "mode": "hinge_arc",
                "swept_angle_deg": round(math.degrees(arc_angle), 1),
            },
        )
