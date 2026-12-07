"""Phase 2 & 3 coaxial force-feedforward seating, true bottom-out detection, and compliant unload (L2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import numpy as np

from src.contracts.robot import LowLevelControlPort
from src.contracts.pose import Pose
from src.kinematics.transforms import axis_angle_to_matrix
from src.skills.compliance import (
    WrenchMonitor,
    admittance_twist,
    unload_wrench_in_place,
)

_NOMINAL_JOINT_KP_NM_RAD = 500.0
_SERVO_TAU_S = 0.10


def _shrink_deadband(vec: np.ndarray, deadband: float) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec * ((n - deadband) / n) if n > deadband else np.zeros_like(vec)


@dataclass
class SeatState:
    q_nom: np.ndarray
    f_ff_state: float = 0.0
    v_filt: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    w_filt: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    seat_steps: int = 0
    detent_stall_ticks: int = 0
    detent_latched: bool = False
    detent_steps: int = 0
    seated_hold_steps: int = 0
    creep_hold_steps: int = 0
    yaw_searching: bool = False
    yaw_stall_depth_m: float = 0.0
    yaw_acc: float = 0.0
    yaw_center: float = 0.0
    yaw_dir: float = 1.0
    yaw_reversals: int = 0
    yaw_returning: bool = False
    yaw_probe_exhausted: bool = False
    pre_entered_bore: bool = False


@dataclass(frozen=True)
class SeatStepOutput:
    q_next: Optional[np.ndarray] = None
    seated: bool = False
    excessive_tilt: bool = False


class CoaxialSeatController:
    """Live-bore-axis hybrid force-feedforward seating controller with true bottom-out detection."""

    def __init__(
        self,
        *,
        pose0: Pose,
        axis: np.ndarray,
        q_init: np.ndarray,
        axial_preload_n: float,
        max_force_n: float,
        yaw_limit_rad: float,
        yaw_rate: float,
        dt: float,
    ) -> None:
        self.pose0 = pose0
        self.axis = axis
        self.axial_preload_n = float(axial_preload_n)
        self.max_force_n = float(max_force_n)
        self.yaw_limit_rad = float(yaw_limit_rad)
        self.yaw_rate = float(yaw_rate)
        self.dt = float(dt)
        self.state = SeatState(q_nom=q_init.copy())

    def reset_entry(self, q_ref: np.ndarray, *, pre_entered_bore: bool = False) -> None:
        self.state.q_nom = q_ref.copy()
        self.state.f_ff_state = 0.0
        self.state.v_filt = np.zeros(3, dtype=float)
        self.state.w_filt = np.zeros(3, dtype=float)
        self.state.seat_steps = 0
        self.state.yaw_reversals = 0
        self.state.yaw_center = self.state.yaw_acc
        self.state.yaw_returning = False
        self.state.yaw_probe_exhausted = False
        self.state.pre_entered_bore = bool(pre_entered_bore)

    def step(
        self,
        *,
        chain,
        caps,
        cur_pose: Pose,
        q_ref: np.ndarray,
        q_meas: np.ndarray,
        depth_m: float,
        contact_depth_m: Optional[float],
        lat_cur_m: float,
        f_net: np.ndarray,
        t_net: np.ndarray,
        recent_drop_mm: float,
        recent_net_drop_mm: float,
    ) -> SeatStepOutput:
        st, dt = self.state, self.dt
        live_ax = cur_pose.rotation @ (self.pose0.rotation.T @ self.axis)
        live_ax = live_ax / max(float(np.linalg.norm(live_ax)), 1e-9)
        tilt_rad = math.acos(float(np.clip(np.dot(live_ax, self.axis), -1.0, 1.0)))
        if tilt_rad > 0.42:
            return SeatStepOutput(excessive_tilt=True)

        f_ax_live = float(-np.dot(f_net, live_ax))
        f_norm = float(np.linalg.norm(f_net))
        is_compliant = float(np.max(np.abs(q_ref - q_meas))) > 5e-5
        effective_preload_n, yaw_step_rad, seat_done = self._update_schedule(
            caps=caps,
            cur_pose=cur_pose,
            depth_m=depth_m,
            contact_depth_m=contact_depth_m,
            lat_cur_m=lat_cur_m,
            f_ax_live=f_ax_live,
            f_norm=f_norm,
            recent_drop_mm=recent_drop_mm,
            recent_net_drop_mm=recent_net_drop_mm,
            is_compliant=is_compliant,
        )
        if seat_done:
            return SeatStepOutput(seated=True)

        q_next = self._joint_step(
            chain=chain,
            q_ref=q_ref,
            q_meas=q_meas,
            f_net=f_net,
            t_net=t_net,
            effective_preload_n=effective_preload_n,
            yaw_step_rad=yaw_step_rad,
            is_compliant=is_compliant,
        )
        return SeatStepOutput(q_next=q_next)

    def _update_schedule(
        self,
        *,
        caps,
        cur_pose: Pose,
        depth_m: float,
        contact_depth_m: Optional[float],
        lat_cur_m: float,
        f_ax_live: float,
        f_norm: float,
        recent_drop_mm: float,
        recent_net_drop_mm: float,
        is_compliant: bool,
    ) -> Tuple[float, float, bool]:
        st, dt = self.state, self.dt
        st.seat_steps += 1
        rel_depth_m = depth_m - (
            contact_depth_m if contact_depth_m is not None else 0.0
        )
        est_bore_m = rel_depth_m - 0.35 * lat_cur_m
        # 33 N gives +13 N drive above the 20 N retention detent while staying safely inside 35 N rigid test springs
        push_cap = min(
            max(self.axial_preload_n, 34.0),
            max(self.axial_preload_n, self.max_force_n - 5.0),
        )
        glide_preload = min(self.axial_preload_n, 2.6 if is_compliant else 5.2)
        stall_f_th = 1.9 if is_compliant else 3.2

        # First-principles regime separation: for indexed/keyed connectors (yaw_limit_rad > 0),
        # ALWAYS probe angular alignment under light glide preload before escalating to high
        # detent seating force; escalate only after a bounded yaw sweep proves axisymmetric resistance
        # (or for unkeyed connectors where yaw_limit_rad == 0).
        needs_yaw_first = (
            self.yaw_limit_rad > 1e-3
            and not st.yaw_probe_exhausted
            and est_bore_m < 0.055
        )
        if (
            not needs_yaw_first
            and (est_bore_m >= 0.015 or st.pre_entered_bore)
            and f_ax_live >= stall_f_th
            and recent_drop_mm < 1.0
        ):
            st.detent_stall_ticks += 1
        else:
            st.detent_stall_ticks = 0
        if (
            st.detent_stall_ticks >= max(3, int(round(0.22 / dt)))
            or est_bore_m >= 0.058
        ):
            st.detent_latched = True

        yaw_step_rad = 0.0
        if st.yaw_searching:
            if depth_m - st.yaw_stall_depth_m >= 0.0025:
                st.yaw_searching, st.yaw_returning = False, False
                st.yaw_center = st.yaw_acc
                st.seat_steps, st.yaw_reversals, st.yaw_probe_exhausted = 0, 0, False
            elif st.yaw_returning:
                err_yaw = st.yaw_center - st.yaw_acc
                max_step = self.yaw_rate * dt
                if abs(err_yaw) <= max_step + 1e-4:
                    yaw_step_rad = err_yaw
                    st.yaw_acc = st.yaw_center
                    st.yaw_searching, st.yaw_returning = False, False
                    st.yaw_probe_exhausted, st.detent_latched = True, True
                    return glide_preload, yaw_step_rad, False
                yaw_step_rad = math.copysign(max_step, err_yaw)
                st.yaw_acc += yaw_step_rad
                return glide_preload, yaw_step_rad, False
            else:
                yaw_step_rad = st.yaw_dir * self.yaw_rate * dt
                st.yaw_acc += yaw_step_rad
                rel_yaw = st.yaw_acc - st.yaw_center
                if abs(rel_yaw) >= self.yaw_limit_rad:
                    st.yaw_acc = st.yaw_center + math.copysign(
                        self.yaw_limit_rad, rel_yaw
                    )
                    st.yaw_dir = -st.yaw_dir
                    st.yaw_reversals += 1
                    if st.yaw_reversals >= 2:
                        st.yaw_returning = True
                return glide_preload, yaw_step_rad, False
        elif (
            needs_yaw_first
            and not st.detent_latched
            and st.seat_steps > int(round(1.0 / dt))
            and recent_net_drop_mm < 0.9
            and f_ax_live >= stall_f_th
        ):
            st.yaw_searching, st.yaw_returning = True, False
            st.yaw_center, st.yaw_reversals, st.yaw_stall_depth_m = (
                st.yaw_acc,
                0,
                depth_m,
            )
            return glide_preload, 0.0, False

        if not st.detent_latched:
            return glide_preload, 0.0, False

        st.detent_steps += 1
        ramp = min(1.0, st.detent_steps / max(1.0, 0.16 / dt))
        eff_preload = max(self.axial_preload_n, 10.0) + ramp * (
            push_cap - max(self.axial_preload_n, 10.0)
        )
        near_seat = bool(
            caps.has_table
            and caps.table_z_m is not None
            and float(self.axis[2]) < -0.5
            and depth_m >= 0.018
            and (float(cur_pose.position_m[2]) - float(caps.table_z_m)) <= 0.025
        )
        # True bottom-out invariant:
        # (1) rigid/stationary stop (<0.28 mm over 0.35 s for 0.45 s), OR
        # (2) compliant backstop creep under full seating force (>=24 N, slow <8 mm/s creep without detent plunge for 2.4 s)
        seat_load_ok = (f_ax_live >= eff_preload * 0.78) and (
            f_norm >= eff_preload * 0.85
        )
        deep_enough = (
            rel_depth_m >= (0.025 if st.pre_entered_bore else 0.040)
            or depth_m >= 0.055
            or near_seat
        )
        truly_stopped = abs(recent_net_drop_mm) < (0.28 if is_compliant else 0.75)
        if deep_enough and seat_load_ok and truly_stopped:
            st.seated_hold_steps += 1
            if st.seated_hold_steps >= max(
                8, int(round((0.65 if is_compliant else 0.45) / dt))
            ):
                return eff_preload, 0.0, True
        else:
            st.seated_hold_steps = max(0, st.seated_hold_steps - 1)
        if (
            is_compliant
            and deep_enough
            and seat_load_ok
            and abs(recent_net_drop_mm) < 1.8
        ):
            st.creep_hold_steps += 1
            if st.creep_hold_steps >= int(round(4.0 / dt)):
                return eff_preload, 0.0, True
        else:
            st.creep_hold_steps = 0
        return eff_preload, 0.0, False

    def _joint_step(
        self,
        *,
        chain,
        q_ref: np.ndarray,
        q_meas: np.ndarray,
        f_net: np.ndarray,
        t_net: np.ndarray,
        effective_preload_n: float,
        yaw_step_rad: float,
        is_compliant: bool,
        ref_limit_rad: float = 0.060,
        max_joint_speed_rad_s: float = 0.65,
    ) -> np.ndarray:
        st, dt = self.state, self.dt
        p_meas, r_meas, jac_m = chain.forward_and_jacobian(q_meas)
        p_nom, _, jac_n = chain.forward_and_jacobian(st.q_nom)
        live_axis = r_meas @ (self.pose0.rotation.T @ self.axis)
        live_axis = live_axis / max(float(np.linalg.norm(live_axis)), 1e-9)
        f_ax_live = float(-np.dot(f_net, live_axis))
        f_orth_live = f_net - float(np.dot(f_net, live_axis)) * live_axis
        t_bend_live = t_net - float(np.dot(t_net, live_axis)) * live_axis

        in_detent = effective_preload_n >= 12.0
        r_rcc = (0.022 * live_axis) if in_detent else np.zeros(3, dtype=float)
        t_rcc = t_bend_live - np.cross(r_rcc, f_net) if in_detent else t_bend_live
        t_rcc = t_rcc - float(np.dot(t_rcc, live_axis)) * live_axis

        v_raw, w_raw = admittance_twist(
            f_orth_live,
            t_rcc,
            force_gain_m_s_per_n=0.0065 if in_detent else 0.0060,
            torque_gain_rad_s_per_nm=0.28 if in_detent else 0.22,
            force_deadband_n=0.35,
            torque_deadband_nm=0.03,
            max_lin_m_s=0.14 if in_detent else 0.045,
            max_ang_rad_s=0.28 if in_detent else 0.22,
        )
        st.v_filt = 0.72 * st.v_filt + 0.28 * v_raw
        st.w_filt = 0.72 * st.w_filt + 0.28 * w_raw
        if math.acos(float(np.clip(np.dot(live_axis, self.axis), -1.0, 1.0))) >= 0.38:
            st.w_filt = np.zeros(3, dtype=float)

        if in_detent and is_compliant:
            ax_err_m = float(np.dot(p_meas - p_nom, live_axis))
            feed_ax = float(
                np.clip(0.0022 * (effective_preload_n - f_ax_live), 0.0, 0.016)
            )
            v_ax = float(np.clip(4.0 * ax_err_m + feed_ax, -0.04, 0.08))
            f_ff_des = effective_preload_n
        else:
            v_ax = float(
                np.clip(
                    0.0085 * (effective_preload_n - f_ax_live),
                    -0.002,
                    0.024 if is_compliant else 0.036,
                )
            )
            f_ff_des = 0.0

        lat_err = (p_meas - p_nom) - float(
            np.dot(p_meas - p_nom, live_axis)
        ) * live_axis
        loaded_seat = in_detent and f_ax_live >= effective_preload_n * 0.72
        damp_lin, damp_rot = (0.25, 0.55) if loaded_seat else (1.0, 1.0)
        v_lin = (
            v_ax * live_axis
            + damp_lin * st.v_filt
            + ((2.5 * damp_lin) * lat_err if in_detent else np.zeros(3, dtype=float))
        )
        w_ang = damp_rot * st.w_filt + (yaw_step_rad / max(dt, 1e-4)) * live_axis

        dq_vel = jac_n.T @ np.linalg.solve(
            jac_n @ jac_n.T + 2e-4 * np.eye(6), np.concatenate((v_lin, w_ang))
        )
        max_v_q = float(np.max(np.abs(dq_vel)))
        if max_v_q > max_joint_speed_rad_s:
            dq_vel = dq_vel * (max_joint_speed_rad_s / max_v_q)

        alpha_ff = 1.0 - math.exp(-dt / _SERVO_TAU_S)
        st.f_ff_state = st.f_ff_state + alpha_ff * (f_ff_des - st.f_ff_state)
        bias = (
            (jac_m[:3].T @ (st.f_ff_state * live_axis)) / _NOMINAL_JOINT_KP_NM_RAD
            if is_compliant
            else np.zeros_like(q_meas)
        )

        cand = st.q_nom + dq_vel * dt + bias
        step = cand - q_ref
        max_step, lim_step = float(np.max(np.abs(step))), max_joint_speed_rad_s * dt
        if max_step > lim_step:
            step = step * (lim_step / max_step)
        delta = (q_ref + step) - q_meas
        max_delta = float(np.max(np.abs(delta)))
        if max_delta > ref_limit_rad:
            delta = delta * (ref_limit_rad / max_delta)
        q_next = np.clip(q_meas + delta, -3.140, 3.140)
        st.q_nom = q_next - bias
        return q_next


def compliant_unload(
    port: LowLevelControlPort,
    chain,
    q_ref: np.ndarray,
    monitor: WrenchMonitor,
    pose0_rot: np.ndarray,
    axis: np.ndarray,
    dt: float,
    max_steps: int = 80,
) -> Tuple[np.ndarray, int]:
    """Smoothly ramp axial push to 0 while riding floating-target rebound passively before release."""
    executed = 0
    cur_q = np.asarray(q_ref, dtype=float).copy()
    snap = port.observe_hardware(cameras=())
    p_start = snap.active_pose().position_m.copy()
    f_init, t_init = monitor.update(snap.wrist_wrench)
    if float(np.linalg.norm(f_init)) < 3.0 and float(np.linalg.norm(t_init)) < 0.35:
        cur_q, extra = unload_wrench_in_place(port, chain, cur_q, dt=dt, steps=6)
        return cur_q, extra

    q_prev = np.asarray(snap.arm_joints.get(snap.active_arm, cur_q), dtype=float).copy()
    qd_filt = np.zeros_like(cur_q)
    is_compliant = float(np.max(np.abs(cur_q - q_prev))) > 5e-5
    ramp_ticks, low_ticks = 18, 0
    q_m0 = q_prev.copy()
    lead_0 = cur_q - q_m0

    for idx in range(int(max_steps)):
        f_net, t_net = monitor.update(snap.wrist_wrench)
        q_meas = np.asarray(snap.arm_joints.get(snap.active_arm, cur_q), dtype=float)
        if q_meas.size != chain.dof:
            break
        qd_filt = 0.65 * qd_filt + 0.35 * ((q_meas - q_prev) / max(dt, 1e-4))
        q_prev = q_meas.copy()
        if is_compliant and idx >= ramp_ticks:
            # Fixed-anchor preload ramp complete: cur_q == q_m0 (zero stored spring tension, zero rebound chase!)
            break
        if (
            float(np.linalg.norm(f_net)) < 2.8
            and float(np.linalg.norm(t_net)) < 0.30
            and float(np.max(np.abs(qd_filt))) < 0.04
        ):
            low_ticks += 1
            if low_ticks >= 4:
                break
        else:
            low_ticks = 0

        if is_compliant:
            # Interpolate fixed cur_q -> q_m0 (mirrors SpaceSim PhysicalReleaseReference: zero rebound chase or wrist prying!)
            frac = max(0.0, 1.0 - float(idx + 1) / float(ramp_ticks))
            cur_q = np.clip(q_m0 + lead_0 * frac, -3.140, 3.140)
        else:
            cur_pose = snap.active_pose()
            backed_m = float(np.dot(cur_pose.position_m - p_start, -axis))
            v_rel, w_rel = admittance_twist(
                f_net,
                t_net,
                force_gain_m_s_per_n=0.0028,
                torque_gain_rad_s_per_nm=0.10,
                force_deadband_n=0.6,
                torque_deadband_nm=0.05,
                max_lin_m_s=0.032,
                max_ang_rad_s=0.18,
            )
            v_rel_ax = (
                0.0 if backed_m >= 0.006 else max(0.0, float(np.dot(v_rel, -axis)))
            )
            v_rel_orth = v_rel - float(np.dot(v_rel, axis)) * axis
            p_ref = cur_pose.position_m + (v_rel_ax * (-axis) + v_rel_orth) * dt
            wn = float(np.linalg.norm(w_rel))
            r_ref = (
                axis_angle_to_matrix(w_rel / wn, wn * dt) @ cur_pose.rotation
                if wn > 1e-6
                else cur_pose.rotation.copy()
            )
            cur_q = chain.pose_reference_step(
                cur_q,
                q_meas,
                p_ref,
                r_ref,
                dt=dt,
                linear_speed=0.035,
                angular_speed=0.25,
                track_measured=False,
            )
        snap = port.step_joint_targets([cur_q.tolist()])
        executed += 1
    if is_compliant:
        return cur_q, executed
    cur_q, extra = unload_wrench_in_place(port, chain, cur_q, dt=dt, steps=6)
    return cur_q, executed + extra
