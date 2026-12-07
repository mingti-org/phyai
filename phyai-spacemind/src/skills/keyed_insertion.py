"""Skill 4: KeyedInsertionSkill — staged bore-mouth search, coaxial force-feedforward seating, and unload (L2)."""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from src.contracts.robot import LowLevelControlPort
from src.contracts.skill_spec import SkillReceipt
from src.skills.base import BaseMechanismSkill
from src.skills.compliance import (
    WrenchMonitor,
    WrenchTare,
    detect_grip_slip,
    direction_to_unit_axis,
)
from src.skills.insertion_search import BoreMouthSearcher
from src.skills.insertion_seat import CoaxialSeatController, compliant_unload

_DIRECTION_VECTORS = {
    "up": np.array([0.0, 0.0, 1.0], dtype=float),
    "down": np.array([0.0, 0.0, -1.0], dtype=float),
    "left": np.array([0.0, 1.0, 0.0], dtype=float),
    "right": np.array([0.0, -1.0, 0.0], dtype=float),
    "forward": np.array([1.0, 0.0, 0.0], dtype=float),
    "backward": np.array([-1.0, 0.0, 0.0], dtype=float),
}


class KeyedInsertionParams(BaseModel):
    direction: Literal["up", "down", "left", "right", "forward", "backward"] = Field(
        default="down",
        description="Insertion axis in the active task frame (typically 'down' into a panel socket).",
    )
    max_insertion_mm: float = Field(
        default=60.0,
        gt=2.0,
        le=180.0,
        description="Maximum axial insertion travel (mm).",
    )
    axial_preload_n: float = Field(
        default=6.0,
        ge=1.0,
        le=35.0,
        description="Target gentle axial seating preload (N).",
    )
    max_force_n: float = Field(
        default=55.0,
        ge=3.0,
        le=75.0,
        description="Hard axial/total contact force abort limit (N).",
    )
    max_torque_nm: float = Field(
        default=5.5,
        ge=0.2,
        le=12.0,
        description="Hard wrist bending/torsion abort limit (Nm).",
    )
    spiral_max_radius_mm: float = Field(
        default=8.0, ge=0.0, le=20.0, description="Max lateral search radius (mm)."
    )
    yaw_search_deg: float = Field(
        default=6.0,
        ge=0.0,
        le=45.0,
        description="Bounded keyway yaw search amplitude (deg).",
    )
    yaw_speed_deg_s: float = Field(
        default=12.0, ge=2.0, le=45.0, description="Yaw search angular speed (deg/s)."
    )
    timeout_s: float = Field(
        default=30.0,
        ge=2.0,
        le=60.0,
        description="Maximum simulation seconds before stall stop.",
    )


class KeyedInsertionSkill(BaseMechanismSkill[KeyedInsertionParams]):
    """Generic three-stage peg-in-hole insertion: bore-mouth search -> coaxial seating -> passive unload."""

    params_model = KeyedInsertionParams
    skill_name = "keyed_insertion"
    skill_summary = "Insert a held peg/plug along an axis using axial preload, collocated force/moment compliance, light peck-spiral bore entry, and bounded yaw keyway search."
    terminates_batch = True
    requires_wrist_wrench = True
    requires_joint_servo = True

    def execute(
        self, params: KeyedInsertionParams, port: LowLevelControlPort
    ) -> SkillReceipt:
        snap0 = port.observe_hardware(cameras=())
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s
        axis = (
            direction_to_unit_axis(params.direction, None, self._direction_table)
            if self._direction_table
            else _DIRECTION_VECTORS[params.direction].copy()
        )
        err = self.check_precondition(params, snap0, port.capabilities())
        if err is not None:
            return self.build_receipt(
                label=f"keyed_insertion {params.direction}",
                outcome="precondition_failed",
                stop_reason=err,
                pose_before=pose0,
                pose_after=pose0,
                axis=axis,
                elapsed_s=0.0,
                executed_steps=0,
            )
        chain = port.serial_chain()
        q_ref = np.asarray(snap0.arm_joints.get(snap0.active_arm, ()), dtype=float)
        if q_ref.size != chain.dof:
            return self.build_receipt(
                label=f"keyed_insertion {params.direction}",
                outcome="precondition_failed",
                stop_reason="missing active arm joint angles",
                pose_before=pose0,
                pose_after=pose0,
                axis=axis,
                elapsed_s=0.0,
                executed_steps=0,
            )
        return self._run_insertion_loop(
            params, port, chain, snap0, pose0, t0, axis, q_ref
        )

    @staticmethod
    def _entry_tare(snap) -> WrenchTare:
        w = snap.wrist_wrench
        if w is None:
            return WrenchTare(np.zeros(3, dtype=float), np.zeros(3, dtype=float))
        f0, t0 = (
            np.asarray(w.mean_force_n, dtype=float),
            np.asarray(w.mean_torque_nm, dtype=float),
        )
        if float(np.linalg.norm(f0)) > 2.5 or float(np.linalg.norm(t0)) > 0.25:
            return WrenchTare(np.zeros(3, dtype=float), np.zeros(3, dtype=float))
        return WrenchTare.from_window(w)

    @staticmethod
    def _check_loop_guards(
        *,
        params: KeyedInsertionParams,
        snap,
        initial_opening: Optional[float],
        empty_band: float,
        f_net: np.ndarray,
        t_net: np.ndarray,
        depth_m: float,
        contact_depth_m: Optional[float],
        lat_cur_m: float,
        f_axial: float,
        in_seat_phase: bool,
        in_approach: bool,
        max_lat_search_m: float,
        max_lat_seat_m: float,
        target_depth_m: float,
    ) -> Optional[Tuple[str, str]]:
        if detect_grip_slip(
            initial_opening, snap.active_gripper(), empty_band_m=empty_band
        ):
            return "grip_lost", "jaw_slip"
        if float(np.linalg.norm(f_net)) >= params.max_force_n:
            return "force_limited", "axial_force_limit"
        if float(np.linalg.norm(t_net)) >= params.max_torque_nm:
            return "force_limited", "torque_limit"
        lat_abort_m = (
            max_lat_seat_m + 0.025 if in_seat_phase else max_lat_search_m + 0.022
        )
        if lat_cur_m > lat_abort_m:
            return "stalled", "lateral_drift_limit"
        elastic_pad = (
            max(0.065 if f_axial > 10.0 else 0.0, 0.90 * lat_cur_m)
            if in_seat_phase
            else 0.0
        )
        eff_depth_m = (
            depth_m
            if (contact_depth_m is None or target_depth_m < 0.04)
            else (depth_m - contact_depth_m)
        )
        limit_m = (
            max(target_depth_m, 0.145)
            if (in_approach and target_depth_m >= 0.05)
            else (target_depth_m + elastic_pad)
        )
        if eff_depth_m >= limit_m - 0.001:
            return "completed", "target_depth_reached"
        return None

    def _run_insertion_loop(
        self, params, port, chain, snap0, pose0, t0, axis, q_ref
    ) -> SkillReceipt:
        caps = port.capabilities()
        dt = 1.0 / max(caps.control_hz, 1.0)
        monitor = WrenchMonitor(self._entry_tare(snap0))
        initial_opening = snap0.active_gripper().opening_m
        empty_band = caps.arm_spec().gripper_empty_band_m or 0.003
        max_steps = max(30, int(round(params.timeout_s / dt)))
        stall_win, net_win, vel_win = (
            max(6, int(round(0.25 / dt))),
            max(8, int(round(0.35 / dt))),
            max(2, int(round(0.10 / dt))),
        )
        target_depth_m, spiral_max_m = (
            params.max_insertion_mm / 1000.0,
            params.spiral_max_radius_mm / 1000.0,
        )
        floor_z = (
            float(caps.table_z_m) + float(caps.floor_above_table_m or 0.0)
            if (caps.has_table and caps.table_z_m is not None)
            else None
        )
        max_lat_search_m = max(0.020, spiral_max_m + 0.008)
        max_lat_seat_m = max(0.340, max_lat_search_m + 0.310)

        searcher = BoreMouthSearcher(
            pose0=pose0,
            axis=axis,
            spiral_max_m=spiral_max_m,
            max_lat_search_m=max_lat_search_m,
            dt=dt,
        )
        seater = CoaxialSeatController(
            pose0=pose0,
            axis=axis,
            q_init=q_ref,
            axial_preload_n=params.axial_preload_n,
            max_force_n=params.max_force_n,
            yaw_limit_rad=math.radians(params.yaw_search_deg),
            yaw_rate=math.radians(params.yaw_speed_deg_s),
            dt=dt,
        )
        in_seat_phase, executed = False, 0
        depth_hist: list[float] = []
        lat_hist: list[float] = []
        outcome, stop_reason, snap = "stalled", "insertion_timeout", snap0

        for _ in range(max_steps):
            f_net, t_net = monitor.update(snap.wrist_wrench)
            cur_pose = snap.active_pose()
            q_meas = np.asarray(
                snap.arm_joints.get(snap.active_arm, q_ref), dtype=float
            )
            depth_m = float(np.dot(cur_pose.position_m - pose0.position_m, axis))
            lat_vec = (cur_pose.position_m - pose0.position_m) - depth_m * axis
            lat_cur_m = float(np.linalg.norm(lat_vec))
            f_axial = float(-np.dot(f_net, axis))
            guard = self._check_loop_guards(
                params=params,
                snap=snap,
                initial_opening=initial_opening,
                empty_band=empty_band,
                f_net=f_net,
                t_net=t_net,
                depth_m=depth_m,
                contact_depth_m=searcher.state.contact_depth_m,
                lat_cur_m=lat_cur_m,
                f_axial=f_axial,
                in_seat_phase=in_seat_phase,
                in_approach=(
                    not in_seat_phase and searcher.state.stage == "approach_contact"
                ),
                max_lat_search_m=max_lat_search_m,
                max_lat_seat_m=max_lat_seat_m,
                target_depth_m=target_depth_m,
            )
            if guard is not None:
                outcome, stop_reason = guard
                break

            depth_hist.append(depth_m)
            lat_hist.append(lat_cur_m)
            recent_drop_mm = (
                (
                    (depth_hist[-1] - depth_hist[-stall_win])
                    - 0.35 * max(0.0, lat_hist[-1] - lat_hist[-stall_win])
                )
                * 1000.0
                if len(depth_hist) >= stall_win
                else 99.0
            )
            recent_net_drop_mm = (
                (
                    (depth_hist[-1] - depth_hist[-net_win])
                    - 0.65 * max(0.0, lat_hist[-1] - lat_hist[-net_win])
                )
                * 1000.0
                if len(depth_hist) >= net_win
                else 99.0
            )
            n_vel = min(len(depth_hist), vel_win)
            probe_vel_mm_s = (
                (depth_hist[-1] - depth_hist[-n_vel]) / max(dt * (n_vel - 1), dt)
            ) * 1000.0

            if not in_seat_phase:
                f_orth = f_net - float(np.dot(f_net, axis)) * axis
                deep_in_bore = bool(
                    caps.has_table
                    and caps.table_z_m is not None
                    and float(axis[2]) < -0.5
                    and (float(cur_pose.position_m[2]) - float(caps.table_z_m)) <= 0.045
                )
                s_out = searcher.step(
                    cur_pose=cur_pose,
                    depth_m=depth_m,
                    lat_vec=lat_vec,
                    f_net=f_net,
                    f_axial=f_axial,
                    f_orth=f_orth,
                    probe_vel_mm_s=probe_vel_mm_s,
                    t_net=t_net,
                    is_compliant=(float(np.max(np.abs(q_ref - q_meas))) > 5e-5),
                    deep_in_bore=deep_in_bore,
                    axial_preload_n=params.axial_preload_n,
                )
                if s_out.exhausted:
                    outcome, stop_reason = "stalled", "bore_not_found_in_spiral"
                    break
                if s_out.entered_bore:
                    in_seat_phase = True
                    seater.reset_entry(
                        q_ref, pre_entered_bore=searcher.state.pre_entered_bore
                    )
                else:
                    eff_floor_z = floor_z
                    q_next = chain.pose_reference_step(
                        q_ref,
                        q_meas,
                        s_out.p_ref,
                        s_out.r_ref,
                        dt=dt,
                        linear_speed=s_out.lin_speed,
                        angular_speed=0.25,
                        track_measured=False,
                    )

            if in_seat_phase:
                eff_floor_z = None if floor_z is None else floor_z - 0.320
                seat_out = seater.step(
                    chain=chain,
                    caps=caps,
                    cur_pose=cur_pose,
                    q_ref=q_ref,
                    q_meas=q_meas,
                    depth_m=depth_m,
                    contact_depth_m=searcher.state.contact_depth_m,
                    lat_cur_m=lat_cur_m,
                    f_net=f_net,
                    t_net=t_net,
                    recent_drop_mm=recent_drop_mm,
                    recent_net_drop_mm=recent_net_drop_mm,
                )
                if seat_out.excessive_tilt:
                    outcome, stop_reason = "stalled", "excessive_tilt"
                    break
                if seat_out.seated:
                    outcome, stop_reason = "completed", "seated_loaded_stop"
                    break
                q_next = seat_out.q_next

            rel_cur = depth_m - (
                searcher.state.contact_depth_m
                if searcher.state.contact_depth_m is not None
                else 0.0
            )
            if (
                eff_floor_z is not None
                and float(cur_pose.position_m[2]) <= eff_floor_z + 0.002
                and float(axis[2]) < -1e-4
            ):
                outcome = (
                    "completed" if (rel_cur >= 0.035 or depth_m >= 0.045) else "limited"
                )
                stop_reason = (
                    "seated_floor_stop"
                    if outcome == "completed"
                    else "hard_floor_limit"
                )
                break
            if float(np.max(np.abs(q_next - q_ref))) > 0.22:
                outcome, stop_reason = "limited", "workspace_or_ik_limit"
                break
            q_ref = q_next
            snap = port.step_joint_targets([q_ref.tolist()])
            executed += 1

        q_ref, u_steps = compliant_unload(
            port, chain, q_ref, monitor, pose0.rotation, axis, dt=dt
        )
        snap_end = port.observe_hardware(cameras=())
        loaded_descent_mm = (
            float(np.dot(snap_end.active_pose().position_m - pose0.position_m, axis))
            * 1000.0
        )
        grip = snap_end.active_gripper()
        return self.build_receipt(
            label=f"keyed_insertion {params.direction}",
            outcome=outcome,
            stop_reason=stop_reason,
            pose_before=pose0,
            pose_after=snap_end.active_pose(),
            axis=axis,
            elapsed_s=snap_end.sim_time_s - t0,
            executed_steps=executed + u_steps,
            peak_force_n=monitor.peak_force_n,
            peak_torque_nm=monitor.peak_torque_nm,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
            metrics={
                "loaded_window_descent_mm": round(loaded_descent_mm, 2),
                "final_stage": "seat_push" if in_seat_phase else searcher.state.stage,
                "yaw_deg": round(math.degrees(seater.state.yaw_acc), 1),
                "peck_probes": searcher.state.peck_idx,
            },
        )
