"""Phase 1 bore-mouth approach & inertial-safe zero-surf peck-spiral search (L2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import numpy as np

from src.contracts.pose import Pose
from src.kinematics.transforms import axis_angle_to_matrix, rotation_vector
from src.skills.compliance import admittance_twist

_GOLDEN_ANGLE_RAD = math.pi * (3.0 - math.sqrt(5.0))


def orthonormal_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(axis[0])) < 0.8
        else np.array([0.0, 1.0, 0.0], dtype=float)
    )
    u = ref - float(np.dot(ref, axis)) * axis
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(axis, u)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    return u, v


def bounded_position_step(
    p_ref: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    v_tcp: np.ndarray,
    dt: float,
    max_lat_m: float,
) -> np.ndarray:
    p_next = p_ref + v_tcp * dt
    delta = p_next - center
    along = float(np.dot(delta, axis))
    lat = delta - along * axis
    lat_n = float(np.linalg.norm(lat))
    if lat_n > max_lat_m:
        lat = lat * (max_lat_m / lat_n)
    return center + along * axis + lat


def bounded_orientation_step(
    base_rot: np.ndarray,
    cur_rot: np.ndarray,
    axis: np.ndarray,
    yaw_acc: float,
    w_filt: np.ndarray,
    dt: float,
    *,
    tilt_spring: float = 6.0,
    yaw_spring: float = 0.0,
    max_tilt_rad: float = 0.06,
) -> np.ndarray:
    nom_rot = axis_angle_to_matrix(axis, yaw_acc) @ base_rot
    err = rotation_vector(nom_rot @ cur_rot.T)
    err_yaw = float(np.dot(err, axis)) * axis
    err_tilt = err - err_yaw
    w_eff = w_filt + tilt_spring * err_tilt + yaw_spring * err_yaw
    wn = float(np.linalg.norm(w_eff))
    cand = (
        axis_angle_to_matrix(w_eff / wn, wn * dt) @ cur_rot
        if wn > 1e-6
        else cur_rot.copy()
    )
    tot = rotation_vector(cand @ nom_rot.T)
    tot_tilt = tot - float(np.dot(tot, axis)) * axis
    tn = float(np.linalg.norm(tot_tilt))
    if tn > max_tilt_rad:
        tot = (tot - tot_tilt) + tot_tilt * (max_tilt_rad / tn)
        cand = (
            axis_angle_to_matrix(
                tot / max(float(np.linalg.norm(tot)), 1e-9), float(np.linalg.norm(tot))
            )
            @ nom_rot
        )
    return cand


def fermat_offset(
    peck_idx: int,
    spiral_max_m: float,
    u_lat: np.ndarray,
    v_lat: np.ndarray,
    *,
    is_compliant: bool = True,
) -> Tuple[float, np.ndarray]:
    """Dense golden-angle Fermat spiral (0.75-0.82 mm*sqrt(k) <= 5.5 mm, covering chamfers with <0.85 mm spacing)."""
    if peck_idx <= 0:
        return 0.0, np.zeros(3, dtype=float)
    if peck_idx <= 50:
        rad = (0.00074 if is_compliant else 0.00082) * math.sqrt(float(peck_idx))
    else:
        rad = (0.00074 if is_compliant else 0.00082) * math.sqrt(50.0) + 0.00110 * (
            math.sqrt(float(peck_idx)) - math.sqrt(50.0)
        )
    theta = float(peck_idx) * _GOLDEN_ANGLE_RAD
    return rad, min(spiral_max_m, rad) * (
        math.cos(theta) * u_lat + math.sin(theta) * v_lat
    )


@dataclass
class BoreSearchState:
    stage: str
    p_ref: np.ndarray
    r_ref: np.ndarray
    p_center: np.ndarray
    v_filt: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    peck_idx: int = 0
    peck_target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    contact_ticks: int = 0
    rim_ticks: int = 0
    probe_ct: int = 0
    wall_ticks: int = 0
    pre_entered_bore: bool = False
    stage_steps: int = 0
    contact_depth_m: Optional[float] = None
    rim_depth_m: float = 0.0
    lift_rim_m: float = 0.0


@dataclass(frozen=True)
class SearchStepOutput:
    entered_bore: bool = False
    exhausted: bool = False
    p_ref: Optional[np.ndarray] = None
    r_ref: Optional[np.ndarray] = None
    lin_speed: float = 0.035


class BoreMouthSearcher:
    """Inertial-safe, zero-surf peck-spiral searcher from free approach into bore engagement."""

    def __init__(
        self,
        *,
        pose0: Pose,
        axis: np.ndarray,
        spiral_max_m: float,
        max_lat_search_m: float,
        dt: float,
    ) -> None:
        self.pose0 = pose0
        self.axis = axis
        self.u_lat, self.v_lat = orthonormal_basis(axis)
        self.spiral_max_m = float(spiral_max_m)
        self.max_lat_search_m = float(max_lat_search_m)
        self.dt = float(dt)
        self.state = BoreSearchState(
            stage="approach_contact",
            p_ref=pose0.position_m.copy(),
            r_ref=pose0.rotation.copy(),
            p_center=pose0.position_m.copy(),
        )

    def _next_peck(
        self,
        st: BoreSearchState,
        *,
        update_rim: bool,
        depth_m: float,
        is_compliant: bool,
    ) -> bool:
        if update_rim and abs(depth_m - st.rim_depth_m) < 0.009:
            st.rim_depth_m = (
                (0.5 * st.rim_depth_m + 0.5 * depth_m)
                if is_compliant
                else min(st.rim_depth_m, depth_m)
            )
            st.lift_rim_m = st.rim_depth_m
        st.peck_idx += 1
        rad_next, st.peck_target = fermat_offset(
            st.peck_idx,
            self.spiral_max_m,
            self.u_lat,
            self.v_lat,
            is_compliant=is_compliant,
        )
        if rad_next > self.spiral_max_m + 1e-4:
            return False
        st.stage, st.stage_steps, st.rim_ticks, st.probe_ct = "peck_lift", 0, 0, 0
        st.v_filt = np.zeros(3, dtype=float)
        return True

    def step(
        self,
        *,
        cur_pose: Pose,
        depth_m: float,
        lat_vec: np.ndarray,
        f_net: np.ndarray,
        f_axial: float,
        f_orth: np.ndarray,
        probe_vel_mm_s: float,
        is_compliant: bool,
        deep_in_bore: bool,
        axial_preload_n: float,
        t_net: Optional[np.ndarray] = None,
    ) -> SearchStepOutput:
        st = self.state
        st.stage_steps += 1
        dt = self.dt
        live_ax = cur_pose.rotation @ (self.pose0.rotation.T @ self.axis)
        tilt_rad = math.acos(
            float(
                np.clip(
                    np.dot(
                        live_ax / max(float(np.linalg.norm(live_ax)), 1e-9), self.axis
                    ),
                    -1.0,
                    1.0,
                )
            )
        )

        if st.stage == "approach_contact":
            st.contact_ticks = (
                st.contact_ticks + 1
                if f_axial >= (0.55 if is_compliant else 0.75)
                else 0
            )
            if st.contact_ticks >= 2:
                st.contact_depth_m = st.rim_depth_m = st.lift_rim_m = depth_m
                st.p_center = self.pose0.position_m + st.rim_depth_m * self.axis
                st.p_ref = st.p_center.copy()
                if self.spiral_max_m <= 0.0 or deep_in_bore:
                    st.pre_entered_bore = bool(deep_in_bore)
                    return SearchStepOutput(entered_bore=True)
                st.stage, st.stage_steps, st.rim_ticks, st.probe_ct = (
                    "peck_probe",
                    0,
                    0,
                    0,
                )
        elif st.stage in ("peck_lift", "peck_step", "peck_settle"):
            t_vec = np.zeros(3, dtype=float) if t_net is None else t_net
            t_bend_n = float(
                np.linalg.norm(t_vec - float(np.dot(t_vec, self.axis)) * self.axis)
            )
            if float(np.linalg.norm(f_orth)) >= 3.0 or t_bend_n >= 0.40:
                st.wall_ticks += 1
                if st.wall_ticks >= 2:
                    st.pre_entered_bore = True
                    st.contact_depth_m = depth_m
                    st.p_ref = cur_pose.position_m.copy()
                    return SearchStepOutput(entered_bore=True)
            else:
                st.wall_ticks = 0
            if st.stage == "peck_lift":
                if (
                    depth_m <= st.lift_rim_m - 0.0032
                    and float(np.linalg.norm(f_net)) < 1.2
                ) or st.stage_steps >= int(round(0.38 / dt)):
                    st.stage, st.stage_steps = "peck_step", 0
            elif st.stage == "peck_step":
                if float(
                    np.linalg.norm(lat_vec - st.peck_target)
                ) <= 0.00045 or st.stage_steps >= int(round(0.42 / dt)):
                    st.p_ref = cur_pose.position_m.copy()
                    st.stage, st.stage_steps, st.rim_ticks, st.probe_ct = (
                        ("peck_settle" if is_compliant else "peck_probe"),
                        0,
                        0,
                        0,
                    )
            elif st.stage == "peck_settle":
                if st.stage_steps >= max(4, int(round(0.08 / dt))):
                    st.p_ref = cur_pose.position_m.copy()
                    st.stage, st.stage_steps, st.rim_ticks, st.probe_ct = (
                        "peck_probe",
                        0,
                        0,
                        0,
                    )
        elif st.stage == "peck_probe":
            drop_below_rim = depth_m - st.rim_depth_m
            in_chamfer = (
                (
                    (drop_below_rim >= 0.0032 and f_axial < 1.5)
                    or drop_below_rim >= 0.0045
                )
                if is_compliant
                else (drop_below_rim >= 0.0018)
            )
            if (
                drop_below_rim >= 0.0055
                and tilt_rad < 0.14
                and (not is_compliant or f_axial < 1.8 or drop_below_rim >= 0.0095)
            ):
                return SearchStepOutput(entered_bore=True)
            settled_descent = (st.peck_idx == 0) or (
                st.stage_steps >= 3 and depth_m >= st.rim_depth_m - 0.0026
            )
            f_tap = 0.55 if (is_compliant and not in_chamfer) else 1.15
            if settled_descent:
                st.probe_ct = (
                    st.probe_ct + 1
                    if f_axial >= f_tap
                    else (0 if f_axial < 0.40 else st.probe_ct)
                )
                st.rim_ticks = (
                    st.rim_ticks + 1
                    if (
                        f_axial >= f_tap + 0.12
                        and drop_below_rim < 0.0040
                        and probe_vel_mm_s < 4.5
                    )
                    else 0
                )
            else:
                st.probe_ct, st.rim_ticks = 0, 0
            rim_limit = max(
                3,
                int(
                    round(
                        (0.30 if in_chamfer else (0.14 if is_compliant else 0.10)) / dt
                    )
                ),
            )
            flat_lim = max(
                4,
                int(
                    round(
                        (0.42 if in_chamfer else (0.18 if is_compliant else 0.14)) / dt
                    )
                ),
            )
            flat_timeout = (
                (st.probe_ct >= flat_lim)
                and (drop_below_rim < 0.0018)
                and (probe_vel_mm_s < (2.5 if is_compliant else 5.5))
            )
            stalled_on_rim = (st.rim_ticks >= rim_limit) or flat_timeout
            peck_timeout_s = 2.4 if in_chamfer else (1.4 if is_compliant else 0.9)
            timed_out = (
                (st.stage_steps >= int(round(peck_timeout_s / dt)))
                and (probe_vel_mm_s < 3.5)
                and (
                    not is_compliant
                    or f_axial >= 0.40
                    or st.stage_steps >= int(round(2.0 / dt))
                )
            )
            if stalled_on_rim or timed_out:
                update_rim = (
                    stalled_on_rim
                    and settled_descent
                    and f_axial >= f_tap
                    and abs(probe_vel_mm_s) < 2.5
                )
                if not self._next_peck(
                    st,
                    update_rim=update_rim,
                    depth_m=depth_m,
                    is_compliant=is_compliant,
                ):
                    return SearchStepOutput(exhausted=True)

        return self._compute_reference(
            cur_pose=cur_pose,
            depth_m=depth_m,
            f_axial=f_axial,
            f_orth=f_orth,
            t_net=np.zeros(3, dtype=float) if t_net is None else t_net,
            probe_vel_mm_s=probe_vel_mm_s,
            is_compliant=is_compliant,
            axial_preload_n=axial_preload_n,
        )

    def _compute_reference(
        self,
        *,
        cur_pose: Pose,
        depth_m: float,
        f_axial: float,
        f_orth: np.ndarray,
        t_net: np.ndarray,
        probe_vel_mm_s: float,
        is_compliant: bool,
        axial_preload_n: float,
    ) -> SearchStepOutput:
        st, dt = self.state, self.dt
        if st.stage == "peck_lift":
            lat_cur = (
                cur_pose.position_m - self.pose0.position_m
            ) - depth_m * self.axis
            st.p_ref = (
                self.pose0.position_m + (st.lift_rim_m - 0.0035) * self.axis + lat_cur
            )
            st.r_ref = bounded_orientation_step(
                self.pose0.rotation,
                cur_pose.rotation,
                self.axis,
                0.0,
                np.zeros(3),
                dt,
                yaw_spring=8.0,
            )
            lin_speed = 0.022 if is_compliant else 0.036
        elif st.stage == "peck_step":
            st.p_ref = (
                self.pose0.position_m
                + (st.lift_rim_m - 0.0035) * self.axis
                + st.peck_target
            )
            st.r_ref = bounded_orientation_step(
                self.pose0.rotation,
                cur_pose.rotation,
                self.axis,
                0.0,
                np.zeros(3),
                dt,
                yaw_spring=8.0,
            )
            lin_speed = 0.022 if is_compliant else 0.032
        elif st.stage == "peck_settle":
            st.p_ref = (
                self.pose0.position_m
                + (st.lift_rim_m - 0.0035) * self.axis
                + st.peck_target
            )
            st.r_ref = bounded_orientation_step(
                self.pose0.rotation,
                cur_pose.rotation,
                self.axis,
                0.0,
                np.zeros(3),
                dt,
                yaw_spring=8.0,
            )
            lin_speed = 0.015
        else:
            drop_below_rim = depth_m - st.rim_depth_m
            in_chamfer = (st.stage == "peck_probe") and (
                (
                    (drop_below_rim >= 0.0032 and f_axial < 1.5)
                    or drop_below_rim >= 0.0045
                )
                if is_compliant
                else (drop_below_rim >= 0.0018)
            )
            if st.stage == "peck_probe":
                if f_axial < 0.35:
                    v_axial = (
                        0.026
                        if (drop_below_rim >= 0.0015 or not is_compliant)
                        else 0.009
                    )
                else:
                    preload = min(
                        axial_preload_n,
                        (2.2 if in_chamfer else 1.25)
                        if is_compliant
                        else (4.0 if st.peck_idx == 0 else 2.9),
                    )
                    max_v = 0.020 if in_chamfer else 0.012
                    min_v = -0.003 if f_axial > preload + 3.0 else 0.0
                    v_axial = float(np.clip(0.012 * (preload - f_axial), min_v, max_v))
            else:
                v_axial = 0.009 if is_compliant else 0.013
            allow_chamfer_slide = (st.stage == "peck_probe") and (f_axial >= 0.40)
            w_raw = np.zeros(3, dtype=float)
            if allow_chamfer_slide:
                v_raw, w_raw = admittance_twist(
                    f_orth,
                    t_net,
                    force_gain_m_s_per_n=0.016,
                    torque_gain_rad_s_per_nm=0.14 if is_compliant else 0.0,
                    force_deadband_n=0.12 if in_chamfer else 0.35,
                    torque_deadband_nm=0.035,
                    max_lin_m_s=0.024 if in_chamfer else 0.018,
                    max_ang_rad_s=0.08,
                )
                st.v_filt = (
                    0.55 * st.v_filt + 0.45 * v_raw
                    if float(np.linalg.norm(v_raw)) > 1e-6
                    else np.zeros(3, dtype=float)
                )
            else:
                st.v_filt = np.zeros(3, dtype=float)
            v_tcp = self.axis * v_axial + st.v_filt
            probe_center = (
                self.pose0.position_m + st.rim_depth_m * self.axis + st.peck_target
            )
            lat_lim = (
                (0.0026 if in_chamfer else 0.0018)
                if st.stage == "peck_probe"
                else self.max_lat_search_m
            )
            st.p_ref = bounded_position_step(
                st.p_ref, probe_center, self.axis, v_tcp, dt, lat_lim
            )
            st.p_ref = bounded_position_step(
                st.p_ref,
                self.pose0.position_m,
                self.axis,
                np.zeros(3),
                dt,
                self.max_lat_search_m + 0.010,
            )
            w_orth = w_raw - float(np.dot(w_raw, self.axis)) * self.axis
            # Torsional friction linearization: +-2.6 deg @ 2.5 Hz axial dither turns mu=1.2 chamfer friction
            # tangential (mu_eff ~ 0.15 << tan(45 deg)), unlocking 45-deg chamfer self-centering with zero lateral kick!
            yaw_dither = (
                (0.045 * math.sin(2.0 * math.pi * 2.5 * float(st.stage_steps) * dt))
                if (allow_chamfer_slide and is_compliant)
                else 0.0
            )
            st.r_ref = bounded_orientation_step(
                self.pose0.rotation,
                st.r_ref,
                self.axis,
                yaw_dither,
                w_orth,
                dt,
                tilt_spring=(1.5 if allow_chamfer_slide else 6.0),
                yaw_spring=(8.0 if (allow_chamfer_slide and is_compliant) else 6.0),
                max_tilt_rad=0.035,
            )
            lin_speed = 0.035
        return SearchStepOutput(p_ref=st.p_ref, r_ref=st.r_ref, lin_speed=lin_speed)
