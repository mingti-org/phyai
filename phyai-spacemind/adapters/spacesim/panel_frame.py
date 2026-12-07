"""SE(3) target task-panel frame W with nominal prior W0 + post-park 3-DoF RGB-D plane fit (L5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import CameraFrame, Pose, WrenchSample, WrenchWindow
from src.kinematics.camera_geometry import unproject_points
from src.kinematics.plane_fit import fit_plane_ransac_svd
from src.kinematics.transforms import orthonormalize, quat_wxyz_to_matrix, unit

DEFAULT_SERVICE_WORKZONE_BUS_M = (0.60, 0.10, 0.30)
MAX_NOMINAL_WORKZONE_REACH_M = 0.68


@dataclass(frozen=True)
class TargetPanelFrame:
    """Virtual workbench frame W attached to a captured target spacecraft's task panel.

    - ``z_W = 0`` lies on the target task panel face.
    - ``+Z_W`` points outward from the panel toward the service spacecraft.
    - ``+X_W`` / ``+Y_W`` span the panel plane.
    """

    origin_bus_m: np.ndarray
    rotation_bus_from_w: np.ndarray
    source: str = "nominal_w0_fallback"
    inlier_count: int = 0
    tilt_correction_deg: float = 0.0
    height_correction_mm: float = 0.0

    @property
    def rotation_w_from_bus(self) -> np.ndarray:
        return self.rotation_bus_from_w.T

    @property
    def transform_w_from_bus(self) -> np.ndarray:
        t = np.eye(4, dtype=float)
        t[:3, :3] = self.rotation_w_from_bus
        t[:3, 3] = -self.rotation_w_from_bus @ self.origin_bus_m
        return t

    @property
    def transform_bus_from_w(self) -> np.ndarray:
        t = np.eye(4, dtype=float)
        t[:3, :3] = self.rotation_bus_from_w
        t[:3, 3] = self.origin_bus_m
        return t

    @classmethod
    def from_nominal_handoff_goal(
        cls,
        handoff_goal: Mapping[str, Any],
        *,
        workspace_origin_bus_m: Sequence[float] = DEFAULT_SERVICE_WORKZONE_BUS_M,
        max_reach_m: float = MAX_NOMINAL_WORKZONE_REACH_M,
    ) -> "TargetPanelFrame":
        """Build reachable coarse prior W0 strictly from public service workspace & handoff_goal (zero CAD offset)."""
        p_raw = handoff_goal.get("target_position_service_m") or handoff_goal.get(
            "position_service_m"
        )
        if p_raw is None:
            raise ValueError("handoff_goal missing target_position_service_m")
        p_goal = np.asarray(p_raw, dtype=float).reshape(3)
        q_raw = handoff_goal.get("target_orientation_service_wxyz") or handoff_goal.get(
            "orientation_service_wxyz"
        )
        r_bus_from_w = np.eye(3, dtype=float)
        vertical_panel = False
        if q_raw is not None:
            r_tgt = orthonormalize(quat_wxyz_to_matrix(q_raw))
            # Solar-wing handoff presents the task panel facing roughly -X_bus (vertical or pitched, e.g. 10 deg for locking_rod)
            if float((-r_tgt[:, 2])[0]) < -0.7:
                vertical_panel = True
                # Exact task_box orientation relative to target frame: +X_W=-Y_tgt, +Y_W=-X_tgt, +Z_W=-Z_tgt
                r_tgt_from_w = np.array(
                    [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float
                )
                r_bus_from_w = orthonormalize(r_tgt @ r_tgt_from_w)
        fallback = np.asarray(workspace_origin_bus_m, dtype=float).reshape(3)
        # Keep coarse panel prior inside the operating arm's reachable forward work zone.
        if vertical_panel:
            # Track Scene 4 +X_bus donor clearance shifts (e.g. +75..95 mm beyond nominal 1.5285 m handoff)
            # so W0 stays within ~15 mm of the physical target panel face before 3-DoF RGB-D calibration.
            x_shift = (
                max(0.0, float(p_goal[0]) - 1.5285) if float(p_goal[0]) > 1.15 else 0.0
            )
            origin_bus = np.array(
                [
                    float(np.clip(float(fallback[0]) + x_shift, 0.55, 0.80)),
                    float(np.clip(p_goal[1], -0.25, 0.25)),
                    float(np.clip(p_goal[2] + 0.22, 0.15, 0.45)),
                ],
                dtype=float,
            )
        elif float(np.linalg.norm(p_goal)) <= float(max_reach_m):
            origin_bus = p_goal.copy()
        else:
            origin_bus = np.array(
                [
                    min(float(p_goal[0]), float(fallback[0])),
                    float(np.clip(p_goal[1], -0.25, 0.25)),
                    float(np.clip(p_goal[2], 0.15, 0.45)),
                ],
                dtype=float,
            )
        return cls(
            origin_bus_m=origin_bus,
            rotation_bus_from_w=r_bus_from_w,
            source="nominal_w0_fallback",
            inlier_count=0,
            tilt_correction_deg=0.0,
            height_correction_mm=0.0,
        )

    def calibrate_from_wrist_rgbd(
        self,
        operating_wrist_camera: Optional[CameraFrame | Mapping[str, Any]],
        *,
        roi_xy_radius_m: float = 0.25,
        roi_z_half_band_m: float = 0.22,
        max_height_correction_m: float = 0.18,
        max_tilt_deg: float = 15.0,
        min_inliers: int = 120,
    ) -> "TargetPanelFrame":
        """Refine W0 using post-park operating_wrist RGB-D 3-DoF plane fit (height + normal tilt)."""
        if operating_wrist_camera is None:
            return self
        pts_bus = unproject_points(
            operating_wrist_camera, stride=2, min_depth_m=0.05, max_depth_m=1.5
        )
        if pts_bus.shape[0] < min_inliers:
            return self
        pts_w0 = (self.rotation_w_from_bus @ (pts_bus - self.origin_bus_m).T).T
        roi_mask = (
            (np.abs(pts_w0[:, 0]) <= float(roi_xy_radius_m))
            & (np.abs(pts_w0[:, 1]) <= float(roi_xy_radius_m))
            & (np.abs(pts_w0[:, 2]) <= float(roi_z_half_band_m))
        )
        roi_pts = pts_w0[roi_mask]
        fit = fit_plane_ransac_svd(
            roi_pts,
            reference_normal=(0.0, 0.0, 1.0),
            inlier_threshold_m=0.008,
            max_tilt_deg=float(max_tilt_deg),
            min_inliers=int(min_inliers),
        )
        if fit is None:
            return self
        # Project origin (0, 0, z_0) onto fitted plane: n_w0 · ([0, 0, dz] - p_fit) = 0
        nz = float(fit.normal[2])
        if abs(nz) < 0.5:
            return self
        dz_w0 = float(np.dot(fit.normal, fit.point_m)) / nz
        if abs(dz_w0) > float(max_height_correction_m):
            return self

        z_new_w0 = unit(fit.normal)
        x_proj = np.array([1.0, 0.0, 0.0], dtype=float) - float(z_new_w0[0]) * z_new_w0
        x_new_w0 = unit(x_proj)
        y_new_w0 = unit(np.cross(z_new_w0, x_new_w0))
        r_w0_from_wnew = orthonormalize(np.column_stack((x_new_w0, y_new_w0, z_new_w0)))
        r_bus_from_wnew = orthonormalize(self.rotation_bus_from_w @ r_w0_from_wnew)
        origin_bus_new = self.origin_bus_m + self.rotation_bus_from_w @ np.array(
            [0.0, 0.0, dz_w0], dtype=float
        )
        return TargetPanelFrame(
            origin_bus_m=origin_bus_new,
            rotation_bus_from_w=r_bus_from_wnew,
            source="wrist_rgbd_3dof_plane",
            inlier_count=int(fit.inlier_count),
            tilt_correction_deg=round(float(fit.tilt_from_reference_deg), 3),
            height_correction_mm=round(dz_w0 * 1000.0, 2),
        )

    def bus_to_w_point(self, p_bus: Sequence[float]) -> np.ndarray:
        return self.rotation_w_from_bus @ (
            np.asarray(p_bus, dtype=float).reshape(3) - self.origin_bus_m
        )

    def w_to_bus_point(self, p_w: Sequence[float]) -> np.ndarray:
        return self.origin_bus_m + self.rotation_bus_from_w @ np.asarray(
            p_w, dtype=float
        ).reshape(3)

    def transform_pose(self, pose_bus: Pose) -> Pose:
        return Pose.of(
            self.bus_to_w_point(pose_bus.position_m),
            self.rotation_w_from_bus @ pose_bus.rotation,
        )

    def inverse_transform_pose(self, pose_w: Pose) -> Pose:
        return Pose.of(
            self.w_to_bus_point(pose_w.position_m),
            self.rotation_bus_from_w @ pose_w.rotation,
        )

    def transform_cam2base(
        self, cam2base_bus: Sequence[Sequence[float]]
    ) -> List[List[float]]:
        mat = np.asarray(cam2base_bus, dtype=float).reshape(4, 4)
        return (self.transform_w_from_bus @ mat).tolist()

    def transform_wrench(
        self, window: Optional[WrenchWindow]
    ) -> Optional[WrenchWindow]:
        if window is None:
            return None
        r = self.rotation_w_from_bus
        transformed: List[WrenchSample] = []
        for s in window.samples:
            f = r @ np.asarray(s.force_n, dtype=float)
            t = r @ np.asarray(s.torque_nm, dtype=float)
            transformed.append(
                WrenchSample(
                    timestamp_ns=s.timestamp_ns,
                    force_n=(float(f[0]), float(f[1]), float(f[2])),
                    torque_nm=(float(t[0]), float(t[1]), float(t[2])),
                )
            )
        return WrenchWindow.from_samples(frame_name="target_panel", samples=transformed)

    def transform_serial_chain(self, op_decl: Mapping[str, Any]) -> Dict[str, Any]:
        """Prepend exact rigid transform ``T_w_from_bus`` to a ``serial_chain_fk_v1`` declaration."""
        if (
            not isinstance(op_decl, Mapping)
            or op_decl.get("schema") != "serial_chain_fk_v1"
        ):
            raise ValueError("Expected serial_chain_fk_v1 declaration")
        out = dict(op_decl)
        prefix = {
            "name": "target_panel_from_service_bus",
            "position": (-self.rotation_w_from_bus @ self.origin_bus_m).tolist(),
            "rotation": self.rotation_w_from_bus.tolist(),
            "joint_index": None,
            "joint_position": None,
            "joint_axis": None,
        }
        out["segments"] = [
            prefix,
            *[dict(seg) for seg in (op_decl.get("segments") or [])],
        ]
        return out

    def shoulder_in_w(self, op_decl: Mapping[str, Any]) -> Tuple[float, float, float]:
        pos_bus = np.zeros(3, dtype=float)
        rot_bus = np.eye(3, dtype=float)
        for seg in op_decl.get("segments") or []:
            pos_bus = pos_bus + rot_bus @ np.asarray(seg["position"], dtype=float)
            rot_bus = rot_bus @ np.asarray(seg["rotation"], dtype=float)
            if seg.get("joint_index") is not None:
                break
        p_w = self.bus_to_w_point(pos_bus)
        return (float(p_w[0]), float(p_w[1]), float(p_w[2]))


def measure_clamp_axis_roll_error_rad(
    nominal_frame: TargetPanelFrame,
    calibrated_frame: TargetPanelFrame,
    clamp_axis_bus: Sequence[float],
) -> Optional[float]:
    """Measure 1-DoF torsional slip around ``clamp_axis_bus`` from calibrated vs nominal panel normal.

    Returns signed ``theta_rad`` such that rotating the held target by ``-theta_rad`` around
    ``clamp_axis_bus`` aligns the observed panel normal back to the nominal handoff orientation.
    Returns ``None`` when the panel normal is nearly parallel to the clamp axis (unobservable).
    """
    z = unit(np.asarray(clamp_axis_bus, dtype=float).reshape(3))
    n_nom = unit(nominal_frame.rotation_bus_from_w[:, 2])
    n_meas = unit(calibrated_frame.rotation_bus_from_w[:, 2])
    proj_nom = n_nom - float(np.dot(n_nom, z)) * z
    if float(np.linalg.norm(proj_nom)) < 0.5:
        return None
    u = unit(proj_nom)
    v = unit(np.cross(z, u))
    return float(math.atan2(float(np.dot(n_meas, v)), float(np.dot(n_meas, u))))
