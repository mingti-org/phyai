"""Calibrated RGB-D cooperative docking interface 6-DoF pose and velocity tracker (L2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.contracts.pose import CameraFrame, Pose
from src.kinematics.camera_geometry import unproject_points
from src.kinematics.plane_fit import (
    fit_plane_ransac_svd,
    measure_cluster_principal_axes,
)
from src.kinematics.transforms import (
    orthonormalize,
    rotation_vector,
    rotvec_to_matrix,
    unit,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass(frozen=True)
class DockingInterfacePrior:
    """Configurable geometric ROI prior for cooperative square docking interface tracking."""

    min_depth_m: float = 0.05
    max_depth_m: float = 1.60
    roi_min_z_grip_m: float = -0.95
    roi_max_z_grip_m: float = -0.015
    roi_max_radius_m: float = 0.35
    plane_inlier_threshold_m: float = 0.008
    plane_max_tilt_deg: float = 40.0
    min_inliers: int = 80
    protrusion_min_m: float = 0.010
    protrusion_max_m: float = 0.038
    cluster_radius_m: float = 0.085
    bracket_min_span_mm: float = 55.0
    bracket_max_span_mm: float = 135.0
    pos_ema_alpha: float = 0.45
    rot_ema_alpha: float = 0.40
    vel_ema_alpha: float = 0.25
    max_velocity_m_s: float = 0.08


@dataclass(frozen=True)
class InterfacePoseEstimate:
    """Estimated cooperative docking interface pose and linear velocity in the active frame."""

    position_m: np.ndarray
    rotation: np.ndarray
    velocity_m_s: np.ndarray
    inlier_count: int
    confidence: float


def _tangent_basis(
    z_axis: np.ndarray, hint_x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    proj = hint_x - float(np.dot(hint_x, z_axis)) * z_axis
    if float(np.linalg.norm(proj)) < 1e-6:
        fallback = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(z_axis[0])) < 0.8
            else np.array([0.0, 1.0, 0.0])
        )
        proj = fallback - float(np.dot(fallback, z_axis)) * z_axis
    e1 = unit(proj)
    e2 = unit(np.cross(z_axis, e1))
    return e1, e2


def _densest_2d_cluster(uv: np.ndarray, radius_m: float) -> np.ndarray:
    """Select the densest compact 2D cluster (isolates the docking bracket from stray pins)."""
    cell = 0.025
    grid = np.floor(uv / cell).astype(np.int64)
    uniq, counts = np.unique(grid, axis=0, return_counts=True)
    best_cell = uniq[int(np.argmax(counts))]
    seed_center = (best_cell.astype(float) + 0.5) * cell
    mask = np.linalg.norm(uv - seed_center, axis=1) <= radius_m
    if int(mask.sum()) < 20:
        return uv
    refined_center = np.median(uv[mask], axis=0)
    mask2 = np.linalg.norm(uv - refined_center, axis=1) <= radius_m
    return uv[mask2] if int(mask2.sum()) >= 20 else uv[mask]


def _pick_closest_4fold_axis(
    d0: np.ndarray, d1: np.ndarray, ref_x: np.ndarray
) -> np.ndarray:
    candidates = (d0, -d0, d1, -d1)
    dots = [float(np.dot(c, ref_x)) for c in candidates]
    return unit(candidates[int(np.argmax(dots))])


class CaptureInterfaceTracker:
    """Zero-truth RGB-D point-cloud tracker estimating docking interface pose & velocity."""

    def __init__(self, prior: Optional[DockingInterfacePrior] = None) -> None:
        self.prior = prior or DockingInterfacePrior()
        self._last_pos: Optional[np.ndarray] = None
        self._last_rot: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None
        self._vel = np.zeros(3, dtype=float)
        self._locked_bracket: bool = False

    def reset(self) -> None:
        self._last_pos = None
        self._last_rot = None
        self._last_t = None
        self._vel = np.zeros(3, dtype=float)
        self._locked_bracket = False

    def update(
        self,
        camera: Optional[CameraFrame],
        sim_time_s: float,
        *,
        grip_pose: Optional[Pose] = None,
    ) -> Optional[InterfacePoseEstimate]:
        if camera is None or camera.cam2base is None or camera.depth_png16 is None:
            return None
        pts = unproject_points(
            camera,
            stride=2,
            min_depth_m=self.prior.min_depth_m,
            max_depth_m=self.prior.max_depth_m,
        )
        if pts.shape[0] < self.prior.min_inliers:
            return None

        c2b = np.asarray(camera.cam2base, dtype=float).reshape(4, 4)
        if grip_pose is not None:
            p_g = grip_pose.position_m
            r_g = grip_pose.rotation
            d_g = (pts - p_g) @ r_g
            roi_mask = (
                (d_g[:, 2] < self.prior.roi_max_z_grip_m)
                & (d_g[:, 2] > self.prior.roi_min_z_grip_m)
                & (np.hypot(d_g[:, 0], d_g[:, 1]) < self.prior.roi_max_radius_m)
            )
            roi_pts = pts[roi_mask]
            ref_normal = unit(r_g[:, 2])
            hint_x = self._last_rot[:, 0] if self._last_rot is not None else r_g[:, 0]
        else:
            roi_pts = pts
            ref_normal = unit(-c2b[:3, 2])
            hint_x = self._last_rot[:, 0] if self._last_rot is not None else c2b[:3, 0]

        if roi_pts.shape[0] < self.prior.min_inliers:
            return None

        fit = fit_plane_ransac_svd(
            roi_pts,
            reference_normal=ref_normal,
            inlier_threshold_m=self.prior.plane_inlier_threshold_m,
            max_tilt_deg=self.prior.plane_max_tilt_deg,
            min_inliers=self.prior.min_inliers,
        )
        if fit is None:
            return None

        z_axis = unit(fit.normal)
        e1, e2 = _tangent_basis(z_axis, hint_x)
        signed_h = (roi_pts - fit.point_m) @ z_axis
        prot_mask = (signed_h >= self.prior.protrusion_min_m) & (
            signed_h <= self.prior.protrusion_max_m
        )
        prot_pts = roi_pts[prot_mask]

        pos_raw: Optional[np.ndarray] = None
        rot_raw: Optional[np.ndarray] = None
        used_inliers = fit.inlier_count
        bracket_matched = False

        if prot_pts.shape[0] >= 40:
            rel = prot_pts - fit.point_m
            uv = np.column_stack((rel @ e1, rel @ e2))
            cluster_uv = _densest_2d_cluster(uv, self.prior.cluster_radius_m)
            if cv2 is not None and cluster_uv.shape[0] >= 40:
                rect = cv2.minAreaRect((cluster_uv * 1000.0).astype(np.float32))
                (cu_mm, cv_mm), (w_mm, h_mm), angle_deg = rect
                lo_span, hi_span = (
                    min(float(w_mm), float(h_mm)),
                    max(float(w_mm), float(h_mm)),
                )
                if (
                    self.prior.bracket_min_span_mm <= lo_span
                    and hi_span <= self.prior.bracket_max_span_mm
                ):
                    pos_raw = (
                        fit.point_m
                        + (float(cu_mm) / 1000.0) * e1
                        + (float(cv_mm) / 1000.0) * e2
                    )
                    th = math.radians(float(angle_deg))
                    d0 = math.cos(th) * e1 + math.sin(th) * e2
                    d1 = -math.sin(th) * e1 + math.cos(th) * e2
                    x_axis = _pick_closest_4fold_axis(d0, d1, hint_x)
                    y_axis = unit(np.cross(z_axis, x_axis))
                    rot_raw = orthonormalize(np.column_stack((x_axis, y_axis, z_axis)))
                    used_inliers = int(cluster_uv.shape[0])
                    bracket_matched = True
                    self._locked_bracket = True
            if pos_raw is None and not self._locked_bracket:
                c_med = np.median(cluster_uv, axis=0)
                pos_raw = fit.point_m + float(c_med[0]) * e1 + float(c_med[1]) * e2
                x_axis = unit(e1)
                y_axis = unit(np.cross(z_axis, x_axis))
                rot_raw = orthonormalize(np.column_stack((x_axis, y_axis, z_axis)))
                used_inliers = int(cluster_uv.shape[0])
        elif not self._locked_bracket:
            # Fallback for pure planar targets (no raised docking collar)
            inlier_mask = np.abs(signed_h) <= self.prior.plane_inlier_threshold_m
            pca = measure_cluster_principal_axes(roi_pts[inlier_mask])
            if pca is None:
                return None
            centroid, axes, _ = pca
            x_cand = axes[0] - float(np.dot(axes[0], z_axis)) * z_axis
            x_axis = unit(x_cand) if float(np.linalg.norm(x_cand)) >= 1e-6 else e1
            if float(np.dot(x_axis, hint_x)) < 0.0:
                x_axis = -x_axis
            y_axis = unit(np.cross(z_axis, x_axis))
            pos_raw = centroid
            rot_raw = orthonormalize(np.column_stack((x_axis, y_axis, z_axis)))

        if pos_raw is None or rot_raw is None:
            return None
        if (
            self._locked_bracket
            and self._last_pos is not None
            and self._last_rot is not None
        ):
            if not bracket_matched:
                return None
            jump_m = float(np.linalg.norm(pos_raw - self._last_pos))
            jump_rad = float(
                np.linalg.norm(rotation_vector(rot_raw @ self._last_rot.T))
            )
            if jump_m > 0.030 or jump_rad > math.radians(10.0):
                return None
        if (
            self._last_pos is not None
            and self._last_rot is not None
            and self._last_t is not None
        ):
            dt = max(1e-3, float(sim_time_s) - self._last_t)
            pos = (
                self.prior.pos_ema_alpha * pos_raw
                + (1.0 - self.prior.pos_ema_alpha) * self._last_pos
            )
            raw_vel = (pos - self._last_pos) / dt
            v_norm = float(np.linalg.norm(raw_vel))
            if v_norm > self.prior.max_velocity_m_s:
                raw_vel = raw_vel * (self.prior.max_velocity_m_s / v_norm)
            self._vel = (
                self.prior.vel_ema_alpha * raw_vel
                + (1.0 - self.prior.vel_ema_alpha) * self._vel
            )
            delta_rot = rotation_vector(rot_raw @ self._last_rot.T)
            rot = orthonormalize(
                rotvec_to_matrix(self.prior.rot_ema_alpha * delta_rot) @ self._last_rot
            )
        else:
            pos = pos_raw.copy()
            rot = rot_raw.copy()
            self._vel = np.zeros(3, dtype=float)

        self._last_pos = pos.copy()
        self._last_rot = rot.copy()
        self._last_t = float(sim_time_s)
        conf = float(min(1.0, fit.inlier_ratio * 1.2))
        return InterfacePoseEstimate(
            position_m=pos,
            rotation=rot,
            velocity_m_s=self._vel.copy(),
            inlier_count=used_inliers,
            confidence=conf,
        )
