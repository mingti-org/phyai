"""Generic 3-DoF RANSAC + SVD point-cloud plane fitting and cluster principal axes (L1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .transforms import unit


@dataclass(frozen=True)
class PlaneFitResult:
    """Fitted 3D plane ``normal · (p - point) = 0`` with inlier quality metrics."""

    point_m: np.ndarray
    normal: np.ndarray
    inlier_count: int
    total_points: int
    residual_rms_m: float
    tilt_from_reference_deg: float

    @property
    def inlier_ratio(self) -> float:
        return (
            0.0
            if self.total_points <= 0
            else float(self.inlier_count) / float(self.total_points)
        )


def _svd_plane(
    points: np.ndarray, reference_normal: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = unit(vt[-1])
    if float(np.dot(normal, reference_normal)) < 0.0:
        normal = -normal
    signed = centered @ normal
    rms = float(np.sqrt(np.mean(signed * signed)))
    return centroid, normal, rms


def fit_plane_ransac_svd(
    points: np.ndarray,
    *,
    reference_normal: Sequence[float] = (0.0, 0.0, 1.0),
    inlier_threshold_m: float = 0.008,
    max_tilt_deg: float = 15.0,
    min_inliers: int = 120,
    max_iters: int = 120,
    seed: int = 0,
) -> Optional[PlaneFitResult]:
    """Fit a dominant 3-DoF plane (offset + 2D normal tilt) via deterministic RANSAC + SVD."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < max(3, int(min_inliers)):
        return None
    ref_n = unit(reference_normal)
    cos_min = math.cos(math.radians(float(max_tilt_deg)))
    rng = np.random.default_rng(int(seed))
    n_pts = pts.shape[0]
    best_mask: Optional[np.ndarray] = None
    best_count = 0

    for _ in range(max(1, int(max_iters))):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        cross = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(cross))
        if norm < 1e-8:
            continue
        cand_n = cross / norm
        if float(np.dot(cand_n, ref_n)) < 0.0:
            cand_n = -cand_n
        if float(np.dot(cand_n, ref_n)) < cos_min:
            continue
        dist = np.abs((pts - p0) @ cand_n)
        mask = dist <= float(inlier_threshold_m)
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask

    if best_mask is None or best_count < int(min_inliers):
        return None

    inliers = pts[best_mask]
    centroid, normal, rms = _svd_plane(inliers, ref_n)
    # One refinement pass using SVD plane
    refined_mask = np.abs((pts - centroid) @ normal) <= float(inlier_threshold_m)
    if int(refined_mask.sum()) >= int(min_inliers):
        centroid, normal, rms = _svd_plane(pts[refined_mask], ref_n)
        inlier_count = int(refined_mask.sum())
    else:
        inlier_count = best_count
    tilt_deg = math.degrees(
        math.acos(min(1.0, max(-1.0, float(np.dot(normal, ref_n)))))
    )
    if tilt_deg > float(max_tilt_deg):
        return None
    return PlaneFitResult(
        point_m=centroid,
        normal=normal,
        inlier_count=inlier_count,
        total_points=n_pts,
        residual_rms_m=rms,
        tilt_from_reference_deg=tilt_deg,
    )


def measure_cluster_principal_axes(
    points: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return ``(centroid_m, axes_3x3, spans_m)`` via PCA on a 3D point cluster."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 6:
        return None
    centroid = np.median(pts, axis=0)
    centered = pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    low = np.percentile(proj, 5.0, axis=0)
    high = np.percentile(proj, 95.0, axis=0)
    spans = np.maximum(high - low, 0.0)
    return centroid, vt, spans
