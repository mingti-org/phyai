"""SO(3)/SE(3) rotation utilities with zero simulator assumptions (L1)."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import DOWN, DOWN_WITHIN_DEG, Pose

__all__ = [
    "approach_axis",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "matrix_to_quat_wxyz",
    "orthonormalize",
    "quat_wxyz_to_matrix",
    "rotation_magnitude",
    "rotation_vector",
    "rotvec_to_matrix",
    "unit",
]


def unit(vector: Iterable[float]) -> np.ndarray:
    """Normalize a vector, refusing zero vectors instead of producing NaN."""
    v = np.asarray(list(vector), dtype=float)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("a zero vector names no direction")
    return v / norm


def orthonormalize(matrix: np.ndarray) -> np.ndarray:
    """Project a near-orthonormal 3x3 matrix onto SO(3) via SVD."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=float).reshape(3, 3))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def axis_angle_to_matrix(axis: Iterable[float], angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix; zero angle or zero axis yields identity."""
    a = np.asarray(list(axis), dtype=float).reshape(3)
    norm = float(np.linalg.norm(a))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=float)
    a = a / norm
    k = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=float
    )
    return (
        np.eye(3, dtype=float)
        + math.sin(angle_rad) * k
        + (1.0 - math.cos(angle_rad)) * (k @ k)
    )


def rotation_magnitude(rot: np.ndarray) -> float:
    """Geodesic rotation angle in radians."""
    cos_theta = (float(np.trace(np.asarray(rot, dtype=float)[:3, :3])) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, cos_theta)))


def matrix_to_axis_angle(rot: np.ndarray) -> Tuple[np.ndarray, float]:
    """Convert 3x3 rotation matrix to ``(unit_axis, angle_rad)``."""
    r = np.asarray(rot, dtype=float).reshape(3, 3)
    angle = rotation_magnitude(r)
    if angle < 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=float), 0.0
    if abs(angle - math.pi) < 1e-6:
        m = (r + np.eye(3, dtype=float)) / 2.0
        diag = np.sqrt(np.clip(np.diag(m), 0.0, 1.0))
        k = int(np.argmax(diag))
        axis = m[:, k] / diag[k] if diag[k] > 1e-9 else np.eye(3, dtype=float)[k]
        return axis / float(np.linalg.norm(axis)), angle
    axis = np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float
    )
    return axis / (2.0 * math.sin(angle)), angle


def rotation_vector(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 3D rotation vector ``axis * angle_rad``."""
    axis, angle = matrix_to_axis_angle(rot)
    if not math.isfinite(angle) or angle < 1e-12:
        return np.zeros(3, dtype=float)
    return np.asarray(axis, dtype=float) * float(angle)


def rotvec_to_matrix(rv: Sequence[float]) -> np.ndarray:
    """Convert 3D rotation vector ``axis * angle_rad`` to 3x3 rotation matrix."""
    vec = np.asarray(rv, dtype=float).reshape(3)
    ang = float(np.linalg.norm(vec))
    if ang < 1e-12:
        return np.eye(3, dtype=float)
    return axis_angle_to_matrix(vec / ang, ang)


def quat_wxyz_to_matrix(q: Iterable[float]) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise ValueError("a zero quaternion names no rotation")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat_wxyz(rot: np.ndarray) -> List[float]:
    """Convert 3x3 rotation matrix to unit quaternion ``[w, x, y, z]``."""
    r = np.asarray(rot, dtype=float).reshape(3, 3)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array(
            [
                0.25 * s,
                (r[2, 1] - r[1, 2]) / s,
                (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s,
            ]
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        q = np.array(
            [
                (r[2, 1] - r[1, 2]) / s,
                0.25 * s,
                (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s,
            ]
        )
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        q = np.array(
            [
                (r[0, 2] - r[2, 0]) / s,
                (r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                (r[1, 2] + r[2, 1]) / s,
            ]
        )
    else:
        s = math.sqrt(max(1e-12, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        q = np.array(
            [
                (r[1, 0] - r[0, 1]) / s,
                (r[0, 2] + r[2, 0]) / s,
                (r[1, 2] + r[2, 1]) / s,
                0.25 * s,
            ]
        )
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q = q / n
    return [float(v) for v in q]


def approach_axis(
    pose: Optional[Pose],
    *,
    snap_down: bool = True,
    local_axis: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Unit vector the tool fingers point along in the active frame."""
    if pose is None:
        return DOWN.copy()
    local = (
        np.array([0.0, 0.0, 1.0], dtype=float)
        if local_axis is None
        else np.asarray(local_axis, dtype=float).reshape(3)
    )
    axis = np.asarray(pose.rotation, dtype=float) @ local
    norm = float(np.linalg.norm(axis))
    axis = DOWN.copy() if norm < 1e-12 else axis / norm
    if snap_down and abs(axis[2]) >= math.cos(math.radians(DOWN_WITHIN_DEG)):
        return DOWN.copy()
    return axis
