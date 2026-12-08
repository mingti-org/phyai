"""Planar world geometry in the episode-relative navigation frame."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def relative_pose(pose: Any, origin: Any) -> np.ndarray:
    """World SE(2) to episode-relative forward/left/meters/yaw-degrees."""
    x, y, yaw = np.asarray(pose, dtype=np.float64)
    ox, oy, heading = np.asarray(origin, dtype=np.float64)
    c, s = math.cos(heading), math.sin(heading)
    return np.asarray([
        c * (x - ox) + s * (y - oy),
        -s * (x - ox) + c * (y - oy),
        math.degrees((yaw - heading + math.pi) % (2 * math.pi) - math.pi),
    ], dtype=np.float32)


def relative_xy(path_xy: Any, origin: Any) -> list[list[float]]:
    """World XY polyline to the episode-relative frame used by the policy."""
    points = np.asarray(path_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Navigation reference path must be a finite [N, 2] polyline")
    ox, oy, heading = np.asarray(origin, dtype=np.float64)
    delta = points - np.asarray([ox, oy], dtype=np.float64)
    cosine, sine = math.cos(heading), math.sin(heading)
    result = np.stack(
        [cosine * delta[:, 0] + sine * delta[:, 1], -sine * delta[:, 0] + cosine * delta[:, 1]],
        axis=1,
    )
    return result.astype(np.float32).tolist()
