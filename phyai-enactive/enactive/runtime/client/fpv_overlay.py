"""Project the model's execution prefix in the client dashboard.

The server returns ``trajectory`` = start pose + the selected waypoints (normally
the first 8; one in DAgger single-step mode), model-frame
``[x_forward, y_left, z, yaw_deg]`` relative to the CURRENT pose -- i.e. ground
positions the robot is about to reach. These are projected onto the FPV camera
image with a pinhole model (camera at ``camera_height``, looking forward, optional
downward ``pitch``), so the operator sees where the policy intends to go.

Camera optical frame (OpenCV): +X right, +Y down, +Z forward.
Robot/model frame: +x forward, +y left, +z up. Mapping (level camera):
    Z_cam = x_forward ;  X_cam = -y_left ;  Y_cam = camera_height - z
then pinhole: u = fx*X_cam/Z_cam + cx,  v = fy*Y_cam/Z_cam + cy.
"""

from __future__ import annotations

import math

import numpy as np


def _intrinsics(w: int, h: int, hfov_deg: float) -> tuple[float, float, float, float]:
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return fx, fx, w / 2.0, h / 2.0  # square pixels, principal point at center


def project_waypoints(
    trajectory,
    w: int,
    h: int,
    *,
    camera_height: float = 0.88,
    hfov_deg: float = 79.0,
    pitch_deg: float = 0.0,
):
    """Return [(u, v) | None] pixel coords for each waypoint (None = behind camera)."""
    fx, fy, cx, cy = _intrinsics(w, h, hfov_deg)
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    out: list[tuple[int, int] | None] = []
    for wp in trajectory or []:
        xf = float(wp[0])
        yl = float(wp[1])
        zw = float(wp[2]) if len(wp) > 2 else 0.0
        xc = -yl
        yc = camera_height - zw
        zc = xf
        # camera pitched DOWN by pitch_deg about the right axis: rotate the point
        # by +pitch so near ground rises into view (v decreases).
        yc, zc = yc * cp - zc * sp, yc * sp + zc * cp
        if zc <= 0.05:  # at/behind the image plane
            out.append(None)
            continue
        out.append((int(round(fx * xc / zc + cx)), int(round(fy * yc / zc + cy))))
    return out


def draw_trajectory_on_fpv(
    frame_bgr: np.ndarray,
    trajectory,
    *,
    camera_height: float = 0.88,
    hfov_deg: float = 79.0,
    pitch_deg: float = 0.0,
    color: tuple[int, int, int] = (0, 230, 0),
) -> np.ndarray:
    """Draw the projected 8-point trajectory (polyline + dots) on a copy of the FPV."""
    import cv2

    out = np.ascontiguousarray(frame_bgr).copy()
    h, w = out.shape[:2]
    pts = project_waypoints(trajectory, w, h, camera_height=camera_height, hfov_deg=hfov_deg, pitch_deg=pitch_deg)
    prev = None
    for i, p in enumerate(pts):
        if p is None:
            prev = None
            continue
        if prev is not None:
            cv2.line(out, prev, p, (0, 0, 0), 7, cv2.LINE_AA)  # dark halo
            cv2.line(out, prev, p, color, 4, cv2.LINE_AA)  # cv2 clips off-image segments
        prev = p
    # dots on top (bigger for the endpoint = the goal of this 8-pt plan)
    for i, p in enumerate(pts):
        if p is None:
            continue
        last = i == len(pts) - 1
        cv2.circle(out, p, 11 if last else 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, p, 8 if last else 5, (0, 200, 255) if last else color, -1, cv2.LINE_AA)
    n = sum(1 for p in pts if p is not None)
    cv2.putText(
        out, f"traj: {n}/{len(pts)} wp projected", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        out, f"traj: {n}/{len(pts)} wp projected", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
    )
    return out
