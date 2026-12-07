"""Workspace table-plane tracking, dead-reckoned clearance, and aim projection helpers (L4a)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.contracts.pose import CameraFrame, Pose
from src.kinematics.camera_geometry import project
from src.kinematics.clearance import Clearance, from_wrist, held_to_the_table
from src.kinematics.transforms import approach_axis


@dataclass
class TablePlane:
    """Tracks the best known horizontal/panel reference plane height in metres."""

    z_m: Optional[float] = None
    source: str = "unmeasured"

    def update(self, z_m: float, source: str) -> None:
        self.z_m = float(z_m)
        self.source = str(source)


class ClearanceTracker:
    """Combines live wrist-depth cone measurements with dead-reckoned motion deltas in blind zones."""

    def __init__(
        self, control_offset_m: float = 0.0, table_z_m: Optional[float] = None
    ) -> None:
        self.control_offset_m = float(control_offset_m)
        self.table_z_m = table_z_m
        self._last_mm: Optional[float] = None
        self._last_pose: Optional[Pose] = None

    def measure(
        self, wrist_camera: Optional[CameraFrame], pose: Pose
    ) -> tuple[Optional[float], bool]:
        """Return ``(clearance_mm, measured_live)``."""
        if wrist_camera is not None and wrist_camera.depth_png16:
            clr: Clearance = from_wrist(wrist_camera, pose, self.control_offset_m)
            if not clr.blind and clr.mm is not None:
                clamped = held_to_the_table(clr.to_dict(), pose, self.table_z_m)
                mm = None if not clamped else clamped.get("mm")
                if mm is not None:
                    self._last_mm = float(mm)
                    self._last_pose = pose
                    return float(mm), True
        if self._last_mm is not None and self._last_pose is not None:
            ax = approach_axis(pose)
            moved_along = (
                float(np.dot(pose.position_m - self._last_pose.position_m, ax)) * 1000.0
            )
            est = max(0.0, self._last_mm - moved_along)
            self._last_mm = est
            self._last_pose = pose
            return est, False
        return None, False


def describe_aim_point(
    camera: Optional[CameraFrame], point_m: Optional[np.ndarray]
) -> str:
    """Return objective pixel/normalized projection of a 3D point in ``camera``, or empty string."""
    if camera is None or point_m is None or camera.width <= 0 or camera.height <= 0:
        return ""
    uv = project(camera, point_m)
    if uv is None:
        return ""
    u_norm = int(round(uv[0] / float(camera.width) * 1000.0))
    v_norm = int(round(uv[1] / float(camera.height) * 1000.0))
    if 0 <= u_norm <= 1000 and 0 <= v_norm <= 1000:
        return f"aim_projection({camera.name})=({u_norm}, {v_norm})/1000"
    return ""
