"""Wrist depth-cone clearance measurement and encoder-based grasp inference (L1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from src.contracts.pose import CameraFrame, Pose
from src.contracts.robot import Capabilities, GripperReading

from .camera_geometry import decode_depth_metres, scaled_intrinsic_for_depth
from .transforms import approach_axis

TABLE_SLACK_MM = 15.0
EMPTY_BAND_M = 0.003
EMPTY_BAND_FRACTION = 0.04
WIDE_OPEN_FRACTION = 0.90


@dataclass(frozen=True)
class Clearance:
    mm: Optional[float]
    median_mm: Optional[float]
    surface_z_mm: Optional[float]
    points: int
    blind: bool
    near_min_range: bool = False
    reason: str = ""
    at_range_floor: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mm": None if self.mm is None else round(self.mm, 1),
            "median_mm": None if self.median_mm is None else round(self.median_mm, 1),
            "surface_z_mm": None
            if self.surface_z_mm is None
            else round(self.surface_z_mm, 1),
            "points": self.points,
            "blind": self.blind,
            "near_min_range": self.near_min_range,
            "at_range_floor": self.at_range_floor,
            "reason": self.reason,
        }


def _blind(
    reason: str,
    points: int = 0,
    near_min_range: bool = False,
    at_range_floor: bool = False,
) -> Clearance:
    return Clearance(
        mm=None,
        median_mm=None,
        surface_z_mm=None,
        points=points,
        blind=True,
        near_min_range=near_min_range,
        reason=reason,
        at_range_floor=at_range_floor,
    )


def held_to_the_table(
    clearance: Optional[Dict[str, Any]],
    tool: Optional[Pose],
    table_z_m: Optional[float],
    slack_mm: float = TABLE_SLACK_MM,
) -> Optional[Dict[str, Any]]:
    """Clamp downward wrist depth readings that claim a surface below the commissioned table."""
    if (
        not clearance
        or tool is None
        or table_z_m is None
        or float(approach_axis(tool)[2]) > -0.99
    ):
        return clearance
    height = (float(tool.position_m[2]) - float(table_z_m)) * 1000.0
    held = dict(clearance)
    for key in ("mm", "median_mm", "tracked_mm"):
        value = held.get(key)
        if value is not None and float(value) > height + slack_mm:
            held[key] = round(max(height, 0.0), 1)
            held["table_held"] = True
    if held.get("table_held"):
        if clearance.get("mm") is not None:
            held["surface_z_mm"] = round(float(table_z_m) * 1000.0, 1)
        held["reason"] = (
            "wrist depth fell below table plane; clamped to tool height above table. "
            + str(clearance.get("reason") or "")
        ).strip()
    return held


def from_wrist(
    camera: Union[CameraFrame, Mapping[str, Any]],
    flange: Pose,
    control_offset_m: float,
    radius_m: float = 0.04,
    min_range_m: Optional[float] = None,
    min_points: int = 50,
    inner_radius_m: float = 0.0,
) -> Clearance:
    """Measure nearest surface ahead of tool along the approach axis from wrist depth."""
    cam = camera.as_dict() if isinstance(camera, CameraFrame) else camera
    min_r = (
        float(cam.get("depth_min_range_m") or 0.30)
        if min_range_m is None
        else float(min_range_m)
    )
    for key in ("depth_png16", "intrinsic", "cam2base"):
        if not cam.get(key):
            return _blind(f"frame carries no {key}")
    depth = decode_depth_metres(cam)
    if depth is None:
        return _blind("depth image did not decode")

    t_base_flange = np.eye(4, dtype=float)
    t_base_flange[:3, :3] = flange.rotation
    t_base_flange[:3, 3] = flange.position_m
    cam2base = np.asarray(cam["cam2base"], dtype=float).reshape(4, 4)
    t_flange_cam = np.linalg.inv(t_base_flange) @ cam2base
    h, w = depth.shape[:2]
    k = scaled_intrinsic_for_depth(
        np.asarray(cam["intrinsic"], dtype=float).reshape(3, 3), (h, w), cam
    )
    rows, cols = np.mgrid[0:h, 0:w]

    def unproject(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = depth[mask]
        x = (cols[mask] - k[0, 2]) / k[0, 0] * z
        y = (rows[mask] - k[1, 2]) / k[1, 1] * z
        cam_pts = np.stack((x, y, z), axis=1)
        return cam_pts, (t_flange_cam[:3, :3] @ cam_pts.T).T + t_flange_cam[:3, 3]

    def in_cone(in_flange: np.ndarray) -> np.ndarray:
        off_axis = np.hypot(in_flange[:, 0], in_flange[:, 1])
        return (
            (off_axis < radius_m)
            & (off_axis >= inner_radius_m)
            & (in_flange[:, 2] > control_offset_m + 0.005)
        )

    valid = (depth > 0.0) & (depth >= min_r)
    in_cam, in_flange = unproject(valid)
    near = in_cone(in_flange)
    if int(near.sum()) < min_points:
        nearest_ret = float(in_cam[:, 2].min()) if in_cam.size else float("inf")
        return _blind(
            f"no valid points within {radius_m * 1000:.0f} mm of tool axis (nearest={nearest_ret:.3f} m vs min_range={min_r:.2f} m)",
            points=int(near.sum()),
            near_min_range=True,
            at_range_floor=True,
        )

    quantum = float(cam.get("depth_scale", 0.001))
    band = max(2.0 * quantum, min_r * float(cam.get("depth_floor_band_share") or 0.0))
    _, hidden = unproject((depth >= min_r - 2.0 * quantum) & (depth < min_r))
    culled = int(in_cone(hidden).sum()) if hidden.size else 0
    if (
        culled >= max(min_points // 5, 1)
        or float(in_cam[near][:, 2].min()) <= min_r + band
    ):
        return _blind(
            f"surface is inside camera min_range={min_r:.2f} m",
            points=int(near.sum()),
            near_min_range=True,
            at_range_floor=True,
        )

    along = in_flange[near][:, 2] - control_offset_m
    nearest = float(along.min()) * 1000.0
    median = float(np.median(along)) * 1000.0
    down = float(approach_axis(flange)[2])
    surface_z = (
        None
        if down != -1.0
        else float(flange.position_m[2]) * 1000.0
        + down * control_offset_m * 1000.0
        + down * nearest
    )
    ray_dist = float(np.linalg.norm(in_cam[near].mean(axis=0)))
    near_limit = ray_dist <= min_r * 1.25
    return Clearance(
        mm=nearest,
        median_mm=median,
        surface_z_mm=surface_z,
        points=int(near.sum()),
        blind=False,
        near_min_range=near_limit,
        reason=f"surface {ray_dist:.2f} m vs min_range {min_r:.2f} m"
        if near_limit
        else "",
    )


@dataclass(frozen=True)
class Grasp:
    holding: Optional[bool]
    opening_mm: Optional[float] = None
    closed_fraction: Optional[float] = None
    source: str = "unavailable"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "holding": self.holding,
            "opening_mm": None
            if self.opening_mm is None
            else round(self.opening_mm, 2),
            "closed_fraction": None
            if self.closed_fraction is None
            else round(self.closed_fraction, 4),
            "source": self.source,
            "reason": self.reason,
        }


def grasp_from_reading(
    reading: Optional[GripperReading],
    *,
    empty_band_m: float = EMPTY_BAND_M,
    empty_band_fraction: float = EMPTY_BAND_FRACTION,
    wide_open_fraction: float = WIDE_OPEN_FRACTION,
    capabilities: Optional[Capabilities] = None,
) -> Grasp:
    """Objective encoder-based grasp inference from a GripperReading."""
    if capabilities is not None:
        spec = capabilities.arm_spec()
        if spec.gripper_empty_band_m is not None:
            empty_band_m = float(spec.gripper_empty_band_m)
        if spec.gripper_empty_band_fraction is not None:
            empty_band_fraction = float(spec.gripper_empty_band_fraction)
        wide_open_fraction = float(spec.gripper_wide_open_fraction)

    if reading is None:
        return Grasp(holding=None, reason="no gripper reading available")

    opening_mm = (
        None if reading.opening_m is None else float(reading.opening_m) * 1000.0
    )
    fraction: Optional[float] = None
    if reading.opening_m is not None and reading.open_span_m:
        fraction = float(reading.opening_m) / float(reading.open_span_m)
    elif (
        reading.raw is not None
        and reading.raw_open is not None
        and reading.raw_closed is not None
    ):
        span = float(reading.raw_open) - float(reading.raw_closed)
        if abs(span) > 1e-9:
            fraction = (float(reading.raw) - float(reading.raw_closed)) / span

    if (reading.commanded or "").lower() != "close":
        return Grasp(
            holding=None,
            opening_mm=opening_mm,
            closed_fraction=fraction,
            source="n/a",
            reason=f"last command is {reading.commanded or 'none'}",
        )
    empty = reading.opening_m <= empty_band_m if reading.opening_m is not None else None
    if reading.moving and not empty:
        return Grasp(
            holding=None,
            opening_mm=opening_mm,
            closed_fraction=fraction,
            source="n/a",
            reason="jaws still moving",
        )
    if fraction is not None and fraction > wide_open_fraction:
        return Grasp(
            holding=None,
            opening_mm=opening_mm,
            closed_fraction=fraction,
            source="opening" if opening_mm is not None else "raw",
            reason=f"jaw opening {fraction:.0%} exceeds wide-open threshold {wide_open_fraction:.0%}",
        )
    if empty is not None:
        return Grasp(
            holding=not empty,
            opening_mm=opening_mm,
            closed_fraction=fraction,
            source="opening",
            reason=f"{opening_mm:.1f} mm jaw gap vs {empty_band_m * 1000:.1f} mm empty band",
        )
    if fraction is not None:
        holding = fraction > empty_band_fraction
        return Grasp(
            holding=holding,
            opening_mm=opening_mm,
            closed_fraction=fraction,
            source="raw",
            reason=f"normalized jaw travel {fraction:.1%} vs {empty_band_fraction:.0%} empty band",
        )
    return Grasp(
        holding=None,
        opening_mm=opening_mm,
        closed_fraction=fraction,
        source="unavailable",
        reason="no encoder data",
    )
