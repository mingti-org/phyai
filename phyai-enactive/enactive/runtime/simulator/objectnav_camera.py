"""Camera calibration consumed by the HM3D and OVON native workers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path

from .base import NAVIGATION_RGB_VIEWS


@dataclass(frozen=True)
class ObjectNavCameraProfile:
    width: int
    height: int
    hfov: int
    camera_height: float
    min_depth: float
    max_depth: float
    views: dict[str, tuple[float, float, float]]


def _finite_number(value: object, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def load_objectnav_camera_profile(
    path: str | Path, *, requested_views: Sequence[str]
) -> ObjectNavCameraProfile:
    """Resolve OmegaConf values and check sensor geometry before native construction."""
    from omegaconf import OmegaConf

    source = f"ObjectNav camera profile {path}"
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{source} must be a mapping")
    required = {"width", "height", "hfov", "camera_height", "min_depth", "max_depth", "views"}
    unknown = payload.keys() - required - {"name"}
    missing = required - payload.keys()
    if missing or unknown:
        raise ValueError(f"{source} has missing fields {sorted(missing)} and unknown fields {sorted(unknown, key=str)}")

    width, height = payload["width"], payload["height"]
    if any(type(size) is not int or size <= 0 for size in (width, height)):
        raise ValueError(f"{source} width and height must be positive integers")
    hfov = _finite_number(payload["hfov"], f"{source}.hfov")
    if not 1 <= hfov < 180:
        raise ValueError(f"{source}.hfov must be in [1, 180) degrees")
    camera_height = _finite_number(payload["camera_height"], f"{source}.camera_height")
    if camera_height <= 0:
        raise ValueError(f"{source}.camera_height must be positive")
    min_depth = _finite_number(payload["min_depth"], f"{source}.min_depth")
    max_depth = _finite_number(payload["max_depth"], f"{source}.max_depth")
    if not 0 <= min_depth < max_depth:
        raise ValueError(f"{source} requires 0 <= min_depth < max_depth")

    raw_views = payload["views"]
    if not isinstance(raw_views, dict) or set(raw_views) - set(NAVIGATION_RGB_VIEWS):
        raise ValueError(f"{source}.views must map canonical names {NAVIGATION_RGB_VIEWS} to orientations")
    missing_views = [name for name in dict.fromkeys((*requested_views, "front")) if name not in raw_views]
    if missing_views:
        raise ValueError(f"{source} lacks requested views: {missing_views}")
    views = {}
    for name, orientation in raw_views.items():
        field = f"{source}.views.{name}"
        if not isinstance(orientation, list) or len(orientation) != 3:
            raise ValueError(f"{field} must contain three orientation values in radians")
        pitch, yaw, roll = (_finite_number(value, field) for value in orientation)
        if pitch != 0 or roll != 0:
            raise ValueError(f"{field} requires a fixed horizontal orientation (zero pitch and roll)")
        views[name] = (pitch, yaw, roll)
    return ObjectNavCameraProfile(width, height, int(hfov), camera_height, min_depth, max_depth, views)
