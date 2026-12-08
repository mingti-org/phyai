"""Strict camera profiles for Enactive EVTBench evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from enactive.core.common.config_loading import load_yaml_mapping, pop_mapping, reject_unknown_keys

from .base import NAVIGATION_RGB_VIEWS


EVTBENCH_CAMERA_PROFILE_SCHEMA = "enactive_evtbench_camera_v1"


@dataclass(frozen=True)
class EVTBenchCameraProfile:
    views: tuple[str, ...]
    mount_height_m: float
    hfov_deg: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "views": list(self.views),
            "mount_height_m": self.mount_height_m,
            "hfov_deg": self.hfov_deg,
        }


def load_evtbench_camera_profile(path: str | Path) -> EVTBenchCameraProfile:
    config_path = Path(path).expanduser()
    payload = load_yaml_mapping(config_path, label="EVTBench camera profile")
    reject_unknown_keys(payload, {"schema", "camera"}, source=str(config_path))
    schema = str(payload.pop("schema", "")).strip()
    if schema != EVTBENCH_CAMERA_PROFILE_SCHEMA:
        raise ValueError(
            f"{config_path}.schema must be {EVTBENCH_CAMERA_PROFILE_SCHEMA!r}, got {schema!r}"
        )

    camera = pop_mapping(payload, "camera", source=str(config_path))
    reject_unknown_keys(
        camera,
        {"views", "mount_height_m", "hfov_deg"},
        source=f"{config_path}.camera",
    )
    missing = [name for name in ("mount_height_m", "hfov_deg") if name not in camera]
    if missing:
        raise ValueError(f"{config_path}.camera is missing required fields: {', '.join(missing)}")

    if "views" in camera:
        raw_views = camera["views"]
        if not isinstance(raw_views, list) or not all(isinstance(item, str) for item in raw_views):
            raise ValueError(f"{config_path}.camera.views must be a list of view names")
        if tuple(item.strip().lower() for item in raw_views) != NAVIGATION_RGB_VIEWS:
            raise ValueError(f"{config_path}.camera.views must be {list(NAVIGATION_RGB_VIEWS)!r}, got {raw_views!r}")

    mount_height = camera["mount_height_m"]
    if type(mount_height) not in {int, float}:
        raise ValueError(f"{config_path}.camera.mount_height_m must be numeric")
    mount_height_m = float(mount_height)
    if not math.isfinite(mount_height_m) or mount_height_m <= 0.0:
        raise ValueError(f"{config_path}.camera.mount_height_m must be finite and positive")

    hfov = camera["hfov_deg"]
    if type(hfov) is not int:
        raise ValueError(f"{config_path}.camera.hfov_deg must be an integer")
    if not 1 <= hfov < 180:
        raise ValueError(f"{config_path}.camera.hfov_deg must be in [1, 180)")

    return EVTBenchCameraProfile(
        views=NAVIGATION_RGB_VIEWS,
        mount_height_m=mount_height_m,
        hfov_deg=hfov,
    )


__all__ = [
    "EVTBENCH_CAMERA_PROFILE_SCHEMA",
    "EVTBenchCameraProfile",
    "load_evtbench_camera_profile",
]
