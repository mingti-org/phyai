"""INSIGHT configuration and conversion to the shared navigation contract."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS
from enactive.runtime.simulator.canonical import CANONICAL_OBSERVATION_PROTOCOL
from enactive.runtime.simulator.continuous import canonical_continuous_client_capabilities


INSIGHT_BENCHMARK = "insight-bench-v1@1.0.0"


def _positive(value, field: str, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a positive number")
    if not math.isfinite(value) or value <= 0 or (integer and not isinstance(value, int)):
        raise ValueError(f"invalid {field}: {value!r}")
    return value


@dataclass(frozen=True)
class InsightConfig:
    episodes_path: Path
    scene_root: Path
    benchmark: str
    camera: dict[str, Any]
    control: dict[str, Any]
    chunk_execute_horizon: int = 8

    @classmethod
    def load(cls, path: str | Path) -> InsightConfig:
        path = Path(path).resolve()
        return cls.from_dict(yaml.safe_load(path.read_text()), base_dir=path.parent)

    @classmethod
    def from_dict(cls, payload: Mapping, *, base_dir: Path | None = None) -> InsightConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("INSIGHT config must be a YAML mapping")
        required = {"episodes_path", "scene_root", "camera", "control"}
        if required - payload.keys() or payload.keys() - required - {"benchmark", "chunk_execute_horizon"}:
            raise ValueError(f"INSIGHT config fields: required={sorted(required)}, received={sorted(payload)}")
        base_dir = base_dir or Path.cwd()
        paths = {}
        for key in ("episodes_path", "scene_root"):
            if not isinstance(payload[key], str) or not payload[key].strip():
                raise ValueError(f"INSIGHT config requires {key}")
            paths[key] = (base_dir / payload[key]).resolve()
        if payload.get("benchmark", INSIGHT_BENCHMARK) != INSIGHT_BENCHMARK:
            raise ValueError(f"INSIGHT requires benchmark={INSIGHT_BENCHMARK}")
        if not isinstance(payload["camera"], Mapping) or not isinstance(payload["control"], Mapping):
            raise ValueError("INSIGHT camera and control must be mappings")
        camera = dict(payload["camera"])
        camera_keys = {"width", "height", "hfov_deg", "height_m", "view_yaw_offsets_deg"}
        if set(camera) != camera_keys:
            raise ValueError(f"camera requires exactly {sorted(camera_keys)}")
        for field in ("width", "height"):
            _positive(camera[field], f"camera.{field}", integer=True)
        _positive(camera["height_m"], "camera.height_m")
        if not 0 < _positive(camera["hfov_deg"], "camera.hfov_deg") < 180:
            raise ValueError("camera.hfov_deg must be below 180")
        offsets = camera["view_yaw_offsets_deg"]
        if not isinstance(offsets, dict) or set(offsets) != set(NAVIGATION_RGB_VIEWS):
            raise ValueError(f"camera requires views {NAVIGATION_RGB_VIEWS}")
        if offsets["front"] != 0 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                                       not math.isfinite(v) for v in offsets.values()):
            raise ValueError("camera yaw offsets must be finite; front must be zero")
        camera["view_yaw_offsets_deg"] = {name: float(offsets[name]) for name in NAVIGATION_RGB_VIEWS}
        control = dict(payload["control"])
        control_keys = {"dt_sec", "max_steps", "max_horizontal_step_m", "max_yaw_step_deg"}
        if set(control) != control_keys:
            raise ValueError(f"control requires exactly {sorted(control_keys)}")
        for key, value in control.items():
            _positive(value, f"control.{key}", integer=key == "max_steps")
        horizon = payload.get("chunk_execute_horizon", 8)
        _positive(horizon, "chunk_execute_horizon", integer=True)
        if horizon > 16:
            raise ValueError("chunk_execute_horizon must be in 1..16")
        return cls(**paths, benchmark=INSIGHT_BENCHMARK, camera=camera, control=control,
                   chunk_execute_horizon=horizon)

    def as_dict(self) -> dict:
        return {"episodes_path": str(self.episodes_path), "scene_root": str(self.scene_root),
                "benchmark": self.benchmark, "camera": self.camera, "control": self.control,
                "chunk_execute_horizon": self.chunk_execute_horizon}


def relative_state(pose, origin) -> np.ndarray:
    """Floor pose -> initial-heading XY, absolute floor Z, relative yaw degrees."""
    dx, dy = pose.x - origin.x, pose.y - origin.y
    c, s = math.cos(origin.yaw), math.sin(origin.yaw)
    yaw = (math.degrees(pose.yaw - origin.yaw) + 180) % 360 - 180
    state = np.asarray([c * dx + s * dy, -s * dx + c * dy, pose.z, yaw], dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("INSIGHT pose must be finite")
    return state


def canonical_observation(observation, *, origin, identity: Mapping[str, str], instruction: str,
                          scene_id: str, step: int, config: InsightConfig) -> dict:
    views = {name: observation.rgb_views[name] for name in NAVIGATION_RGB_VIEWS}
    expected = (config.camera["height"], config.camera["width"], 3)
    if any(image.dtype != np.uint8 or image.shape != expected for image in views.values()):
        raise ValueError(f"INSIGHT cameras must deliver uint8 RGB {expected}")
    return {**identity, "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL, "backend": "insight",
            "navigation_task": "vln", "task_type": "objnav", "split": config.benchmark,
            "instruction": instruction, "scene_id": scene_id, "step_id": step,
            "rgb": views["front"], "rgb_views": views,
            "motion_yaw_tolerance_deg": 7.5,
            "state_xyzyaw": relative_state(observation.pose, origin),
            "client_capabilities": canonical_continuous_client_capabilities(
                chunk_execute_horizon=config.chunk_execute_horizon), "reset": step == 0}


def waypoint_from_delta(values) -> dict:
    dx, dy, _dz, yaw = values
    return {"waypoints": [{"forward_m": float(dx), "lateral_m": float(dy),
                           "yaw_rad": math.radians(float(yaw))}]}
