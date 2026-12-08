"""Declarative environment and control profile loaders (L0)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DIRECTION_ALIASES: Dict[str, str] = {
    "clockwise": "yaw_right",
    "anticlockwise": "yaw_left",
    "counterclockwise": "yaw_left",
    "counter_clockwise": "yaw_left",
    "cw": "yaw_right",
    "ccw": "yaw_left",
}


def _resolve_config_path(kind: str, name_or_path: str) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    filename = (
        name_or_path if name_or_path.endswith(".yaml") else f"{name_or_path}.yaml"
    )
    resolved = ROOT / "configs" / kind / filename
    if not resolved.is_file():
        raise FileNotFoundError(f"Unknown {kind} profile {name_or_path!r} ({resolved})")
    return resolved


@dataclass(frozen=True)
class EnvProfile:
    """Declarative environment profile including enabled MechanismSkills and prompt overlay key."""

    name: str
    adapter: str
    frame_name: str = "base"
    direction_frame: Optional[str] = None
    has_table: bool = True
    has_depth: bool = True
    gravity: bool = True
    default_action_mode: str = "midlevel_osc"
    prompt_env: str = "libero_tabletop"
    skills: Tuple[str, ...] = ()
    directions: Mapping[str, Any] = field(default_factory=dict)
    rotations: Mapping[str, Any] = field(default_factory=dict)
    aliases: Mapping[str, str] = field(default_factory=dict)
    arms: Tuple[str, ...] = ()
    cameras: Tuple[str, ...] = ("scene", "side", "wrist")
    camera_id_map: Mapping[str, str] = field(default_factory=dict)
    camera_legend: str = ""
    strip_part_nouns: bool = True
    strip_foreign_labels: bool = True
    has_printed_labels: bool = True
    free_space_max_skew_mm: float = 80.0
    free_space_max_range_m: Optional[float] = None
    free_space_min_ray_angle_deg: float = 12.0
    landmarks: Mapping[str, Tuple[float, float, float]] = field(default_factory=dict)

    def load_directions(self) -> Dict[str, Any]:
        if not self.directions or not self.rotations:
            raise ValueError(
                f"EnvProfile {self.name!r} must define both 'directions' and 'rotations'"
            )
        merged_aliases = dict(DEFAULT_DIRECTION_ALIASES)
        merged_aliases.update(
            {str(k).lower(): str(v).lower() for k, v in self.aliases.items()}
        )
        return {
            "version": 2,
            "frame": self.direction_frame or self.frame_name,
            "directions": deepcopy(dict(self.directions)),
            "rotations": deepcopy(dict(self.rotations)),
            "aliases": merged_aliases,
        }


@dataclass(frozen=True)
class ControlProfile:
    """Declarative low-level control frequency and default speed profile."""

    name: str
    action_schema: str = "unified_v1"
    control_backend: str = "osc_pose"
    control_hz: float = 20.0
    max_chunk_steps: int = 100
    default_linear_speed_m_s: float = 0.05
    default_angular_speed_rad_s: float = 1.0
    description: str = ""


def load_env_profile(name_or_path: str) -> EnvProfile:
    path = _resolve_config_path("envs", name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    prompt_env = str(
        raw.get("prompt_env") or raw.get("prompt_profile") or "libero_tabletop"
    )
    skills = tuple(
        str(s).strip().lower() for s in (raw.get("skills") or ()) if str(s).strip()
    )
    return EnvProfile(
        name=str(raw.get("name") or path.stem),
        adapter=str(raw["adapter"]),
        frame_name=str(raw.get("frame_name", "base")),
        direction_frame=str(raw["direction_frame"])
        if raw.get("direction_frame")
        else None,
        has_table=bool(raw.get("has_table", True)),
        has_depth=bool(raw.get("has_depth", True)),
        gravity=bool(raw.get("gravity", True)),
        default_action_mode=str(raw.get("default_action_mode", "midlevel_osc")),
        prompt_env=prompt_env,
        skills=skills,
        directions=dict(raw.get("directions") or {}),
        rotations=dict(raw.get("rotations") or {}),
        aliases={str(k): str(v) for k, v in (raw.get("aliases") or {}).items()},
        arms=tuple(str(a) for a in (raw.get("arms") or ())),
        cameras=tuple(
            str(c) for c in (raw.get("cameras") or ("scene", "side", "wrist"))
        ),
        camera_id_map={
            str(k): str(v) for k, v in (raw.get("camera_id_map") or {}).items()
        },
        camera_legend=str(raw.get("camera_legend") or ""),
        strip_part_nouns=bool(raw.get("strip_part_nouns", True)),
        strip_foreign_labels=bool(raw.get("strip_foreign_labels", True)),
        has_printed_labels=bool(raw.get("has_printed_labels", True)),
        free_space_max_skew_mm=float(raw.get("free_space_max_skew_mm", 80.0)),
        free_space_max_range_m=(
            None
            if raw.get("free_space_max_range_m") is None
            else float(raw["free_space_max_range_m"])
        ),
        free_space_min_ray_angle_deg=float(
            raw.get("free_space_min_ray_angle_deg", 12.0)
        ),
        landmarks={
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in (raw.get("landmarks") or {}).items()
            if isinstance(v, (list, tuple)) and len(v) >= 3
        },
    )


def load_control_profile(name_or_path: str) -> ControlProfile:
    path = _resolve_config_path("control", name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ControlProfile(
        name=str(raw.get("name") or path.stem),
        action_schema=str(raw.get("action_schema", "unified_v1")),
        control_backend=str(raw.get("control_backend", "osc_pose")),
        control_hz=float(raw.get("control_hz", 20.0)),
        max_chunk_steps=int(raw.get("max_chunk_steps", 100)),
        default_linear_speed_m_s=float(raw.get("default_linear_speed_m_s", 0.05)),
        default_angular_speed_rad_s=float(raw.get("default_angular_speed_rad_s", 1.0)),
        description=str(raw.get("description") or ""),
    )
