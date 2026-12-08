"""Unified action AST (5 primitives + explicit MechanismSkill calls) and receipts (L0)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .pose import Pose

BASE_FRAME = "base"
PRIMITIVE_TYPES = ("move", "rotate", "gripper", "wait", "home")
ACTION_TYPES = (*PRIMITIVE_TYPES, "skill")

_COMMON_KEYS = {"frame", "speed_mm_s", "rot_speed_deg_s", "stop_on_contact", "note"}
_PRIMITIVE_FIELDS = {
    "move": {"direction", "axis", "distance_mm"},
    "rotate": {"direction", "axis", "angle_deg"},
    "gripper": {"state", "width_mm"},
    "wait": {"seconds"},
    "home": set(),
    "skill": {"skill", "params"},
}


class ActionError(ValueError):
    """Raised when a VLM command JSON is syntactically or semantically invalid."""


@dataclass(frozen=True)
class PrimitiveCall:
    """One pure kinematic/motion primitive call (zero hidden mechanism takeover)."""

    kind: str  # "move" | "rotate" | "gripper" | "wait" | "home"
    frame: str = BASE_FRAME
    index: int = 0
    direction: Optional[str] = None
    axis: Optional[Tuple[float, float, float]] = None
    distance_mm: float = 0.0
    angle_deg: float = 0.0
    speed_mm_s: Optional[float] = None
    rot_speed_deg_s: Optional[float] = None
    stop_on_contact: Optional[bool] = None
    gripper_state: Optional[str] = None
    width_mm: Optional[float] = None
    seconds: float = 0.0
    note: str = ""

    def describe(self) -> str:
        if self.kind == "move":
            what = self.direction or f"axis {list(self.axis or ())}"
            return f"move {what} {self.distance_mm:.1f} mm ({self.frame})"
        if self.kind == "rotate":
            what = self.direction or f"axis {list(self.axis or ())}"
            return f"rotate {what} {self.angle_deg:.1f} deg ({self.frame})"
        if self.kind == "gripper":
            if self.width_mm is not None:
                return f"gripper {self.gripper_state} to {self.width_mm:.1f} mm"
            return f"gripper {self.gripper_state}"
        if self.kind == "wait":
            return f"wait {self.seconds:.2f} s"
        if self.kind == "home":
            return "go home"
        return f"{self.kind} ({self.frame})"


@dataclass(frozen=True)
class SkillCall:
    """One explicit MechanismSkill invocation requested by the VLM."""

    skill: str
    params: Mapping[str, Any] = field(default_factory=dict)
    index: int = 0
    note: str = ""

    @property
    def kind(self) -> str:
        return "skill"

    def describe(self) -> str:
        compact = json.dumps(dict(self.params), sort_keys=True, ensure_ascii=False)
        return f"skill:{self.skill}({compact})"


ActionCall = Union[PrimitiveCall, SkillCall]


@dataclass(frozen=True)
class CommandBatch:
    """Ordered sequence of validated primitive and/or skill calls."""

    actions: Tuple[ActionCall, ...] = ()


@dataclass(frozen=True)
class ExecutionReceipt:
    """Canonical objective receipt produced by both PrimitiveExecutor and MechanismSkills."""

    action_type: str
    label: str
    outcome: str
    stop_reason: str
    pose_before: Pose
    pose_after: Pose
    displacement_xyz_mm: Tuple[float, float, float]
    along_axis_mm: float
    lateral_drift_mm: float
    turned_deg: float
    elapsed_s: float
    executed_steps: int
    peak_force_n: Optional[float] = None
    peak_torque_nm: Optional[float] = None
    final_jaw_separation_mm: Optional[float] = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "action_type": self.action_type,
            "label": self.label,
            "outcome": self.outcome,
            "stop_reason": self.stop_reason,
            "displacement_xyz_mm": [
                round(float(v), 2) for v in self.displacement_xyz_mm
            ],
            "along_axis_mm": round(float(self.along_axis_mm), 2),
            "lateral_drift_mm": round(float(self.lateral_drift_mm), 2),
            "turned_deg": round(float(self.turned_deg), 2),
            "elapsed_s": round(float(self.elapsed_s), 3),
            "executed_steps": int(self.executed_steps),
        }
        if self.peak_force_n is not None:
            out["peak_force_n"] = round(float(self.peak_force_n), 3)
        if self.peak_torque_nm is not None:
            out["peak_torque_nm"] = round(float(self.peak_torque_nm), 4)
        if self.final_jaw_separation_mm is not None:
            out["final_jaw_separation_mm"] = round(
                float(self.final_jaw_separation_mm), 2
            )
        if self.metrics:
            out["metrics"] = dict(self.metrics)
        return out


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise ActionError(f"{what} must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ActionError(f"{what} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ActionError(f"{what} must be finite, got {value!r}")
    return out


def _as_axis(value: Any, what: str) -> Tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ActionError(f"{what} must be [x, y, z], got {value!r}")
    axis = tuple(_as_float(v, what) for v in value)
    if max(abs(v) for v in axis) < 1e-9:
        raise ActionError(f"{what} cannot be the zero vector")
    return (axis[0], axis[1], axis[2])


def _as_bool(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ActionError(f"{what} must be true or false, got {value!r}")
    return value


def _positive_magnitude(
    entry: Mapping[str, Any], key: str, index: int, kind: str
) -> float:
    if key not in entry:
        raise ActionError(f"action {index} ({kind}) requires {key}")
    val = _as_float(entry[key], key)
    if val <= 0.0:
        raise ActionError(f"action {index} ({kind}): {key} must be > 0, got {val!r}")
    return val


def _parse_single(
    entry: Any,
    index: int,
    inherited: Mapping[str, Any],
    allowed_frames: Sequence[str],
    allowed_skills: Optional[Sequence[str]],
) -> ActionCall:
    if not isinstance(entry, Mapping):
        raise ActionError(f"action {index} must be an object, got {entry!r}")
    raw_type = entry.get("type")
    if not isinstance(raw_type, str) or raw_type.strip().lower() not in ACTION_TYPES:
        raise ActionError(
            f"action {index}: type must be one of {', '.join(ACTION_TYPES)}, got {raw_type!r}"
        )
    kind = raw_type.strip().lower()
    unknown = set(entry.keys()) - _COMMON_KEYS - _PRIMITIVE_FIELDS[kind] - {"type"}
    if unknown:
        raise ActionError(
            f"action {index} ({kind}): unknown field(s) {', '.join(sorted(unknown))}"
        )

    note = str(entry.get("note", ""))
    if kind == "skill":
        skill_name = entry.get("skill")
        if not isinstance(skill_name, str) or not skill_name.strip():
            raise ActionError(
                f"action {index} (skill) requires non-empty string 'skill'"
            )
        skill_key = skill_name.strip().lower()
        if allowed_skills is not None and skill_key not in set(allowed_skills):
            raise ActionError(
                f"action {index} (skill): {skill_key!r} is not enabled; allowed: {sorted(allowed_skills)}"
            )
        raw_params = entry.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise ActionError(
                f"action {index} (skill:{skill_key}): 'params' must be an object"
            )
        return SkillCall(
            skill=skill_key, params=dict(raw_params), index=index, note=note
        )

    valid_frames = {
        BASE_FRAME,
        *(str(f).strip().lower() for f in allowed_frames if str(f).strip()),
    }
    raw_frame = entry.get("frame", inherited.get("frame"))
    frame = BASE_FRAME if raw_frame is None else str(raw_frame).strip().lower()
    if frame not in valid_frames:
        raise ActionError(
            f"action {index}: frame must be one of {sorted(valid_frames)}, got {raw_frame!r}"
        )

    speed = entry.get("speed_mm_s", inherited.get("speed_mm_s"))
    rot_speed = entry.get("rot_speed_deg_s", inherited.get("rot_speed_deg_s"))
    contact = entry.get("stop_on_contact", inherited.get("stop_on_contact"))
    common = {
        "frame": frame,
        "index": index,
        "speed_mm_s": None if speed is None else _as_float(speed, "speed_mm_s"),
        "rot_speed_deg_s": None
        if rot_speed is None
        else _as_float(rot_speed, "rot_speed_deg_s"),
        "stop_on_contact": None
        if contact is None
        else _as_bool(contact, "stop_on_contact"),
        "note": note,
    }

    if kind in ("move", "rotate"):
        has_dir, has_axis = "direction" in entry, "axis" in entry
        if has_dir == has_axis:
            raise ActionError(
                f"action {index} ({kind}) requires exactly one of 'direction' or 'axis'"
            )
        direction: Optional[str] = None
        axis: Optional[Tuple[float, float, float]] = None
        if has_dir:
            if (
                not isinstance(entry["direction"], str)
                or not entry["direction"].strip()
            ):
                raise ActionError(
                    f"action {index} ({kind}): direction must be a non-empty word"
                )
            direction = entry["direction"].strip().lower()
        else:
            axis = _as_axis(entry["axis"], f"action {index} axis")
        if kind == "move":
            dist = _positive_magnitude(entry, "distance_mm", index, kind)
            return PrimitiveCall(
                kind="move", direction=direction, axis=axis, distance_mm=dist, **common
            )
        ang = _positive_magnitude(entry, "angle_deg", index, kind)
        return PrimitiveCall(
            kind="rotate", direction=direction, axis=axis, angle_deg=ang, **common
        )

    if kind == "gripper":
        state = str(entry.get("state", "")).strip().lower()
        if state not in ("open", "close"):
            raise ActionError(
                f"action {index} (gripper): state must be 'open' or 'close', got {entry.get('state')!r}"
            )
        width = entry.get("width_mm")
        return PrimitiveCall(
            kind="gripper",
            gripper_state=state,
            width_mm=None if width is None else _as_float(width, "width_mm"),
            **common,
        )

    if kind == "wait":
        secs = _positive_magnitude(entry, "seconds", index, kind)
        return PrimitiveCall(kind="wait", seconds=secs, **common)

    return PrimitiveCall(kind="home", **common)


def parse_command(
    raw: Any,
    *,
    allowed_frames: Sequence[str] = (BASE_FRAME,),
    allowed_skills: Optional[Sequence[str]] = None,
    terminating_skills: Optional[Sequence[str]] = None,
) -> CommandBatch:
    """Parse and validate a VLM command dict/JSON into a canonical CommandBatch."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ActionError(f"command is not valid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ActionError(f"command must be a JSON object, got {type(raw).__name__}")
    raw_actions = raw.get("actions")
    if not isinstance(raw_actions, list):
        raise ActionError("command must contain an 'actions' list")
    inherited = {k: raw[k] for k in _COMMON_KEYS if k in raw}
    parsed: List[ActionCall] = []
    term_set = set(terminating_skills or ())
    for idx, item in enumerate(raw_actions):
        call = _parse_single(item, idx, inherited, allowed_frames, allowed_skills)
        if (
            parsed
            and isinstance(parsed[-1], SkillCall)
            and (not term_set or parsed[-1].skill in term_set)
        ):
            raise ActionError(
                f"action {idx}: cannot chain actions after contact/closed-loop skill {parsed[-1].skill!r}"
            )
        parsed.append(call)
    return CommandBatch(actions=tuple(parsed))


def build_command_schema(
    *,
    directions: Sequence[str],
    rotations: Sequence[str],
    active_skills: Sequence[Any] = (),
    max_translation_mm: float = 400.0,
    max_rotation_deg: float = 90.0,
) -> Dict[str, Any]:
    """Generate the canonical machine-enforced JSON schema for Executor commands."""
    variants: List[Dict[str, Any]] = [
        {
            "type": "object",
            "required": ["type", "distance_mm"],
            "properties": {
                "type": {"const": "move"},
                "direction": {"type": "string", "enum": sorted(set(directions))},
                "axis": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "distance_mm": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": round(max_translation_mm, 1),
                },
                "speed_mm_s": {"type": "number", "exclusiveMinimum": 0},
                "stop_on_contact": {"type": "boolean"},
            },
        },
        {
            "type": "object",
            "required": ["type", "angle_deg"],
            "properties": {
                "type": {"const": "rotate"},
                "direction": {"type": "string", "enum": sorted(set(rotations))},
                "axis": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "angle_deg": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": round(max_rotation_deg, 1),
                },
                "rot_speed_deg_s": {"type": "number", "exclusiveMinimum": 0},
            },
        },
        {
            "type": "object",
            "required": ["type", "state"],
            "properties": {
                "type": {"const": "gripper"},
                "state": {"type": "string", "enum": ["open", "close"]},
                "width_mm": {"type": "number", "minimum": 0},
            },
        },
        {
            "type": "object",
            "required": ["type", "seconds"],
            "properties": {
                "type": {"const": "wait"},
                "seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 10.0},
            },
        },
        {
            "type": "object",
            "required": ["type"],
            "properties": {"type": {"const": "home"}},
        },
    ]
    for spec in active_skills:
        variants.append(
            {
                "type": "object",
                "required": ["type", "skill", "params"],
                "properties": {
                    "type": {"const": "skill"},
                    "skill": {"const": spec.name},
                    "params": dict(spec.params_json_schema),
                },
            }
        )
    return {
        "type": "object",
        "required": ["actions"],
        "properties": {
            "speed_mm_s": {"type": "number", "exclusiveMinimum": 0},
            "rot_speed_deg_s": {"type": "number", "exclusiveMinimum": 0},
            "actions": {"type": "array", "items": {"oneOf": variants}},
        },
    }
