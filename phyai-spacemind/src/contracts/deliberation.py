"""Typed deliberation models and execution state contracts (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .actions import ExecutionReceipt


def _norm_word(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _camera_key(name: Any) -> str:
    text = " ".join(str(name or "").split()).lower()
    return text.split("(")[0].strip().strip(":,")


def _parse_box(value: Any) -> Optional[List[int]]:
    if isinstance(value, dict):
        for key in ("bbox_2d", "bbox", "box_2d", "box", "rect"):
            if key in value:
                return _parse_box(value[key])
        if all(k in value for k in ("x1", "y1", "x2", "y2")):
            value = [value["x1"], value["y1"], value["x2"], value["y2"]]
        elif all(k in value for k in ("x0", "y0", "x1", "y1")):
            value = [value["x0"], value["y0"], value["x1"], value["y1"]]
        else:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    out: List[int] = []
    for item in list(value)[:4]:
        if isinstance(item, bool) or item is None:
            return None
        try:
            out.append(int(round(float(item))))
        except (TypeError, ValueError):
            return None
    return out


def _parse_boxes(value: Any) -> Dict[str, List[int]]:
    if isinstance(value, (list, tuple)):
        value = {
            entry.get("camera") or entry.get("name") or entry.get("view"): entry
            for entry in value
            if isinstance(entry, dict)
        }
    if not isinstance(value, dict):
        return {}
    out: Dict[str, List[int]] = {}
    for name, raw in value.items():
        cam = _camera_key(name)
        box = _parse_box(raw)
        if cam and box is not None:
            out[cam] = box
    return out


class Proposal(BaseModel):
    """Executor proposal: one validated command batch or a claim that the subgoal is met."""

    model_config = ConfigDict(extra="forbid")

    assessment: str = ""
    done: bool = False
    command: Optional[Dict[str, Any]] = None
    expect: str = ""
    confidence: float = 0.0

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))


SUPERVISION_FINDINGS = (
    "on_course",
    "wrong_direction",
    "overshoot",
    "obstacle",
    "scene_changed",
    "unsure",
)


class Supervision(BaseModel):
    """Mid-motion supervision verdict: continue or stop."""

    model_config = ConfigDict(extra="forbid")

    decision: str
    because: str = ""
    evidence: str = ""
    finding: str = "on_course"

    @field_validator("finding")
    @classmethod
    def _check_finding(cls, value: str) -> str:
        cleaned = str(value).strip().lower()
        if cleaned not in SUPERVISION_FINDINGS:
            raise ValueError(
                f"finding must be one of {SUPERVISION_FINDINGS}, got {value!r}"
            )
        return cleaned

    @field_validator("decision")
    @classmethod
    def _check_decision(cls, value: str) -> str:
        cleaned = str(value).strip().lower()
        if cleaned not in ("continue", "stop"):
            raise ValueError(f"decision must be 'continue' or 'stop', got {value!r}")
        return cleaned


class Subgoal(BaseModel):
    """One subgoal assigned by the Planner to the SubgoalRunner."""

    model_config = ConfigDict(extra="forbid")

    name: str
    subgoal: str
    criterion: str
    target: Annotated[str, BeforeValidator(lambda v: "" if v is None else v)] = ""
    target_boxes: Dict[str, List[int]] = Field(default_factory=dict)
    clause: int = -1
    max_cycles: int = 10
    arm: Optional[Literal["left", "right", "both", "capture", "operating", "main"]] = (
        None
    )
    gripper_only: bool = False

    @field_validator("arm", mode="before")
    @classmethod
    def _norm_arm(cls, value: Any) -> Optional[str]:
        if value is None or isinstance(value, bool):
            return None
        word = _norm_word(value)
        if not word:
            return None
        if word.startswith("left"):
            return "left"
        if word.startswith("right"):
            return "right"
        if word in ("both", "dual", "both_arms", "bimanual"):
            return "both"
        if word in ("capture", "operating", "main"):
            return word
        return None

    @field_validator("target_boxes", mode="before")
    @classmethod
    def _norm_boxes(cls, value: Any) -> Dict[str, List[int]]:
        return _parse_boxes(value)

    @field_validator("clause", mode="before")
    @classmethod
    def _norm_clause(cls, value: Any) -> int:
        if isinstance(value, bool) or value is None:
            return -1
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1


class Plan(BaseModel):
    """Ordered plan emitted by the Planner or Replanner."""

    model_config = ConfigDict(extra="forbid")

    subgoals: List[Subgoal] = Field(default_factory=list)
    rationale: str = ""
    clauses: List[str] = Field(default_factory=list)
    boxed_on: List[str] = Field(default_factory=list)
    boxed_at: float = 0.0
    boxes_kept_from: Dict[str, float] = Field(default_factory=dict)
    recoverable: bool = True

    @field_validator("recoverable", mode="before")
    @classmethod
    def _norm_recoverable(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return True
        if isinstance(value, str):
            return _norm_word(value) not in (
                "false",
                "no",
                "0",
                "none",
                "unrecoverable",
            )
        return bool(value)


class Clause(BaseModel):
    """One requirement of the user's instruction and whether images show it satisfied."""

    model_config = ConfigDict(extra="forbid")

    what: str = ""
    met: bool = False
    evidence: str = ""


class Verdict(BaseModel):
    """Unified VLM Verifier judgment for a finished subgoal or mission."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["done", "not_done", "task_done", "abort"]
    because: str = ""
    evidence: str = ""
    identity: str = ""
    replan: bool = False
    clauses: List[Clause] = Field(default_factory=list)

    @field_validator("status", mode="before")
    @classmethod
    def _norm_status(cls, value: Any) -> Any:
        return _norm_word(value)


ALERT_FINDINGS = (
    "fine",
    "wrong_object",
    "dropped",
    "collision",
    "subgoal_done_early",
    "scene_changed",
    "unsure",
)


class Alert(BaseModel):
    """Read-only background SceneMonitor alert (no action field)."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["fine", "attention", "stop"]
    finding: Literal[
        "fine",
        "wrong_object",
        "dropped",
        "collision",
        "subgoal_done_early",
        "scene_changed",
        "unsure",
    ] = "fine"
    because: str = ""
    identity: str = ""

    @field_validator("level", "finding", mode="before")
    @classmethod
    def _norm_enum(cls, value: Any) -> Any:
        return _norm_word(value)

    @model_validator(mode="before")
    @classmethod
    def _coerce_unknown_finding(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and _norm_word(data.get("finding", "fine")) not in ALERT_FINDINGS
        ):
            lvl = _norm_word(data.get("level", "attention"))
            return {
                **data,
                "finding": "unsure",
                "level": "attention" if lvl == "stop" else lvl,
            }
        return data


class MemoryNote(BaseModel):
    """Working-memory note produced by MemorySummarizer strictly from verified facts."""

    model_config = ConfigDict(extra="forbid")

    summary: str = ""
    failures: List[str] = Field(default_factory=list)
    facts: List[str] = Field(default_factory=list)
    advice: List[str] = Field(default_factory=list)


_HARD_TO_RECOVER = (
    "out of reach",
    "unreachable",
    "beyond the arm",
    "beyond its reach",
    "cannot reach",
    "off the table",
    "on the floor",
    "fallen off",
    "fell off",
    "fell to the floor",
    "outside the workspace",
    "out of the workspace",
    "broken",
    "shattered",
    "smashed",
    "spilled",
    "spilt",
    "cannot be regrasped",
    "cannot be re-grasped",
    "cannot be picked up",
    "permanently",
    "irreversible",
    "irreversibly",
    "cannot be undone",
    "no longer possible",
)


def hard_to_recover(reason: str) -> bool:
    text = " ".join(str(reason or "").lower().split())
    return any(word in text for word in _HARD_TO_RECOVER)


def gave_up_reason(plan: Optional[Plan], replans_so_far: int = 0) -> str:
    if plan is None or plan.recoverable:
        return ""
    reason = " ".join(str(plan.rationale or "").split()) or "the planner gave no reason"
    if int(replans_so_far) < 1 and not hard_to_recover(reason):
        return ""
    return reason


def outstanding_clauses(plan: Plan, keep: int) -> List[int]:
    seen: List[int] = []
    for step in list(plan.subgoals)[max(0, int(keep)) :]:
        if 0 <= step.clause < len(plan.clauses) and step.clause not in seen:
            seen.append(step.clause)
    return seen


@dataclass
class EpisodeExecutionContext:
    """Strongly-typed cross-subgoal execution memory owned by MissionRunner (replaces _LOOP_STATE/_PAYLOAD)."""

    frame_epoch: int = 0
    table_z_m: Optional[float] = None
    held_label_by_arm: Dict[str, str] = field(default_factory=dict)
    anchor_point_by_arm: Dict[str, Tuple[str, np.ndarray]] = field(default_factory=dict)
    recent_receipts: List[ExecutionReceipt] = field(default_factory=list)

    def clear_spatial_caches(self, new_frame_epoch: int) -> None:
        self.frame_epoch = int(new_frame_epoch)
        self.anchor_point_by_arm.clear()

    def clear_arm_payload(self, arm_id: str) -> None:
        self.held_label_by_arm.pop(arm_id, None)


@dataclass
class SubgoalState:
    """Local mutable state freshly constructed for each SubgoalRunner.run() invocation."""

    subgoal_name: str
    target_label: str = ""
    target_boxes: Dict[str, List[int]] = field(default_factory=dict)
    located_point_m: Optional[np.ndarray] = None
    located_source: str = ""
    located_error_mm: Optional[float] = None
    cycle_index: int = 0
    consecutive_gate_rejections: int = 0
    receipts: List[ExecutionReceipt] = field(default_factory=list)

    def invalidate_anchor(self) -> None:
        self.located_point_m = None
        self.located_source = ""
        self.located_error_mm = None
