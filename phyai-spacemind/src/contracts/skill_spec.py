"""Declarative MechanismSkill specification and receipt alias (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .actions import ExecutionReceipt

SkillReceipt = ExecutionReceipt


class SkillPreconditionError(RuntimeError):
    """Raised when a MechanismSkill's physical or hardware precondition is not satisfied."""


@dataclass(frozen=True)
class SkillParamSpec:
    """Documentation descriptor for one parameter of a MechanismSkill."""

    name: str
    param_type: str
    description: str
    required: bool = True
    default: Optional[Any] = None


@dataclass(frozen=True)
class SkillSpec:
    """Pure L0 skill metadata linking L2 implementations to L3 prompts and L0 schemas."""

    name: str
    summary: str
    params_json_schema: Mapping[str, Any] = field(default_factory=dict)
    prompt_overlay_key: str = ""
    requires_wrist_wrench: bool = True
    requires_joint_servo: bool = True
    requires_capture_port: bool = False
    terminates_batch: bool = True

    def overlay_key(self) -> str:
        return self.prompt_overlay_key or self.name
