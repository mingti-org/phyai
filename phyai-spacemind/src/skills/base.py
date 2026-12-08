"""MechanismSkill protocol and BaseMechanismSkill helper (L2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    Any,
    Generic,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
    runtime_checkable,
)

import numpy as np
from pydantic import BaseModel

from src.contracts.pose import Pose
from src.contracts.robot import (
    Capabilities,
    CaptureCapablePort,
    HardwareSnapshot,
    LowLevelControlPort,
)
from src.contracts.skill_spec import SkillReceipt, SkillSpec
from src.kinematics.transforms import rotation_magnitude

ParamsT = TypeVar("ParamsT", bound=BaseModel)


@runtime_checkable
class MechanismSkill(Protocol):
    """Canonical L2 contract implemented by all 5 explicit force-control skills."""

    @property
    def spec(self) -> SkillSpec: ...

    def validate_params(self, raw_params: Mapping[str, Any]) -> Any: ...

    def check_precondition(
        self, params: Any, snapshot: HardwareSnapshot, caps: Capabilities
    ) -> Optional[str]: ...

    def execute(self, params: Any, port: LowLevelControlPort) -> SkillReceipt: ...


class BaseMechanismSkill(ABC, Generic[ParamsT]):
    """Reusable base providing Pydantic param validation, port checks, and receipt assembly."""

    params_model: Type[ParamsT]
    skill_name: str
    skill_summary: str
    requires_wrist_wrench: bool = True
    requires_joint_servo: bool = True
    requires_capture_port: bool = False
    terminates_batch: bool = True

    def __init__(self, direction_table: Optional[Mapping[str, Any]] = None) -> None:
        self._direction_table: Optional[dict[str, Any]] = (
            dict(direction_table) if direction_table else None
        )

    def set_direction_table(self, direction_table: Optional[Mapping[str, Any]]) -> None:
        self._direction_table = dict(direction_table) if direction_table else None

    @property
    def spec(self) -> SkillSpec:
        return SkillSpec(
            name=self.skill_name,
            summary=self.skill_summary,
            params_json_schema=self.params_model.model_json_schema(),
            prompt_overlay_key=self.skill_name,
            requires_wrist_wrench=self.requires_wrist_wrench,
            requires_joint_servo=self.requires_joint_servo,
            requires_capture_port=self.requires_capture_port,
            terminates_batch=self.terminates_batch,
        )

    def validate_params(self, raw_params: Mapping[str, Any]) -> ParamsT:
        return self.params_model.model_validate(dict(raw_params))

    def check_precondition(
        self, params: ParamsT, snapshot: HardwareSnapshot, caps: Capabilities
    ) -> Optional[str]:
        if self.requires_wrist_wrench and not caps.has_wrist_wrench:
            return f"skill {self.skill_name!r} requires a wrist force/torque sensor"
        if self.requires_joint_servo and not caps.supports_joint_servo:
            return f"skill {self.skill_name!r} requires joint-space servo control"
        return None

    def check_port(self, port: LowLevelControlPort) -> Optional[str]:
        if self.requires_capture_port and not isinstance(port, CaptureCapablePort):
            return f"skill {self.skill_name!r} requires a CaptureCapablePort adapter"
        return None

    def build_receipt(
        self,
        *,
        label: str,
        outcome: str,
        stop_reason: str,
        pose_before: Pose,
        pose_after: Pose,
        axis: Optional[np.ndarray],
        elapsed_s: float,
        executed_steps: int,
        peak_force_n: Optional[float] = None,
        peak_torque_nm: Optional[float] = None,
        final_jaw_separation_mm: Optional[float] = None,
        metrics: Optional[Mapping[str, Any]] = None,
    ) -> SkillReceipt:
        dp = pose_after.position_m - pose_before.position_m
        if axis is not None and float(np.linalg.norm(axis)) > 1e-9:
            u = axis / float(np.linalg.norm(axis))
            along_m = float(dp @ u)
            lateral_m = float(np.linalg.norm(dp - along_m * u))
        else:
            along_m = float(np.linalg.norm(dp))
            lateral_m = 0.0
        turned_deg = float(
            np.degrees(rotation_magnitude(pose_after.rotation @ pose_before.rotation.T))
        )
        return SkillReceipt(
            action_type=f"skill:{self.skill_name}",
            label=label,
            outcome=outcome,
            stop_reason=stop_reason,
            pose_before=pose_before,
            pose_after=pose_after,
            displacement_xyz_mm=(
                float(dp[0] * 1000.0),
                float(dp[1] * 1000.0),
                float(dp[2] * 1000.0),
            ),
            along_axis_mm=along_m * 1000.0,
            lateral_drift_mm=lateral_m * 1000.0,
            turned_deg=turned_deg,
            elapsed_s=max(0.0, float(elapsed_s)),
            executed_steps=int(executed_steps),
            peak_force_n=peak_force_n,
            peak_torque_nm=peak_torque_nm,
            final_jaw_separation_mm=final_jaw_separation_mm,
            metrics=dict(metrics or {}),
        )

    @abstractmethod
    def execute(self, params: ParamsT, port: LowLevelControlPort) -> SkillReceipt: ...
