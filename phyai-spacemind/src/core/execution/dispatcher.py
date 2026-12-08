"""Single canonical ActionDispatcher routing PrimitiveCall and SkillCall to ExecutionReceipt (L4b)."""

from __future__ import annotations

from typing import List, Optional

from pydantic import ValidationError

from src.contracts.actions import (
    ActionCall,
    CommandBatch,
    ExecutionReceipt,
    PrimitiveCall,
    SkillCall,
)
from src.contracts.robot import LowLevelControlPort
from src.skills.registry import SkillRegistry

from .primitives import ConversionError, PrimitiveExecutor


class ActionDispatcher:
    """Unified execution router eliminating separate primitive vs. skill pipelines."""

    def __init__(
        self, primitive_executor: PrimitiveExecutor, skill_registry: SkillRegistry
    ) -> None:
        self.primitives = primitive_executor
        self.skills = skill_registry

    def execute_action(
        self, call: ActionCall, port: LowLevelControlPort
    ) -> ExecutionReceipt:
        if isinstance(call, PrimitiveCall):
            try:
                return self.primitives.execute(call, port)
            except ConversionError as exc:
                pose = port.observe_hardware(cameras=()).active_pose()
                return ExecutionReceipt(
                    action_type=call.kind,
                    label=call.describe(),
                    outcome="refused",
                    stop_reason=str(exc),
                    pose_before=pose,
                    pose_after=pose,
                    displacement_xyz_mm=(0.0, 0.0, 0.0),
                    along_axis_mm=0.0,
                    lateral_drift_mm=0.0,
                    turned_deg=0.0,
                    elapsed_s=0.0,
                    executed_steps=0,
                )

        if isinstance(call, SkillCall):
            snap = port.observe_hardware()
            pose = snap.active_pose()
            try:
                skill = self.skills.get(call.skill)
                params = skill.validate_params(call.params)
            except (KeyError, ValidationError, ValueError) as exc:
                return ExecutionReceipt(
                    action_type=f"skill:{call.skill}",
                    label=call.describe(),
                    outcome="refused",
                    stop_reason=f"invalid_skill_params: {exc}",
                    pose_before=pose,
                    pose_after=pose,
                    displacement_xyz_mm=(0.0, 0.0, 0.0),
                    along_axis_mm=0.0,
                    lateral_drift_mm=0.0,
                    turned_deg=0.0,
                    elapsed_s=0.0,
                    executed_steps=0,
                )
            pre_err = skill.check_precondition(params, snap, port.capabilities())
            if pre_err is not None:
                return ExecutionReceipt(
                    action_type=f"skill:{call.skill}",
                    label=call.describe(),
                    outcome="precondition_failed",
                    stop_reason=pre_err,
                    pose_before=pose,
                    pose_after=pose,
                    displacement_xyz_mm=(0.0, 0.0, 0.0),
                    along_axis_mm=0.0,
                    lateral_drift_mm=0.0,
                    turned_deg=0.0,
                    elapsed_s=0.0,
                    executed_steps=0,
                )
            return skill.execute(params, port)

        raise TypeError(f"Unsupported ActionCall: {type(call).__name__}")

    def execute_batch(
        self, batch: CommandBatch, port: LowLevelControlPort
    ) -> List[ExecutionReceipt]:
        receipts: List[ExecutionReceipt] = []
        for call in batch.actions:
            receipt = self.execute_action(call, port)
            receipts.append(receipt)
            if receipt.outcome not in ("completed",):
                break
        return receipts
