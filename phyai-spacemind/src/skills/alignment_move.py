"""Skill 2: AlignmentMoveSkill — 200 Hz force/torque-protected Cartesian approach (L2)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.robot import LowLevelControlPort
from src.contracts.skill_spec import SkillReceipt

from .base import BaseMechanismSkill
from .compliance import (
    WrenchMonitor,
    WrenchTare,
    direction_to_unit_axis,
    unload_wrench_in_place,
)


class AlignmentMoveParams(BaseModel):
    """Explicit parameters for protected Cartesian approach/retreat."""

    model_config = ConfigDict(extra="forbid")

    direction: Optional[str] = None
    axis: Optional[Tuple[float, float, float]] = None
    distance_mm: float = Field(gt=0.0, le=250.0)
    speed_mm_s: float = Field(default=25.0, gt=1.0, le=120.0)
    force_limit_n: float = Field(default=6.0, gt=0.5, le=35.0)
    torque_limit_nm: float = Field(default=0.8, gt=0.05, le=5.0)
    unload_on_contact: bool = True

    @model_validator(mode="after")
    def _require_direction_or_axis(self) -> "AlignmentMoveParams":
        if not self.direction and self.axis is None:
            raise ValueError("alignment_move requires either 'direction' or 'axis'")
        return self


class AlignmentMoveSkill(BaseMechanismSkill[AlignmentMoveParams]):
    """Protected Cartesian motion stopping immediately on 200 Hz wrist force/torque contact."""

    params_model = AlignmentMoveParams
    skill_name = "alignment_move"
    skill_summary = "Move along a direction/axis with live 200 Hz wrist force/torque contact stop and gentle unload."
    requires_wrist_wrench = True
    requires_joint_servo = False
    terminates_batch = True

    def execute(
        self, params: AlignmentMoveParams, port: LowLevelControlPort
    ) -> SkillReceipt:
        snap0 = port.observe_hardware(cameras=())
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s
        axis = direction_to_unit_axis(
            params.direction, params.axis, self._direction_table
        )
        goal = pose0.moved(axis * (params.distance_mm / 1000.0))
        caps = port.capabilities()
        if (
            caps.has_table
            and caps.table_z_m is not None
            and caps.floor_above_table_m is not None
        ):
            floor_z = float(caps.table_z_m) + float(caps.floor_above_table_m)
            if float(goal.position_m[2]) < floor_z and float(axis[2]) < -1e-4:
                clamped_pos = goal.position_m.copy()
                clamped_pos[2] = floor_z
                goal = goal.__class__(clamped_pos, goal.rotation)

        tare = WrenchTare.from_window(snap0.wrist_wrench)
        monitor = WrenchMonitor(tare)
        res = port.move_cartesian(
            goal,
            linear_speed_m_s=params.speed_mm_s / 1000.0,
            angular_speed_rad_s=port.capabilities().default_rotation_speed_rad_s,
            stop_on_contact=True,
            contact_force_limit_n=params.force_limit_n,
            contact_torque_limit_nm=params.torque_limit_nm,
        )
        snap_end = port.observe_hardware(cameras=())
        monitor.update(snap_end.wrist_wrench)
        executed = res.executed_steps

        if res.outcome == "contact_stopped" and params.unload_on_contact:
            chain = port.serial_chain()
            q_now = np.asarray(
                snap_end.arm_joints.get(snap_end.active_arm, ()), dtype=float
            )
            if chain is not None and q_now.size == chain.dof:
                _, u_steps = unload_wrench_in_place(
                    port,
                    chain,
                    q_now,
                    dt=1.0 / max(port.capabilities().control_hz, 1.0),
                )
                executed += u_steps
                snap_end = port.observe_hardware(cameras=())

        peak_f = max(res.peak_force_n or 0.0, monitor.peak_force_n)
        peak_t = max(res.peak_torque_nm or 0.0, monitor.peak_torque_nm)
        stop_reason = res.abort_reason or (
            "target_reached" if res.outcome == "completed" else res.outcome
        )
        grip = snap_end.active_gripper()
        return self.build_receipt(
            label=f"alignment_move {params.direction or list(params.axis or ())} {params.distance_mm:.0f}mm",
            outcome=res.outcome,
            stop_reason=stop_reason,
            pose_before=pose0,
            pose_after=snap_end.active_pose(),
            axis=axis,
            elapsed_s=snap_end.sim_time_s - t0,
            executed_steps=executed,
            peak_force_n=peak_f if peak_f > 0.0 else None,
            peak_torque_nm=peak_t if peak_t > 0.0 else None,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
            metrics={"contact_detected": res.outcome == "contact_stopped"},
        )
