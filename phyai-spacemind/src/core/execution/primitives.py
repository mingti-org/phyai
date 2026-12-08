"""Pure kinematic executor for the 5 motion primitives (L4b, zero hidden skill takeover)."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from src.contracts.actions import ExecutionReceipt, PrimitiveCall
from src.contracts.robot import LowLevelControlPort
from src.kinematics.transforms import axis_angle_to_matrix, rotation_magnitude


class ConversionError(ValueError):
    """Raised when a PrimitiveCall direction or rotation word cannot be resolved."""


class PrimitiveExecutor:
    """Resolves direction words and executes the 5 pure primitives on LowLevelControlPort."""

    def __init__(self, direction_table: Mapping[str, Any]) -> None:
        self._directions: Dict[str, Any] = dict(direction_table.get("directions") or {})
        self._rotations: Dict[str, Any] = dict(direction_table.get("rotations") or {})
        self._aliases: Dict[str, str] = {
            str(k).lower(): str(v).lower()
            for k, v in (direction_table.get("aliases") or {}).items()
        }

    def _resolve_linear_axis(self, call: PrimitiveCall) -> np.ndarray:
        if call.axis is not None:
            vec = np.asarray(call.axis, dtype=float).reshape(3)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-9:
                raise ConversionError("move axis cannot be zero")
            return vec / norm
        word = self._aliases.get(
            (call.direction or "").lower(), (call.direction or "").lower()
        )
        if word not in self._directions:
            raise ConversionError(
                f"unknown move direction {call.direction!r}; valid: {sorted(self._directions)}"
            )
        raw = self._directions[word]
        vec = np.asarray(
            raw["axis"] if isinstance(raw, Mapping) else raw, dtype=float
        ).reshape(3)
        return vec / float(np.linalg.norm(vec))

    def _resolve_rotation_axis_sign(
        self, call: PrimitiveCall
    ) -> Tuple[np.ndarray, float]:
        if call.axis is not None:
            vec = np.asarray(call.axis, dtype=float).reshape(3)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-9:
                raise ConversionError("rotate axis cannot be zero")
            return vec / norm, 1.0
        word = self._aliases.get(
            (call.direction or "").lower(), (call.direction or "").lower()
        )
        if word not in self._rotations:
            raise ConversionError(
                f"unknown rotation word {call.direction!r}; valid: {sorted(self._rotations)}"
            )
        entry = self._rotations[word]
        vec = np.asarray(entry["axis"], dtype=float).reshape(3)
        sign = float(entry.get("sign", 1.0))
        return vec / float(np.linalg.norm(vec)), sign

    def execute(
        self, call: PrimitiveCall, port: LowLevelControlPort
    ) -> ExecutionReceipt:
        caps = port.capabilities()
        snap0 = port.observe_hardware(cameras=())
        pose0 = snap0.active_pose()
        t0 = snap0.sim_time_s

        if call.kind in ("move", "rotate") and call.frame is not None:
            if call.frame not in ("base", caps.frame_name, "tool"):
                raise ConversionError(
                    f"frame {call.frame!r} is not valid in active frame {caps.frame_name!r} (allowed: 'base', {caps.frame_name!r}, 'tool')"
                )

        if call.kind == "move":
            axis = self._resolve_linear_axis(call)
            if call.frame == "tool":
                axis = pose0.rotation @ axis
            goal = pose0.moved(axis * (call.distance_mm / 1000.0))
            speed = (
                caps.default_speed_m_s
                if call.speed_mm_s is None
                else min(call.speed_mm_s / 1000.0, caps.max_speed_m_s)
            )
            grip = snap0.active_gripper()
            holding = bool(
                grip.commanded == "close"
                and (grip.opening_m is None or grip.opening_m > 0.005)
            )
            auto_guard = (
                not call.stop_on_contact
                and caps.has_table
                and caps.table_z_m is not None
                and caps.supports_contact_stop
                and holding
                and float(axis[2]) < -0.5
                and float(goal.position_m[2]) < float(caps.table_z_m) + 0.125
            )
            move_kw: Dict[str, Any] = {
                "linear_speed_m_s": speed,
                "angular_speed_rad_s": caps.default_rotation_speed_rad_s,
                "stop_on_contact": bool(call.stop_on_contact) or auto_guard,
            }
            if auto_guard:
                move_kw["contact_force_limit_n"] = 7.0
            res = port.move_cartesian(goal, **move_kw)
            return self._from_cartesian_result(call, res, port)

        if call.kind == "rotate":
            axis, sign = self._resolve_rotation_axis_sign(call)
            if call.frame == "tool":
                axis = pose0.rotation @ axis
            angle_rad = math.radians(call.angle_deg) * sign
            goal = pose0.turned(axis_angle_to_matrix(axis, angle_rad))
            rot_speed = (
                caps.default_rotation_speed_rad_s
                if call.rot_speed_deg_s is None
                else min(
                    math.radians(call.rot_speed_deg_s), caps.max_rotation_speed_rad_s
                )
            )
            res = port.move_cartesian(
                goal,
                linear_speed_m_s=caps.default_speed_m_s,
                angular_speed_rad_s=rot_speed,
                stop_on_contact=bool(call.stop_on_contact),
            )
            return self._from_cartesian_result(call, res, port)

        if call.kind == "gripper":
            snap1 = port.actuate_gripper(
                call.gripper_state or "open", width_mm=call.width_mm
            )
            grip = snap1.active_gripper()
            pose1 = snap1.active_pose()
            dp = pose1.position_m - pose0.position_m
            return ExecutionReceipt(
                action_type="gripper",
                label=call.describe(),
                outcome="completed",
                stop_reason=f"gripper_{call.gripper_state}",
                pose_before=pose0,
                pose_after=pose1,
                displacement_xyz_mm=(
                    float(dp[0] * 1000.0),
                    float(dp[1] * 1000.0),
                    float(dp[2] * 1000.0),
                ),
                along_axis_mm=0.0,
                lateral_drift_mm=0.0,
                turned_deg=0.0,
                elapsed_s=max(0.0, snap1.sim_time_s - t0),
                executed_steps=1,
                final_jaw_separation_mm=None
                if grip.opening_m is None
                else grip.opening_m * 1000.0,
            )

        if call.kind == "wait":
            snap1 = port.wait_seconds(call.seconds)
            pose1 = snap1.active_pose()
            return ExecutionReceipt(
                action_type="wait",
                label=call.describe(),
                outcome="completed",
                stop_reason="wait_elapsed",
                pose_before=pose0,
                pose_after=pose1,
                displacement_xyz_mm=(0.0, 0.0, 0.0),
                along_axis_mm=0.0,
                lateral_drift_mm=0.0,
                turned_deg=0.0,
                elapsed_s=max(0.0, snap1.sim_time_s - t0),
                executed_steps=1,
            )

        if call.kind == "home":
            res = port.go_home()
            return self._from_cartesian_result(call, res, port)

        raise ConversionError(f"Unsupported primitive kind: {call.kind!r}")

    def _from_cartesian_result(
        self, call: PrimitiveCall, res: Any, port: LowLevelControlPort
    ) -> ExecutionReceipt:
        dp = res.pose_after.position_m - res.pose_before.position_m
        grip = port.observe_hardware(cameras=()).active_gripper()
        return ExecutionReceipt(
            action_type=call.kind,
            label=call.describe(),
            outcome=res.outcome,
            stop_reason=res.abort_reason
            or ("target_reached" if res.outcome == "completed" else res.outcome),
            pose_before=res.pose_before,
            pose_after=res.pose_after,
            displacement_xyz_mm=(
                float(dp[0] * 1000.0),
                float(dp[1] * 1000.0),
                float(dp[2] * 1000.0),
            ),
            along_axis_mm=res.along_axis_m * 1000.0,
            lateral_drift_mm=res.lateral_m * 1000.0,
            turned_deg=float(np.degrees(res.turned_rad)),
            elapsed_s=res.elapsed_s,
            executed_steps=res.executed_steps,
            peak_force_n=res.peak_force_n,
            peak_torque_nm=res.peak_torque_nm,
            final_jaw_separation_mm=None
            if grip.opening_m is None
            else grip.opening_m * 1000.0,
        )
