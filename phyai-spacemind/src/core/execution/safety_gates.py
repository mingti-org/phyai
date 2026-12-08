"""Pure physical and geometric safety gates (L4b, zero task-name heuristics)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Protocol, Sequence

import numpy as np

from src.contracts.actions import ActionCall, CommandBatch, PrimitiveCall, SkillCall
from src.contracts.observation import Observation
from src.contracts.robot import Capabilities


@dataclass(frozen=True)
class GateVerdict:
    allowed: bool
    reason: str = ""


class SafetyGate(Protocol):
    name: str

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict: ...


def _resolve_direction_vec(
    direction: Optional[str],
    axis: Optional[Sequence[float]],
    directions: Mapping[str, Any],
) -> Optional[np.ndarray]:
    if axis is not None:
        v = np.asarray(axis, dtype=float).reshape(3)
        n = float(np.linalg.norm(v))
        return None if n < 1e-9 else v / n
    if direction and direction in directions:
        raw = directions[direction]
        v = np.asarray(
            raw["axis"] if isinstance(raw, Mapping) else raw, dtype=float
        ).reshape(3)
        n = float(np.linalg.norm(v))
        return None if n < 1e-9 else v / n
    return None


def _extract_motion_displacement_m(
    call: ActionCall, obs: Observation, directions: Mapping[str, Any]
) -> Optional[np.ndarray]:
    """Return commanded displacement vector in active base frame for move primitives and linear skills."""
    if isinstance(call, PrimitiveCall) and call.kind == "move":
        axis = _resolve_direction_vec(call.direction, call.axis, directions)
        if axis is None:
            return None
        if call.frame == "tool":
            axis = obs.pose.rotation @ axis
        return axis * (call.distance_mm / 1000.0)
    if isinstance(call, SkillCall) and call.skill in (
        "alignment_move",
        "linear_pull_push",
    ):
        params = call.params or {}
        dist_mm = (
            params.get("distance_mm")
            if call.skill == "alignment_move"
            else params.get("max_distance_mm")
        )
        if dist_mm is None:
            return None
        axis = _resolve_direction_vec(
            params.get("direction"), params.get("axis"), directions
        )
        if axis is None:
            return None
        return axis * (float(dist_mm) / 1000.0)
    return None


class FrameValidityGate:
    """Rejects PrimitiveCalls referencing stale or unsupported coordinate frames."""

    name = "frame_validity"

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict:
        if (
            isinstance(call, PrimitiveCall)
            and call.kind in ("move", "rotate")
            and call.frame is not None
        ):
            if call.frame not in ("base", caps.frame_name, "tool"):
                return GateVerdict(
                    False,
                    f"frame {call.frame!r} invalid in active frame {caps.frame_name!r} (epoch={caps.frame_epoch})",
                )
        return GateVerdict(True)


class HardFloorGate:
    """Prevents any commanded Cartesian move or linear skill from piercing below ``table_z_m + floor_above_table_m``."""

    name = "hard_floor"

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict:
        if caps.table_z_m is None:
            return GateVerdict(True)
        disp = _extract_motion_displacement_m(call, obs, directions)
        if disp is None:
            return GateVerdict(True)
        target_z = float(obs.pose.position_m[2] + disp[2])
        if (
            caps.floor_above_table_m is not None
            and isinstance(call, PrimitiveCall)
            and float(disp[2]) < -1e-4
        ):
            floor_z = float(caps.table_z_m) + float(caps.floor_above_table_m)
            if target_z < floor_z - 1e-4:
                return GateVerdict(
                    False,
                    f"commanded move ends at z={target_z * 1000.0:.1f} mm, below hard floor z={floor_z * 1000.0:.1f} mm",
                )
        if (
            caps.ceiling_above_table_m is not None
            and isinstance(call, PrimitiveCall)
            and float(disp[2]) > 1e-4
        ):
            ceiling_z = float(caps.table_z_m) + float(caps.ceiling_above_table_m)
            if target_z > ceiling_z + 1e-4:
                return GateVerdict(
                    False,
                    f"commanded move ends at z={target_z * 1000.0:.1f} mm, above workspace ceiling z={ceiling_z * 1000.0:.1f} mm",
                )
        return GateVerdict(True)


class ReachEnvelopeGate:
    """Rejects Cartesian moves or linear skills whose target leaves the arm's declared reach envelope."""

    name = "reach_envelope"

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict:
        spec = caps.arm_spec(obs.telemetry.active_arm)
        if spec.reach_m is None:
            return GateVerdict(True)
        disp = _extract_motion_displacement_m(call, obs, directions)
        if disp is None:
            return GateVerdict(True)
        goal = obs.pose.position_m + disp
        origin = np.asarray(spec.reach_origin_m, dtype=float).reshape(3)
        delta = goal - origin
        dist = (
            float(np.linalg.norm(delta[:2]))
            if spec.reach_shape == "cylinder_xy"
            else float(np.linalg.norm(delta))
        )
        if dist > float(spec.reach_m) + 1e-4:
            return GateVerdict(
                False,
                f"target reach {dist * 1000.0:.1f} mm exceeds arm reach limit {spec.reach_m * 1000.0:.1f} mm",
            )
        return GateVerdict(True)


class CommandMagnitudeGate:
    """Enforces per-command translation/rotation bounds declared in Capabilities."""

    name = "command_magnitude"

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict:
        if isinstance(call, PrimitiveCall):
            if (
                call.kind == "move"
                and (call.distance_mm / 1000.0) > caps.max_command_translation_m + 1e-6
            ):
                return GateVerdict(
                    False,
                    f"move {call.distance_mm:.1f} mm exceeds max_command_translation_mm={caps.max_command_translation_m * 1000.0:.1f}",
                )
            if (
                call.kind == "rotate"
                and math.radians(call.angle_deg) > caps.max_command_rotation_rad + 1e-6
            ):
                return GateVerdict(
                    False,
                    f"rotate {call.angle_deg:.1f} deg exceeds max_command_rotation_deg={math.degrees(caps.max_command_rotation_rad):.1f}",
                )
        return GateVerdict(True)


class CaptureInterlockGate:
    """Pure mechanical interlock: prevents operating-panel moves while capture arm is active, and vice versa."""

    name = "capture_interlock"

    def check(
        self,
        call: ActionCall,
        obs: Observation,
        caps: Capabilities,
        directions: Mapping[str, Any],
    ) -> GateVerdict:
        is_switch_ws = (
            isinstance(call, SkillCall)
            and call.skill == "capture_handoff"
            and str((call.params or {}).get("phase") or "").strip().lower()
            == "switch_worksurface"
        )
        if obs.telemetry.active_arm == "capture":
            if is_switch_ws:
                return GateVerdict(
                    False,
                    "capture_handoff phase='switch_worksurface' requires active_arm=='operating'",
                )
            if isinstance(call, SkillCall) and call.skill != "capture_handoff":
                return GateVerdict(
                    False,
                    f"skill {call.skill!r} cannot run while active_arm=='capture'",
                )
            if isinstance(call, PrimitiveCall) and call.kind in (
                "move",
                "rotate",
                "gripper",
            ):
                return GateVerdict(
                    False,
                    "during capture phase use skill 'capture_handoff' rather than raw operating primitives",
                )
        elif (
            isinstance(call, SkillCall)
            and call.skill == "capture_handoff"
            and not is_switch_ws
        ):
            return GateVerdict(
                False,
                f"skill 'capture_handoff' requires active_arm=='capture', currently {obs.telemetry.active_arm!r}",
            )
        return GateVerdict(True)


class SafetyGateChain:
    """Runs all registered pure physical safety gates over a CommandBatch."""

    def __init__(
        self, gates: Sequence[SafetyGate], directions: Mapping[str, Any]
    ) -> None:
        self.gates = tuple(gates)
        self.directions = dict(directions)

    def validate(
        self, batch: CommandBatch, obs: Observation, caps: Capabilities
    ) -> GateVerdict:
        for call in batch.actions:
            for gate in self.gates:
                verdict = gate.check(call, obs, caps, self.directions)
                if not verdict.allowed:
                    return GateVerdict(False, f"[{gate.name}] {verdict.reason}")
        return GateVerdict(True)


def build_safety_gates(directions: Mapping[str, Any]) -> SafetyGateChain:
    return SafetyGateChain(
        gates=(
            FrameValidityGate(),
            CaptureInterlockGate(),
            HardFloorGate(),
            ReachEnvelopeGate(),
            CommandMagnitudeGate(),
        ),
        directions=directions,
    )
