"""Robot adapter, low-level control port, and capabilities contracts (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import numpy as np

from .pose import (
    CameraFrame,
    CaptureJawState,
    Pose,
    SerialChainProtocol,
    WrenchWindow,
    round_mm,
)
from .recording import RecorderSink


@dataclass(frozen=True)
class ArmSpec:
    """Static kinematic topology and workspace envelope for one robot arm."""

    arm_id: str
    dof: int = 6
    actuator_kind: str = "parallel_jaw"
    wrist_camera: Optional[str] = "wrist"
    reach_m: Optional[float] = None
    reach_origin_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    reach_shape: str = "cylinder_xy"
    tool_approach_axis_local: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    tool_jaw_axis_local: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    gripper_open_span_m: Optional[float] = None
    gripper_pad_length_m: Optional[float] = None
    gripper_empty_band_m: Optional[float] = 0.003
    gripper_empty_band_fraction: Optional[float] = 0.04
    gripper_wide_open_fraction: float = 0.90


@dataclass(frozen=True)
class GripperReading:
    """Objective parallel-jaw or capture-jaw encoder measurement."""

    opening_m: Optional[float] = None
    raw: Optional[float] = None
    raw_open: Optional[float] = None
    raw_closed: Optional[float] = None
    open_span_m: Optional[float] = None
    commanded: Optional[str] = None
    moving: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "opening_mm": None
            if self.opening_m is None
            else round(self.opening_m * 1000.0, 2),
            "raw": self.raw,
            "raw_open": self.raw_open,
            "raw_closed": self.raw_closed,
            "commanded": self.commanded,
            "moving": self.moving,
        }


@dataclass(frozen=True)
class Capabilities:
    """Authoritative hardware/kinematic capability snapshot in the active frame."""

    backend_name: str
    frame_name: str = "base"
    frame_epoch: int = 0
    arms: Tuple[ArmSpec, ...] = (ArmSpec(arm_id="main"),)
    active_arm: str = "main"
    control_hz: float = 20.0
    max_translation_m: float = 0.40
    max_rotation_rad: float = 1.5708
    max_speed_m_s: float = 0.15
    max_rotation_speed_rad_s: float = 1.0
    default_speed_m_s: float = 0.05
    default_rotation_speed_rad_s: float = 0.5
    max_command_translation_m: float = 0.40
    max_command_rotation_rad: float = 1.5708
    arrival_tolerance_m: float = 0.005
    control_point_offset_m: float = 0.0
    mission_budget_s: Optional[float] = None
    has_table: bool = True
    has_depth: bool = True
    has_wrist_wrench: bool = False
    supports_joint_servo: bool = False
    supports_contact_stop: bool = False
    contact_stop_trusted: bool = False
    supports_home: bool = False
    gravity: bool = True
    table_z_m: Optional[float] = None
    floor_above_table_m: Optional[float] = None
    ceiling_above_table_m: Optional[float] = None
    comfortable_reach_m: Optional[float] = None
    max_object_height_m: Optional[float] = None
    camera_legend: str = ""
    panel_frame_source: Optional[str] = None
    available_worksurfaces: Tuple[str, ...] = ()

    def arm_spec(self, arm_id: Optional[str] = None) -> ArmSpec:
        wanted = arm_id or self.active_arm
        for spec in self.arms:
            if spec.arm_id == wanted:
                return spec
        return self.arms[0] if self.arms else ArmSpec(arm_id=wanted or "main")

    def as_dict(self) -> Dict[str, Any]:
        spec = self.arm_spec()
        return {
            "backend_name": self.backend_name,
            "frame_name": self.frame_name,
            "frame_epoch": self.frame_epoch,
            "active_arm": self.active_arm,
            "arms": [a.arm_id for a in self.arms],
            "control_hz": self.control_hz,
            "max_translation_mm": round_mm(self.max_translation_m),
            "max_rotation_deg": round(float(np.degrees(self.max_rotation_rad)), 2),
            "max_command_translation_mm": round_mm(self.max_command_translation_m),
            "max_command_rotation_deg": round(
                float(np.degrees(self.max_command_rotation_rad)), 1
            ),
            "max_speed_mm_s": round_mm(self.max_speed_m_s),
            "default_speed_mm_s": round_mm(self.default_speed_m_s),
            "has_table": self.has_table,
            "has_depth": self.has_depth,
            "has_wrist_wrench": self.has_wrist_wrench,
            "supports_joint_servo": self.supports_joint_servo,
            "supports_contact_stop": self.supports_contact_stop,
            "supports_home": self.supports_home,
            "gravity": self.gravity,
            "table_z_mm": round_mm(self.table_z_m),
            "floor_above_table_mm": round_mm(self.floor_above_table_m),
            "ceiling_above_table_mm": round_mm(self.ceiling_above_table_m),
            "reach_mm": round_mm(spec.reach_m),
            "gripper_open_span_mm": round_mm(spec.gripper_open_span_m),
            "panel_frame_source": self.panel_frame_source,
            "available_worksurfaces": list(self.available_worksurfaces),
        }


@dataclass(frozen=True)
class HardwareSnapshot:
    """Single atomic proprioceptive + visual hardware reading (zero privileged truth)."""

    sim_time_s: float
    frame_name: str
    frame_epoch: int
    active_arm: str
    arm_poses: Mapping[str, Pose]
    arm_joints: Mapping[str, Tuple[float, ...]]
    grippers: Mapping[str, GripperReading]
    cameras: Mapping[str, CameraFrame]
    wrist_wrench: Optional[WrenchWindow] = None
    capture_jaws: Optional[CaptureJawState] = None
    handoff_goal: Optional[Mapping[str, Any]] = None

    def active_pose(self) -> Pose:
        if self.active_arm in self.arm_poses:
            return self.arm_poses[self.active_arm]
        return next(iter(self.arm_poses.values()))

    def active_gripper(self) -> GripperReading:
        if self.active_arm in self.grippers:
            return self.grippers[self.active_arm]
        return next(iter(self.grippers.values()), GripperReading())


@dataclass(frozen=True)
class CartesianMoveResult:
    """Measured outcome of one low-level Cartesian move or home step."""

    outcome: str
    pose_before: Pose
    pose_after: Pose
    moved_m: float
    along_axis_m: float
    lateral_m: float
    turned_rad: float
    elapsed_s: float
    executed_steps: int
    abort_reason: str = ""
    peak_force_n: Optional[float] = None
    peak_torque_nm: Optional[float] = None


@dataclass(frozen=True)
class EvaluationReport:
    """Authoritative post-episode benchmark report (consumed ONLY by evals/ after close)."""

    available: bool
    passed: Optional[bool]
    score: Optional[float] = None
    status: str = ""
    milestones: Mapping[str, Any] = field(default_factory=dict)
    stage_results: Mapping[str, Any] = field(default_factory=dict)
    raw_ground_truth: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "passed": self.passed,
            "score": self.score,
            "status": self.status,
            "milestones": dict(self.milestones),
            "stage_results": dict(self.stage_results),
            "raw_ground_truth": dict(self.raw_ground_truth),
        }


@runtime_checkable
class LowLevelControlPort(Protocol):
    """Uniform hardware control port shared by PrimitiveExecutor and all MechanismSkills."""

    def capabilities(self) -> Capabilities: ...
    def observe_hardware(
        self, cameras: Optional[Sequence[str]] = None
    ) -> HardwareSnapshot: ...
    def serial_chain(
        self, arm_id: Optional[str] = None
    ) -> Optional[SerialChainProtocol]: ...

    def move_cartesian(
        self,
        goal: Pose,
        *,
        linear_speed_m_s: float,
        angular_speed_rad_s: float,
        stop_on_contact: bool = False,
        contact_force_limit_n: Optional[float] = None,
        contact_torque_limit_nm: Optional[float] = None,
    ) -> CartesianMoveResult: ...

    def step_joint_targets(
        self,
        joint_rows: Sequence[Sequence[float]],
        *,
        gripper_opening_norm: Optional[float] = None,
    ) -> HardwareSnapshot: ...

    def actuate_gripper(
        self,
        state: str,
        *,
        width_mm: Optional[float] = None,
    ) -> HardwareSnapshot: ...

    def wait_seconds(self, seconds: float) -> HardwareSnapshot: ...
    def go_home(self) -> CartesianMoveResult: ...


@runtime_checkable
class CaptureCapablePort(LowLevelControlPort, Protocol):
    """Narrow port implemented only by dual-arm capture-service adapters."""

    def step_capture_arm_8d(
        self,
        capture_action_rows_8d: Sequence[Sequence[float]],
        *,
        operating_prepark_rows_7d: Optional[Sequence[Sequence[float]]] = None,
    ) -> HardwareSnapshot: ...

    def complete_handoff_and_calibrate_panel(
        self,
    ) -> Tuple[HardwareSnapshot, Mapping[str, float | int | bool | str]]: ...


@runtime_checkable
class WorksurfacePort(LowLevelControlPort, Protocol):
    """Optional narrow port for embodiments with multiple calibrated operating worksurfaces."""

    def available_worksurfaces(self) -> Tuple[str, ...]: ...

    def switch_worksurface(
        self,
        worksurface: str,
    ) -> Tuple[HardwareSnapshot, Mapping[str, float | int | bool | str]]: ...


@runtime_checkable
class RobotAdapter(LowLevelControlPort, Protocol):
    """Canonical adapter protocol for all simulators and real robots."""

    task_instruction: str
    task_suite_name: str

    def bind_recorder(self, recorder: Optional[RecorderSink]) -> None: ...
    def connect(self) -> None: ...
    def set_active_arm(self, arm_id: str) -> None: ...
    def sample_history_frames(
        self,
        window_s: float = 5.0,
        step_s: float = 1.0,
        min_gap_s: float = 0.6,
    ) -> Sequence[Tuple[float, Mapping[str, np.ndarray]]]: ...
    def episode_over(self) -> bool: ...
    def step_counters(self) -> Mapping[str, Any]: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def collect_evaluation(self) -> EvaluationReport: ...
