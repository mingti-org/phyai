"""Standardized observation and objective telemetry snapshot models (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .pose import CameraFrame, CaptureJawState, Pose, WrenchWindow


@dataclass(frozen=True)
class WrenchSummary:
    """Objective 6-axis force/torque statistics computed from a 200 Hz sampling window."""

    force_xyz_n: Tuple[float, float, float]
    torque_xyz_nm: Tuple[float, float, float]
    force_norm_n: float
    torque_norm_nm: float
    window_peak_force_n: float
    window_peak_torque_nm: float
    sample_count: int

    @classmethod
    def from_window(cls, window: WrenchWindow) -> "WrenchSummary":
        fx, fy, fz = window.mean_force_n
        mx, my, mz = window.mean_torque_nm
        return cls(
            force_xyz_n=(fx, fy, fz),
            torque_xyz_nm=(mx, my, mz),
            force_norm_n=float(np.sqrt(fx * fx + fy * fy + fz * fz)),
            torque_norm_nm=float(np.sqrt(mx * mx + my * my + mz * mz)),
            window_peak_force_n=float(window.peak_force_n),
            window_peak_torque_nm=float(window.peak_torque_nm),
            sample_count=len(window.samples),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "force_xyz_n": [round(v, 3) for v in self.force_xyz_n],
            "torque_xyz_nm": [round(v, 4) for v in self.torque_xyz_nm],
            "force_norm_n": round(self.force_norm_n, 3),
            "torque_norm_nm": round(self.torque_norm_nm, 4),
            "window_peak_force_n": round(self.window_peak_force_n, 3),
            "window_peak_torque_nm": round(self.window_peak_torque_nm, 4),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Only objective sensor measurements visible to VLM roles (zero scorer/hints)."""

    sim_time_s: float
    frame_name: str
    frame_epoch: int
    active_arm: str
    tcp_position_mm: Tuple[float, float, float]
    tool_approach_dir: str
    jaw_opening_axis_desc: str
    gripper_commanded: Optional[str]
    jaw_separation_mm: Optional[float]
    holding_inferred: Optional[bool]
    clearance_mm: Optional[float]
    clearance_measured_live: bool
    wrist_wrench: Optional[WrenchSummary] = None
    capture_jaws: Optional[CaptureJawState] = None
    inactive_arms: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    landmarks_mm: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    panel_frame_source: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "sim_time_s": round(float(self.sim_time_s), 3),
            "frame_name": self.frame_name,
            "frame_epoch": self.frame_epoch,
            "active_arm": self.active_arm,
            "tcp_position_mm": [round(float(v), 2) for v in self.tcp_position_mm],
            "tool_approach_dir": self.tool_approach_dir,
            "jaw_opening_axis_desc": self.jaw_opening_axis_desc,
            "gripper_commanded": self.gripper_commanded,
            "jaw_separation_mm": None
            if self.jaw_separation_mm is None
            else round(self.jaw_separation_mm, 2),
            "holding_inferred": self.holding_inferred,
            "clearance_mm": None
            if self.clearance_mm is None
            else round(self.clearance_mm, 1),
            "clearance_measured_live": self.clearance_measured_live,
        }
        if self.wrist_wrench is not None:
            out["wrist_wrench"] = self.wrist_wrench.as_dict()
        if self.capture_jaws is not None:
            out["capture_jaws"] = self.capture_jaws.as_dict()
        if self.inactive_arms:
            out["inactive_arms"] = {k: dict(v) for k, v in self.inactive_arms.items()}
        if self.landmarks_mm:
            out["landmarks_mm"] = {k: dict(v) for k, v in self.landmarks_mm.items()}
        if self.panel_frame_source is not None:
            out["panel_frame_source"] = self.panel_frame_source
        return out


@dataclass(frozen=True)
class Observation:
    """Immutable multimodal observation shared across Grounding, Execution, and Mission."""

    capture_time: float
    images: Tuple[np.ndarray, ...]
    camera_names: Tuple[str, ...]
    raw_cameras: Mapping[str, CameraFrame]
    pose: Pose
    telemetry: TelemetrySnapshot
    camera_legend: str = ""
