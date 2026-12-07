"""Rigid poses, 6-axis wrench windows, camera frames, and serial-chain protocol (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

DOWN = np.array([0.0, 0.0, -1.0], dtype=float)
DOWN_WITHIN_DEG = 45.0


def round_mm(metres: Optional[float]) -> Optional[float]:
    return None if metres is None else round(float(metres) * 1000.0, 1)


@dataclass(frozen=True)
class Pose:
    """Rigid body frame in metres and 3x3 proper rotation matrix."""

    position_m: np.ndarray
    rotation: np.ndarray

    @staticmethod
    def of(
        position_m: Sequence[float], rotation: Sequence[Sequence[float]] | np.ndarray
    ) -> "Pose":
        return Pose(
            np.asarray(position_m, dtype=float).reshape(3).copy(),
            np.asarray(rotation, dtype=float).reshape(3, 3).copy(),
        )

    @staticmethod
    def identity() -> "Pose":
        return Pose(np.zeros(3, dtype=float), np.eye(3, dtype=float))

    def moved(self, offset_m: Sequence[float]) -> "Pose":
        return Pose(
            self.position_m + np.asarray(offset_m, dtype=float).reshape(3),
            self.rotation.copy(),
        )

    def turned(self, rotation_delta: np.ndarray) -> "Pose":
        return Pose(
            self.position_m.copy(),
            np.asarray(rotation_delta, dtype=float).reshape(3, 3) @ self.rotation,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "position_mm": [round(float(v) * 1000.0, 2) for v in self.position_m],
            "rotation": [[round(float(v), 6) for v in row] for row in self.rotation],
        }


@dataclass(frozen=True)
class WrenchSample:
    """One timestamped 6-axis force/torque measurement (N, N·m)."""

    timestamp_ns: int
    force_n: Tuple[float, float, float]
    torque_nm: Tuple[float, float, float]

    @property
    def force_norm_n(self) -> float:
        fx, fy, fz = self.force_n
        return float(np.sqrt(fx * fx + fy * fy + fz * fz))

    @property
    def torque_norm_nm(self) -> float:
        mx, my, mz = self.torque_nm
        return float(np.sqrt(mx * mx + my * my + mz * mz))


@dataclass(frozen=True)
class WrenchWindow:
    """200 Hz wrist force/torque sampling window attached to a single control tick."""

    frame_name: str
    samples: Tuple[WrenchSample, ...] = ()
    mean_force_n: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mean_torque_nm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    peak_force_n: float = 0.0
    peak_torque_nm: float = 0.0

    @classmethod
    def from_samples(
        cls, frame_name: str, samples: Sequence[WrenchSample]
    ) -> "WrenchWindow":
        items = tuple(samples)
        if not items:
            return cls(frame_name=frame_name)
        forces = np.asarray([s.force_n for s in items], dtype=float)
        torques = np.asarray([s.torque_nm for s in items], dtype=float)
        f_mean = tuple(float(v) for v in forces.mean(axis=0))
        t_mean = tuple(float(v) for v in torques.mean(axis=0))
        f_peak = float(np.max(np.linalg.norm(forces, axis=1)))
        t_peak = float(np.max(np.linalg.norm(torques, axis=1)))
        return cls(
            frame_name=frame_name,
            samples=items,
            mean_force_n=(f_mean[0], f_mean[1], f_mean[2]),
            mean_torque_nm=(t_mean[0], t_mean[1], t_mean[2]),
            peak_force_n=f_peak,
            peak_torque_nm=t_peak,
        )


@dataclass(frozen=True)
class CameraFrame:
    """Calibrated RGB(-D) camera frame in the active coordinate frame."""

    name: str
    width: int
    height: int
    rgb_jpeg: Optional[str] = None
    rgb_array: Optional[np.ndarray] = None
    depth_png16: Optional[str] = None
    depth_scale: float = 0.001
    depth_min_range_m: Optional[float] = None
    depth_floor_band_share: float = 0.0
    intrinsic: Optional[Tuple[Tuple[float, ...], ...]] = None
    cam2base: Optional[Tuple[Tuple[float, ...], ...]] = None
    timestamp_ns: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "depth_scale": self.depth_scale,
            "depth_floor_band_share": self.depth_floor_band_share,
        }
        if self.rgb_jpeg is not None:
            out["rgb_jpeg"] = self.rgb_jpeg
        if self.depth_png16 is not None:
            out["depth_png16"] = self.depth_png16
        if self.depth_min_range_m is not None:
            out["depth_min_range_m"] = self.depth_min_range_m
        if self.intrinsic is not None:
            out["intrinsic"] = [list(row) for row in self.intrinsic]
        if self.cam2base is not None:
            out["cam2base"] = [list(row) for row in self.cam2base]
        if self.timestamp_ns is not None:
            out["timestamp_ns"] = self.timestamp_ns
        return out


@dataclass(frozen=True)
class CaptureJawState:
    """Proprioceptive four-jaw capture gripper telemetry (boolean contact + pad force + latch switch)."""

    jaw_contact: Tuple[bool, ...] = ()
    jaw_forces_n: Tuple[float, ...] = ()
    pad_force_n: float = 0.0
    opening_norm: Optional[float] = None
    stage: str = ""
    latch_equipped: bool = False
    latch_locked: bool = False

    @property
    def jaws_in_contact(self) -> int:
        return sum(1 for flag in self.jaw_contact if flag)

    @property
    def all_in_contact(self) -> bool:
        return bool(self.jaw_contact) and all(self.jaw_contact)

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "jaw_contact": list(self.jaw_contact),
            "jaws_in_contact": self.jaws_in_contact,
            "pad_force_n": round(float(self.pad_force_n), 3),
            "opening_norm": self.opening_norm,
            "stage": self.stage,
        }
        if self.latch_equipped or self.latch_locked:
            out["latch_equipped"] = bool(self.latch_equipped)
            out["latch_locked"] = bool(self.latch_locked)
        return out


@runtime_checkable
class SerialChainProtocol(Protocol):
    """Read-only kinematics contract exposed by L1 SerialChain and consumed by L0/L2/L5."""

    dof: int
    joint_names: Tuple[str, ...]

    def forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]: ...
    def forward_and_jacobian(
        self, q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def wrist_to_tool(self) -> Tuple[np.ndarray, np.ndarray]: ...
    def solve_pose_ik(
        self,
        q_seed: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        *,
        max_iters: int = 80,
    ) -> Tuple[np.ndarray, float, float]: ...
    def pose_reference_step(
        self,
        reference_q: np.ndarray,
        measured_q: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        *,
        dt: float,
        linear_speed: float,
        angular_speed: float,
        track_measured: bool,
        linear_velocity: Optional[np.ndarray] = None,
        angular_velocity: Optional[np.ndarray] = None,
    ) -> np.ndarray: ...
