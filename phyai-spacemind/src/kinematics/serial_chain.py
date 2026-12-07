"""Pure-numpy serial-chain forward kinematics, Jacobian, and damped least-squares IK (L1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .transforms import axis_angle_to_matrix, rotation_vector


@dataclass(frozen=True)
class ChainSegment:
    position: np.ndarray
    rotation: np.ndarray
    joint_index: Optional[int]
    joint_position: Optional[np.ndarray]
    joint_axis: Optional[np.ndarray]


class SerialChain:
    """Pure-numpy serial chain parsed from a ``serial_chain_fk_v1`` declaration."""

    def __init__(
        self, segments: Tuple[ChainSegment, ...], joint_names: Tuple[str, ...]
    ) -> None:
        self.segments = segments
        self.joint_names = joint_names
        self.dof = len(joint_names)

    @classmethod
    def from_declaration(cls, declaration: Mapping[str, Any]) -> "SerialChain":
        if (
            not isinstance(declaration, Mapping)
            or declaration.get("schema") != "serial_chain_fk_v1"
        ):
            raise ValueError("Expected serial_chain_fk_v1 kinematics declaration")
        raw_segments = declaration.get("segments") or []
        raw_names = declaration.get("joint_names") or []
        if not raw_segments or not raw_names:
            raise ValueError("Kinematics declaration missing segments or joint_names")
        segments = tuple(
            ChainSegment(
                position=np.asarray(seg["position"], dtype=float),
                rotation=np.asarray(seg["rotation"], dtype=float),
                joint_index=None
                if seg.get("joint_index") is None
                else int(seg["joint_index"]),
                joint_position=(
                    None
                    if seg.get("joint_position") is None
                    else np.asarray(seg["joint_position"], dtype=float)
                ),
                joint_axis=(
                    None
                    if seg.get("joint_axis") is None
                    else np.asarray(seg["joint_axis"], dtype=float)
                ),
            )
            for seg in raw_segments
        )
        return cls(segments=segments, joint_names=tuple(str(n) for n in raw_names))

    def forward_and_jacobian(
        self, q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tool ``(position_m, rotation_3x3, jacobian_6xN)`` in the chain's base frame."""
        joints = np.asarray(q, dtype=float)
        if joints.shape != (self.dof,):
            raise ValueError(
                f"Expected joint vector of shape ({self.dof},), got {joints.shape}"
            )
        pos = np.zeros(3, dtype=float)
        rot = np.eye(3, dtype=float)
        origins: list[Optional[np.ndarray]] = [None] * self.dof
        axes: list[Optional[np.ndarray]] = [None] * self.dof
        for seg in self.segments:
            pos = pos + rot @ seg.position
            rot = rot @ seg.rotation
            if seg.joint_index is not None:
                idx = seg.joint_index
                jpos = (
                    seg.joint_position
                    if seg.joint_position is not None
                    else np.zeros(3, dtype=float)
                )
                jaxis = (
                    seg.joint_axis
                    if seg.joint_axis is not None
                    else np.array([0.0, 0.0, 1.0], dtype=float)
                )
                origin = pos + rot @ jpos
                axis = rot @ jaxis
                norm = float(np.linalg.norm(axis))
                if norm > 1e-12:
                    axis = axis / norm
                origins[idx] = origin
                axes[idx] = axis
                angle = float(joints[idx])
                if abs(angle) > 1e-15:
                    delta_r = axis_angle_to_matrix(jaxis, angle)
                    pos = origin + rot @ (delta_r @ (-jpos))
                    rot = rot @ delta_r
        jac = np.zeros((6, self.dof), dtype=float)
        for idx in range(self.dof):
            axis = axes[idx]
            origin = origins[idx]
            if axis is not None and origin is not None:
                jac[:3, idx] = np.cross(axis, pos - origin)
                jac[3:, idx] = axis
        return pos, rot, jac

    def forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pos, rot, _ = self.forward_and_jacobian(q)
        return pos, rot

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        _, _, jac = self.forward_and_jacobian(q)
        return jac

    def wrist_to_tool(self) -> Tuple[np.ndarray, np.ndarray]:
        """Fixed transform from final wrist body to TCP."""
        last_joint = max(
            i for i, seg in enumerate(self.segments) if seg.joint_index is not None
        )
        pos = np.zeros(3, dtype=float)
        rot = np.eye(3, dtype=float)
        for seg in self.segments[last_joint + 1 :]:
            pos = pos + rot @ seg.position
            rot = rot @ seg.rotation
        return pos, rot

    def solve_pose_ik(
        self,
        q_seed: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        *,
        max_iters: int = 80,
        damping: float = 1e-3,
        joint_limit_rad: float = 3.141,
    ) -> Tuple[np.ndarray, float, float]:
        """Damped least-squares inverse kinematics returning ``(q, pos_err_m, rot_err_rad)``."""
        q = np.asarray(q_seed, dtype=float).reshape(self.dof).copy()
        p_goal = np.asarray(target_pos, dtype=float).reshape(3)
        r_goal = np.asarray(target_rot, dtype=float).reshape(3, 3)
        eye6 = np.eye(6, dtype=float)
        pos_err = float("inf")
        rot_err = float("inf")
        for _ in range(max(1, int(max_iters))):
            p_cur, r_cur, jac = self.forward_and_jacobian(q)
            ep = p_goal - p_cur
            er = rotation_vector(r_goal @ r_cur.T)
            pos_err = float(np.linalg.norm(ep))
            rot_err = float(np.linalg.norm(er))
            if pos_err < 1e-4 and rot_err < 1e-3:
                break
            err = np.concatenate((ep, er))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (damping * damping) * eye6, err)
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.25:
                dq = dq * (0.25 / max_step)
            q = np.clip(q + dq, -joint_limit_rad, joint_limit_rad)
        p_cur, r_cur, _ = self.forward_and_jacobian(q)
        return (
            q,
            float(np.linalg.norm(p_goal - p_cur)),
            float(np.linalg.norm(rotation_vector(r_goal @ r_cur.T))),
        )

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
        lead_bounds: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Bounded Jacobian reference step with measured deflection compensation."""
        ref_q = np.asarray(reference_q, dtype=float).reshape(self.dof)
        meas_q = np.asarray(measured_q, dtype=float).reshape(self.dof)
        ref_p, ref_r, ref_jac = self.forward_and_jacobian(ref_q)
        if track_measured:
            p, r, jac = self.forward_and_jacobian(meas_q)
            error = (
                min(1.0, 4.0 * dt)
                * np.r_[position - p, rotation_vector(rotation @ r.T)]
            )
            if linear_velocity is not None:
                error[:3] = np.asarray(linear_velocity, dtype=float) * dt
            if angular_velocity is not None:
                error[3:] = np.asarray(angular_velocity, dtype=float) * dt
        else:
            jac = ref_jac
            error = np.r_[position - ref_p, rotation_vector(rotation @ ref_r.T)]
        scale = max(
            1.0,
            float(np.linalg.norm(error[:3])) / max(linear_speed * dt, 1e-9),
            float(np.linalg.norm(error[3:])) / max(angular_speed * dt, 1e-9),
        )
        error = error / scale
        candidate = ref_q + np.linalg.lstsq(jac, error, rcond=1e-5)[0]
        lead = candidate - meas_q
        raw_lb = (
            [0.036, 0.036, 0.036, 0.022, 0.022, 0.042]
            if lead_bounds is None
            else list(lead_bounds)
        )
        lead_bounds = np.array(raw_lb[: self.dof], dtype=float)
        if len(lead_bounds) < self.dof:
            lead_bounds = np.pad(
                lead_bounds, (0, self.dof - len(lead_bounds)), constant_values=0.036
            )
        lead = lead / max(1.0, float(np.max(np.abs(lead) / lead_bounds)))
        bounded_q = np.clip(meas_q + lead, -3.140, 3.140)
        increment = bounded_q - ref_q
        twist = ref_jac @ increment
        inc_scale = max(
            1.0,
            float(np.linalg.norm(twist[:3])) / max(linear_speed * dt, 1e-9),
            float(np.linalg.norm(twist[3:])) / max(angular_speed * dt, 1e-9),
        )
        return ref_q + increment / inc_scale
