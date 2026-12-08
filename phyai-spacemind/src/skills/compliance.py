"""Generic 200 Hz wrist wrench taring, admittance compliance, and in-place unloading (L2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from src.contracts.pose import SerialChainProtocol, WrenchWindow
from src.contracts.robot import GripperReading, LowLevelControlPort


@dataclass
class WrenchTare:
    """Zero-bias baseline captured at skill entry from 200 Hz wrench samples."""

    force_bias_n: np.ndarray
    torque_bias_nm: np.ndarray

    @classmethod
    def from_window(cls, window: Optional[WrenchWindow]) -> "WrenchTare":
        if window is None:
            return cls(np.zeros(3, dtype=float), np.zeros(3, dtype=float))
        return cls(
            np.asarray(window.mean_force_n, dtype=float).copy(),
            np.asarray(window.mean_torque_nm, dtype=float).copy(),
        )

    def net(
        self, window: Optional[WrenchWindow]
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Return ``(net_force_n, net_torque_nm, window_peak_force_n, window_peak_torque_nm)``."""
        if window is None:
            return np.zeros(3, dtype=float), np.zeros(3, dtype=float), 0.0, 0.0
        if window.samples:
            f_arr = (
                np.asarray([s.force_n for s in window.samples], dtype=float)
                - self.force_bias_n
            )
            t_arr = (
                np.asarray([s.torque_nm for s in window.samples], dtype=float)
                - self.torque_bias_nm
            )
            return (
                f_arr.mean(axis=0),
                t_arr.mean(axis=0),
                float(np.max(np.linalg.norm(f_arr, axis=1))),
                float(np.max(np.linalg.norm(t_arr, axis=1))),
            )
        f_net = np.asarray(window.mean_force_n, dtype=float) - self.force_bias_n
        t_net = np.asarray(window.mean_torque_nm, dtype=float) - self.torque_bias_nm
        return f_net, t_net, float(np.linalg.norm(f_net)), float(np.linalg.norm(t_net))


class WrenchMonitor:
    """Tracks EMA-filtered 6-axis wrench and peak loads over a skill execution."""

    def __init__(self, tare: WrenchTare, *, alpha: float = 0.45) -> None:
        self.tare = tare
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.force_n = np.zeros(3, dtype=float)
        self.torque_nm = np.zeros(3, dtype=float)
        self.peak_force_n: float = 0.0
        self.peak_torque_nm: float = 0.0
        self._initialized = False

    def update(self, window: Optional[WrenchWindow]) -> Tuple[np.ndarray, np.ndarray]:
        f_net, t_net, f_pk, t_pk = self.tare.net(window)
        self.peak_force_n = max(self.peak_force_n, f_pk)
        self.peak_torque_nm = max(self.peak_torque_nm, t_pk)
        if not self._initialized:
            self.force_n = f_net.copy()
            self.torque_nm = t_net.copy()
            self._initialized = True
        else:
            self.force_n = self.alpha * f_net + (1.0 - self.alpha) * self.force_n
            self.torque_nm = self.alpha * t_net + (1.0 - self.alpha) * self.torque_nm
        return self.force_n, self.torque_nm

    def overloaded(self, force_limit_n: float, torque_limit_nm: float) -> Optional[str]:
        if float(np.linalg.norm(self.force_n)) >= float(force_limit_n):
            return "force_overload"
        if float(np.linalg.norm(self.torque_nm)) >= float(torque_limit_nm):
            return "torque_overload"
        return None


def admittance_twist(
    force_n: np.ndarray,
    torque_nm: np.ndarray,
    *,
    force_gain_m_s_per_n: float = 0.0012,
    torque_gain_rad_s_per_nm: float = 0.08,
    force_deadband_n: float = 0.8,
    torque_deadband_nm: float = 0.05,
    max_lin_m_s: float = 0.015,
    max_ang_rad_s: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute bounded damped linear & angular compliance velocity from net force/torque."""
    fn = float(np.linalg.norm(force_n))
    if fn > force_deadband_n:
        v = (force_n / fn) * ((fn - force_deadband_n) * force_gain_m_s_per_n)
        vn = float(np.linalg.norm(v))
        if vn > max_lin_m_s:
            v = v * (max_lin_m_s / vn)
    else:
        v = np.zeros(3, dtype=float)

    tn = float(np.linalg.norm(torque_nm))
    if tn > torque_deadband_nm:
        w = (torque_nm / tn) * ((tn - torque_deadband_nm) * torque_gain_rad_s_per_nm)
        wn = float(np.linalg.norm(w))
        if wn > max_ang_rad_s:
            w = w * (max_ang_rad_s / wn)
    else:
        w = np.zeros(3, dtype=float)
    return v, w


def detect_grip_slip(
    initial_opening_m: Optional[float],
    current: Optional[GripperReading],
    *,
    empty_band_m: float = 0.003,
) -> bool:
    """Detect if a closed gripper holding a fixture has collapsed to empty-close width."""
    if initial_opening_m is None or current is None or current.opening_m is None:
        return False
    if (current.commanded or "").lower() != "close":
        return False
    return initial_opening_m > empty_band_m * 1.5 and current.opening_m <= empty_band_m


def unload_wrench_in_place(
    port: LowLevelControlPort,
    chain: Optional[SerialChainProtocol],
    ref_q: np.ndarray,
    *,
    dt: float = 0.02,
    steps: int = 8,
) -> Tuple[np.ndarray, int]:
    """Smoothly pull joint reference back onto measured pose to release stored servo preload."""
    if chain is None or steps <= 0:
        return ref_q, 0
    executed = 0
    cur_ref = np.asarray(ref_q, dtype=float).copy()
    for _ in range(int(steps)):
        snap = port.observe_hardware(cameras=())
        q_meas = np.asarray(snap.arm_joints.get(snap.active_arm, cur_ref), dtype=float)
        if q_meas.size != chain.dof:
            break
        p_meas, r_meas = chain.forward(q_meas)
        cur_ref = chain.pose_reference_step(
            cur_ref,
            q_meas,
            p_meas,
            r_meas,
            dt=dt,
            linear_speed=0.015,
            angular_speed=0.15,
            track_measured=False,
        )
        port.step_joint_targets([cur_ref.tolist()])
        executed += 1
    return cur_ref, executed


def direction_to_unit_axis(
    direction: Optional[str],
    axis: Optional[Sequence[float]],
    direction_table: Optional[dict] = None,
) -> np.ndarray:
    """Resolve either an explicit 3D axis or a canonical direction word to a unit vector."""
    if axis is not None:
        v = np.asarray(axis, dtype=float).reshape(3)
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            raise ValueError("axis cannot be zero")
        return v / n
    word = str(direction or "").strip().lower()
    defaults = {
        "up": (0.0, 0.0, 1.0),
        "down": (0.0, 0.0, -1.0),
        "forward": (1.0, 0.0, 0.0),
        "backward": (-1.0, 0.0, 0.0),
        "left": (0.0, 1.0, 0.0),
        "right": (0.0, -1.0, 0.0),
    }
    if direction_table and word in direction_table:
        raw = direction_table[word]
        vec = raw["axis"] if isinstance(raw, dict) else raw
        v = np.asarray(vec, dtype=float).reshape(3)
        return v / float(np.linalg.norm(v))
    if word in defaults:
        return np.asarray(defaults[word], dtype=float)
    raise ValueError(
        f"Unknown direction {direction!r}; provide direction word or explicit 3D axis"
    )
