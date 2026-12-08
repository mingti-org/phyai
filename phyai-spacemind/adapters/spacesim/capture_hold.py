"""Capture arm 8D actuator encoding and operating-phase four-jaw clamping hold regulator (L5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from src.contracts.pose import CaptureJawState

AXIAL_LO_M = -0.006
AXIAL_HI_M = 0.020
RADIAL_LO_M = -0.012
RADIAL_HI_M = 0.0
DEFAULT_DT_S = 0.02


def norm_to_range(norm: float, lo: float, hi: float) -> float:
    return lo + max(0.0, min(1.0, float(norm))) * (hi - lo)


def range_to_norm(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))


@dataclass(frozen=True)
class CaptureHoldConfig:
    operating_preload_n: float = 11.0
    operating_axial_overload_n: float = 15.0
    preload_deadband_n: float = 0.8
    min_jaw_loaded_n: float = 1.5
    axial_admittance_gain: float = 0.00020
    axial_speed_limit_m_s: float = 0.00045
    dt_s: float = DEFAULT_DT_S


class CaptureArmActuator:
    """Encodes capture arm joint + axial/radial jaw targets into SpaceSim 8D capture actions."""

    @staticmethod
    def encode_8d(
        q_rad: Sequence[float], axial_m: float, radial_m: float
    ) -> List[float]:
        q = [float(v) for v in q_rad]
        if len(q) != 6:
            raise ValueError(f"Expected 6 capture arm joints, got {len(q)}")
        return [
            *q,
            range_to_norm(axial_m, AXIAL_LO_M, AXIAL_HI_M),
            range_to_norm(radial_m, RADIAL_LO_M, RADIAL_HI_M),
        ]

    @staticmethod
    def decode_state(state_15d: Sequence[float]) -> tuple[np.ndarray, float, float]:
        arr = np.asarray(state_15d, dtype=float)
        if arr.size < 8:
            raise ValueError(f"Expected >=8 capture state entries, got {arr.size}")
        q = arr[:6].copy()
        axial_m = norm_to_range(float(arr[6]), AXIAL_LO_M, AXIAL_HI_M)
        radial_m = norm_to_range(float(arr[7]), RADIAL_LO_M, RADIAL_HI_M)
        return q, axial_m, radial_m


class CaptureHoldRegulator:
    """Maintains zero-truth constant clamping preload on the capture arm during operating tasks."""

    def __init__(self, config: Optional[CaptureHoldConfig] = None) -> None:
        self.cfg = config or CaptureHoldConfig()
        self.hold_q: Optional[np.ndarray] = None
        self.cmd_axial_m: float = AXIAL_LO_M
        self.min_locked_axial_m: float = AXIAL_LO_M
        self.cmd_radial_m: float = RADIAL_LO_M
        self.active: bool = False
        self._q_comp: np.ndarray = np.zeros(6, dtype=float)

    def latch(self, q_rad: Sequence[float], axial_m: float, radial_m: float) -> None:
        self.hold_q = np.asarray(q_rad, dtype=float).reshape(6).copy()
        self.cmd_axial_m = float(np.clip(axial_m, AXIAL_LO_M, AXIAL_HI_M))
        self.min_locked_axial_m = self.cmd_axial_m
        self.cmd_radial_m = float(np.clip(radial_m, RADIAL_LO_M, RADIAL_HI_M))
        self._q_comp = np.zeros(6, dtype=float)
        self.active = True

    def clear(self) -> None:
        self.hold_q = None
        self.min_locked_axial_m = AXIAL_LO_M
        self._q_comp = np.zeros(6, dtype=float)
        self.active = False

    def next_hold_8d(
        self, jaw_state: Optional[CaptureJawState], fallback_state_15d: Sequence[float]
    ) -> List[float]:
        if not self.active or self.hold_q is None:
            q, ax, rad = CaptureArmActuator.decode_state(fallback_state_15d)
            self.latch(q, ax, rad)
        assert self.hold_q is not None
        if jaw_state is not None and jaw_state.latch_locked:
            # Mechanical rigidization latch carries the reaction load; freeze joint/axial commands cleanly.
            return CaptureArmActuator.encode_8d(
                self.hold_q, self.cmd_axial_m, self.cmd_radial_m
            )
        pad_f = 0.0 if jaw_state is None else float(jaw_state.pad_force_n)
        jforces = (
            tuple(float(x) for x in jaw_state.jaw_forces_n)
            if (jaw_state is not None and jaw_state.jaw_forces_n)
            else ()
        )
        jaw_total = float(sum(jforces)) if jforces else pad_f
        min_jaw = float(min(jforces)) if len(jforces) == 4 else (jaw_total / 4.0)
        all_in = bool(jaw_state is not None and jaw_state.all_in_contact)

        # Eccentric operating loads pinch 1-2 jaws + pad while unloading opposing jaws (min_jaw ~ 0 N).
        # NEVER back off axial stroke when < 4/4 jaws or any jaw is unloaded; hold or tighten smoothly.
        if (
            jaw_state is not None and not all_in
        ) or min_jaw < self.cfg.min_jaw_loaded_n:
            if jaw_total < self.cfg.operating_preload_n and pad_f < 22.0:
                v_ax = float(
                    np.clip(
                        self.cfg.axial_admittance_gain
                        * (self.cfg.operating_preload_n - jaw_total),
                        0.0,
                        self.cfg.axial_speed_limit_m_s,
                    )
                )
            elif (not all_in) and pad_f < 13.5:
                v_ax = 0.4 * self.cfg.axial_speed_limit_m_s
            else:
                v_ax = 0.0
        else:
            clamp_force = min(pad_f, jaw_total)
            err_n = self.cfg.operating_preload_n - clamp_force
            if (
                abs(err_n) <= self.cfg.preload_deadband_n
                and pad_f <= self.cfg.operating_axial_overload_n
            ):
                v_ax = 0.0
            else:
                v_ax = float(
                    np.clip(
                        self.cfg.axial_admittance_gain * err_n,
                        -self.cfg.axial_speed_limit_m_s,
                        self.cfg.axial_speed_limit_m_s,
                    )
                )
            if pad_f >= self.cfg.operating_axial_overload_n and min_jaw >= 2.2:
                v_ax = min(v_ax, 0.0)
            if min_jaw >= 2.0 and pad_f <= self.cfg.operating_preload_n + 1.2:
                self.min_locked_axial_m = max(
                    self.min_locked_axial_m, self.cmd_axial_m - 0.00015
                )

        lo_ax = max(AXIAL_LO_M, self.min_locked_axial_m)
        self.cmd_axial_m = float(
            np.clip(self.cmd_axial_m + v_ax * self.cfg.dt_s, lo_ax, AXIAL_HI_M)
        )
        q_comp = getattr(self, "_q_comp", None)
        if q_comp is None:
            q_comp = np.zeros(6, dtype=float)
            self._q_comp = q_comp
        # Zero-privileged integral jaw-slip leveling: when eccentric operating loads overpower the 15 N
        # axial jaw actuator (pad_f >= 25 N and measured axial recedes >= 1.5 mm), gently advance capture
        # joints along the live servo load deflection (q_cmd - q_meas) to counter-pitch the docking ring
        # and keep the target workpiece inside the operating arm's dexterous workspace. Freeze on unload!
        if pad_f >= 60.0 and len(fallback_state_15d) >= 8:
            q_meas, ax_meas, _ = CaptureArmActuator.decode_state(fallback_state_15d)
            ax_slip = max(0.0, self.cmd_axial_m - ax_meas)
            if ax_slip >= 0.0065:
                q_cmd_prev = self.hold_q + q_comp
                load_err = q_cmd_prev - q_meas
                # Never integrate base yaw (q[0]): off-center sockets on the panel must not induce lateral Y twist
                load_err[0] = 0.0
                if float(np.max(np.abs(load_err))) >= 0.002:
                    dq = np.clip(3.5 * load_err * self.cfg.dt_s, -0.0012, 0.0012)
                    cap_rad = min(0.080, 0.40 * (ax_slip / 0.040))
                    cand = q_comp + dq
                    max_c = float(np.max(np.abs(cand)))
                    if max_c > cap_rad:
                        cand = cand * (cap_rad / max_c)
                    q_comp = np.clip(self.hold_q + cand, -3.10, 3.10) - self.hold_q
                    self._q_comp = q_comp
        return CaptureArmActuator.encode_8d(
            self.hold_q + q_comp, self.cmd_axial_m, self.cmd_radial_m
        )

    def compose_15d_chunk(
        self,
        operating_rows_7d: Sequence[Sequence[float]],
        jaw_state: Optional[CaptureJawState],
        fallback_state_15d: Sequence[float],
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for op_row in operating_rows_7d:
            if len(op_row) != 7:
                raise ValueError(f"Expected 7D operating action row, got {len(op_row)}")
            cap8 = self.next_hold_8d(jaw_state, fallback_state_15d)
            out.append([*cap8, *(float(v) for v in op_row)])
        return out
