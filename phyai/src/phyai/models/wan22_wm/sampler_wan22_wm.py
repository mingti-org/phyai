"""Shifted flow-matching schedule for the Wan2.2 world model.

Matches ``diffsynth.schedulers.flow_match.FlowMatchScheduler`` as the RLinf
pipeline configures it: ``shift=5``, ``sigma_min=0.0``, ``extra_one_step=True``,
and an Euler update ``sample + velocity * (sigma_next - sigma)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Wan22WMFlowSchedule:
    """Timesteps fed to the denoiser and the Euler deltas between them."""

    timesteps: torch.Tensor
    deltas: torch.Tensor

    def __len__(self) -> int:
        return int(self.timesteps.shape[0])


class Wan22WMEulerSampler:
    """Continuous shifted flow matching with Euler updates."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0) -> None:
        if num_train_timesteps <= 0:
            raise ValueError("num_train_timesteps must be positive")
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError("shift must be finite and positive")
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift

    def schedule(
        self,
        num_inference_steps: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        shift: float | None = None,
    ) -> Wan22WMFlowSchedule:
        if isinstance(num_inference_steps, bool) or not isinstance(
            num_inference_steps, int
        ):
            raise ValueError("num_inference_steps must be an integer")
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        shift = self.shift if shift is None else shift
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError("shift must be finite and positive")
        # The reference builds num_inference_steps + 1 points and drops the last
        # for its sigma list; the dropped point is sigma 0, which is also the
        # final Euler target, so keeping it here gives the same deltas.
        uniform = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32
        )
        sigma = shift * uniform / (1.0 + (shift - 1.0) * uniform)
        return Wan22WMFlowSchedule(
            timesteps=(sigma[:-1] * float(self.num_train_timesteps)).to(dtype),
            deltas=(sigma[1:] - sigma[:-1]).to(dtype),
        )

    @staticmethod
    def step(
        velocity: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor
    ) -> torch.Tensor:
        delta = delta.to(device=sample.device, dtype=sample.dtype)
        if delta.ndim > 0:
            delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + velocity * delta


__all__ = ["Wan22WMEulerSampler", "Wan22WMFlowSchedule"]
