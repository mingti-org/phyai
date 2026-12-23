"""Flow schedule and Gaussian transitions for stochastic Cosmos3 rollouts."""

from __future__ import annotations

import math

import torch


def flow_timesteps(num_steps: int, shift: float, device: torch.device) -> torch.Tensor:
    """Return shifted, descending flow times including both endpoints."""
    if num_steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Flow sampling requires num_steps >= 1 and finite shift > 0")
    base = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64, device="cpu")
    return (shift * base / (1.0 + (shift - 1.0) * base)).to(
        device=device, dtype=torch.float32
    )


def flow_sde_transition(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    next_timestep: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Gaussian mean and standard deviation, with finite t=1 variance.

    Times must broadcast to sample, lie in [0, 1], and strictly decrease.
    Velocity uses dx/dt in the direction from the clean sample to Gaussian noise.
    """
    if not math.isfinite(noise_level) or noise_level <= 0:
        raise ValueError("Stochastic rollouts require finite noise_level > 0")
    if sample.shape != velocity.shape:
        raise ValueError("Sample and velocity shapes must match")
    if not bool(
        (
            torch.isfinite(timestep)
            & torch.isfinite(next_timestep)
            & (timestep <= 1)
            & (next_timestep >= 0)
            & (timestep > next_timestep)
        ).all()
    ):
        raise ValueError("Flow times must satisfy 0 <= next_timestep < timestep <= 1")
    delta = timestep - next_timestep
    safe_time = torch.where(timestep >= 1, next_timestep, timestep).clamp(
        max=1.0 - 1e-4
    )
    sigma = noise_level * torch.sqrt(timestep / (1.0 - safe_time))
    std = torch.sqrt(delta) * sigma
    clean = sample - timestep * velocity
    noise = sample + (1.0 - timestep) * velocity
    mean = (1.0 - next_timestep) * clean + (
        next_timestep - sigma.square() * delta / (2.0 * timestep)
    ) * noise
    return mean, std


__all__ = ["flow_timesteps", "flow_sde_transition"]
