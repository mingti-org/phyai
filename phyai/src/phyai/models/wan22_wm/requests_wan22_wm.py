"""Request types for the action-conditioned Wan2.2 world model."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Wan22WMLatentRequest:
    """Denoising request at the VAE-encoded latent boundary.

    ``condition_latents`` has shape ``[B, C, T_cond_lat, H_lat, W_lat]`` (for
    the 5-frame LIBERO setup, ``T_cond_lat == 2``). ``action`` has shape
    ``[B, T_act, action_dim]`` (``T_act == num_frames``).
    """

    condition_latents: torch.Tensor
    action: torch.Tensor
    num_frames: int = 13
    num_inference_steps: int = 5
    sigma_shift: float | None = None
    seed: int | None = 0
    rand_device: str | torch.device = "cpu"
    initial_latents: torch.Tensor | None = None


@dataclass
class Wan22WMRequest:
    """End-to-end world-model request from pixel condition frames and actions.

    ``condition_frames`` has shape ``[B, 3, T_cond, H, W]`` (either floating
    point in ``[-1, 1]`` or ``uint8`` in ``[0, 255]``). ``action`` has shape
    ``[B, num_frames, action_dim]``.
    """

    condition_frames: torch.Tensor
    action: torch.Tensor
    num_frames: int = 13
    num_inference_steps: int = 5
    sigma_shift: float | None = None
    seed: int | None = 0
    rand_device: str | torch.device = "cpu"
    initial_latents: torch.Tensor | None = None
    decode_video: bool = True
    quantize_uint8: bool = False
    output_device: str | torch.device | None = None


Wan22WMStageRequest = Wan22WMLatentRequest | Wan22WMRequest

__all__ = [
    "Wan22WMLatentRequest",
    "Wan22WMRequest",
    "Wan22WMStageRequest",
]
