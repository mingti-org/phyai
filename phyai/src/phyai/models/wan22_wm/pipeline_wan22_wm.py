"""End-to-end Wan2.2 world-model pipeline: VAE encode -> DiT denoise -> VAE decode."""

from __future__ import annotations

from typing import Any

import torch

from phyai.runtime.schedule import Scheduler
from phyai.models.wan22_wm.vae_wan22_wm import Wan22WMVAERunner
from phyai.models.wan22_wm.requests_wan22_wm import (
    Wan22WMRequest,
    Wan22WMStageRequest,
    Wan22WMLatentRequest,
)
from phyai.models.wan22_wm.scheduler_wan22_wm import Wan22WMScheduler


class Wan22WMPipeline(Scheduler):
    """Composes condition-frame encoding, flow-matching rollout, and frame decoding."""

    def __init__(
        self,
        scheduler: Wan22WMScheduler,
        vae: Wan22WMVAERunner | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.vae = vae

    def setup(self) -> None:
        self.scheduler.setup()
        if self.vae is not None:
            self.vae.setup()

    @staticmethod
    def _normalize_pixels(
        frames: torch.Tensor, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if frames.ndim != 5 or frames.shape[1] != 3:
            raise ValueError(
                "condition_frames must have shape [B, 3, T, H, W], "
                f"got {tuple(frames.shape)}."
            )
        if frames.dtype == torch.uint8:
            # Match diffsynth preprocess_image: float32 -> target dtype -> *(2/255) - 1.
            x = frames.to(device=device, dtype=torch.float32).to(dtype=dtype)
            return x * (2.0 / 255.0) - 1.0
        return frames.to(device=device, dtype=dtype)

    @staticmethod
    def _roundtrip_uint8(video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply diffsynth uint8 quantization and return ``(float_video, uint8_video)``.

        ``WanVideoPipeline.vae_output_to_video`` converts ``[-1, 1]`` to ``uint8``
        via ``((x + 1) * 127.5).clamp(0, 255).to(uint8)``, and ``WanBackend``
        reconstructs ``float32`` in ``[-1, 1]`` from those bytes.
        """
        u8 = ((video + 1.0) * 127.5).clamp(0.0, 255.0).to(torch.uint8)
        f32 = (u8.to(torch.float32) / 255.0) * 2.0 - 1.0
        return f32, u8

    @torch.inference_mode()
    def step(self, request: Wan22WMStageRequest) -> dict[str, Any]:
        if isinstance(request, Wan22WMLatentRequest):
            return self.scheduler.step(request)
        if not isinstance(request, Wan22WMRequest):
            raise TypeError(f"Unsupported request type: {type(request).__name__}.")
        if self.vae is None:
            raise RuntimeError(
                "Pixel-space Wan22WMRequest requires load_vae=True on Wan22WMEntry."
            )
        cond_frames = request.condition_frames.shape[2]
        if cond_frames >= request.num_frames:
            raise ValueError(
                f"condition_frames length ({cond_frames}) must be smaller than "
                f"num_frames ({request.num_frames})."
            )
        pixels = self._normalize_pixels(
            request.condition_frames, device=self.vae.device, dtype=self.vae.dtype
        )
        condition_latents = self.vae.encode(pixels)
        output = self.scheduler.step(
            Wan22WMLatentRequest(
                condition_latents=condition_latents,
                action=request.action,
                num_frames=request.num_frames,
                num_inference_steps=request.num_inference_steps,
                sigma_shift=request.sigma_shift,
                seed=request.seed,
                rand_device=request.rand_device,
                initial_latents=request.initial_latents,
            )
        )
        if request.decode_video:
            decoded = self.vae.decode(output["video_latents"])
            if request.quantize_uint8:
                video_f32, video_u8 = self._roundtrip_uint8(decoded)
                if request.output_device is not None:
                    video_f32 = video_f32.to(request.output_device)
                    video_u8 = video_u8.to(request.output_device)
                output["video"] = video_f32
                output["new_frames"] = video_f32[:, :, cond_frames:]
                output["video_uint8"] = video_u8
            else:
                video_f32 = decoded.float()
                if request.output_device is not None:
                    video_f32 = video_f32.to(request.output_device)
                output["video"] = video_f32
                output["new_frames"] = video_f32[:, :, cond_frames:]
        return output

    def offload(self) -> None:
        self.scheduler.runner.offload()
        if self.vae is not None:
            self.vae.offload()

    def onload(self) -> None:
        self.scheduler.runner.onload()
        if self.vae is not None:
            self.vae.onload()

    def close(self) -> None:
        self.scheduler.close()
        if self.vae is not None:
            self.vae.close()


__all__ = ["Wan22WMPipeline"]
