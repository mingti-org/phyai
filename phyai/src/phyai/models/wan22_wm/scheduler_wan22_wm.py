"""Shifted flow-matching denoising scheduler for the Wan2.2 world model."""

from __future__ import annotations

import torch

import phyai.parallel as P
from phyai.runtime.schedule import Scheduler
from phyai.models.wan22_wm.sampler_wan22_wm import Wan22WMEulerSampler
from phyai.models.wan22_wm.requests_wan22_wm import Wan22WMLatentRequest
from phyai.models.wan22_wm.model_runner_wan22_wm import StepForward, Wan22WMRunner


class Wan22WMScheduler(Scheduler):
    """Drives noise initialization, Euler denoising, and clean-prefix clamping."""

    def __init__(self, runner: Wan22WMRunner) -> None:
        self.runner = runner
        self.config = runner.config
        self.ready = False
        self.noise_groups: tuple[str, ...] = ()
        if P.registered_meshes():
            mesh = P.default_mesh()
            seen: set[tuple[int, ...]] = set()
            groups = []
            for name in ("attention_tp", "dense_tp"):
                if name not in mesh.group_names or mesh.group_size(name) == 1:
                    continue
                members = mesh.group_members(name)
                if members not in seen:
                    seen.add(members)
                    groups.append(name)
            self.noise_groups = tuple(groups)
        self.sampler = Wan22WMEulerSampler(
            self.config.num_train_timesteps, self.config.infer_shift
        )

    def setup(self) -> None:
        self.runner.setup()
        self.ready = True

    def latent_shape(
        self, condition_latents: torch.Tensor, num_frames: int
    ) -> tuple[int, int, int, int, int]:
        if condition_latents.ndim != 5 or condition_latents.shape[2] < 1:
            raise ValueError("condition_latents must have shape [B, C, T>=1, H, W].")
        if condition_latents.shape[1] != self.config.in_dim:
            raise ValueError(
                f"expected {self.config.in_dim} latent channels, "
                f"got {condition_latents.shape[1]}"
            )
        factor = self.config.vae_temporal_downsample_factor
        if num_frames <= 0 or (num_frames - 1) % factor != 0:
            raise ValueError(
                f"num_frames must be positive and equal to {factor}n + 1, "
                f"got {num_frames}."
            )
        total_latent_frames = (num_frames - 1) // factor + 1
        if condition_latents.shape[2] > total_latent_frames:
            raise ValueError(
                "condition_latents has more temporal frames than num_frames allows."
            )
        return (
            condition_latents.shape[0],
            condition_latents.shape[1],
            total_latent_frames,
            condition_latents.shape[3],
            condition_latents.shape[4],
        )

    def noise(
        self,
        shape: tuple[int, ...],
        *,
        seed: int | None,
        rand_device: str | torch.device,
        dtype: torch.dtype,
        initial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if initial is None:
            generator = (
                None
                if seed is None
                else torch.Generator(device=rand_device).manual_seed(int(seed))
            )
            value = torch.randn(
                shape,
                device=rand_device,
                dtype=torch.float32,
                generator=generator,
            )
        else:
            if tuple(initial.shape) != shape:
                raise ValueError(
                    f"initial_latents must have shape {shape}, "
                    f"got {tuple(initial.shape)}."
                )
            value = initial
        value = value.to(device=self.runner.device, dtype=dtype, non_blocking=True)
        for group in self.noise_groups:
            value = P.broadcast(value, group=group, src=0)
        return value

    def rollout(
        self,
        initial_latents: torch.Tensor,
        condition_latents: torch.Tensor,
        timesteps: torch.Tensor,
        deltas: torch.Tensor,
        forward: StepForward,
    ) -> torch.Tensor:
        cond_t = condition_latents.shape[2]
        latents = initial_latents.clone()
        latents[:, :, :cond_t].copy_(condition_latents)
        for idx in range(timesteps.shape[0]):
            velocity = forward(latents, timesteps[idx : idx + 1])
            latents = self.sampler.step(velocity, deltas[idx], latents)
            latents[:, :, :cond_t].copy_(condition_latents)
        return latents

    @torch.no_grad()
    def step(self, request: Wan22WMLatentRequest) -> dict[str, object]:
        if not self.ready:
            raise RuntimeError("Call Wan22WMScheduler.setup() before inference.")
        if not isinstance(request, Wan22WMLatentRequest):
            raise TypeError(
                f"Expected Wan22WMLatentRequest, got {type(request).__name__}."
            )
        dtype = self.runner.params_dtype
        device = self.runner.device
        condition = request.condition_latents.to(device=device, dtype=dtype)
        shape = self.latent_shape(condition, request.num_frames)
        if request.action.ndim != 3 or request.action.shape[0] != shape[0]:
            raise ValueError(
                "action must have shape [B, T_act, action_dim] "
                "matching condition batch."
            )

        latents = self.noise(
            shape,
            seed=request.seed,
            rand_device=request.rand_device,
            dtype=dtype,
            initial=request.initial_latents,
        )
        schedule = self.sampler.schedule(
            request.num_inference_steps,
            device=device,
            dtype=dtype,
            shift=request.sigma_shift,
        )
        self.runner.reset()
        try:
            denoised = self.runner.execute_rollout(
                self.rollout,
                latents,
                condition,
                request.action,
                schedule.timesteps,
                schedule.deltas,
            )
        finally:
            self.runner.reset()

        return {
            "video_latents": denoised,
            "num_inference_steps": request.num_inference_steps,
        }

    def close(self) -> None:
        self.runner.close()
        self.ready = False


__all__ = ["Wan22WMScheduler"]
