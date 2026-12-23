"""Flow-SDE action sampling for Cosmos3 policy rollouts."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest
from phyai.models.cosmos3.sampler_flow_cosmos3 import (
    flow_sde_transition,
    flow_timesteps,
)
from phyai.models.cosmos3.scheduler_cosmos3_policy import Cosmos3PolicyScheduler


class Cosmos3RLScheduler(Cosmos3PolicyScheduler):
    """Sample joint video and action endpoints on the policy runner.

    The actor, rewards, NFT loss, backward pass, and optimizer remain in the
    training framework. Existing deterministic policy requests keep using UniPC.
    """

    def validate_request(self, request: Cosmos3ActionRequest) -> None:
        if not self._ready:
            raise RuntimeError("Call setup() before running RL requests")
        if (
            not math.isfinite(self.transformer.timestep_scale)
            or self.transformer.timestep_scale <= 0
        ):
            raise ValueError("Expected a finite positive Cosmos3 timestep scale")
        if request.mode != "policy":
            raise ValueError("Cosmos3 RL requests require mode='policy'")
        if self.cfg_size != 1:
            raise ValueError("Cosmos3 RL requests require cfg parallel size 1")
        if request.guidance_scale != 1.0:
            raise ValueError("Cosmos3 RL requests require guidance_scale=1.0")
        if not self.transformer.action_gen:
            raise ValueError("Cosmos3 RL requests require action-enabled weights")
        if request.action_dim != self.transformer.action_dim:
            raise ValueError("Request action_dim must match the transformer action_dim")
        if (
            not 0 < request.raw_action_dim <= request.action_dim
            or request.action_chunk < 1
        ):
            raise ValueError(
                "Provide a positive chunk and 0 < raw_action_dim <= action_dim"
            )
        if len(request.video_shape) != 3 or min(request.video_shape) < 1:
            raise ValueError("video_shape must contain positive (T,H,W) dimensions")
        if request.text_ids.ndim != 2 or request.text_ids.shape[0] < 1:
            raise ValueError("text_ids must have nonempty shape [B,L]")
        if request.text_ids.shape != request.text_mask.shape:
            raise ValueError("text_ids and text_mask shapes must match")
        if not 0 <= request.domain_id < self.transformer.config.num_embodiment_domains:
            raise ValueError("domain_id is outside the transformer embodiment domains")

    def video_condition(
        self, request: Cosmos3ActionRequest, fallback: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clean = request.cond_frame_indexes
        clean = (0,) if clean is None else clean
        if any(index < 0 or index >= request.video_shape[0] for index in clean):
            raise ValueError("Conditioned frame indexes must lie inside the video grid")
        condition = request.cond_video_latents
        if condition is None and request.cond_video_pixels is not None:
            if self.vae_runner is None:
                raise ValueError("Pixel conditioning requires a configured VAE")
            condition = self.vae_runner.encode(request.cond_video_pixels)
        condition = fallback if condition is None else condition.to(self.device).float()
        if condition.shape != fallback.shape:
            raise ValueError("Conditioned video latents must match [B,C,T,H,W]")
        mask = torch.ones(
            fallback.shape[0],
            request.video_shape[0],
            dtype=torch.bool,
            device=self.device,
        )
        mask[:, list(clean)] = False
        return condition, mask

    def velocity(
        self,
        request: Cosmos3ActionRequest,
        video: torch.Tensor,
        action: torch.Tensor,
        timesteps: torch.Tensor,
        video_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = video.shape[0]
        domain = torch.full(
            (batch,), request.domain_id, dtype=torch.long, device=self.device
        )
        action_mask = torch.ones(
            batch, request.action_chunk, dtype=torch.bool, device=self.device
        )
        video_velocity, action_velocity = self.runner.forward(
            "cond",
            video.to(self.dtype),
            (timesteps * (1.0 / self.transformer.timestep_scale)).to(self.dtype),
            text_ids=request.text_ids.to(self.device),
            text_mask=request.text_mask.to(self.device),
            video_shape=request.video_shape,
            fps=request.fps,
            noisy_frame_mask=video_mask,
            action_latents=action.to(self.dtype),
            action_domain_id=domain,
            action_noisy_mask=action_mask,
        )
        return video_velocity.float(), action_velocity.float()

    @torch.no_grad()
    def sample_train_actions(
        self, request: Cosmos3ActionRequest, noise_level: float
    ) -> dict[str, torch.Tensor]:
        """Return raw actions and clean endpoints/noise for DiffusionNFT replay."""
        self.validate_request(request)
        if not math.isfinite(noise_level) or noise_level <= 0:
            raise ValueError("Stochastic rollouts require finite noise_level > 0")
        times = flow_timesteps(
            request.num_inference_steps, self._flow_shift, torch.device("cpu")
        )
        batch = request.text_ids.shape[0]
        video_shape = (batch, self.latent_channel, *request.video_shape)
        action_shape = (batch, request.action_chunk, request.action_dim)
        rng = np.random.RandomState(request.seed)

        def noise(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.from_numpy(rng.standard_normal(shape).astype("float32")).to(
                self.device
            )

        video, action = noise(video_shape), noise(action_shape)
        condition, mask = self.video_condition(request, video)
        video_mask = mask[:, None, :, None, None]
        video = torch.where(video_mask, video, condition)
        action = F.pad(
            action[..., : request.raw_action_dim],
            (0, request.action_dim - request.raw_action_dim),
        )
        self.runner.reset()
        for index in range(request.num_inference_steps):
            t = times[index]
            video_velocity, action_velocity = self.velocity(
                request, video, action, t.to(self.device).expand(batch), mask
            )
            vm, vs = flow_sde_transition(
                video,
                video_velocity,
                t,
                times[index + 1],
                noise_level,
            )
            am, ast = flow_sde_transition(
                action,
                action_velocity,
                t,
                times[index + 1],
                noise_level,
            )
            video = torch.where(video_mask, vm + vs * noise(video_shape), condition)
            action = am + ast * noise(action_shape)
            action = F.pad(
                action[..., : request.raw_action_dim],
                (0, request.action_dim - request.raw_action_dim),
            )
        raw_action = action[..., : request.raw_action_dim]
        return {"action": raw_action, "video": video}
