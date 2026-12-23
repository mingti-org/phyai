"""Request-local text projections, rotary tables and video KV for FastWAM."""

import torch
from torch import Tensor, nn

from phyai.runtime.model_runner import ModelRunner
from phyai.layers.attention.mask import AttnMask
from phyai.models.fastwam.text_fastwam import FastWAMTextEncoder
from phyai.models.fastwam.modeling_fastwam import KV, Condition, FastWAMModel
from phyai.models.fastwam.requests_fastwam import FastWAMRequest


class FastWAMRunner(ModelRunner):
    def __init__(
        self,
        model: FastWAMModel,
        encoder: nn.Module | None = None,
        text_encoder: FastWAMTextEncoder | None = None,
    ):
        self.model = model
        self.config = model.config
        self.encoder = encoder
        self.text_encoder = text_encoder
        self.device = model.video.patch_embedding.weight.device
        self.dtype = model.video.patch_embedding.weight.dtype
        self.reset()

    def setup(self) -> None:
        self.model.eval()
        if self.encoder is not None:
            self.encoder.eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()

    def reset(self) -> None:
        self.video_condition: Condition | None = None
        self.action_condition: Condition | None = None
        self.video_kv: tuple[KV, ...] | None = None

    def close(self) -> None:
        self.reset()

    def tensor(self, value: Tensor) -> Tensor:
        return value.to(device=self.device, dtype=self.dtype)

    def first_frame(self, request: FastWAMRequest) -> Tensor:
        if request.first_frame_latents is not None:
            frame = self.tensor(request.first_frame_latents)
        else:
            if self.encoder is None:
                raise ValueError("An image requires a VAE encoder checkpoint")
            frame = self.encoder(self.tensor(request.input_image))
        if frame.ndim != 5 or frame.shape[1:3] != (self.config.in_channels, 1):
            raise ValueError(
                "first_frame_latents must have shape [batch, in_channels, 1, height, width]"
            )
        if any(
            size <= 0 or size % patch
            for size, patch in zip(frame.shape[2:], self.config.patch_size, strict=True)
        ):
            raise ValueError("Latent dimensions must contain complete Wan patches")
        return frame

    def prepare(self, request: FastWAMRequest, frame: Tensor, frames: int) -> None:
        config = self.config
        batch, _, _, height, width = frame.shape
        grid = (frames, height // config.patch_size[1], width // config.patch_size[2])
        mask = request.context_mask
        if request.input_ids is not None:
            if self.text_encoder is None:
                raise ValueError("input_ids requires a text encoder checkpoint")
            ids = request.input_ids.to(self.device)
            if (
                ids.ndim != 2
                or ids.shape[0] != batch
                or ids.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("input_ids must be an integer [batch, tokens] tensor")
            if mask is None or mask.shape != ids.shape:
                raise ValueError("input_ids requires a matching context_mask")
            mask = mask.to(self.device, torch.bool)
            context = self.text_encoder(ids, mask)
            mask = None
        else:
            context = self.tensor(request.context)
        if (
            context.ndim != 3
            or context.shape[0] != batch
            or context.shape[1] == 0
            or context.shape[2] != config.text_dim
        ):
            raise ValueError("context must be [batch, tokens, text_dim]")
        if mask is not None:
            if mask.shape != context.shape[:2]:
                raise ValueError(
                    "context_mask must match the text batch and sequence length"
                )
            mask = mask.to(self.device, torch.bool)
        proprio = request.proprio
        if proprio is not None:
            proprio = self.tensor(proprio)
            if proprio.shape != (batch, config.proprio_dim):
                raise ValueError("proprio must be [batch, proprio_dim]")
        context, mask = self.model.encode_context(context, mask, proprio)
        video = self.model.video
        visibility = None
        if frames > 1:
            area = grid[1] * grid[2]
            visibility = AttnMask.from_segments(
                ((area, False), ((frames - 1) * area, True))
            )
        self.video_condition = video.prepare(grid, context, mask, visibility)
        self.action_condition = Condition(
            self.model.action_frequencies(self.config.chunk_size),
            self.model.action.encode_text(context),
            AttnMask.from_key_mask(mask) if mask is not None else None,
        )

    def prefill(self, video: Tensor) -> None:
        steps = video.new_zeros(video.shape[0])
        output = self.model.video(
            video, steps, self.video_condition, predict=False, collect_kv=True
        )
        self.video_kv = output.kv

    def video_step(self, video: Tensor, steps: Tensor) -> Tensor:
        return self.model.video(
            video, steps, self.video_condition, predict=True
        ).velocity

    def joint(
        self, video: Tensor, video_steps: Tensor, action: Tensor, action_steps: Tensor
    ) -> tuple[Tensor, Tensor]:
        output = self.model.video(
            video, video_steps, self.video_condition, predict=True, collect_kv=True
        )
        velocity = self.model(action, action_steps, self.action_condition, output.kv)
        return output.velocity, velocity

    def forward(self, action: Tensor, steps: Tensor) -> Tensor:
        if self.action_condition is None:
            raise RuntimeError("Prepare the action condition before denoising")
        return self.model(action, steps, self.action_condition, self.video_kv)
