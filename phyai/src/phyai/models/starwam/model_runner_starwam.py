"""Request-local text projections, rotary tables and video KV for StarWAM."""

import torch
from torch import Tensor, nn

from phyai.runtime.model_runner import ModelRunner
from phyai.layers.attention.mask import AttnMask
from phyai.models.starwam.vae_starwam import CosmosFrameEncoder
from phyai.models.starwam.text_starwam import StarWAMTextEncoder
from phyai.models.starwam.modeling_starwam import (
    KV,
    Condition,
    SharedDiT,
    FeatureWAM,
    StarWAMModel,
)
from phyai.models.starwam.requests_starwam import StarWAMRequest


class StarWAMRunner(ModelRunner):
    def __init__(
        self,
        model: StarWAMModel | SharedDiT,
        encoder: nn.Module | None = None,
        text_encoder: StarWAMTextEncoder | None = None,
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
        self.state: Tensor | None = None
        self.feature_inputs: tuple[Tensor, Tensor | None] | None = None

    def close(self) -> None:
        self.reset()

    def tensor(self, value: Tensor) -> Tensor:
        return value.to(device=self.device, dtype=self.dtype)

    def first_frame(self, request: StarWAMRequest) -> Tensor:
        if request.first_frame_latents is not None:
            frame = self.tensor(request.first_frame_latents)
        else:
            if self.encoder is None:
                raise ValueError("An image requires a VAE encoder checkpoint")
            image = self.tensor(request.input_image)
            frame = (
                self.encoder(image, seed=request.seed)
                if isinstance(self.encoder, CosmosFrameEncoder)
                else self.encoder(image)
            )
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

    def prepare(self, request: StarWAMRequest, frame: Tensor, frames: int) -> None:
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
        if proprio is None:
            if config.proprio_dim is not None:
                raise ValueError("StarWAM requires proprio when proprio_dim is enabled")
        else:
            proprio = self.tensor(proprio)
            if isinstance(self.model, SharedDiT):
                if (
                    proprio.ndim not in (2, 3)
                    or proprio.shape[0] != batch
                    or proprio.shape[-1] < config.proprio_dim
                    or not proprio.numel()
                ):
                    raise ValueError("Expected Shared-DiT state [B,D] or [B,T,D]")
            elif proprio.shape != (batch, config.proprio_dim):
                raise ValueError("proprio must be [batch, proprio_dim]")
        if isinstance(self.model, SharedDiT):
            self.video_condition, self.state = self.model.prepare(
                grid, context, mask, proprio
            )
            return
        context, mask = self.model.encode_context(context, mask, proprio)
        video = self.model.video
        visibility = None
        if frames > 1 and not isinstance(self.model, FeatureWAM):
            area = grid[1] * grid[2]
            visibility = AttnMask.from_segments(
                ((area, False), ((frames - 1) * area, True))
            )
        self.video_condition = video.prepare(grid, context, mask, visibility)
        if isinstance(self.model, FeatureWAM):
            self.feature_inputs = (context, mask)
        else:
            self.prepare_action(context, mask)

    def prepare_action(self, context: Tensor, mask: Tensor | None) -> None:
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

    def video_step(
        self,
        video: Tensor,
        steps: Tensor,
        *,
        predict: bool = True,
        capture_features: bool = False,
    ) -> Tensor | None:
        layer = (
            self.config.feature_condition_layer % self.config.num_layers
            if capture_features
            else None
        )
        output = self.model.video(
            video, steps, self.video_condition, predict=predict, feature_layer=layer
        )
        if capture_features:
            self.prepare_action(
                *self.model.feature_context(
                    output.features, steps, *self.feature_inputs
                )
            )
        return output.velocity

    def joint(
        self, video: Tensor, video_steps: Tensor, action: Tensor, action_steps: Tensor
    ) -> tuple[Tensor, Tensor]:
        if isinstance(self.model, SharedDiT):
            return self.model(
                video,
                video_steps,
                action,
                action_steps,
                self.video_condition,
                self.state,
            )
        output = self.model.video(
            video, video_steps, self.video_condition, predict=True, collect_kv=True
        )
        velocity = self.model(action, action_steps, self.action_condition, output.kv)
        return output.velocity, velocity

    def forward(self, action: Tensor, steps: Tensor) -> Tensor:
        if self.action_condition is None:
            raise RuntimeError("Prepare the action condition before denoising")
        return self.model(action, steps, self.action_condition, self.video_kv)
