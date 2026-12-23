"""StarWAM configuration for two-camera LIBERO by default."""

from math import isfinite
from typing import Literal
from dataclasses import dataclass

from phyai.models.configuration import PretrainedConfig


@dataclass(frozen=True)
class StarWAMConfig(PretrainedConfig):
    hidden_dim: int = 3072
    ffn_dim: int = 14336
    num_heads: int = 24
    attn_head_dim: int = 128
    num_layers: int = 30
    in_channels: int = 48
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    text_dim: int = 4096
    eps: float = 1e-6
    action_hidden_dim: int = 1024
    action_ffn_dim: int = 4096
    action_dim: int = 7
    proprio_dim: int | None = 8
    chunk_size: int = 32
    video_shift: float = 5.0
    action_shift: float = 5.0
    num_train_timesteps: int = 1000
    framework: Literal["mot", "shared_dit", "feature_conditioned"] = "mot"
    action_video_conditioning: Literal["first_frame", "full_video"] = "first_frame"
    num_frame_per_block: int = 2
    num_action_per_block: int = 32
    num_state_per_block: int = 1
    feature_condition_input: Literal["observation", "generated_video"] = "observation"
    feature_condition_layer: int = -1
    feature_condition_num_tokens: int | None = 32
    feature_condition_include_text: bool = True
    feature_condition_include_timestep: bool = False
    feature_condition_inference_video_steps: int = 8

    @classmethod
    def from_dict(cls, data: dict) -> "StarWAMConfig":
        backbone = data.get("backbone", {})
        backbone_type = backbone.get("type") if isinstance(backbone, dict) else backbone
        if backbone_type == "cosmos_predict2" and cls is StarWAMConfig:
            return CosmosStarWAMConfig.from_dict(data)
        if backbone_type not in {None, "wan22_5b", "cosmos_predict2"}:
            raise ValueError(f"Unsupported StarWAM backbone: {backbone_type}")
        if isinstance(data.get("framework"), dict):
            recipe = data["framework"]
            data = {**data, **recipe, "framework": recipe["type"]}
            if "action_expert_hidden_dim" in recipe:
                data["action_hidden_dim"] = recipe["action_expert_hidden_dim"]
                data["action_ffn_dim"] = 4 * data["action_hidden_dim"]
            if recipe.get("max_state_dim") and recipe["type"] == "shared_dit":
                data["proprio_dim"] = recipe["max_state_dim"]
        return super().from_dict(data)

    nested_sources = {
        "video_shift": "video_scheduler.infer_shift",
        "action_shift": "action_scheduler.infer_shift",
        "num_train_timesteps": "action_scheduler.num_train_timesteps",
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "patch_size", tuple(self.patch_size))
        if len(self.patch_size) != 3 or self.patch_size[0] != 1:
            raise ValueError("Wan requires one latent frame per temporal patch")
        if (
            min(
                self.hidden_dim,
                self.ffn_dim,
                self.num_heads,
                self.num_layers,
                self.in_channels,
                *self.patch_size,
                self.freq_dim,
                self.text_dim,
                self.action_hidden_dim,
                self.action_ffn_dim,
                self.action_dim,
                self.chunk_size,
                self.num_train_timesteps,
            )
            <= 0
        ):
            raise ValueError("WAM dimensions and schedule length must be positive")
        if self.proprio_dim is not None and self.proprio_dim <= 0:
            raise ValueError("proprio_dim must be positive or None")
        if (
            self.freq_dim % 2
            or self.attn_head_dim < 6
            or self.attn_head_dim % 2
            or (self.attn_head_dim // 3) % 2
        ):
            raise ValueError(
                "Time and all three Wan rotary bands need positive even widths"
            )
        if not all(
            isfinite(value) and value > 0
            for value in (self.eps, self.video_shift, self.action_shift)
        ):
            raise ValueError(
                "Normalization epsilon and flow shifts must be positive and finite"
            )
        if self.framework not in {"mot", "shared_dit", "feature_conditioned"}:
            raise ValueError(f"Unknown StarWAM framework: {self.framework}")
        if self.action_video_conditioning not in {"first_frame", "full_video"}:
            raise ValueError("Expected first_frame or full_video action conditioning")
        if self.framework == "shared_dit":
            if (
                self.proprio_dim is None
                or min(
                    self.num_frame_per_block,
                    self.num_action_per_block,
                    self.num_state_per_block,
                )
                <= 0
            ):
                raise ValueError(
                    "Shared-DiT requires proprioception and positive block sizes"
                )
            if self.chunk_size % self.num_action_per_block:
                raise ValueError(
                    "Shared-DiT action chunks must contain complete blocks"
                )
        if self.framework == "feature_conditioned":
            if self.feature_condition_input not in {"observation", "generated_video"}:
                raise ValueError("Unsupported feature source for inference")
            if not -self.num_layers <= self.feature_condition_layer < self.num_layers:
                raise ValueError("Feature layer is outside the video transformer")
            if self.feature_condition_inference_video_steps <= 0:
                raise ValueError("Feature generation requires positive video steps")


@dataclass(frozen=True)
class CosmosStarWAMConfig(StarWAMConfig):
    """StarWAM's Cosmos-Predict2 Video2World DiT with a Wan VAE and T5."""

    backbone: str = "cosmos_predict2"
    hidden_dim: int = 2048
    ffn_dim: int = 8192
    num_heads: int = 16
    num_layers: int = 28
    in_channels: int = 16
    freq_dim: int = 2048
    text_dim: int = 1024
    action_hidden_dim: int = 2048
    action_ffn_dim: int = 8192
    adaln_lora_dim: int = 256
    max_size: tuple[int, int, int] = (128, 240, 240)
    rope_scale: tuple[float, float, float] = (2.0, 1.0, 1.0)
    concat_padding_mask: bool = True
    extra_pos_embed_type: str | None = "learnable"

    @classmethod
    def from_dict(cls, data: dict) -> "CosmosStarWAMConfig":
        data = {**data, "backbone": "cosmos_predict2"}
        if "transformer" in data:
            transformer = data["transformer"]
            heads = transformer["num_attention_heads"]
            head_dim = transformer["attention_head_dim"]
            width = heads * head_dim
            data.update(
                hidden_dim=width,
                freq_dim=width,
                num_heads=heads,
                attn_head_dim=head_dim,
                num_layers=transformer["num_layers"],
                text_dim=transformer["text_embed_dim"],
                in_channels=transformer["out_channels"],
                ffn_dim=int(width * transformer.get("mlp_ratio", 4)),
            )
            for name in (
                "patch_size",
                "adaln_lora_dim",
                "max_size",
                "rope_scale",
                "concat_padding_mask",
                "extra_pos_embed_type",
            ):
                if name in transformer:
                    data[name] = transformer[name]
            if transformer.get("use_crossattn_projection") or transformer.get(
                "img_context_dim_in"
            ):
                raise ValueError(
                    "Only text-conditioned Cosmos-Predict2 Video2World is supported"
                )
        return super().from_dict(data)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "max_size", tuple(self.max_size))
        object.__setattr__(self, "rope_scale", tuple(self.rope_scale))
        if (
            self.hidden_dim != self.num_heads * self.attn_head_dim
            or self.freq_dim != self.hidden_dim
        ):
            raise ValueError("Cosmos attention and time widths must equal hidden_dim")
        if self.framework == "feature_conditioned" or self.extra_pos_embed_type not in {
            None,
            "learnable",
        }:
            raise ValueError("Unsupported Cosmos framework or positional embedding")
        if (
            self.attn_head_dim < 12
            or self.adaln_lora_dim <= 0
            or len(self.max_size) != 3
            or len(self.rope_scale) != 3
            or min(*self.max_size, *self.rope_scale) <= 0
        ):
            raise ValueError("Invalid Cosmos dimensions or rotary scales")
