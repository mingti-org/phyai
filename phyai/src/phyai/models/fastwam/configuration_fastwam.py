"""FastWAM configuration for two-camera LIBERO by default."""

from math import isfinite
from typing import Literal
from dataclasses import dataclass

from phyai.models.configuration import PretrainedConfig


@dataclass(frozen=True)
class FastWAMConfig(PretrainedConfig):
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
    num_train_timesteps: int = 1000
    mode: Literal["first_frame", "joint", "idm", "optional_idm"] = "first_frame"
    action_shift: float = 1.0

    @classmethod
    def from_dict(cls, data: dict) -> "FastWAMConfig":
        target = data.get("_target_", "").rsplit(".", 1)[-1]
        if target.startswith("create_fastwam_") and "mode" not in data:
            data = {**data, "mode": target.removeprefix("create_fastwam_")}
        return super().from_dict(data)

    nested_sources = {
        **{
            name: f"video_dit_config.{name}"
            for name in (
                "hidden_dim",
                "ffn_dim",
                "num_heads",
                "attn_head_dim",
                "num_layers",
                "patch_size",
                "freq_dim",
                "text_dim",
                "eps",
            )
        },
        "in_channels": "video_dit_config.in_dim",
        "action_hidden_dim": "action_dit_config.hidden_dim",
        "action_ffn_dim": "action_dit_config.ffn_dim",
        "action_dim": "action_dit_config.action_dim",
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
        if self.mode not in {"first_frame", "joint", "idm", "optional_idm"}:
            raise ValueError(f"Unknown FastWAM mode: {self.mode}")
