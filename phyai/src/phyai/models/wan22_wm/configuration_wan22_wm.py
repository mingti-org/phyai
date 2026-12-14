"""Architecture configuration for the action-conditioned Wan2.2 world model.

The checkpoint is a Wan2.2 TI2V-5B DiT fine-tuned as an action-conditioned world
model (RLinf's ``RLinf-Wan-LIBERO-*`` releases). It differs from a stock Wan DiT
in three ways, all visible in its state dict:

* there is no ``text_embedding`` and no ``img_emb``: cross-attention is
  conditioned purely on the action sequence through ``action_mlp1``;
* ``action_mlp2`` produces a per-latent-frame embedding that is added to the
  timestep embedding, so modulation is per token rather than per sample;
* the first ``condition_latent_frames`` latent frames carry timestep zero, which
  is how the clean condition window is held fixed while the rest denoises.
"""

from __future__ import annotations

from typing import Mapping, ClassVar
from dataclasses import dataclass

from phyai.models.configuration import PretrainedConfig
from phyai.models.cosmos3.configuration_cosmos3 import Cosmos3WanVAEConfig

# Release normalization constants from diffsynth's ``WanVideoVAE38`` (48 channels).
# Standalone ``Wan2.2_VAE.pth`` checkpoints carry no sidecar ``config.json``, so
# these defaults are load-bearing whenever ``from_dict`` does not supply them.
WAN22_VAE_LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)

WAN22_VAE_LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


@dataclass(frozen=True)
class Wan22WMVAEConfig(Cosmos3WanVAEConfig):
    """Wan2.2 48-channel video VAE config with release normalization defaults."""

    latents_mean: tuple[float, ...] | None = WAN22_VAE_LATENTS_MEAN
    latents_std: tuple[float, ...] | None = WAN22_VAE_LATENTS_STD


@dataclass(frozen=True)
class Wan22WMConfig(PretrainedConfig):
    """Wan2.2 TI2V-5B world-model DiT.

    Defaults match ``RLinf/RLinf-Wan-LIBERO-Spatial/model-00001.safetensors``
    (829 BF16 tensors, 10.05 GB).
    """

    hidden_dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    eps: float = 1e-6
    num_heads: int = 24
    attn_head_dim: int = 128
    num_layers: int = 30
    in_dim: int = 48
    out_dim: int = 48
    patch_size: tuple[int, int, int] = (1, 2, 2)
    qk_norm: bool = True
    cross_attn_norm: bool = True
    max_position_embeddings: int = 1024

    # Action conditioning. ``action_dim`` is the raw per-frame action width;
    # ``action_group`` frames are packed into one modulation token, which is why
    # ``action_mlp2`` takes ``action_dim * action_group`` inputs.
    action_dim: int = 7
    action_group: int = 4
    action_mlp2_ratio: int = 4

    # Latent frames held clean at timestep zero (5 pixel condition frames
    # through a 4x temporal VAE give 2 latent frames).
    condition_latent_frames: int = 2

    # Sampling & VAE geometry defaults matching ``wan_libero_spatial.yaml``.
    num_train_timesteps: int = 1000
    infer_shift: float = 5.0
    vae_temporal_downsample_factor: int = 4
    vae_spatial_downsample_factor: int = 16

    nested_sources: ClassVar[Mapping[str, str | tuple[str, ...]]] = {
        "hidden_dim": "dim",
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "patch_size", tuple(self.patch_size))
        for name in (
            "hidden_dim",
            "ffn_dim",
            "freq_dim",
            "num_heads",
            "attn_head_dim",
            "num_layers",
            "in_dim",
            "out_dim",
            "action_dim",
            "action_group",
            "action_mlp2_ratio",
            "max_position_embeddings",
            "num_train_timesteps",
            "vae_temporal_downsample_factor",
            "vae_spatial_downsample_factor",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.infer_shift <= 0:
            raise ValueError("infer_shift must be positive")
        if len(self.patch_size) != 3 or any(p <= 0 for p in self.patch_size):
            raise ValueError("patch_size must contain three positive dimensions")
        if self.attn_head_dim < 6 or self.attn_head_dim % 2 or self.freq_dim % 2:
            raise ValueError(
                "attn_head_dim and freq_dim must be even and attn_head_dim >= 6"
            )
        if self.num_heads * self.attn_head_dim != self.hidden_dim:
            raise ValueError(
                "num_heads * attn_head_dim must equal hidden_dim; the checkpoint "
                "projects attention back into the model width"
            )
        if self.in_dim != self.out_dim:
            raise ValueError(
                "the world model conditions by replacing clean latent frames, not by "
                "concatenating mask channels, so in_dim must equal out_dim"
            )
        if self.condition_latent_frames < 0:
            raise ValueError("condition_latent_frames must not be negative")
        if self.eps <= 0:
            raise ValueError("eps must be positive")

    @property
    def attn_hidden_dim(self) -> int:
        return self.num_heads * self.attn_head_dim

    @property
    def rope_axes(self) -> tuple[int, int, int]:
        """Per-axis RoPE widths, matching Wan's ``precompute_freqs_cis_3d``."""
        spatial = 2 * (self.attn_head_dim // 6)
        return (self.attn_head_dim - 2 * spatial, spatial, spatial)

    def validate_tp_size(self, tp_size: int) -> None:
        if tp_size <= 0 or self.num_heads % tp_size or self.ffn_dim % tp_size:
            raise ValueError("TP size must divide the number of heads and FFN width")


__all__ = [
    "WAN22_VAE_LATENTS_MEAN",
    "WAN22_VAE_LATENTS_STD",
    "Wan22WMConfig",
    "Wan22WMVAEConfig",
]
