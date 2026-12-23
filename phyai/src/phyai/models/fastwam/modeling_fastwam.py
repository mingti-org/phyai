"""Native Wan2.2 video and action experts for FastWAM."""

from math import prod
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from phyai.layers import SiLU, RMSNorm, LayerNorm, QKRMSNormRotary, LayerNormModulation
from phyai.layers.mlp import DenseMLP
from phyai.layers.conv import Conv3d
from phyai.layers.linear import (
    ReplicatedLinear,
    QKVParallelLinear,
    MergedColumnParallelLinear,
)
from phyai.parallel.state import default_mesh
from phyai.weights.shards import replicated
from phyai.layers.attention.mask import AttnMask
from phyai.layers.attention.nocache import Attention
from phyai.layers.axial_rotary_embedding import AxialRotaryEmbedding
from phyai.models.fastwam.configuration_fastwam import FastWAMConfig

type KV = tuple[Tensor, Tensor]
type Frequencies = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class Condition:
    frequencies: Frequencies
    text_kv: tuple[KV, ...]
    text_mask: AttnMask | None
    self_mask: AttnMask | None = None


class Projection(ReplicatedLinear):
    """Tensor-only interface for the biased projections in Wan embedding stacks."""

    def forward(self, inputs: Tensor) -> Tensor:
        return super().forward(inputs)[0]


def embedding(in_dim, width, activation, prefix, *, dtype, device):
    return nn.Sequential(
        Projection(
            in_dim, width, params_dtype=dtype, device=device, prefix=f"{prefix}.0"
        ),
        activation,
        Projection(
            width, width, params_dtype=dtype, device=device, prefix=f"{prefix}.2"
        ),
    )


def modulation_parameter(count, width, prefix, *, dtype, device):
    parameter = nn.Parameter(
        torch.empty(1, count, width, dtype=dtype, device=device), requires_grad=False
    )
    parameter.hf_keys = [(f"{prefix}.modulation", None)]
    parameter.weight_loader = replicated()
    return parameter


def modulated_norm(
    norm: LayerNormModulation, tokens: Tensor, shift: Tensor, scale: Tensor
) -> Tensor:
    """One modulation row per frame, register group or action chunk."""
    grouped = tokens.reshape(shift.shape[0] * shift.shape[1], -1, tokens.shape[-1])
    return norm(grouped, shift.flatten(0, 1), scale.flatten(0, 1))[0].view_as(tokens)


def gated_residual(tokens: Tensor, gate: Tensor, update: Tensor) -> Tensor:
    grouped = update.unflatten(1, (gate.shape[1], -1))
    return tokens + (gate.unsqueeze(2) * grouped).view_as(tokens)


class DiTBlock(nn.Module):
    def __init__(
        self,
        config: FastWAMConfig,
        width: int,
        ffn_dim: int,
        *,
        prefix: str,
        dtype,
        device,
        backend: str,
    ):
        super().__init__()
        projection = config.num_heads * config.attn_head_dim
        self.heads = (config.num_heads, config.attn_head_dim)
        common = dict(params_dtype=dtype, device=device)
        norms = dict(
            eps=config.eps, dtype=dtype, device=device, cast_before_affine=True
        )
        self.modulation = modulation_parameter(
            6, width, prefix, dtype=dtype, device=device
        )
        self.norm = LayerNormModulation(config.eps)
        self.qkv = QKVParallelLinear(
            width,
            config.attn_head_dim,
            config.num_heads,
            hf_legs={"q": "q", "k": "k", "v": "v"},
            prefix=f"{prefix}.self_attn.qkv",
            **common,
        )
        self.norm_q = RMSNorm(projection, prefix=f"{prefix}.self_attn.norm_q", **norms)
        self.norm_k = RMSNorm(projection, prefix=f"{prefix}.self_attn.norm_k", **norms)
        self.qk_rope = QKRMSNormRotary(config.attn_head_dim, config.eps)
        self.self_attn = Attention(*self.heads, causal=False, backend=backend)
        self.out = Projection(
            projection, width, prefix=f"{prefix}.self_attn.o", **common
        )
        self.norm3 = LayerNorm(
            width, eps=config.eps, dtype=dtype, device=device, prefix=f"{prefix}.norm3"
        )
        self.cross_q = Projection(
            width, projection, prefix=f"{prefix}.cross_attn.q", **common
        )
        self.cross_kv = MergedColumnParallelLinear(
            width,
            [projection, projection],
            group="attention_tp",
            hf_legs=("k", "v"),
            prefix=f"{prefix}.cross_attn.kv",
            **common,
        )
        self.cross_norm_q = RMSNorm(
            projection, prefix=f"{prefix}.cross_attn.norm_q", **norms
        )
        self.cross_norm_k = RMSNorm(
            projection, prefix=f"{prefix}.cross_attn.norm_k", **norms
        )
        self.cross_attn = Attention(*self.heads, causal=False, backend=backend)
        self.cross_out = Projection(
            projection, width, prefix=f"{prefix}.cross_attn.o", **common
        )
        self.ffn = DenseMLP(
            width,
            ffn_dim,
            activation="gelu_tanh",
            gated=False,
            bias=True,
            sequence_parallel=False,
            prefix=f"{prefix}.ffn",
            **common,
        )

    def encode_text(self, text: Tensor) -> KV:
        key, value = self.cross_kv(text)[0].chunk(2, dim=-1)
        return self.cross_norm_k(key).unflatten(-1, self.heads), value.unflatten(
            -1, self.heads
        )

    def forward(
        self,
        tokens: Tensor,
        time_mod: Tensor,
        condition: Condition,
        index: int,
        prefix_kv: KV | None = None,
        *,
        kv_only: bool = False,
    ) -> tuple[Tensor, KV]:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.modulation + time_mod
        ).unbind(2)
        normalized = modulated_norm(self.norm, tokens, shift, scale)
        query, key, value = self.qkv(normalized)[0].chunk(3, dim=-1)
        query, key = self.qk_rope(
            query, key, self.norm_q.weight, self.norm_k.weight, *condition.frequencies
        )
        value = value.unflatten(-1, self.heads)
        if kv_only:
            return tokens, (key, value)
        if prefix_kv is not None:
            key = torch.cat((prefix_kv[0], key), dim=1)
            value = torch.cat((prefix_kv[1], value), dim=1)
        attended = self.self_attn(query, key, value, mask=condition.self_mask)
        tokens = gated_residual(tokens, gate, self.out(attended.flatten(-2)))
        query = self.cross_norm_q(self.cross_q(self.norm3(tokens))).unflatten(
            -1, self.heads
        )
        attended = self.cross_attn(
            query, *condition.text_kv[index], mask=condition.text_mask
        )
        tokens = tokens + self.cross_out(attended.flatten(-2))
        normalized = modulated_norm(self.norm, tokens, ff_shift, ff_scale)
        return gated_residual(tokens, ff_gate, self.ffn(normalized)), (key, value)


class Expert(nn.Module):
    def __init__(
        self,
        config: FastWAMConfig,
        width: int,
        ffn_dim: int,
        *,
        prefix: str,
        dtype,
        device,
        backend,
    ):
        super().__init__()
        self.config = config
        common = dict(dtype=dtype, device=device)
        self.text_embedding = embedding(
            config.text_dim,
            width,
            nn.GELU(approximate="tanh"),
            f"{prefix}.text_embedding",
            **common,
        )
        self.time_embedding = embedding(
            config.freq_dim, width, SiLU(), f"{prefix}.time_embedding", **common
        )
        self.time_projection = nn.Sequential(
            SiLU(),
            Projection(
                width,
                6 * width,
                params_dtype=dtype,
                device=device,
                prefix=f"{prefix}.time_projection.1",
            ),
        )
        exponent = torch.arange(
            config.freq_dim // 2, dtype=torch.float64, device=device
        ) / (config.freq_dim // 2)
        self.register_buffer("inv_freq", 10000.0**-exponent, persistent=False)
        self.blocks = nn.ModuleList(
            DiTBlock(
                config,
                width,
                ffn_dim,
                prefix=f"{prefix}.blocks.{index}",
                backend=backend,
                **common,
            )
            for index in range(config.num_layers)
        )

    def sinusoidal(self, steps: Tensor) -> Tensor:
        angles = steps.unsqueeze(-1) * self.inv_freq
        return torch.cat((angles.cos(), angles.sin()), dim=-1).to(steps.dtype)

    def embed_time(self, steps: Tensor) -> tuple[Tensor, Tensor]:
        time = self.time_embedding(self.sinusoidal(steps))
        return time, self.time_projection(time).unflatten(-1, (6, -1))

    def encode_text(self, context: Tensor) -> tuple[KV, ...]:
        text = self.text_embedding(context)
        return tuple(block.encode_text(text) for block in self.blocks)


class ActionDiT(Expert):
    def __init__(self, config: FastWAMConfig, *, dtype, device, backend):
        width = config.action_hidden_dim
        super().__init__(
            config,
            width,
            config.action_ffn_dim,
            prefix="action",
            dtype=dtype,
            device=device,
            backend=backend,
        )
        self.action_encoder = Projection(
            config.action_dim,
            width,
            params_dtype=dtype,
            device=device,
            prefix="action.action_encoder",
        )
        self.head = Projection(
            width,
            config.action_dim,
            params_dtype=dtype,
            device=device,
            prefix="action.head",
        )

    def forward(
        self,
        action: Tensor,
        steps: Tensor,
        condition: Condition,
        video_kv: tuple[KV, ...] | None,
    ) -> Tensor:
        tokens = self.action_encoder(action)
        _, modulation = self.embed_time(steps[:, None])
        for index, block in enumerate(self.blocks):
            prefix = video_kv[index] if video_kv is not None else None
            tokens, _ = block(tokens, modulation, condition, index, prefix)
        return self.head(tokens)


@dataclass(frozen=True)
class VideoOutput:
    velocity: Tensor | None
    kv: tuple[KV, ...]


class VideoDiT(Expert):
    def __init__(self, config: FastWAMConfig, *, dtype, device, backend):
        width = config.hidden_dim
        super().__init__(
            config,
            width,
            config.ffn_dim,
            prefix="video",
            dtype=dtype,
            device=device,
            backend=backend,
        )
        self.patch_embedding = Conv3d(
            config.in_channels,
            width,
            config.patch_size,
            stride=config.patch_size,
            dtype=dtype,
            device=device,
            prefix="video.patch_embedding",
        )
        self.head_modulation = modulation_parameter(
            2, width, "video.head", dtype=dtype, device=device
        )
        self.head_norm = LayerNormModulation(config.eps)
        self.head = Projection(
            width,
            prod(config.patch_size) * config.in_channels,
            params_dtype=dtype,
            device=device,
            prefix="video.head.head",
        )
        spatial = config.attn_head_dim // 3
        self.rope = AxialRotaryEmbedding(
            (config.attn_head_dim - 2 * spatial, spatial, spatial), device=device
        )

    def frequencies(self, grid: tuple[int, int, int]) -> Frequencies:
        axes = torch.meshgrid(
            *(torch.arange(size, device=self.inv_freq.device) for size in grid),
            indexing="ij",
        )
        return self.rope.get_cos_sin(torch.stack(axes, dim=-1).reshape(-1, 3))

    def prepare(self, grid, context, mask, visibility) -> Condition:
        return Condition(
            self.frequencies(grid),
            self.encode_text(context),
            AttnMask.from_key_mask(mask) if mask is not None else None,
            visibility,
        )

    def video_time(self, steps: Tensor, frames: int) -> tuple[Tensor, Tensor]:
        times = steps[:, None].expand(-1, frames).clone()
        times[:, 0] = 0
        return self.embed_time(times)

    def unpatchify(
        self, tokens: Tensor, grid: tuple[int, int, int], time: Tensor
    ) -> Tensor:
        shift, scale = (self.head_modulation + time.unsqueeze(2)).unbind(2)
        patches = self.head(modulated_norm(self.head_norm, tokens, shift, scale))
        patches = patches.reshape(
            tokens.shape[0], *grid, *self.config.patch_size, self.config.in_channels
        )
        return (
            patches.permute(0, 7, 1, 4, 2, 5, 3, 6)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )

    def forward(
        self,
        video: Tensor,
        steps: Tensor,
        condition: Condition,
        *,
        predict: bool,
        collect_kv: bool = False,
    ) -> VideoOutput:
        patches = self.patch_embedding(video)
        grid = patches.shape[2:]
        tokens = patches.flatten(2).transpose(1, 2).contiguous()
        time, modulation = self.video_time(steps, grid[0])
        layers = []
        for index, block in enumerate(self.blocks):
            kv_only = collect_kv and not predict and index == len(self.blocks) - 1
            tokens, pair = block(tokens, modulation, condition, index, kv_only=kv_only)
            if collect_kv:
                layers.append(pair)
        velocity = self.unpatchify(tokens, grid, time) if predict else None
        return VideoOutput(velocity, tuple(layers))


class FastWAMModel(nn.Module):
    """Use the video expert's keys and values as a prefix for each action layer."""

    def __init__(
        self,
        config: FastWAMConfig,
        *,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
    ):
        super().__init__()
        if default_mesh().replica_world_size != 1:
            raise ValueError("FastWAM requires a single rank per replica")
        self.config = config
        self.video = VideoDiT(config, dtype=dtype, device=device, backend=backend)
        self.action_rope = AxialRotaryEmbedding((config.attn_head_dim,), device=device)
        self.action = ActionDiT(config, dtype=dtype, device=device, backend=backend)
        self.proprio_encoder = None
        if config.proprio_dim is not None:
            self.proprio_encoder = Projection(
                config.proprio_dim,
                config.text_dim,
                params_dtype=dtype,
                device=device,
                prefix="proprio_encoder",
            )

    def action_frequencies(self, length: int) -> Frequencies:
        positions = torch.arange(
            length, device=self.video.patch_embedding.weight.device
        )
        return self.action_rope.get_cos_sin(positions[:, None])

    def encode_context(
        self, context: Tensor, mask: Tensor | None, proprio: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        if proprio is not None:
            if self.proprio_encoder is None:
                raise ValueError("This model has no proprio encoder")
            context = torch.cat(
                (context, self.proprio_encoder(proprio[:, None])), dim=1
            )
            if mask is not None:
                mask = nn.functional.pad(mask, (0, 1), value=True)
        return context, mask

    def forward(
        self,
        action: Tensor,
        steps: Tensor,
        condition: Condition,
        video_kv: tuple[KV, ...] | None,
    ) -> Tensor:
        return self.action(action, steps, condition, video_kv)
