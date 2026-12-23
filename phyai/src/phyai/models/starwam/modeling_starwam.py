"""Native Wan2.2 video and action experts for StarWAM."""

from math import prod
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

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
from phyai.models.starwam.configuration_starwam import StarWAMConfig

type KV = tuple[Tensor, Tensor]
type Frequencies = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class Condition:
    frequencies: Frequencies
    text_kv: tuple[KV, ...]
    text_mask: AttnMask | None
    self_mask: AttnMask | None = None
    self_bias: Tensor | None = None
    position: Tensor | None = None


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
        config: StarWAMConfig,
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
        attended = self.self_attn(
            query, key, value, mask=condition.self_mask, attn_bias=condition.self_bias
        )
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
        config: StarWAMConfig,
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
    def __init__(self, config: StarWAMConfig, *, dtype, device, backend):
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
    features: Tensor | None


class VideoDiT(Expert):
    def __init__(self, config: StarWAMConfig, *, dtype, device, backend):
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
        feature_layer: int | None = None,
    ) -> VideoOutput:
        patches = self.patch_embedding(video)
        grid = patches.shape[2:]
        tokens = patches.flatten(2).transpose(1, 2).contiguous()
        time, modulation = self.video_time(steps, grid[0])
        layers = []
        features = None
        for index, block in enumerate(self.blocks):
            kv_only = collect_kv and not predict and index == len(self.blocks) - 1
            tokens, pair = block(tokens, modulation, condition, index, kv_only=kv_only)
            if collect_kv:
                layers.append(pair)
            if index == feature_layer:
                features = tokens
                if not predict:
                    break
        velocity = self.unpatchify(tokens, grid, time) if predict else None
        return VideoOutput(velocity, tuple(layers), features)


class WanPolicy(nn.Module):
    def __init__(self, config: StarWAMConfig, *, dtype, device, backend, video=None):
        super().__init__()
        if default_mesh().replica_world_size != 1:
            raise ValueError("StarWAM requires a single rank per replica")
        self.config = config
        self.video = (
            video
            if video is not None
            else VideoDiT(config, dtype=dtype, device=device, backend=backend)
        )
        self.action_rope = AxialRotaryEmbedding((config.attn_head_dim,), device=device)

    def action_frequencies(self, length: int) -> Frequencies:
        positions = torch.arange(
            length, device=self.video.patch_embedding.weight.device
        )
        return self.action_rope.get_cos_sin(positions[:, None])


class StarWAMModel(WanPolicy):
    """Video never attends to actions in MoT, so a video pass supplies every action layer's prefix."""

    def __init__(
        self,
        config: StarWAMConfig,
        *,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
        video=None,
    ):
        super().__init__(
            config, dtype=dtype, device=device, backend=backend, video=video
        )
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


class FeatureWAM(StarWAMModel):
    config: StarWAMConfig

    def __init__(
        self,
        config: StarWAMConfig,
        *,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
    ):
        super().__init__(config, dtype=dtype, device=device, backend=backend)
        self.feature_projector = Projection(
            config.hidden_dim,
            config.text_dim,
            params_dtype=dtype,
            device=device,
            prefix="feature_projector",
        )
        self.feature_timestep_embedding = embedding(
            config.freq_dim,
            config.text_dim,
            SiLU(),
            "feature_timestep_embedding",
            dtype=dtype,
            device=device,
        )

    def feature_context(
        self, features: Tensor, steps: Tensor, context: Tensor, mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        config = self.config
        count = config.feature_condition_num_tokens
        if count is not None and 0 < count < features.shape[1]:
            features = F.adaptive_avg_pool1d(features.transpose(1, 2), count).transpose(
                1, 2
            )
        features = self.feature_projector(features)
        if config.feature_condition_include_timestep:
            token = self.feature_timestep_embedding(
                self.video.sinusoidal(steps.float()).to(context.dtype)
            )
            features = torch.cat((token[:, None], features), dim=1)
        if not config.feature_condition_include_text:
            return features, None
        if mask is not None:
            mask = F.pad(mask, (0, features.shape[1]), value=True)
        return torch.cat((context, features), dim=1), mask


def load_register(parameter: nn.Parameter, tensor: Tensor, shard_id=None) -> None:
    """The release stores one category, with weights in [category,in,out] order."""
    if tensor.ndim != parameter.ndim + 1 or tensor.shape[0] != 1:
        raise ValueError("Expected a single-category StarWAM register projection")
    replicated()(parameter, tensor[0].t() if tensor.ndim == 3 else tensor[0], shard_id)


class RegisterProjection(ReplicatedLinear):
    def __init__(self, in_dim, out_dim, prefix, *, dtype, device):
        super().__init__(
            in_dim,
            out_dim,
            params_dtype=dtype,
            device=device,
            skip_bias_add=True,
            prefix=f"video.{prefix}",
        )
        self.weight.weight_loader = load_register
        self.bias.weight_loader = load_register

    def forward(self, inputs: Tensor) -> Tensor:
        projected, bias = super().forward(inputs)
        return projected + bias


def register_mlp(in_dim, width, out_dim, prefix, *, dtype, device):
    return nn.Sequential(
        RegisterProjection(in_dim, width, f"{prefix}.fc1", dtype=dtype, device=device),
        SiLU(),
        RegisterProjection(width, out_dim, f"{prefix}.fc2", dtype=dtype, device=device),
    )


def shared_attention_bias(
    config: StarWAMConfig, frames: int, area: int, device, dtype
) -> Tensor:
    """Visibility for [clean video, noisy video, action, state] in temporal blocks."""
    blocks = config.chunk_size // config.num_action_per_block
    if frames != 1 + blocks * config.num_frame_per_block:
        raise ValueError(
            "Shared-DiT requires one initial latent and complete video/action blocks"
        )
    video_len = frames * area
    state_start = 2 * video_len + config.chunk_size
    length = state_start + blocks * config.num_state_per_block
    bias = torch.full((length, length), -torch.inf, device=device, dtype=dtype)
    bias[:area, :area] = 0
    bias[video_len : video_len + area, video_len : video_len + area] = 0
    span = area * config.num_frame_per_block
    for index in range(blocks):
        start = area + index * span
        clean = slice(start, start + span)
        noisy = slice(video_len + start, video_len + start + span)
        action_start = 2 * video_len + index * config.num_action_per_block
        action = slice(action_start, action_start + config.num_action_per_block)
        offset = state_start + index * config.num_state_per_block
        state = slice(offset, offset + config.num_state_per_block)
        bias[clean, : clean.stop] = 0
        bias[state, state] = 0
        for query in (noisy, action):
            for keys in (slice(0, start), noisy, action, state):
                bias[query, keys] = 0
    return bias


class SharedDiT(WanPolicy):
    config: StarWAMConfig

    def __init__(
        self,
        config: StarWAMConfig,
        *,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
        video=None,
    ):
        super().__init__(
            config, dtype=dtype, device=device, backend=backend, video=video
        )
        width = config.hidden_dim
        common = dict(dtype=dtype, device=device)
        self.action_in = RegisterProjection(
            config.action_dim, width, "action_encoder.action_in", **common
        )
        self.action_fusion = nn.Sequential(
            RegisterProjection(
                width + config.freq_dim, width, "action_encoder.fuse", **common
            ),
            SiLU(),
            RegisterProjection(width, width, "action_encoder.out", **common),
        )
        self.state_encoder = register_mlp(
            config.proprio_dim, width, width, "state_encoder", **common
        )
        self.action_decoder = register_mlp(
            width, width, config.action_dim, "action_decoder", **common
        )

    def prepare(
        self,
        grid: tuple[int, int, int],
        context: Tensor,
        mask: Tensor | None,
        proprio: Tensor,
    ) -> tuple[Condition, Tensor]:
        config = self.config
        frames, height, width = grid
        bias = shared_attention_bias(
            config, frames, height * width, context.device, context.dtype
        )
        count = (
            config.chunk_size // config.num_action_per_block
        ) * config.num_state_per_block
        if proprio.ndim == 2:
            proprio = proprio[:, None].expand(-1, count, -1)
        elif proprio.shape[1] != count:
            positions = torch.linspace(
                0, proprio.shape[1] - 1, count, device=proprio.device
            )
            proprio = proprio.index_select(1, positions.round().long())
        state = self.state_encoder(proprio[..., : config.proprio_dim])
        return self.shared_condition(grid, context, mask, count, bias), state

    def shared_condition(self, grid, context, mask, count, bias) -> Condition:
        config = self.config
        video_freqs = self.video.frequencies(grid)
        action_freqs = self.action_frequencies(config.chunk_size)
        state_freqs = self.action_frequencies(count)
        frequencies = tuple(
            torch.cat((video, video, action, state), dim=0)
            for video, action, state in zip(
                video_freqs, action_freqs, state_freqs, strict=True
            )
        )
        text_mask = AttnMask.from_key_mask(mask) if mask is not None else None
        return Condition(
            frequencies, self.video.encode_text(context), text_mask, self_bias=bias
        )

    def forward(
        self,
        video: Tensor,
        video_steps: Tensor,
        action: Tensor,
        action_steps: Tensor,
        condition: Condition,
        state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        patches = self.video.patch_embedding(video)
        grid = patches.shape[2:]
        frames, height, width = grid
        patches = patches.flatten(2).transpose(1, 2)
        video_len = patches.shape[1]
        action_time = self.video.sinusoidal(action_steps)[:, None].expand(
            -1, action.shape[1], -1
        )
        registers = self.action_fusion(
            torch.cat((self.action_in(action), action_time), dim=-1)
        )
        tokens = torch.cat((patches, patches, registers, state), dim=1)
        video_time, video_mod = self.video.video_time(video_steps, frames)
        _, action_mod = self.video.embed_time(action_steps[:, None])
        modulation = torch.cat(
            (
                video_mod[:, :1].expand(-1, video_len, -1, -1),
                video_mod.repeat_interleave(height * width, dim=1),
                action_mod.expand(-1, action.shape[1] + state.shape[1], -1, -1),
            ),
            dim=1,
        )
        for index, block in enumerate(self.video.blocks):
            tokens, _ = block(tokens, modulation, condition, index)
        video_out = self.video.unpatchify(
            tokens[:, video_len : 2 * video_len], grid, video_time
        )
        action_out = self.action_decoder(
            tokens[:, 2 * video_len : 2 * video_len + action.shape[1]]
        )
        return video_out, action_out
