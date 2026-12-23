"""Cosmos-Predict2 video expert and shared registers for StarWAM."""

from math import log, prod
from dataclasses import replace, dataclass

import torch
from torch import Tensor, nn

from phyai.layers import SiLU, RMSNorm, LayerNorm, LayerNormModulation
from phyai.layers.mlp import DenseMLP
from phyai.layers.linear import QKVParallelLinear, MergedColumnParallelLinear
from phyai.weights.shards import replicated
from phyai.layers.attention.mask import AttnMask
from phyai.layers.rotary_embedding import RotaryEmbedding, apply_rope
from phyai.layers.attention.nocache import Attention
from phyai.models.starwam.modeling_starwam import (
    KV,
    Condition,
    SharedDiT,
    Projection,
    VideoOutput,
    modulated_norm,
)
from phyai.models.starwam.configuration_starwam import CosmosStarWAMConfig


def position_parameter(shape, name, *, dtype, device):
    parameter = nn.Parameter(
        torch.empty(shape, dtype=dtype, device=device), requires_grad=False
    )
    parameter.hf_keys = [(f"video.{name}", None)]
    parameter.weight_loader = replicated()
    return parameter


@dataclass(frozen=True)
class CosmosTime:
    embedding: Tensor
    modulation: Tensor
    indices: Tensor | None = None


class AdaptiveNorm(nn.Module):
    """Project only distinct timesteps, then broadcast to the corresponding tokens."""

    def __init__(self, config, prefix, *, output=False, **linear):
        super().__init__()
        width = config.hidden_dim
        self.count = 2 if output else 3
        self.down = Projection(
            width, config.adaln_lora_dim, prefix=f"{prefix}.linear_1", **linear
        )
        self.up = Projection(
            config.adaln_lora_dim,
            self.count * width,
            prefix=f"{prefix}.linear_2",
            **linear,
        )
        self.norm = LayerNormModulation(config.eps)

    def forward(self, tokens: Tensor, time: CosmosTime) -> tuple[Tensor, Tensor | None]:
        modulation = self.up(self.down(time.embedding))
        modulation = modulation + time.modulation[..., : modulation.shape[-1]]
        if time.indices is not None:
            modulation = modulation.index_select(1, time.indices)
        shift, scale, *gate = modulation.chunk(self.count, dim=-1)
        return modulated_norm(self.norm, tokens, shift, scale), gate[
            0
        ] if gate else None


class CosmosBlock(nn.Module):
    def __init__(
        self, config: CosmosStarWAMConfig, prefix: str, *, dtype, device, backend
    ):
        super().__init__()
        width = config.hidden_dim
        self.heads = (config.num_heads, config.attn_head_dim)
        self.shared = config.framework == "shared_dit"
        linear = dict(bias=False, params_dtype=dtype, device=device)
        norm = dict(eps=1e-5, cast_before_affine=True, dtype=dtype, device=device)
        self.norm1 = AdaptiveNorm(config, f"{prefix}.norm1", **linear)
        self.norm2 = AdaptiveNorm(config, f"{prefix}.norm2", **linear)
        self.norm3 = AdaptiveNorm(config, f"{prefix}.norm3", **linear)
        self.qkv = QKVParallelLinear(
            width,
            config.attn_head_dim,
            config.num_heads,
            prefix=f"{prefix}.attn1.qkv",
            hf_legs={"q": "to_q", "k": "to_k", "v": "to_v"},
            **linear,
        )
        self.norm_q = RMSNorm(
            config.attn_head_dim, prefix=f"{prefix}.attn1.norm_q", **norm
        )
        self.norm_k = RMSNorm(
            config.attn_head_dim, prefix=f"{prefix}.attn1.norm_k", **norm
        )
        self.self_attn = Attention(*self.heads, causal=False, backend=backend)
        self.out = Projection(width, width, prefix=f"{prefix}.attn1.to_out.0", **linear)
        self.cross_q = Projection(width, width, prefix=f"{prefix}.attn2.to_q", **linear)
        self.cross_kv = MergedColumnParallelLinear(
            config.text_dim,
            [width, width],
            group="attention_tp",
            hf_legs=("to_k", "to_v"),
            prefix=f"{prefix}.attn2.kv",
            **linear,
        )
        self.cross_norm_q = RMSNorm(
            config.attn_head_dim, prefix=f"{prefix}.attn2.norm_q", **norm
        )
        self.cross_norm_k = RMSNorm(
            config.attn_head_dim, prefix=f"{prefix}.attn2.norm_k", **norm
        )
        self.cross_attn = Attention(*self.heads, causal=False, backend=backend)
        self.cross_out = Projection(
            width, width, prefix=f"{prefix}.attn2.to_out.0", **linear
        )
        self.ffn = DenseMLP(
            width,
            config.ffn_dim,
            activation="gelu",
            gated=False,
            sequence_parallel=False,
            prefix=f"{prefix}.ff",
            **linear,
        )

    def encode_text(self, text: Tensor) -> KV:
        key, value = self.cross_kv(text)[0].chunk(2, dim=-1)
        return self.cross_norm_k(key.unflatten(-1, self.heads)), value.unflatten(
            -1, self.heads
        )

    def forward(
        self,
        tokens: Tensor,
        time: CosmosTime,
        condition: Condition,
        index: int,
        *,
        kv_only=False,
    ) -> tuple[Tensor, KV]:
        positioned = (
            tokens if condition.position is None else tokens + condition.position
        )
        normalized, gate = self.norm1(positioned, time)
        query, key, value = (
            self.qkv(normalized)[0].unflatten(-1, (3, *self.heads)).unbind(-3)
        )
        query, key = apply_rope(
            self.norm_q(query).float(), self.norm_k(key).float(), *condition.frequencies
        )
        query, key = query.to(tokens.dtype), key.to(tokens.dtype)
        if kv_only:
            return tokens, (key, value)
        attended = self.self_attn(
            query, key, value, mask=condition.self_mask, attn_bias=condition.self_bias
        )
        tokens = (tokens if self.shared else positioned) + gate * self.out(
            attended.flatten(-2)
        )
        normalized, gate = self.norm2(tokens, time)
        query = self.cross_norm_q(self.cross_q(normalized).unflatten(-1, self.heads))
        attended = self.cross_attn(
            query, *condition.text_kv[index], mask=condition.text_mask
        )
        tokens = tokens + gate * self.cross_out(attended.flatten(-2))
        normalized, gate = self.norm3(tokens, time)
        return tokens + gate * self.ffn(normalized), (key, value)


class CosmosVideoDiT(nn.Module):
    def __init__(self, config: CosmosStarWAMConfig, *, dtype, device, backend):
        super().__init__()
        self.config = config
        prefix = "video.transformer"
        width = config.hidden_dim
        common = dict(dtype=dtype, device=device)
        linear = dict(bias=False, params_dtype=dtype, device=device)
        channels = config.in_channels + 1 + int(config.concat_padding_mask)
        self.patch_embedding = Projection(
            channels * prod(config.patch_size),
            width,
            prefix=f"{prefix}.patch_embed.proj",
            **linear,
        )
        exponent = (
            torch.arange(width // 2, dtype=torch.float32, device=device)
            * -log(10000)
            / (width // 2)
        )
        self.register_buffer("inv_freq", exponent.exp(), persistent=False)
        self.time_embedding = nn.Sequential(
            Projection(
                width,
                width,
                prefix=f"{prefix}.time_embed.t_embedder.linear_1",
                **linear,
            ),
            SiLU(),
            Projection(
                width,
                3 * width,
                prefix=f"{prefix}.time_embed.t_embedder.linear_2",
                **linear,
            ),
        )
        self.time_norm = nn.Sequential(
            RMSNorm(
                width,
                eps=config.eps,
                cast_before_affine=True,
                prefix=f"{prefix}.time_embed.norm",
                **common,
            ),
            SiLU(),
        )
        self.limits = tuple(
            size // patch
            for size, patch in zip(config.max_size, config.patch_size, strict=True)
        )
        spatial = config.attn_head_dim // 6 * 2
        bands = (config.attn_head_dim - 2 * spatial, spatial, spatial)
        self.rope = nn.ModuleList(
            RotaryEmbedding(
                band,
                limit,
                rope_theta=10000 * scale ** (band / (band - 2)),
                device=device,
            )
            for band, limit, scale in zip(
                bands, self.limits, config.rope_scale, strict=True
            )
        )
        self.positions = nn.ParameterList()
        if config.extra_pos_embed_type:
            for axis, limit in zip(("t", "h", "w"), self.limits, strict=True):
                name = f"transformer.learnable_pos_embed.pos_emb_{axis}"
                self.positions.append(
                    position_parameter((limit, width), name, **common)
                )
            self.position_norm = RMSNorm(
                width, eps=1e-12, elementwise_affine=False, **common
            )
        self.blocks = nn.ModuleList(
            CosmosBlock(
                config,
                f"{prefix}.transformer_blocks.{index}",
                backend=backend,
                **common,
            )
            for index in range(config.num_layers)
        )
        self.head_norm = AdaptiveNorm(
            config, f"{prefix}.norm_out", output=True, **linear
        )
        self.head = Projection(
            width,
            config.in_channels * prod(config.patch_size),
            prefix=f"{prefix}.proj_out",
            **linear,
        )

    def prepare(self, grid, context, mask, visibility) -> Condition:
        if any(size > limit for size, limit in zip(grid, self.limits, strict=True)):
            raise ValueError("Latents exceed the Cosmos position table")
        axes = torch.meshgrid(
            *(torch.arange(size, device=context.device) for size in grid), indexing="ij"
        )
        pairs = [
            rope.get_cos_sin(axis.flatten())
            for rope, axis in zip(self.rope, axes, strict=True)
        ]
        frequencies = tuple(
            torch.cat([part.chunk(2, -1)[0] for part in parts], dim=-1).repeat(1, 2)
            for parts in zip(*pairs, strict=True)
        )
        position = None
        if self.positions:
            temporal, vertical, horizontal = self.positions
            position = (
                temporal[: grid[0], None, None]
                + vertical[None, : grid[1], None]
                + horizontal[None, None, : grid[2]]
            )
            position = self.position_norm(position.flatten(0, 2).unsqueeze(0))
        text_mask = AttnMask.from_key_mask(mask) if mask is not None else None
        return Condition(
            frequencies,
            tuple(block.encode_text(context) for block in self.blocks),
            text_mask,
            self_mask=visibility,
            position=position,
        )

    def patchify(self, video: Tensor) -> tuple[Tensor, tuple[int, int, int]]:
        batch, _, frames, height, width = video.shape
        _, patch_h, patch_w = self.config.patch_size
        grid = (frames, height // patch_h, width // patch_w)
        mask = video.new_zeros(
            batch, 1 + int(self.config.concat_padding_mask), frames, height, width
        )
        mask[:, 0, 0] = 1
        packed = torch.cat((video, mask), dim=1).reshape(
            batch, -1, frames, grid[1], patch_h, grid[2], patch_w
        )
        patches = packed.permute(0, 2, 3, 5, 1, 4, 6).reshape(batch, prod(grid), -1)
        return self.patch_embedding(patches), grid

    def embed_time(self, steps: Tensor, indices: Tensor | None = None) -> CosmosTime:
        angle = steps.float().unsqueeze(-1) * self.inv_freq
        sinusoid = torch.cat((angle.cos(), angle.sin()), dim=-1).to(
            self.patch_embedding.weight.dtype
        )
        return CosmosTime(
            self.time_norm(sinusoid), self.time_embedding(sinusoid), indices
        )

    def unpatchify(self, tokens, grid, time: CosmosTime) -> Tensor:
        patches = self.head(self.head_norm(tokens, time)[0])
        patches = patches.reshape(
            tokens.shape[0], *grid, *self.config.patch_size[1:], self.config.in_channels
        )
        return patches.permute(0, 6, 1, 2, 4, 3, 5).flatten(5, 6).flatten(3, 4)

    def forward(
        self, video, steps, condition, *, predict, collect_kv=False, feature_layer=None
    ) -> VideoOutput:
        tokens, grid = self.patchify(video)
        time = self.embed_time(steps[:, None])
        layers = []
        for index, block in enumerate(self.blocks):
            kv_only = not predict and index == len(self.blocks) - 1
            tokens, pair = block(tokens, time, condition, index, kv_only=kv_only)
            if collect_kv:
                layers.append(pair)
        return VideoOutput(
            self.unpatchify(tokens, grid, time) if predict else None,
            tuple(layers),
            None,
        )


class CosmosSharedDiT(SharedDiT):
    def __init__(
        self,
        config: CosmosStarWAMConfig,
        *,
        dtype,
        device,
        backend,
        video: CosmosVideoDiT,
    ):
        super().__init__(
            config, dtype=dtype, device=device, backend=backend, video=video
        )
        common = dict(dtype=dtype, device=device)
        ratio = max(1, config.num_action_per_block // config.num_state_per_block)
        states = (config.chunk_size + ratio - 1) // ratio
        width = config.hidden_dim
        self.action_position = position_parameter(
            (1, config.chunk_size, width), "action_pos_embed", **common
        )
        self.state_position = position_parameter(
            (1, states, width), "state_pos_embed", **common
        )
        self.action_norm = LayerNorm(
            width, eps=config.eps, prefix="video.action_out_norm", **common
        )
        exponent = torch.arange(width // 2, dtype=torch.float64, device=device) / (
            width // 2
        )
        self.register_buffer("inv_freq", 10000.0**-exponent, persistent=False)

    def shared_condition(self, grid, context, mask, count, bias) -> Condition:
        condition = self.video.prepare(grid, context, mask, None)
        registers = self.config.chunk_size + count
        frequencies = tuple(
            torch.cat(
                (table, table, table.new_full((registers, table.shape[1]), fill)), dim=0
            )
            for table, fill in zip(condition.frequencies, (1, 0), strict=True)
        )
        position = condition.position
        if position is not None:
            position = nn.functional.pad(position.repeat(1, 2, 1), (0, 0, 0, registers))
        return replace(
            condition, frequencies=frequencies, self_bias=bias, position=position
        )

    def forward(
        self, video, video_steps, action, action_steps, condition, state
    ) -> tuple[Tensor, Tensor]:
        patches, grid = self.video.patchify(video)
        length = patches.shape[1]
        angle = action_steps[:, None] * self.inv_freq
        sinusoid = torch.cat((angle.cos(), angle.sin()), dim=-1).to(action.dtype)
        action_time = sinusoid[:, None].expand(-1, action.shape[1], -1)
        registers = (
            self.action_fusion(torch.cat((self.action_in(action), action_time), dim=-1))
            + self.action_position
        )
        tokens = torch.cat(
            (
                patches,
                patches,
                registers,
                state + self.state_position[:, : state.shape[1]],
            ),
            dim=1,
        )
        indices = torch.zeros(tokens.shape[1], dtype=torch.long, device=tokens.device)
        indices[length + grid[1] * grid[2] : 2 * length] = 1
        indices[2 * length :] = 2
        time = self.video.embed_time(
            torch.stack(
                (torch.zeros_like(video_steps), video_steps, action_steps), dim=1
            ),
            indices,
        )
        for index, block in enumerate(self.video.blocks):
            tokens, _ = block(tokens, time, condition, index)
        noisy_time = replace(time, indices=indices[length : 2 * length])
        velocity = self.video.unpatchify(
            tokens[:, length : 2 * length], grid, noisy_time
        )
        predicted = self.action_norm(
            tokens[:, 2 * length : 2 * length + action.shape[1]]
        )
        return velocity, self.action_decoder(predicted)
