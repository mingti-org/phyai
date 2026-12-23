"""FastWAM UMT5 encoder with unscaled attention."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from phyai.layers import T5GELU, RMSNorm
from phyai.layers.linear import (
    ReplicatedLinear,
    QKVParallelLinear,
    MergedColumnParallelLinear,
)
from phyai.models.configuration import PretrainedConfig
from phyai.layers.vocab_embedding import VocabParallelEmbedding
from phyai.layers.attention.nocache import Attention


@dataclass(frozen=True)
class FastWAMTextConfig(PretrainedConfig):
    vocab: int = 256384
    dim: int = 4096
    dim_ffn: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    num_buckets: int = 32

    def __post_init__(self) -> None:
        if (
            min(self.vocab, self.dim, self.dim_ffn, self.num_heads, self.num_layers) < 1
            or self.dim % self.num_heads
        ):
            raise ValueError(
                "UMT5 requires positive dimensions and complete attention heads"
            )
        if not 4 <= self.num_buckets < 512 or self.num_buckets % 4:
            raise ValueError(
                "UMT5 needs equal exact and logarithmic buckets in both directions"
            )


class TextBlock(nn.Module):
    def __init__(
        self, config: FastWAMTextConfig, prefix: str, *, dtype, device, backend
    ):
        super().__init__()
        common = dict(params_dtype=dtype, device=device)
        width = config.dim
        self.heads = (config.num_heads, width // config.num_heads)
        self.norm1 = RMSNorm(
            width,
            eps=1e-6,
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.norm1",
            cast_before_affine=True,
        )
        self.qkv = QKVParallelLinear(
            width,
            self.heads[1],
            self.heads[0],
            bias=False,
            prefix=f"{prefix}.attn.qkv",
            hf_legs={"q": "q", "k": "k", "v": "v"},
            **common,
        )
        self.relative_bias = VocabParallelEmbedding(
            config.num_buckets,
            config.num_heads,
            padding_multiple=1,
            prefix=f"{prefix}.pos_embedding.embedding",
            **common,
        )
        self.attn = Attention(*self.heads, scale=1.0, causal=False, backend=backend)
        self.out = ReplicatedLinear(
            width, width, bias=False, prefix=f"{prefix}.attn.o", **common
        )
        self.norm2 = RMSNorm(
            width,
            eps=1e-6,
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.norm2",
            cast_before_affine=True,
        )
        self.gate_up = MergedColumnParallelLinear(
            width,
            [config.dim_ffn] * 2,
            bias=False,
            hf_legs=("gate.0", "fc1"),
            prefix=f"{prefix}.ffn.gate_up",
            **common,
        )
        self.activation = T5GELU()
        self.down = ReplicatedLinear(
            config.dim_ffn, width, bias=False, prefix=f"{prefix}.ffn.fc2", **common
        )

    def forward(self, hidden: Tensor, bias: Tensor) -> Tensor:
        query, key, value = (
            self.qkv(self.norm1(hidden))[0].unflatten(-1, (3, *self.heads)).unbind(2)
        )
        attended = self.attn(query, key, value, attn_bias=bias)
        hidden = hidden + self.out(attended.flatten(-2))[0]
        projected = self.gate_up(self.norm2(hidden))[0]
        gate, up = projected.chunk(2, dim=-1)
        activated = self.activation(gate) * up
        return hidden + self.down(activated)[0]


class FastWAMTextEncoder(nn.Module):
    def __init__(
        self,
        config: FastWAMTextConfig,
        *,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
    ):
        super().__init__()
        self.config = config
        self.embedding = VocabParallelEmbedding(
            config.vocab,
            config.dim,
            padding_multiple=1,
            params_dtype=dtype,
            device=device,
            prefix="token_embedding",
        )
        self.blocks = nn.ModuleList(
            TextBlock(
                config, f"blocks.{index}", dtype=dtype, device=device, backend=backend
            )
            for index in range(config.num_layers)
        )
        self.norm = RMSNorm(
            config.dim,
            eps=1e-6,
            dtype=dtype,
            device=device,
            prefix="norm",
            cast_before_affine=True,
        )

    def relative_positions(self, length: int, device) -> Tensor:
        positions = torch.arange(length, device=device)
        offset = positions[None, :] - positions[:, None]
        distance = offset.abs()
        half = self.config.num_buckets // 2
        exact = half // 2
        ratio = torch.log(distance.clamp_min(exact).float() / exact) / math.log(
            128 / exact
        )
        far = (exact + (ratio * (half - exact)).long()).clamp_max(half - 1)
        return torch.where(distance < exact, distance, far) + (offset > 0).long() * half

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        buckets = self.relative_positions(ids.shape[1], ids.device)
        padding = ~mask[:, None, None, :]
        hidden = self.embedding(ids)
        for block in self.blocks:
            bias = block.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)
            bias = bias.masked_fill(padding, torch.finfo(hidden.dtype).min)
            hidden = block(hidden, bias)
        return self.norm(hidden).masked_fill(~mask[..., None], 0)
