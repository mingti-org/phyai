"""Wan UMT5 and Cosmos T5 encoders with unscaled attention."""

import json
import math
from pathlib import Path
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
class StarWAMTextConfig(PretrainedConfig):
    vocab: int = 256384
    dim: int = 4096
    dim_ffn: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    num_buckets: int = 32
    shared_position_bias: bool = False
    feed_forward_proj: str = "gated-gelu"

    @classmethod
    def from_t5_directory(cls, folder: str | Path) -> "StarWAMTextConfig":
        config = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        if (
            config["num_heads"] * config.get("d_kv", 64) != config["d_model"]
            or config.get("relative_attention_max_distance", 128) != 128
        ):
            raise ValueError(
                "Expected the Cosmos T5 attention layout and relative distance"
            )
        return cls(
            vocab=config["vocab_size"],
            dim=config["d_model"],
            dim_ffn=config["d_ff"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            shared_position_bias=True,
            num_buckets=config.get("relative_attention_num_buckets", 32),
            feed_forward_proj=config.get("feed_forward_proj", "relu"),
        )

    def __post_init__(self) -> None:
        if self.feed_forward_proj not in {"relu", "gated-gelu"}:
            raise ValueError("T5 requires relu or gated-gelu projections")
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
        self, config: StarWAMTextConfig, prefix: str, *, dtype, device, backend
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
        self.relative_bias = (
            None
            if config.shared_position_bias and prefix != "blocks.0"
            else VocabParallelEmbedding(
                config.num_buckets,
                config.num_heads,
                padding_multiple=1,
                prefix=f"{prefix}.pos_embedding.embedding",
                **common,
            )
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
        self.gated = config.feed_forward_proj == "gated-gelu"
        self.gate_up = (
            MergedColumnParallelLinear(
                width,
                [config.dim_ffn] * 2,
                bias=False,
                hf_legs=("gate.0", "fc1"),
                prefix=f"{prefix}.ffn.gate_up",
                **common,
            )
            if self.gated
            else ReplicatedLinear(
                width, config.dim_ffn, bias=False, prefix=f"{prefix}.ffn.fc1", **common
            )
        )
        self.activation = T5GELU() if self.gated else nn.ReLU()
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
        if self.gated:
            gate, up = projected.chunk(2, dim=-1)
            activated = self.activation(gate) * up
        else:
            activated = self.activation(projected)
        return hidden + self.down(activated)[0]


class StarWAMTextEncoder(nn.Module):
    def __init__(
        self,
        config: StarWAMTextConfig,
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
            if block.relative_bias is not None:
                bias = block.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)
                bias = bias.masked_fill(padding, torch.finfo(hidden.dtype).min)
            hidden = block(hidden, bias)
        hidden = self.norm(hidden)
        return (
            hidden
            if self.config.shared_position_bias
            else hidden.masked_fill(~mask[..., None], 0)
        )


def t5_weight_remap(name: str) -> str | None:
    if name == "encoder.embed_tokens.weight":
        return None
    if name == "shared.weight":
        return "token_embedding.weight"
    if name == "encoder.final_layer_norm.weight":
        return "norm.weight"
    name = name.replace("encoder.block.", "blocks.")
    name = name.replace(
        ".layer.0.SelfAttention.relative_attention_bias.", ".pos_embedding.embedding."
    )
    name = name.replace(".layer.0.SelfAttention.", ".attn.")
    name = name.replace(".layer.0.layer_norm.", ".norm1.").replace(
        ".layer.1.layer_norm.", ".norm2."
    )
    name = name.replace(".layer.1.DenseReluDense.", ".ffn.")
    return (
        name.replace(".wi_0.", ".gate.0.")
        .replace(".wi_1.", ".fc1.")
        .replace(".wi.", ".fc1.")
        .replace(".wo.", ".fc2.")
    )
