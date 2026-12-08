# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


_RLT_DEFAULTS = {
    "embed_dim": 2048,
    "prefix_seq_len": 1024,
    "num_layers": 2,
    "num_heads": 8,
    "mlp_ratio": 4.0,
    "dropout_rate": 0.0,
    "sdpa_backend": "auto",
}


def normalize_rlt_sdpa_backend(value: str) -> str:
    if value not in ("auto", "math"):
        raise ValueError("model.rlt.sdpa_backend must be 'auto' or 'math'")
    return value


def rlt_config_mapping(value: dict | str) -> dict:
    if isinstance(value, str):
        import json

        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("model.rlt must be a structural mapping")
    return value


def normalize_rlt_config(value: dict | str, *, understander_hidden_size: int | None = None) -> dict:
    """Representation structure and kernels; runtime owns loss and precision."""
    value = rlt_config_mapping(value)
    unknown = set(value) - set(_RLT_DEFAULTS) - {"input_dim"}
    if unknown:
        raise ValueError(f"Unknown model.rlt fields: {sorted(unknown)}")
    config = {**_RLT_DEFAULTS, **value}
    config["sdpa_backend"] = normalize_rlt_sdpa_backend(config["sdpa_backend"])
    for key in ("embed_dim", "prefix_seq_len", "num_layers", "num_heads", "input_dim"):
        if key not in config:
            continue
        val = config[key]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"model.rlt.{key} must be a positive integer")
    for key in ("mlp_ratio", "dropout_rate"):
        val = config[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"model.rlt.{key} must be finite")
        config[key] = float(val)
    if config["mlp_ratio"] <= 0 or not 0 <= config["dropout_rate"] < 1:
        raise ValueError("model.rlt requires positive mlp_ratio and dropout_rate in [0, 1)")
    if config["embed_dim"] % config["num_heads"]:
        raise ValueError("model.rlt.embed_dim must be divisible by num_heads")
    if understander_hidden_size is not None:
        if config.get("input_dim", understander_hidden_size) != understander_hidden_size:
            raise ValueError("RLT input_dim must match the understander hidden width")
        config["input_dim"] = understander_hidden_size
    return config


def sinusoidal_pe_init(seq_len: int, embed_dim: int) -> torch.Tensor:
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / embed_dim))
    pe = torch.zeros(seq_len, embed_dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class GeGLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim * 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(inputs).chunk(2, dim=-1)
        return x * F.gelu(gate)


class RLTSelfAttentionLayer(nn.Module):
    """Self-attention transformer block for RLT token modules."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        sdpa_backend: str = "auto",
    ):
        super().__init__()
        self.sdpa_backend = normalize_rlt_sdpa_backend(sdpa_backend)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.self_norm = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.Dropout(dropout_rate),
            GeGLU(mlp_dim),
            nn.Linear(mlp_dim, embed_dim),
        )

    @staticmethod
    def _key_padding_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is None:
            return None
        return ~mask.to(dtype=torch.bool)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm_weight = self.self_norm.weight
        x = x.to(device=norm_weight.device, dtype=norm_weight.dtype)
        key_padding_mask = self._key_padding_mask(mask)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(device=x.device)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=x.device)

        residual = x
        x_norm = self.self_norm(x)
        attention_context = nullcontext()
        if self.sdpa_backend == "math":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            attention_context = sdpa_kernel(SDPBackend.MATH)
            # Floating masks also keep eval/no_grad on the SDPA path: MHA's
            # separate fused inference fastpath does not honor sdpa_kernel.
            # MHA normally performs this same boolean-to-additive conversion.
            if attn_mask is None:
                attn_mask = x_norm.new_zeros(x_norm.shape[1], x_norm.shape[1])
            elif attn_mask.dtype == torch.bool:
                attn_mask = torch.zeros_like(attn_mask, dtype=x_norm.dtype).masked_fill_(attn_mask, -torch.inf)
            if key_padding_mask is not None and key_padding_mask.dtype == torch.bool:
                key_padding_mask = torch.zeros_like(key_padding_mask, dtype=x_norm.dtype).masked_fill_(
                    key_padding_mask, -torch.inf
                )
        with attention_context:
            x = self.self_attn(
                x_norm,
                x_norm,
                x_norm,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )[0]
        x = residual + x

        return x + self.mlp(self.mlp_norm(x))


class RLTTokenEncoder(nn.Module):
    """Compress VLA prefix embeddings into a single RL token."""

    def __init__(
        self,
        *,
        input_dim: int = 2048,
        embed_dim: int = 2048,
        prefix_seq_len: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        sdpa_backend: str = "auto",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.prefix_seq_len = int(prefix_seq_len)

        self.input_proj = (
            nn.Linear(self.input_dim, self.embed_dim) if self.input_dim != self.embed_dim else nn.Identity()
        )
        self.rl_token_embed = nn.Parameter(sinusoidal_pe_init(1, self.embed_dim))
        self.prefix_pos_enc = nn.Parameter(sinusoidal_pe_init(self.prefix_seq_len, self.embed_dim))
        self.rl_token_pos_enc = nn.Parameter(sinusoidal_pe_init(1, self.embed_dim))
        self.layers = nn.ModuleList(
            [
                RLTSelfAttentionLayer(
                    self.embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout_rate=dropout_rate,
                    sdpa_backend=sdpa_backend,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Enter the representation module before projection and positional
        # addition; the VLA may publish lower-precision features than this module.
        prefix_embs = prefix_embs.to(dtype=self.rl_token_embed.dtype)
        prefix_embs = self.input_proj(prefix_embs)
        seq_len = prefix_embs.shape[-2]
        if seq_len > self.prefix_seq_len:
            raise ValueError(
                f"prefix sequence length {seq_len} exceeds configured prefix_seq_len {self.prefix_seq_len}."
            )

        prefix_pos = self.prefix_pos_enc[:seq_len].to(device=prefix_embs.device, dtype=prefix_embs.dtype)
        prefix_tokens = prefix_embs + prefix_pos
        batch_size = prefix_embs.shape[0]
        rl_tokens = (
            self.rl_token_embed.to(device=prefix_embs.device, dtype=prefix_embs.dtype)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        rl_pos = self.rl_token_pos_enc.to(device=prefix_embs.device, dtype=prefix_embs.dtype)
        rl_tokens = rl_tokens.to(dtype=prefix_embs.dtype) + rl_pos
        x = torch.cat([prefix_tokens, rl_tokens], dim=1)

        if mask is not None:
            mask = mask.to(device=prefix_embs.device, dtype=torch.bool)
            rl_mask = torch.ones(
                batch_size,
                1,
                device=prefix_embs.device,
                dtype=torch.bool,
            )
            mask = torch.cat([mask, rl_mask], dim=1)

        for layer in self.layers:
            x = layer(x, mask=mask)
        return x[:, -1:]


class RLTTokenDecoder(nn.Module):
    """Autoregressively reconstruct VLA prefix embeddings."""

    def __init__(
        self,
        *,
        input_dim: int = 2048,
        embed_dim: int = 2048,
        prefix_seq_len: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        sdpa_backend: str = "auto",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.prefix_seq_len = int(prefix_seq_len)

        self.teacher_input_proj = (
            nn.Linear(self.input_dim, self.embed_dim) if self.input_dim != self.embed_dim else nn.Identity()
        )
        self.decoder_pos_enc = nn.Parameter(sinusoidal_pe_init(self.prefix_seq_len, self.embed_dim))
        self.layers = nn.ModuleList(
            [
                RLTSelfAttentionLayer(
                    self.embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout_rate=dropout_rate,
                    sdpa_backend=sdpa_backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(self.embed_dim, self.input_dim)

    def forward(
        self,
        rl_tokens: torch.Tensor,
        target_embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_seq_len = target_embeddings.shape[1]
        if target_seq_len > self.prefix_seq_len:
            raise ValueError(
                f"target sequence length {target_seq_len} exceeds configured prefix_seq_len {self.prefix_seq_len}."
            )

        frozen_targets = target_embeddings.detach().to(
            device=rl_tokens.device,
            dtype=rl_tokens.dtype,
        )
        shifted_targets = frozen_targets[:, :-1]
        if mask is not None:
            shifted_targets = shifted_targets.masked_fill(
                ~mask[:, :-1].to(device=shifted_targets.device, dtype=torch.bool).unsqueeze(-1),
                0,
            )

        shifted_targets = self.teacher_input_proj(shifted_targets)
        decoder_inputs = torch.cat([rl_tokens, shifted_targets], dim=1)
        decoder_inputs = decoder_inputs + self.decoder_pos_enc[:target_seq_len].to(
            device=decoder_inputs.device,
            dtype=decoder_inputs.dtype,
        )

        # Boolean MultiheadAttention masks use True for disallowed positions.
        causal_mask = torch.triu(
            torch.ones(
                target_seq_len,
                target_seq_len,
                device=decoder_inputs.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        decoder_input_mask = None
        if mask is not None:
            start_mask = torch.ones(
                mask.shape[0],
                1,
                device=decoder_inputs.device,
                dtype=torch.bool,
            )
            decoder_input_mask = torch.cat(
                [
                    start_mask,
                    mask[:, :-1].to(
                        device=decoder_inputs.device,
                        dtype=torch.bool,
                    ),
                ],
                dim=1,
            )

        x = decoder_inputs
        for layer in self.layers:
            x = layer(x, mask=decoder_input_mask, attn_mask=causal_mask)
        return self.output_proj(x)


class RLTTokenTransformer(nn.Module):
    """RLT encoder with an autoregressive reconstruction objective.

    The single RL token produces a flattened z_rl feature of ``embed_dim``.
    """

    def __init__(
        self,
        *,
        input_dim: int = 2048,
        embed_dim: int = 2048,
        prefix_seq_len: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        sdpa_backend: str = "auto",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.prefix_seq_len = int(prefix_seq_len)

        common_kwargs = {
            "input_dim": self.input_dim,
            "embed_dim": self.embed_dim,
            "prefix_seq_len": self.prefix_seq_len,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "dropout_rate": dropout_rate,
            "sdpa_backend": normalize_rlt_sdpa_backend(sdpa_backend),
        }
        self.encoder = RLTTokenEncoder(**common_kwargs)
        self.decoder = RLTTokenDecoder(**common_kwargs)

    def configure_sdpa_backend(self, value: str) -> None:
        """Select representation attention kernels without replacing parameters."""
        value = normalize_rlt_sdpa_backend(value)
        for module in self.modules():
            if isinstance(module, RLTSelfAttentionLayer):
                module.sdpa_backend = value

    @property
    def z_dim(self) -> int:
        return self.embed_dim

    def encode(self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(prefix_embs, mask)

    def encode_flat(self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encode(prefix_embs, mask).reshape(prefix_embs.shape[0], -1)

    def decode(
        self,
        rl_tokens: torch.Tensor,
        target_embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decoder(rl_tokens, target_embeddings, mask)

    def reconstruct(
        self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frozen_prefix = prefix_embs.detach()
        rl_tokens = self.encode(frozen_prefix, mask)
        reconstructed = self.decode(rl_tokens, frozen_prefix, mask)
        return reconstructed, rl_tokens

    def loss(
        self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reconstructed, rl_tokens = self.reconstruct(prefix_embs, mask)
        target = prefix_embs.detach().to(dtype=torch.float32)
        reconstructed = reconstructed.to(dtype=torch.float32)
        sq_error = torch.square(reconstructed - target)

        if mask is not None:
            mask_expanded = mask.to(device=sq_error.device, dtype=sq_error.dtype)[..., None]
            sq_error = sq_error * mask_expanded
            denom = torch.clamp(mask_expanded.sum() * prefix_embs.shape[-1], min=1.0)
            mse = sq_error.sum() / denom
            per_sample = sq_error.sum(dim=(1, 2)) / (mask_expanded.sum(dim=(1, 2)) * prefix_embs.shape[-1]).clamp_min(
                1.0
            )
        else:
            mse = sq_error.mean()
            per_sample = sq_error.mean(dim=(1, 2))

        return mse, {
            "mse": mse,
            "mse_per_sample": per_sample,
            "z_rl": rl_tokens.reshape(prefix_embs.shape[0], -1),
        }

    def forward(
        self, prefix_embs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.loss(prefix_embs, mask)
