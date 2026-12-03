"""U1 Qwen3 decoder with separate text and visual readouts of its untied LM head."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from phyai.layers.attention.paged import PagedAttention, PagedAttnCtx
from phyai.layers.layer_norm import RMSNorm
from phyai.layers.linear import ReplicatedLinear
from phyai.layers.rotary_embedding import RotaryEmbedding
from phyai.layers.transformer_block import TransformerBlock
from phyai.layers.vocab_embedding import VocabParallelEmbedding
from phyai.models.xiaomi_u1.configuration_u1 import U1Config
from phyai.parallel.state import default_mesh


@dataclass(frozen=True, kw_only=True)
class U1AttentionContext(PagedAttnCtx):
    causal: bool


class U1Attention(nn.Module):
    """Select the causal or fully visible paged layer for this ScanAR pass."""

    def __init__(self, causal: PagedAttention) -> None:
        super().__init__()
        self.causal = causal
        self.full = PagedAttention(
            causal.num_heads,
            causal.head_dim,
            num_kv_heads=causal.num_kv_heads,
            layer_id=causal.layer_id,
            causal=False,
            kernel_role=causal.kernel_role,
            backend=causal.backend,
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: U1AttentionContext
    ) -> torch.Tensor:
        attention = self.causal if ctx.causal else self.full
        return attention(q, k, v, ctx)


class U1ForCausalLM(nn.Module):
    """Run the backbone once on packed tokens using the runner's ScanAR visibility plan."""

    def __init__(
        self,
        config: U1Config,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str,
        attention_backend: str = "flashinfer",
    ) -> None:
        super().__init__()
        if default_mesh().replica_world_size != 1:
            raise ValueError("U1 inference currently requires one rank per replica.")
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            padding_multiple=1,
            params_dtype=dtype,
            device=device,
            prefix="model.embed_tokens",
        )
        self.rope = RotaryEmbedding(
            config.head_dim,
            config.max_position_embeddings,
            rope_theta=config.rope_theta,
            device=device,
        )
        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            layer = TransformerBlock(
                config.hidden_size,
                config.num_attention_heads,
                config.intermediate_size,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                layer_idx=i,
                attn_kind="paged",
                attn_backend=attention_backend,
                attn_bias=config.attention_bias,
                attn_qk_norm=True,
                rope=self.rope,
                precompute_rope=True,
                norm_eps=config.rms_norm_eps,
                norm_cast_before_affine=True,
                mlp_cast_before_multiply=True,
                params_dtype=dtype,
                device=device,
                prefix=f"model.layers.{i}",
            )
            layer.attn = U1Attention(layer.attn)
            self.layers.append(layer)
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            device=device,
            cast_before_affine=True,
            prefix="model.norm",
        )
        self.lm_head = ReplicatedLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            params_dtype=dtype,
            device=device,
            prefix="lm_head",
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        ctx: U1AttentionContext,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rope.get_cos_sin(position_ids)
        cos, sin = cos.to(hidden.dtype), sin.to(hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, cos=cos, sin=sin, attn_ctx=ctx)
        return self.norm(hidden)

    def project_text(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.lm_head.weight[: self.config.visual_token_offset])

    def project_visual(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.lm_head.weight[self.config.visual_token_offset :])
