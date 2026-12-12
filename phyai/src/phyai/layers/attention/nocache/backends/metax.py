"""Cacheless prefill with the MACA build of FlashAttention."""

import torch

from phyai.layers.attention.nocache.base import (
    AttentionLayerProto,
    AttnCtx,
)
from phyai.layers.attention.nocache.backends.sdpa import SdpaAttentionBackend


class MetaXAttentionBackend(SdpaAttentionBackend):
    name = "metax"

    def forward(
        self,
        layer: AttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: AttnCtx,
    ) -> torch.Tensor:
        if ctx.mode.is_idle() or ctx.layout.is_padded():
            return super().forward(layer, q, k, v, ctx)

        from flash_attn import flash_attn_varlen_func

        cu_q = ctx.cu_seqlens_q
        if cu_q is None:
            raise ValueError("MetaX ragged attention requires query offsets")
        cu_kv = ctx.cu_seqlens_kv if ctx.cu_seqlens_kv is not None else cu_q
        # ponytail: Total packed tokens safely bound each sequence without a
        # graph-time host sync. The runner can pass smaller bounds if needed.
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q.to(device=q.device, dtype=torch.int32).contiguous(),
            cu_kv.to(device=q.device, dtype=torch.int32).contiguous(),
            q.shape[0],
            k.shape[0],
            softmax_scale=layer.scale,
            causal=layer.causal,
        )

    def _forward_padded(self, layer, q, k, v, ctx):
        if (
            ctx.mask is not None
            or ctx.attn_bias is not None
            or not torch.backends.cuda.flash_sdp_enabled()
        ):
            return super()._forward_padded(layer, q, k, v, ctx)

        from flash_attn import flash_attn_func

        return flash_attn_func(q, k, v, softmax_scale=layer.scale, causal=layer.causal)
