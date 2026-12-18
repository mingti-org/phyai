"""Iluvatar ixinfer cacheless attention backend (ragged varlen and padded)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from phyai.layers.attention.mask import causal_block_mask
from phyai.layers.attention.nocache.base import (
    AttentionBackend,
    AttentionLayerProto,
    AttnCtx,
    AttnMetadata,
    AttnPlanHandle,
)

if TYPE_CHECKING:
    from phyai.runtime.model_runner import ModelRunner


def _as_4d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor
    return tensor.reshape((1,) * (4 - tensor.ndim) + tuple(tensor.shape))


@dataclass(frozen=True)
class IluvatarAttentionPlan(AttnPlanHandle):
    """Empty plan handle — ixinfer cacheless FMHA needs no per-step plan."""


class IluvatarAttentionBackend(AttentionBackend):
    """Cacheless attention through Iluvatar ixinfer FMHA.

    Ragged (3-D varlen) calls dispatch to ``cuinferFmhaFwdFunc`` and padded
    (4-D) calls dispatch to ``cuinferFmhaFwdFp16UnpadEQLenFuncV2``. Both paths
    avoid host syncs and are CUDA-graph capture safe.
    """

    name = "iluvatar"

    def __init__(self, runner: "ModelRunner | None" = None) -> None:
        del runner
        from phyai.kernel.library import library_available

        if not library_available("iluvatar"):
            raise ImportError(
                "backend='iluvatar' (attention) but the Iluvatar attention "
                "library is not available. It ships with the CoreX toolkit."
            )
        from phyai_kernel.iluvatar.attention import (
            batch_prefill_padded,
            batch_prefill_ragged,
        )

        self._padded = batch_prefill_padded
        self._ragged = batch_prefill_ragged

    def supports_capture(self) -> bool:
        return True

    def init_forward_metadata(self, meta: AttnMetadata) -> IluvatarAttentionPlan:
        del meta
        return IluvatarAttentionPlan()

    def forward(
        self,
        layer: AttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: AttnCtx,
    ) -> torch.Tensor:
        if ctx.mode.is_idle():
            return q.new_zeros(q.shape)
        if ctx.layout.is_padded():
            return self._forward_padded(layer, q, k, v, ctx)
        if ctx.attn_bias is not None:
            raise ValueError("additive attention bias requires the padded layout")
        return self._forward_ragged(layer, q, k, v, ctx)

    def _forward_ragged(
        self,
        layer: AttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: AttnCtx,
    ) -> torch.Tensor:
        cu_q = ctx.cu_seqlens_q
        if cu_q is None:
            raise ValueError(
                "IluvatarAttentionBackend ragged forward requires ctx.cu_seqlens_q."
            )
        cu_kv = ctx.cu_seqlens_kv if ctx.cu_seqlens_kv is not None else cu_q
        # Total packed tokens safely bound each sequence without a host sync.
        return self._ragged(
            q,
            k,
            v,
            cu_q,
            cu_kv,
            q.shape[0],
            k.shape[0],
            softmax_scale=layer.scale,
            causal=layer.causal,
            sliding_window=layer.sliding_window,
            logits_soft_cap=layer.logits_soft_cap,
        )

    def _forward_padded(
        self,
        layer: AttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: AttnCtx,
    ) -> torch.Tensor:
        B, S_q = q.shape[0], q.shape[1]
        S_kv = k.shape[1]
        dense_mask = None
        if ctx.mask is not None:
            dense_mask = ctx.mask.dense(
                S_q,
                S_kv,
                B,
                q.device,
                causal=layer.causal,
                sliding_window=layer.sliding_window,
            )
        if ctx.attn_bias is not None:
            if dense_mask is None and (
                layer.causal or layer.sliding_window is not None
            ):
                dense_mask = causal_block_mask(
                    S_q,
                    S_kv,
                    q.device,
                    causal=layer.causal,
                    sliding_window=layer.sliding_window,
                )
            bias = _as_4d(ctx.attn_bias)
            combined = (
                bias
                if dense_mask is None
                else bias.masked_fill(~_as_4d(dense_mask), float("-inf"))
            )
            return self._padded(
                q,
                k,
                v,
                softmax_scale=layer.scale,
                causal=False,
                mask=combined,
                logits_soft_cap=layer.logits_soft_cap,
            )
        if dense_mask is not None:
            return self._padded(
                q,
                k,
                v,
                softmax_scale=layer.scale,
                causal=False,
                mask=_as_4d(dense_mask),
                logits_soft_cap=layer.logits_soft_cap,
            )
        return self._padded(
            q,
            k,
            v,
            softmax_scale=layer.scale,
            causal=layer.causal,
            sliding_window=layer.sliding_window,
            logits_soft_cap=layer.logits_soft_cap,
        )


__all__ = ["IluvatarAttentionBackend", "IluvatarAttentionPlan"]
