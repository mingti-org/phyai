"""Compact math SDPA for LingBot V2 Action attention."""

from __future__ import annotations

import torch

from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend, SdpaPagedPlan
from phyai.layers.attention.paged.base import PagedAttentionLayerProto, PagedAttnCtx


class ActionSdpaBackend(SdpaPagedBackend):
    """Fold each group of four Action query heads into one row dimension."""

    def forward(
        self,
        layer: PagedAttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: PagedAttnCtx,
    ) -> torch.Tensor:
        plan = ctx.plan
        pool = ctx.kv_pool
        if (
            ctx.mode.is_idle()
            or not isinstance(plan, SdpaPagedPlan)
            or plan.q_offsets != (0, 50)
            or len(plan.kv_offsets) != 2
            or plan.kv_offsets[1] <= 50
            or plan.masks != (None,)
            or layer.causal
            or q.shape != (50, 32, 128)
            or k.shape != (50, 8, 128)
            or v.shape != k.shape
            or not q.is_cuda
            or not (q.dtype == k.dtype == v.dtype == pool.dtype == torch.float32)
            or pool.page_size != 1
            or not torch.backends.cuda.math_sdp_enabled()
        ):
            return super().forward(layer, q, k, v, ctx)

        pool.write_kv(layer.layer_id, ctx.write_indices, k, v)
        keys, values = pool.gather_kv(layer.layer_id, plan.indices)
        # Each query row has its own softmax; folding does not mix query heads.
        query = q.transpose(0, 1).reshape(1, 8, 200, 128)
        with torch.autocast("cuda", enabled=False):
            result, _ = torch.ops.aten._scaled_dot_product_attention_math(
                query,
                keys.transpose(0, 1).unsqueeze(0),
                values.transpose(0, 1).unsqueeze(0),
                scale=layer.scale,
            )
        return result.reshape(32, 50, 128).transpose(0, 1).contiguous()
