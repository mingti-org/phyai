"""Graph-owned workspace for LingBot V2 State math SDPA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend, SdpaPagedPlan
from phyai.layers.attention.paged.base import (
    PagedAttentionLayerProto,
    PagedAttnCtx,
    PagedAttnMetadata,
    PagedAttnPlanHandle,
)


# Other KV lengths retain upstream SDPA until the packing tradeoff is measured.
_PACKED_KV_LENGTHS = (229, 230, 232, 233, 234, 238)


@triton.jit
def _pack_state_kv(
    keys,
    values,
    indices,
    keys_out,
    values_out,
    LENGTH: tl.constexpr,
    SLOTS: tl.constexpr,
):
    head = tl.program_id(0)
    token = tl.program_id(1) * 8 + tl.arange(0, 8)
    channel = tl.arange(0, 128)
    valid = token < LENGTH
    slot = tl.load(indices + token, mask=valid, other=0).to(tl.int64)
    in_bounds = (slot >= 0) & (slot < SLOTS)
    tl.device_assert(~valid | in_bounds, "State KV slot index out of range")
    source = (slot[:, None] * 8 + head) * 128 + channel[None, :]
    load_mask = (valid & in_bounds)[:, None]
    k = tl.load(keys + source, mask=load_mask, other=0)
    v = tl.load(values + source, mask=load_mask, other=0)
    for replica in tl.static_range(4):
        dest = ((head * 4 + replica) * LENGTH + token[:, None]) * 128 + channel[None, :]
        tl.store(keys_out + dest, k, mask=valid[:, None])
        tl.store(values_out + dest, v, mask=valid[:, None])


@dataclass(frozen=True)
class _StateWorkspacePlan(SdpaPagedPlan):
    workspace: torch.Tensor


class StateWorkspaceSdpaBackend(SdpaPagedBackend):
    """Use one private packed K/V pair for sequential layers on the State stream."""

    def with_workspace(
        self, plan: SdpaPagedPlan, stream: torch.cuda.Stream
    ) -> SdpaPagedPlan:
        if (
            plan.q_offsets != (0, 1)
            or len(plan.kv_offsets) != 2
            or plan.kv_offsets[1] not in _PACKED_KV_LENGTHS
            or plan.masks != (None,)
        ):
            return plan
        length = plan.kv_offsets[1]
        # Warmup and capture both write this storage on the owning State stream.
        with torch.cuda.stream(stream):
            workspace = torch.empty(
                (2, 1, 32, length, 128), device=plan.indices.device, dtype=torch.float32
            )
        return _StateWorkspacePlan(
            plan.q_offsets, plan.kv_offsets, plan.indices, plan.masks, workspace
        )

    def replay_metadata(
        self, plan: PagedAttnPlanHandle, replay_meta: PagedAttnMetadata
    ) -> None:
        super().replay_metadata(plan, replay_meta)
        if isinstance(plan, _StateWorkspacePlan):
            # A graph can launch on a caller stream other than its capture stream.
            plan.workspace.record_stream(
                torch.cuda.current_stream(plan.workspace.device)
            )

    def forward(
        self,
        layer: PagedAttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: PagedAttnCtx,
    ) -> torch.Tensor:
        plan = ctx.plan
        if (
            not isinstance(plan, _StateWorkspacePlan)
            or ctx.mode.is_idle()
            or layer.causal
            or q.shape != (1, 32, 128)
            or k.shape != (1, 8, 128)
            or v.shape != k.shape
            or not (q.dtype == k.dtype == v.dtype == torch.float32)
            or not torch.backends.cuda.math_sdp_enabled()
        ):
            return super().forward(layer, q, k, v, ctx)

        pool = ctx.kv_pool
        keys, values = pool.kv_buffer(layer.layer_id)
        if not keys.is_contiguous() or not values.is_contiguous():
            return super().forward(layer, q, k, v, ctx)
        pool.write_kv(layer.layer_id, ctx.write_indices, k, v)
        keys_out, values_out = plan.workspace.unbind(0)
        length = plan.kv_offsets[1]
        # Refresh every slot; Action still reads the canonical cache directly.
        _pack_state_kv[(8, triton.cdiv(length, 8))](
            keys,
            values,
            plan.indices,
            keys_out,
            values_out,
            length,
            keys.shape[0],
            num_warps=4,
            debug=True,
        )
        with torch.autocast("cuda", enabled=False):
            result, _ = torch.ops.aten._scaled_dot_product_attention_math(
                q.transpose(0, 1).unsqueeze(0),
                keys_out,
                values_out,
                scale=layer.scale,
            )
        return result.transpose(1, 2).reshape_as(q).contiguous()
