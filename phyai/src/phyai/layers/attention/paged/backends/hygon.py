"""Hygon Extend Attention and SDPA over token-paged KV caches."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from phyai.layers.attention.paged.base import (
    PagedAttentionLayerProto,
    PagedAttnCtx,
    PagedAttnMetadata,
    PagedAttnPlanHandle,
)
from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend


@dataclass(frozen=True)
class HygonPagedPlan(PagedAttnPlanHandle):
    page_indices: torch.Tensor
    visible: torch.Tensor


@dataclass(frozen=True)
class HygonExtendPlan(PagedAttnPlanHandle):
    cu_q: torch.Tensor
    prefix_indptr: torch.Tensor
    prefix_indices: torch.Tensor
    tail_indices: torch.Tensor
    mask_indptr: torch.Tensor
    mask: torch.Tensor
    valid_rows: torch.Tensor
    max_num_tokens: int


class HygonPagedBackend(SdpaPagedBackend):
    """Run fused prefill when available, with stable replay buffers."""

    name = "hygon"

    def __init__(self, runner=None, *, use_extend: bool = True) -> None:
        super().__init__(runner)
        self._graph_limits: tuple[int, int, int, torch.device] | None = None
        self._extend = None
        if use_extend:
            try:
                from phyai_kernel.aiter.attention import prepare_extend_paged

                self._extend = prepare_extend_paged()
            except (ImportError, OSError):
                pass

    def init_cuda_graph_state(
        self,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_paged_kv_indices: int,
        device: torch.device,
        params_dtype: torch.dtype,
        layer_proto: PagedAttentionLayerProto,
    ) -> None:
        super().init_cuda_graph_state(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_paged_kv_indices=max_paged_kv_indices,
            device=device,
            params_dtype=params_dtype,
            layer_proto=layer_proto,
        )
        self._graph_limits = (
            max_batch_size,
            max_num_tokens,
            max_paged_kv_indices,
            device,
        )
        if params_dtype != torch.bfloat16 or layer_proto.head_dim != 256:
            self._extend = None

    @staticmethod
    def _new_extend_plan(
        batch: int, tokens: int, pages: int, device: torch.device
    ) -> HygonExtendPlan:
        return HygonExtendPlan(
            cu_q=torch.empty(batch + 1, dtype=torch.int32, device=device),
            prefix_indptr=torch.empty(batch + 1, dtype=torch.int32, device=device),
            prefix_indices=torch.empty(max(1, pages), dtype=torch.int32, device=device),
            tail_indices=torch.empty(tokens, dtype=torch.long, device=device),
            mask_indptr=torch.empty(batch + 1, dtype=torch.int32, device=device),
            mask=torch.empty(
                tokens * max(tokens, pages), dtype=torch.bool, device=device
            ),
            valid_rows=torch.empty(tokens, dtype=torch.bool, device=device),
            max_num_tokens=tokens,
        )

    def init_forward_metadata(self, meta: PagedAttnMetadata) -> PagedAttnPlanHandle:
        if self._extend is None or not meta.mode.is_prefill():
            return super().init_forward_metadata(meta)
        indices = meta.paged_kv_indices
        assert indices is not None
        plan = self._new_extend_plan(
            meta.batch_size,
            meta.num_query_tokens,
            indices.numel(),
            indices.device,
        )
        self._stage_extend(plan, meta)
        return plan

    def init_capture_metadata(
        self, seed_meta: PagedAttnMetadata
    ) -> PagedAttnPlanHandle:
        if self._graph_limits is None:
            raise RuntimeError("Initialize Hygon paged attention before capture.")
        batch, tokens, pages, device = self._graph_limits
        if self._extend is not None and seed_meta.mode.is_prefill():
            plan = self._new_extend_plan(batch, tokens, pages, device)
        else:
            shape = (tokens, max(1, pages))
            plan = HygonPagedPlan(
                page_indices=torch.zeros(shape[1], dtype=torch.long, device=device),
                visible=torch.zeros(shape, dtype=torch.bool, device=device),
            )
        self.replay_metadata(plan, seed_meta)
        return plan

    def _stage_extend(self, plan: HygonExtendPlan, meta: PagedAttnMetadata) -> None:
        q_offsets, kv_offsets = self._offsets(meta)
        indices = meta.paged_kv_indices
        assert indices is not None and self._layer_proto is not None
        if (
            len(q_offsets) != plan.cu_q.numel()
            or q_offsets[-1] > plan.max_num_tokens
            or kv_offsets[-1] > plan.prefix_indices.numel()
        ):
            raise ValueError(
                "Paged attention request exceeds the Extend Attention plan."
            )

        spans = tuple(
            (qe - qs, ke - ks)
            for qs, qe, ks, ke in zip(
                q_offsets, q_offsets[1:], kv_offsets, kv_offsets[1:]
            )
        )
        prefix_ptr = [0, *accumulate(max(kv - q, 0) for q, kv in spans)]
        mask_ptr = [0, *accumulate(q * max(q, kv) for q, kv in spans)]
        causal = self._layer_proto.causal
        for batch, (q_len, kv_len) in enumerate(spans):
            qs, qe = q_offsets[batch : batch + 2]
            ks, ke = kv_offsets[batch : batch + 2]
            prefix_len = max(kv_len - q_len, 0)
            tail_len = kv_len - prefix_len
            plan.prefix_indices[prefix_ptr[batch] : prefix_ptr[batch + 1]].copy_(
                indices[ks : ks + prefix_len]
            )
            plan.tail_indices[qs : qs + tail_len].copy_(indices[ks + prefix_len : ke])
            plan.tail_indices[qs + tail_len : qe].zero_()
            if q_len == 0:
                continue
            # Extend Attention reads the prefix without a mask and the tail
            # through a packed mask. Left-align real tail slots so valid rows
            # see a finite score in the first tile, even for padded queries.
            tail_mask = plan.mask[mask_ptr[batch] : mask_ptr[batch + 1]].view(
                q_len, prefix_len + q_len
            )[:, prefix_len:]
            tail_mask[:, tail_len:].zero_()
            if causal:
                tail_mask[:, :tail_len].fill_(True).tril_(min(kv_len - q_len, 0))
            else:
                tail_mask[:, :tail_len].fill_(True)
            valid_start = (
                q_len if kv_len == 0 else max(q_len - kv_len, 0) if causal else 0
            )
            plan.valid_rows[qs : qs + valid_start].fill_(False)
            plan.valid_rows[qs + valid_start : qe].fill_(True)

        assert meta.cu_seqlens_q is not None
        plan.cu_q.copy_(meta.cu_seqlens_q)
        for buffer, offsets in (
            (plan.prefix_indptr, prefix_ptr),
            (plan.mask_indptr, mask_ptr),
        ):
            buffer.copy_(
                torch.tensor(offsets, dtype=buffer.dtype, device=buffer.device)
            )

    def replay_metadata(
        self, plan: PagedAttnPlanHandle, replay_meta: PagedAttnMetadata
    ) -> None:
        if isinstance(plan, HygonExtendPlan):
            self._stage_extend(plan, replay_meta)
            return
        if not isinstance(plan, HygonPagedPlan):
            raise TypeError("Hygon paged replay requires a HygonPagedPlan.")
        q_offsets, kv_offsets = self._offsets(replay_meta)
        indices = replay_meta.paged_kv_indices
        assert indices is not None and self._layer_proto is not None
        n_q, n_kv = q_offsets[-1], kv_offsets[-1]
        if n_q > plan.visible.size(0) or n_kv > plan.page_indices.numel():
            raise ValueError("Paged attention request exceeds the capture capacity.")
        plan.page_indices.zero_()
        plan.page_indices[:n_kv].copy_(indices)
        plan.visible.zero_()
        for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], kv_offsets, kv_offsets[1:]):
            if qe == qs or ke == ks:
                continue
            region = plan.visible[qs:qe, ks:ke]
            if self._layer_proto.causal:
                # Align queries to the end of their KV sequence, as in eager SDPA.
                region.copy_(torch.ones_like(region).tril_(ke - ks - (qe - qs)))
            else:
                region.fill_(True)

    def forward(
        self,
        layer: PagedAttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: PagedAttnCtx,
    ) -> torch.Tensor:
        plan = ctx.plan
        if not isinstance(plan, (HygonPagedPlan, HygonExtendPlan)):
            with sdpa_kernel(SDPBackend.MATH):
                return super().forward(layer, q, k, v, ctx)
        if ctx.mode.is_idle():
            return q.new_zeros(q.shape)
        if ctx.kv_pool.page_size != 1:
            raise NotImplementedError("Hygon paged attention supports page_size=1.")
        ctx.kv_pool.write_kv(layer.layer_id, ctx.write_indices, k, v)
        if q.shape[0] == 0:
            return torch.empty_like(q)
        if isinstance(plan, HygonExtendPlan):
            assert self._extend is not None
            keys, values = ctx.kv_pool.gather_kv(
                layer.layer_id, plan.tail_indices[: q.shape[0]]
            )
            output = self._extend(
                q.contiguous(),
                keys,
                values,
                ctx.kv_pool.k_buffer(layer.layer_id),
                ctx.kv_pool.v_buffer(layer.layer_id),
                plan.cu_q,
                plan.prefix_indptr,
                plan.prefix_indices,
                plan.mask,
                plan.mask_indptr,
                plan.max_num_tokens,
                layer.scale,
            )
            return output.masked_fill(~plan.valid_rows[: q.shape[0], None, None], 0)
        keys, values = ctx.kv_pool.gather_kv(layer.layer_id, plan.page_indices)
        with torch.autocast(q.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            output = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                keys.transpose(0, 1).unsqueeze(0),
                values.transpose(0, 1).unsqueeze(0),
                attn_mask=plan.visible[: q.shape[0]],
                scale=layer.scale,
                enable_gqa=layer.num_heads != layer.num_kv_heads,
            )
        return output.squeeze(0).transpose(0, 1)
