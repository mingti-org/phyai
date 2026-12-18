"""Iluvatar ixinfer paged-KV backend for the unified paged attention stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from phyai.layers.attention.paged.base import (
    PagedAttentionBackend,
    PagedAttentionLayerProto,
    PagedAttnCtx,
    PagedAttnMetadata,
    PagedAttnPlanHandle,
)

if TYPE_CHECKING:
    from phyai.runtime.model_runner import ModelRunner


@dataclass
class IluvatarPagedPlan(PagedAttnPlanHandle):
    """The backend's static metadata buffers plus the live batch size.

    The tensors stay at the addresses allocated in ``init_cuda_graph_state``.
    ``batch`` changes when a smaller prefix bucket is planned into the same
    buffers; ``forward`` slices with it. A captured graph freezes that slice.
    """

    cu_seqlens_q: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    batch: int


class IluvatarPagedBackend(PagedAttentionBackend):
    """Paged-KV attention through Iluvatar ixinfer FMHA.

    ixinfer is CoreX's own library. This backend feeds it the same paged
    layout aiter's CK prefill reads.
    """

    name = "iluvatar"

    def __init__(self, runner: "ModelRunner | None" = None) -> None:
        del runner
        from phyai.kernel.library import library_available

        if not library_available("iluvatar"):
            raise ImportError(
                "backend='iluvatar' (paged) but the Iluvatar attention "
                "library is not available. It ships with the CoreX toolkit."
            )
        from phyai_kernel.iluvatar.attention import PagePackState, batch_prefill_paged

        self._prefill = batch_prefill_paged
        # Page-size-1 packs are reused across calls that only rewrite a
        # subset of slots. Metadata updates and the expert loop drop it.
        self._pack_state = PagePackState()
        self._cu_q_buf: torch.Tensor | None = None
        self._kv_indptr_buf: torch.Tensor | None = None
        self._kv_indices_buf: torch.Tensor | None = None
        self._last_page_len_buf: torch.Tensor | None = None
        self._max_seqlen_q = 0
        self._max_seqlen_kv = 0

    def reset_pack_cache(self) -> None:
        """Drop packed pages whose unwritten slots are about to change."""

        self._pack_state.invalidate()

    def supports_capture(self) -> bool:
        # Page-size-1 packs and intra-capture refreshes run as native CUDA
        # kernels on the active stream and stay graph-capture safe.
        return True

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
        del params_dtype, layer_proto
        if self._cu_q_buf is not None:
            max_batch_cap = self._cu_q_buf.numel() - 1
            max_idx_cap = self._kv_indices_buf.numel()
            if (
                max_batch_size > max_batch_cap
                or max_num_tokens > self._max_seqlen_q
                or max_paged_kv_indices > max_idx_cap
            ):
                raise ValueError(
                    "IluvatarPagedBackend static buffers already initialized with "
                    f"capacity (batch={max_batch_cap}, tokens={self._max_seqlen_q}, "
                    f"kv_indices={max_idx_cap}); requested "
                    f"(batch={max_batch_size}, tokens={max_num_tokens}, "
                    f"kv_indices={max_paged_kv_indices})."
                )
            return
        self._max_seqlen_q = int(max_num_tokens)
        self._max_seqlen_kv = int(max_paged_kv_indices)
        self._cu_q_buf = torch.zeros(
            max_batch_size + 1, dtype=torch.int32, device=device
        )
        self._kv_indptr_buf = torch.zeros(
            max_batch_size + 1, dtype=torch.int32, device=device
        )
        self._kv_indices_buf = torch.zeros(
            max_paged_kv_indices, dtype=torch.int32, device=device
        )
        self._last_page_len_buf = torch.zeros(
            max_batch_size, dtype=torch.int32, device=device
        )

    def _copy_into_static_buffers(self, meta: PagedAttnMetadata) -> int:
        if (
            meta.cu_seqlens_q is None
            or meta.paged_kv_indptr is None
            or meta.paged_kv_indices is None
        ):
            raise ValueError(
                "IluvatarPagedBackend plan requires cu_seqlens_q, paged_kv_indptr, "
                "and paged_kv_indices on PagedAttnMetadata."
            )
        batch = meta.cu_seqlens_q.numel() - 1
        max_batch = self._cu_q_buf.numel() - 1
        if batch < 0 or batch > max_batch:
            raise ValueError(
                f"IluvatarPagedBackend batch {batch} exceeds static capacity {max_batch}."
            )
        indices = meta.paged_kv_indices
        max_indices = self._kv_indices_buf.numel()
        if indices.numel() > max_indices:
            raise ValueError(
                f"IluvatarPagedBackend paged_kv_indices length {indices.numel()} "
                f"exceeds static capacity {max_indices}."
            )
        self._cu_q_buf[: batch + 1].copy_(meta.cu_seqlens_q)
        self._kv_indptr_buf[: batch + 1].copy_(meta.paged_kv_indptr)
        if indices.numel() > 0:
            self._kv_indices_buf[: indices.numel()].copy_(indices)
        if meta.paged_kv_last_page_len is None:
            self._last_page_len_buf[:batch].fill_(1)
        else:
            self._last_page_len_buf[:batch].copy_(meta.paged_kv_last_page_len)
        if batch < max_batch:
            # Pad trailing entries with zero-length slices so CUDA Graphs
            # captured at a larger batch replay smaller batches cleanly without
            # any host-device synchronization.
            tail = max_batch - batch
            self._cu_q_buf[batch + 1 :].copy_(
                self._cu_q_buf[batch : batch + 1].expand(tail)
            )
            self._kv_indptr_buf[batch + 1 :].copy_(
                self._kv_indptr_buf[batch : batch + 1].expand(tail)
            )
            self._last_page_len_buf[batch:].zero_()
        return batch

    def init_forward_metadata(self, meta: PagedAttnMetadata) -> IluvatarPagedPlan:
        self._pack_state.invalidate()
        if self._cu_q_buf is None:
            raise RuntimeError(
                "IluvatarPagedBackend not initialized — call "
                "init_cuda_graph_state(...) before planning."
            )
        batch = self._copy_into_static_buffers(meta)
        return IluvatarPagedPlan(
            cu_seqlens_q=self._cu_q_buf,
            paged_kv_indptr=self._kv_indptr_buf,
            paged_kv_indices=self._kv_indices_buf,
            paged_kv_last_page_len=self._last_page_len_buf,
            batch=batch,
        )

    def replay_metadata(
        self, plan: PagedAttnPlanHandle, replay_meta: PagedAttnMetadata
    ) -> None:
        self._pack_state.invalidate()
        if not isinstance(plan, IluvatarPagedPlan):
            raise TypeError("iluvatar paged replay requires an IluvatarPagedPlan")
        if replay_meta.cu_seqlens_q is None:
            raise ValueError("iluvatar paged replay requires cu_seqlens_q")
        batch = replay_meta.cu_seqlens_q.numel() - 1
        capacity = plan.cu_seqlens_q.numel() - 1
        if batch > capacity:
            raise ValueError(
                f"iluvatar paged replay batch {batch} exceeds the captured "
                f"capacity {capacity}"
            )
        self._copy_into_static_buffers(replay_meta)
        plan.batch = batch

    def forward(
        self,
        layer: PagedAttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: PagedAttnCtx,
    ) -> torch.Tensor:
        if ctx.mode.is_idle():
            return q.new_zeros(q.shape)
        plan = ctx.plan
        if not isinstance(plan, IluvatarPagedPlan):
            raise TypeError(
                f"IluvatarPagedBackend expected ctx.plan: IluvatarPagedPlan, "
                f"got {type(plan).__name__}."
            )
        k_cache, v_cache = ctx.kv_pool.kv_buffer(layer.layer_id)
        batch = plan.batch
        if (
            k_cache.shape[1] == 1
            and k_cache.is_contiguous()
            and v_cache.is_contiguous()
            and k.dtype == k_cache.dtype
            and v.dtype == v_cache.dtype
        ):
            return self._prefill(
                q,
                k_cache,
                v_cache,
                plan.cu_seqlens_q[: batch + 1],
                plan.paged_kv_indptr[: batch + 1],
                plan.paged_kv_indices,
                plan.paged_kv_last_page_len[:batch],
                self._max_seqlen_q,
                self._max_seqlen_kv,
                softmax_scale=layer.scale,
                causal=layer.causal,
                pack_state=self._pack_state,
                pack_key=layer.layer_id,
                dirty_slots=ctx.write_indices,
                new_k=k,
                new_v=v,
            )
        ctx.kv_pool.write_kv(layer.layer_id, ctx.write_indices, k, v)
        return self._prefill(
            q,
            k_cache,
            v_cache,
            plan.cu_seqlens_q[: batch + 1],
            plan.paged_kv_indptr[: batch + 1],
            plan.paged_kv_indices,
            plan.paged_kv_last_page_len[:batch],
            self._max_seqlen_q,
            self._max_seqlen_kv,
            softmax_scale=layer.scale,
            causal=layer.causal,
            pack_state=self._pack_state,
            pack_key=layer.layer_id,
            dirty_slots=ctx.write_indices,
        )


__all__ = ["IluvatarPagedBackend", "IluvatarPagedPlan"]
