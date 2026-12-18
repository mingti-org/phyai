"""Iluvatar Gated DeltaNet (GDN) prefill (Triton) and decode (CUDA) kernels.

- ``fused_recurrent_gated_delta_rule``: native Iluvatar CUDA recurrent kernel
  for decode (including state-pool ``state_indices`` / ``-1`` inactive slots
  and CUDA Graph capture) and very short sequences.
- ``chunk_gated_delta_rule``: self-contained Triton chunked WY prefill under
  ``phyai_kernel.iluvatar.gdn_triton`` with portable Triton math (no NVIDIA
  PTX inline assembly and no dependency on upstream ``flash-linear-attention``).
"""

from __future__ import annotations

import ctypes
import math

import torch

from phyai_kernel.iluvatar._gdn import (
    DTYPE,
    INT_MAX,
    checked_offsets,
    prepare_buffers,
    slot_indices,
)
from phyai_kernel.iluvatar._library import load as _load
from phyai_kernel.iluvatar.gdn_triton import chunk_gated_delta_rule_triton

_RECURRENT_PREFILL_THRESHOLD = 32


def _optional_ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    if tensor is None:
        return ctypes.c_void_p()
    return ctypes.c_void_p(tensor.data_ptr())


def _unique_destinations(
    inputs: torch.Tensor | None,
    destinations: torch.Tensor,
    input_rows: int,
    output_rows: int,
) -> torch.Tensor:
    """On each replay the first active sequence owns a contested slot."""
    batch = destinations.numel()
    order = torch.arange(batch, device=destinations.device, dtype=torch.int32)
    valid = (destinations >= 0) & (destinations < output_rows)
    if inputs is not None:
        valid &= (inputs >= 0) & (inputs < input_rows)
    slots = torch.where(valid, destinations, output_rows).long()
    owners = order.new_full((output_rows + 1,), batch)
    owners.scatter_reduce_(0, slots, order, reduce="amin")
    return torch.where(valid & (owners[slots] == order), destinations, -1)


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run recurrent GDN. Invalid input slots or device offsets produce zeros
    without updating state. Invalid output slots skip only state writeback.
    For duplicate destinations only the first active sequence writes state.
    """
    batch_size, out, out_buf = prepare_buffers(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        initial_state,
        output_state,
        output,
        cu_seqlens,
        state_indices,
        output_state_indices,
    )
    ragged = cu_seqlens is not None
    num_k_heads, head_k_dim = q.shape[-2:]
    num_v_heads, head_v_dim = v.shape[-2:]
    seq_len = 0 if ragged else q.shape[1]
    if batch_size == 0 or (q.numel() == 0 and output_state is None):
        if ragged and cu_seqlens.is_cpu:
            checked_offsets(cu_seqlens, 0, cu_seqlens.device, torch.int32)
        return out, output_state
    if batch_size * num_v_heads > INT_MAX or head_v_dim > INT_MAX:
        raise ValueError("GDN recurrent launch exceeds int32 indexing")
    cu_c = None
    if ragged:
        cu_c = checked_offsets(cu_seqlens, q.shape[0], q.device, torch.int32)
        out_buf.zero_()

    if scale is None:
        scale = 1.0 / math.sqrt(head_k_dim)

    if b.dtype != a.dtype:
        common_gate_dtype = torch.promote_types(a.dtype, b.dtype)
        a = a.to(common_gate_dtype)
        b = b.to(common_gate_dtype)

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    a_log_c = a_log.contiguous()
    dt_bias_c = dt_bias.contiguous()

    state_c = initial_state.contiguous() if initial_state is not None else None
    out_state_buf = output_state.contiguous() if output_state is not None else None
    in_idx_c = slot_indices(state_indices, q.device)
    out_idx_c = slot_indices(output_state_indices, q.device)
    destinations = out_idx_c if out_idx_c is not None else in_idx_c
    if batch_size > 1 and out_state_buf is not None and destinations is not None:
        out_idx_c = _unique_destinations(
            in_idx_c,
            destinations,
            INT_MAX if state_c is None else state_c.shape[0],
            out_state_buf.shape[0],
        )

    if (
        state_c is not None
        and out_state_buf is not None
        and state_c.untyped_storage().data_ptr()
        == out_state_buf.untyped_storage().data_ptr()
    ):
        s_lo = state_c.data_ptr()
        s_hi = s_lo + state_c.numel() * state_c.element_size()
        o_lo = out_state_buf.data_ptr()
        o_hi = o_lo + out_state_buf.numel() * out_state_buf.element_size()
        overlaps = not (s_hi <= o_lo or o_hi <= s_lo)
        if overlaps and in_idx_c is not None and batch_size > 1:
            # Snapshot the selected rows, not the entire pool: even a losing
            # writer still needs the original input to compute its token.
            rows = state_c.shape[0]
            state_c = state_c.index_select(0, in_idx_c.clamp(0, rows - 1).long())
            in_idx_c = torch.where(
                (in_idx_c >= 0) & (in_idx_c < rows),
                torch.arange(batch_size, device=q.device, dtype=torch.int32),
                -1,
            )
        elif overlaps and (s_lo != o_lo or output_state_indices is not None):
            state_c = state_c.clone()

    with torch.cuda.device(q.device):
        status = _load().phyai_iluvatar_gdn_recurrent(
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            a_c.data_ptr(),
            b_c.data_ptr(),
            a_log_c.data_ptr(),
            dt_bias_c.data_ptr(),
            _optional_ptr(state_c),
            _optional_ptr(out_state_buf),
            out_buf.data_ptr(),
            _optional_ptr(cu_c),
            _optional_ptr(in_idx_c),
            _optional_ptr(out_idx_c),
            batch_size,
            seq_len,
            INT_MAX if state_c is None else state_c.shape[0],
            0 if out_state_buf is None else out_state_buf.shape[0],
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            float(scale),
            1 if use_qk_l2norm else 0,
            float(l2norm_eps),
            DTYPE[q.dtype],
            DTYPE[a.dtype],
            DTYPE[dt_bias.dtype],
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    if status != 0:
        raise RuntimeError(f"iluvatar gdn_recurrent failed with status {status}")

    if out_buf is not out:
        out.copy_(out_buf)
    if output_state is not None and out_state_buf is not output_state:
        output_state.copy_(out_state_buf)
    return out, output_state


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run prefill. Invalid device offsets yield zeros and leave state untouched."""
    if q.ndim not in (3, 4):
        raise ValueError("GDN expects a 3D or 4D query.")
    run = (
        fused_recurrent_gated_delta_rule
        if q.shape[-3] <= _RECURRENT_PREFILL_THRESHOLD
        else chunk_gated_delta_rule_triton
    )
    return run(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_state=output_state,
        output=output,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
    )


__all__ = ["chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"]
