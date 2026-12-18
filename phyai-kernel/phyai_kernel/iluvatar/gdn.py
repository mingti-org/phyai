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

from phyai_kernel.iluvatar._library import load as _load
from phyai_kernel.iluvatar.gdn_triton import chunk_gated_delta_rule_triton

_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_RECURRENT_PREFILL_THRESHOLD = 32


def _dtype_code(tensor: torch.Tensor, name: str) -> int:
    code = _DTYPE.get(tensor.dtype)
    if code is None:
        raise TypeError(
            f"iluvatar GDN {name} supports fp16, bf16, and fp32, got {tensor.dtype}"
        )
    return code


def _optional_ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    if tensor is None:
        return ctypes.c_void_p()
    return ctypes.c_void_p(tensor.data_ptr())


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
    """Run fused recurrent Gated DeltaNet over padded 4D or ragged 3D inputs."""
    ragged = cu_seqlens is not None
    if ragged:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("Ragged GDN expects 3D q, k, v tensors.")
        total_tokens, num_k_heads, head_k_dim = q.shape
        num_v_heads, head_v_dim = v.shape[1], v.shape[2]
        batch_size = cu_seqlens.shape[0] - 1
        seq_len = 0
        out_shape = (total_tokens, num_v_heads, head_v_dim)
    else:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("Padded GDN expects 4D q, k, v tensors.")
        batch_size, seq_len, num_k_heads, head_k_dim = q.shape
        num_v_heads, head_v_dim = v.shape[2], v.shape[3]
        out_shape = (batch_size, seq_len, num_v_heads, head_v_dim)

    if scale is None:
        scale = 1.0 / math.sqrt(head_k_dim)

    io_dtype = _dtype_code(q, "q")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("iluvatar GDN requires q, k, and v to have the same dtype.")
    gate_dtype = _dtype_code(a, "a")
    if b.dtype != a.dtype:
        b = b.to(a.dtype)
    if a_log.dtype != torch.float32:
        raise ValueError(f"iluvatar GDN a_log must be float32, got {a_log.dtype}.")
    dt_bias_dtype = _dtype_code(dt_bias, "dt_bias")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    a_log_c = a_log.contiguous()
    dt_bias_c = dt_bias.contiguous()

    if output is not None:
        out = output
        out_buf = out if out.is_contiguous() else torch.empty_like(v_c)
    else:
        out = torch.empty(out_shape, device=q.device, dtype=q.dtype)
        out_buf = out

    state_c = initial_state.contiguous() if initial_state is not None else None
    out_state_buf = None
    if output_state is not None:
        if output_state.is_contiguous():
            out_state_buf = output_state
        else:
            out_state_buf = torch.empty_like(
                output_state, memory_format=torch.contiguous_format
            )
            if (
                state_c is not None
                and output_state.data_ptr() == initial_state.data_ptr()
            ):
                out_state_buf.copy_(state_c)

    cu_c = (
        cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
        if ragged
        else None
    )
    in_idx_c = (
        state_indices.to(device=q.device, dtype=torch.int32).contiguous()
        if state_indices is not None
        else None
    )
    out_idx_c = (
        output_state_indices.to(device=q.device, dtype=torch.int32).contiguous()
        if output_state_indices is not None
        else None
    )

    if batch_size > 0 and (ragged or seq_len > 0):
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
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            float(scale),
            1 if use_qk_l2norm else 0,
            float(l2norm_eps),
            io_dtype,
            gate_dtype,
            dt_bias_dtype,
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
    """Run Gated DeltaNet prefill over padded 4D or ragged 3D inputs."""
    _dtype_code(q, "q")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("iluvatar GDN requires q, k, and v to have the same dtype.")
    _dtype_code(a, "a")
    _dtype_code(b, "b")
    if a_log.dtype != torch.float32:
        raise ValueError(f"iluvatar GDN a_log must be float32, got {a_log.dtype}.")
    _dtype_code(dt_bias, "dt_bias")

    head_k_dim = q.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(head_k_dim)

    if cu_seqlens is not None:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("Ragged GDN prefill expects 3D q, k, v tensors.")
        total_tokens = q.shape[0]
        if (
            total_tokens <= _RECURRENT_PREFILL_THRESHOLD
            or cu_seqlens.shape[0] <= 1
            or head_k_dim > 256
        ):
            return fused_recurrent_gated_delta_rule(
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
    else:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("Padded GDN prefill expects 4D q, k, v tensors.")
        seq_len = q.shape[1]
        if seq_len == 0:
            out = output if output is not None else torch.empty_like(v)
            if output_state is not None:
                if initial_state is not None:
                    output_state.copy_(initial_state)
                else:
                    output_state.zero_()
            return out, output_state
        if seq_len <= _RECURRENT_PREFILL_THRESHOLD or head_k_dim > 256:
            return fused_recurrent_gated_delta_rule(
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
                use_qk_l2norm=use_qk_l2norm,
                l2norm_eps=l2norm_eps,
            )

    return chunk_gated_delta_rule_triton(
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
