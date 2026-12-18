"""Iluvatar RoPE (full and partial rotary_dim <= head_dim).

The kernel is the CUDA source in ``csrc/rope.cu``. It rotates Q and K with
the packed ``(max_pos, rotary_dim)`` cache: the first half is cos, the
second half is sin. Dimensions ``[rotary_dim, head_dim)`` pass through
unchanged when ``rotary_dim < head_dim``.
"""

from __future__ import annotations

import torch

from phyai_kernel.iluvatar._library import load as _load

_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


def _row_strided(x: torch.Tensor, tokens: int, width: int) -> tuple[torch.Tensor, int]:
    """Return a row-contiguous view and its token stride without copying QKV slices."""
    if x.ndim == 2 and x.shape == (tokens, width) and x.stride(1) == 1:
        return x, int(x.stride(0))
    if (
        x.ndim == 3
        and x.shape[0] == tokens
        and x.shape[1] * x.shape[2] == width
        and x.stride(2) == 1
        and (x.shape[1] == 1 or x.stride(1) == x.shape[2])
    ):
        return x, int(x.stride(0))
    flat = x.contiguous().view(tokens, width)
    return flat, width


def _rotate(
    x: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    interleave: bool,
) -> torch.Tensor:
    tokens = positions.shape[0]
    if x.shape[0] != tokens:
        raise ValueError(f"x rows {x.shape[0]} != positions {tokens}")
    if x.shape[-1] % head_dim:
        raise ValueError(
            f"last dim {x.shape[-1]} is not a multiple of head_dim {head_dim}"
        )
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError(
            f"rotary_dim {rotary_dim} must be an even positive integer <= head_dim {head_dim}"
        )
    dtype = _DTYPE.get(x.dtype)
    if dtype is None:
        raise TypeError(f"rope supports fp16, bf16, and fp32, got {x.dtype}")
    n_heads = x.shape[-1] // head_dim
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if tokens == 0 or n_heads == 0:
        return out
    cache_rows = int(cache.shape[0])
    if cache_rows <= 0:
        raise ValueError("cos_sin_cache must be non-empty when tokens > 0")
    flat, x_stride = _row_strided(x, tokens, n_heads * head_dim)
    dest = out.view(tokens, n_heads * head_dim)
    positions = positions.to(device=x.device, dtype=torch.int64).contiguous()
    status = _load().phyai_iluvatar_rope(
        flat.data_ptr(),
        dest.data_ptr(),
        positions.data_ptr(),
        cache.data_ptr(),
        tokens,
        n_heads,
        head_dim,
        rotary_dim,
        cache_rows,
        x_stride,
        cache.stride(0),
        int(interleave),
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar rope failed with status {status}")
    return out


def rope_cached(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_dim: int,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate flat ``q (tokens, Hq * D)`` and ``k (tokens, Hk * D)`` at ``positions``.

    ``interleave`` selects pair rotation (GPT-J). Otherwise the two halves
    of the rotary slice are rotated (NeoX), which is what Gemma and Qwen use.
    Supports both full (``rotary_dim == head_dim``) and partial
    (``rotary_dim < head_dim``) rotary embeddings.
    """

    cache = cos_sin_cache
    if cache.ndim != 2:
        raise ValueError(
            f"cos_sin_cache must be 2-D (max_pos, rotary_dim), got {tuple(cache.shape)}"
        )
    if cache.dtype != torch.float32:
        cache = cache.float()
    cache = cache.contiguous()
    rotary_dim = int(cache.shape[-1])
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError(
            f"cos_sin_cache width {rotary_dim} must be an even integer in (0, {head_dim}]"
        )
    if q.dtype == k.dtype and q.device == k.device and q.dtype in _DTYPE:
        tokens = positions.shape[0]
        if q.shape[0] != tokens:
            raise ValueError(f"q rows {q.shape[0]} != positions {tokens}")
        if k.shape[0] != tokens:
            raise ValueError(f"k rows {k.shape[0]} != positions {tokens}")
        if q.shape[-1] % head_dim:
            raise ValueError(
                f"q last dim {q.shape[-1]} is not a multiple of head_dim {head_dim}"
            )
        if k.shape[-1] % head_dim:
            raise ValueError(
                f"k last dim {k.shape[-1]} is not a multiple of head_dim {head_dim}"
            )
        n_q_heads = q.shape[-1] // head_dim
        n_k_heads = k.shape[-1] // head_dim
        q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
        if tokens == 0 or (n_q_heads == 0 and n_k_heads == 0):
            return q_out, k_out
        cache_rows = int(cache.shape[0])
        if cache_rows <= 0:
            raise ValueError("cos_sin_cache must be non-empty when tokens > 0")
        q_flat, q_stride = _row_strided(q, tokens, n_q_heads * head_dim)
        k_flat, k_stride = _row_strided(k, tokens, n_k_heads * head_dim)
        q_dest = q_out.view(tokens, n_q_heads * head_dim)
        k_dest = k_out.view(tokens, n_k_heads * head_dim)
        pos_i64 = positions.to(device=q.device, dtype=torch.int64).contiguous()
        status = _load().phyai_iluvatar_rope_qk(
            q_flat.data_ptr(),
            q_dest.data_ptr(),
            k_flat.data_ptr(),
            k_dest.data_ptr(),
            pos_i64.data_ptr(),
            cache.data_ptr(),
            tokens,
            n_q_heads,
            n_k_heads,
            head_dim,
            rotary_dim,
            cache_rows,
            q_stride,
            k_stride,
            cache.stride(0),
            int(interleave),
            _DTYPE[q.dtype],
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        if status != 0:
            raise RuntimeError(f"iluvatar rope_qk failed with status {status}")
        return q_out, k_out
    return (
        _rotate(q, positions, cache, head_dim, rotary_dim, interleave),
        _rotate(k, positions, cache, head_dim, rotary_dim, interleave),
    )


__all__ = ["rope_cached"]
