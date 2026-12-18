"""Iluvatar activations: gated activations and exact-rounding T5 GELU.

``silu_and_mul`` / ``gelu_and_mul`` / ``gelu_tanh_and_mul`` compute
``act(x[..., :d]) * x[..., d:]`` via ``csrc/gated_activation.cu``.
``t5_gelu`` computes Wan/T5's tanh GELU with exact half-precision rounding via
``csrc/t5_gelu.cu``.
"""

from __future__ import annotations

import ctypes
import math
from bisect import bisect_right

import torch

from phyai_kernel.iluvatar._library import launch_on_device, load as _load

_SILU = 0
_GELU = 1
_GELU_TANH = 2
_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_HALF_DTYPE = {torch.float16: 0, torch.bfloat16: 1}
_MAX_VIEW_RANK = 16


def _gated(kind: int, x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    if width % 2:
        raise ValueError(f"gated activation needs an even last dim, got {width}")
    dtype = _DTYPE.get(x.dtype)
    if dtype is None:
        raise TypeError(
            f"gated activation supports fp16, bf16, and fp32, got {x.dtype}"
        )
    half = width // 2
    if x.numel() == 0:
        return torch.empty(*x.shape[:-1], half, dtype=x.dtype, device=x.device)
    flat = x.contiguous().view(-1, width)
    out = torch.empty(flat.shape[0], half, dtype=x.dtype, device=x.device)
    status = launch_on_device(
        x.device,
        _load().phyai_iluvatar_gated_activation,
        flat.data_ptr(),
        out.data_ptr(),
        flat.shape[0],
        half,
        flat.stride(0),
        kind,
        dtype,
    )
    if status != 0:
        raise RuntimeError(f"Iluvatar gated activation failed with status {status}")
    return out.view(*x.shape[:-1], half)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    return _gated(_SILU, x)


def gelu_and_mul(x: torch.Tensor) -> torch.Tensor:
    return _gated(_GELU, x)


def gelu_tanh_and_mul(x: torch.Tensor) -> torch.Tensor:
    return _gated(_GELU_TANH, x)


def _collapse_view(x: torch.Tensor) -> tuple[list[int], list[int]]:
    """Collapse contiguous adjacent dims in minor-first order for strided indexing."""
    sizes: list[int] = []
    strides: list[int] = []
    for axis in range(x.ndim - 1, -1, -1):
        size = int(x.size(axis))
        stride = int(x.stride(axis))
        if stride < 0:
            raise RuntimeError("t5_gelu requires nonnegative strides")
        if size == 1:
            continue
        if sizes and strides[-1] * sizes[-1] == stride:
            sizes[-1] *= size
        else:
            sizes.append(size)
            strides.append(stride)
    if not sizes:
        return [1], [0]
    return sizes, strides


def _normalize_overlap_dims(
    sizes: list[int], strides: list[int], elem_bytes: int
) -> list[tuple[int, int]]:
    """Combine dims producing equivalent byte offsets before overlap testing.

    Merges identical byte strides ``(s, n1) + (s, n2) -> (s, n1 + n2 - 1)`` and
    collapses harmonic/contiguous chains where ``cur_s % prev_s == 0`` and
    ``cur_s <= prev_s * prev_n`` into one dense range.
    """
    merged: dict[int, int] = {}
    for sz, st in zip(sizes, strides):
        if sz > 1 and st > 0:
            sb = st * elem_bytes
            merged[sb] = merged.get(sb, 1) + (sz - 1)
    if not merged:
        return []
    asc = sorted(merged.items())
    collapsed: list[tuple[int, int]] = []
    for sb, sz in asc:
        if collapsed:
            prev_sb, prev_sz = collapsed[-1]
            if sb % prev_sb == 0 and sb <= prev_sb * prev_sz:
                collapsed[-1] = (prev_sb, prev_sz + (sz - 1) * (sb // prev_sb))
                continue
        collapsed.append((sb, sz))
    collapsed.reverse()
    return collapsed


def _exact_overlap_fallback(
    dims: list[tuple[int, int]],
    elem_bytes: int,
    dst_lo: int,
    dst_hi: int,
) -> bool:
    """Conclusive overlap check when bounded symbolic search hits its budget."""
    # Keep the bounded suffix on the host so validation never synchronizes a
    # capturing stream. Each outer offset needs only one binary search.
    inner_limit = 1 << 16
    split = len(dims)
    inner_prod = 1
    while split > 0 and inner_prod * dims[split - 1][1] <= inner_limit:
        split -= 1
        inner_prod *= dims[split][1]

    inner = [0]
    for sb, sz in dims[split:]:
        inner = [
            base + step
            for base in inner
            for step in range(0, min(sz * sb, dst_hi - base), sb)
        ]
    inner.sort()

    inner_span = inner[-1] + elem_bytes
    outer_dims = dims[:split]
    outer_suffix = [inner_span] * (len(outer_dims) + 1)
    for i in range(len(outer_dims) - 1, -1, -1):
        sb, sz = outer_dims[i]
        outer_suffix[i] = outer_suffix[i + 1] + (sz - 1) * sb

    def _scan_outer(depth: int, base: int) -> bool:
        lo = dst_lo - base
        hi = dst_hi - base
        if hi <= 0 or lo >= outer_suffix[depth]:
            return False
        if depth == len(outer_dims):
            i = bisect_right(inner, lo - elem_bytes)
            return i < len(inner) and inner[i] < hi
        sb, sz = outer_dims[depth]
        rem = outer_suffix[depth + 1]
        k_min = max(0, (lo - rem + sb) // sb)
        k_max = min(sz - 1, (hi - 1) // sb)
        for k in range(k_min, k_max + 1):
            if _scan_outer(depth + 1, base + k * sb):
                return True
        return False

    return _scan_outer(0, 0)


def _strided_view_overlaps_interval(
    sizes: list[int],
    strides: list[int],
    elem_bytes: int,
    dst_lo: int,
    dst_hi: int,
) -> bool:
    """Return True if any accessed element of ``(sizes, strides)`` intersects ``[dst_lo, dst_hi)``."""
    dims = _normalize_overlap_dims(sizes, strides, elem_bytes)
    n_dims = len(dims)
    suffix_span = [elem_bytes] * (n_dims + 1)
    suffix_gcd = [0] * (n_dims + 1)
    for i in range(n_dims - 1, -1, -1):
        stride_b, sz = dims[i]
        suffix_span[i] = suffix_span[i + 1] + (sz - 1) * stride_b
        suffix_gcd[i] = math.gcd(stride_b, suffix_gcd[i + 1])

    budget = 4096
    exhausted = False
    memo: set[tuple[int, int, int]] = set()

    def _intersects(depth: int, lo: int, hi: int) -> bool:
        nonlocal budget, exhausted
        span = suffix_span[depth]
        if hi <= 0 or lo >= span:
            return False
        # Both offset 0 and offset (span - elem_bytes) are always reachable.
        if lo < elem_bytes or hi > span - elem_bytes:
            return True
        if depth == n_dims:
            return True
        g = suffix_gcd[depth]
        if g > elem_bytes:
            first_m = max(0, (lo - elem_bytes + g) // g)
            if first_m * g >= hi:
                return False
        key = (depth, lo, hi)
        if key in memo:
            return False
        budget -= 1
        if budget < 0:
            exhausted = True
            return False
        stride_b, sz = dims[depth]
        inner_span = suffix_span[depth + 1]
        k_min = max(0, (lo - inner_span + stride_b) // stride_b)
        k_max = min(sz - 1, (hi - 1) // stride_b)
        for k in range(k_min, k_max + 1):
            off = k * stride_b
            if _intersects(depth + 1, lo - off, hi - off):
                return True
            if exhausted:
                return False
        memo.add(key)
        return False

    if _intersects(0, dst_lo, dst_hi):
        return True
    if exhausted:
        return _exact_overlap_fallback(dims, elem_bytes, dst_lo, dst_hi)
    return False


def t5_gelu(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Apply Wan/T5's tanh GELU to a CUDA float16 or bfloat16 tensor.

    Matches PyTorch eager half-precision rounding bit-for-bit, supports
    contiguous and arbitrary strided views, and accepts an optional contiguous
    non-overlapping ``out`` buffer.
    """
    if not x.is_cuda:
        raise RuntimeError("t5_gelu requires CUDA tensors")
    dtype = _HALF_DTYPE.get(x.dtype)
    if dtype is None:
        raise RuntimeError(f"t5_gelu supports float16 and bfloat16, got {x.dtype}")

    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    else:
        if not out.is_cuda or out.device != x.device:
            raise RuntimeError("t5_gelu output must be on the same CUDA device")
        if out.dtype != x.dtype or out.shape != x.shape:
            raise RuntimeError("t5_gelu output must match input shape and dtype")
        if not out.is_contiguous():
            raise RuntimeError("t5_gelu output must be contiguous")

    numel = x.numel()
    if numel == 0:
        return out

    sizes, strides = _collapse_view(x)
    src_base = x.data_ptr()
    dst_base = out.data_ptr()
    elem_bytes = x.element_size()
    src_span = elem_bytes * (1 + sum((s - 1) * st for s, st in zip(sizes, strides)))
    dst_span = elem_bytes * numel
    if not (src_base + src_span <= dst_base or dst_base + dst_span <= src_base):
        if _strided_view_overlaps_interval(
            sizes,
            strides,
            elem_bytes,
            dst_base - src_base,
            dst_base + dst_span - src_base,
        ):
            raise RuntimeError("t5_gelu input and output must not overlap")

    if x.is_contiguous():
        status = launch_on_device(
            x.device,
            _load().phyai_iluvatar_t5_gelu_contig,
            src_base,
            dst_base,
            numel,
            dtype,
        )
    elif len(sizes) <= _MAX_VIEW_RANK:
        rank = len(sizes)
        c_sizes = (ctypes.c_longlong * rank)(*sizes)
        c_strides = (ctypes.c_longlong * rank)(*strides)
        status = launch_on_device(
            x.device,
            _load().phyai_iluvatar_t5_gelu_strided,
            src_base,
            dst_base,
            numel,
            rank,
            c_sizes,
            c_strides,
            dtype,
        )
    else:
        contig = x.contiguous()
        status = launch_on_device(
            x.device,
            _load().phyai_iluvatar_t5_gelu_contig,
            contig.data_ptr(),
            dst_base,
            numel,
            dtype,
        )
    if status != 0:
        raise RuntimeError(f"Iluvatar t5_gelu failed with status {status}")
    return out


__all__ = ["gelu_and_mul", "gelu_tanh_and_mul", "silu_and_mul", "t5_gelu"]
