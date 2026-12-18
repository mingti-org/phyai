"""Iluvatar activations: gated activations and exact-rounding T5 GELU.

``silu_and_mul`` / ``gelu_and_mul`` / ``gelu_tanh_and_mul`` compute
``act(x[..., :d]) * x[..., d:]`` via ``csrc/gated_activation.cu``.
``t5_gelu`` computes Wan/T5's tanh GELU with exact half-precision rounding via
``csrc/t5_gelu.cu``.
"""

from __future__ import annotations

import ctypes

import torch

from phyai_kernel.iluvatar._library import load as _load

_SILU = 0
_GELU = 1
_GELU_TANH = 2
_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_HALF_DTYPE = {torch.float16: 0, torch.bfloat16: 1}
_MAX_VIEW_RANK = 16


def _gated(kind: int, x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2:
        raise ValueError(f"gated activation needs an even last dim, got {x.shape[-1]}")
    dtype = _DTYPE.get(x.dtype)
    if dtype is None:
        raise TypeError(
            f"gated activation supports fp16, bf16, and fp32, got {x.dtype}"
        )
    flat = x.contiguous().view(-1, x.shape[-1])
    half = flat.shape[-1] // 2
    out = torch.empty(flat.shape[0], half, dtype=x.dtype, device=x.device)
    if flat.shape[0] == 0 or half == 0:
        return out.view(*x.shape[:-1], half)
    status = _load().phyai_iluvatar_gated_activation(
        flat.data_ptr(),
        out.data_ptr(),
        flat.shape[0],
        half,
        flat.stride(0),
        kind,
        dtype,
        torch.cuda.current_stream(x.device).cuda_stream,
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
        raise RuntimeError("t5_gelu input and output must not overlap")

    stream = torch.cuda.current_stream(x.device).cuda_stream
    if x.is_contiguous():
        status = _load().phyai_iluvatar_t5_gelu_contig(
            src_base, dst_base, numel, dtype, stream
        )
    elif len(sizes) <= _MAX_VIEW_RANK:
        rank = len(sizes)
        c_sizes = (ctypes.c_longlong * rank)(*sizes)
        c_strides = (ctypes.c_longlong * rank)(*strides)
        status = _load().phyai_iluvatar_t5_gelu_strided(
            src_base, dst_base, numel, rank, c_sizes, c_strides, dtype, stream
        )
    else:
        contig = x.contiguous()
        status = _load().phyai_iluvatar_t5_gelu_contig(
            contig.data_ptr(), dst_base, numel, dtype, stream
        )
    if status != 0:
        raise RuntimeError(f"Iluvatar t5_gelu failed with status {status}")
    return out


__all__ = ["gelu_and_mul", "gelu_tanh_and_mul", "silu_and_mul", "t5_gelu"]
