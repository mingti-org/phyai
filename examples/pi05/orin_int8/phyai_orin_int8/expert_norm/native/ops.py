"""Preallocated, forward-only stage42 launch API; see NUMERIC_CONTRACT.md."""

from __future__ import annotations

import math
import struct
from typing import Optional, Tuple

import torch

from .kernels import _norm_quant_kernel


_ROWS = 10
_COLS = 1024


def _check_tensor(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
    if tensor.device != device or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on the same CUDA device as x")
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous strided tensor")


def _byte_range(tensor):
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _check_aliases(readers, writers):
    """Reject shared-vector races and overlapping outputs using only metadata."""
    read_ranges = {name: _byte_range(t) for name, t in readers.items()}
    write_ranges = {name: _byte_range(t) for name, t in writers.items()}
    items = list(write_ranges.items())
    for index, (name, (start, end)) in enumerate(items):
        for other, (other_start, other_end) in items[index + 1 :]:
            if start < other_end and other_start < end:
                raise ValueError(f"outputs {name} and {other} must not overlap")
        for other, (other_start, other_end) in read_ranges.items():
            if start >= other_end or other_start >= end:
                continue
            exact = (start, end) == (other_start, other_end)
            row_local = (name == "residual_out" and other in ("residual", "x")) or (
                name == "normalized_out" and other == "x"
            )
            if not (exact and row_local):
                raise ValueError(f"unsafe overlap between {name} and {other}")


def launch(
    x: torch.Tensor,
    modulation: torch.Tensor,
    q: torch.Tensor,
    scales: torch.Tensor,
    gate_out: torch.Tensor,
    normalized_out: Optional[torch.Tensor],
    *,
    eps: float = 1e-6,
    residual: Optional[torch.Tensor] = None,
    residual_gate: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    num_warps: int = 4,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Enqueue one fused kernel and return the supplied five output buffers.

    Returns (q, scales, gate_out, normalized_out, residual_out). With residual
    set, x is the branch and residual_out receives the BF16 addcmul result.
    normalized_out=None skips only its store, preserving BF16 quant rounding.
    All outputs are caller-allocated; this function does not synchronize.
    """
    if type(num_warps) is not int or num_warps != 4:
        raise ValueError("stage42 requires num_warps=4 for the reference RMS sum")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a positive finite Python float or int")
    try:
        eps = struct.unpack("f", struct.pack("f", eps))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("eps must be representable as positive finite fp32") from exc
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be representable as positive finite fp32")
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    device = x.device
    _check_tensor("x", x, (_ROWS, _COLS), torch.bfloat16, device)
    # FP32 modulation also follows the reference's fp32 load and BF16 gate cast.
    if not isinstance(modulation, torch.Tensor):
        raise TypeError("modulation must be a torch.Tensor")
    if modulation.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("modulation must have dtype torch.bfloat16 or torch.float32")
    _check_tensor("modulation", modulation, (1, 3 * _COLS), modulation.dtype, device)
    _check_tensor("q", q, (_ROWS, _COLS), torch.int8, device)
    _check_tensor("scales", scales, (_ROWS,), torch.float32, device)
    _check_tensor("gate_out", gate_out, (1, _COLS), torch.bfloat16, device)
    readers = {"x": x, "modulation": modulation}
    writers = {"q": q, "scales": scales, "gate_out": gate_out}
    if normalized_out is not None:
        _check_tensor(
            "normalized_out", normalized_out, (_ROWS, _COLS), torch.bfloat16, device
        )
        writers["normalized_out"] = normalized_out
    if residual is None:
        if residual_gate is not None or residual_out is not None:
            raise ValueError("residual_gate and residual_out require residual")
    else:
        _check_tensor("residual", residual, (_ROWS, _COLS), torch.bfloat16, device)
        _check_tensor(
            "residual_gate", residual_gate, (1, _COLS), torch.bfloat16, device
        )
        _check_tensor(
            "residual_out", residual_out, (_ROWS, _COLS), torch.bfloat16, device
        )
        readers.update(residual=residual, residual_gate=residual_gate)
        writers["residual_out"] = residual_out
    _check_aliases(readers, writers)

    # None pointers occur only in constexpr-eliminated branches. Match reference
    # runtime n_cols/eps arguments rather than specializing the RMS expression.
    with torch.cuda.device(device):
        _norm_quant_kernel[(_ROWS,)](
            x,
            modulation,
            q,
            scales,
            gate_out,
            normalized_out,
            residual,
            residual_gate,
            residual_out,
            x.stride(0),
            _COLS if normalized_out is None else normalized_out.stride(0),
            _COLS,
            eps,
            BLOCK_SIZE=_COLS,
            WITH_RESIDUAL=residual is not None,
            WRITE_NORMALIZED=normalized_out is not None,
            num_warps=4,
            enable_fp_fusion=True,
        )
    return q, scales, gate_out, normalized_out, residual_out
