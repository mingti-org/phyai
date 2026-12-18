"""Iluvatar dense BF16/FP16 GEMM helpers.

On Iluvatar GPU / CoreX, ixblas TCU GEMMs whose reduction dimension ``K`` is not a
multiple of 32 (such as SigLIP SO400M ``fc2`` with ``K=4304``) fall back to
slow Split-K kernels (~3x slower). Zero-padding ``K`` up to a multiple of 32
restores fast non-split-K TCU tiles while preserving exact inner products.
"""

from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F

# Cache padded weights per layer keyed by (data_ptr, _version, shape, dtype, device).
# WeakKeyDictionary automatically drops entries when a layer is garbage-collected.
_KPAD_CACHE: weakref.WeakKeyDictionary[
    object,
    tuple[int, int, tuple[int, ...], torch.dtype, torch.device, torch.Tensor],
] = weakref.WeakKeyDictionary()


def clear_kpad_cache() -> None:
    """Release cached K-padded weight copies."""
    _KPAD_CACHE.clear()


def _padded_weight(layer: object, weight: torch.Tensor, pad: int) -> torch.Tensor:
    key = (
        weight.data_ptr(),
        weight._version,
        tuple(weight.shape),
        weight.dtype,
        weight.device,
    )
    try:
        cached = _KPAD_CACHE.get(layer)
    except TypeError:
        cached = None
    if cached is not None and cached[:5] == key:
        return cached[5]
    w_pad = F.pad(weight, (0, pad)).contiguous()
    if not torch.cuda.is_current_stream_capturing():
        try:
            _KPAD_CACHE[layer] = (*key, w_pad)
        except TypeError:
            pass
    return w_pad


def linear_kpad32(
    layer: object, x: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Run ``F.linear`` with ``K`` zero-padded to a multiple of 32."""
    weight = layer.weight
    k = int(weight.shape[-1])
    rem = k & 31
    if rem == 0:
        return F.linear(x, weight, bias)
    pad = 32 - rem
    w_pad = _padded_weight(layer, weight, pad)
    x_pad = F.pad(x, (0, pad))
    return F.linear(x_pad, w_pad, bias)


__all__ = ["clear_kpad_cache", "linear_kpad32"]
