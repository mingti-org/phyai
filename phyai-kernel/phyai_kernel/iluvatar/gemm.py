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
    tuple[int, int | None, tuple[int, ...], torch.dtype, torch.device, torch.Tensor],
] = weakref.WeakKeyDictionary()


def clear_kpad_cache() -> None:
    """Release cached K-padded weight copies.

    Destroy dependent CUDA Graphs first and recapture them before replay.
    Clearing detaches existing buffers from in-place refreshes.
    """
    _KPAD_CACHE.clear()


def _weight_key(
    weight: torch.Tensor,
) -> tuple[int, int | None, tuple[int, ...], torch.dtype, torch.device]:
    return (
        weight.data_ptr(),
        None if weight.is_inference() else weight._version,
        tuple(weight.shape),
        weight.dtype,
        weight.device,
    )


def _refresh_padded_buffer(w_pad: torch.Tensor, weight: torch.Tensor, k: int) -> None:
    with torch.inference_mode(False), torch.no_grad():
        w_pad[..., :k].copy_(weight)
        w_pad[..., k:].zero_()


def _alloc_padded_weight(weight: torch.Tensor, pad: int) -> torch.Tensor:
    k = int(weight.shape[-1])
    with torch.inference_mode(False), torch.no_grad():
        w_pad = torch.empty(
            (*weight.shape[:-1], k + pad), dtype=weight.dtype, device=weight.device
        )
        w_pad[..., :k].copy_(weight)
        w_pad[..., k:].zero_()
    return w_pad


def refresh_kpad_weights(layer: object) -> None:
    """Refresh the cached copy in place so warm CUDA Graphs keep the same address.

    The loader calls this via ``post_load()``. After direct in-place updates
    to ``layer.weight``, call it explicitly before replay. Replay does not
    run the eager version check.
    """
    try:
        cached = _KPAD_CACHE.get(layer)
    except TypeError:
        return
    if cached is None:
        return
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor):
        _KPAD_CACHE.pop(layer, None)
        return
    k = int(weight.shape[-1])
    rem = k & 31
    if rem == 0:
        _KPAD_CACHE.pop(layer, None)
        return
    pad = 32 - rem
    w_pad = cached[5]
    expected_shape = (*weight.shape[:-1], k + pad)
    if (
        tuple(w_pad.shape) == expected_shape
        and w_pad.dtype == weight.dtype
        and w_pad.device == weight.device
    ):
        _refresh_padded_buffer(w_pad, weight, k)
        _KPAD_CACHE[layer] = (*_weight_key(weight), w_pad)
    else:
        _KPAD_CACHE.pop(layer, None)


def _install_refresh_hook(layer: object) -> None:
    existing = getattr(layer, "refresh_gemm_weights", None)
    if not (
        existing is refresh_kpad_weights
        or getattr(existing, "_iluvatar_kpad_wrapped", False)
    ):
        if existing is None:
            hook = refresh_kpad_weights
        else:

            def hook(owner: object) -> None:
                existing(owner)
                refresh_kpad_weights(owner)

            hook._iluvatar_kpad_wrapped = True
        try:
            setattr(layer, "refresh_gemm_weights", hook)
        except (AttributeError, TypeError):
            pass

    # Modules such as ParallelLMHead reuse LinearKernel dispatch without
    # defining post_load(); attach a weakref-backed post_load() hook so
    # WeightLoadSession.finish() still refreshes their padded weights in place.
    if getattr(layer, "post_load", None) is None:
        layer_ref = weakref.ref(layer)

        def _post_load() -> None:
            owner = layer_ref()
            if owner is None:
                return
            refresh = getattr(owner, "refresh_gemm_weights", None)
            if callable(refresh):
                refresh(owner)

        _post_load._iluvatar_kpad_post_load = True
        try:
            setattr(layer, "post_load", _post_load)
        except (AttributeError, TypeError):
            pass


def _padded_weight(layer: object, weight: torch.Tensor, pad: int) -> torch.Tensor:
    key = _weight_key(weight)
    if key[1] is None:
        # Inference tensors have no version counter. Pad on every call (or
        # replay), even if a previous weight left a buffer for a warm graph.
        return F.pad(weight, (0, pad)).contiguous()
    try:
        cached = _KPAD_CACHE.get(layer)
    except TypeError:
        cached = None
    if cached is not None and cached[:5] == key:
        return cached[5]
    capturing = torch.cuda.is_current_stream_capturing()
    k = int(weight.shape[-1])
    expected_shape = (*weight.shape[:-1], k + pad)
    if (
        cached is not None
        and not capturing
        and tuple(cached[5].shape) == expected_shape
        and cached[5].dtype == weight.dtype
        and cached[5].device == weight.device
    ):
        w_pad = cached[5]
        _refresh_padded_buffer(w_pad, weight, k)
        try:
            _KPAD_CACHE[layer] = (*key, w_pad)
            _install_refresh_hook(layer)
        except TypeError:
            pass
        return w_pad
    if capturing:
        return F.pad(weight, (0, pad)).contiguous()
    w_pad = _alloc_padded_weight(weight, pad)
    try:
        _KPAD_CACHE[layer] = (*key, w_pad)
        _install_refresh_hook(layer)
    except TypeError:
        pass
    return w_pad


def linear_kpad32(
    layer: object, x: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Run ``F.linear`` with ``K`` zero-padded to a multiple of 32.

    A warm capture reuses the cached weight. Call ``refresh_kpad_weights(layer)``
    after direct mutations and before replay. Across streams, callers must order
    cache initialization and refreshes before reads, and finish reads before
    refreshing the buffer again.
    """
    weight = layer.weight
    k = int(weight.shape[-1])
    rem = k & 31
    if rem == 0:
        return F.linear(x, weight, bias)
    pad = 32 - rem
    w_pad = _padded_weight(layer, weight, pad)
    x_pad = F.pad(x, (0, pad))
    return F.linear(x_pad, w_pad, bias)


__all__ = ["clear_kpad_cache", "linear_kpad32", "refresh_kpad_weights"]
