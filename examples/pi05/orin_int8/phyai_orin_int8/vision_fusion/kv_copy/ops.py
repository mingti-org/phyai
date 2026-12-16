"""Bit-preserving, inference-only expert KV scatter. See README.md for index contract."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_pair(
    K,
    V,
    Indices,
    KC,
    VC,
    KN: tl.constexpr,
    KD: tl.constexpr,
    VN: tl.constexpr,
    VD: tl.constexpr,
    IN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 256).to(tl.int64)
    slot = tl.load(Indices + token * IN)
    word_ptr = tl.pointer_type(tl.uint16)
    k_word = tl.load(K.to(word_ptr) + token * KN + lane * KD)
    v_word = tl.load(V.to(word_ptr) + token * VN + lane * VD)
    dest = slot * 256 + lane
    tl.store(KC.to(word_ptr) + dest, k_word)
    tl.store(VC.to(word_ptr) + dest, v_word)


def _span(t):
    """Half-open byte interval of a nonempty, nonnegative-stride view."""
    start = t.data_ptr()
    last = sum((size - 1) * step for size, step in zip(t.shape, t.stride()))
    return start, start + (last + 1) * t.element_size()


def write_kv(k, v, indices, kcache, vcache):
    """Scatter into both caches in-place. Caller guarantees unique in-range slots."""
    tensors = (k, v, indices, kcache, vcache)
    for name, t in zip(("k", "v", "indices", "kcache", "vcache"), tensors):
        if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_nested:
            raise TypeError(f"{name} must be a strided tensor")
        if not t.is_cuda or t.device != k.device:
            raise ValueError(f"{name} must be on the same CUDA device as k")
        if t.dtype != (torch.int64 if name == "indices" else torch.bfloat16):
            raise TypeError(f"unsupported {name} dtype: {t.dtype}")
        if t.is_neg() or t.is_conj() or t.requires_grad:
            raise ValueError(
                f"{name} must be an inference tensor without lazy view bits"
            )
        if any(s < 0 for s in t.stride()):
            raise ValueError(f"negative {name} stride")

    if k.ndim != 3 or k.shape[1:] != (1, 256) or v.shape != k.shape:
        raise ValueError("expected matching k/v [N, 1, 256]")
    n = k.shape[0]
    if indices.shape != (n,) or (n > 1 and indices.stride(0) == 0):
        raise ValueError("expected indices [N] capable of representing unique slots")
    if (
        kcache.ndim != 4
        or kcache.shape[1:] != (1, 1, 256)
        or vcache.shape != kcache.shape
    ):
        raise ValueError("expected matching caches [Nslots, 1, 1, 256]")
    if not kcache.is_contiguous() or not vcache.is_contiguous():
        raise ValueError("both caches must be contiguous")
    if n > kcache.shape[0]:
        raise ValueError("more tokens than available distinct slots")
    if n == 0:
        return

    # Check both write sets against earlier arguments. Read/read overlap is safe.
    spans = [_span(t) for t in tensors]
    for i in (3, 4):
        start, end = spans[i]
        if any(start < hi and lo < end for lo, hi in spans[:i]):
            raise ValueError("cache byte span overlaps another argument")

    with torch.cuda.device(k.device):
        _copy_pair[(n,)](
            k,
            v,
            indices,
            kcache,
            vcache,
            k.stride(0),
            k.stride(2),
            v.stride(0),
            v.stride(2),
            indices.stride(0),
            num_warps=4,
        )
