"""No-cache SDPA with the Hygon Flash Attention library when available."""

import os
from ctypes import CDLL
from functools import cache
from importlib.util import find_spec

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from phyai.layers.attention.nocache.backends.sdpa import SdpaAttentionBackend


@cache
def _load_flash_library(path: str) -> CDLL | None:
    try:
        library = CDLL(path)
    except OSError:
        return None
    return library if hasattr(library, "mha_fwd") else None


def _flash_available() -> bool:
    path = os.getenv("FA_SO_PATH")
    if not path:
        extension = find_spec("flash_attn_2_cuda")
        path = extension.origin if extension else None
    if not path or _load_flash_library(path) is None:
        return False
    # The Hygon Torch adapter reads this path when it opens the library.
    os.environ["FA_SO_PATH"] = path
    return True


class HygonAttentionBackend(SdpaAttentionBackend):
    """Prefer Flash Attention for supported calls, with math SDPA as fallback."""

    name = "hygon"

    def __init__(self, runner=None, *, use_flash: bool | None = None) -> None:
        super().__init__(runner)
        self.sdp_backends = [SDPBackend.MATH]
        if use_flash is not False and _flash_available():
            self.sdp_backends.insert(0, SDPBackend.FLASH_ATTENTION)
        if use_flash is True:
            if self.sdp_backends[0] != SDPBackend.FLASH_ATTENTION:
                raise RuntimeError("Hygon Flash Attention library is unavailable.")
            self.sdp_backends = [SDPBackend.FLASH_ATTENTION]

    def forward(self, layer, q, k, v, ctx):
        if ctx.mode.is_idle() or ctx.layout.is_padded():
            return super().forward(layer, q, k, v, ctx)

        from flash_attn import flash_attn_varlen_func

        cu_q = ctx.cu_seqlens_q
        if cu_q is None:
            raise ValueError("Hygon ragged attention requires query offsets")
        cu_kv = ctx.cu_seqlens_kv if ctx.cu_seqlens_kv is not None else cu_q
        # Packed token counts bound each sequence without a host read during capture.
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q.to(device=q.device, dtype=torch.int32).contiguous(),
            cu_kv.to(device=q.device, dtype=torch.int32).contiguous(),
            q.shape[0],
            k.shape[0],
            softmax_scale=layer.scale,
            causal=layer.causal,
        )

    def _forward_padded(self, layer, q, k, v, ctx):
        with sdpa_kernel(self.sdp_backends, set_priority=True):
            return super()._forward_padded(layer, q, k, v, ctx)
