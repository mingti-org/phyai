"""No-cache SDPA with the Hygon Flash Attention library when available."""

import os
from ctypes import CDLL
from functools import cache
from importlib.util import find_spec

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

    def _forward_padded(self, layer, q, k, v, ctx):
        with sdpa_kernel(self.sdp_backends, set_priority=True):
            return super()._forward_padded(layer, q, k, v, ctx)
