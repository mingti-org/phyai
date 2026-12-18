"""Probe whether Iluvatar ixinfer can be used in this process."""

from __future__ import annotations


def available() -> bool:
    """Return whether libcuinfer loads on an Iluvatar GPU.

    ixinfer ships with the CoreX toolkit. A CUDA device whose gcnArchName
    does not start with ``Iluvatar`` returns False.
    """

    import ctypes

    import torch

    try:
        ctypes.CDLL("libcuinfer.so")
    except OSError:
        return False
    if not torch.cuda.is_available():
        return False
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    return str(name).startswith("Iluvatar")


__all__ = ["available"]
