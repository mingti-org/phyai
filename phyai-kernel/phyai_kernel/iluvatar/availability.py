"""Probe whether Iluvatar ixinfer can be used in this process."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


def resolve_cuinfer(corex: str) -> str | None:
    """Use the same loadable library for the runtime probe and FMHA linker."""
    soname = "libcuinfer.so"
    # g++ does not use LD_LIBRARY_PATH to resolve a direct -l dependency.
    directories = [
        p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p
    ]
    directories.extend((f"{corex}/lib64", f"{corex}/lib"))
    for directory in dict.fromkeys(directories):
        path = str(Path(directory).absolute() / soname)
        try:
            ctypes.CDLL(path)
        except OSError:
            continue
        return path
    try:
        ctypes.CDLL(soname)
    except OSError:
        return None
    return soname


def available() -> bool:
    """Return whether libcuinfer loads on an Iluvatar GPU.

    ixinfer ships with the CoreX toolkit. A CUDA device whose gcnArchName
    does not start with ``Iluvatar`` returns False.
    """

    import torch

    if not torch.cuda.is_available():
        return False
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    if not str(name).startswith("Iluvatar"):
        return False

    from ._library import corex_root

    return resolve_cuinfer(corex_root()) is not None


__all__ = ["available"]
