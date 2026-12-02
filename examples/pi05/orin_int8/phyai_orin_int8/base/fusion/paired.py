"""SM87 paired gate/up Tensor API, load-time packing, and explicit extension build."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
NAME = "phyai30_sm87_paired_gateup"
CUTLASS = None
VARIANTS = {
    0: ((128, 128, 64), (64, 64, 64), 4),
    1: ((128, 128, 128), (64, 64, 128), 3),
    2: ((16, 128, 64), (16, 64, 64), 3),
}


def load_paired():
    from phyai_orin_int8._build import extension

    return extension("paired")


build_paired = load_paired


@torch.no_grad()
def interleave_gate_up(
    w: torch.Tensor, sw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [G0 .. G(H-1), U0 .. U(H-1)] to [G0,U0,...] once at weight load."""
    if (
        w.ndim != 2
        or w.dtype != torch.int8
        or sw.ndim != 1
        or sw.dtype != torch.float32
    ):
        raise ValueError("expected INT8 W[2H,K] and FP32 Sw[2H]")
    n, k = w.shape
    if not n or n % 8 or not k or k % 16 or sw.shape != (n,) or sw.device != w.device:
        raise ValueError("invalid gate/up shape, alignment or scale device")
    h = n // 2
    packed_w = torch.empty((n, k), dtype=w.dtype, device=w.device)
    packed_sw = torch.empty(n, dtype=sw.dtype, device=sw.device)
    packed_w.view(h, 2, k).copy_(w.view(2, h, k).transpose(0, 1))
    packed_sw.view(h, 2).copy_(sw.view(2, h).t())
    return packed_w, packed_sw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    print(build_paired().__file__, flush=True)
