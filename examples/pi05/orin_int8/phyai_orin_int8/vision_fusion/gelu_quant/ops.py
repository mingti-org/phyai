"""SM87 BF16 tanh GELU + rowwise INT8. Build explicitly before graph capture."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
NAME = "phyai39_gelu_quant"
BUILD = ROOT / "build"
LIBRARY = BUILD / f"{NAME}.so"


def load():
    from phyai_orin_int8._build import extension

    return extension("gelu_quant")


def gelu_quant(x, q, sa, variant=0):
    """Write q[M,K] int8 and sa[M] FP32. 0=FMA candidate, 1=split candidate."""
    return load().gelu_quant(x, q, sa, variant)


def gelu(x, h, variant=0):
    """Write intermediate BF16 h for bitwise diagnosis with the same GELU helper."""
    return load().gelu(x, h, variant)
