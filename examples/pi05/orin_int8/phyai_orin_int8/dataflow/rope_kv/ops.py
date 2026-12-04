"""Packed BF16 RoPE + KV scatter. Explicitly build and load before capture."""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
NAME = "phyai40_rope_kv"
BUILD = ROOT / "build"
LIBRARY = BUILD / f"{NAME}.so"
FI_INCLUDE = None
FI_HEADER = None


def load():
    from phyai_orin_int8._build import extension

    return extension("rope_kv")


def forward(fused, positions, cos_sin, write_indices, q_out, kcache, vcache, variant=0):
    """Write all Q rows and the selected positive KV slots into caller-owned buffers."""
    return load().forward(
        fused, positions, cos_sin, write_indices, q_out, kcache, vcache, variant
    )
