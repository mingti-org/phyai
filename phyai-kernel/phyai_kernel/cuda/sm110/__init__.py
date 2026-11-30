"""CUDA kernels for NVIDIA Thor."""

from functools import cache
import json
from pathlib import Path


@cache
def configurations() -> tuple[dict, ...]:
    return tuple(json.loads(Path(__file__).with_name("gemm_configs.json").read_text()))
