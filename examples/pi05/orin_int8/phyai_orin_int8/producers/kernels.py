"""Qualified rowwise quantization and GeGLU producers, built before capture."""

from pathlib import Path
from phyai_orin_int8._build import extension
from phyai_orin_int8._utils import write_json

ROOT = Path(__file__).resolve().parent


def hf_ops():
    return extension("weight_quant")


def load_extension():
    return extension("producer")
