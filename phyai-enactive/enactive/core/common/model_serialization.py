"""Serialization helpers shared by policy checkpoint writers."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def skip_deepspeed_unwrap_for_plain_model() -> Iterator[None]:
    """Keep Accelerate from importing DeepSpeed for a plain model unwrap.

    Accelerate checks whether the optional package is installed before every
    unwrap, then imports it even when the model is a plain ``nn.Module``. A
    partially provisioned CUDA/DeepSpeed installation can therefore break a
    CPU-only export that has no relationship to DeepSpeed.
    """

    import accelerate.utils.other as accelerate_other

    original = accelerate_other.is_deepspeed_available
    accelerate_other.is_deepspeed_available = lambda: False
    try:
        yield
    finally:
        accelerate_other.is_deepspeed_available = original


__all__ = ["skip_deepspeed_unwrap_for_plain_model"]
