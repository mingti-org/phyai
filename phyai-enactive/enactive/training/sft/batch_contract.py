from __future__ import annotations

from typing import Any


AUTO_PER_DEVICE_BATCH_SIZE = "auto"


def derive_per_device_train_batch_size(
    *,
    expected_global_batch_size: int,
    world_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Derive a uniform local batch that preserves the requested global batch."""

    expected = int(expected_global_batch_size)
    processes = int(world_size)
    accumulation = int(gradient_accumulation_steps)
    if expected <= 0:
        raise ValueError("expected_global_batch_size must be positive")
    if processes <= 0:
        raise ValueError("world_size must be positive")
    if accumulation <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    divisor = processes * accumulation
    if expected % divisor:
        raise ValueError(
            "expected_global_batch_size must be divisible by "
            "world_size * gradient_accumulation_steps; "
            f"got expected={expected}, world_size={processes}, accumulation={accumulation}"
        )
    per_device = expected // divisor
    if per_device <= 0:
        raise ValueError(
            "expected_global_batch_size is too small for the selected distributed layout; "
            f"got expected={expected}, world_size={processes}, accumulation={accumulation}"
        )
    return per_device


def resolve_training_batch_size(
    training_args: Any,
    *,
    expected_global_batch_size: int | None,
    world_size: int,
) -> int:
    """Resolve an integer per-device batch before Trainer/DataLoader construction."""

    raw = training_args.per_device_train_batch_size
    if isinstance(raw, str) and raw.strip().lower() == AUTO_PER_DEVICE_BATCH_SIZE:
        if expected_global_batch_size is None:
            raise ValueError(
                "per_device_train_batch_size=auto requires runtime.expected_global_batch_size"
            )
        resolved = derive_per_device_train_batch_size(
            expected_global_batch_size=int(expected_global_batch_size),
            world_size=int(world_size),
            gradient_accumulation_steps=int(training_args.gradient_accumulation_steps),
        )
    else:
        try:
            resolved = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "per_device_train_batch_size must be a positive integer or 'auto'; "
                f"got {raw!r}"
            ) from exc
        if resolved <= 0:
            raise ValueError("per_device_train_batch_size must be positive")
    training_args.per_device_train_batch_size = resolved
    return resolved


__all__ = [
    "AUTO_PER_DEVICE_BATCH_SIZE",
    "derive_per_device_train_batch_size",
    "resolve_training_batch_size",
]
