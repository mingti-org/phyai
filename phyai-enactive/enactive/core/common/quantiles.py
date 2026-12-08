"""Backend-neutral q01/q99 normalization helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


NORMALIZATION_ARITHMETICS = ("float32", "float64", "float32_input_float64_stats")


def _arithmetic_dtypes(stats: dict[str, Any], arithmetic: str | None):
    arithmetic = stats.get("normalization_arithmetic", "float32") if arithmetic is None else arithmetic
    if arithmetic not in NORMALIZATION_ARITHMETICS:
        raise ValueError(f"normalization_arithmetic must be {' or '.join(NORMALIZATION_ARITHMETICS)}")
    input_dtype = np.float64 if arithmetic == "float64" else np.float32
    stats_dtype = np.float32 if arithmetic == "float32" else np.float64
    return input_dtype, stats_dtype


def normalize_quantiles(
    value: np.ndarray,
    stats: dict[str, Any],
    *,
    arithmetic: str | None = None,
) -> np.ndarray:
    """Preserve the declared arithmetic through state discretization/model casting."""
    input_dtype, stats_dtype = _arithmetic_dtypes(stats, arithmetic)
    value = np.asarray(value, dtype=input_dtype)
    q01 = np.asarray(stats["q01"], dtype=stats_dtype)[..., : value.shape[-1]]
    q99 = np.asarray(stats["q99"], dtype=stats_dtype)[..., : value.shape[-1]]
    return (value - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def unnormalize_quantiles(
    value: np.ndarray,
    stats: dict[str, Any],
    *,
    arithmetic: str | None = None,
) -> np.ndarray:
    input_dtype, stats_dtype = _arithmetic_dtypes(stats, arithmetic)
    value = np.asarray(value, dtype=input_dtype)
    q01 = np.asarray(stats["q01"], dtype=stats_dtype)
    q99 = np.asarray(stats["q99"], dtype=stats_dtype)
    if q01.shape[-1] > value.shape[-1]:
        q01 = q01[..., : value.shape[-1]]
        q99 = q99[..., : value.shape[-1]]
    dim = q01.shape[-1]
    # In the mixed contract, addition/division retain FP32 before multiplication
    # promotes to the FP64 statistics. Casting the entire expression to FP64
    # would define a different inverse transform.
    restored = (value[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
    if dim == value.shape[-1]:
        return restored
    return np.concatenate((restored, value[..., dim:]), axis=-1)


__all__ = ["NORMALIZATION_ARITHMETICS", "normalize_quantiles", "unnormalize_quantiles"]
