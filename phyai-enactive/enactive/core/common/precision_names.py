"""Pure string normalization for precision and parameter-dtype overrides."""

from __future__ import annotations

from collections.abc import Mapping
import json
import re
from typing import Any


_PRECISION_ALIASES = {
    "fp32": "fp32",
    "float32": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "fp8": "fp8",
    "float8": "fp8",
}


def normalize_precision(value: str) -> str:
    """Normalize a train or inference runtime precision name."""

    normalized = str(value).strip().lower().replace("-", "").replace("_", "")
    try:
        return _PRECISION_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported precision {value!r}; expected one of fp32, bf16, fp16, fp8") from exc


def normalize_parameter_dtype(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    normalized = normalize_precision(value)
    if normalized == "fp8":
        raise ValueError(f"{field} does not support fp8 parameter storage or communication")
    return normalized


def normalize_parameter_precision_overrides(value: Any) -> dict[str, str]:
    """Normalize module or exact tensor paths without importing the model runtime."""

    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("runtime.parameter_precision_overrides must be a JSON object") from exc
    if not isinstance(value, Mapping):
        raise TypeError("runtime.parameter_precision_overrides must be a mapping")
    result: dict[str, str] = {}
    for component, precision in value.items():
        name = component.strip() if isinstance(component, str) else ""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(?:\.(?:[A-Za-z_][A-Za-z_0-9]*|[0-9]+))*", name):
            raise ValueError("parameter_precision_overrides keys must be dotted module or tensor paths")
        if name in result:
            raise ValueError(f"Duplicate parameter_precision_overrides path {name!r}")
        normalized = normalize_parameter_dtype(
            str(precision),
            field=f"runtime.parameter_precision_overrides.{name}",
        )
        assert normalized is not None
        result[name] = normalized
    return dict(sorted(result.items()))


