"""Shared JSON loading, coercion, and serialization helpers."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from numbers import Integral
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator, Mapping, Sequence


@contextmanager
def atomic_write_path(path: Path) -> Iterator[Path]:
    """Stage a file on the destination filesystem and replace it on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".enactive-write-", dir=path.parent) as directory:
        temporary = Path(directory) / "payload"
        yield temporary
        os.replace(temporary, path)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically replace *path* with a complete write from this call."""
    with atomic_write_path(path) as temporary:
        temporary.write_text(text, encoding=encoding)


def require_positive_int(value: Any, *, field: str = "value") -> int:
    """Validate that *value* is a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"{field} must be a positive integer, got {value!r}")
    return int(value)


def load_json_object(
    path: Path,
    *,
    artifact_name: str = "JSON artifact",
    encoding: str = "utf-8",
) -> dict[str, Any]:
    """Read a JSON file and require its top-level payload to be a dict."""
    try:
        payload = json.loads(path.read_text(encoding=encoding))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON from {artifact_name} at {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{artifact_name} must contain a JSON object, got {type(payload).__name__}")
    return payload


def coerce_mapping(value: Any, *, field: str) -> dict[str, Any]:
    """Validate that *value* is a mapping and return a shallow dict copy."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return dict(value)


def coerce_string_map(
    value: Any,
    *,
    field: str,
    required_keys: Sequence[str],
) -> dict[str, str]:
    """Validate a mapping with exact *required_keys* and non-empty string values."""
    payload = coerce_mapping(value, field=field)
    if set(payload) != set(required_keys):
        raise ValueError(f"{field} must contain exactly {list(required_keys)!r}")
    result = {key: str(payload[key]).strip() for key in required_keys}
    if not all(result.values()):
        raise ValueError(f"{field} values must be non-empty strings")
    return result


def to_jsonable(
    value: Any,
    *,
    max_items: int | None = None,
    finite_floats: bool = False,
    fallback: str = "str",
    try_float: bool = False,
) -> Any:
    """Recursively convert tensors, arrays, Paths, and containers to JSON-safe values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if finite_floats and not math.isfinite(value):
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): to_jsonable(
                item,
                max_items=max_items,
                finite_floats=finite_floats,
                fallback=fallback,
                try_float=try_float,
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = list(value)[:max_items] if max_items is not None else value
        return [
            to_jsonable(
                item,
                max_items=max_items,
                finite_floats=finite_floats,
                fallback=fallback,
                try_float=try_float,
            )
            for item in items
        ]
    # Duck-type torch.Tensor without importing torch at core/common import time.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numel"):
        tensor = value.detach().cpu()
        if max_items is not None and tensor.numel() > max_items:
            flat = tensor.reshape(-1)[:max_items]
            preview = flat.float().tolist() if tensor.is_floating_point() else flat.tolist()
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "preview": preview,
            }
        raw = tensor.float().tolist() if (max_items is not None and tensor.is_floating_point()) else tensor.tolist()
        return to_jsonable(
            raw,
            max_items=max_items,
            finite_floats=finite_floats,
            fallback=fallback,
            try_float=try_float,
        )
    if hasattr(value, "tolist"):
        return to_jsonable(
            value.tolist(),
            max_items=max_items,
            finite_floats=finite_floats,
            fallback=fallback,
            try_float=try_float,
        )
    if hasattr(value, "item"):
        try:
            return to_jsonable(
                value.item(),
                max_items=max_items,
                finite_floats=finite_floats,
                fallback=fallback,
                try_float=try_float,
            )
        except (TypeError, ValueError):
            pass
    if try_float:
        try:
            return float(value)
        except Exception:
            pass
    return repr(value) if fallback == "repr" else str(value)
