from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from typing import Any


def inspect_data(
    data: Any,
    *,
    name: str = "data",
    max_depth: int = 6,
    max_items: int = 50,
    indent: int = 2,
    sort_keys: bool = True,
) -> None:
    """
    Pretty-print nested dataset samples and batches.

    Supports dict/BatchFeature/list/tuple/Tensor/NumPy arrays and prints
    shape/dtype metadata for array-like values.
    """
    try:
        import torch
    except Exception:  # pragma: no cover
        torch = None  # type: ignore

    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None  # type: ignore

    def _is_torch_tensor(x: Any) -> bool:
        return torch is not None and hasattr(torch, "Tensor") and isinstance(x, torch.Tensor)

    def _is_np_array(x: Any) -> bool:
        return np is not None and isinstance(x, np.ndarray)

    def _is_batch_feature(x: Any) -> bool:
        return isinstance(x, Mapping) and x.__class__.__name__ == "BatchFeature"

    def _shape_dtype_str(x: Any) -> str:
        if _is_torch_tensor(x):
            shape = tuple(x.shape)
            dtype = str(x.dtype).replace("torch.", "")
            device = str(x.device)
            return f"shape={shape}, dtype={dtype}, device={device}"
        if _is_np_array(x):
            return f"shape={x.shape}, dtype={x.dtype}"
        return ""

    def _scalar_preview(x: Any) -> str:
        if isinstance(x, (str, bytes)):
            s = x if isinstance(x, str) else x.decode(errors="replace")
            s = s.replace("\n", "\\n")
            return f'"{(s[:80] + "...") if len(s) > 80 else s}"'
        if isinstance(x, (int, float, bool, type(None))):
            return repr(x)
        return ""

    def _line(label: str, depth: int) -> None:
        print(" " * (indent * depth) + label)

    def _iter_items(obj: Any):
        if isinstance(obj, Mapping):
            items = list(obj.items())
            if sort_keys:
                try:
                    items.sort(key=lambda kv: str(kv[0]))
                except Exception:
                    pass
            return items
        return []

    def _recurse(obj: Any, depth: int, key: str | None = None) -> None:
        if depth > max_depth:
            _line(f"- {key}: ... (max_depth reached)", depth)
            return

        if is_dataclass(obj):
            obj = asdict(obj)

        kprefix = f"- {key}: " if key is not None else ""
        tname = type(obj).__name__

        if _is_torch_tensor(obj) or _is_np_array(obj):
            _line(f"{kprefix}<{tname}> {_shape_dtype_str(obj)}", depth)
            return

        preview = _scalar_preview(obj)
        if preview:
            _line(f"{kprefix}<{tname}> {preview}", depth)
            return

        if isinstance(obj, Mapping):
            extra = f"(keys={len(obj)})"
            if _is_batch_feature(obj):
                extra += " [BatchFeature]"
            _line(f"{kprefix}<{tname}> {extra}", depth)

            items = _iter_items(obj)
            truncated = len(items) > max_items
            for k, v in items[:max_items]:
                _recurse(v, depth + 1, str(k))
            if truncated:
                _line(f"- ... ({len(obj) - max_items} more keys)", depth + 1)
            return

        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
            _line(f"{kprefix}<{tname}> (len={len(obj)})", depth)
            for i in range(min(len(obj), max_items)):
                _recurse(obj[i], depth + 1, f"[{i}]")
            if len(obj) > max_items:
                _line(f"- ... ({len(obj) - max_items} more items)", depth + 1)
            return

        _line(f"{kprefix}<{tname}>", depth)

    print(f"{name}:")
    _recurse(data, depth=1, key=None)
