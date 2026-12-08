from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, Sequence


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    return str(value)


def emit(ctx, payload: object, text: str | None = None) -> None:
    if getattr(ctx, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default))
    elif text is not None:
        print(text)
    else:
        print(payload)


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    row_list = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in row_list:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), fmt.format(*["-" * w for w in widths])]
    lines.extend(fmt.format(*row) for row in row_list)
    return "\n".join(lines)

