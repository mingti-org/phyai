"""Typed two-part operator selection, importable without loading torch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, order=True)
class OperatorSelection:
    """Canonical two-part operator identity: numerical contract and execution backend."""

    numerics: str
    backend: str

    def __post_init__(self) -> None:
        numerics = str(self.numerics).strip()
        backend = str(self.backend).strip()
        if not numerics or not backend:
            raise ValueError(f"OperatorSelection requires non-empty numerics and backend, got ({self.numerics!r}, {self.backend!r})")
        object.__setattr__(self, "numerics", numerics)
        object.__setattr__(self, "backend", backend)

    def to_dict(self) -> dict[str, str]:
        return {"numerics": self.numerics, "backend": self.backend}

    @property
    def key(self) -> str:
        return f"{self.numerics}/{self.backend}"

    @property
    def filename_token(self) -> str:
        return f"{self.numerics}_{self.backend}"

    def __str__(self) -> str:
        return self.key


def coerce_operator_selection(
    value: OperatorSelection | tuple[str, str] | Mapping[str, Any],
    *,
    path: str = "operator",
) -> OperatorSelection:
    if isinstance(value, OperatorSelection):
        return value
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(part, str) for part in value):
        return OperatorSelection(value[0], value[1])
    if isinstance(value, Mapping):
        if set(value) != {"numerics", "backend"}:
            raise ValueError(f"{path} requires exactly 'numerics' and 'backend'")
        numerics = value["numerics"]
        backend = value["backend"]
        if not isinstance(numerics, str) or not isinstance(backend, str):
            raise ValueError(f"{path} requires string 'numerics' and 'backend' values")
        return OperatorSelection(numerics, backend)
    raise ValueError(f"{path} must be an OperatorSelection or {{'numerics', 'backend'}} mapping, got {value!r}")
