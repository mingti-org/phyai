from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Generic, TypeVar

from enactive.modeling.ops.selection_spec import OperatorSelection, coerce_operator_selection


Implementation = TypeVar("Implementation")


class OperatorRegistry(Generic[Implementation]):
    """Resolve interchangeable implementations of one operator contract by (numerics, backend)."""

    def __init__(self, name: str, implementations: Mapping[OperatorSelection, Implementation]) -> None:
        self._name = name
        normalized = {
            coerce_operator_selection(selection, path=name): impl
            for selection, impl in implementations.items()
        }
        self._implementations = MappingProxyType(normalized)
        self.selections = frozenset(normalized)

    def resolve(self, selection: OperatorSelection | tuple[str, str] | Mapping[str, Any]) -> Implementation:
        key = coerce_operator_selection(selection, path=self._name)
        try:
            return self._implementations[key]
        except KeyError:
            choices = ", ".join(sorted(item.key for item in self.selections))
            raise ValueError(f"Unknown {self._name} selection {key.key!r}; expected one of {choices}") from None
