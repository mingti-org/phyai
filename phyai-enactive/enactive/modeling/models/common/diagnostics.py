from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

import torch


@dataclass
class TensorDiagnostics:
    """One-shot tensor captures emitted by model code during a diagnostic run."""

    values: dict[str, torch.Tensor] = field(default_factory=dict)

    def record_once(self, name: str, value: torch.Tensor) -> None:
        if name not in self.values:
            self.values[name] = value.detach()


_ACTIVE_TENSOR_DIAGNOSTICS: ContextVar[TensorDiagnostics | None] = ContextVar(
    "enactive_active_tensor_diagnostics",
    default=None,
)


@contextmanager
def capture_tensor_diagnostics(*, enabled: bool = True) -> Iterator[TensorDiagnostics]:
    """Capture model diagnostic events in the current execution context."""

    diagnostics = TensorDiagnostics()
    token = _ACTIVE_TENSOR_DIAGNOSTICS.set(diagnostics) if enabled else None
    try:
        yield diagnostics
    finally:
        if token is not None:
            _ACTIVE_TENSOR_DIAGNOSTICS.reset(token)


def record_tensor_diagnostic(name: str, value: torch.Tensor) -> None:
    diagnostics = _ACTIVE_TENSOR_DIAGNOSTICS.get()
    if diagnostics is not None:
        diagnostics.record_once(name, value)


__all__ = [
    "TensorDiagnostics",
    "capture_tensor_diagnostics",
    "record_tensor_diagnostic",
]
