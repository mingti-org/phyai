"""Host execution phase during inference or stochastic rollout."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

_phase = ContextVar("phyai_kernel_execution", default="inference")


def current_execution() -> str:
    return _phase.get()


@contextmanager
def execution_phase(phase: Literal["inference", "rollout"]):
    token = _phase.set(phase)
    try:
        yield
    finally:
        _phase.reset(token)
