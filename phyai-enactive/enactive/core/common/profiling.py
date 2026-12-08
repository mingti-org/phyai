"""Opt-in request-local host timings shared by the client and inference runtime."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
import time
from typing import Any, ParamSpec, TypeVar

PROFILE_ID_HEADER = "X-Enactive-Profile-Id"
PROFILE_HEADER = "X-Enactive-Profile"
PROFILE_VERSION = 1

_events: ContextVar[list[dict[str, Any]] | None] = ContextVar("enactive_profile_events", default=None)
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def enabled() -> bool:
    return os.environ.get("ENACTIVE_PROFILE", "").strip().lower() in {"1", "true", "yes"}


@contextmanager
def collect() -> Iterator[list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    token = _events.set(events)
    try:
        yield events
    finally:
        _events.reset(token)


@contextmanager
def span(name: str) -> Iterator[None]:
    """Record inclusive wall time under a fixed name, with no task data."""
    events = _events.get()
    if events is None:
        yield
        return
    started = time.perf_counter()
    event = {"name": name}
    try:
        yield
    except BaseException as exc:
        event["error_type"] = type(exc).__name__
        raise
    finally:
        events.append({**event, "elapsed_s": time.perf_counter() - started})


def profiled(name: str) -> Callable[[Callable[_Params, _Result]], Callable[_Params, _Result]]:
    def decorate(function: Callable[_Params, _Result]) -> Callable[_Params, _Result]:
        @wraps(function)
        def wrapped(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
            if _events.get() is None:
                return function(*args, **kwargs)
            with span(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
