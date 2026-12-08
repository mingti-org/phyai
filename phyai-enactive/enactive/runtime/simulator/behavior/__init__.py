"""Native BEHAVIOR environment profile."""

from typing import Any

__all__ = ["BehaviorEnvironmentProfile", "build_simulator_client"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from . import client

    return getattr(client, name)
