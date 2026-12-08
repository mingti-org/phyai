"""Manipulation policy handler behind the canonical inference service."""

from typing import Any

__all__ = [
    "ManipulationPolicyHandler",
    "ManipulationServerConfig",
    "create_manipulation_policy_app",
    "run_manipulation_policy_server",
]


def __getattr__(name: str) -> Any:
    if name == "ManipulationServerConfig":
        from .server_config import ManipulationServerConfig

        return ManipulationServerConfig
    if name in __all__:
        from . import handler

        return getattr(handler, name)
    raise AttributeError(name)
