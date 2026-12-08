"""Configuration-driven inference runtime contracts."""

from typing import Any

__all__ = [
    "InferencePrecision",
    "InferenceRuntime",
    "load_inference_runtime",
    "OnlinePolicyServerConfig",
]


def __getattr__(name: str) -> Any:
    if name == "OnlinePolicyServerConfig":
        from .server_config import OnlinePolicyServerConfig

        return OnlinePolicyServerConfig
    if name in __all__:
        from . import precision

        return getattr(precision, name)
    raise AttributeError(name)
