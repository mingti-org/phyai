"""Layer-wise K/V architecture; metadata discovery does not import torch."""
from __future__ import annotations

__all__ = ["LayerwiseConfig", "LayerwiseModel"]


def __getattr__(name):
    if name == "LayerwiseConfig":
        from enactive.modeling.models.layerwise.config import LayerwiseConfig
        return LayerwiseConfig
    if name == "LayerwiseModel":
        from enactive.modeling.models.layerwise.model import LayerwiseModel
        return LayerwiseModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
