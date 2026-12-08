"""Autoregressive action prediction through the VLM itself."""

from enactive.modeling.models.understander.config import UnderstanderConfig

__all__ = ["UnderstanderConfig", "UnderstanderModel"]


def __getattr__(name):
    if name == "UnderstanderModel":
        from enactive.modeling.models.understander.model import UnderstanderModel

        return UnderstanderModel
    raise AttributeError(name)
