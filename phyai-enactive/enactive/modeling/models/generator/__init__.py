"""Enactive-native Generator package."""

from enactive.modeling.models.generator.config import GeneratorConfig, CausalVideoActionGeneratorConfig

__all__ = [
    "ACTION_KEY",
    "CausalVideoActionGenerator",
    "CausalVideoActionGeneratorConfig",
    "GeneratorConfig",
    "GeneratorModel",
    "LOSS_KEY",
    "UNDERSTANDER_FEATURE_KEY",
]


def __getattr__(name: str):
    if name == "CausalVideoActionGenerator":
        from enactive.modeling.models.generator.causal_video_action_generator import (
            CausalVideoActionGenerator,
        )

        return CausalVideoActionGenerator
    if name in {"ACTION_KEY", "GeneratorModel", "LOSS_KEY", "UNDERSTANDER_FEATURE_KEY"}:
        from enactive.modeling.models.generator.model import (
            ACTION_KEY,
            GeneratorModel,
            LOSS_KEY,
            UNDERSTANDER_FEATURE_KEY,
        )

        return {
            "ACTION_KEY": ACTION_KEY,
            "GeneratorModel": GeneratorModel,
            "LOSS_KEY": LOSS_KEY,
            "UNDERSTANDER_FEATURE_KEY": UNDERSTANDER_FEATURE_KEY,
        }[name]
    raise AttributeError(name)
