from __future__ import annotations

from enactive.modeling.models.common.component_factory import register_component_type


_REGISTERED = False


def register_generator_component_types(*, force: bool = False) -> None:
    """Register Generator's package-neutral component configuration protocol."""

    global _REGISTERED
    if _REGISTERED and not force:
        return

    definitions = (
        (
            "null_understander",
            "enactive.modeling.models.common.null_understander:NullUnderstander",
            True,
        ),
        (
            "causal_video_action_generator",
            "enactive.modeling.models.generator.causal_video_action_generator:CausalVideoActionGenerator",
            True,
        ),
        (
            "causal_video_action_generator_config",
            "enactive.modeling.models.generator.backbone_config:CausalVideoActionGeneratorConfig",
            False,
        ),
        (
            "causal_wan_model",
            "enactive.modeling.models.generator.causal_video_dit:CausalWanModel",
            True,
        ),
        (
            "wan_image_encoder",
            "enactive.modeling.models.generator.image_encoder:WanImageEncoder",
            True,
        ),
        (
            "wan_text_encoder",
            "enactive.modeling.models.generator.text_encoder:WanTextEncoder",
            True,
        ),
        (
            "wan_video_vae",
            "enactive.modeling.models.generator.video_vae:WanVideoVAE",
            True,
        ),
        (
            "wan_video_vae_38",
            "enactive.modeling.models.generator.video_vae:WanVideoVAE38",
            True,
        ),
    )
    for name, target, recursive in definitions:
        register_component_type(
            name,
            target,
            recursive=recursive,
            force=force,
        )
    _REGISTERED = True


__all__ = ["register_generator_component_types"]
