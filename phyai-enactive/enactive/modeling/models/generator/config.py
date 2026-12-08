"""Embodied-policy config for a complete causal video/action generator stack."""

from __future__ import annotations

from typing import Any

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.modeling.models.common.component_factory import validate_component_spec
from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.modeling.models.generator.backbone_config import (
    CausalVideoActionGeneratorConfig,
)
from enactive.modeling.models.generator.composition import (
    VAE_LAYOUTS,
    generator_template_defaults,
    normalize_generator_spec,
)

_VAE_SELECTOR = "generator_init_config.generator_cfg.config.vae_cfg.component_type"


class GeneratorConfig(EnactiveConfig):
    """Embodied-policy HF config for ``model_type=generator``.

    Inherits :class:`EnactiveConfig` to participate in the common
    registry, checkpoint tooling, and gradient-checkpointing plumbing
    alongside LayerwiseModel / ConditionedModel.

    Generator-owned fields (``understander_cfg``, ``generator_cfg``,
    ``action_horizon``, ``action_dim``, ``compute_dtype``, ``embodiment_tag``)
    are stored alongside the inherited fields. Component dimensions are resolved
    from the selected encoders and VAE before model allocation.
    """

    model_type = "generator"
    checkpoint_family = "generator"

    @classmethod
    def model_yaml_variants(cls) -> tuple[dict[str, str], ...]:
        """Select VAE-specific defaults before the unselected template."""
        return (*({_VAE_SELECTOR: name} for name in VAE_LAYOUTS), {})

    @classmethod
    def model_yaml_defaults(cls, **selectors: str) -> dict[str, Any]:
        """Expose the new-model Wan component tree and its public constructor defaults."""
        vae_type = selectors.pop(_VAE_SELECTOR, None)
        unknown = sorted(key for key in selectors if "." in key)
        if unknown:
            raise ValueError(f"Unknown generator Model YAML selectors: {unknown}")
        defaults = super().model_yaml_defaults(**selectors)
        defaults["generator_init_config"] = generator_template_defaults(defaults, vae_type=vae_type)
        return defaults

    def __init__(
        self,
        understander_cfg: dict[str, Any] | None = None,
        generator_cfg: dict[str, Any] | None = None,
        action_horizon: int | None = None,
        action_dim: int | None = None,
        compute_dtype: str = "float32",
        embodiment_tag: str | None = None,
        hidden_size: int | None = None,
        tokenizer_path: str = ".",
        **kwargs: Any,
    ) -> None:
        assert_brand_neutral_checkpoint_payload(
            {"understander_cfg": understander_cfg, "generator_cfg": generator_cfg},
            artifact_name=f"{type(self).__name__} constructor",
        )
        # Generator doesn't use a VLM understander — pass empty vlm_config so
        # EnactiveConfig.__init__ doesn't try to normalise one.
        kwargs.setdefault("vlm_config", {})
        kwargs.setdefault("understander_backend", None)
        super().__init__(**kwargs)
        # Generator asserts these are dicts; default only the optional
        # null understander. Model construction still requires a real
        # generator_cfg.
        self.understander_cfg = dict(
            understander_cfg or {"component_type": "null_understander"}
        )
        self.generator_cfg = dict(generator_cfg or {})
        self.action_horizon = None if action_horizon is None else int(action_horizon)
        self.action_dim = None if action_dim is None else int(action_dim)
        validate_component_spec(self.understander_cfg, field_name="understander_cfg")
        if self.generator_cfg:
            self.generator_cfg = normalize_generator_spec(
                self.generator_cfg, action_dim=self.action_dim, action_horizon=self.action_horizon,
            )
            validate_component_spec(self.generator_cfg, field_name="generator_cfg")
        self.compute_dtype = str(compute_dtype)
        self.embodiment_tag = embodiment_tag
        self.hidden_size = hidden_size
        self.tokenizer_path = str(tokenizer_path)


__all__ = ["GeneratorConfig", "CausalVideoActionGeneratorConfig"]
