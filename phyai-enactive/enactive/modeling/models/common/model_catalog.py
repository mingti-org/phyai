from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

from enactive.modeling.components.spec import ComponentSpec
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    GeneratorAttentionCapabilities,
)
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
from enactive.modeling.ops.config import OperatorSelection, operators_to_dicts


@dataclass(frozen=True)
class ModelOperatorSpec:
    """Required operators with two-part defaults and optional provider overrides."""

    defaults: tuple[tuple[str, OperatorSelection], ...] = ()
    optional: frozenset[str] = frozenset()

    @property
    def supported(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.defaults) | self.optional

    def default_operators(self) -> dict[str, OperatorSelection]:
        return dict(self.defaults)

    def default_selections(self) -> dict[str, dict[str, str]]:
        return operators_to_dicts(dict(self.defaults))


@dataclass(frozen=True)
class _ModelFamily:
    target: str
    config_target: str
    summary: str
    capabilities: EnactiveStreamCapabilities
    operators: ModelOperatorSpec = ModelOperatorSpec()
    generator_attention: GeneratorAttentionCapabilities = GeneratorAttentionCapabilities()
    status: str = "stable"
    component_resolver: str | None = None
    training_input_strategy: str = "conditioned_vla"
    supports_legacy_fsdp_consolidation: bool = False
    supports_video_vit_distillation: bool = False


_MODEL_FAMILIES: dict[str, _ModelFamily] = {
    "understander": _ModelFamily(
        target="enactive.modeling.models.understander.model:UnderstanderModel",
        config_target="enactive.modeling.models.understander.config:UnderstanderConfig",
        summary="A vision-language understander autoregressively predicts action tokens without a generator.",
        capabilities=EnactiveStreamCapabilities(
            uses_generator_images=False,
            understanding_prompt_sync_required=True,
            supports_lm_loss=True,
            supports_visual_memory=True,
        ),
    ),
    "layerwise": _ModelFamily(
        target="enactive.modeling.models.layerwise.model:LayerwiseModel",
        config_target="enactive.modeling.models.layerwise.config:LayerwiseConfig",
        summary="Layer-aligned understander K/V conditioning a registered generator core.",
        capabilities=EnactiveStreamCapabilities(
            uses_generator_images=False,
            generator_sampling_keys=frozenset({"num_samples", "smooth_sigma", "chunk_ensemble", "act_lambda", "initial_noise"}),
            supports_understander_visibility_mask=True,
            supports_knowledge_insulation=True,
            supports_action_context_tokens=True,
            supports_lm_loss=True,
            supports_visual_memory=True,
            supports_geometry_memory=True,
            supports_cognitive_map=True,
            supports_history_action_tokens=True,
            supports_discrete_action_classifier=True,
            supports_action_sampling_postprocess=True,
        ),
        generator_attention=GeneratorAttentionCapabilities(
            layouts=frozenset({GENERATOR_ATTENTION_LAYOUT_FULL}),
        ),
        component_resolver="enactive.modeling.models.layerwise.components:resolve_generator_core_spec",
    ),
    "conditioned": _ModelFamily(
        target="enactive.modeling.models.conditioned.model:ConditionedModel",
        config_target="enactive.modeling.models.conditioned.config:ConditionedConfig",
        summary="Explicit condition tensor projected into an independent action core.",
        capabilities=EnactiveStreamCapabilities(
            supports_action_prefix_conditioning=True,
            generator_sampling_keys=frozenset({"initial_noise"}),
        ),
    ),
    "generator": _ModelFamily(
        target="enactive.modeling.models.generator.model:GeneratorModel",
        config_target="enactive.modeling.models.generator.config:GeneratorConfig",
        summary="A generator owns its input encoders and complete generation path.",
        capabilities=EnactiveStreamCapabilities(uses_generator_images=False),
        training_input_strategy="model_ready",
    ),
}


def model_execution_spec(model_type: str, config: Any = None):
    """Resolve component capabilities before weights, without dispatching another model."""
    normalized = str(model_type).strip().lower()
    try:
        family = _MODEL_FAMILIES[normalized]
    except KeyError:
        # Locally registered extensions (including the CPU smoke model) retain
        # their own metadata through the one model registry.
        from enactive.modeling.models.common.registry import resolve_enactive_model_class
        model_class = resolve_enactive_model_class(normalized)
        return _ModelFamily(
            target=f"{model_class.__module__}:{model_class.__name__}",
            config_target=f"{model_class.config_class.__module__}:{model_class.config_class.__name__}",
            summary=model_class.__doc__ or "Local model extension",
            capabilities=model_class.stream_capabilities,
            generator_attention=GeneratorAttentionCapabilities(
                layouts=model_class.supported_generator_attention_layouts,
                visibility_modes=model_class.supported_generator_visibility_modes,
            ),
            training_input_strategy=model_class.training_input_strategy,
            supports_legacy_fsdp_consolidation=model_class.supports_legacy_fsdp_consolidation,
            supports_video_vit_distillation=model_class.supports_video_vit_distillation,
        )
    selected = (dict(config) if isinstance(config, dict) else dict(vars(config))) if config is not None else {}
    selected = selected.get("model", selected)
    if family.component_resolver is None:
        selector = selected.get("generator_core")
        if selector is not None:
            raise ValueError(f"model_type={normalized!r} does not accept generator_core")
        memory = selected.get("generator_memory")
        if memory is not None:
            raise ValueError(f"model_type={normalized!r} does not accept generator_memory")
        return family
    if config is None:
        raise ValueError(f"model_type={model_type!r} requires its generator_core configuration")
    module, name = family.component_resolver.split(":", 1)
    return getattr(import_module(module), name)(selected)


def built_in_model_types() -> tuple[str, ...]:
    return tuple(sorted(_MODEL_FAMILIES))


def model_operator_spec(model_type: str, generator_core: str | None) -> ModelOperatorSpec:
    """Look up persisted operator capabilities without opening a checkpoint or importing its model."""
    family = _MODEL_FAMILIES.get(str(model_type).strip().lower())
    if family is None:
        return ModelOperatorSpec()
    if family.component_resolver is None or not generator_core:
        return family.operators
    return model_execution_spec(model_type, {"generator_core": generator_core}).operators


def model_target(model_type: str) -> str | None:
    family = _MODEL_FAMILIES.get(str(model_type).strip().lower())
    return None if family is None else family.target


def model_config_target(model_type: str) -> str | None:
    family = _MODEL_FAMILIES.get(str(model_type).strip().lower())
    return None if family is None else family.config_target


def model_stream_capabilities(model_type: str, *, config: Any = None) -> EnactiveStreamCapabilities:
    normalized = str(model_type).strip().lower()
    if normalized not in _MODEL_FAMILIES:
        raise ValueError(f"Unknown model_type={model_type!r}")
    if config is not None or _MODEL_FAMILIES[normalized].component_resolver:
        return model_execution_spec(model_type, config).capabilities
    return _MODEL_FAMILIES[normalized].capabilities


def model_generator_attention_capabilities(model_type: str, *, config: Any = None) -> GeneratorAttentionCapabilities:
    normalized = str(model_type).strip().lower()
    if normalized not in _MODEL_FAMILIES:
        raise ValueError(f"Unknown model_type={model_type!r}")
    if config is not None or _MODEL_FAMILIES[normalized].component_resolver:
        return model_execution_spec(model_type, config).generator_attention
    return _MODEL_FAMILIES[normalized].generator_attention


def model_component_specs(model_config: dict[str, Any] | None = None) -> tuple[ComponentSpec, ...]:
    specs = []
    selected = (model_config or {}).get("model", model_config or {})
    for model_type, family in sorted(_MODEL_FAMILIES.items()):
        execution = family
        if selected.get("model_type") == model_type and family.component_resolver:
            execution = model_execution_spec(model_type, selected)
        specs.append(
            ComponentSpec(
                kind="model",
                name=model_type,
                summary=family.summary,
                status=family.status,
                compatible_model_modes=frozenset({model_type}),
                provides=execution.capabilities.enabled_names(),
                config_key="model.model_type",
                config_value=model_type,
                properties=(
                    execution.capabilities.to_properties()
                    + execution.generator_attention.to_properties()
                    + (("supported_understander_backends", tuple(sorted(
                        getattr(execution, "supported_understander_backends", ())
                    ))),)
                ),
                source=family.target,
            )
        )
    models_root = Path(__file__).resolve().parents[1]
    for path in sorted(models_root.glob("*/component_spec.py")):
        if path.parent.name in _MODEL_FAMILIES:
            continue
        module_spec = spec_from_file_location(f"_enactive_component_spec_{path.parent.name}", path)
        if module_spec is None or module_spec.loader is None:
            continue
        module = module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        component_spec = getattr(module, "COMPONENT_SPEC", None)
        if isinstance(component_spec, ComponentSpec) and component_spec.kind == "model":
            specs.append(component_spec)
    return tuple(sorted(specs, key=lambda item: item.name))
