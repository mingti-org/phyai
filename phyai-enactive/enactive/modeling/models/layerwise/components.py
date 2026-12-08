"""Registered execution components for the layerwise architecture.

These entries describe actual generator capabilities, never a second model
family. Construction uses the shared checkpoint-facing component factory.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.models.common.component_factory import build_component, register_component_type
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    GENERATOR_ATTENTION_LAYOUTS,
    GENERATOR_VISIBILITY_MODES,
    GeneratorAttentionCapabilities,
)
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
from enactive.modeling.models.common.model_catalog import ModelOperatorSpec
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_EAGER,
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


@dataclass(frozen=True)
class GeneratorCoreSpec:
    name: str
    config_target: str
    execution_target: str
    capabilities: EnactiveStreamCapabilities
    generator_attention: GeneratorAttentionCapabilities
    operators: ModelOperatorSpec
    supported_understander_backends: frozenset[str] = frozenset()
    structural_fields: frozenset[str] = frozenset()
    training_input_strategy: str = "conditioned_vla"
    training_consumes_generator_images: bool = False
    training_uses_common_action_tokenizer: bool = False
    supports_action_horizon_retarget: bool = False
    supports_legacy_fsdp_consolidation: bool = False
    supports_video_vit_distillation: bool = False
    supports_fsdp_training: bool = True
    supports_gradient_checkpointing: bool = True

    @property
    def model_ready_training_samples(self) -> bool:
        return self.training_input_strategy == "model_ready"

    def config_class(self):
        module, name = self.config_target.split(":", 1)
        return getattr(import_module(module), name)


_GENERATOR_CORES = {
    "action_flow": GeneratorCoreSpec(
        name="action_flow",
        config_target="enactive.modeling.models.layerwise.action_flow.config:ActionFlowConfig",
        execution_target="enactive.modeling.models.layerwise.action_flow.model:ActionFlowCore",
        operators=ModelOperatorSpec(
            defaults=(
                ("mot_attention", ATTENTION_SCALED_DOT_PRODUCT_SDPA),
                ("prefix_attention", ATTENTION_PROVIDER_DEFAULT_INHERIT),
                ("gelu", GELU_FLAX_TANH_EAGER),
                ("glu", GLU_PRODUCT_EAGER),
                ("rms_norm", RMS_NORM_PROVIDER_INHERIT),
                ("rotary_embedding", ROTARY_PROVIDER_INHERIT),
                ("gated_residual", GATED_RESIDUAL_EAGER),
                ("pixel_normalization", PIXEL_NORM_TENSOR_RESCALE_EAGER),
                ("vision_attention_scaling", VISION_SCALING_TENSOR_DIVIDE_EAGER),
                ("text_embedding_scaling", TEXT_SCALING_TENSOR_MULTIPLY_EAGER),
            ),
            optional=frozenset({"vision_attention"}),
        ),
        capabilities=EnactiveStreamCapabilities(
            uses_generator_images=False,
            understanding_prompt_sync_required=True,
            generator_sampling_keys=frozenset(
                {"num_samples", "smooth_sigma", "chunk_ensemble", "act_lambda", "initial_noise"}
            ),
            supports_understander_visibility_mask=True,
            supports_generator_label_context=True,
            supports_knowledge_insulation=True,
            supports_action_context_tokens=True,
            supports_lm_loss=True,
            supports_visual_memory=True,
            supports_observation_history=True,
            supports_geometry_memory=True,
            supports_cognitive_map=True,
            supports_history_action_tokens=True,
            supports_discrete_action_classifier=True,
            supports_action_sampling_postprocess=True,
            supports_action_prefix_conditioning=True,
            supports_action_prefix_guidance=True,
        ),
        generator_attention=GeneratorAttentionCapabilities(layouts=GENERATOR_ATTENTION_LAYOUTS),
        structural_fields=frozenset(
            {
                "rlt",
                "rlt_actor",
                "rlt_head",
                "operators",
                "training_attention_execution",
                "vision_qkv_layout",
                "flow_matching_loss_reduction",
            }
        ),
        supports_action_horizon_retarget=True,
        supports_legacy_fsdp_consolidation=True,
        supports_video_vit_distillation=True,
    ),
    "video_action_flow": GeneratorCoreSpec(
        name="video_action_flow",
        config_target="enactive.modeling.models.layerwise.video_action_flow.config:VideoActionFlowConfig",
        execution_target="enactive.modeling.models.layerwise.video_action_flow.model:VideoActionFlowCore",
        operators=ModelOperatorSpec(defaults=(("mot_attention", ATTENTION_SCALED_DOT_PRODUCT_SDPA),)),
        capabilities=EnactiveStreamCapabilities(
            uses_generator_images=False,
            generator_sampling_keys=frozenset(
                {"num_samples", "smooth_sigma", "chunk_ensemble", "act_lambda", "initial_noise"}
            ),
            supports_understander_visibility_mask=True,
            supports_knowledge_insulation=True,
            supports_action_context_tokens=True,
            supports_lm_loss=True,
            supports_visual_memory=True,
            supports_observation_history=True,
            supports_geometry_memory=True,
            supports_cognitive_map=True,
            supports_history_action_tokens=True,
            supports_discrete_action_classifier=True,
            supports_action_sampling_postprocess=True,
        ),
        generator_attention=GeneratorAttentionCapabilities(
            layouts=frozenset({GENERATOR_ATTENTION_LAYOUT_FULL}),
            visibility_modes=GENERATOR_VISIBILITY_MODES,
        ),
        training_input_strategy="model_ready",
        structural_fields=frozenset({"operators", "training_attention_execution", "latent_action", "action_factorization"}),
        training_uses_common_action_tokenizer=True,
    ),
}

for _spec in _GENERATOR_CORES.values():
    register_component_type(_spec.name, _spec.execution_target, recursive=False)


def registered_generator_cores() -> tuple[str, ...]:
    return tuple(sorted(_GENERATOR_CORES))


def generator_core_spec(name: str) -> GeneratorCoreSpec:
    key = str(name).strip().lower()
    try:
        return _GENERATOR_CORES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown generator_core={name!r}; expected {registered_generator_cores()}") from exc


def generator_core_from_config(config: Any) -> str:
    value = config.get("generator_core") if isinstance(config, dict) else getattr(config, "generator_core", None)
    if value is None:
        raise ValueError("layerwise requires an explicit generator_core component")
    return generator_core_spec(value).name


def resolve_generator_core_spec(config: Any) -> GeneratorCoreSpec:
    """Resolve capabilities of the core and its configured representation and memory modules."""
    spec = generator_core_spec(generator_core_from_config(config))
    rlt = config.get("rlt") if isinstance(config, dict) else getattr(config, "rlt", None)
    if rlt is not None and "rlt" in spec.structural_fields:
        spec = replace(spec, capabilities=replace(spec.capabilities, rlt_features=True))
    value = config.get("generator_memory") if isinstance(config, dict) else getattr(config, "generator_memory", None)
    memory = normalize_generator_memory_config(value)
    if memory["type"] == "none":
        return spec
    return replace(
        spec,
        capabilities=replace(
            spec.capabilities,
            supports_stateful_policy=True,
        ),
        generator_attention=replace(
            spec.generator_attention,
            layouts=frozenset({GENERATOR_ATTENTION_LAYOUT_FULL}),
        ),
        supports_video_vit_distillation=False,
        supports_legacy_fsdp_consolidation=False,
        supports_fsdp_training=True,
        supports_gradient_checkpointing=True,
    )


def build_generator_core(name: str):
    spec = generator_core_spec(name)
    return build_component({"component_type": spec.name})
