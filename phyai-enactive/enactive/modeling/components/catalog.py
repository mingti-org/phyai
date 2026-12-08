from __future__ import annotations

from collections.abc import Iterable

from enactive.modeling.components.cognitive_map.config import SUPPORTED_COGNITIVE_MAP_TYPES
from enactive.modeling.components.fast_tokenizer import SUPPORTED_ACTION_TOKENIZER_TYPES
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.geometry_memory.config import SUPPORTED_GEOMETRY_MEMORY_TYPES
from enactive.modeling.components.rlt import RLT_ACTOR_CRITIC
from enactive.modeling.components.spec import COMPONENT_CONFIG_SCOPES, ComponentSpec
from enactive.core.config.visual_memory import SUPPORTED_VISUAL_MEMORY_TYPES
from enactive.modeling.components.vlm.names import (
    implemented_understander_backend_names,
    understander_backend_component_metadata,
)
from enactive.modeling.models.common.state_input import VALID_STATE_INPUT_MODES
from enactive.modeling.models.common.model_catalog import model_component_specs
from enactive.modeling.models.layerwise.components import generator_core_spec, registered_generator_cores


_LAYERWISE = frozenset({"layerwise"})
_VLM_MODELS = frozenset({"layerwise", "conditioned", "understander"})


def _specs() -> tuple[ComponentSpec, ...]:
    result = list(model_component_specs())

    for name in implemented_understander_backend_names():
        metadata = understander_backend_component_metadata(name)
        result.append(
            ComponentSpec(
                kind="vlm_backend",
                name=name,
                summary=str(metadata["summary"]),
                compatible_model_modes=frozenset(metadata["compatible_model_modes"]),
                provides=frozenset({"vision_language_features"}),
                config_key="model.understander_backend",
                config_value=name,
                source=f"enactive.modeling.components.vlm.{name}",
            )
        )

    core_summaries = {
        "action_flow": "Layer-conditioned flow-matching action generator.",
        "video_action_flow": "Layer-conditioned video/action flow generator.",
    }
    for name in registered_generator_cores():
        core = generator_core_spec(name)
        result.append(
            ComponentSpec(
                kind="generator",
                name=name,
                summary=core_summaries[name],
                compatible_model_modes=_LAYERWISE,
                provides=core.capabilities.enabled_names() | {"continuous_action_head"},
                config_key="model.generator_core",
                config_value=name,
                properties=core.capabilities.to_properties() + core.generator_attention.to_properties() + (
                    ("supported_understander_backends", tuple(sorted(core.supported_understander_backends))),
                ),
                source=core.execution_target,
            )
        )
    generators = {
        "conditioned_dit": ("conditioned", "enactive.modeling.models.conditioned", "Explicit-bridge action generator."),
        "wan_video_action": ("generator", "enactive.modeling.models.generator", "Generator-owned Wan video/action diffusion."),
    }
    for name, (model_type, source, summary) in generators.items():
        result.append(
            ComponentSpec(
                kind="generator",
                name=name,
                summary=summary,
                compatible_model_modes=frozenset({model_type}),
                provides=frozenset({"continuous_action_head"}),
                config_scope="family",
                source=source,
            )
        )

    for name, summary in (
        ("none", "Disable recurrent generator memory."),
        ("ttt", "Episode-local functional fast weights in the selected layerwise generator."),
    ):
        result.append(
            ComponentSpec(
                kind="generator_memory",
                name=name,
                summary=summary,
                compatible_model_modes=_LAYERWISE,
                provides=frozenset({"supports_stateful_policy"}) if name == "ttt" else frozenset(),
                config_key="model.generator_memory",
                config_value=normalize_generator_memory_config({"type": name}),
                source="enactive.modeling.components.generator_memory",
            )
        )

    visual_summaries = {
        "native": "Use the active VLM's native visual token path.",
        "video_vit": "Add temporal attention to the VLM vision transformer.",
    }
    for name in sorted(SUPPORTED_VISUAL_MEMORY_TYPES):
        result.append(
            ComponentSpec(
                kind="visual_memory",
                name=name,
                summary=visual_summaries[name],
                compatible_model_modes=_LAYERWISE | {"understander"},
                requires=frozenset() if name == "native" else frozenset({"supports_visual_memory"}),
                config_key="model.visual_memory_type",
                config_value=name,
                source="enactive.modeling.components.visual_memory",
            )
        )

    geometry_summaries = {
        "none": "Disable explicit geometry-memory tokens.",
        "mock": "Shape-compatible geometry backend for tests and integration work.",
        "vggt_omega": "VGGT-Omega scene tokens projected into the understander stream.",
    }
    for name in sorted(SUPPORTED_GEOMETRY_MEMORY_TYPES):
        result.append(
            ComponentSpec(
                kind="geometry_memory",
                name=name,
                summary=geometry_summaries[name],
                status="testing" if name == "mock" else "stable",
                compatible_model_modes=_LAYERWISE if name != "none" else frozenset(),
                requires=frozenset({"supports_geometry_memory"}) if name != "none" else frozenset(),
                config_key="model.geometry_memory",
                config_value={"enabled": name != "none", "type": name},
                source="enactive.modeling.components.geometry_memory",
            )
        )

    cognitive_summaries = {
        "none": "Disable the learned cognitive map.",
        "slot_mlp": "Encode fixed historical map slots as understander tokens.",
    }
    for name in sorted(SUPPORTED_COGNITIVE_MAP_TYPES):
        result.append(
            ComponentSpec(
                kind="cognitive_map",
                name=name,
                summary=cognitive_summaries[name],
                compatible_model_modes=_LAYERWISE if name != "none" else frozenset(),
                requires=frozenset({"supports_cognitive_map"}) if name != "none" else frozenset(),
                config_key="model.cognitive_map",
                config_value={"enabled": name != "none", "type": name},
                source="enactive.modeling.components.cognitive_map",
            )
        )

    state_summaries = {
        "gen": "Route continuous state only to the action generator.",
        "und": "Encode discretized state only in the understander prompt.",
        "both": "Route state to both understander and generator.",
    }
    for name in sorted(VALID_STATE_INPUT_MODES):
        result.append(
            ComponentSpec(
                kind="state_input",
                name=name,
                summary=state_summaries[name],
                compatible_model_modes=_VLM_MODELS if name == "und" else _VLM_MODELS - {"understander"},
                config_key="model.state_input_mode",
                config_value=name,
                source="enactive.modeling.models.common.state_input",
            )
        )

    result.extend(
        [
            ComponentSpec(
                kind="action_head",
                name="continuous",
                summary="Use the model family's native continuous action head.",
                compatible_model_modes=frozenset(
                    spec.name for spec in result if spec.kind == "model" and spec.name != "understander"
                ),
                provides=frozenset({"continuous_actions"}),
            ),
            ComponentSpec(
                kind="action_head",
                name=RLT_ACTOR_CRITIC,
                summary="RLT action-chunk actor and configurable ensemble of action-value heads over frozen features.",
                provides=frozenset({"continuous_actions", "action_values"}),
                requires=frozenset({"rlt_features"}),
                compatible_model_modes=_LAYERWISE,
                config_key="model.rlt_head",
                config_value={"component_type": RLT_ACTOR_CRITIC, "component_version": 1},
                properties=(("component_version", 1),),
                source="enactive.modeling.components.rlt",
            ),
            ComponentSpec(
                kind="action_head",
                name="autoregressive_tokens",
                summary="Use the VLM vocabulary head to predict action codes, then decode continuous actions.",
                compatible_model_modes=frozenset({"understander"}),
                provides=frozenset({"continuous_actions"}),
                source="enactive.modeling.models.understander",
            ),
            ComponentSpec(
                kind="action_head",
                name="discrete_classifier",
                summary="Add the auxiliary four-way Habitat next-action classifier.",
                compatible_model_modes=_LAYERWISE,
                requires=frozenset({"supports_discrete_action_classifier"}),
                provides=frozenset({"discrete_action_logits"}),
                config_key="model.discrete_action_classifier_enabled",
                config_value=True,
                source="enactive.modeling.components.discrete_action_head",
            ),
        ]
    )

    tokenizer_summaries = {
        "nvidia": "Uniform-bin action tokenizer for history and future trajectory tokens.",
        "pi_fast": "DCT plus BPE action tokenizer with checkpoint-portable bundled assets.",
    }
    for name in sorted(SUPPORTED_ACTION_TOKENIZER_TYPES):
        result.append(
            ComponentSpec(
                kind="action_tokenizer",
                name=name,
                summary=tokenizer_summaries[name],
                compatible_model_modes=_VLM_MODELS,
                config_scope="runtime",
                config_key="runtime.fast_tokenizer_type",
                config_value=name,
                source="enactive.modeling.components.fast_tokenizer",
            )
        )
    return tuple(result)


def component_specs(
    *,
    kind: str | None = None,
    model_type: str | None = None,
    config_scope: str | None = None,
) -> tuple[ComponentSpec, ...]:
    specs: Iterable[ComponentSpec] = _specs()
    if kind:
        normalized_kind = str(kind).strip().lower().replace("-", "_")
        specs = (spec for spec in specs if spec.kind == normalized_kind)
    if model_type:
        normalized_model_type = str(model_type).strip().lower()
        specs = (
            spec
            for spec in specs
            if not spec.compatible_model_modes
            or normalized_model_type in spec.compatible_model_modes
        )
    if config_scope:
        scope = str(config_scope).strip().lower()
        if scope not in COMPONENT_CONFIG_SCOPES:
            raise ValueError(
                f"Unknown component config_scope={config_scope!r}; "
                f"expected one of {sorted(COMPONENT_CONFIG_SCOPES)}"
            )
        specs = (spec for spec in specs if spec.config_scope == scope)
    return tuple(specs)


def component_kinds() -> tuple[str, ...]:
    return tuple(sorted({spec.kind for spec in _specs()}))


def get_component_spec(kind: str, name: str) -> ComponentSpec:
    normalized_kind = str(kind).strip().lower().replace("-", "_")
    normalized_name = str(name).strip().lower().replace("-", "_")
    for spec in component_specs(kind=normalized_kind):
        candidates = {spec.name, *spec.aliases}
        if normalized_name in {candidate.replace("-", "_") for candidate in candidates}:
            return spec
    available = ", ".join(spec.name for spec in component_specs(kind=normalized_kind)) or "<none>"
    raise ValueError(f"Unknown {normalized_kind} component {name!r}. Available: {available}")
