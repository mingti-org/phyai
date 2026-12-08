from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from enactive.core.checkpoint.hygiene import _RETIRED_MODEL_IDENTITIES
from enactive.modeling.components.catalog import get_component_spec
from enactive.modeling.components.discrete_action_head import normalize_discrete_action_classifier_config
from enactive.modeling.components.cognitive_map.config import (
    COGNITIVE_MAP_MODEL_ALIASES,
    cognitive_map_config_from_model,
    validate_cognitive_map_model_source,
)
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.geometry_memory.config import (
    normalize_geometry_memory_config,
    reject_flat_geometry_memory_fields,
)
from enactive.core.config.visual_memory import (
    VIDEO_VIT_MODEL_DEFAULTS,
    VISUAL_MEMORY_MODEL_ALIASES,
    validate_model_history_source,
    visual_memory_config_from_model,
)
from enactive.modeling.components.vlm.names import (
    UNDERSTANDER_BACKEND_SPECS,
    normalize_understander_backend_name,
    resolve_understander_backend_name,
    understander_backend_component_metadata,
    understander_backend_numerical_capabilities,
)
from enactive.modeling.components.vlm.attention_config import (
    validate_vision_attention_selection,
    vision_selection_from_vlm_request,
)
from enactive.modeling.models.common.state_input import normalize_state_input_mode
from enactive.modeling.models.common.generator_attention import (
    normalize_generator_attention_layout,
    normalize_generator_visibility_mode,
)
from enactive.modeling.models.common.model_catalog import model_component_specs, model_execution_spec
from enactive.modeling.models.common.operator_config import validate_operator_config
from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout
from enactive.modeling.models.common.layout_config import (
    JOINT_TRAINING_ATTENTION_EXECUTIONS,
    normalize_training_attention_execution,
)
from enactive.modeling.models.layerwise.components import (
    generator_core_from_config,
    generator_core_spec,
    registered_generator_cores,
)
from enactive.modeling.ops.config import normalize_operators
from enactive.modeling.ops.arithmetic_spec import (
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
    ROTARY_PROVIDER_INHERIT,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


GENERATOR_BY_MODEL_TYPE = {
    "conditioned": "conditioned_dit",
    "generator": "wan_video_action",
}


def model_section(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("model", config)
    if not isinstance(value, dict):
        raise ValueError("model configuration must be a mapping")
    reject_flat_geometry_memory_fields(value)
    validate_operator_config(value)
    retired = sorted(key for key in value if str(key).startswith("ttt_"))
    if retired:
        raise ValueError(f"Unsupported model fields {retired}; configure model.generator_memory")
    return value


def resolved_model_type(config: dict[str, Any]) -> str:
    """Return the sole model-family selector used by model YAML files.

    ``model_type`` is deliberately the same identity that is serialized in a
    checkpoint ``config.json``.  Keeping one selector makes model composition,
    checkpoint dispatch, and runtime validation agree without a second mode
    field that can drift.
    """

    model = model_section(config)
    for retired_selector in ("model_mode", "architecture_family", "model_family"):
        if retired_selector in model:
            raise ValueError(
                f"model.{retired_selector} is retired; use model.model_type and migrate the checkpoint "
                "with `enactive ckpt migrate-model-type` before loading it"
            )
    model_type = str(model.get("model_type") or "").strip().lower()
    if "component_type" in model:
        raise ValueError("Model configs require model_type; component_type belongs to component assets")
    if not model_type:
        raise ValueError("model.model_type is required")
    retired_types = {
        "pi": "model_type: layerwise and generator_core: action_flow",
        "cosmos3": "model_type: layerwise and generator_core: video_action_flow",
        "dreamzero": "model_type: generator",
        "layer_conditioned": "model_type: layerwise and retain the explicit generator_core",
        "conditioned_action": "model_type: conditioned",
        "generator_owned": "model_type: generator",
    }
    if model_type in retired_types:
        raise ValueError(
            f"model.model_type={model_type!r} is retired; rewrite the model YAML with "
            f"{retired_types[model_type]}. Migrate existing checkpoints explicitly with "
            "`enactive ckpt migrate-model-type` before loading them"
        )
    if model_type in _RETIRED_MODEL_IDENTITIES:
        raise ValueError(
            f"model.model_type={model_type!r} is retired; select a supported architecture "
            "and re-export any checkpoint that uses the retired identity."
        )
    if model_type == "layerwise":
        generator_core_from_config(model)
    elif "generator_core" in model:
        raise ValueError("model.generator_core belongs only to model_type=layerwise")
    if model_type != "layerwise" and model.get("generator_memory") is not None:
        raise ValueError("model.generator_memory belongs only to model_type=layerwise")
    return model_type


def _model_spec(model_type: str, model: dict[str, Any]):
    return next(
        (spec for spec in model_component_specs(dict(model, model_type=model_type)) if spec.name == model_type), None
    )


def _selected_generator(model_type: str, model: dict[str, Any]) -> str:
    if model_type == "layerwise":
        return generator_core_from_config(model)
    return GENERATOR_BY_MODEL_TYPE.get(model_type, "custom")


def _model_vlm_config(model: dict[str, Any]) -> dict[str, Any]:
    config = model.get("vlm_config")
    if isinstance(config, str):
        config = json.loads(config)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("model.vlm_config must be a mapping")
    return config


def _vlm_backend_name(model: dict[str, Any]) -> str:
    if "vlm_backend" in model:
        raise ValueError("model.vlm_backend is retired; use understander_backend")
    selected = resolve_understander_backend_name(
        model.get("understander_backend"),
        _model_vlm_config(model).get("backend"),
    )
    if selected is not None:
        return selected
    return "auto"


def _vlm_backend_contract(model: dict[str, Any]) -> tuple[str, frozenset[str] | None]:
    """Resolve the backend and its declared numerical capability contract."""

    backend = _vlm_backend_name(model)
    explicit = model.get("understander_backend")
    nested_backend = _model_vlm_config(model).get("backend")
    if explicit is None and nested_backend is None and backend == "auto":
        # The source checkpoint may still provide the backend identity.  Do not
        # invent a capability contract before loading that identity; runtime
        # construction performs the authoritative backend validation.
        return backend, None
    return backend, understander_backend_numerical_capabilities(backend)


def _validate_model_memory_source(model: dict[str, Any]) -> None:
    moves = []
    for key in sorted(key for key in model if isinstance(key, str)):
        name = key.replace("-", "_")
        if name in VISUAL_MEMORY_MODEL_ALIASES:
            child = "type" if name == "visual_memory_type" else name.removeprefix("video_vit_")
            moves.append(f"model.{key} to model.visual_memory.{child}")
        elif name in COGNITIVE_MAP_MODEL_ALIASES:
            child = name.removeprefix("cognitive_map_")
            moves.append(f"model.{key} to model.cognitive_map.{child}")
    if moves:
        raise ValueError(f"Model YAML rejects retired aliases. Move {', '.join(moves)}.")
    validate_cognitive_map_model_source(model.get("cognitive_map", model.get("cognitive-map")))


def validate_model_source_ownership(model: dict[str, Any]) -> None:
    """Validate fields exclusive to Model YAML, before loading or exporting any artifact."""
    _validate_model_memory_source(model)
    family = str(model.get("model_type") or "").strip().lower()
    core = str(model.get("generator_core") or "").strip().lower()
    if "inject_rel_pose_generator" in model and (family, core) != ("layerwise", "action_flow"):
        if family == "conditioned":
            raise ValueError("Conditioned derives model.inject_rel_pose_generator at export from conditioned_action_core; omit it")
        raise ValueError("model.inject_rel_pose_generator belongs only to Layerwise Action Flow")
    if "compute_dtype" in model and (family, core) != ("layerwise", "video_action_flow"):
        raise ValueError(
            "model.compute_dtype belongs only to Layerwise Video Action Flow. "
            "Configure training compute at runtime.compute_precision."
        )
    if "backend" in _model_vlm_config(model):
        raise ValueError("model.vlm_config.backend is checkpoint metadata. Select model.understander_backend in Model YAML.")
    if model.get("visual_memory") is not None:
        validate_model_history_source(visual_memory_config_from_model(model))
    if model.get("rlt") is not None:
        from enactive.modeling.components.representation_tokens import rlt_config_mapping

        if "input_dim" in rlt_config_mapping(model["rlt"]):
            raise ValueError("model.rlt.input_dim is derived from the understander hidden width; omit it")
    if model.get("rlt_head") is not None:
        from enactive.modeling.components.rlt.config import normalize_rlt_head

        execution = model_execution_spec(resolved_model_type(model), model)
        if "rlt_head" not in getattr(execution, "structural_fields", ()):
            raise ValueError("model.rlt_head requires a policy core with RLT representation support")
        normalize_rlt_head(model["rlt_head"], rlt=model.get("rlt"))
    if family == "conditioned":
        from enactive.modeling.models.conditioned.config import conditioned_structure_mapping

        bridge = conditioned_structure_mapping(model.get("bridge_config"), field="bridge_config")
        if "vlm_hidden_dim" in bridge:
            raise ValueError("model.bridge_config.vlm_hidden_dim is derived from the understander hidden width; omit it")
    if family == "generator":
        from enactive.modeling.models.generator.composition import generator_template_structure

        template = model.get("generator_init_config")
        if template is not None:
            action_dim = model.get("action_dim")
            generator_template_structure(template, source_action_dim=32 if action_dim is None else action_dim)


def model_composition_errors(config: dict[str, Any]) -> tuple[str, ...]:
    """Check component capabilities without loading checkpoints, paths, or weights."""
    errors: list[str] = []
    try:
        model = model_section(config)
        family = resolved_model_type(config)
        core = model.get("generator_core")
        # Config validation must not infer a composition from a checkpoint on disk.
        execution = model_execution_spec(family, model)
        selected = normalize_operators(model.get("operators"), allowed=execution.operators.supported)
        operator_defaults = execution.operators.default_operators()
        operator_fields = operator_defaults | selected
        capabilities = execution.capabilities
        memory = visual_memory_config_from_model(model)
        cognitive = cognitive_map_config_from_model(model)
    except (TypeError, ValueError) as exc:
        return (str(exc),)

    try:
        components = selected_components(config)
        allowed_backends = getattr(execution, "supported_understander_backends", ())
        for kind, names in components.items():
            if kind == "model":
                continue
            for name in names:
                if name in {"auto", "custom"}:
                    continue
                component = get_component_spec(kind, name)
                if component.compatible_model_modes and family not in component.compatible_model_modes:
                    errors.append(
                        f"{component.id} is not compatible with model_type={family!r}; choose a supported component"
                    )
                missing = component.requires - capabilities.enabled_names()
                if missing:
                    errors.append(
                        f"{component.id} requires {sorted(missing)}; disable it or choose a core providing these capabilities"
                    )
                if kind == "vlm_backend" and allowed_backends and name not in allowed_backends:
                    errors.append(
                        f"model.understander_backend={name!r} is unsupported by this generator composition; choose from {sorted(allowed_backends)}"
                    )
        for field, normalize, allowed in (
            ("generator_attention_layout", normalize_generator_attention_layout, execution.generator_attention.layouts),
            (
                "generator_visibility_mode",
                normalize_generator_visibility_mode,
                execution.generator_attention.visibility_modes,
            ),
        ):
            if model.get(field) is not None and normalize(model[field]) not in allowed:
                errors.append(
                    f"model.{field}={model[field]!r} is unsupported by this composition; supported={sorted(allowed)}"
                )
        backend, numerical_capabilities = _vlm_backend_contract(model)
        projection = normalize_vision_qkv_layout(model.get("vision_qkv_layout"))
        if projection == "packed":
            if numerical_capabilities is not None and "vision_qkv_packed" not in numerical_capabilities:
                errors.append(
                    f"model.vision_qkv_layout={projection!r} requires the selected understander "
                    "backend capability 'vision_qkv_packed'"
                )
        vision_request = _model_vlm_config(model).get("attn_implementation")
        vision_selection = operator_fields.get("vision_attention")
        supported = UNDERSTANDER_BACKEND_SPECS.get(backend, {}).get(
            "custom_vision_attention_selections",
            (),
        )
        if vision_selection is None:
            vision_selection = vision_selection_from_vlm_request(vision_request)
        validate_vision_attention_selection(
            vision_selection,
            supported_custom=supported,
            projection=projection,
            scaling=operator_fields.get("vision_attention_scaling"),
        )
        requirements = {
            "rms_norm": (RMS_NORM_PROVIDER_INHERIT, "rms_norm_shared_fp32"),
            "pixel_normalization": (PIXEL_NORM_TENSOR_RESCALE_EAGER, "pixel_normalization_fp32_divide"),
            "vision_attention_scaling": (VISION_SCALING_TENSOR_DIVIDE_EAGER, "vision_attention_scalar_multiply"),
            "text_embedding_scaling": (TEXT_SCALING_TENSOR_MULTIPLY_EAGER, "text_embedding_scalar_multiply"),
            "rotary_embedding": (ROTARY_PROVIDER_INHERIT, "rotary_compiled"),
            "gelu": (GELU_FLAX_TANH_EAGER, "gelu_override"),
            "glu": (GLU_PRODUCT_EAGER, "glu_compiled"),
        }
        for name, (default, capability) in requirements.items():
            if (
                name in selected
                and (default is None or selected[name] != default)
                and numerical_capabilities is not None
                and capability not in numerical_capabilities
            ):
                errors.append(
                    f"model.operators.{name} requires "
                    f"the selected understander backend capability {capability!r}"
                )
        attention_execution = normalize_training_attention_execution(model.get("training_attention_execution"))
        if attention_execution in JOINT_TRAINING_ATTENTION_EXECUTIONS:
            if core == "action_flow" and model.get("adarms_layout") not in {None, "split_per_norm"}:
                errors.append(
                    f"model.training_attention_execution={attention_execution!r} requires adarms_layout='split_per_norm'"
                )
            if operator_fields.get("mot_attention") not in {
                None,
                ATTENTION_SCALED_DOT_PRODUCT_SDPA,
                ATTENTION_QK_SOFTMAX_FP32_EAGER,
            }:
                errors.append(
                    f"model.training_attention_execution={attention_execution!r} requires "
                    "model.operators.mot_attention with backend torch_sdpa or torch_eager"
                )
            if normalize_generator_memory_config(model.get("generator_memory"))["type"] != "none":
                errors.append(
                    f"model.training_attention_execution={attention_execution!r} does not support generator_memory"
                )
    except (TypeError, ValueError) as exc:
        errors.append(str(exc))

    fields = frozenset().union(*(generator_core_spec(name).structural_fields for name in registered_generator_cores()))
    supported = getattr(execution, "structural_fields", frozenset())
    for field in sorted(fields):
        if model.get(field) is not None and field not in supported:
            owners = [
                name for name in registered_generator_cores() if field in generator_core_spec(name).structural_fields
            ]
            errors.append(
                f"model.{field} requires model_type=layerwise with generator_core={owners}; remove it from {family}/{core}"
            )
    if core == "video_action_flow":
        from enactive.modeling.models.layerwise.video_action_flow.config import normalize_action_config

        try:
            normalize_action_config(
                action_dim=model.get("action_dim", 16),
                generator_visibility_mode=model.get("generator_visibility_mode", "all_visible"),
                latent_action=model.get("latent_action"),
                action_factorization=model.get("action_factorization"),
            )
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    if model.get("rlt") is not None:
        from enactive.modeling.components.representation_tokens import normalize_rlt_config

        try:
            normalize_rlt_config(model["rlt"])
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    elif model.get("rlt_actor") is not None:
        errors.append("model.rlt_actor requires model.rlt representation tokens")
    if model.get("understander_vit_enabled") is False and cognitive["enabled"] and cognitive["use_visual"]:
        errors.append(
            "model.cognitive_map.use_visual requires understander_vit_enabled; enable the vision encoder or set use_visual=false"
        )

    if family == "understander":
        max_tokens = model.get("action_token_max_length", 256)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 2:
            errors.append("model.action_token_max_length must be an integer of at least 2")
        for key, value in model.items():
            if value is not None and (
                key.startswith(("generator_", "conditioned_"))
                or key
                in {
                    "training_attention_execution",
                    "vision_qkv_layout",
                    "adarms_layout",
                    "flow_matching_loss_reduction",
                    "flow_matching_padding_mode",
                    "num_inference_steps",
                }
            ):
                errors.append(
                    f"model.{key}: understander predicts action tokens directly and does not accept generator/flow fields"
                )
    elif "action_token_max_length" in model:
        errors.append("model.action_token_max_length belongs to model_type=understander")

    if family == "generator":
        from enactive.modeling.models.generator.composition import normalize_generator_spec

        for field in ("understander_backend", "understander_architecture"):
            if model.get(field) is not None:
                errors.append(f"model.{field} is not consumed by Generator; configure its text/image encoders")
        if model.get("state_input_mode", "gen") != "gen":
            errors.append("Generator consumes state in its generation core; state_input_mode must be 'gen'")
        if model.get("generator_cfg"):
            try:
                normalize_generator_spec(model["generator_cfg"])
            except (TypeError, ValueError) as exc:
                errors.append(str(exc))

    if family == "conditioned":
        from enactive.modeling.models.conditioned.assembly import (
            resolve_conditioned_assembly,
            validate_conditioned_guidance_scale,
        )
        from enactive.modeling.models.conditioned.config import conditioned_structure_mapping

        try:
            assembly = resolve_conditioned_assembly(
                action_core=model.get("conditioned_action_core"),
                condition_source=model.get("conditioned_condition_source"),
                condition_projector=model.get("conditioned_condition_projector"),
            )
            if assembly.requires_latent_tokens and model.get("conditioned_condition_visual_layer_index") is not None:
                errors.append(
                    "model.conditioned_condition_visual_layer_index requires understander_hidden_states; remove visual-layer mixing for latent_tokens"
                )
            structure = conditioned_structure_mapping(model.get("dit_config"), field="dit_config")
            generator = conditioned_structure_mapping(structure.get("generator_cfg"), field="dit_config.generator_cfg")
            validate_conditioned_guidance_scale(assembly.action_core, generator.get("cfg_scale"))
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        count = model.get("num_latent_tokens")
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            errors.append("model.num_latent_tokens must be a positive integer")

    backend = None
    if family in {"layerwise", "conditioned", "understander"}:
        try:
            backend = _vlm_backend_name(model)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    if memory["type"] == "video_vit":
        history = memory.get("history") or {}
        physical_history = bool(history) and (
            (history.get("sampling") or {}).get("mode", "timestamp") == "timestamp"
        )
        if physical_history and not capabilities.supports_observation_history:
            errors.append(
                "model.visual_memory.history requires supports_observation_history; choose a model providing this capability"
            )
        if backend not in {None, "auto"}:
            host = understander_backend_component_metadata(backend)["visual_memory_capabilities"]
            mode = memory.get("temporal_attn_mode", "joint_causal_replace")
            if mode not in host["temporal_attention_modes"]:
                errors.append(
                    f"model.visual_memory.temporal_attn_mode={mode!r} is unsupported by {backend}; choose one of {host['temporal_attention_modes']}"
                )
            output_mode = memory.get("output_mode", "current_only")
            if output_mode not in host["output_modes"]:
                errors.append(
                    f"model.visual_memory.output_mode={output_mode!r} is unsupported by {backend}; choose one of {host['output_modes']}"
                )
            if physical_history and not host["physical_observation_history"]:
                errors.append(
                    f"model.visual_memory.history timestamp sampling is unsupported by {backend}; choose a visual host providing physical_observation_history"
                )
            if (
                physical_history
                and host["physical_observation_history"]
                and memory.get("output_mode", "current_only") != "current_only"
            ):
                errors.append(
                    "model.visual_memory.output_mode must be current_only for physical observation history; full_tokens would omit the history input"
                )
    return tuple(dict.fromkeys(errors))


def validate_model_composition(config: dict[str, Any]) -> None:
    """Reject unsupported component combinations in source or resolved configs."""
    errors = model_composition_errors(config)
    if errors:
        raise ValueError("; ".join(errors))


def validate_policy_model_yaml(config: dict[str, Any]) -> None:
    """Check a full Model against the selected core and the Stage 1 source argument schema."""
    from enactive.core.config.validation import validate_config_bundle
    from enactive.training.sft.cli_config import model_yaml_fields

    model = model_section(config)
    family = resolved_model_type(config)
    fields = model_yaml_fields(family, model.get("generator_core"))
    unknown = model.keys() - fields.keys()
    if unknown:
        raise ValueError(f"Unsupported model fields for {family}/{model.get('generator_core')}: {sorted(map(str, unknown))}")
    report = validate_config_bundle(model_config=config, training_yaml_sources={"model": "policy Model"})
    if report.errors:
        raise ValueError("; ".join(issue.message for issue in report.errors))


def model_source_composition_errors(config: dict[str, Any]) -> tuple[str, ...]:
    """Check a Model YAML draft for component and source-field errors."""
    errors = model_composition_errors(config)
    try:
        validate_model_source_ownership(model_section(config))
    except (TypeError, ValueError) as exc:
        message = str(exc)
        if message not in errors:
            return (*errors, message)
    return errors


def selected_components(config: dict[str, Any]) -> dict[str, list[str]]:
    model = model_section(config)
    model_type = resolved_model_type(config)
    action_heads = [
        "autoregressive_tokens"
        if model_type == "understander"
        else ("custom" if _selected_generator(model_type, model) == "custom" else "continuous")
    ]
    discrete = normalize_discrete_action_classifier_config(
        model.get("discrete_action_classifier", model.get("discrete_action_classifier_enabled", False))
    )
    if discrete["enabled"]:
        action_heads.append("discrete_classifier")
    if model.get("rlt_head") is not None:
        from enactive.modeling.components.rlt.config import normalize_rlt_head

        head = normalize_rlt_head(model["rlt_head"], rlt=model.get("rlt"))
        action_heads.append(head["component_type"])
    components = {
        "model": [model_type],
        "action_head": action_heads,
    }
    if model_type != "understander":
        components["generator"] = [_selected_generator(model_type, model)]
    if model_type == "layerwise":
        components["generator_memory"] = [normalize_generator_memory_config(model.get("generator_memory"))["type"]]
    if model_type in {"layerwise", "conditioned", "understander"}:
        components["vlm_backend"] = [_vlm_backend_name(model)]
        components["state_input"] = [
            normalize_state_input_mode(model.get("state_input_mode", "und" if model_type == "understander" else "gen"))
        ]
    for kind, selected, disabled in (
        ("visual_memory", visual_memory_config_from_model(model)["type"], "native"),
        ("geometry_memory", normalize_geometry_memory_config(model.get("geometry_memory"))["type"], "none"),
        (
            "cognitive_map",
            cognitive_map_config_from_model(model)["type"],
            "none",
        ),
    ):
        if model_type in {"layerwise", "understander"} or selected != disabled:
            components[kind] = [selected]
    return components


def explain_model_config(config: dict[str, Any]) -> dict[str, Any]:
    model_type = resolved_model_type(config)
    spec = _model_spec(model_type, model_section(config))
    components = selected_components(config)
    return {
        "model_type": model_type,
        "summary": spec.summary if spec is not None else "Locally scaffolded model family.",
        "capabilities": sorted(spec.provides) if spec is not None else [],
        "capability_properties": spec.property_dict() if spec is not None else {},
        "components": components,
        "model": deepcopy(model_section(config)),
    }


def _check_selection(model_type: str, model: dict[str, Any], kind: str, name: str):
    spec = get_component_spec(kind, name)
    if spec.compatible_model_modes and model_type not in spec.compatible_model_modes:
        compatible = ", ".join(sorted(spec.compatible_model_modes))
        raise ValueError(
            f"{spec.id} is not compatible with model_type={model_type!r}; compatible model types: {compatible}"
        )
    model_spec = _model_spec(model_type, model)
    if model_spec is not None:
        missing = spec.requires - model_spec.provides
        if missing:
            raise ValueError(
                f"{spec.id} requires capabilities {sorted(missing)}, but model:{model_type} does not provide them"
            )
    return spec


def compose_model_config(
    base_config: dict[str, Any],
    *,
    selections: dict[str, str | None],
) -> dict[str, Any]:
    """Compose a draft; validate after the caller applies its field overrides."""
    result = deepcopy(base_config)
    if "model" not in result:
        result = {"model": result}
    model = model_section(result)
    _validate_model_memory_source(model)
    model_type = resolved_model_type(result)

    for kind, raw_name in selections.items():
        if raw_name is None:
            continue
        name = (
            normalize_understander_backend_name(raw_name)
            if kind == "vlm_backend"
            else str(raw_name).strip().lower().replace("-", "_")
        )
        spec = _check_selection(model_type, model, kind, name)
        if spec.config_scope not in {"family", "model"}:
            raise ValueError(
                f"{spec.id} belongs to config_scope={spec.config_scope!r}; model compose only writes model YAML"
            )
        if kind == "vlm_backend":
            model["understander_backend"] = name
        elif kind == "generator":
            expected = GENERATOR_BY_MODEL_TYPE.get(model_type)
            if spec.config_key == "model.generator_core":
                model["generator_core"] = spec.config_value
            elif name != expected:
                raise ValueError(
                    f"model_type={model_type!r} owns generator={expected!r}; choose a base YAML for the {name!r} family"
                )
        elif kind == "generator_memory":
            model["generator_memory"] = normalize_generator_memory_config({"type": name})
        elif kind == "visual_memory":
            memory = visual_memory_config_from_model(model, selected_type=name)
            if name == "video_vit":
                for key in ("temporal_attention_every", "temporal_causal", "output_mode"):
                    memory.setdefault(key, VIDEO_VIT_MODEL_DEFAULTS[key])
                backend = _vlm_backend_name(model)
                modes = (
                    understander_backend_component_metadata(backend)["visual_memory_capabilities"][
                        "temporal_attention_modes"
                    ]
                    if backend != "auto"
                    else ("same_patch", "joint_causal", "joint_causal_replace")
                )
                memory.setdefault(
                    "temporal_attn_mode",
                    "joint_causal_replace" if "joint_causal_replace" in modes else "joint_causal",
                )
            else:
                for key in VIDEO_VIT_MODEL_DEFAULTS:
                    memory.pop(key, None)
            model["visual_memory"] = memory
        elif kind == "geometry_memory":
            model["geometry_memory"] = {"enabled": name != "none", "type": name}
        elif kind == "cognitive_map":
            model["cognitive_map"] = {"enabled": name != "none", "type": name}
        elif kind == "state_input":
            model["state_input_mode"] = name
        elif spec.config_key == "model.rlt_head":
            if model.get("rlt_head") is None:
                model["rlt_head"] = deepcopy(spec.config_value)
        elif kind == "action_head":
            model["discrete_action_classifier_enabled"] = name == "discrete_classifier"
        else:
            raise ValueError(f"Component kind {kind!r} is not composable from a model YAML")
    return result
