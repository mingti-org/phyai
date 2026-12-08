"""Canonical filename contracts for repository-owned model configurations.

Layerwise presets share the enactive_layerwise__ prefix. The selected
generator_core and optional generator_memory own the suffix grammar; runtime identity comes from YAML.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from enactive.modeling.components.cognitive_map.config import cognitive_map_config_from_model
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.geometry_memory.config import normalize_geometry_memory_config
from enactive.core.config.visual_memory import visual_memory_config_from_model
from enactive.modeling.components.vlm.names import normalize_understander_backend_name
from enactive.core.config.composition import resolved_model_type
from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout
from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.modeling.ops.config import OPERATORS, normalize_operators


EXTERNAL_MODEL_OR_FRAMEWORK_RE = re.compile(
    r"(?:^|_)(?:pi(?:[0-9]+(?:[._][0-9]+)?)?|openpi|rlinf|torch|pytorch|flax|jax|triton|"
    r"deepspeed|accelerate|fsdp|ddp)(?=_|$)",
    re.IGNORECASE,
)
OPERATOR_SUFFIX = rf"(?:_(?P<operator_suffix>(?:{'|'.join(sorted(OPERATORS))})_[a-z0-9_]+))?$"
LAYERWISE_ACTION_MODEL_NAME_RE = re.compile(
    r"^enactive_layerwise__"
    r"(?P<understander>qwen3_vl|qwen3_5(?:_[0-9]+p[0-9]+)?|paligemma2|paligemma|gemma3)_"
    r"action_"
    r"(?P<visual_memory>native|video_vit)_"
    r"(?P<state_route>gen_state|und_state|both_state)"
    r"(?:_(?P<vision_qkv>vision_packed_qkv))?"
    r"(?:_(?P<generator_memory>memory_ttt))?"
    r"(?:_(?P<geometry_memory>vggt_omega_geometry))?"
    r"(?:_(?P<cognitive_map>slot_mlp_cognitive_map))?"
    r"(?:_(?P<action_head>discrete_action_classifier))?"
    r"(?:_(?P<representation>rlt)(?:_(?P<rlt_head>actor_critic))?)?"
    r"(?:_(?P<recipe>g1_init|ovon_init|fused_per_layer_adarms))?"
    + OPERATOR_SUFFIX
)
LAYERWISE_VIDEO_ACTION_MODEL_NAME_RE = re.compile(
    r"^enactive_layerwise__"
    r"(?P<understander>native|qwen3_vl|qwen3_5(?:_[0-9]+p[0-9]+)?|paligemma2|paligemma|gemma3)_"
    r"video_action_"
    r"(?P<generator>nano|omni_2p2|world_action_omni_2p2|factorized_action_omni(?:_2p2)?)"
    r"(?:_(?P<generator_memory>memory_ttt))?"
    + OPERATOR_SUFFIX
)
CONDITIONED_MODEL_NAME_RE = re.compile(
    r"^enactive_conditioned__"
    r"(?P<understander>qwen3_vl|qwen3_5|paligemma2|paligemma|gemma3)_"
    r"(?P<action_core>cross_attention_dit|joint_attention_dit)$"
)
GENERATOR_MODEL_NAME_RE = re.compile(
    r"^enactive_generator__"
    r"(?P<wan>wan2_1_i2v_14b|wan2_2_ti2v_5b)_"
    r"umt5_(?P<text_encoder>xxl|large)_"
    r"clip_(?P<image_encoder>vit_h_14|vit_l_14)_"
    r"(?P<embodiment>droid)$"
)
UNDERSTANDER_MODEL_NAME_RE = re.compile(
    r"^enactive_understander__(?P<understander>paligemma|paligemma2|qwen3_vl|qwen3_5|gemma3)_"
    r"(?P<visual_memory>native|video_vit)_und_state$"
)


def _operator_suffix_matches(model: dict[str, Any], suffix: str | None) -> bool:
    """Match an ordered subset of explicitly selected, non-default numerical conventions."""
    spec = model_operator_spec("layerwise", model["generator_core"])
    selections = normalize_operators(model.get("operators"), allowed=spec.supported)
    if suffix is None:
        return True
    defaults = spec.default_operators()
    remaining = suffix + "_"
    for name, selection in sorted(selections.items()):
        if name not in defaults or selection.numerics != defaults[name].numerics:
            remaining = remaining.removeprefix(f"{name}_{selection.numerics}_")
    return not remaining


def _filename_understander_backend(value: str) -> str:
    if value.startswith("qwen3_5"):
        return "qwen3_5"
    return normalize_understander_backend_name(value)


def model_config_filename_errors(
    filename: str | Path,
    config: dict[str, Any],
) -> tuple[str, ...]:
    """Return filename/content mismatches for one canonical model config."""

    path = Path(filename)
    if path.suffix != ".yaml":
        return ("canonical model config filename must end with .yaml",)
    stem = path.stem
    if EXTERNAL_MODEL_OR_FRAMEWORK_RE.search(stem):
        return ("external policy and framework labels belong in aliases. Use components and numerics in the filename",)
    model_value = config.get("model", config)
    if not isinstance(model_value, dict):
        return ("model configuration must be a mapping",)
    model = model_value
    try:
        model_type = resolved_model_type(config)
    except ValueError as exc:
        return (str(exc),)
    errors: list[str] = []

    if model_type == "layerwise" and model.get("generator_core") == "action_flow":
        match = LAYERWISE_ACTION_MODEL_NAME_RE.fullmatch(stem)
        if match is None:
            return (
                "expected enactive_layerwise__<understander>_action_<visual_memory>_"
                "<state_route>[_vision_packed_qkv][_memory_ttt][_<context>][_<head>][_<variant>]"
                "[_<operator>_<numerics>...].yaml",
            )

        backend = model.get("understander_backend")
        if not isinstance(backend, str) or backend.strip().lower() == "auto":
            errors.append("action_flow requires explicit understander_backend")
        elif _filename_understander_backend(match.group("understander")) != (
            normalize_understander_backend_name(backend)
        ):
            errors.append("understander slot mismatches YAML")

        if match.group("visual_memory") != visual_memory_config_from_model(model)["type"]:
            errors.append("visual-memory slot mismatches YAML")
        if match.group("state_route") != f"{model.get('state_input_mode')}_state":
            errors.append("state-route slot mismatches YAML")

        try:
            layout = normalize_vision_qkv_layout(model.get("vision_qkv_layout"))
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if bool(match.group("vision_qkv")) != (layout == "packed"):
                errors.append("vision_packed_qkv slot mismatches model.vision_qkv_layout")

        geometry = normalize_geometry_memory_config(model.get("geometry_memory"))["type"]
        expected_geometry = "vggt_omega_geometry" if geometry == "vggt_omega" else None
        if match.group("geometry_memory") != expected_geometry:
            errors.append("geometry-memory slot mismatches YAML")

        cognitive = cognitive_map_config_from_model(model)["type"]
        expected_cognitive = "slot_mlp_cognitive_map" if cognitive == "slot_mlp" else None
        if match.group("cognitive_map") != expected_cognitive:
            errors.append("cognitive-map slot mismatches YAML")

        discrete = model.get(
            "discrete_action_classifier",
            model.get("discrete_action_classifier_enabled", False),
        )
        discrete_enabled = bool(discrete.get("enabled")) if isinstance(discrete, dict) else bool(discrete)
        expected_head = "discrete_action_classifier" if discrete_enabled else None
        if match.group("action_head") != expected_head:
            errors.append("action-head slot mismatches YAML")

        if bool(match.group("representation")) != bool(model.get("rlt")):
            errors.append("representation-token slot mismatches YAML")
        if bool(match.group("rlt_head")) != (model.get("rlt_head") is not None):
            errors.append("RLT head slot mismatches YAML")

        if match.group("recipe") == "fused_per_layer_adarms" and model.get("adarms_layout") != "fused_per_layer":
            errors.append("archived recipe does not match model layout")

    elif model_type == "layerwise" and model.get("generator_core") == "video_action_flow":
        match = LAYERWISE_VIDEO_ACTION_MODEL_NAME_RE.fullmatch(stem)
        if match is None:
            return (
                "expected enactive_layerwise__<understander_route>_video_action_<generator_variant>"
                "[_memory_ttt][_<operator>_<numerics>...].yaml",
            )
        vit_enabled = bool(model.get("understander_vit_enabled"))
        filename_backend = match.group("understander")
        if vit_enabled:
            backend = model.get("understander_backend")
            if not isinstance(backend, str) or backend.strip().lower() == "auto":
                errors.append("ViT-enabled video_action_flow requires explicit understander_backend")
            elif _filename_understander_backend(filename_backend) != normalize_understander_backend_name(backend):
                errors.append("understander slot mismatches YAML")
        elif filename_backend != "native":
            errors.append("native route must disable the external VLM")

        latent = model.get("latent_action") or {}
        factorized = model.get("action_factorization") or {}
        if not vit_enabled:
            expected_generator = "nano"
        elif bool(latent.get("enabled")):
            expected_generator = "world_action_omni_2p2"
        elif bool(factorized.get("enabled")):
            expected_generator = (
                "factorized_action_omni_2p2" if filename_backend == "qwen3_vl" else "factorized_action_omni"
            )
        else:
            expected_generator = "omni_2p2"
        if match.group("generator") != expected_generator:
            errors.append("generator-variant slot mismatches YAML")
    elif model_type == "conditioned":
        match = CONDITIONED_MODEL_NAME_RE.fullmatch(stem)
        if match is None:
            return ("expected enactive_conditioned__<understander>_<cross_attention_dit|joint_attention_dit>.yaml",)
        backend = model.get("understander_backend")
        if not isinstance(backend, str) or backend.strip().lower() == "auto":
            errors.append("conditioned requires explicit understander_backend")
        elif _filename_understander_backend(match.group("understander")) != (
            normalize_understander_backend_name(backend)
        ):
            errors.append("understander slot mismatches YAML")
        if match.group("action_core") != model.get("conditioned_action_core"):
            errors.append("action-core slot mismatches YAML")
    elif model_type == "understander":
        match = UNDERSTANDER_MODEL_NAME_RE.fullmatch(stem)
        if match is None:
            return ("expected enactive_understander__<understander>_<native|video_vit>_und_state.yaml",)
        if match.group("understander") != normalize_understander_backend_name(model.get("understander_backend")):
            errors.append("understander slot mismatches YAML")
        if match.group("visual_memory") != visual_memory_config_from_model(model)["type"]:
            errors.append("visual-memory slot mismatches YAML")
        if model.get("state_input_mode", "und") != "und":
            errors.append("understander state-route slot requires und")
    elif model_type == "generator":
        match = GENERATOR_MODEL_NAME_RE.fullmatch(stem)
        if match is None:
            return ("generator filename must match its finite architecture grammar",)
        wan = match.group("wan")
        text_encoder = match.group("text_encoder")
        image_encoder = match.group("image_encoder")
        if (text_encoder, image_encoder) not in {("xxl", "vit_h_14"), ("large", "vit_l_14")} or (
            wan == "wan2_1_i2v_14b" and text_encoder != "xxl"
        ):
            errors.append("generator filename must match a declared component combination")

        # Check only the structural evidence named by the file. This is not a
        # second model specification, and requires no weight loading or path inference.
        from enactive.modeling.models.generator.composition import generator_template_structure

        try:
            components = generator_template_structure(model.get("generator_init_config"))["generator_cfg"]["config"]
        except (TypeError, ValueError) as exc:
            return (*errors, f"generator filename requires valid generator_init_config components: {exc}")

        diffusion = components.get("diffusion_model_cfg")
        vae = components.get("vae_cfg")
        expected_wan = {
            "wan2_1_i2v_14b": ("i2v", 5120, 40, "wan_video_vae"),
            "wan2_2_ti2v_5b": ("ti2v", 3072, 30, "wan_video_vae_38"),
        }[wan]
        if (
            not isinstance(diffusion, dict)
            or not isinstance(vae, dict)
            or diffusion.get("component_type") != "causal_wan_model"
            or (
                diffusion.get("model_type"),
                diffusion.get("dim"),
                diffusion.get("num_layers"),
                vae.get("component_type"),
            )
            != expected_wan
        ):
            errors.append("WAN slot mismatches YAML")

        text_config = components.get("text_encoder_cfg")
        if (
            not isinstance(text_config, dict)
            or text_config.get("component_type") != "wan_text_encoder"
            or text_config.get("dim") != {"xxl": 4096, "large": 1024}[text_encoder]
        ):
            errors.append("text-encoder slot mismatches YAML")
        image_config = components.get("image_encoder_cfg")
        if (
            not isinstance(image_config, dict)
            or image_config.get("component_type") != "wan_image_encoder"
            or image_config.get("clip_arch") != image_encoder
        ):
            errors.append("image-encoder slot mismatches YAML")
        if model.get("embodiment_tag") != f"oxe_{match.group('embodiment')}":
            errors.append("embodiment slot mismatches YAML")
    elif model_type == "tiny":
        if stem != "enactive_tiny__smoke":
            errors.append("Tiny smoke model name must be exact")
    else:
        errors.append(f"unsupported or missing model_type={model_type!r}")

    if model_type == "layerwise" and model.get("generator_core") in {"action_flow", "video_action_flow"}:
        try:
            if not _operator_suffix_matches(model, match.group("operator_suffix")):
                errors.append("operator suffix mismatches model.operators")
            memory_type = normalize_generator_memory_config(model.get("generator_memory"))["type"]
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        else:
            if bool(match.group("generator_memory")) != (memory_type == "ttt"):
                errors.append("generator-memory slot mismatches YAML")

    return tuple(errors)
