"""Resolve Generator component dimensions before allocating weights."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, asdict
from inspect import Parameter, signature
import json
from typing import Any

from enactive.modeling.models.common.component_factory import component_constructor
from enactive.modeling.models.generator.component_registry import register_generator_component_types

VAE_LAYOUTS = {"wan_video_vae": (16, 8), "wan_video_vae_38": (48, 16)}
CLIP_WIDTHS = {"vit_h_14": 1280, "vit_l_14": 1024}
GENERATOR_INIT_FIELDS = (
    "action_dim", "action_horizon", "compute_dtype", "embodiment_tag",
    "hidden_size", "tokenizer_path", "understander_cfg", "generator_cfg",
)
_COMPONENT_TYPES = {
    "diffusion_model_cfg": ("causal_wan_model",),
    "text_encoder_cfg": ("wan_text_encoder",),
    "image_encoder_cfg": ("wan_image_encoder",),
    "vae_cfg": tuple(VAE_LAYOUTS),
}
_DIFFUSION_BINDINGS = {
    "text_dim": "text_encoder_cfg.dim",
    "clip_dim": "image_encoder_cfg.clip_arch",
    "in_dim": "VAE and first-frame conditioning",
    "out_dim": "vae_cfg latent width",
    "frame_seqlen": "target video dimensions and VAE/patch strides",
    "num_frame_per_block": "generator num_frame_per_block",
    "action_dim": "generator action_dim",
}


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer; got {value!r}")
    return value


def _derived(config: dict[str, Any], field: str, expected: int) -> None:
    declared = config.get(field)
    if declared is not None and _positive_int(declared, field) != expected:
        raise ValueError(
            f"diffusion_model_cfg.{field}={declared} conflicts with {_DIFFUSION_BINDINGS[field]} ({expected}); "
            "remove the override to derive it"
        )
    config[field] = expected


def _check_component_type(field: str, component_type: Any) -> None:
    choices = _COMPONENT_TYPES[field]
    if component_type not in choices:
        raise ValueError(f"{field} must select one of {sorted(choices)}")


def normalize_generator_structure(
    config: dict[str, Any], *, action_dim: int | None = None, action_horizon: int | None = None,
) -> dict[str, Any]:
    """Derive tensor interfaces; explicit conflicting checkpoint dimensions fail.

    Component choices own feature/latent widths. The target video canvas owns
    the patch count. Returned values are serialized with the model checkpoint.
    """
    from enactive.modeling.models.generator.backbone_config import CausalVideoActionGeneratorConfig

    CausalVideoActionGeneratorConfig.validate_fields(
        {key: value for key, value in config.items() if key != "component_type"}
    )
    result = deepcopy(config)
    for field, choices in _COMPONENT_TYPES.items():
        value = result.get(field)
        if isinstance(value, dict) and len(choices) == 1:
            value.setdefault("component_type", choices[0])
        _check_component_type(field, value.get("component_type") if isinstance(value, dict) else None)
    for field, resolved in (("action_dim", action_dim), ("action_horizon", action_horizon)):
        if resolved is None:
            continue
        declared = result.get(field)
        if declared is not None and _positive_int(declared, field) != resolved:
            raise ValueError(f"generator_cfg.config.{field}={declared} conflicts with policy {field}={resolved}")
        result[field] = resolved
    diffusion = result["diffusion_model_cfg"]
    text = result["text_encoder_cfg"]
    image = result["image_encoder_cfg"]
    vae = result["vae_cfg"]
    z_dim, spatial_factor = VAE_LAYOUTS[vae["component_type"]]
    if vae.get("z_dim", z_dim) != z_dim:
        raise ValueError(
            f"vae_cfg.z_dim must be {z_dim} for {vae['component_type']}; its normalization statistics have fixed width"
        )
    vae["z_dim"] = z_dim
    clip_arch = image.get("clip_arch", "vit_h_14")
    if clip_arch not in CLIP_WIDTHS:
        raise ValueError(f"Unknown image_encoder_cfg.clip_arch={clip_arch!r}; choose from {sorted(CLIP_WIDTHS)}")
    _derived(diffusion, "text_dim", _positive_int(text.get("dim", 4096), "text_encoder_cfg.dim"))
    _derived(diffusion, "clip_dim", CLIP_WIDTHS[clip_arch])
    concatenate = diffusion.get("concat_first_frame_latent", True)
    if not isinstance(concatenate, bool):
        raise ValueError("diffusion_model_cfg.concat_first_frame_latent must be boolean")
    _derived(diffusion, "in_dim", 2 * z_dim + 4 if concatenate else z_dim)
    _derived(diffusion, "out_dim", z_dim)
    patch = diffusion.get("patch_size", (1, 2, 2))
    if not isinstance(patch, (list, tuple)) or len(patch) != 3:
        raise ValueError("diffusion_model_cfg.patch_size must contain three positive integers")
    pt, ph, pw = (_positive_int(v, "diffusion_model_cfg.patch_size") for v in patch)
    if pt != 1:
        raise ValueError("Generator causal frame blocks require patch_size[0]=1")
    height, width = result.get("target_video_height"), result.get("target_video_width")
    if height is not None or width is not None:
        height = _positive_int(height, "target_video_height")
        width = _positive_int(width, "target_video_width")
        if height % spatial_factor or width % spatial_factor:
            raise ValueError(f"target video dimensions must be divisible by VAE spatial stride {spatial_factor}")
        latent_height, latent_width = height // spatial_factor, width // spatial_factor
        frame_tokens = ((latent_height + ph - 1) // ph) * ((latent_width + pw - 1) // pw)
        _derived(diffusion, "frame_seqlen", frame_tokens)
    elif diffusion.get("frame_seqlen") is None:
        raise ValueError(
            "Generator requires target_video_height/width to derive frame_seqlen, or an explicit frame_seqlen for native-size inputs"
        )
    else:
        _positive_int(diffusion["frame_seqlen"], "diffusion_model_cfg.frame_seqlen")
    frames_per_block = _positive_int(
        result.get("num_frame_per_block", diffusion.get("num_frame_per_block", 1)), "num_frame_per_block",
    )
    _derived(diffusion, "num_frame_per_block", frames_per_block)
    result["num_frame_per_block"] = frames_per_block
    action_dim = result.get("action_dim")
    if action_dim is not None:
        _derived(diffusion, "action_dim", _positive_int(action_dim, "action_dim"))
    horizon = result.get("action_horizon")
    if horizon is not None:
        horizon = _positive_int(horizon, "action_horizon")
        block_actions = _positive_int(diffusion.get("num_action_per_block", 32), "num_action_per_block")
        if horizon % block_actions:
            raise ValueError(
                f"action_horizon must be divisible by diffusion_model_cfg.num_action_per_block={block_actions}; "
                f"got {horizon}"
            )
    return result


def normalize_generator_spec(
    spec: dict[str, Any], *, action_dim: int | None = None, action_horizon: int | None = None,
) -> dict[str, Any]:
    """Normalize the native generation component shared by YAML and checkpoints."""
    component_type = "causal_video_action_generator"
    config_type = "causal_video_action_generator_config"
    if not isinstance(spec, dict) or spec.get("component_type", component_type) != component_type:
        raise ValueError("generator_cfg.component_type must be causal_video_action_generator")
    inner = spec.get("config")
    if not isinstance(inner, dict) or inner.get("component_type", config_type) != config_type:
        raise ValueError("generator_cfg.config must select causal_video_action_generator_config")
    return {
        **spec, "component_type": component_type,
        "config": normalize_generator_structure(
            {**inner, "component_type": config_type}, action_dim=action_dim, action_horizon=action_horizon,
        ),
    }


def _is_preparation_field(key: str) -> bool:
    return key.endswith(("_path", "_repo", "_dir")) or key in {"skip_component_loading", "prior_initialized_modules"}


def _is_model_yaml_field(key: str) -> bool:
    return not key.startswith("_") and not _is_preparation_field(key) and key not in {
        "action_dim", "action_horizon", "defer_lora_injection", "train_architecture", "use_gradient_checkpointing",
    }


def _constructor_defaults(component_type: str) -> dict[str, Any]:
    defaults = {}
    for parameter in signature(component_constructor(component_type)).parameters.values():
        if parameter.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            continue
        if _is_model_yaml_field(parameter.name):
            value = parameter.default
            if value is Parameter.empty:
                defaults[parameter.name] = MISSING
            else:
                defaults[parameter.name] = list(value) if isinstance(value, tuple) else deepcopy(value)
    return defaults


def _component_yaml_defaults(field: str, selection: str | None) -> dict[str, Any]:
    """Keep only shared arguments until a variant selects its own constructor."""
    choices = _COMPONENT_TYPES[field]
    if selection is not None:
        _check_component_type(field, selection)
        choices = (selection,)
    defaults, *alternatives = map(_constructor_defaults, choices)
    for alternative in alternatives:
        defaults = {
            key: value if value == alternative[key] else None
            for key, value in defaults.items() if key in alternative
        }
    if field == "vae_cfg":
        defaults.pop("z_dim", None)
        defaults["component_type"] = selection if selection is not None else MISSING
    elif field == "diffusion_model_cfg":
        for key in _DIFFUSION_BINDINGS.keys() - {"frame_seqlen"}:
            defaults.pop(key, None)
        defaults["frame_seqlen"] = None
        defaults["model_type"] = MISSING
    return defaults


def generator_template_defaults(config_values: dict[str, Any], *, vae_type: str | None) -> dict[str, Any]:
    """Project new-model defaults from the Wan config and registered component constructors."""
    from enactive.modeling.models.generator.backbone_config import CausalVideoActionGeneratorConfig

    register_generator_component_types()
    template = {
        key: config_values[key] for key in GENERATOR_INIT_FIELDS
        if _is_model_yaml_field(key) and key not in {"compute_dtype", "embodiment_tag"}
    }
    backbone = {
        key: value for key, value in asdict(CausalVideoActionGeneratorConfig()).items()
        if _is_model_yaml_field(key)
    }
    for field in _COMPONENT_TYPES:
        backbone[field] = _component_yaml_defaults(field, vae_type if field == "vae_cfg" else None)
    template["generator_cfg"] = {"config": backbone}
    return template


def generator_template_structure(
    template: dict | str, *, source_action_dim: int | None = None,
) -> dict:
    """Return immutable Wan component constraints for an explicitly selected Model template."""
    if isinstance(template, str):
        template = json.loads(template)
    if not isinstance(template, dict):
        raise ValueError("generator_init_config must be a mapping")
    unknown = set(template) - set(GENERATOR_INIT_FIELDS)
    if unknown:
        raise ValueError(f"Unknown generator_init_config fields: {sorted(unknown)}")

    def reject_sources(mapping, prefix):
        for key, value in mapping.items():
            field = f"{prefix}.{key}"
            if _is_preparation_field(key):
                raise ValueError(f"{field} belongs to checkpoint preparation, outside Model YAML")
            if isinstance(value, dict):
                reject_sources(value, field)

    reject_sources(template, "generator_init_config")
    if source_action_dim is not None:
        _validate_source_bindings(template)
    spec = normalize_generator_spec(template.get("generator_cfg"), action_dim=source_action_dim)
    inner = spec["config"]
    # Horizon and action dimension are retargeted by the Data and Model owners at export.
    components = {name: dict(inner[name]) for name in _COMPONENT_TYPES}
    components["diffusion_model_cfg"].pop("action_dim", None)
    for key in ("component_type", "num_frames", "num_frame_per_block", "target_video_height", "target_video_width"):
        if key in inner:
            components[key] = inner[key]
    result = {"generator_cfg": {"component_type": spec["component_type"], "config": components}}
    for key in ("understander_cfg", "hidden_size"):
        if key in template:
            result[key] = template[key]
    return result


def _validate_source_bindings(template: dict[str, Any]) -> None:
    if "compute_dtype" in template:
        raise ValueError(
            "Omit generator_init_config.compute_dtype. Configure training compute at runtime.compute_precision "
            "and choose export weight dtype with --dtype."
        )
    if "embodiment_tag" in template:
        raise ValueError("generator_init_config.embodiment_tag belongs at model.embodiment_tag")
    generator = template.get("generator_cfg")
    inner = generator.get("config") if isinstance(generator, dict) else None
    inner = inner if isinstance(inner, dict) else {}
    diffusion = inner.get("diffusion_model_cfg")
    diffusion = diffusion if isinstance(diffusion, dict) else {}
    for path, mapping in (("generator_init_config", template), ("generator_cfg.config", inner)):
        if "action_dim" in mapping:
            raise ValueError(f"{path}.action_dim is derived from model.action_dim; omit the nested value")
        if "action_horizon" in mapping:
            raise ValueError(f"{path}.action_horizon is derived from the Data config; omit the nested value")
    for field, owner in _DIFFUSION_BINDINGS.items():
        if field != "frame_seqlen" and field in diffusion:
            raise ValueError(f"diffusion_model_cfg.{field} is derived from {owner}; omit it")
    if diffusion.get("frame_seqlen") is not None and any(
        inner.get(field) is not None for field in ("target_video_height", "target_video_width")
    ):
        raise ValueError("diffusion_model_cfg.frame_seqlen is derived for a target video canvas; omit it")
    vae = inner.get("vae_cfg")
    if isinstance(vae, dict) and "z_dim" in vae:
        raise ValueError("vae_cfg.z_dim is derived from vae_cfg.component_type; omit it")
    for field in ("train_architecture", "use_gradient_checkpointing"):
        if field in inner:
            raise ValueError(f"generator_cfg.config.{field} belongs in Runtime at runtime.{field}")
