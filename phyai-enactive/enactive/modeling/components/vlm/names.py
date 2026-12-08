from __future__ import annotations

from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
)


_VISUAL_MEMORY_CAPABILITIES = {
    "temporal_attention_modes": ("same_patch", "joint_causal", "joint_causal_replace"),
    "physical_observation_history": True,
}
_PACKED_VISUAL_MEMORY = {**_VISUAL_MEMORY_CAPABILITIES, "output_modes": ("current_only", "full_tokens")}
_SEQUENCE_VISUAL_MEMORY = {**_VISUAL_MEMORY_CAPABILITIES, "output_modes": ("current_only",)}
_PALIGEMMA_PI_NUMERICAL_CAPABILITIES = (
    "rms_norm_shared_fp32",
    "vision_qkv_packed",
    "vision_attention_scalar_multiply",
    "text_embedding_scalar_multiply",
    "rotary_compiled",
    "gelu_override",
    "glu_compiled",
    "pixel_normalization_fp32_divide",
)


UNDERSTANDER_BACKEND_SPECS = {
    "qwen3_5": {
        "module": "enactive.modeling.components.vlm.qwen3_5",
        "class": "Qwen35Backend",
        "config_markers": ("qwen3_5", "qwen3.5", "qwen35"),
        "summary": "Qwen3.5 hybrid understander backend.",
        "compatible_model_modes": ("layerwise", "conditioned", "understander"),
        "visual_memory_capabilities": _PACKED_VISUAL_MEMORY,
    },
    "qwen3_vl": {
        "module": "enactive.modeling.components.vlm.qwen3_vl",
        "class": "Qwen3VLBackend",
        "config_markers": ("qwen3_vl", "qwen3vl"),
        "hint_markers": ("qwen3_vl", "qwen3vl", "qwen"),
        "summary": "Qwen3-VL understander backend.",
        "compatible_model_modes": ("layerwise", "conditioned", "understander"),
        "visual_memory_capabilities": _PACKED_VISUAL_MEMORY,
    },
    "paligemma2": {
        "module": "enactive.modeling.components.vlm.paligemma2",
        "class": "PaliGemma2Backend",
        "config_markers": ("paligemma2", "pali_gemma2"),
        "nested_config_markers": {"model_type": "paligemma", "text_config.model_type": "gemma2"},
        "summary": "PaliGemma 2 understander backend.",
        "compatible_model_modes": ("layerwise", "conditioned", "understander"),
        "visual_memory_capabilities": _SEQUENCE_VISUAL_MEMORY,
    },
    "gemma3": {
        "module": "enactive.modeling.components.vlm.gemma3",
        "class": "Gemma3Backend",
        "config_markers": ("gemma3",),
        "summary": "Gemma3 vision-language understander backend.",
        "compatible_model_modes": ("layerwise", "conditioned", "understander"),
        "visual_memory_capabilities": _SEQUENCE_VISUAL_MEMORY,
    },
    "paligemma": {
        "module": "enactive.modeling.components.vlm.paligemma",
        "class": "PaliGemmaBackend",
        "config_markers": ("paligemma", "pali_gemma"),
        "summary": "PaliGemma understander backend.",
        "compatible_model_modes": ("layerwise", "conditioned", "understander"),
        "visual_memory_capabilities": _SEQUENCE_VISUAL_MEMORY,
        "custom_vision_attention_selections": (VISION_ATTENTION_INPUT_DTYPE_EAGER, VISION_ATTENTION_PACKED_QKV),
        "pi_model_numerical_capabilities": _PALIGEMMA_PI_NUMERICAL_CAPABILITIES,
    },
}


def implemented_understander_backend_names() -> tuple[str, ...]:
    return tuple(UNDERSTANDER_BACKEND_SPECS)


def infer_understander_backend_name_from_hint(value: str | None) -> str:
    """Infer a canonical backend from a non-authoritative path/name hint."""

    normalized = str(value or "").strip().lower().replace("-", "_")
    for backend_name, spec in UNDERSTANDER_BACKEND_SPECS.items():
        markers = spec.get("hint_markers", spec["config_markers"])
        if any(marker.replace("-", "_") in normalized for marker in markers):
            return backend_name
    return "auto"


def understander_backend_component_metadata(name: str) -> dict:
    normalized = normalize_understander_backend_name(name)
    try:
        return dict(UNDERSTANDER_BACKEND_SPECS[normalized])
    except KeyError as exc:
        raise ValueError(f"Unknown understander backend {name!r}") from exc


def understander_backend_numerical_capabilities(name: str) -> frozenset[str]:
    """Return backend-owned Pi numerical capabilities for a concrete backend."""

    if name == "auto":
        return frozenset()
    metadata = understander_backend_component_metadata(name)
    return frozenset(metadata.get("pi_model_numerical_capabilities", ()))


def normalize_understander_backend_name(name: str | None) -> str:
    """Validate runtime identity; HF model types use the separate config markers."""
    if name is None:
        return "auto"
    if not isinstance(name, str) or (name != "auto" and name not in UNDERSTANDER_BACKEND_SPECS):
        available = ", ".join((*implemented_understander_backend_names(), "auto"))
        raise ValueError(f"Unsupported VLM backend {name!r}; expected a canonical name: {available}")
    return name


def resolve_understander_backend_name(explicit: str | None, nested: str | None) -> str | None:
    """Resolve the same serialized backend selection for build, inspect and FSDP."""
    selected = {normalize_understander_backend_name(value) for value in (explicit, nested) if value is not None}
    concrete = selected - {"auto"}
    if len(concrete) > 1:
        raise ValueError("understander_backend conflicts with vlm_config.backend")
    if concrete:
        return concrete.pop()
    return "qwen3_vl" if selected else None
