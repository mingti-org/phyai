from __future__ import annotations

from collections.abc import Mapping
from typing import Any


SUPPORTED_GEOMETRY_MEMORY_TYPES = {"none", "mock", "vggt_omega"}
DEFAULT_GEOMETRY_MEMORY_CONFIG = {"enabled": False, "type": "none"}
DEFAULT_VGGT_OMEGA_MODEL_REF = "facebook/VGGT-Omega"
# VGGT-Omega is locked to the 256 text-aligned variant. The 512 variant is no
# longer supported by Enactive — paper-faithful VLA wiring requires the
# text_alignment_head, see README of facebookresearch/vggt-omega.
VGGT_OMEGA_256_TEXT_CHECKPOINT = "vggt_omega_1b_256_text.pt"
VGGT_OMEGA_IMAGE_RESOLUTION = 256


def reject_flat_geometry_memory_fields(config: Mapping[str, Any]) -> None:
    fields = sorted(key for key in config if key.startswith("geometry_memory_"))
    if fields:
        raise ValueError(
            f"Unsupported geometry-memory fields: {fields}; use the geometry_memory mapping"
        )


def resolve_geometry_memory_type(value: Any, *, default: str = "none") -> str:
    if value is None:
        value = default
    if isinstance(value, Mapping):
        value = value.get("type", default)
    resolved = str(value).strip().lower()
    if resolved not in SUPPORTED_GEOMETRY_MEMORY_TYPES:
        raise ValueError(
            "geometry_memory.type must be one of "
            f"{sorted(SUPPORTED_GEOMETRY_MEMORY_TYPES)}, got {value!r}"
        )
    return resolved


def normalize_geometry_memory_config(value: Any = None) -> dict[str, Any]:
    if value is None:
        cfg: dict[str, Any] = dict(DEFAULT_GEOMETRY_MEMORY_CONFIG)
    elif isinstance(value, bool):
        if value:
            raise ValueError("geometry_memory=true is ambiguous; use geometry_memory: {type: vggt_omega, ...}")
        cfg = dict(DEFAULT_GEOMETRY_MEMORY_CONFIG)
    elif isinstance(value, str):
        cfg = {"type": value}
    elif isinstance(value, Mapping):
        cfg = dict(value)
    else:
        raise TypeError(
            "geometry_memory must be None, false, a type string, or a mapping with a 'type' field; "
            f"got {type(value).__name__}"
        )

    if "code_path" in cfg:
        raise ValueError("geometry_memory.code_path is unsupported; install the VGGT-Omega package in the environment")
    if cfg.get("enabled") is True and cfg.get("type") is None:
        raise ValueError("geometry_memory.enabled=true requires geometry_memory.type")
    memory_type = resolve_geometry_memory_type(cfg.get("type"))
    enabled = bool(cfg.get("enabled", memory_type != "none"))
    if memory_type == "none":
        enabled = False
    if not enabled:
        memory_type = "none"

    cfg["enabled"] = enabled
    cfg["type"] = memory_type
    cfg.setdefault("frozen", True)
    cfg.setdefault("image_resolution", VGGT_OMEGA_IMAGE_RESOLUTION)
    # README of facebookresearch/vggt-omega recommends reading
    # ``predictions['text_alignment_embedding']`` with the 256-text checkpoint.
    # Defaulted on; flip off only for register-only ablations.
    cfg.setdefault("use_text_alignment_embedding", True)
    if memory_type == "vggt_omega":
        cfg["model_path"] = cfg.get("model_path") or DEFAULT_VGGT_OMEGA_MODEL_REF
        cfg.setdefault("vlm_current_image_only", True)
        cfg["checkpoint_filename"] = cfg.get("checkpoint_filename") or VGGT_OMEGA_256_TEXT_CHECKPOINT
        cfg.setdefault("local_files_only", False)
    else:
        cfg.setdefault("model_path", None)

    cfg.setdefault("projector", {})
    if isinstance(cfg["projector"], Mapping):
        cfg["projector"].setdefault("input_dim", 2048 if memory_type == "vggt_omega" else None)
        cfg["projector"].setdefault("dropout", 0.0)
    cfg.setdefault("fusion", {"type": "qwen_placeholder_tokens", "insert_after": "current_image"})
    return cfg
