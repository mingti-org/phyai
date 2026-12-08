"""Resolve visual-memory / geometry-memory eval modes from a model config.

Both eval entrypoints need the same flags (video mode, video_vit visual
memory, geometry memory enablement, current-image-only prompting) derived from
``model.config``. Keeping the derivation here avoids drift between scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from enactive.modeling.components.visual_memory import resolve_visual_memory_type


def visual_memory_type_from_config(model_config: Any) -> str:
    """Normalized visual-memory type (e.g. ``native`` / ``video_vit``)."""
    return resolve_visual_memory_type(getattr(model_config, "visual_memory", None))


def geometry_memory_enabled(model_config: Any) -> bool:
    """Whether the geometry-memory branch is enabled in the model config."""
    geometry_memory = getattr(model_config, "geometry_memory", None)
    return isinstance(geometry_memory, dict) and bool(geometry_memory.get("enabled", False))


def cognitive_map_enabled(model_config: Any) -> bool:
    """Whether the CognitiveMap branch is enabled in the model config."""

    cognitive_map = getattr(model_config, "cognitive_map", None)
    return isinstance(cognitive_map, dict) and bool(cognitive_map.get("enabled", False))


def geometry_vlm_current_image_only(model_config: Any) -> bool:
    """Whether geometry memory restricts the VLM prompt to the current image."""
    geometry_memory = getattr(model_config, "geometry_memory", None)
    return (
        isinstance(geometry_memory, dict)
        and bool(geometry_memory.get("enabled", False))
        and bool(geometry_memory.get("vlm_current_image_only", True))
    )


@dataclass(frozen=True)
class ModelVisualModes:
    """Per-sample visual input modes derived from model config + frame count."""

    use_video_mode: bool
    visual_memory_type: str
    use_video_vit_memory: bool
    geometry_memory_enabled: bool
    geometry_current_image_only: bool
    cognitive_map_enabled: bool


def resolve_visual_memory_modes(
    model_config: Any,
    *,
    num_understander_frames: int | None = None,
) -> ModelVisualModes:
    """Derive eval-time visual modes from ``model.config`` and the understander frame count."""
    frame_count = int(num_understander_frames or 0)
    visual_memory_type = visual_memory_type_from_config(model_config)
    memory_config = getattr(model_config, "visual_memory", None) or {}
    output_mode = memory_config.get("output_mode", "current_only") if isinstance(memory_config, dict) else "current_only"
    use_video_vit_memory = bool(
        visual_memory_type == "video_vit" and output_mode == "current_only" and frame_count > 0
    )
    use_video_mode = frame_count >= 3 or use_video_vit_memory
    return ModelVisualModes(
        use_video_mode=use_video_mode,
        visual_memory_type=visual_memory_type,
        use_video_vit_memory=use_video_vit_memory,
        geometry_memory_enabled=geometry_memory_enabled(model_config),
        geometry_current_image_only=geometry_vlm_current_image_only(model_config),
        cognitive_map_enabled=cognitive_map_enabled(model_config),
    )
