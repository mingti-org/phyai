from __future__ import annotations

from enactive.modeling.components.visual_memory.base import VisualMemoryAdapter
from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.modeling.components.visual_memory.native import NativeVisualMemoryAdapter
from enactive.modeling.components.visual_memory.video_vit import VideoVitVisualMemoryAdapter


def build_visual_memory_adapter(config=None, *, host=None) -> VisualMemoryAdapter:
    cfg = normalize_visual_memory_config(config)
    memory_type = cfg["type"]
    if memory_type == "native":
        return NativeVisualMemoryAdapter(cfg, host=host)
    if memory_type == "video_vit":
        return VideoVitVisualMemoryAdapter(cfg, host=host)
    raise ValueError(f"Unsupported visual_memory.type={memory_type!r}")
