from __future__ import annotations

from enactive.modeling.components.geometry_memory.base import GeometryMemoryEncoder, NullGeometryMemoryEncoder
from enactive.modeling.components.geometry_memory.config import normalize_geometry_memory_config


def build_geometry_memory_encoder(config=None) -> GeometryMemoryEncoder:
    cfg = normalize_geometry_memory_config(config)
    memory_type = cfg["type"]
    if memory_type == "none":
        return NullGeometryMemoryEncoder()
    if memory_type == "mock":
        from enactive.modeling.components.geometry_memory.mock import MockGeometryMemoryEncoder

        return MockGeometryMemoryEncoder(cfg)
    if memory_type == "vggt_omega":
        from enactive.modeling.components.geometry_memory.vggt_omega import VGGTOmegaGeometryMemoryEncoder

        return VGGTOmegaGeometryMemoryEncoder(cfg)
    raise ValueError(f"Unsupported geometry_memory.type={memory_type!r}")
