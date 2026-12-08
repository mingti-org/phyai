from __future__ import annotations

from enactive.modeling.components.cognitive_map.base import NullCognitiveMapEncoder, SlotMLPCognitiveMapEncoder
from enactive.modeling.components.cognitive_map.config import normalize_cognitive_map_config


def build_cognitive_map_encoder(config=None, *, und_hidden_size: int, visual_input_dim: int | None = None):
    cfg = normalize_cognitive_map_config(config)
    if cfg["type"] == "none":
        return NullCognitiveMapEncoder()
    if cfg["type"] == "slot_mlp":
        return SlotMLPCognitiveMapEncoder(
            und_hidden_size=int(und_hidden_size),
            num_slots=int(cfg.get("num_slots", 8)),
            num_tokens=int(cfg.get("num_tokens", 4)),
            visual_input_dim=visual_input_dim,
            visual_dim=int(cfg.get("visual_dim", 256)),
            grid_dim=int(cfg.get("grid_dim", 48)),
            meta_dim=int(cfg.get("meta_dim", 8)),
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            dropout=float(cfg.get("dropout", 0.0)),
            use_visual=bool(cfg.get("use_visual", True)),
            use_grid=bool(cfg.get("use_grid", True)),
            use_pose=bool(cfg.get("use_pose", True)),
            zero_current_visual=bool(cfg.get("zero_current_visual", True)),
        )
    raise ValueError(f"Unsupported cognitive_map.type={cfg['type']!r}")
