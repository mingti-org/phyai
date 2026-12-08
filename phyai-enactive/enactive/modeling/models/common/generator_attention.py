from __future__ import annotations

from dataclasses import dataclass


GENERATOR_ATTENTION_LAYOUT_FULL = "full"
GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER = "match_understander"

GENERATOR_VISIBILITY_ALL_VISIBLE = "all_visible"
GENERATOR_VISIBILITY_CONDITION_BLOCK_CAUSAL = "condition_block_causal"
GENERATOR_VISIBILITY_WORLD_ACTION_CASCADE = "world_action_cascade"

GENERATOR_ATTENTION_LAYOUTS = frozenset(
    {
        GENERATOR_ATTENTION_LAYOUT_FULL,
        GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
    }
)
GENERATOR_VISIBILITY_MODES = frozenset(
    {
        GENERATOR_VISIBILITY_ALL_VISIBLE,
        GENERATOR_VISIBILITY_CONDITION_BLOCK_CAUSAL,
        GENERATOR_VISIBILITY_WORLD_ACTION_CASCADE,
    }
)


@dataclass(frozen=True)
class GeneratorAttentionContract:
    layout: str | None
    visibility_mode: str | None


@dataclass(frozen=True)
class GeneratorAttentionCapabilities:
    layouts: frozenset[str] = frozenset()
    visibility_modes: frozenset[str] = frozenset()

    def to_properties(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return (
            ("supported_generator_attention_layouts", tuple(sorted(self.layouts))),
            ("supported_generator_visibility_modes", tuple(sorted(self.visibility_modes))),
        )


def normalize_generator_attention_layout(
    value: str | None,
    *,
    default: str = GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
) -> str:
    normalized = str(default if value is None else value).strip().lower()
    if normalized not in GENERATOR_ATTENTION_LAYOUTS:
        valid = ", ".join(sorted(GENERATOR_ATTENTION_LAYOUTS))
        raise ValueError(f"generator_attention_layout must be one of {valid}; got {value!r}")
    return normalized


def normalize_generator_visibility_mode(
    value: str | None,
    *,
    default: str = GENERATOR_VISIBILITY_ALL_VISIBLE,
) -> str:
    normalized = str(default if value is None else value).strip().lower()
    if normalized not in GENERATOR_VISIBILITY_MODES:
        valid = ", ".join(sorted(GENERATOR_VISIBILITY_MODES))
        raise ValueError(f"generator_visibility_mode must be one of {valid}; got {value!r}")
    return normalized


__all__ = [
    "GENERATOR_ATTENTION_LAYOUT_FULL",
    "GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER",
    "GENERATOR_ATTENTION_LAYOUTS",
    "GENERATOR_VISIBILITY_ALL_VISIBLE",
    "GENERATOR_VISIBILITY_CONDITION_BLOCK_CAUSAL",
    "GENERATOR_VISIBILITY_MODES",
    "GENERATOR_VISIBILITY_WORLD_ACTION_CASCADE",
    "GeneratorAttentionCapabilities",
    "GeneratorAttentionContract",
    "normalize_generator_attention_layout",
    "normalize_generator_visibility_mode",
]
