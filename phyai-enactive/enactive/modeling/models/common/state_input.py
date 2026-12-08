"""Model-level state stream placement contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


VALID_STATE_INPUT_MODES = {"gen", "und", "both"}
DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS = 4
STATE_INPUT_MODE_ALIASES = {
    "gen_state": "gen",
    "generation": "gen",
    "action_generation": "gen",
    "und_state": "und",
    "understanding": "und",
}


def normalize_state_input_mode(value: Any, *, default: str = "gen") -> str:
    mode = str(value if value is not None else default).strip().lower()
    mode = STATE_INPUT_MODE_ALIASES.get(mode, mode)
    if mode not in VALID_STATE_INPUT_MODES:
        raise ValueError(f"state_input_mode must be one of {sorted(VALID_STATE_INPUT_MODES)}. Got {value!r}")
    return mode


def normalize_understander_state_prompt_dims(
    value: Any,
    *,
    default: int = DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS,
) -> int:
    """Validate the number of normalized state values serialized into the prompt."""

    candidate = default if value is None else value
    if isinstance(candidate, bool):
        raise ValueError("understander_state_prompt_dims must be a positive integer")
    try:
        dims = int(candidate)
    except (TypeError, ValueError) as exc:
        raise ValueError("understander_state_prompt_dims must be a positive integer") from exc
    if dims <= 0:
        raise ValueError(
            f"understander_state_prompt_dims must be a positive integer, got {dims}"
        )
    return dims


def resolve_understander_state_prompt_dims(
    source: Any = None,
    *,
    default: int = DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS,
) -> int:
    """Read the state-prompt width recorded in the checkpoint."""

    config = getattr(source, "config", source)
    if isinstance(config, Mapping):
        value = config.get("understander_state_prompt_dims")
    else:
        value = getattr(config, "understander_state_prompt_dims", None)
    return normalize_understander_state_prompt_dims(value, default=default)


def uses_gen_state(mode: Any) -> bool:
    return normalize_state_input_mode(mode) in {"gen", "both"}


def uses_und_state(mode: Any) -> bool:
    return normalize_state_input_mode(mode) in {"und", "both"}


__all__ = [
    "DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS",
    "STATE_INPUT_MODE_ALIASES",
    "VALID_STATE_INPUT_MODES",
    "normalize_state_input_mode",
    "normalize_understander_state_prompt_dims",
    "resolve_understander_state_prompt_dims",
    "uses_gen_state",
    "uses_und_state",
]
