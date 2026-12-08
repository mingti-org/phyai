from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from enactive.core.prompt.adapters import PromptAdapter
from enactive.core.prompt.layout import normalize_prompt_layout, resolve_prompt_image_slots
from enactive.core.prompt.resources import execute_prompt_sources, read_prompt_sources


@lru_cache(maxsize=None)
def load_prompt_module(prompt_path: str) -> ModuleType:
    prompt_file = Path(prompt_path).expanduser().resolve()
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt config not found: {prompt_file}")

    spec = importlib.util.spec_from_file_location(
        f"prompt_config_{prompt_file.stem}_{abs(hash(str(prompt_file)))}",
        str(prompt_file),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load prompt config from: {prompt_file}")

    mod = importlib.util.module_from_spec(spec)
    sources = read_prompt_sources(prompt_file)
    execute_prompt_sources(mod.__dict__, prompt_file.stem, sources)
    return mod


@lru_cache(maxsize=None)
def load_prompt_adapter(prompt_path: str) -> PromptAdapter:
    prompt_mod = load_prompt_module(prompt_path)
    return PromptAdapter(prompt_mod)


def resolve_num_understander_images(prompt_path: str | None, default: int | None = None) -> int | None:
    if prompt_path is None:
        return default

    prompt_mod = load_prompt_module(prompt_path)
    layout = normalize_prompt_layout(prompt_mod) if hasattr(prompt_mod, "USER_CONTENT_LAYOUT") else ()
    value = resolve_prompt_image_slots(prompt_mod, layout)
    return default if value is None else value


def prompt_has_summary(prompt_path: str | None) -> bool:
    if prompt_path is None:
        return False
    prompt_mod = load_prompt_module(prompt_path)
    return any(
        callable(getattr(prompt_mod, name, None))
        for name in ("format_summary_context", "format_summary_only")
    )


def resolve_coordinate_regex(prompt_path: str | None, default: str | None = None) -> str | None:
    if prompt_path is None:
        return default

    prompt_mod = load_prompt_module(prompt_path)
    raw_value = getattr(prompt_mod, "COORDINATE_REGEX", None)
    if raw_value is None:
        return default
    return str(raw_value)
