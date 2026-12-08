"""State serialization for understanding-stream prompts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


DEFAULT_UNDERSTANDER_STATE_PROMPT_LABEL = "State:"


def format_discrete_state_prompt(
    state: Any,
    *,
    dims: int = 4,
    bins: int = 256,
    label: str = DEFAULT_UNDERSTANDER_STATE_PROMPT_LABEL,
) -> str:
    """Format normalized state as Pi0.5-style discrete text tokens."""

    if isinstance(state, torch.Tensor):
        arr = (state.detach() if state.dtype == torch.float64 else state.detach().float()).cpu().numpy()
    else:
        arr = np.asarray(state)
        if arr.dtype != np.float64:
            arr = arr.astype(np.float32)
    arr = arr.reshape(-1)[: int(dims)]
    if arr.size == 0:
        return ""
    arr = np.clip(arr, -1.0, 1.0)
    token_ids = np.floor((arr + 1.0) * 0.5 * int(bins)).astype(np.int64)
    token_ids = np.clip(token_ids, 0, int(bins) - 1)
    return f"{label} " + " ".join(str(int(value)) for value in token_ids) + ";"


def format_understander_state_prompt(
    source: Any,
    state: Any,
    *,
    dims: int,
) -> str:
    """Format state with a prompt-owned hook or the default Pi quantizer."""

    if isinstance(state, torch.Tensor):
        values = (state.detach() if state.dtype == torch.float64 else state.detach().float()).cpu().numpy()
    else:
        values = np.asarray(state)
    if values.dtype != np.float64:
        values = values.astype(np.float32)
    values = values.reshape(-1)
    if values.size < int(dims):
        raise ValueError(f"understander state has {values.size} values, fewer than prompt dims={int(dims)}")
    values = values[: int(dims)]
    module = getattr(source, "prompt_module", source)
    formatter = getattr(module, "format_state_prompt", None)
    if callable(formatter):
        return str(formatter(values))
    label = str(
        getattr(module, "UNDERSTANDER_STATE_PROMPT_LABEL", None) or DEFAULT_UNDERSTANDER_STATE_PROMPT_LABEL
    ).strip()
    return format_discrete_state_prompt(values, dims=int(dims), label=label)


__all__ = [
    "DEFAULT_UNDERSTANDER_STATE_PROMPT_LABEL",
    "format_discrete_state_prompt",
    "format_understander_state_prompt",
]
