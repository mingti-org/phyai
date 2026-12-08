"""Locate continuous-memory marker spans in tokenized prompts."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from enactive.core.prompt.layout import (
    DEFAULT_COGNITIVE_MAP_TOKEN_MARKER,
    DEFAULT_GEOMETRY_TOKEN_MARKER,
)


def find_subsequence_span(
    sequence: Sequence[int] | None,
    pattern: Sequence[int] | None,
) -> tuple[int, int] | None:
    """Return the first ``[start, end)`` span of ``pattern`` in ``sequence``."""

    sequence = list(sequence or [])
    pattern = list(pattern or [])
    if not sequence or not pattern or len(pattern) > len(sequence):
        return None
    width = len(pattern)
    stop = len(sequence) - width + 1
    start = 0
    while start < stop:
        try:
            start = sequence.index(pattern[0], start, stop)
        except ValueError:
            return None
        end = start + width
        if sequence[start:end] == pattern:
            return start, end
        start += 1
    return None


def marker_token_ids(
    prompt_mod: Any,
    tokenizer: Any,
    attr_name: str,
    default: str | None = None,
) -> list[int]:
    marker = getattr(prompt_mod, attr_name, None) or default
    if not marker:
        return []
    return tokenizer.encode(str(marker).lstrip(), add_special_tokens=False)


def marker_spans_from_inputs(
    prompt_mod: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    attr_name: str,
    label: str,
    default: str | None = None,
    device: torch.device | str | None = None,
    context: str = "eval",
) -> torch.Tensor | None:
    marker_ids = marker_token_ids(prompt_mod, tokenizer, attr_name, default)
    if not marker_ids:
        return None
    spans = []
    for row in input_ids.detach().cpu().tolist():
        span = find_subsequence_span(row, marker_ids)
        if span is None:
            raise RuntimeError(f"{label} prompt marker was not found in {context} input_ids")
        spans.append(span)
    return torch.tensor(spans, dtype=torch.long, device=device or input_ids.device)


def geometry_marker_token_ids(prompt_mod: Any, tokenizer: Any) -> list[int]:
    return marker_token_ids(
        prompt_mod,
        tokenizer,
        "GEOMETRY_TOKEN_MARKER",
        DEFAULT_GEOMETRY_TOKEN_MARKER,
    )


def geometry_token_spans_from_inputs(
    prompt_mod: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    context: str = "eval",
) -> torch.Tensor | None:
    return marker_spans_from_inputs(
        prompt_mod,
        tokenizer,
        input_ids,
        attr_name="GEOMETRY_TOKEN_MARKER",
        label="geometry memory",
        default=DEFAULT_GEOMETRY_TOKEN_MARKER,
        device=device,
        context=context,
    )


def cognitive_map_marker_token_ids(prompt_mod: Any, tokenizer: Any) -> list[int]:
    return marker_token_ids(
        prompt_mod,
        tokenizer,
        "COGNITIVE_MAP_TOKEN_MARKER",
        DEFAULT_COGNITIVE_MAP_TOKEN_MARKER,
    )


def cognitive_map_token_spans_from_inputs(
    prompt_mod: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    context: str = "eval",
) -> torch.Tensor | None:
    return marker_spans_from_inputs(
        prompt_mod,
        tokenizer,
        input_ids,
        attr_name="COGNITIVE_MAP_TOKEN_MARKER",
        label="CognitiveMap",
        default=DEFAULT_COGNITIVE_MAP_TOKEN_MARKER,
        device=device,
        context=context,
    )


__all__ = [
    "cognitive_map_marker_token_ids",
    "cognitive_map_token_spans_from_inputs",
    "find_subsequence_span",
    "geometry_marker_token_ids",
    "geometry_token_spans_from_inputs",
    "marker_spans_from_inputs",
    "marker_token_ids",
]
