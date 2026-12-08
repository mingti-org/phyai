"""VLM summary generation and ``<summary>`` tag extraction for eval scripts.

``generate_summary_raw_text`` runs the greedy ``model.understander.generate``
continuation used by the online policy server to refresh the carry-forward
summary; ``extract_summary_text`` parses the ``<summary>...</summary>`` tag
shared by both eval entrypoints. Per-script carry-forward bookkeeping stays in
the scripts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import torch

SUMMARY_TAG_RE = re.compile(r"<summary>(.*?)</summary>", re.DOTALL)


def extract_summary_text(text: str | None) -> str | None:
    """Stripped content of the first ``<summary>`` tag, or None when absent."""
    if not text:
        return None
    match = SUMMARY_TAG_RE.search(str(text))
    return match.group(1).strip() if match else None


def fallback_parse_summary(raw_text: str, *, max_chars: int) -> str:
    """Extract usable summary text when the model omits explicit tags."""
    text = raw_text or ""
    text = re.sub(r"<\|[^>]+?\|>", " ", text)
    text = re.sub(r"</?summary>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?think>", " ", text, flags=re.IGNORECASE)
    text = text.replace("<image>", " ").replace("<video>", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(assistant|user|system)\s*[:：]?\s*", "", text, flags=re.IGNORECASE)
    if not text:
        return ""

    text = re.split(r"(?:\n|Instruction:|Action:|actions?:|planner_|```)", text, maxsplit=1, flags=re.IGNORECASE)[
        0
    ].strip()
    if not text:
        return ""

    if re.fullmatch(r"[\s,.;:\-+0-9\[\](){}]+", text):
        return ""

    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()
    return text


def generate_summary_raw_text(
    model: Any,
    processor: Any,
    vlm_inputs: Mapping[str, torch.Tensor],
    *,
    max_new_tokens: int,
) -> str:
    """Greedy-generate a continuation and decode the new tokens.

    Special tokens are preserved (``skip_special_tokens=False``) because
    ``<summary>`` / ``</summary>`` are special tokens and would otherwise be
    stripped before tag extraction.
    """
    tokenizer = processor.tokenizer
    terminators = (
        [tokenizer.eos_token_id]
        if isinstance(tokenizer.eos_token_id, int)
        else list(tokenizer.eos_token_id or [])
    )
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int):
        terminators.append(im_end)

    with torch.no_grad():
        gen_output = model.understander.generate(
            input_ids=vlm_inputs.get("input_ids"),
            attention_mask=vlm_inputs.get("attention_mask"),
            pixel_values=vlm_inputs.get("pixel_values"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=terminators,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = gen_output[:, vlm_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens[0], skip_special_tokens=False)
