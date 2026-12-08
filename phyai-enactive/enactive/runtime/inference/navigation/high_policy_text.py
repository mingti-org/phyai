"""Text helpers for model-backed high-policy outputs."""

from __future__ import annotations

import re


def extract_high_policy_text_fields(raw_text: str | None) -> tuple[str, str]:
    """Extract ``ENACTIVE_INSTRUCTION`` and ``HIGH_STATE`` lines from generated text."""
    text = raw_text or ""
    instruction_match = re.search(
        r"ENACTIVE_INSTRUCTION:\s*(.+?)(?:\n|HIGH_STATE:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    state_match = re.search(
        r"HIGH_STATE:\s*(.+?)(?:\n|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    enactive_instruction = (
        re.sub(r"\s+", " ", instruction_match.group(1)).strip()
        if instruction_match
        else ""
    )
    high_state = (
        re.sub(r"\s+", " ", state_match.group(1)).strip()
        if state_match
        else ""
    )
    return enactive_instruction, high_state
