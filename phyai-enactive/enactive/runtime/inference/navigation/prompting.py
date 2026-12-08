"""Navigation prompt-context composition."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptContext:
    effective_instruction: str
    summary_context: str
    high_policy_context: str


def compose_prompt_context(
    instruction: str,
    summary_context: str,
    high_policy_output,
    *,
    instruction_mode: str,
    prompt_target_mode: str = "full",
    prompt_style: str = "mrr_instruction",
) -> PromptContext:
    """Compose high-policy text into the one low-policy prompt contract."""

    if high_policy_output is None:
        return PromptContext(instruction, summary_context, "")
    high_policy_context = high_policy_output.to_prompt_context(
        target_mode=prompt_target_mode,
        style=prompt_style,
    )
    if not high_policy_context:
        return PromptContext(instruction, summary_context, "")

    mode = str(instruction_mode).strip().lower()
    effective_instruction = instruction
    if mode in {"replace", "vlm_instruction"}:
        effective_instruction = high_policy_context
    elif mode in {"append", "concat"}:
        effective_instruction = f"{instruction}\n{high_policy_context}"
    elif mode in {"summary", "context", "hint"}:
        summary_context = (
            f"{summary_context}\n\n{high_policy_context}"
            if summary_context
            else high_policy_context
        )
    else:
        raise ValueError(
            f"Unsupported ENACTIVE_SIM_HIGH_POLICY_INSTRUCTION_MODE={instruction_mode!r}"
        )
    return PromptContext(
        effective_instruction,
        summary_context,
        high_policy_context,
    )
