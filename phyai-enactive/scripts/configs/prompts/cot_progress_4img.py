"""
Prompt config for progress-state cot_summary labels, 4 images.

This file is intentionally separate from cot_summary_4img.py. The archived prompt
expects free-form cumulative summaries and renders them under "Progress so far".
This prompt expects extra.cot_summary to already contain structured fields:

Task scope: ...
Progress so far: ...
Remaining task: ...
Stop allowed now: yes/no

The field is still named cot_summary in the dataset so the existing training
pipeline can be reused without adding a new model/input key.
"""

from enactive.core.prompt.context_mix import prompt_sub_mode_for_inference
from enactive.core.prompt.coordinates import (
    DIRECTIONAL_CENTIMETERS_REGEX as COORDINATE_REGEX,  # noqa: F401 - recipe parsing contract
    format_directional_centimeters,
)


NUM_UNDERSTANDER_IMAGES = 4
PROMPT_SERIALIZATION = "chat_template"

SYSTEM_PROMPT = (
    "You are an embodied navigation policy that generates safe and accurate actions.\n"
    "\n"
    "A structured progress state may precede the instruction. It contains the "
    "task scope, completed progress, remaining task, and whether stopping is "
    "currently allowed. Use it as navigation memory, but verify it against the "
    "current observation before planning."
)

USER_PROMPT_MODES = {
    0: (
        "Reason about the navigation progress.\n\n"
        "Instruction:\n{0}{1}"
    ),
    1: (
        "Reason about the navigation progress and plan the future trajectory.\n\n"
        "Instruction:\n{0}{1}"
    ),
    2: (
        "Plan the future trajectory.\n\n"
        "Instruction:\n{0}{1}"
    ),
    3: (
        "Instruction:\n{0}{1}"
    ),
}

USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, summary_context="", sub_mode=None, inference=False, **_):
    if inference:
        sub_mode = prompt_sub_mode_for_inference(sub_mode)
    if sub_mode is None:
        raise ValueError("Navigation training prompt requires an explicit sub_mode in {0, 1, 2, 3}")
    try:
        template = USER_PROMPT_MODES[sub_mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported prompt sub_mode: {sub_mode}") from exc
    return template.format(instruction, summary_context)


def format_summary_context(cot_summary: str) -> str:
    """Format structured progress-state context for the user prompt."""
    if cot_summary:
        return "\n\nPrevious progress state:\n" + cot_summary
    return ""


def format_summary_only(cot_summary: str) -> str:
    """Format a progress-state-only assistant label for summary supervision."""
    if cot_summary and cot_summary.strip():
        return f"<summary>{cot_summary}</summary>"
    return ""


def format_point(point_tensor, cot="", include_answer=True, cot_summary=""):
    """Wrap optional summary and reasoning around directional waypoint text."""
    summary_part = f"<summary>{cot_summary}</summary>" if cot_summary else ""
    label = f"{summary_part}<think>{cot or ''}</think>"
    return label + format_directional_centimeters(point_tensor) if include_answer else label
