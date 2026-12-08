"""
Prompt config: full_cot_hist_act mode with CoT reasoning + cot_summary (centimeters + direction words), 4 images.

For archived non-full_cot_hist_act modes, use archived_cot_4img.py instead.

cot_summary integration:
- Input side: appended to user prompt via {1} placeholder ("Progress so far: ...")
- Output side: <summary>...</summary> tag prepended before CoT when current frame has cot_summary

Output example (with cot_summary, full_cot_hist_act, include_answer=False):
<summary>cumulative progress</summary><think>short first-person reasoning</think>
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
    "A \"Progress so far\" section may precede the instruction, describing prior "
    "navigation progress. Judge whether the current observation contributes "
    "meaningful new progress worth updating the cumulative record. Only when it "
    "does, begin your response with an updated cumulative summary; otherwise "
    "proceed directly."
)

# Per-sub-mode user prompts for full_cot_hist_act 4-way mixing.
# {0} = instruction, {1} = formatted cot_summary context (empty string when absent).
USER_PROMPT_MODES = {
    0: (  # cot_only: VLM outputs CoT reasoning, no future tokens
        "Reason about the navigation progress.\n\n"
        "Instruction:\n{0}{1}"
    ),
    1: (  # cot_fut: VLM outputs CoT reasoning + future trajectory tokens
        "Reason about the navigation progress and plan the future trajectory.\n\n"
        "Instruction:\n{0}{1}"
    ),
    2: (  # fut_only: VLM outputs future trajectory tokens only
        "Plan the future trajectory.\n\n"
        "Instruction:\n{0}{1}"
    ),
    3: (  # none: no VLM text output, diffusion only
        "Instruction:\n{0}{1}"
    ),
}

# Controls the order of Qwen user-message content in pi training.
# Available sources:
# - history_video: frames before the current frame, sent as one video when NUM_UNDERSTANDER_IMAGES >= 3
# - image_frames: individual image inputs used when NUM_UNDERSTANDER_IMAGES <= 2
# - current_image: latest frame, sent as an image when history_video is used
# - hist_tokens: optional past-action tokens for full_cot_hist_act
# - user_text: the text returned by format_user_text()
#
# Reorder these items to move visual/text/action-token placeholders in the model input.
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
    """Format cot_summary for insertion into user prompt as {1}."""
    if cot_summary:
        return "\n\nProgress so far:\n" + cot_summary
    return ""


def format_summary_only(cot_summary: str) -> str:
    """Format a summary-only assistant label for mode 2/3 (no CoT, no answer)."""
    if cot_summary and cot_summary.strip():
        return f"<summary>{cot_summary}</summary>"
    return ""


def format_point(point_tensor, cot="", include_answer=True, cot_summary=""):
    """Wrap optional summary and reasoning around directional waypoint text."""
    summary_part = f"<summary>{cot_summary}</summary>" if cot_summary else ""
    label = f"{summary_part}<think>{cot or ''}</think>"
    return label + format_directional_centimeters(point_tensor) if include_answer else label
