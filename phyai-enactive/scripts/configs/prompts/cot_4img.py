"""
Prompt config: full_cot_hist_act mode with CoT reasoning (centimeters + direction words), 4 images.

For archived non-full_cot_hist_act modes, use archived_cot_4img.py instead.

Output example (full_cot_hist_act, include_answer=False):
<think>short first-person reasoning</think>
"""

from enactive.core.prompt.context_mix import prompt_sub_mode_for_inference
from enactive.core.prompt.coordinates import (
    DIRECTIONAL_CENTIMETERS_REGEX as COORDINATE_REGEX,  # noqa: F401 - recipe parsing contract
    format_directional_centimeters,
)


NUM_UNDERSTANDER_IMAGES = 4

PROMPT_SERIALIZATION = "chat_template"

SYSTEM_PROMPT = (
    "You are an embodied navigation policy that generates safe and accurate actions."
)

# Per-sub-mode user prompts for full_cot_hist_act 4-way mixing (aligned with GigaBrain).
USER_PROMPT_MODES = {
    0: (  # cot_only: VLM outputs CoT reasoning, no future tokens
        "Reason about the navigation progress.\n\n"
        "Instruction:\n{}"
    ),
    1: (  # cot_fut: VLM outputs CoT reasoning + future trajectory tokens
        "Reason about the navigation progress and plan the future trajectory.\n\n"
        "Instruction:\n{}"
    ),
    2: (  # fut_only: VLM outputs future trajectory tokens only
        "Plan the future trajectory.\n\n"
        "Instruction:\n{}"
    ),
    3: (  # none: no VLM text output, diffusion only
        "Instruction:\n{}"
    ),
}

# Controls the order of Qwen user-message content in pi training.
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
    text = template.format(instruction)
    if summary_context:
        text += f"\n\n{summary_context}"
    return text


def format_point(point_tensor, cot="", include_answer=True):
    """Wrap reasoning around optional directional waypoint text."""
    label = f"<think>{cot or ''}</think>"
    return label + format_directional_centimeters(point_tensor) if include_answer else label
