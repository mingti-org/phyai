"""
Prompt config: archived format for non-full_cot_hist_act context modes (4 images).

Designed for archived context modes: cot_gen, no_cot, cot_cache,
              full_cot_gen, full_no_cot, full_cot_cache.

In these modes the instruction is embedded in the user text,
and the assistant output uses Qwen3-VL native <think> tag for CoT.

Output example:
<think>short first-person reasoning</think>longitudinal: 85 cm <forward>; lateral: 35 cm <right>; vertical: 0 cm <up>;
"""

from enactive.core.prompt.coordinates import (
    DIRECTIONAL_CENTIMETERS_REGEX as COORDINATE_REGEX,  # noqa: F401 - recipe parsing contract
    format_directional_centimeters,
)

NUM_UNDERSTANDER_IMAGES = 4
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None

USER_PROMPT = (
    "You are an embodied navigation policy.\n"
    "\n"
    "You are given:\n"
    "- An instruction to complete.\n"
    "- Four images: the initial observation, two subsequent observations "
    "showing the navigation progress, and the current observation.\n"
    "\n"
    "Task:\n"
    "Analyze the current progress, pick a next waypoint based on the current observation, "
    "and decide how to move to reach it.\n"
    "\n"
    "Instruction:\n"
    "{}\n"
    "\n"
    "Notes:\n"
    "- Each action combines longitudinal (forward/backward), lateral (left/right), "
    "and vertical movement (up/down) to move closer to the next waypoint.\n"
    "- Distances are in centimeters.\n"
    "\n"
    "Output format:\n"
    "<think>short first-person reasoning</think>"
    "longitudinal: <number> cm <forward/backward>; lateral: <number> cm <left/right>; "
    "vertical: <number> cm <up/down>;"
)


USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, summary_context="", **_):
    text = USER_PROMPT.format(instruction)
    if summary_context:
        text += f"\n\n{summary_context}"
    return text


def format_point(point_tensor, cot="", include_answer=True):
    """Wrap reasoning around optional directional waypoint text."""
    label = f"<think>{cot or ''}</think>"
    return label + format_directional_centimeters(point_tensor) if include_answer else label
