"""
Prompt config: directional-centimeter format, 8 images
Output example: <answer>longitudinal: 125 cm forward; lateral: 30 cm right; vertical: 0 cm up;</answer>
"""

from enactive.core.prompt.coordinates import (
    DIRECTIONAL_CENTIMETERS_REGEX as COORDINATE_REGEX,  # noqa: F401 - recipe parsing contract
    format_directional_centimeters,
)

NUM_UNDERSTANDER_IMAGES = 8
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None

USER_PROMPT = (
    "You are an embodied navigation policy.\n"
    "\n"
    "You are given:\n"
    "- An instruction to complete.\n"
    "- 8 images: the initial observation, 6 intermediate history observations, "
    "and the current observation.\n"
    "\n"
    "Task:\n"
    "Analyze the current progress, pick a next waypoint based on the observations, "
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
    "<answer>longitudinal: <number> cm <forward/backward>; lateral: <number> cm <left/right>; "
    "vertical: <number> cm <up/down>;</answer>."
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
    """Format the waypoint, or retain the supplied text when no answer is requested."""
    if not include_answer:
        return cot or ""
    return format_directional_centimeters(point_tensor)
