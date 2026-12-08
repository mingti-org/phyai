"""
Prompt config: directional-centimeter format, supports image-only and video+image modes.
Output example: <answer>longitudinal: 125 cm forward; lateral: 30 cm right; vertical: 0 cm up;</answer>

When NUM_UNDERSTANDER_IMAGES <= 2: all frames are sent as individual images (original behavior).
When NUM_UNDERSTANDER_IMAGES >= 3: history frames are sent as a video, current frame as an image.
"""

from enactive.core.prompt.coordinates import (
    DIRECTIONAL_CENTIMETERS_REGEX as COORDINATE_REGEX,  # noqa: F401 - recipe parsing contract
    format_directional_centimeters,
)

NUM_UNDERSTANDER_IMAGES = 2
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None

_USER_PROMPT_IMAGES = (
    "You are an embodied navigation policy.\n"
    "\n"
    "You are given:\n"
    "- An instruction to complete.\n"
    "- Two images: the initial observation and the current observation.\n"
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
    "<answer>longitudinal: <number> cm <forward/backward>; lateral: <number> cm <left/right>; "
    "vertical: <number> cm <up/down>;</answer>."
)

_USER_PROMPT_VIDEO = (
    "You are an embodied navigation policy.\n"
    "\n"
    "You are given:\n"
    "- An instruction to complete.\n"
    "- A video of past observations showing the navigation history.\n"
    "- The current observation image.\n"
    "\n"
    "Task:\n"
    "Analyze the navigation history from the video and the current observation, "
    "pick a next waypoint based on the current observation, "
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


def format_user_text(instruction, num_frames=None, summary_context="", **_):
    count = NUM_UNDERSTANDER_IMAGES if num_frames is None else num_frames
    template = _USER_PROMPT_VIDEO if count >= 3 else _USER_PROMPT_IMAGES
    text = template.format(instruction)
    if summary_context:
        text += f"\n\n{summary_context}"
    return text


def format_point(point_tensor, cot="", include_answer=True):
    """Format the waypoint, or retain the supplied text when no answer is requested."""
    if not include_answer:
        return cot or ""
    return format_directional_centimeters(point_tensor)
