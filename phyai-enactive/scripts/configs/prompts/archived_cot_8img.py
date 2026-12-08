"""
Prompt config: archived format for non-full_cot_hist_act context modes (8 images).

Designed for archived context modes: cot_gen, no_cot, cot_cache,
              full_cot_gen, full_no_cot, full_cot_cache.

In these modes the instruction is embedded in the user text,
and the assistant output uses Qwen3-VL native <think> tag for CoT.

This reuses the 4-image archived helpers (COORDINATE_REGEX, USER_CONTENT_LAYOUT,
format_point) and only changes NUM_UNDERSTANDER_IMAGES and the user text image count.

Output example:
<think>short first-person reasoning</think>longitudinal: 85 cm <forward>; lateral: 35 cm <right>; vertical: 0 cm <up>;
"""

from scripts.configs.prompts.archived_cot_4img import *  # noqa: F401,F403

NUM_UNDERSTANDER_IMAGES = 8
SYSTEM_PROMPT = None

USER_PROMPT = (
    "You are an embodied navigation policy.\n"
    "\n"
    "You are given:\n"
    "- An instruction to complete.\n"
    "- Eight images: the initial observation and six subsequent observations "
    "showing the navigation progress and the current observation.\n"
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


def format_user_text(instruction, summary_context="", **_):
    text = USER_PROMPT.format(instruction)
    if summary_context:
        text += f"\n\n{summary_context}"
    return text
