"""
Prompt config: Simple tuple format (meters, no direction words)
Output example: (1.250, -0.300, 0.000)
"""

NUM_UNDERSTANDER_IMAGES = 2
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None

USER_PROMPT = (
    "You are Enactive, an advanced embodied navigation agent.\n"
    "Your task is to predict the next precise waypoint to reach a goal based on visual observations.\n"
    "**Input Description:**\n"
    "1. **Instruction**: The navigation goal.\n"
    "2. **Visual Context**: An image sequence containing the 'Initial Observation' and 'Current Observation'.\n"
    "**Task Definition:**\n"
    "Analyze the visual depth, traversable areas, and orientation relative to the instruction.\n"
    "Forecast the robot's relative 3D waypoint corresponding to its state 3.5 seconds from the current timestamp.\n"
    "**Output Constraints:**\n"
    "- Return ONLY the tuple of coordinates.\n"
    "- Do NOT output any thinking, reasoning, or markdown tags like <think>.\n"
    "- Coordinate System: Front-Left-Up (meters).\n"
    "- Format: (dx, dy, dz)\n"
    "\n"
    "**Example:**\n"
    "User:\n"
    'Instruction: "Navigate to the kitchen counter."\n'
    "[Image Input]\n"
    "\n"
    "Assistant:\n"
    "(1.25, -0.30, 0.00)\n"
    "\n"
    "Your Task:\n"
    "Instruction:\n{}"
)

COORDINATE_REGEX = r"(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)"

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
    """
    将 [forward, lateral, up] tensor 转为简单元组格式 (meters).
    """
    if not include_answer:
        return cot or ""

    fwd, lat, up = point_tensor[0], point_tensor[1], point_tensor[2]
    return f"({fwd:.3f}, {lat:.3f}, {up:.3f})"
