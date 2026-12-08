"""Prompt config for high-policy text prediction with 10 understander frames."""

NUM_UNDERSTANDER_IMAGES = 10
PROMPT_SERIALIZATION = "chat_template"

SYSTEM_PROMPT = (
    "You are the high-level navigation policy. Given the original task, the "
    "video from the start to the current frame, and current metadata, output "
    "the next Enactive instruction and your compact high-policy state."
)

USER_PROMPT = (
    "Predict what the low-level Enactive policy should do next.\n\n"
    "Previous high-policy state:\n{1}\n\n"
    "Original task:\n{0}"
)

USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, summary_context="", **_):
    return USER_PROMPT.format(instruction, summary_context)

COORDINATE_REGEX = r"ENACTIVE_INSTRUCTION:\s*(.+)"


def format_summary_context(cot_summary: str) -> str:
    state = (cot_summary or "").strip()
    return f"HIGH_STATE: {state}" if state else "HIGH_STATE: none."


def format_point(point_tensor, cot="", include_answer=True):
    """Return the high-policy text label stored in the dataset ``cot`` field."""
    return (cot or "").strip()
