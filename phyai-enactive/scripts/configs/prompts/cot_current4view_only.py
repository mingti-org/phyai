"""Current four views only; no temporal visual-memory input."""
from scripts.configs.prompts.cot_4img import (  # noqa: F401
    COORDINATE_REGEX,
    PROMPT_SERIALIZATION,
    SYSTEM_PROMPT,
    USER_PROMPT_MODES,
    format_point,
    format_user_text,
)

CURRENT_VIEW_NAMES = ("front", "left", "right", "rear")
NUM_UNDERSTANDER_IMAGES = 1
USER_CONTENT_LAYOUT = [
    {"type": "current_views", "source": "current_views", "min_items": 4,
     "max_items": 4, "optional": False, "text": "Current {name} view:"},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
