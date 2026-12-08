"""Chat-template recipe with all observation images before the instruction text."""

NUM_UNDERSTANDER_IMAGES = 1
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None
USER_CONTENT_LAYOUT = [
    {"type": "images", "source": "prompt_images"},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, **_):
    return str(instruction)
