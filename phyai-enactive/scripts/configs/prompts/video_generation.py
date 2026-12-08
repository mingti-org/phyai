"""Text prompt for the layerwise video-generation demo."""

PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = "You are a helpful assistant who will generate videos from a give prompt."
USER_CONTENT_LAYOUT = [
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, **_):
    return str(instruction)
