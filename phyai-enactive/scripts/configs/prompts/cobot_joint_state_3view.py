"""Three-view chat prompt for Aloha-layout bimanual joint control."""

import numpy as np

from scripts.configs.prompts.openpi_pi05_state_instruction import clean_instruction


NUM_UNDERSTANDER_IMAGES = 3
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = None

USER_CONTENT_LAYOUT = [
    {"type": "text", "source": "user_text"},
    {
        "type": "labeled_images",
        "source": "prompt_images",
        "labels": ("Head", "Left wrist", "Right wrist"),
        "text": "{name} image: ",
    },
    {"type": "text", "source": "summary_context"},
]


def format_user_text(instruction, robot="Aloha", overall_speed="0.5", **_):
    task = clean_instruction(instruction).rstrip()
    if task and task[-1] not in ".!?":
        task += "."
    return (
        f"Robot: {str(robot).strip()}\n"
        f"Overall speed: {str(overall_speed).strip()}\n"
        f"Task: {task}\n"
    )


def format_state_prompt(state, n_bins=256):
    values = np.asarray(state, dtype=np.float32).reshape(-1)
    values = np.clip(values, -1.0, 1.0)
    token_ids = np.floor(((values + 1.0) / 2.0) * (int(n_bins) - 1)).astype(np.int64)
    return "States: " + " ".join(str(int(value)) for value in token_ids)
