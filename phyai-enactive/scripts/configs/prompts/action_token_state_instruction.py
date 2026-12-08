"""Raw state/instruction conditioning for a model-generated action token suffix."""

import numpy as np


NUM_UNDERSTANDER_IMAGES = 2
PROMPT_SERIALIZATION = "raw_text"
SYSTEM_PROMPT = None
USER_CONTENT_LAYOUT = [
    {"type": "images", "source": "prompt_images"},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, state=None, **_):
    if state is None:
        raise ValueError("This prompt recipe requires normalized state")
    if hasattr(state, "detach"):
        state = state.detach().float().cpu().numpy()
    bins = np.digitize(np.asarray(state).reshape(-1), np.linspace(-1, 1, 257)[:-1]) - 1
    state_text = " ".join(str(int(value)) for value in bins)
    instruction = str(instruction).lower().strip().replace("_", " ")
    return f"Task: {instruction}, State: {state_text};\n"
