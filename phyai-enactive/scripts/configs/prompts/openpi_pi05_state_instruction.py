"""OpenPI pi0.5 normalized-state and instruction prompt recipe."""

import numpy as np


NUM_UNDERSTANDER_IMAGES = 2
PROMPT_SERIALIZATION = "raw_text"
SYSTEM_PROMPT = None
USER_CONTENT_LAYOUT = [
    {"type": "images", "source": "prompt_images"},
    {"type": "text", "source": "user_text"},
]


def clean_instruction(instruction):
    return str(instruction).strip().replace("_", " ").replace("\n", " ")


def discretize_state(state):
    values = np.asarray(state).reshape(-1)
    return np.digitize(values, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1


def format_user_text(instruction, state=None, **_):
    if state is None:
        raise ValueError("This prompt recipe requires normalized state")
    if hasattr(state, "detach"):
        state = state.detach().double().cpu().numpy()
    state_text = " ".join(str(int(value)) for value in discretize_state(state))
    return f"Task: {clean_instruction(instruction)}, State: {state_text};\nAction: "
