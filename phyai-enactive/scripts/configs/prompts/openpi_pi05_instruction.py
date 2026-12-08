"""OpenPI pi0.5 instruction-only prompt recipe."""

from scripts.configs.prompts.openpi_pi05_state_instruction import *  # noqa: F401,F403
from scripts.configs.prompts.openpi_pi05_state_instruction import clean_instruction


def format_user_text(instruction, **_):
    return f"{clean_instruction(instruction)}\n"
