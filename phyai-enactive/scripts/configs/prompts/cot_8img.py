"""
Prompt config: full_cot_hist_act mode with CoT reasoning (centimeters + direction words), 8 images.

For archived non-full_cot_hist_act modes, use archived_cot_8img.py instead.

This reuses the 4-image prompt text and only changes NUM_UNDERSTANDER_IMAGES.

Output example (full_cot_hist_act, include_answer=False):
<think>short first-person reasoning</think>
"""

from scripts.configs.prompts.cot_4img import *  # noqa: F401,F403

NUM_UNDERSTANDER_IMAGES = 8
