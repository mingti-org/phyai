"""
Prompt config: full_cot_hist_act mode with CoT reasoning, 10-frame understander window.

This is the clean no-summary counterpart of cot_summary_10img.py.  It reuses
the non-summary 4-image prompt text and only changes NUM_UNDERSTANDER_IMAGES.
"""

from scripts.configs.prompts.cot_4img import *  # noqa: F401,F403

NUM_UNDERSTANDER_IMAGES = 10
