"""
Prompt config for cot_summary with a 10-frame understander visual window.

This intentionally reuses the 4-image summary prompt text and layout.  The only
semantic change is NUM_UNDERSTANDER_IMAGES, which train_enactive.py uses to set
understander_memory_size.  With video_vit current_only, the full 10-frame window is
processed by the visual memory path while only the current-frame visual tokens
are exposed to the LLM prompt.
"""

from scripts.configs.prompts.cot_summary_4img import *  # noqa: F401,F403

NUM_UNDERSTANDER_IMAGES = 10
