"""
Prompt config for layerwise action-flow with current-frame VLM input and VGGT geometry memory.

The explicit geometry marker is replaced by continuous VGGT geometry embeddings
inside the Qwen understanding context builder. It is intentionally plain text so existing
tokenizers/checkpoints do not need new special-token embeddings.
"""

from scripts.configs.prompts.cot_10img import *  # noqa: F401,F403

GEOMETRY_TOKEN_MARKER = "\n<geometry>\n"

USER_CONTENT_LAYOUT = [
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "geometry_tokens", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
