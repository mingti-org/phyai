"""Prompt config for layerwise action-flow video_vit + CognitiveMap-v0."""

from scripts.configs.prompts.cot_10img import *  # noqa: F401,F403

COGNITIVE_MAP_TOKEN_MARKER = "\n<cognitive_map>\n"

USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "cognitive_map_tokens", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
