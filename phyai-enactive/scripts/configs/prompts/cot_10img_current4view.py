"""Prompt config: 10-frame front video_vit memory plus current 4-view images."""

from scripts.configs.prompts.cot_10img import *  # noqa: F401,F403

NUM_UNDERSTANDER_IMAGES = 10
CURRENT_VIEW_NAMES = ("front", "left", "right", "rear")

# Four-view samples use all named current views. Front-only samples fall back
# to the inherited current front image without duplicating it as side/rear.
USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {
        "type": "current_views",
        "source": "current_views",
        "min_items": 4,
        "max_items": 4,
        "fallback_source": "current_image",
        "optional": True,
        "text": "Current {name} view:",
    },
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
