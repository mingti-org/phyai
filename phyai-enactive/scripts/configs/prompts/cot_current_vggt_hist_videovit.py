"""
Prompt config for layerwise action-flow joint route (Run34):
  - video_vit current_only 10imgs: VLM input contains 1 current-image marker,
    but the visual encoder masked_scatters tokens from a temporally-fused
    aggregate of 10 understander frames (joint_causal_replace temporal attention).
  - VGGT-Omega geometry registers: 256-text checkpoint, balanced preprocessing,
    inserted as understanding embeddings at the <geometry> marker.

Both pathways consume the SAME understander_images[B, 10, C, H, W] tensor. They do not
collide: video_vit side replaces the image_pad token, VGGT side replaces the
<geometry> text span with continuous embeddings. Layout text is identical to cot_current_vggt_hist
(Run33b); the joint behavior is selected by visual_memory_type=video_vit +
output_mode=current_only in the model config.
"""

from scripts.configs.prompts.cot_10img import *  # noqa: F401,F403  inherits NUM_UNDERSTANDER_IMAGES=10

GEOMETRY_TOKEN_MARKER = "\n<geometry>\n"

USER_CONTENT_LAYOUT = [
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "geometry_tokens", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
