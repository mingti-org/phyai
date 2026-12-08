"""Embodiment-aware prompts for causal video/action generation.

Runtime selects this recipe via ``prompt_path``. ``GeneratorInputNormalizer``
renders it through the common ``PromptAdapter``. The literal templates are
part of the checkpoint's tokenization contract: preserve whitespace and
repeated ``{task}`` substitutions when loading existing weights.

Multi-view embodiments repeat the task description in the same prompt.
Task strings are lowercased before substitution.
"""

from __future__ import annotations


PROMPT_SERIALIZATION = "raw_text"
SYSTEM_PROMPT = None
USER_CONTENT_LAYOUT = [
    {"type": "text", "source": "user_text"},
]


# ---------------------------------------------------------------------------
# Per-embodiment template strings.
#
# Keep the committed byte sequence; ``.format(task=...)`` only substitutes
# the task text.
# ---------------------------------------------------------------------------
EMBODIMENT_TEMPLATES: dict[str, str] = {
    # OXE_DROID — 3 views, wrist on top spanning 2x width, 2 exterior on bottom
    "oxe_droid": (
        "A multi-view video shows that a robot {task}"
        " The video is split into three views: The top view shows the camera view from"
        " the robot's wrist, the bottom-left view shows the camera view from the left"
        " exterior camera, and the bottom-right view shows the camera view from the right"
        " exterior camera. During training, one of the two bottom exterior views may be"
        " a black screen (dropped view). The robot {task}"
    ),
    # AGIBOT — 4 views, head/right_hand/left_hand + black filler
    "agibot": (
        "A multi-view video shows that a robot {task}"
        " The video is split into four views: The top-left view shows the camera view"
        " from the robot's head, the top-right view shows the camera view from the right"
        " hand, the bottom-left view shows the camera view from the left hand, and the"
        " bottom-right view is a black screen (inactive view). The robot {task}"
    ),
    # GR1_UNIFIED — single view, human action
    "gr1_unified": "A single view video shows that a human {task}",
    # MECKA_HANDS — single view, human action (cotrain)
    "mecka_hands": "A single view video shows that a human {task}",
    # XDOF — 4 views same layout as AGIBOT (text identical to AGIBOT in reference)
    "xdof": (
        "A multi-view video shows that a robot {task}"
        " The video is split into four views: The top-left view shows the camera view"
        " from the robot's head, the top-right view shows the camera view from the right"
        " hand, the bottom-left view shows the camera view from the left hand, and the"
        " bottom-right view is a black screen (inactive view). The robot {task}"
    ),
    # YAM — 4 views, top/right/left + black
    "yam": (
        "A multi-view video shows that a robot {task}"
        " The video is split into four views: The top-left view shows the top camera,"
        " the top-right view shows the right camera, the bottom-left view shows the left"
        " camera, and the bottom-right view is a black screen. The robot {task}"
    ),
}


# UMT5 encodes this negative prompt for classifier-free guidance. Preserve
# its bytes to keep prompt_emb_nega identical for existing checkpoints.
NEGATIVE_PROMPT = (
    "Vibrant colors, overexposed, static, blurry details, text, subtitles, style,"
    " artwork, painting, image, still, grayscale, dull, worst quality, low quality,"
    " JPEG artifacts, ugly, mutilated, extra fingers, bad hands, bad face, deformed,"
    " disfigured, mutated limbs, fused fingers, stagnant image, cluttered background,"
    " three legs, many people in the background, walking backwards."
)


def format_user_text(instruction, embodiment=None, **_) -> str:
    """Format the raw task description into the per-embodiment prompt.

    Lowercase the task before substitution to preserve the tokenization
    contract used by existing checkpoints.
    """
    if embodiment not in EMBODIMENT_TEMPLATES:
        raise ValueError(
            f"Unknown embodiment {embodiment!r}; known: {sorted(EMBODIMENT_TEMPLATES)}"
        )
    return EMBODIMENT_TEMPLATES[embodiment].format(task=str(instruction).lower())


__all__ = [
    "EMBODIMENT_TEMPLATES",
    "PROMPT_SERIALIZATION",
    "NEGATIVE_PROMPT",
    "SYSTEM_PROMPT",
    "USER_CONTENT_LAYOUT",
    "format_user_text",
]
