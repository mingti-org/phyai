"""Private constants shared by Codex Harness runtime components."""

from __future__ import annotations

import re


OPERATOR_EVENT_LIMIT = 80
OPERATOR_EVENT_VALUE_LIMIT = 800
LIVE_OUTPUT_LIMIT = 4000
LIVE_RAW_LIMIT = 8000
MAX_HISTORY_IMAGE_BYTES = 4 * 1024 * 1024
MIN_RECENT_HISTORY_IMAGES = 2
RECENT_OBSERVATION_LIMIT = 5
OMITTED_HISTORY_IMAGE_TEXT = "[earlier camera image omitted to bound request size]"
SAM3_MIN_SCORE = 0.2
GROUNDING_XY_TOL_M = 0.05
COARSE_APPROACH_MIN_HEIGHT_M = 0.15
COARSE_APPROACH_MAX_HEIGHT_M = 0.20
FINE_CORRECTION_XY_TOL_M = 0.03
FINE_CORRECTION_MIN_HEIGHT_M = 0.05
FINE_CORRECTION_MAX_HEIGHT_M = 0.20
SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M = 0.05
SINGLE_CHUNK_PREGRASP_STANDOFF_M = 0.045
AIR_GRASP_MAX_OPENING_M = 0.005
LIKELY_HELD_MIN_OPENING_M = 0.01
LIKELY_HELD_MAX_OPENING_M = 0.055
ANALYTIC_LIFT_MIN_M = 0.04
ANALYTIC_LIFT_MAX_XY_DRIFT_M = 0.04
HELD_OBJECT_MAX_EEF_DISTANCE_M = 0.14
HELD_OBJECT_COLOR_VERIFIED_MAX_EEF_DISTANCE_M = 0.18
HELD_OBJECT_MAX_ABOVE_EEF_M = 0.06
HELD_ROUND_VESSEL_MAX_ABOVE_EEF_M = 0.015
HELD_OFFSET_INVALIDATION_ANGLE_RAD = 0.20
RELEASE_TARGET_XY_TOL_M = 0.085
RELEASE_TARGET_MAX_ABOVE_M = 0.16
COLOR_IDENTITY_MIN_FRACTION = 0.06
COLOR_IDENTITY_CONFLICT_FRACTION = 0.20
VLA_RELEASED_MIN_OPENING_M = 0.065
LIVE_BOUNDARY_RE = re.compile(r"\*{2,}|[\r\n]+|(?<=[.!?。！？])\s*")
PROTOCOL_META_RE = re.compile(
    r"\b(?:analysis|commentary|final)\s+channel\b"
    r"|\bchannel\s+(?:flag|header|message|selection|setup|switch|usage)\b"
    r"|\b(?:assistant final syntax|final answer|final response|final submission|output decorator)\b"
    r"|\b(?:single|one)[-\s]+(?:action|primitive|tool call).*(?:limit|per turn)\b"
    r"|\b(?:single|one)[-\s]+tool(?:[-\s]+call)?[-\s]+per[-\s]+turn\b"
    r"|\b(?:awaiting (?:the )?next observation|no further action(?: taken)?(?: this turn)?)\b",
    flags=re.IGNORECASE,
)
PROTOCOL_LEAD_RE = re.compile(
    r"^(?:adopting|adjusting|automating|choosing|clarifying|committing|confirming|correcting|creating|"
    r"deciding|determining|emitting|evaluating|finalizing|identifying|planning|preparing|reporting|"
    r"selecting|sending|setting|switching|tagging|testing|transitioning)\b.*\b(?:assistant|channel|"
    r"final|function|message|output|per[-\s]+turn|protocol|response|single[-\s]+tool|tool call)\b",
    flags=re.IGNORECASE,
)
MEMORY_STOPWORDS = {
    "and",
    "both",
    "from",
    "into",
    "left",
    "place",
    "put",
    "right",
    "task",
    "that",
    "the",
    "then",
    "this",
    "with",
}
