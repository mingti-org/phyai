"""Canonical action trajectory reference-frame names.

The names describe the point used as the reference, independently of the
robot or simulator that consumes the action.
"""

from __future__ import annotations

from typing import Any


STEP_DELTA = "step_delta"
CHUNK_ANCHOR = "chunk_anchor"
ABSOLUTE_TARGET = "absolute_target"

ACTION_REPRESENTATIONS = frozenset({STEP_DELTA, CHUNK_ANCHOR, ABSOLUTE_TARGET})
NAVIGATION_ACTION_REPRESENTATIONS = frozenset({STEP_DELTA, CHUNK_ANCHOR})
JOINT_POSITION_ACTION_REPRESENTATIONS = frozenset({CHUNK_ANCHOR, ABSOLUTE_TARGET})


def _normalized_text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Action representation must be a string, got {value!r}")
    return value.strip().lower()


def normalize_action_representation(value: Any) -> str:
    """Validate a canonical representation without accepting legacy aliases."""

    representation = _normalized_text(value)
    if representation not in ACTION_REPRESENTATIONS:
        raise ValueError(
            "Action representation must be one of "
            f"{sorted(ACTION_REPRESENTATIONS)}, got {value!r}"
        )
    return representation


def normalize_navigation_action_representation(value: Any) -> str:
    representation = normalize_action_representation(value)
    if representation not in NAVIGATION_ACTION_REPRESENTATIONS:
        raise ValueError(
            "Navigation action representation must be 'step_delta' or "
            f"'chunk_anchor', got {value!r}"
        )
    return representation


def normalize_joint_position_action_representation(value: Any) -> str:
    representation = normalize_action_representation(value)
    if representation not in JOINT_POSITION_ACTION_REPRESENTATIONS:
        raise ValueError(
            "Joint-position action representation must be 'chunk_anchor' or "
            f"'absolute_target', got {value!r}"
        )
    return representation



__all__ = [
    "ABSOLUTE_TARGET",
    "ACTION_REPRESENTATIONS",
    "CHUNK_ANCHOR",
    "JOINT_POSITION_ACTION_REPRESENTATIONS",
    "NAVIGATION_ACTION_REPRESENTATIONS",
    "STEP_DELTA",
    "normalize_action_representation",
    "normalize_joint_position_action_representation",
    "normalize_navigation_action_representation",
]
