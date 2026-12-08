"""Canonical L4a multi-view 2D->3D visual grounding package."""

from __future__ import annotations

from .box_matching import (
    box_centre,
    clean_boxes,
    marked_at_text,
    match_multiview_boxes,
    names_a_part,
    read_box,
    read_boxes,
)
from .locator import LocatedTarget, VisualLocator
from .workspace_tracker import ClearanceTracker, TablePlane, describe_aim_point

__all__ = [
    "ClearanceTracker",
    "LocatedTarget",
    "TablePlane",
    "VisualLocator",
    "box_centre",
    "clean_boxes",
    "describe_aim_point",
    "marked_at_text",
    "match_multiview_boxes",
    "names_a_part",
    "read_box",
    "read_boxes",
]
