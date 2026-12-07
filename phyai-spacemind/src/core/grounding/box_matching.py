"""Normalized 2D bounding-box cleaning, part-noun matching, and multi-view box pairing (L4a)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

BOX_SPAN = 1000
MAX_BOX_SHARE = 0.40

_PART_WORDS = (
    "face",
    "side",
    "rim",
    "edge",
    "handle",
    "body",
    "top",
    "bottom",
    "lid",
    "corner",
    "surface",
    "panel",
    "mouth",
    "neck",
    "base",
    "opening",
    "interior",
    "front",
    "back",
    "end",
    "wall",
    "spout",
    "brim",
    "lip",
    "half",
    "part",
    "underside",
)


def _camera_key(name: Any) -> str:
    text = " ".join(str(name or "").split()).lower()
    return text.split("(")[0].strip().strip(":,")


def read_box(value: Any) -> Optional[List[int]]:
    if isinstance(value, dict):
        for key in ("bbox_2d", "bbox", "box_2d", "box", "rect"):
            if key in value:
                return read_box(value[key])
        if all(k in value for k in ("x1", "y1", "x2", "y2")):
            value = [value["x1"], value["y1"], value["x2"], value["y2"]]
        elif all(k in value for k in ("x0", "y0", "x1", "y1")):
            value = [value["x0"], value["y0"], value["x1"], value["y1"]]
        else:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    out: List[int] = []
    for item in list(value)[:4]:
        if isinstance(item, bool) or item is None:
            return None
        try:
            out.append(int(round(float(item))))
        except (TypeError, ValueError):
            return None
    return out


def read_boxes(value: Any) -> Dict[str, List[int]]:
    if isinstance(value, (list, tuple)):
        value = {
            entry.get("camera") or entry.get("name") or entry.get("view"): entry
            for entry in value
            if isinstance(entry, dict)
        }
    if not isinstance(value, dict):
        return {}
    out: Dict[str, List[int]] = {}
    for name, raw in value.items():
        cam = _camera_key(name)
        box = read_box(raw)
        if cam and box is not None:
            out[cam] = box
    return out


def box_fault(box: Sequence[int]) -> str:
    nums = read_box(box)
    if nums is None:
        return "not four numbers"
    x0, y0, x1, y1 = nums
    if min(nums) < 0 or max(nums) > BOX_SPAN:
        return f"coordinates outside 0..{BOX_SPAN}"
    if x1 <= x0 or y1 <= y0:
        return "inverted or empty box"
    share = float(x1 - x0) * float(y1 - y0) / float(BOX_SPAN * BOX_SPAN)
    if share >= MAX_BOX_SHARE:
        return f"covers {share:.0%} of image"
    return ""


def box_centre(box: Sequence[int]) -> Optional[Tuple[int, int]]:
    nums = read_box(box)
    if nums is None:
        return None
    return ((nums[0] + nums[2]) // 2, (nums[1] + nums[3]) // 2)


def clean_boxes(
    boxes: Any, cameras: Sequence[str] = ()
) -> Tuple[Dict[str, List[int]], List[str]]:
    known = {_camera_key(name) for name in cameras if _camera_key(name)}
    out: Dict[str, List[int]] = {}
    notes: List[str] = []
    for cam, box in sorted(read_boxes(boxes).items()):
        if known and cam not in known:
            notes.append(f"box for {cam!r} dropped: unknown camera")
            continue
        fault = box_fault(box)
        if fault:
            notes.append(f"box for {cam!r} dropped: {fault}")
            continue
        out[cam] = list(box)
    return out, notes


def marked_at_text(target_boxes: Any, target: str = "") -> str:
    boxes, _ = clean_boxes(target_boxes)
    if not boxes:
        return ""
    parts = []
    for cam, box in sorted(boxes.items()):
        centre = box_centre(box)
        if centre is not None:
            parts.append(f"{cam} at ({centre[0]}, {centre[1]}) / {BOX_SPAN}")
    if not parts:
        return ""
    label = repr(target.strip()) if target.strip() else "target"
    return f"Plan-time 2D boxes for {label}: {'; '.join(parts)}."


def names_a_part(phrase: str) -> bool:
    tokens = re.findall(r"[a-z]+", str(phrase or "").lower())
    return any(tok.rstrip("s") in _PART_WORDS for tok in tokens)


def match_multiview_boxes(
    boxes: Dict[str, List[int]],
    preferred_order: Sequence[str] = ("wrist", "scene", "side"),
) -> List[Tuple[str, List[int]]]:
    order = {cam: idx for idx, cam in enumerate(preferred_order)}
    return sorted(boxes.items(), key=lambda pair: (order.get(pair[0], 99), pair[0]))
