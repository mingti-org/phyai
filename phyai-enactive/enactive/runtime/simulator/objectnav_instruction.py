"""Shared human-readable ObjectNav evaluation instructions."""

from typing import Literal


def objectnav_instruction(category: str, *, benchmark: Literal["hm3d", "ovon"]) -> str:
    """Format policy input only; never rewrite the native goal category."""
    if benchmark not in {"hm3d", "ovon"}:
        raise ValueError(f"unsupported ObjectNav benchmark: {benchmark}")
    category = category.strip()
    display_name = " ".join(category.replace("_", " ").split())
    if not display_name:
        raise ValueError("ObjectNav instruction requires a non-empty category")
    if benchmark == "hm3d" and category == "tv_monitor":
        display_name = "TV monitor"
    return f"Find a {display_name}."
