from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ParsedLocalGoal:
    forward_m: float
    lateral_m: float
    up_m: float
    lateral_direction: str

    @property
    def xy(self) -> tuple[float, float]:
        return self.forward_m, self.lateral_m

    @property
    def manhattan_xy_m(self) -> float:
        return abs(self.forward_m) + abs(self.lateral_m)


def _search_any(patterns: Iterable[str], text: str):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match
    return None


def parse_online_local_goal(text: str) -> ParsedLocalGoal | None:
    """Parse the tolerant online forward/left/up centimeter goal format."""

    long_match = _search_any(
        (
            r"longitudinal:\s*(-?\d+\.?\d*)\s*cm(?:\s*(?:<)?(forward|backward)(?:>)?)?",
            r"forward:\s*(-?\d+\.?\d*)\s*cm(?:\s*(?:<)?(forward|backward)(?:>)?)?",
        ),
        text,
    )
    lat_match = _search_any(
        (r"lateral:\s*(-?\d+\.?\d*)\s*cm(?:\s*(?:<)?(left|right)(?:>)?)?",),
        text,
    )
    if long_match is None or lat_match is None:
        return None
    vert_match = _search_any(
        (
            r"vertical:\s*(-?\d+\.?\d*)\s*cm(?:\s*(?:<)?(up|down)(?:>)?)?",
            r"up:\s*(-?\d+\.?\d*)\s*cm(?:\s*(?:<)?(up|down)(?:>)?)?",
        ),
        text,
    )

    long_value = float(long_match.group(1)) / 100.0
    long_direction = (long_match.group(2) or "forward").lower()
    lateral_value = float(lat_match.group(1)) / 100.0
    lateral_direction = (lat_match.group(2) or "left").lower()
    forward_m = -long_value if long_direction == "backward" else long_value
    lateral_m = lateral_value if lateral_direction == "left" else -lateral_value
    up_m = 0.0
    if vert_match is not None:
        up_value = float(vert_match.group(1)) / 100.0
        up_direction = (vert_match.group(2) or "up").lower()
        up_m = -up_value if up_direction == "down" else up_value
    return ParsedLocalGoal(
        forward_m=forward_m,
        lateral_m=lateral_m,
        up_m=up_m,
        lateral_direction=lateral_direction,
    )
