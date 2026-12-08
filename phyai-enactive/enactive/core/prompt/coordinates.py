"""Directional waypoint text shared by navigation prompt recipes."""

from typing import Any


DIRECTIONAL_CENTIMETERS_REGEX = (
    r"longitudinal:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(forward|backward)(?:>)?;\s*"
    r"lateral:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(left|right)(?:>)?;\s*"
    r"vertical:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(up|down)(?:>)?;"
)


def format_directional_centimeters(point_tensor: Any) -> str:
    """Format a [forward, left, up] waypoint in meters as rounded centimeters."""
    scaled = point_tensor * 100.0
    fwd, lat, up = scaled[0], scaled[1], scaled[2]
    fwd_dir = "<forward>" if fwd >= 0 else "<backward>"
    lat_dir = "<left>" if lat >= 0 else "<right>"
    up_dir = "<up>" if up >= 0 else "<down>"
    return (
        f"longitudinal: {abs(fwd):.0f} cm {fwd_dir}; "
        f"lateral: {abs(lat):.0f} cm {lat_dir}; "
        f"vertical: {abs(up):.0f} cm {up_dir};"
    )
