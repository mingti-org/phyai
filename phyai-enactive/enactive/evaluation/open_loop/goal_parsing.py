"""Parse understander goal coordinate strings and related frame transforms for eval.

Used by the open-loop eval (``eval_trained_data``) text-goal metrics. The
closed-loop server keeps its own more tolerant online parser, but both paths
use the same sign convention: forward / left / up are positive.
"""

from __future__ import annotations

import math
import re

import numpy as np

COORDINATE_PATTERN = (
    r"longitudinal:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(forward|backward)(?:>)?;"
    r"\s*lateral:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(left|right)(?:>)?;"
    r"\s*vertical:\s*(-?\d+\.?\d*)\s*cm\s*(?:<)?(up|down)(?:>)?;"
)


def parse_coordinate_string(text: str | None) -> np.ndarray | None:
    """Parse ``longitudinal/lateral/vertical`` cm text into meters [long, lat, up].

    Sign convention: forward / left / up are positive. Returns None if the
    text does not contain a full, finite three-axis coordinate block.
    """
    if text is None:
        return None
    match = re.search(COORDINATE_PATTERN, text, re.IGNORECASE | re.DOTALL)
    if match:
        try:
            f_val = float(match.group(1))
            f_dir = match.group(2).lower()
            l_val = float(match.group(3))
            l_dir = match.group(4).lower()
            u_val = float(match.group(5))
            u_dir = match.group(6).lower()
            if not all(math.isfinite(value) for value in (f_val, l_val, u_val)):
                return None
            real_long = -f_val if "backward" in f_dir else f_val
            real_lat = l_val if "left" in l_dir else -l_val
            real_up = -u_val if "down" in u_dir else u_val
            return np.array([real_long / 100.0, real_lat / 100.0, real_up / 100.0])
        except (ValueError, IndexError):
            return None
    return None


def calculate_direction_angle(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Angle in degrees between two vectors (999.0 for degenerate inputs)."""
    norm_a = math.hypot(*vec_a)
    norm_b = math.hypot(*vec_b)
    if norm_a < 1e-6 or norm_b < 1e-6:
        return 999.0
    cos_sim = np.clip(np.dot(vec_a / norm_a, vec_b / norm_b), -1.0, 1.0)
    return np.degrees(np.arccos(cos_sim))


def transform_point_from_understander_to_generator(
    pt_understander: np.ndarray,
    understander_state: np.ndarray,
    generator_state: np.ndarray,
) -> np.ndarray:
    """Re-express an understander-frame point in the generator frame.

    States are ``[x, y, z, yaw_deg, ...]`` world poses of the respective
    camera frames.
    """
    understander_xy = np.array(understander_state[:2])
    understander_z = understander_state[2]
    understander_yaw = understander_state[3]
    theta_understander = np.deg2rad(understander_yaw)
    c_understander, s_understander = np.cos(theta_understander), np.sin(theta_understander)
    rot_understander = np.array(
        [[c_understander, -s_understander], [s_understander, c_understander]]
    )
    pt_world_xy = rot_understander @ pt_understander[:2] + understander_xy
    pt_world_z = pt_understander[2] + understander_z
    generator_xy = np.array(generator_state[:2])
    generator_z = generator_state[2]
    generator_yaw = generator_state[3]
    theta_generator = np.deg2rad(generator_yaw)
    c_generator, s_generator = np.cos(theta_generator), np.sin(theta_generator)
    rot_generator_inv = np.array([[c_generator, s_generator], [-s_generator, c_generator]])
    pt_generator_xy = rot_generator_inv @ (pt_world_xy - generator_xy)
    return np.array([pt_generator_xy[0], pt_generator_xy[1], pt_world_z - generator_z])
