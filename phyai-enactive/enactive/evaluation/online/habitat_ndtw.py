"""Dense VLN-CE ground truth and Habitat nDTW result validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

PROTOCOL = "vlnce-fastdtw-radius1-euclidean3d-v1"
SCALE_M = 3.0


def load_ground_truth(path):
    raw = Path(path).read_bytes()
    data = json.loads(gzip.decompress(raw))
    if not isinstance(data, dict):
        raise ValueError("nDTW GT must map episode IDs to locations")
    contract = {
        "protocol": PROTOCOL,
        "scale_m": SCALE_M,
        "gt_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return data, contract


def ground_truth_locations(data, episode_id):
    try:
        points = data[str(episode_id)]["locations"]
        if not isinstance(points, list) or not points:
            raise ValueError("expected a nonempty list of locations")
        if any(
            not isinstance(point, list) or len(point) != 3 or not all(map(_finite_number, point))
            for point in points
        ):
            raise ValueError("expected finite XYZ locations")
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid or missing nDTW GT for episode {episode_id}") from exc
    return points


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_result(row, expected):
    if row.get("ndtw_contract") != expected:
        raise ValueError("nDTW result contract mismatch")
    if expected is None:
        return
    if not isinstance(expected, dict) or set(expected) != {"protocol", "scale_m", "gt_sha256"}:
        raise ValueError("invalid nDTW contract")
    digest = expected["gt_sha256"]
    if (
        expected["protocol"] != PROTOCOL or expected["scale_m"] != SCALE_M
        or not isinstance(digest, str) or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("unsupported nDTW contract")
    value = row.get("ndtw")
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("nDTW must be finite and in [0, 1]")


def summarize_ndtw(rows, metric_rows):
    expected = next((row["ndtw_contract"] for row in rows if row.get("ndtw_contract") is not None), None)
    for row in rows:
        validate_result(row, expected)
    count = len(metric_rows) if expected is not None else 0
    return {
        "ndtw": fmean(row["ndtw"] for row in metric_rows) if count else None,
        "ndtw_valid_count": count,
        "ndtw_contract": expected,
    }
