"""Read real ARX DAgger sample pairs and derive an optional Actor-only gripper label."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
from typing import Any

import numpy as np
from PIL import Image

from .arx_recording import RECORDING_HZ


JOINT_DIM = 14
SENSOR_VIEWS = {"head": "base", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
SENSOR_KEYS = ("image:base", "image:left_wrist", "image:right_wrist", "joint:left", "joint:right")
STEP_NS = 1e9 / RECORDING_HZ


def validate_gripper_closure(spec: dict, encoding: dict) -> dict:
    if not isinstance(spec, dict) or set(spec) != {"grippers", "movement_threshold_rad"}:
        raise ValueError("ARX gripper closure requires grippers and movement_threshold_rad")
    threshold, grippers = spec["movement_threshold_rad"], spec["grippers"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("ARX gripper closure requires a positive movement threshold in radians")
    if not isinstance(grippers, list) or not grippers or encoding.get("gripper_unit") != "rad":
        raise ValueError("ARX gripper closure requires absolute calibrated grippers in radians")
    dimensions = set()
    for grip in grippers:
        if not isinstance(grip, dict) or set(grip) != {"dimension", "open_rad", "closed_rad"}:
            raise ValueError("ARX gripper closure requires dimension, open_rad and closed_rad")
        dim, opened, closed = grip["dimension"], grip["open_rad"], grip["closed_rad"]
        if type(dim) is not int or dim not in (6, 13) or dim in dimensions or encoding["delta_mask"][dim]:
            raise ValueError("ARX gripper closure requires distinct absolute gripper dimensions")
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in (opened, closed)):
            raise ValueError("ARX gripper closure endpoints must be finite")
        if abs(opened - closed) <= threshold or any(
            abs(value - encoding["center"][dim]) > encoding["scale"][dim] + 1e-6 for value in (opened, closed)
        ):
            raise ValueError("ARX gripper closure endpoints are indistinct or outside the Actor range")
        dimensions.add(dim)
    return spec


@dataclass(frozen=True)
class CorrectionSamples:
    qpos: np.ndarray
    reference_ns: np.ndarray
    source_ns: np.ndarray
    received_ns: np.ndarray
    sample_ids: np.ndarray

    def valid_steps(self) -> np.ndarray:
        """One execution proxy per adjacent, synchronized source pair."""
        source = self.source_ns
        ref = self.reference_ns
        valid_frame = (np.abs(source - ref[:, None]).max(axis=1) <= 1e8) & (np.ptp(source, axis=1) <= STEP_NS)
        gap = np.diff(ref)
        return (
            valid_frame[:-1] & valid_frame[1:]
            & (gap >= 0.5 * STEP_NS) & (gap <= 1.5 * STEP_NS)
            & (source[:-1].max(axis=1) <= ref[1:])
            # Both joint acquisitions must advance to demonstrate a new measured pose.
            & (np.diff(source[:, -2:], axis=0) > 0).all(axis=1)
            & (self.sample_ids[1:, -2:] != self.sample_ids[:-1, -2:]).all(axis=1)
        )


def read_correction(capture: Any, *, metadata: dict, manifest: dict) -> CorrectionSamples:
    """Validate the Grus raw-first format. Its source and receipt clocks stay distinct."""
    attrs = capture.attrs
    expected = {
        "recording_mode": "raw_first", "raw_schema": "arx_independent_raw_v1",
        "session_id": manifest["capture_id"], "source_episode_id": manifest["source_episode_id"],
        "source_session_id": metadata["episode_uuid"], "source": "rlt_dagger",
        "checkpoint": metadata["checkpoint"], "task": metadata["instruction"], "fps": RECORDING_HZ,
    }
    if not attrs.get("complete") or attrs.get("sim", True) or any(attrs.get(key) != val for key, val in expected.items()):
        raise ValueError("ARX HDF5 provenance, completion or clock differs from the recording receipt")
    report = json.loads(attrs["raw_alignment_report"])
    if report.get("complete") is not True or report.get("errors"):
        raise ValueError("ARX source alignment was incomplete")
    reference = capture["timestamps/reference_source_ns"][:]
    source = capture["timestamps/source_ns"][:]
    received = capture["timestamps/received_monotonic_ns"][:]
    ids = capture["source_sample_id"][:]
    positions = np.asarray(capture["observations/qpos"][:], dtype=np.float32)
    count = len(reference)
    if (
        count < 2 or reference.shape != (count,) or positions.shape != (count, JOINT_DIM)
        or not np.isfinite(positions).all()
        or any(array.shape != (count, len(SENSOR_KEYS)) for array in (source, received, ids))
        or any(array.dtype.kind not in "iu" or (array < 0).any() for array in (reference, source, received, ids))
        or not np.array_equal(reference, source[:, 0])
        or len(np.unique(ids[:, 0])) != count
    ):
        raise ValueError("ARX independent samples have invalid state/clock shapes or repeated head samples")
    reference, source, received = (array.astype(np.int64) for array in (reference, source, received))
    received_head = received[:, 0]
    if not (np.diff(reference) > 0).all() or not (np.diff(received_head) > 0).all():
        raise ValueError("ARX independent head acquisition and receipt times must increase")
    source_hz = float((count - 1) * 1e9 / (reference[-1] - reference[0]))
    receipt_hz = float((count - 1) * 1e9 / (received_head[-1] - received_head[0]))
    if not 0.95 * RECORDING_HZ <= source_hz <= 1.05 * RECORDING_HZ:
        raise ValueError("ARX independent source rate is outside the 30 Hz tolerance")
    if not 0.90 * RECORDING_HZ <= receipt_hz <= 1.10 * RECORDING_HZ:
        raise ValueError("ARX independent receipt rate does not corroborate 30 Hz")
    if any(len(capture[f"observations/images/{key}"]) != count for key in SENSOR_VIEWS):
        raise ValueError("ARX independent correction is missing camera samples")
    return CorrectionSamples(positions, reference, source, received, ids)


def correction_observation(
    capture: Any, samples: CorrectionSamples, frame: int, metadata: dict, *, control_generation: int,
) -> dict:
    views = {}
    for camera, view in SENSOR_VIEWS.items():
        jpeg = np.asarray(capture[f"observations/images/{camera}"][frame], dtype=np.uint8)
        with Image.open(BytesIO(jpeg.tobytes())) as image:
            views[view] = np.asarray(image.convert("RGB")).copy()
    return {
        "instruction": metadata["instruction"],
        "episode_id": metadata["hardware_episode_id"],
        "control_generation": control_generation,
        "proprio_state": samples.qpos[frame].copy(),
        "rgb_views": views,
        "reference_source_ns": int(samples.reference_ns[frame]),
        "sensor_source_timestamps_ns": dict(zip(SENSOR_KEYS, samples.source_ns[frame].tolist(), strict=True)),
        "sensor_received_timestamps_ns": dict(zip(SENSOR_KEYS, samples.received_ns[frame].tolist(), strict=True)),
        "source_sample_ids": samples.sample_ids[frame].tolist(),
    }


def actor_closure_targets(
    samples: CorrectionSamples, spec: dict | None, initial_targets: dict[str, float], valid: np.ndarray,
) -> np.ndarray:
    """Retain measured joints and label calibrated closing intent through contact."""
    targets = samples.qpos[1:].copy()
    if spec is None:
        return targets
    threshold = spec["movement_threshold_rad"]
    for grip in spec["grippers"]:
        dim, endpoint = grip["dimension"], grip["closed_rad"]
        direction = np.sign(endpoint - grip["open_rad"])
        pivot = samples.qpos[0, dim]
        initial = initial_targets.get(str(dim))
        if initial is not None and (type(initial) not in (int, float) or not math.isfinite(initial)):
            raise ValueError("ARX initial gripper target must be the recorded finite robot command")
        closing = initial is not None and direction * (initial - pivot) > threshold
        for index, value in enumerate(samples.qpos[1:, dim]):
            if not valid[index]:
                closing, pivot = False, value
                continue
            change = direction * (value - pivot)
            if abs(change) > threshold:
                closing, pivot = change > 0, value
            elif closing == (change > 0):
                pivot = value
            if closing:
                targets[index, dim] = endpoint
    return targets


def correction_windows(valid: np.ndarray, chunk_size: int) -> list[tuple[int, int]]:
    """Return [start, stop) action spans with real observations at both indices."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("ARX correction chunk_size must be positive")
    ends = np.flatnonzero(np.diff(np.concatenate(([False], valid, [False]))))
    return [
        (offset, min(offset + chunk_size, stop))
        for start, stop in ends.reshape(-1, 2).tolist()
        for offset in range(start, stop, chunk_size)
    ]
