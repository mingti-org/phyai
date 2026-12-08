"""ROS boundary helpers shared by native clients, without ROS imports.

Keep imports stdlib-only so robot workers can use their system interpreter.
Image decoding receives that interpreter's NumPy module explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence


def build_environment(
    setup_scripts: Sequence[str],
    *,
    domain_id: int,
    localhost_only: bool,
    base_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Source ROS installations in order and select the worker's DDS domain."""
    environment = dict(os.environ if base_environment is None else base_environment)
    paths = tuple(Path(value).expanduser() for value in setup_scripts)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"ROS setup scripts do not exist: {missing}")
    completed = subprocess.run(
        [
            "/bin/bash", "-c",
            'set -e; for setup in "$@"; do source "$setup"; done; env -0',
            "enactive-ros", *(str(path) for path in paths),
        ],
        env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if completed.returncode:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"failed to load ROS environment: {detail or completed.returncode}")
    for record in completed.stdout.split(b"\0"):
        if b"=" in record:
            key, value = record.split(b"=", 1)
            environment[key.decode("utf-8")] = value.decode("utf-8")
    environment["ROS_DOMAIN_ID"] = str(domain_id)
    environment["ROS_LOCALHOST_ONLY"] = "1" if localhost_only else "0"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def decode_image(message: Any, np: Any) -> Any:
    """Decode a ROS sensor_msgs/Image into contiguous H×W×3 RGB uint8."""
    encoding = str(message.encoding or "").strip().lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported ROS image encoding: {encoding!r}")
    height, width, step = int(message.height), int(message.width), int(message.step)
    if height <= 0 or width <= 0 or step < width * channels:
        raise ValueError(
            f"invalid ROS image dimensions: height={height} width={width} step={step} encoding={encoding}"
        )
    raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
    if raw.size < height * step:
        raise ValueError("ROS image data is truncated")
    rows = raw[:height * step].reshape(height, step)
    image = rows[:, :width * channels].reshape(height, width, channels)
    if encoding in ("bgr8", "bgra8"):
        image = image[..., [2, 1, 0, 3] if channels == 4 else [2, 1, 0]]
    if channels == 4:
        image = image[..., :3]
    elif channels == 1:
        image = np.repeat(image, 3, axis=-1)
    return np.ascontiguousarray(image, dtype=np.uint8)


def missing_inputs(
    condition: Any,
    images: Mapping[str, Any],
    joint_positions: Mapping[str, Any],
    required_views: Sequence[str],
    required_arms: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Return sorted lists of camera views and arms still missing from the ROS cache."""
    with condition:
        return (
            sorted(set(required_views) - set(images)),
            sorted(set(required_arms) - set(joint_positions)),
        )
