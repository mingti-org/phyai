"""ScanAR task templates and robot poses adapted from Xiaomi-Robotics-U1."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from phyai_utils_tools.models.xiaomi_u1.tokenizer import BOS, BSS, SPECIAL_TOKEN

SCENE_GEN_SYSTEM = (
    "You are an advanced controllable image generation model specialized in "
    "synthesizing high-quality robotic vision data. You will receive a scene "
    "description of the robot workspace and the robot proprioception at a "
    "target timestep. Your task is to generate the high-quality observation at "
    "the specified target timestep containing 3 views. Multi-View Consistency: High."
)
SCENE_EDIT_SYSTEM = (
    "You are a powerful scene editing model. You will receive an editing "
    "instruction and a sequence of multi-view images from the same scene. "
    "Apply the instruction to the specified elements consistently across all "
    "views. Keep everything not mentioned in the instruction unchanged. Do "
    "not add, remove, or modify any other elements. Preserve the original "
    "viewpoint, composition, style, lighting, and temporal continuity unless "
    "instructed otherwise."
)
ARMS = {
    "g1": "AgiBot G1",
    "g2": "AgiBot G2",
    "arx": "ARX Robot",
    "aloha": "AgileX Aloha",
}
ARM_NAMES = ARMS | {name.lower(): name for name in ARMS.values()}
STATE_FIELDS = {"ee_pos": 3, "ee_quat_xyzw": 4, "gripper_pos": 1}
ASPECT_RATIOS = {"1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9"}


@cache
def _arm_data(filename: str) -> dict:
    return json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))[
        "arm_types"
    ]


def format_proprio(arm: str, proprio: Mapping[str, Any]) -> str:
    """Apply the training quaternion sign convention and compact JSON formatting."""
    fields = {
        f"{side}_{kind}": (side, kind, size)
        for side in ("left", "right")
        for kind, size in STATE_FIELDS.items()
    }
    if proprio.keys() != fields.keys():
        raise ValueError(f"Expected proprio fields {list(fields)}.")
    normalized = {}
    for key, (side, kind, size) in fields.items():
        value = np.atleast_1d(np.asarray(proprio[key], dtype=np.float64))
        if value.shape != (size,) or not np.isfinite(value).all():
            raise ValueError(f"{key} requires {size} finite numbers.")
        values = value.tolist()
        if kind == "ee_quat_xyzw":
            if abs(math.sqrt(sum(v * v for v in values)) - 1.0) > 0.01:
                raise ValueError(f"{key} requires a unit quaternion in xyzw order.")
            sign = values[3]
            if arm in ("AgiBot G1", "AgiBot G2"):
                refs = _arm_data("quat_sign_refs.json")[arm][side]
                dots = (sum(a * b for a, b in zip(values, q)) for q in refs)
                sign = max(dots, key=abs)
            if sign < 0:
                values = [-v for v in values]
        normalized[key] = [round(v, 3) or 0.0 for v in values]
    return json.dumps(normalized, separators=(",", ":"))


@dataclass(frozen=True)
class TaskPrompt:
    # Input images, when present, go between instruction and suffix.
    prefix: str
    instruction: str
    suffix: str
    max_images: int
    image_size: tuple[int, int] | None = None
    max_new_tokens: int = 32768


def build_prompt(
    task: str,
    text: str | Sequence[str],
    num_images: int,
    *,
    arm_type: str = "AgiBot G1",
    proprio: Mapping[str, Any] | None = None,
    seed: int | None = None,
    aspect_ratio: str | None = "1:1",
    image_area: int = 1024**2,
) -> TaskPrompt:
    if not isinstance(text, str):
        if task != "scene_edit" or not text:
            raise ValueError("Only scene_edit accepts a list of instructions.")
        parts = [" ".join(part.split()).rstrip(".") for part in text]
        if not all(parts):
            raise ValueError("An edit instruction is empty.")
        text = ". ".join(parts) + "."
    if task in ("scene_gen", "scene_edit") and SPECIAL_TOKEN.search(text):
        raise ValueError("Prompt text contains a reserved token.")
    if task in ("t2i", "scene_gen") and num_images:
        raise ValueError(f"{task} does not take input images.")
    if task in ("t2i", "x2i"):
        if "<|VIS_PLH|>" in text:
            raise ValueError(
                "Reference image placeholders are inserted by the processor."
            )
        if task == "x2i" and num_images < 1:
            raise ValueError("x2i requires at least one reference image.")
        size = None
        if task == "t2i" and aspect_ratio is not None:
            if aspect_ratio not in ASPECT_RATIOS or image_area <= 0:
                raise ValueError("Invalid output aspect ratio or pixel area.")
            w, h = (int(v) for v in aspect_ratio.split(":"))
            cells = image_area / 256
            size = int(math.sqrt(cells * h / w)), int(math.sqrt(cells * w / h))
            if min(size) == 0:
                raise ValueError(
                    "Output pixel area is too small for this aspect ratio."
                )
        prefix = f"{BOS}You are a helpful assistant for {task} task. USER:"
        return TaskPrompt(prefix, f" {text}", f" ASSISTANT: {BSS}", 1, size)
    if task == "scene_gen":
        arm = ARM_NAMES.get(" ".join(arm_type.split()).lower())
        if arm is None:
            raise ValueError(f"Unknown arm type {arm_type!r}.")
        scene = text.strip()
        if not scene or any(
            marker in scene
            for marker in (
                "Current Robot Proprioception:",
                "Scene Description:",
                "Robot Arm Type:",
            )
        ):
            raise ValueError(
                "Expected a scene description without prompt field markers."
            )
        if proprio is None:
            poses = _arm_data("default_poses.json")[arm]
            proprio = random.Random(seed).choice(poses)["proprio"]
        state = format_proprio(arm, proprio)
        prefix = f"{BOS}{SCENE_GEN_SYSTEM} Robot Arm Type: {arm}."
        return TaskPrompt(
            prefix,
            f" Scene Description: {scene} Current Robot Proprioception: {state}. ",
            BSS,
            3,
        )
    if task == "scene_edit":
        if not 1 <= num_images <= 8:
            raise ValueError("scene_edit requires one to eight reference views.")
        instruction = " ".join(text.split())
        if not instruction or "Edit Instruction:" in instruction:
            raise ValueError(
                "Expected a nonempty scene edit instruction without the field marker."
            )
        consistency = "High" if instruction.startswith("Change the lighting") else "Low"
        prefix = f"{BOS}{SCENE_EDIT_SYSTEM} Multi-View Consistency: {consistency}."
        return TaskPrompt(
            prefix,
            f" Edit Instruction: {instruction} ",
            BSS,
            num_images,
            max_new_tokens=12800,
        )
    raise ValueError(f"Unknown Xiaomi U1 task {task!r}.")
