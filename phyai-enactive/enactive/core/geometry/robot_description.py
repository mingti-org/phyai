"""Load dataset-owned robot geometry without dataset-specific Python branches."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation
import yaml

from enactive.core.geometry.robot_kinematics import (
    KinematicCamera,
    KinematicLink,
    KinematicModel,
    KinematicPoint,
)


_TOP_LEVEL_KEYS = {
    "schema_version",
    "name",
    "robot_types",
    "urdf",
    "root_link",
    "root_motion",
    "joint_fields",
    "state_joints",
    "action_joints",
    "action_source_joints",
    "points",
    "cameras",
}
_POINT_KEYS = {"name", "link", "offset", "label", "role", "category", "direction", "gripper_axis"}
_CAMERA_KEYS = {
    "name",
    "aliases",
    "link",
    "position",
    "quaternion_wxyz",
    "label",
    "attachment_role",
}


def load_dataset_kinematic_models(root: str | Path, info: dict[str, Any]) -> tuple[KinematicModel, ...]:
    """Load an explicit dataset-local Studio description, if one is present."""

    dataset_root = Path(root).resolve()
    declared = info.get("studio_robot_description")
    relative = Path(str(declared)) if declared else Path("meta/studio_robot.yaml")
    description_path = (dataset_root / relative).resolve()
    if not description_path.is_relative_to(dataset_root):
        raise ValueError("studio_robot_description must stay inside the dataset")
    if not description_path.is_file():
        if declared:
            raise FileNotFoundError(description_path)
        return ()
    payload = yaml.safe_load(description_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Robot description must be a YAML mapping: {description_path}")
    return (_parse_description(payload, description_path=description_path, dataset_root=dataset_root),)


def _parse_description(
    payload: dict[str, Any],
    *,
    description_path: Path,
    dataset_root: Path,
) -> KinematicModel:
    _reject_unknown(payload, _TOP_LEVEL_KEYS, context=str(description_path))
    if payload.get("schema_version") != 1:
        raise ValueError(f"{description_path}: schema_version must be integer 1")
    name = _string(payload, "name")
    robot_types = _strings(payload, "robot_types")
    urdf_path = (description_path.parent / _string(payload, "urdf")).resolve()
    if not urdf_path.is_relative_to(dataset_root) or not urdf_path.is_file():
        raise FileNotFoundError(f"Robot URDF must be a dataset-local file: {urdf_path}")
    joint_fields = payload.get("joint_fields") or {}
    if not isinstance(joint_fields, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in joint_fields.items()
    ):
        raise ValueError(f"{description_path}: joint_fields must map URDF joint names to data axis names")
    links, movable_joints, detected_root = _parse_urdf(urdf_path, joint_fields=joint_fields)
    root_link = str(payload.get("root_link") or detected_root)
    if root_link != detected_root:
        raise ValueError(f"{description_path}: root_link must match URDF root {detected_root!r}")
    state_joints = _optional_strings(payload, "state_joints")
    joints = tuple(joint_fields.get(name, name) for name in state_joints) if state_joints else movable_joints
    if len(joints) != len(set(joints)) or set(joints) != set(movable_joints):
        raise ValueError(
            f"{description_path}: state_joints must cover every movable URDF source joint exactly once"
        )
    action_joint_names = _optional_strings(payload, "action_joints")
    action_joints = tuple(joint_fields.get(name, name) for name in action_joint_names)
    if any(joint not in joints for joint in action_joints):
        raise ValueError(f"{description_path}: action_joints must refer to state joints")
    action_source_joints = _optional_strings(payload, "action_source_joints")
    if action_source_joints and len(action_source_joints) != len(action_joints):
        raise ValueError(f"{description_path}: action_source_joints must align with action_joints")
    link_names = {root_link, *(link.name for link in links)}
    points = tuple(_parse_point(item, link_names, description_path) for item in _mappings(payload, "points"))
    cameras = tuple(_parse_camera(item, link_names, description_path) for item in _mappings(payload, "cameras"))
    root_motion = str(payload.get("root_motion") or "fixed")
    if root_motion not in {"fixed", "support_contact"}:
        raise ValueError(f"{description_path}: root_motion must be fixed or support_contact")
    return KinematicModel(
        name=name,
        robot_types=robot_types,
        joints=joints,
        links=links,
        points=points,
        cameras=cameras,
        action_joints=action_joints,
        action_source_joints=action_source_joints,
        root_link=root_link,
        root_motion=root_motion,
    )


def _parse_urdf(path: Path, *, joint_fields: dict[str, str]) -> tuple[tuple[KinematicLink, ...], tuple[str, ...], str]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid URDF {path}: {exc}") from exc
    link_names = {element.attrib.get("name", "") for element in root.findall("link")}
    records: dict[str, tuple[str, str, KinematicLink]] = {}
    child_names: set[str] = set()
    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        joint_type = joint.attrib.get("type", "")
        if joint_type not in {"fixed", "revolute", "continuous", "prismatic"}:
            raise ValueError(f"Unsupported URDF joint type {joint_type!r}: {path}")
        parent_element = joint.find("parent")
        child_element = joint.find("child")
        if parent_element is None or child_element is None:
            raise ValueError(f"URDF joint {name!r} has no parent/child: {path}")
        parent = parent_element.attrib.get("link", "")
        child = child_element.attrib.get("link", "")
        origin = joint.find("origin")
        position = _space_vector(origin.attrib.get("xyz") if origin is not None else None, default=(0.0, 0.0, 0.0))
        rpy = _space_vector(origin.attrib.get("rpy") if origin is not None else None, default=(0.0, 0.0, 0.0))
        xyzw = Rotation.from_euler("xyz", rpy).as_quat()
        quaternion = tuple(float(value) for value in xyzw[[3, 0, 1, 2]])
        axis_element = joint.find("axis")
        axis = _space_vector(axis_element.attrib.get("xyz") if axis_element is not None else None, default=(1.0, 0.0, 0.0))
        source_joint: str | None = None if joint_type == "fixed" else joint_fields.get(name, name)
        multiplier = 1.0
        offset = 0.0
        mimic = joint.find("mimic")
        if mimic is not None:
            source_name = mimic.attrib.get("joint", "")
            source_joint = joint_fields.get(source_name, source_name)
            multiplier = float(mimic.attrib.get("multiplier", 1.0))
            offset = float(mimic.attrib.get("offset", 0.0))
        records[child] = (
            parent,
            name,
            KinematicLink(
                name=child,
                parent=parent,
                position=position,
                quaternion_wxyz=quaternion,
                joint=source_joint,
                axis=axis,
                joint_multiplier=multiplier,
                joint_offset=offset,
                joint_type=joint_type,
            ),
        )
        child_names.add(child)
    roots = sorted(name for name in link_names - child_names if name)
    if len(roots) != 1:
        raise ValueError(f"URDF must have exactly one root link, found {roots}: {path}")
    ordered: list[KinematicLink] = []
    available = {roots[0]}
    pending = dict(records)
    while pending:
        ready = sorted(child for child, (parent, _, _) in pending.items() if parent in available)
        if not ready:
            raise ValueError(f"URDF joint graph is disconnected or cyclic: {path}")
        for child in ready:
            _, _, link = pending.pop(child)
            ordered.append(link)
            available.add(child)
    movable = []
    for link in ordered:
        if link.joint is not None and link.joint not in movable:
            movable.append(link.joint)
    return tuple(ordered), tuple(movable), roots[0]


def _parse_point(item: dict[str, Any], links: set[str], path: Path) -> KinematicPoint:
    _reject_unknown(item, _POINT_KEYS, context=f"{path}: point")
    link = _string(item, "link")
    if link not in links:
        raise ValueError(f"{path}: point refers to unknown link {link!r}")
    gripper_axis = item.get("gripper_axis")
    return KinematicPoint(
        name=_string(item, "name"),
        link=link,
        offset=_vector(item.get("offset", [0, 0, 0]), context=f"{path}: point.offset"),
        label=_string(item, "label"),
        role=_string(item, "role"),
        category=_string(item, "category"),
        direction=_vector(item.get("direction", [1, 0, 0]), context=f"{path}: point.direction"),
        gripper_axis=(
            _vector(gripper_axis, context=f"{path}: point.gripper_axis")
            if gripper_axis is not None else None
        ),
    )


def _parse_camera(item: dict[str, Any], links: set[str], path: Path) -> KinematicCamera:
    _reject_unknown(item, _CAMERA_KEYS, context=f"{path}: camera")
    link = _string(item, "link")
    if link not in links:
        raise ValueError(f"{path}: camera refers to unknown link {link!r}")
    return KinematicCamera(
        name=_string(item, "name"),
        aliases=_optional_strings(item, "aliases"),
        link=link,
        position=_vector(item.get("position", [0, 0, 0]), context=f"{path}: camera.position"),
        quaternion_wxyz=_quaternion(item.get("quaternion_wxyz", [1, 0, 0, 0]), context=f"{path}: camera.quaternion_wxyz"),
        label=_string(item, "label"),
        attachment_role=str(item.get("attachment_role") or "").strip(),
    )


def _reject_unknown(payload: dict[str, Any], allowed: set[str], *, context: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{context}: unknown fields: {', '.join(unknown)}")


def _string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _strings(payload: dict[str, Any], key: str) -> tuple[str, ...]:
    values = _optional_strings(payload, key)
    if not values:
        raise ValueError(f"{key} must contain at least one string")
    return values


def _optional_strings(payload: dict[str, Any], key: str) -> tuple[str, ...]:
    value = payload.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{key} must be a list of strings")
    return tuple(item.strip() for item in value)


def _mappings(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = payload.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{key} must be a list of mappings")
    return value


def _space_vector(value: str | None, *, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if value is None:
        return default
    return _vector(value.split(), context="URDF vector")


def _vector(value: Any, *, context: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(isinstance(item, bool) for item in value):
        raise ValueError(f"{context} must contain three numbers")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{context} must contain finite numbers")
    return result


def _quaternion(value: Any, *, context: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(isinstance(item, bool) for item in value):
        raise ValueError(f"{context} must contain four numbers")
    result = tuple(float(item) for item in value)
    norm = math.sqrt(sum(item * item for item in result))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError(f"{context} must be a finite non-zero quaternion")
    return tuple(item / norm for item in result)


__all__ = ["load_dataset_kinematic_models"]
