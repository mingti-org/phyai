"""Checkpoint-owned action-space dispatch for open-loop evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.schema import VLA_METADATA_FILENAME
from enactive.core.checkpoint.policy_contract import (
    ONLINE_POLICY_CONTRACT_MANIPULATION,
    ONLINE_POLICY_CONTRACT_NAVIGATION,
    normalize_online_policy_contract,
)
from enactive.core.common.joint_action import (
    JointVectorIdentity,
    joint_position_action_contract_from_metadata,
    joint_vector_identity,
    resolve_joint_action_coordinates,
    validate_joint_delta_mask,
)
from enactive.core.common.action_representation import (
    ABSOLUTE_TARGET,
    STEP_DELTA,
    normalize_action_representation,
    normalize_navigation_action_representation,
)
from enactive.core.checkpoint.loading import find_checkpoint_manifest


NAVIGATION_POSE = "navigation_pose"
JOINT_POSITION = "joint_position"


@dataclass(frozen=True)
class OpenLoopActionSpace:
    """Physical action semantics used by metrics, plots, and decoding."""

    kind: str
    action_dim: int
    representation: str
    dimension_names: tuple[str, ...]
    delta_mask: tuple[bool, ...] = ()
    reference_frame: str = "robot"
    robot_type: str | None = None
    state_identity: JointVectorIdentity | None = None
    action_identity: JointVectorIdentity | None = None
    source_to_robot: tuple[tuple[float, ...], tuple[float, ...]] | None = None

    @property
    def is_joint_position(self) -> bool:
        return self.kind == JOINT_POSITION

    @property
    def online_policy_contract(self) -> str:
        return (
            ONLINE_POLICY_CONTRACT_MANIPULATION
            if self.is_joint_position
            else ONLINE_POLICY_CONTRACT_NAVIGATION
        )

    @property
    def trajectory_representation(self) -> str:
        return self.representation

    @property
    def is_absolute_target(self) -> bool:
        return self.representation == ABSOLUTE_TARGET


def _read_metadata(path: str | Path) -> dict[str, Any]:
    metadata_path = Path(path).expanduser()
    if metadata_path.is_dir():
        metadata_path = metadata_path / VLA_METADATA_FILENAME
    if not metadata_path.is_file():
        return {}
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Open-loop metadata must be a JSON object: {metadata_path}")
    return payload


def _joint_position_contract(payload: dict[str, Any]) -> OpenLoopActionSpace | None:
    contract = joint_position_action_contract_from_metadata(payload)
    if contract is None:
        return None
    root = payload["joint_position"]
    modalities = root["modalities"]
    action = modalities["action"]["joint_position"]
    if action.get("continuous", True) is not True:
        raise ValueError("Joint-position evaluation requires continuous actions")
    state_identity = None
    if "state" in modalities:
        state = modalities["state"].get("joint_position") if isinstance(modalities["state"], dict) else None
        if not isinstance(state, dict) or state.get("shape") != [contract.action_dim]:
            raise ValueError("Joint-position state metadata must describe the physical proprioception vector")
        if (state.get("reference_frame", "robot") != "robot" or state.get("absolute", True) is not True
                or state.get("continuous", True) is not True or state.get("representation", ABSOLUTE_TARGET) != ABSOLUTE_TARGET
                or ("delta_mask" in state and any(validate_joint_delta_mask(state["delta_mask"], action_dim=contract.action_dim)))):
            raise ValueError("Joint-position state metadata must describe absolute robot-frame proprioception")
        state_identity = joint_vector_identity(state, contract.action_dim)
    coordinates = None
    source_to_robot = None
    if "action_coordinates" in root:
        coordinates = resolve_joint_action_coordinates(root["action_coordinates"], contract)
        source_to_robot = tuple(coordinates["source_to_robot_scale"]), tuple(coordinates["source_to_robot_offset"])
    robot = root.get("robot_type")
    if robot is not None and not isinstance(robot, str):
        raise ValueError("Joint-position robot_type must be a string")
    return OpenLoopActionSpace(
        kind="joint_position",
        action_dim=contract.action_dim,
        representation=contract.representation,
        dimension_names=contract.dimension_names,
        delta_mask=contract.delta_mask,
        reference_frame=contract.reference_frame,
        robot_type=robot.strip() if robot and robot.strip().lower() not in {"", "unknown"} else None,
        state_identity=state_identity,
        action_identity=joint_vector_identity(action, contract.action_dim, coordinates=coordinates),
        source_to_robot=source_to_robot,
    )


def resolve_open_loop_action_space(
    metadata_path: str | Path,
    *,
    fallback_action_dim: int,
    online_policy_contract: str | None = None,
    trajectory_representation: str | None = None,
) -> OpenLoopActionSpace:
    """Resolve task/action semantics without model or dataset-name branches."""

    payload = _read_metadata(metadata_path)
    joint = _joint_position_contract(payload)
    declared_contract = (
        normalize_online_policy_contract(online_policy_contract)
        if online_policy_contract is not None
        else None
    )
    inferred_contract = (
        ONLINE_POLICY_CONTRACT_MANIPULATION
        if joint is not None
        else ONLINE_POLICY_CONTRACT_NAVIGATION
    )
    if declared_contract is not None and declared_contract != inferred_contract:
        detail = (
            "structured joint_position action metadata is present"
            if joint is not None
            else "structured joint_position action metadata is missing"
        )
        raise ValueError(
            "Checkpoint task/action contracts disagree: "
            f"online_policy_contract={declared_contract!r}, but {detail}."
        )
    declared_representation = None
    if trajectory_representation is not None:
        declared_representation = normalize_action_representation(trajectory_representation)
    if joint is not None:
        if (
            declared_representation is not None
            and declared_representation != joint.representation
        ):
            raise ValueError(
                "Checkpoint trajectory representations disagree: "
                f"runtime={declared_representation!r}, "
                f"joint_position metadata={joint.representation!r}."
            )
        return joint
    action_dim = int(fallback_action_dim)
    representation = normalize_navigation_action_representation(declared_representation or STEP_DELTA)
    return OpenLoopActionSpace(
        kind=NAVIGATION_POSE,
        action_dim=action_dim,
        representation=representation,
        dimension_names=tuple(f"d{index}" for index in range(action_dim)),
        delta_mask=(),
    )


def resolve_checkpoint_open_loop_action_space(
    checkpoint_path: str | Path,
    metadata_path: str | Path,
    *,
    fallback_action_dim: int,
) -> OpenLoopActionSpace:
    """Resolve one checkpoint-owned task/action contract for all eval modes."""

    online_policy_contract = None
    trajectory_representation = None
    manifest_path = find_checkpoint_manifest(checkpoint_path)
    if manifest_path is not None:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        runtime = payload.get("runtime")
        if not isinstance(runtime, dict):
            raise ValueError(f"Checkpoint manifest runtime must be an object: {manifest_path}")
        online_policy_contract = runtime.get("online_policy_contract")
        trajectory_representation = runtime.get("trajectory_representation")
    return resolve_open_loop_action_space(
        metadata_path,
        fallback_action_dim=fallback_action_dim,
        online_policy_contract=online_policy_contract,
        trajectory_representation=trajectory_representation,
    )


def _admit_joint_vector(name: str, checkpoint: JointVectorIdentity | None, data: JointVectorIdentity | None) -> None:
    if data is None or not all(data.names):
        raise ValueError(f"Evaluation data requires named {name} axes")
    if checkpoint is None:
        return
    for field in ("names", "units"):
        for index, (expected, actual) in enumerate(zip(getattr(checkpoint, field), getattr(data, field), strict=True)):
            if expected is not None and expected != actual:
                raise ValueError(f"Evaluation data {name} axis {index} {field} differs: checkpoint={expected!r}, data={actual!r}")
    for field in ("gripper_convention", "gripper_unit"):
        expected, actual = getattr(checkpoint, field), getattr(data, field)
        if field == "gripper_unit" and actual is None:
            gripper_units = {unit for axis, unit in zip(data.names, data.units, strict=True) if "gripper" in axis.lower()}
            if gripper_units == {expected}:
                continue
        if expected is not None and expected != actual:
            raise ValueError(f"Evaluation data {name} {field} differs: checkpoint={expected!r}, data={actual!r}")


def enrich_open_loop_action_space(
    action_space: OpenLoopActionSpace,
    checkpoint_metadata: dict[str, Any] | None,
) -> OpenLoopActionSpace:
    """Use data-build metadata to add labels absent from an older checkpoint."""

    if not action_space.is_joint_position:
        return action_space
    enriched = _joint_position_contract(checkpoint_metadata) if isinstance(checkpoint_metadata, dict) else None
    if enriched is None:
        raise ValueError("Physical evaluation data requires structured joint_position metadata")
    if (
        enriched.action_dim != action_space.action_dim
        or enriched.representation != action_space.representation
        or enriched.delta_mask != action_space.delta_mask
    ):
        raise ValueError(
            "Evaluation data action contract differs from checkpoint metadata: "
            f"checkpoint=({action_space.action_dim}, representation={action_space.representation}, "
            f"delta_mask={action_space.delta_mask}), "
            f"data=({enriched.action_dim}, representation={enriched.representation}, "
            f"delta_mask={enriched.delta_mask})"
        )
    if action_space.reference_frame != enriched.reference_frame:
        raise ValueError(f"Evaluation data reference_frame differs: checkpoint={action_space.reference_frame!r}, data={enriched.reference_frame!r}")
    if action_space.robot_type is not None and action_space.robot_type != enriched.robot_type:
        raise ValueError(f"Evaluation data robot_type differs: checkpoint={action_space.robot_type!r}, data={enriched.robot_type!r}")
    if (action_space.reference_frame == "master" and action_space.source_to_robot is not None
            and action_space.source_to_robot != enriched.source_to_robot):
        raise ValueError("Evaluation data source-to-robot calibration differs from the checkpoint")
    checkpoint_action = action_space.action_identity
    if checkpoint_action is None and action_space.dimension_names:
        checkpoint_action = joint_vector_identity({"dimension_names": action_space.dimension_names}, action_space.action_dim)
    _admit_joint_vector("action", checkpoint_action, enriched.action_identity)
    _admit_joint_vector("state", action_space.state_identity, enriched.state_identity)
    return replace(action_space, dimension_names=enriched.dimension_names, robot_type=enriched.robot_type,
                   action_identity=enriched.action_identity, state_identity=enriched.state_identity)


__all__ = [
    "JOINT_POSITION",
    "NAVIGATION_POSE",
    "OpenLoopActionSpace",
    "enrich_open_loop_action_space",
    "resolve_checkpoint_open_loop_action_space",
    "resolve_open_loop_action_space",
]
