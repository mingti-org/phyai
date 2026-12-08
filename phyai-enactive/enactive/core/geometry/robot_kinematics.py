"""Verified robot kinematics shared by data visualization and live clients.

The numeric Cobot Magic transforms come from the pinned official model recorded
in ``enactive/data/trajectory/studio/COBOT_MAGIC_KINEMATICS_NOTICE.txt``.
Keeping the model here lets Trajectory Studio and the real-robot dashboard use
the same geometry without introducing a simulator-to-dataset dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class KinematicLink:
    name: str
    parent: str
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    joint: str | None
    axis: tuple[float, float, float]
    joint_multiplier: float = 1.0
    joint_offset: float = 0.0
    joint_type: str = "revolute"


@dataclass(frozen=True)
class KinematicPoint:
    name: str
    link: str
    offset: tuple[float, float, float]
    label: str
    role: str
    category: str
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    gripper_axis: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class KinematicCamera:
    """Camera optical frame rigidly registered to a robot link."""

    name: str
    aliases: tuple[str, ...]
    link: str
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    label: str
    attachment_role: str = ""


@dataclass(frozen=True)
class KinematicModel:
    name: str
    robot_types: tuple[str, ...]
    joints: tuple[str, ...]
    links: tuple[KinematicLink, ...]
    points: tuple[KinematicPoint, ...]
    cameras: tuple[KinematicCamera, ...] = ()
    action_joints: tuple[str, ...] = ()
    action_source_joints: tuple[str, ...] = ()
    root_link: str = "pelvis"
    root_motion: str = "support_contact"


@dataclass(frozen=True)
class KinematicEndEffector:
    id: str
    label: str
    position: tuple[float, float, float]


@dataclass(frozen=True)
class KinematicArticulationFrame:
    points: tuple[tuple[float, float, float], ...]
    edges: tuple[tuple[int, int], ...]
    labels: tuple[str, ...]
    end_effectors: tuple[KinematicEndEffector, ...]


COBOT_MAGIC_STATE_JOINTS = tuple(
    f"arm.jointStatePosition.puppet{side}.joint{index}"
    for side in ("Left", "Right")
    for index in range(7)
)
COBOT_MAGIC_ACTION_JOINTS = tuple(
    f"arm.jointStatePosition.master{side}.joint{index}"
    for side in ("Left", "Right")
    for index in range(7)
)

_IDENTITY_WXYZ = (1.0, 0.0, 0.0, 0.0)
_COBOT_D435_OPTICAL_POSITION = (0.0444, 0.06662726, 0.03670357)
_COBOT_D435_OPTICAL_WXYZ = (0.0, 0.0, -0.17410814, 0.98472654)


def _rpy_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_euler("xyz", (roll, pitch, yaw)).as_quat()
    return tuple(float(value) for value in xyzw[[3, 0, 1, 2]])


def _link(
    name: str,
    parent: str,
    position: tuple[float, float, float],
    joint: str,
    axis: tuple[float, float, float],
    quaternion_wxyz: tuple[float, float, float, float] = _IDENTITY_WXYZ,
) -> KinematicLink:
    return KinematicLink(name, parent, position, quaternion_wxyz, joint, axis)


def _cobot_magic_arm(side: str) -> tuple[KinematicLink, ...]:
    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported Cobot Magic side: {side}")
    field_side = side.title()
    base_y = 0.3 if side == "left" else -0.3

    def joint(index: int) -> str:
        return f"arm.jointStatePosition.puppet{field_side}.joint{index - 1}"

    return (
        _link(
            f"{side}_arm_link1",
            "cobot_base",
            (0.23875, base_y, 0.898),
            joint(1),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(0.0, 0.0, -1.5708),
        ),
        _link(
            f"{side}_arm_link2",
            f"{side}_arm_link1",
            (0.0, 0.0, 0.0),
            joint(2),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(1.5708, -0.034907, -1.5708),
        ),
        _link(
            f"{side}_arm_link3",
            f"{side}_arm_link2",
            (0.28358, 0.028726, 0.0),
            joint(3),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(0.0, 0.0, 0.06604341),
        ),
        _link(
            f"{side}_arm_link4",
            f"{side}_arm_link3",
            (-0.24221, 0.068514, 0.0),
            joint(4),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(-1.5708, 0.0, 1.3826),
        ),
        _link(
            f"{side}_arm_link5",
            f"{side}_arm_link4",
            (0.0, 0.0, 0.0),
            joint(5),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(1.5708, 0.0, 0.0),
        ),
        _link(
            f"{side}_arm_link6",
            f"{side}_arm_link5",
            (0.0, 0.091, 0.0014165),
            joint(6),
            (0.0, 0.0, 1.0),
            _rpy_wxyz(-1.5708, -1.5708, 0.0),
        ),
    )


COBOT_MAGIC_KINEMATIC_MODEL = KinematicModel(
    name="agilex_cobot_magic_piper",
    robot_types=("cobot_magic",),
    joints=COBOT_MAGIC_STATE_JOINTS,
    links=(*_cobot_magic_arm("left"), *_cobot_magic_arm("right")),
    points=(
        KinematicPoint(
            "base",
            "cobot_base",
            (0.0, 0.0, 0.0),
            "固定基座状态 · FK",
            "base",
            "center",
        ),
        KinematicPoint(
            "left_wrist",
            "left_arm_link6",
            (0.0, 0.0, 0.13503),
            "左手末端状态 · FK",
            "left_eef",
            "left_eef",
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
        ),
        KinematicPoint(
            "right_wrist",
            "right_arm_link6",
            (0.0, 0.0, 0.13503),
            "右手末端状态 · FK",
            "right_eef",
            "right_eef",
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
        ),
    ),
    cameras=tuple(
        KinematicCamera(
            name=f"{side}_eye_in_hand",
            aliases=(side, f"{side}_camera", f"camera_{side}"),
            link=f"{side}_arm_link6",
            position=_COBOT_D435_OPTICAL_POSITION,
            quaternion_wxyz=_COBOT_D435_OPTICAL_WXYZ,
            label="左手眼相机" if side == "left" else "右手眼相机",
            attachment_role=f"{side}_eef",
        )
        for side in ("left", "right")
    ),
    action_joints=COBOT_MAGIC_STATE_JOINTS,
    action_source_joints=COBOT_MAGIC_ACTION_JOINTS,
    root_link="cobot_base",
    root_motion="fixed",
)


def forward_kinematics(
    model: KinematicModel,
    joint_values: np.ndarray,
) -> dict[str, tuple[np.ndarray, Rotation]]:
    values = np.asarray(joint_values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(model.joints):
        raise ValueError(
            f"{model.name} joint values must have shape [N, {len(model.joints)}], got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{model.name} joint values must be finite")

    frame_count = int(values.shape[0])
    identity = Rotation.from_quat(np.tile([0.0, 0.0, 0.0, 1.0], (frame_count, 1)))
    poses: dict[str, tuple[np.ndarray, Rotation]] = {
        model.root_link: (np.zeros((frame_count, 3), dtype=np.float64), identity)
    }
    joint_indices = {joint: index for index, joint in enumerate(model.joints)}
    for link in model.links:
        parent_position, parent_rotation = poses[link.parent]
        fixed_xyzw = np.asarray(link.quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
        fixed_rotation = Rotation.from_quat(np.tile(fixed_xyzw, (frame_count, 1)))
        fixed_world_rotation = parent_rotation * fixed_rotation
        position = parent_position + parent_rotation.apply(np.asarray(link.position))
        if link.joint is None or link.joint_type == "fixed":
            motion = np.zeros(frame_count, dtype=np.float64)
        else:
            motion = (
                values[:, joint_indices[link.joint]] * link.joint_multiplier
                + link.joint_offset
            )
        if link.joint_type == "prismatic":
            position = position + fixed_world_rotation.apply(
                motion[:, None] * np.asarray(link.axis)
            )
            joint_rotation = identity
        elif link.joint_type in {"fixed", "revolute", "continuous"}:
            joint_rotation = Rotation.from_rotvec(motion[:, None] * np.asarray(link.axis))
        else:
            raise ValueError(f"Unsupported joint type {link.joint_type!r} in {model.name}")
        poses[link.name] = (position, parent_rotation * fixed_rotation * joint_rotation)
    return poses




def load_urdf_kinematic_model(urdf_path, *, root_link: str, end_effector_links: dict[str, str]):
    """Load only declared end-effector chains; reuse the shared FK/IK math.

    Returns the model and URDF limits keyed by moving-joint name. The environment
    chooses the asset and link identities explicitly; no machine-local paths.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    by_child = {item.find("child").get("link"): item for item in root.findall("joint")}
    chain = {}
    for end_link in end_effector_links.values():
        reverse = []
        current = end_link
        seen = set()
        while current != root_link:
            if current in seen or current not in by_child:
                raise ValueError(f"URDF has no acyclic chain from {root_link!r} to {end_link!r}")
            seen.add(current)
            item = by_child[current]
            reverse.append(item)
            current = item.find("parent").get("link")
        for item in reversed(reverse):
            chain[item.get("name")] = item
    links, joints, limits = [], [], {}
    for name, item in chain.items():
        kind = item.get("type")
        if kind not in {"fixed", "revolute", "continuous", "prismatic"} or item.find("mimic") is not None:
            raise ValueError(f"Unsupported URDF joint {name!r}: {kind}")
        origin = item.find("origin")
        def vector(element, field, default, joint_name=name):
            values = np.fromstring(element.get(field, default) if element is not None else default, sep=" ")
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"URDF {joint_name}.{field} must contain three finite values")
            return values
        position = vector(origin, "xyz", "0 0 0")
        rpy = vector(origin, "rpy", "0 0 0")
        axis = vector(item.find("axis"), "xyz", "1 0 0")
        norm = np.linalg.norm(axis)
        if norm <= 0:
            raise ValueError(f"URDF {name} has zero axis")
        if kind != "fixed":
            joints.append(name)
            limit = item.find("limit")
            lower = float(limit.get("lower", "-inf")) if limit is not None else -np.inf
            upper = float(limit.get("upper", "inf")) if limit is not None else np.inf
            limits[name] = (lower, upper)
        links.append(KinematicLink(
            name=item.find("child").get("link"), parent=item.find("parent").get("link"),
            position=tuple(position), quaternion_wxyz=_rpy_wxyz(*rpy),
            joint=name if kind != "fixed" else None, axis=tuple(axis / norm), joint_type=kind,
        ))
    points = tuple(KinematicPoint(role, link, (0., 0., 0.), role, role, role)
                   for role, link in end_effector_links.items())
    return KinematicModel(name=root.get("name", "urdf_robot"), robot_types=(), joints=tuple(joints),
                          links=tuple(links), points=points, root_link=root_link, root_motion="fixed"), limits


@dataclass(frozen=True)
class EndEffectorPose:
    """A model point and its link orientation in the model root frame."""

    position_xyz: np.ndarray
    rotation: Rotation


def end_effector_pose(
    model: KinematicModel,
    joint_values: np.ndarray,
    *,
    role: str,
) -> EndEffectorPose:
    points = [point for point in model.points if point.role == role]
    if len(points) != 1:
        raise ValueError(f"{model.name} requires one end effector with role {role!r}")
    values = np.asarray(joint_values, dtype=np.float64)
    if values.shape != (len(model.joints),):
        raise ValueError(f"{model.name} requires {len(model.joints)} joint positions")
    point = points[0]
    position, rotation = forward_kinematics(model, values[None, :])[point.link]
    return EndEffectorPose(
        position_xyz=position[0] + rotation[0].apply(point.offset),
        rotation=rotation[0],
    )


@dataclass(frozen=True)
class InverseKinematicsResult:
    """A failed solve never returns an executable joint target."""

    success: bool
    joint_positions: np.ndarray | None
    position_error_m: float
    orientation_error_rad: float
    evaluations: int
    failure_reason: str | None = None


def solve_end_effector_ik(
    model: KinematicModel,
    joint_values: np.ndarray,
    target_position: np.ndarray,
    target_rotation: Rotation | None = None,
    *,
    role: str,
    active_joints: tuple[str, ...],
    joint_min: np.ndarray,
    joint_max: np.ndarray,
    position_tolerance_m: float = 1e-4,
    orientation_tolerance_rad: float = 1e-4,
    max_evaluations: int = 200,
) -> InverseKinematicsResult:
    """Bounded IK against the same calibrated model used for FK and cameras.

    Only ``active_joints`` can move. Bounds come from the execution owner's
    safety configuration. An omitted orientation preserves current orientation;
    a successful target still needs that owner's motion/rate authorization.
    """
    from scipy.optimize import least_squares

    values = np.asarray(joint_values, dtype=np.float64).copy()
    initial_pose = end_effector_pose(model, values, role=role)
    if not active_joints or len(set(active_joints)) != len(active_joints):
        raise ValueError("active_joints must be non-empty and unique")
    indices = np.asarray([model.joints.index(name) for name in active_joints], dtype=np.int64)
    seed = values[indices]
    lower = np.asarray(joint_min, dtype=np.float64)
    upper = np.asarray(joint_max, dtype=np.float64)
    if (lower.shape != seed.shape or upper.shape != seed.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower >= upper)):
        raise ValueError("IK bounds must be finite ordered vectors for active_joints")
    if np.any(seed < lower) or np.any(seed > upper):
        raise ValueError("initial joints are outside execution bounds")
    target = np.asarray(target_position, dtype=np.float64)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target_position must contain three finite metres")
    rotation = initial_pose.rotation if target_rotation is None else target_rotation
    if not isinstance(rotation, Rotation) or rotation.as_quat().shape != (4,):
        raise ValueError("target_rotation must be a single Rotation")
    if not np.isfinite(rotation.as_quat()).all():
        raise ValueError("target_rotation must be finite")
    tolerances = np.asarray([position_tolerance_m, orientation_tolerance_rad], dtype=np.float64)
    if not np.isfinite(tolerances).all() or np.any(tolerances <= 0):
        raise ValueError("IK tolerances must be positive and finite")
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError("max_evaluations must be a positive integer")

    def residual(active_values: np.ndarray) -> np.ndarray:
        values[indices] = active_values
        pose = end_effector_pose(model, values, role=role)
        return np.concatenate((pose.position_xyz - target, (rotation * pose.rotation.inv()).as_rotvec()))

    result = least_squares(
        residual, seed, bounds=(lower, upper), max_nfev=max_evaluations,
        xtol=1e-12, ftol=1e-12, gtol=1e-12,
    )
    error = residual(result.x)
    position_error = float(np.linalg.norm(error[:3]))
    orientation_error = float(np.linalg.norm(error[3:]))
    success = bool(position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad)
    return InverseKinematicsResult(
        success=success,
        joint_positions=values.copy() if success else None,
        position_error_m=position_error,
        orientation_error_rad=orientation_error,
        evaluations=int(result.nfev),
        failure_reason=None if success else ("max_evaluations" if result.status == 0 else "unreachable_target"),
    )


def articulation_frame(
    model: KinematicModel,
    joint_values: np.ndarray,
    *,
    end_effector_roles: tuple[str, ...] = ("left_eef", "right_eef", "eef"),
) -> KinematicArticulationFrame:
    values = np.asarray(joint_values, dtype=np.float64).reshape(-1)
    if values.shape != (len(model.joints),):
        raise ValueError(
            f"{model.name} articulation requires {len(model.joints)} joints, got {values.shape}"
        )
    poses = forward_kinematics(model, values[None, :])
    nodes: list[tuple[str, str, tuple[float, float, float], str]] = [
        (model.root_link, model.root_link, (0.0, 0.0, 0.0), model.root_link)
    ]
    edges: list[tuple[int, int]] = []
    link_indices = {model.root_link: 0}
    for link in model.links:
        node_index = len(nodes)
        nodes.append((link.name, link.name, (0.0, 0.0, 0.0), link.name))
        edges.append((link_indices[link.parent], node_index))
        link_indices[link.name] = node_index
    for point in model.points:
        if point.link == model.root_link and np.allclose(point.offset, 0.0):
            continue
        node_index = len(nodes)
        nodes.append((point.name, point.link, point.offset, point.label))
        edges.append((link_indices[point.link], node_index))

    points: list[tuple[float, float, float]] = []
    for _, link, offset, _ in nodes:
        position, rotation = poses[link]
        value = position[0] + rotation[0].apply(np.asarray(offset, dtype=np.float64))
        points.append(tuple(float(item) for item in value))

    end_effectors: list[KinematicEndEffector] = []
    for point in model.points:
        if point.role not in end_effector_roles:
            continue
        position, rotation = poses[point.link]
        value = position[0] + rotation[0].apply(np.asarray(point.offset, dtype=np.float64))
        end_effectors.append(
            KinematicEndEffector(
                id=point.role,
                label=point.label,
                position=tuple(float(item) for item in value),
            )
        )
    return KinematicArticulationFrame(
        points=tuple(points),
        edges=tuple(edges),
        labels=tuple(node[3] for node in nodes),
        end_effectors=tuple(end_effectors),
    )


def cobot_magic_articulation_frame(joint_values: np.ndarray) -> KinematicArticulationFrame:
    return articulation_frame(COBOT_MAGIC_KINEMATIC_MODEL, joint_values)


__all__ = [
    "COBOT_MAGIC_ACTION_JOINTS",
    "COBOT_MAGIC_KINEMATIC_MODEL",
    "COBOT_MAGIC_STATE_JOINTS",
    "KinematicArticulationFrame",
    "KinematicCamera",
    "KinematicEndEffector",
    "KinematicLink",
    "KinematicModel",
    "KinematicPoint",
    "articulation_frame",
    "cobot_magic_articulation_frame",
    "forward_kinematics",
    "EndEffectorPose",
    "InverseKinematicsResult",
    "end_effector_pose",
    "solve_end_effector_ik",
]
