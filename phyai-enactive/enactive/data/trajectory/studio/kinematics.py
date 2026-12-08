"""Verified forward-kinematics profiles for Studio robot configurations.

The G1/Dex3 and Revo2 transforms below are derived from their manufacturers'
official models. Pinned revisions and license notices live beside this module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from enactive.core.geometry.robot_kinematics import (
    COBOT_MAGIC_KINEMATIC_MODEL,
    KinematicLink,
    KinematicModel,
    KinematicPoint,
    forward_kinematics,
)

from enactive.data.common.lerobot_metadata import feature_axis_labels


@dataclass(frozen=True)
class KinematicNode:
    name: str
    link: str
    offset: tuple[float, float, float]
    label: str


@dataclass(frozen=True)
class AnchoredKinematicModel:
    model: KinematicModel
    anchor_prefix: str
    articulation_nodes: tuple[KinematicNode, ...]
    articulation_edges: tuple[tuple[int, int], ...]
    joint_labels: tuple[str, ...] = ()
    anchor_node: KinematicNode | None = None
    source_types: tuple[str, ...] = ("state", "action")


@dataclass(frozen=True)
class DerivedTrajectory:
    id: str
    key: str
    label: str
    role: str
    source_type: str
    category: str
    comparison_group: str
    positions: np.ndarray
    directions: np.ndarray
    gripper_axes: np.ndarray | None
    source_shape: tuple[int, ...]
    orientation_format: str
    line_style: str


@dataclass(frozen=True)
class DerivedArticulation:
    anchor_roles: tuple[str, ...]
    source_type: str
    points: np.ndarray
    edges: tuple[tuple[int, int], ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class DerivedCamera:
    name: str
    aliases: tuple[str, ...]
    label: str
    positions: np.ndarray
    forward_vectors: np.ndarray
    up_vectors: np.ndarray
    frame_indices: np.ndarray
    attachment_role: str


@dataclass(frozen=True)
class DerivedKinematicScene:
    trajectories: tuple[DerivedTrajectory, ...]
    articulations: tuple[DerivedArticulation, ...]
    cameras: tuple[DerivedCamera, ...]


_IDENTITY_WXYZ = (1.0, 0.0, 0.0, 0.0)


def _link(
    name: str,
    parent: str,
    position: tuple[float, float, float],
    joint: str,
    axis: tuple[float, float, float],
    quaternion_wxyz: tuple[float, float, float, float] = _IDENTITY_WXYZ,
    *,
    joint_multiplier: float = 1.0,
    joint_offset: float = 0.0,
) -> KinematicLink:
    return KinematicLink(
        name,
        parent,
        position,
        quaternion_wxyz,
        joint,
        axis,
        joint_multiplier,
        joint_offset,
    )


def _rpy_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_euler("xyz", (roll, pitch, yaw)).as_quat()
    return tuple(float(value) for value in xyzw[[3, 0, 1, 2]])


_G1_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

_G1_ARM_JOINTS = tuple(joint for joint in _G1_JOINTS if joint.startswith(("left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")))

_G1_29_DOF = KinematicModel(
    name="unitree_g1_29dof",
    robot_types=("unitree_g1", "unitree_g1_29dof"),
    joints=_G1_JOINTS,
    links=(
        _link("left_hip_pitch_link", "pelvis", (0.0, 0.064452, -0.1027), "left_hip_pitch_joint", (0.0, 1.0, 0.0)),
        _link("left_hip_roll_link", "left_hip_pitch_link", (0.0, 0.052, -0.030465), "left_hip_roll_joint", (1.0, 0.0, 0.0), (0.996179, 0.0, -0.0873386, 0.0)),
        _link("left_hip_yaw_link", "left_hip_roll_link", (0.025001, 0.0, -0.12412), "left_hip_yaw_joint", (0.0, 0.0, 1.0)),
        _link("left_knee_link", "left_hip_yaw_link", (-0.078273, 0.0021489, -0.17734), "left_knee_joint", (0.0, 1.0, 0.0), (0.996179, 0.0, 0.0873386, 0.0)),
        _link("left_ankle_pitch_link", "left_knee_link", (0.0, -9.4445e-05, -0.30001), "left_ankle_pitch_joint", (0.0, 1.0, 0.0)),
        _link("left_ankle_roll_link", "left_ankle_pitch_link", (0.0, 0.0, -0.017558), "left_ankle_roll_joint", (1.0, 0.0, 0.0)),
        _link("right_hip_pitch_link", "pelvis", (0.0, -0.064452, -0.1027), "right_hip_pitch_joint", (0.0, 1.0, 0.0)),
        _link("right_hip_roll_link", "right_hip_pitch_link", (0.0, -0.052, -0.030465), "right_hip_roll_joint", (1.0, 0.0, 0.0), (0.996179, 0.0, -0.0873386, 0.0)),
        _link("right_hip_yaw_link", "right_hip_roll_link", (0.025001, 0.0, -0.12412), "right_hip_yaw_joint", (0.0, 0.0, 1.0)),
        _link("right_knee_link", "right_hip_yaw_link", (-0.078273, -0.0021489, -0.17734), "right_knee_joint", (0.0, 1.0, 0.0), (0.996179, 0.0, 0.0873386, 0.0)),
        _link("right_ankle_pitch_link", "right_knee_link", (0.0, 9.4445e-05, -0.30001), "right_ankle_pitch_joint", (0.0, 1.0, 0.0)),
        _link("right_ankle_roll_link", "right_ankle_pitch_link", (0.0, 0.0, -0.017558), "right_ankle_roll_joint", (1.0, 0.0, 0.0)),
        _link("waist_yaw_link", "pelvis", (0.0, 0.0, 0.0), "waist_yaw_joint", (0.0, 0.0, 1.0)),
        _link("waist_roll_link", "waist_yaw_link", (-0.0039635, 0.0, 0.035), "waist_roll_joint", (1.0, 0.0, 0.0)),
        _link("torso_link", "waist_roll_link", (0.0, 0.0, 0.019), "waist_pitch_joint", (0.0, 1.0, 0.0)),
        _link("left_shoulder_pitch_link", "torso_link", (0.0039563, 0.10022, 0.23778), "left_shoulder_pitch_joint", (0.0, 1.0, 0.0), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05)),
        _link("left_shoulder_roll_link", "left_shoulder_pitch_link", (0.0, 0.038, -0.013831), "left_shoulder_roll_joint", (1.0, 0.0, 0.0), (0.990268, -0.139172, 0.0, 0.0)),
        _link("left_shoulder_yaw_link", "left_shoulder_roll_link", (0.0, 0.00624, -0.1032), "left_shoulder_yaw_joint", (0.0, 0.0, 1.0)),
        _link("left_elbow_link", "left_shoulder_yaw_link", (0.015783, 0.0, -0.080518), "left_elbow_joint", (0.0, 1.0, 0.0)),
        _link("left_wrist_roll_link", "left_elbow_link", (0.1, 0.00188791, -0.01), "left_wrist_roll_joint", (1.0, 0.0, 0.0)),
        _link("left_wrist_pitch_link", "left_wrist_roll_link", (0.038, 0.0, 0.0), "left_wrist_pitch_joint", (0.0, 1.0, 0.0)),
        _link("left_wrist_yaw_link", "left_wrist_pitch_link", (0.046, 0.0, 0.0), "left_wrist_yaw_joint", (0.0, 0.0, 1.0)),
        _link("right_shoulder_pitch_link", "torso_link", (0.0039563, -0.10021, 0.23778), "right_shoulder_pitch_joint", (0.0, 1.0, 0.0), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05)),
        _link("right_shoulder_roll_link", "right_shoulder_pitch_link", (0.0, -0.038, -0.013831), "right_shoulder_roll_joint", (1.0, 0.0, 0.0), (0.990268, 0.139172, 0.0, 0.0)),
        _link("right_shoulder_yaw_link", "right_shoulder_roll_link", (0.0, -0.00624, -0.1032), "right_shoulder_yaw_joint", (0.0, 0.0, 1.0)),
        _link("right_elbow_link", "right_shoulder_yaw_link", (0.015783, 0.0, -0.080518), "right_elbow_joint", (0.0, 1.0, 0.0)),
        _link("right_wrist_roll_link", "right_elbow_link", (0.1, -0.00188791, -0.01), "right_wrist_roll_joint", (1.0, 0.0, 0.0)),
        _link("right_wrist_pitch_link", "right_wrist_roll_link", (0.038, 0.0, 0.0), "right_wrist_pitch_joint", (0.0, 1.0, 0.0)),
        _link("right_wrist_yaw_link", "right_wrist_pitch_link", (0.046, 0.0, 0.0), "right_wrist_yaw_joint", (0.0, 0.0, 1.0)),
    ),
    points=(
        KinematicPoint("pelvis", "pelvis", (0.0, 0.0, 0.0), "骨盆中心状态 · FK", "pelvis", "center"),
        KinematicPoint("left_wrist", "left_wrist_yaw_link", (0.0415, 0.003, 0.0), "左手末端状态 · FK", "left_eef", "left_eef"),
        KinematicPoint("right_wrist", "right_wrist_yaw_link", (0.0415, -0.003, 0.0), "右手末端状态 · FK", "right_eef", "right_eef"),
        KinematicPoint("left_foot", "left_ankle_roll_link", (0.035, 0.0, -0.03), "左足中心状态 · FK", "left_foot", "left_foot"),
        KinematicPoint("right_foot", "right_ankle_roll_link", (0.035, 0.0, -0.03), "右足中心状态 · FK", "right_foot", "right_foot"),
    ),
    action_joints=_G1_ARM_JOINTS,
)


KINEMATIC_MODEL_REGISTRY: tuple[KinematicModel, ...] = (
    _G1_29_DOF,
    COBOT_MAGIC_KINEMATIC_MODEL,
)


def _g1_anchored_arm(side: str) -> AnchoredKinematicModel:
    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported G1 arm side: {side}")
    hand = "左" if side == "left" else "右"
    arm_links = tuple(
        link
        for link in _G1_29_DOF.links
        if link.name.startswith(
            (
                f"{side}_shoulder_",
                f"{side}_elbow_",
                f"{side}_wrist_",
            )
        )
    )
    joints = tuple(f"{side}_arm_joint_{index}_rad" for index in range(1, 8))
    links = tuple(
        replace(link, joint=joint)
        for link, joint in zip(arm_links, joints, strict=True)
    )
    wrist_point = next(
        point for point in _G1_29_DOF.points if point.name == f"{side}_wrist"
    )
    nodes = (
        KinematicNode("torso", "torso_link", (0.0, 0.0, 0.0), "躯干"),
        *tuple(
            KinematicNode(link.name, link.name, (0.0, 0.0, 0.0), label)
            for link, label in zip(
                links,
                (
                    f"{hand}肩俯仰",
                    f"{hand}肩横滚",
                    f"{hand}肩偏航",
                    f"{hand}肘",
                    f"{hand}腕横滚",
                    f"{hand}腕俯仰",
                    f"{hand}腕偏航",
                ),
                strict=True,
            )
        ),
        KinematicNode(
            f"{side}_eef",
            wrist_point.link,
            wrist_point.offset,
            f"{hand}手末端",
        ),
    )
    return AnchoredKinematicModel(
        model=KinematicModel(
            name=f"unitree_g1_arm_{side}",
            robot_types=("Unitree_G1edu-u3",),
            joints=joints,
            links=links,
            points=(),
            action_joints=joints,
            root_link="torso_link",
        ),
        anchor_prefix=f"{side}_eef",
        articulation_nodes=nodes,
        articulation_edges=tuple((index, index + 1) for index in range(len(nodes) - 1)),
        anchor_node=nodes[-1],
        source_types=("state",),
    )


def _dex3_hand(side: str) -> AnchoredKinematicModel:
    """Build one official Dex3-1 chain with its hardware recording order."""

    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported Dex3 side: {side}")
    lateral = 1.0 if side == "left" else -1.0
    hand = "左" if side == "left" else "右"
    root = f"{side}_hand_palm_link"
    joint = lambda index: f"{side}_hand_joint_{index}"  # noqa: E731
    finger_joint_indices = (
        {"thumb": (1, 2, 3), "middle": (4, 5), "index": (6, 7)}
        if side == "left"
        else {"thumb": (1, 2, 3), "index": (4, 5), "middle": (6, 7)}
    )
    links = (
        _link(f"{side}_hand_thumb_0_link", root, (0.0255, 0.0, 0.0), joint(1), (0.0, 1.0, 0.0)),
        _link(
            f"{side}_hand_thumb_1_link",
            f"{side}_hand_thumb_0_link",
            (-0.0025, -lateral * 0.0193, 0.0),
            joint(2),
            (0.0, 0.0, 1.0),
        ),
        _link(
            f"{side}_hand_thumb_2_link",
            f"{side}_hand_thumb_1_link",
            (0.0, -lateral * 0.0458, 0.0),
            joint(3),
            (0.0, 0.0, 1.0),
        ),
        _link(
            f"{side}_hand_middle_0_link",
            root,
            (0.0777, lateral * 0.0016, -0.0285),
            joint(finger_joint_indices["middle"][0]),
            (0.0, 0.0, 1.0),
        ),
        _link(
            f"{side}_hand_middle_1_link",
            f"{side}_hand_middle_0_link",
            (0.0458, 0.0, 0.0),
            joint(finger_joint_indices["middle"][1]),
            (0.0, 0.0, 1.0),
        ),
        _link(
            f"{side}_hand_index_0_link",
            root,
            (0.0777, lateral * 0.0016, 0.0285),
            joint(finger_joint_indices["index"][0]),
            (0.0, 0.0, 1.0),
        ),
        _link(
            f"{side}_hand_index_1_link",
            f"{side}_hand_index_0_link",
            (0.0458, 0.0, 0.0),
            joint(finger_joint_indices["index"][1]),
            (0.0, 0.0, 1.0),
        ),
    )
    tips = (
        KinematicNode(
            f"{side}_thumb_tip",
            f"{side}_hand_thumb_2_link",
            (0.0, -lateral * 0.051962, 0.0),
            f"{hand}拇指指尖",
        ),
        KinematicNode(
            f"{side}_index_tip",
            f"{side}_hand_index_1_link",
            (0.051962, 0.0, 0.0),
            f"{hand}食指指尖",
        ),
        KinematicNode(
            f"{side}_middle_tip",
            f"{side}_hand_middle_1_link",
            (0.051962, 0.0, 0.0),
            f"{hand}中指指尖",
        ),
    )

    def node(name: str, label: str, *, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> KinematicNode:
        return KinematicNode(name=name, link=name, offset=offset, label=label)

    nodes = (
        node(root, f"{hand}掌心"),
        node(f"{side}_hand_thumb_0_link", f"{hand}拇指关节 1"),
        node(f"{side}_hand_thumb_1_link", f"{hand}拇指关节 2"),
        node(f"{side}_hand_thumb_2_link", f"{hand}拇指关节 3"),
        tips[0],
        node(f"{side}_hand_index_0_link", f"{hand}食指关节 1"),
        node(f"{side}_hand_index_1_link", f"{hand}食指关节 2"),
        tips[1],
        node(f"{side}_hand_middle_0_link", f"{hand}中指关节 1"),
        node(f"{side}_hand_middle_1_link", f"{hand}中指关节 2"),
        tips[2],
    )
    return AnchoredKinematicModel(
        model=KinematicModel(
            name=f"unitree_dex3_1_{side}",
            robot_types=("unitree_g1edu_u3",),
            joints=tuple(joint(index) for index in range(1, 8)),
            links=links,
            points=(),
            action_joints=tuple(joint(index) for index in range(1, 8)),
            root_link=root,
        ),
        anchor_prefix=f"{side}_eef",
        articulation_nodes=nodes,
        articulation_edges=(
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7),
            (0, 8), (8, 9), (9, 10),
        ),
    )


def _revo2_hand(side: str) -> AnchoredKinematicModel:
    """Build one BrainCo Revo2 five-finger chain in SDK motor order."""

    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported Revo2 side: {side}")
    hand = "左" if side == "left" else "右"
    root = f"{side}_base_link"
    joint = lambda index: f"{side}_hand_joint_{index}"  # noqa: E731

    geometry = {
        "left": {
            "thumb_metacarpal": ((0.0045, -0.019, 0.027825), (0.996479525452, 0.0, 0.0, 0.083836479853), (0.0, 0.0, 1.0)),
            "thumb_proximal": ((0.0, -0.014227, 0.0), (0.98655672389, -0.076520605237, 0.124803836493, -0.072625270521), (-1.0, 0.0, 0.0)),
            "thumb_distal": ((0.0, -0.052, 0.0), _IDENTITY_WXYZ, (-1.0, 0.0, 0.0)),
            "thumb_tip": (0.0, -0.026529, -0.0017734),
            "index_proximal": ((-0.0021349, -0.029578, 0.080876), (0.992147063362, 0.052280683349, 0.078365246256, 0.082278934058)),
            "index_distal": ((0.0, 0.0, 0.032), _IDENTITY_WXYZ),
            "index_tip": (0.011097, 0.0, 0.035739),
            "middle_proximal": ((-0.0045935, -0.010061, 0.084993), (0.996681471076, 0.017523494302, 0.074606879476, 0.027436944009)),
            "middle_distal": ((0.0, 0.0, 0.037), (0.997999121159, 0.0, 0.063227795834, 0.0)),
            "middle_tip": (0.0073534, 0.0, 0.041703),
            "ring_proximal": ((-0.0046877, 0.010026, 0.083982), (0.996722004661, -0.01753863977, 0.074063263793, -0.027427622854)),
            "ring_distal": ((0.0, 0.0, 0.035), (0.997999121159, 0.0, 0.063227795834, 0.0)),
            "ring_tip": (0.0071824, 0.0, 0.040734),
            "pinky_proximal": ((-0.0023733, 0.029356, 0.078694), (0.992245493622, -0.052386954901, 0.077106528301, -0.082213567225)),
            "pinky_distal": ((0.0, 0.0, 0.029), _IDENTITY_WXYZ),
            "pinky_tip": (0.010221, 0.0, 0.032918),
        },
        "right": {
            "thumb_metacarpal": ((0.005619, 0.019867, 0.027825), (0.996479525452, 0.0, 0.0, -0.083836479853), (0.0, 0.0, -1.0)),
            "thumb_proximal": ((0.0, 0.014227, 0.0), (0.98655672389, 0.076520605237, 0.124803836493, 0.072625270521), (1.0, 0.0, 0.0)),
            "thumb_distal": ((0.0, 0.052, 0.0), _IDENTITY_WXYZ, (1.0, 0.0, 0.0)),
            "thumb_tip": (0.0, 0.026528781164, -0.001773442813),
            "index_proximal": ((-0.0021181, 0.029568, 0.080876), (0.992147063362, -0.052280683349, 0.078365246256, -0.082278934058)),
            "index_distal": ((0.0, 0.0, 0.032), _IDENTITY_WXYZ),
            "index_tip": (0.011097, 0.0, 0.035739),
            "middle_proximal": ((-0.0045767, 0.010051, 0.084993), (0.996681471076, -0.017523494302, 0.074606879476, -0.027436944009)),
            "middle_distal": ((0.0, 0.0, 0.037), _IDENTITY_WXYZ),
            "middle_tip": (0.012558, 0.0, 0.040442),
            "ring_proximal": ((-0.0046709, -0.010037, 0.083982), (0.996722004661, 0.01753863977, 0.074063263793, 0.027427622854)),
            "ring_distal": ((0.0, 0.0, 0.035), _IDENTITY_WXYZ),
            "ring_tip": (0.012266, 0.0, 0.039501),
            "pinky_proximal": ((-0.0023566, -0.029366, 0.078694), (0.992245493622, 0.052386954901, 0.077106528301, 0.082213567225)),
            "pinky_distal": ((0.0, 0.0, 0.029), _IDENTITY_WXYZ),
            "pinky_tip": (0.010221, 0.0, 0.032918),
        },
    }[side]

    def named_link(
        name: str,
        parent: str,
        joint_index: int,
        *,
        multiplier: float = 1.0,
        offset: float = 0.0,
    ) -> KinematicLink:
        position, quaternion = geometry[name]
        return _link(
            f"{side}_{name}_link",
            parent,
            position,
            joint(joint_index),
            (0.0, 1.0, 0.0),
            quaternion,
            joint_multiplier=multiplier,
            joint_offset=offset,
        )

    thumb_metacarpal_position, thumb_metacarpal_quaternion, thumb_metacarpal_axis = geometry["thumb_metacarpal"]
    thumb_proximal_position, thumb_proximal_quaternion, thumb_proximal_axis = geometry["thumb_proximal"]
    thumb_distal_position, thumb_distal_quaternion, thumb_distal_axis = geometry["thumb_distal"]
    links = [
        _link(
            f"{side}_thumb_metacarpal_link",
            root,
            thumb_metacarpal_position,
            joint(2),
            thumb_metacarpal_axis,
            thumb_metacarpal_quaternion,
        ),
        _link(
            f"{side}_thumb_proximal_link",
            f"{side}_thumb_metacarpal_link",
            thumb_proximal_position,
            joint(1),
            thumb_proximal_axis,
            thumb_proximal_quaternion,
        ),
        _link(
            f"{side}_thumb_distal_link",
            f"{side}_thumb_proximal_link",
            thumb_distal_position,
            joint(1),
            thumb_distal_axis,
            thumb_distal_quaternion,
            joint_multiplier=0.691851,
            joint_offset=0.0395854,
        ),
    ]
    finger_specs = (("index", 3), ("middle", 4), ("ring", 5), ("pinky", 6))
    for finger, joint_index in finger_specs:
        links.extend(
            [
                named_link(f"{finger}_proximal", root, joint_index),
                named_link(
                    f"{finger}_distal",
                    f"{side}_{finger}_proximal_link",
                    joint_index,
                    multiplier=1.155,
                ),
            ]
        )

    nodes = [KinematicNode(root, root, (0.0, 0.0, 0.0), f"{hand}掌心")]
    edges: list[tuple[int, int]] = []

    def append_chain(finger: str, links_in_chain: tuple[str, ...]) -> None:
        parent_index = 0
        finger_label = {
            "thumb": "拇指",
            "index": "食指",
            "middle": "中指",
            "ring": "无名指",
            "pinky": "小指",
        }[finger]
        for link_index, link_name in enumerate(links_in_chain, start=1):
            node_index = len(nodes)
            nodes.append(
                KinematicNode(
                    link_name,
                    link_name,
                    (0.0, 0.0, 0.0),
                    f"{hand}{finger_label}关节 {link_index}",
                )
            )
            edges.append((parent_index, node_index))
            parent_index = node_index
        tip_index = len(nodes)
        nodes.append(
            KinematicNode(
                f"{side}_{finger}_tip",
                links_in_chain[-1],
                geometry[f"{finger}_tip"],
                f"{hand}{finger_label}指尖",
            )
        )
        edges.append((parent_index, tip_index))

    append_chain(
        "thumb",
        (
            f"{side}_thumb_metacarpal_link",
            f"{side}_thumb_proximal_link",
            f"{side}_thumb_distal_link",
        ),
    )
    for finger, _ in finger_specs:
        append_chain(
            finger,
            (f"{side}_{finger}_proximal_link", f"{side}_{finger}_distal_link"),
        )

    return AnchoredKinematicModel(
        model=KinematicModel(
            name=f"brainco_revo2_{side}",
            robot_types=("Leju_Kuavo_4",),
            joints=tuple(joint(index) for index in range(1, 7)),
            links=tuple(links),
            points=(),
            action_joints=tuple(joint(index) for index in range(1, 7)),
            root_link=root,
        ),
        anchor_prefix=f"{side}_eef",
        articulation_nodes=tuple(nodes),
        articulation_edges=tuple(edges),
        # RoboCOIN records BrainCo SDK motor order, not ROS controller order.
        joint_labels=tuple(
            f"{hand}{label}"
            for label in ("拇指屈曲", "拇指侧摆", "食指屈曲", "中指屈曲", "无名指屈曲", "小指屈曲")
        ),
    )


ANCHORED_KINEMATIC_MODEL_REGISTRY: tuple[AnchoredKinematicModel, ...] = (
    _g1_anchored_arm("left"),
    _g1_anchored_arm("right"),
    _dex3_hand("left"),
    _dex3_hand("right"),
    _revo2_hand("left"),
    _revo2_hand("right"),
)


def derive_kinematic_scene(
    columns: dict[str, np.ndarray],
    *,
    features: dict[str, Any],
    robot_type: str,
    models: tuple[KinematicModel, ...] | None = None,
    include_action_articulation: bool = False,
) -> DerivedKinematicScene:
    """Derive trajectories and skeletons from exact model contracts.

    Studio keeps action targets as end-effector trajectories by default. Offline
    comparison artifacts can opt into the action skeleton without duplicating FK.
    """

    trajectories: list[DerivedTrajectory] = []
    articulations: list[DerivedArticulation] = []
    cameras: list[DerivedCamera] = []
    for model in models or KINEMATIC_MODEL_REGISTRY:
        if _robot_token(robot_type) not in {_robot_token(value) for value in model.robot_types}:
            continue
        binding = _find_state_binding(model, columns=columns, features=features)
        if binding is None:
            continue
        state_key, state_values, state_indices = binding
        q_state = state_values[:, state_indices]
        local_state_poses = _forward_kinematics(model, q_state)
        root_pose = _find_root_pose_binding(columns=columns, features=features)
        if root_pose is None:
            if model.root_motion == "fixed":
                root_positions, root_rotations = _fixed_root_motion(len(q_state))
                orientation_format = "fixed_base_forward_kinematics"
            else:
                root_positions, root_rotations = _estimate_support_root_motion(
                    model,
                    local_state_poses,
                )
                orientation_format = "support_contact_odometry"
        else:
            root_positions, root_rotations = root_pose
            orientation_format = "measured_root_pose"
        state_poses = _apply_root_motion(
            local_state_poses,
            root_positions=root_positions,
            root_rotations=root_rotations,
        )
        trajectories.extend(
            _point_trajectories(
                model,
                poses=state_poses,
                key=f"{state_key}.fk",
                source_type="state",
                source_shape=state_values.shape,
                orientation_format=orientation_format,
                point_names=(
                    {"left_wrist", "right_wrist", "left_foot", "right_foot"}
                    if root_pose is not None
                    else None
                ),
            )
        )
        articulations.append(_model_articulation(model, state_poses))
        cameras.extend(_camera_poses(model, state_poses))
        action_binding = _find_action_binding(model, columns=columns, features=features)
        if action_binding is None:
            break
        action_key, action_values, action_indices = action_binding
        q_action = q_state.copy()
        joint_indices = {joint: index for index, joint in enumerate(model.joints)}
        for action_column, joint in zip(action_indices, model.action_joints, strict=True):
            q_action[:, joint_indices[joint]] = action_values[:, action_column]
        action_poses = _apply_root_motion(
            _forward_kinematics(model, q_action),
            root_positions=root_positions,
            root_rotations=root_rotations,
        )
        if include_action_articulation:
            articulations.append(
                _model_articulation(model, action_poses, source_type="action")
            )
        trajectories.extend(
            _point_trajectories(
                model,
                poses=action_poses,
                key=f"{action_key}.fk_target",
                source_type="action",
                source_shape=action_values.shape,
                point_names={"left_wrist", "right_wrist"},
                orientation_format=orientation_format,
            )
        )
        break
    articulations.extend(
        _derive_anchored_kinematic_articulations(
            columns,
            features=features,
            robot_type=robot_type,
        )
    )
    return DerivedKinematicScene(tuple(trajectories), tuple(articulations), tuple(cameras))


def _camera_poses(
    model: KinematicModel,
    poses: dict[str, tuple[np.ndarray, Rotation]],
) -> list[DerivedCamera]:
    result: list[DerivedCamera] = []
    for camera in model.cameras:
        link_positions, link_rotations = poses[camera.link]
        fixed_xyzw = np.asarray(camera.quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
        fixed_rotations = Rotation.from_quat(
            np.tile(fixed_xyzw, (len(link_positions), 1))
        )
        optical_rotations = link_rotations * fixed_rotations
        positions = link_positions + link_rotations.apply(
            np.asarray(camera.position, dtype=np.float64)
        )
        result.append(
            DerivedCamera(
                name=camera.name,
                aliases=camera.aliases,
                label=camera.label,
                positions=positions,
                forward_vectors=optical_rotations.apply(np.asarray([0.0, 0.0, 1.0])),
                up_vectors=optical_rotations.apply(np.asarray([0.0, -1.0, 0.0])),
                frame_indices=np.arange(len(positions), dtype=np.int64),
                attachment_role=camera.attachment_role,
            )
        )
    return result


def _derive_anchored_kinematic_articulations(
    columns: dict[str, np.ndarray],
    *,
    features: dict[str, Any],
    robot_type: str,
) -> list[DerivedArticulation]:
    """Derive registered articulations from joint arrays and measured anchors."""

    result: list[DerivedArticulation] = []
    robot_token = _robot_token(robot_type)
    for profile in ANCHORED_KINEMATIC_MODEL_REGISTRY:
        model = profile.model
        if robot_token not in {_robot_token(value) for value in model.robot_types}:
            continue
        for source_type in profile.source_types:
            binding = (
                _find_state_binding(model, columns=columns, features=features)
                if source_type == "state"
                else _find_action_binding(model, columns=columns, features=features)
            )
            anchor = _find_named_pose_binding(
                columns=columns,
                features=features,
                prefix=profile.anchor_prefix,
                source_type=source_type,
            )
            if binding is None or anchor is None:
                continue
            _, values, indices = binding
            anchor_positions, anchor_rotations, _ = anchor
            frame_count = min(len(values), len(anchor_positions))
            local_poses = _forward_kinematics(
                model,
                values[:frame_count, indices],
            )
            root_positions, root_rotations = _root_motion_from_anchor(
                model,
                local_poses,
                anchor_node=profile.anchor_node,
                anchor_positions=anchor_positions[:frame_count],
                anchor_rotations=anchor_rotations[:frame_count],
            )
            poses = _apply_root_motion(
                local_poses,
                root_positions=root_positions,
                root_rotations=root_rotations,
            )
            result.append(
                DerivedArticulation(
                    anchor_roles=(profile.anchor_prefix,),
                    source_type=source_type,
                    points=_articulation_positions(profile, poses),
                    edges=profile.articulation_edges,
                    labels=tuple(node.label for node in profile.articulation_nodes),
                )
            )
    return result


def _root_motion_from_anchor(
    model: KinematicModel,
    poses: dict[str, tuple[np.ndarray, Rotation]],
    *,
    anchor_node: KinematicNode | None,
    anchor_positions: np.ndarray,
    anchor_rotations: Rotation,
) -> tuple[np.ndarray, Rotation]:
    node = anchor_node or KinematicNode(
        model.root_link,
        model.root_link,
        (0.0, 0.0, 0.0),
        model.root_link,
    )
    link_positions, link_rotations = poses[node.link]
    local_positions = link_positions + link_rotations.apply(
        np.asarray(node.offset, dtype=np.float64)
    )
    root_rotations = anchor_rotations * link_rotations.inv()
    root_positions = anchor_positions - root_rotations.apply(local_positions)
    return root_positions, root_rotations


def _model_articulation(
    model: KinematicModel,
    poses: dict[str, tuple[np.ndarray, Rotation]],
    *,
    source_type: str = "state",
) -> DerivedArticulation:
    nodes = [
        KinematicNode(
            name=model.root_link,
            link=model.root_link,
            offset=(0.0, 0.0, 0.0),
            label=model.root_link,
        )
    ]
    edges: list[tuple[int, int]] = []
    link_indices = {model.root_link: 0}
    for link in model.links:
        node_index = len(nodes)
        nodes.append(
            KinematicNode(
                name=link.name,
                link=link.name,
                offset=(0.0, 0.0, 0.0),
                label=link.name,
            )
        )
        edges.append((link_indices[link.parent], node_index))
        link_indices[link.name] = node_index
    for point in model.points:
        if point.link == model.root_link and np.allclose(point.offset, 0.0):
            continue
        node_index = len(nodes)
        nodes.append(
            KinematicNode(
                name=point.name,
                link=point.link,
                offset=point.offset,
                label=point.label,
            )
        )
        edges.append((link_indices[point.link], node_index))
    center_roles = tuple(
        role
        for role in ("base", "root", "pelvis", "center")
        if role == model.root_link or any(point.role == role for point in model.points)
    )
    endpoint_roles = tuple(
        point.role for point in model.points if point.role not in center_roles
    )
    return DerivedArticulation(
        anchor_roles=(*center_roles, *endpoint_roles),
        source_type=source_type,
        points=_node_positions(tuple(nodes), poses),
        edges=tuple(edges),
        labels=tuple(node.label for node in nodes),
    )


def registered_joint_labels(
    *,
    robot_type: str,
    axis_labels: tuple[str, ...],
) -> tuple[str, ...]:
    """Replace exact registered hand axes with human-readable semantics."""

    robot_token = _robot_token(robot_type)
    replacements: dict[int, str] = {}
    for profile in ANCHORED_KINEMATIC_MODEL_REGISTRY:
        if not profile.joint_labels or robot_token not in {
            _robot_token(value) for value in profile.model.robot_types
        }:
            continue
        indices = _indices_for_joints(axis_labels, profile.model.joints)
        if indices is None:
            continue
        replacements.update(zip(indices, profile.joint_labels, strict=True))
    return tuple(replacements.get(index, label) for index, label in enumerate(axis_labels))


def _find_state_binding(
    model: KinematicModel,
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> tuple[str, np.ndarray, list[int]] | None:
    for key, values in columns.items():
        if "action" in key.casefold():
            continue
        labels = _feature_labels(features.get(key))
        if values.ndim != 2 or len(labels) != values.shape[1]:
            continue
        indices = _indices_for_joints(labels, model.joints)
        if indices is not None:
            return key, np.asarray(values, dtype=np.float64), indices
    return None


def _find_action_binding(
    model: KinematicModel,
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> tuple[str, np.ndarray, list[int]] | None:
    if not model.action_joints:
        return None
    for key, values in columns.items():
        if "action" not in key.casefold():
            continue
        labels = _feature_labels(features.get(key))
        if values.ndim != 2 or len(labels) != values.shape[1]:
            continue
        source_joints = model.action_source_joints or model.action_joints
        indices = _indices_for_joints(labels, source_joints)
        if indices is not None:
            return key, np.asarray(values, dtype=np.float64), indices
    return None


def _find_named_pose_binding(
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
    prefix: str,
    source_type: str,
) -> tuple[np.ndarray, Rotation, str] | None:
    for key, values in columns.items():
        key_source = "action" if "action" in key.casefold() else "state"
        if key_source != source_type or values.ndim != 2:
            continue
        labels = tuple(label.casefold() for label in _feature_labels(features.get(key)))
        if len(labels) != values.shape[1]:
            continue
        position_names = tuple(f"{prefix}_pos_{axis}" for axis in "xyz")
        if not all(name in labels for name in position_names):
            continue
        position_indices = [labels.index(name) for name in position_names]
        rotation_specs = (
            (tuple(f"{prefix}_rot_{axis}" for axis in "xyz"), "euler_xyz"),
            (tuple(f"{prefix}_rot_euler_{axis}_rad" for axis in "xyz"), "euler_xyz"),
            (tuple(f"{prefix}_quat_{axis}" for axis in "xyzw"), "quat_xyzw"),
            (tuple(f"{prefix}_quat_{axis}" for axis in "wxyz"), "quat_wxyz"),
        )
        for names, orientation_format in rotation_specs:
            if not all(name in labels for name in names):
                continue
            rotation_values = np.asarray(values[:, [labels.index(name) for name in names]], dtype=np.float64)
            if orientation_format == "euler_xyz":
                rotations = Rotation.from_euler("xyz", rotation_values)
            elif orientation_format == "quat_wxyz":
                rotations = Rotation.from_quat(rotation_values[:, [1, 2, 3, 0]])
            else:
                rotations = Rotation.from_quat(rotation_values)
            return (
                np.asarray(values[:, position_indices], dtype=np.float64),
                rotations,
                orientation_format,
            )
    return None


def _find_root_pose_binding(
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> tuple[np.ndarray, Rotation] | None:
    """Match only explicitly named root/base/pelvis pose fields."""

    for key, values in columns.items():
        if values.ndim != 2:
            continue
        labels = _feature_labels(features.get(key))
        if len(labels) != values.shape[1]:
            continue
        semantic = f"{key} {' '.join(labels)}".casefold()
        if not any(token in semantic for token in ("root", "base", "pelvis", "floating")):
            continue
        components = [_pose_component(label) for label in labels]
        position_indices = _component_indices(components, ("x", "y", "z"))
        if position_indices is None:
            continue
        rotation = _root_rotation(values, components)
        if rotation is not None:
            return np.asarray(values[:, position_indices], dtype=np.float64), rotation
    return None


def _pose_component(label: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_")
    for prefix in ("observation_", "state_", "root_", "base_", "pelvis_", "floating_base_"):
        token = token.removeprefix(prefix)
    for suffix in ("_m", "_meter", "_meters", "_rad", "_radian", "_radians"):
        token = token.removesuffix(suffix)
    aliases = {
        "position_x": "x",
        "position_y": "y",
        "position_z": "z",
        "pos_x": "x",
        "pos_y": "y",
        "pos_z": "z",
        "translation_x": "x",
        "translation_y": "y",
        "translation_z": "z",
        "quaternion_x": "qx",
        "quaternion_y": "qy",
        "quaternion_z": "qz",
        "quaternion_w": "qw",
        "quat_x": "qx",
        "quat_y": "qy",
        "quat_z": "qz",
        "quat_w": "qw",
        "rotation_roll": "roll",
        "rotation_pitch": "pitch",
        "rotation_yaw": "yaw",
    }
    return aliases.get(token, token)


def _component_indices(components: list[str], required: tuple[str, ...]) -> list[int] | None:
    if not all(components.count(component) == 1 for component in required):
        return None
    return [components.index(component) for component in required]


def _root_rotation(values: np.ndarray, components: list[str]) -> Rotation | None:
    quaternion_indices = _component_indices(components, ("qx", "qy", "qz", "qw"))
    if quaternion_indices is not None:
        quaternions = np.asarray(values[:, quaternion_indices], dtype=np.float64)
        norms = np.linalg.norm(quaternions, axis=1)
        if np.all(norms > 1e-8):
            return Rotation.from_quat(quaternions / norms[:, None])
    euler_indices = _component_indices(components, ("roll", "pitch", "yaw"))
    if euler_indices is not None:
        return Rotation.from_euler("xyz", np.asarray(values[:, euler_indices], dtype=np.float64))
    yaw_indices = _component_indices(components, ("yaw",))
    if yaw_indices is not None:
        return Rotation.from_euler("z", np.asarray(values[:, yaw_indices[0]], dtype=np.float64))
    return None


def _feature_labels(feature: Any) -> tuple[str, ...]:
    return feature_axis_labels(feature)


def _indices_for_joints(labels: tuple[str, ...], joints: tuple[str, ...]) -> list[int] | None:
    label_indices: dict[str, int] = {}
    for index, label in enumerate(labels):
        token = _joint_token(label)
        if token in label_indices:
            return None
        label_indices[token] = index
    indices = [label_indices.get(_joint_token(joint)) for joint in joints]
    return [int(index) for index in indices] if all(index is not None for index in indices) else None


def _joint_token(value: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "", value.casefold())
    if token.startswith("k"):
        token = token[1:]
    changed = True
    while changed:
        changed = False
        for suffix in ("position", "joint", "radian", "radians", "rad", "pos", "q"):
            if token.endswith(suffix):
                token = token[: -len(suffix)]
                changed = True
                break
    return token


def _robot_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _forward_kinematics(
    model: KinematicModel,
    joint_values: np.ndarray,
) -> dict[str, tuple[np.ndarray, Rotation]]:
    return forward_kinematics(model, joint_values)


def _fixed_root_motion(frame_count: int) -> tuple[np.ndarray, Rotation]:
    positions = np.zeros((frame_count, 3), dtype=np.float64)
    quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (frame_count, 1))
    return positions, Rotation.from_quat(quaternions)


def _estimate_support_root_motion(
    model: KinematicModel,
    poses: dict[str, tuple[np.ndarray, Rotation]],
) -> tuple[np.ndarray, Rotation]:
    """Recover an episode-fixed root trajectory from alternating foot contacts.

    Joint-only recordings do not contain the floating-base pose.  The estimate
    keeps the lower foot fixed during single support and solves planar yaw plus
    translation from both feet during double support.  It is deliberately
    tagged as odometry rather than measured world pose by the caller.
    """

    foot_points = {point.name: point for point in model.points if point.name in {"left_foot", "right_foot"}}
    if set(foot_points) != {"left_foot", "right_foot"}:
        raise ValueError(f"{model.name} support odometry requires left_foot and right_foot points")
    local_positions = []
    local_rotations = []
    for name in ("left_foot", "right_foot"):
        point = foot_points[name]
        link_position, link_rotation = poses[point.link]
        local_positions.append(
            np.asarray(link_position, dtype=np.float64)
            + link_rotation.apply(np.asarray(point.offset, dtype=np.float64))
        )
        local_rotations.append(link_rotation)
    feet_local = np.stack(local_positions, axis=1)
    frame_count = int(feet_local.shape[0])
    root_positions = np.zeros((frame_count, 3), dtype=np.float64)
    root_rotations: list[Rotation] = [Rotation.identity()]
    support = int(np.argmin(feet_local[0, :, 2]))
    root_positions[0, 2] = -feet_local[0, support, 2]
    support_anchor_position = root_positions[0] + feet_local[0, support]
    support_anchor_position[2] = 0.0
    support_anchor_yaw = _projected_yaw(local_rotations[support][0])

    for frame in range(1, frame_count):
        other = 1 - support
        if feet_local[frame, other, 2] < feet_local[frame, support, 2] - 0.025:
            previous_rotation = root_rotations[-1]
            support = other
            support_anchor_position = (
                root_positions[frame - 1]
                + previous_rotation.apply(feet_local[frame, support])
            )
            support_anchor_position[2] = 0.0
            support_anchor_yaw = _projected_yaw(previous_rotation) + _projected_yaw(
                local_rotations[support][frame]
            )

        root_yaw = support_anchor_yaw - _projected_yaw(local_rotations[support][frame])
        root_rotation = Rotation.from_euler("z", root_yaw)
        root_position = support_anchor_position - root_rotation.apply(feet_local[frame, support])
        root_rotations.append(root_rotation)
        root_positions[frame] = root_position

    return root_positions, Rotation.concatenate(root_rotations)


def _projected_yaw(rotation: Rotation) -> float:
    forward = rotation.apply(np.asarray([1.0, 0.0, 0.0]))
    if np.linalg.norm(forward[:2]) <= 1e-8:
        left = rotation.apply(np.asarray([0.0, 1.0, 0.0]))
        return float(np.arctan2(-left[0], left[1]))
    return float(np.arctan2(forward[1], forward[0]))


def _apply_root_motion(
    poses: dict[str, tuple[np.ndarray, Rotation]],
    *,
    root_positions: np.ndarray,
    root_rotations: Rotation,
) -> dict[str, tuple[np.ndarray, Rotation]]:
    return {
        name: (
            root_positions + root_rotations.apply(position),
            root_rotations * rotation,
        )
        for name, (position, rotation) in poses.items()
    }


def _point_trajectories(
    model: KinematicModel,
    *,
    poses: dict[str, tuple[np.ndarray, Rotation]],
    key: str,
    source_type: str,
    source_shape: tuple[int, ...],
    orientation_format: str,
    point_names: set[str] | None = None,
) -> list[DerivedTrajectory]:
    result: list[DerivedTrajectory] = []
    for point in model.points:
        if point_names is not None and point.name not in point_names:
            continue
        link_position, link_rotation = poses[point.link]
        positions = link_position + link_rotation.apply(np.asarray(point.offset))
        directions = link_rotation.apply(np.asarray(point.direction, dtype=np.float64))
        gripper_axes = (
            link_rotation.apply(np.asarray(point.gripper_axis, dtype=np.float64))
            if point.gripper_axis is not None
            else None
        )
        action_suffix = "动作目标 · FK" if source_type == "action" else "状态 · FK"
        label = point.label if source_type == "state" else point.label.replace("状态 · FK", action_suffix)
        if point.name == "pelvis" and orientation_format == "support_contact_odometry":
            label = "骨盆中心状态 · 支撑接触里程计估计"
        result.append(
            DerivedTrajectory(
                id=f"fk-{model.name}-{point.name}-{source_type}",
                key=key,
                label=label,
                role=point.role,
                source_type=source_type,
                category=point.category,
                comparison_group=point.name,
                positions=positions,
                directions=directions,
                gripper_axes=gripper_axes,
                source_shape=source_shape,
                orientation_format=orientation_format,
                line_style="dashed" if source_type == "action" else "solid",
            )
        )
    return result


def _articulation_positions(
    profile: AnchoredKinematicModel,
    poses: dict[str, tuple[np.ndarray, Rotation]],
) -> np.ndarray:
    return _node_positions(profile.articulation_nodes, poses)


def _node_positions(
    nodes: tuple[KinematicNode, ...],
    poses: dict[str, tuple[np.ndarray, Rotation]],
) -> np.ndarray:
    points = []
    for node in nodes:
        link_position, link_rotation = poses[node.link]
        points.append(link_position + link_rotation.apply(np.asarray(node.offset, dtype=np.float64)))
    return np.stack(points, axis=1)


__all__ = [
    "ANCHORED_KINEMATIC_MODEL_REGISTRY",
    "DerivedArticulation",
    "DerivedCamera",
    "DerivedKinematicScene",
    "DerivedTrajectory",
    "KINEMATIC_MODEL_REGISTRY",
    "derive_kinematic_scene",
    "registered_joint_labels",
]
