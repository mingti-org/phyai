import numpy as np
from scipy.spatial.transform import Rotation as R


def relative_pose(p1: np.array, p2: np.array, degree=False) -> np.array:
    """
    Compute the relative pose from p1 to p2.
    
    Args:
        p1 (np.array): Pose of P1 as [x, y, z, roll, pitch, yaw] (units: m, radians if degree=False)
        p2 (np.array): Pose of P2 as [x, y, z, roll, pitch, yaw] (units: m, radians if degree=False)

    Returns:
        np.array: Relative pose of P2 in P1's frame as [x, y, z, roll, pitch, yaw] (units: m, radians if degree=False)
    """
    # Extract positions and orientations
    pos1 = p1[:3]
    pos2 = p2[:3]
    orient1 = p1[[-1, -2, -3]]
    orient2 = p2[[-1, -2, -3]]

    delta_pos = pos2 - pos1

    # Compute relative orientation
    rot1 = R.from_euler('ZYX', orient1, degrees=degree)
    rot2 = R.from_euler('ZYX', orient2, degrees=degree)
    # relative position in p1's coordinate
    rot1_inv = rot1.inv()
    relative_pos = rot1_inv.apply(delta_pos)
    relative_rot = rot1_inv * rot2
    relative_euler = relative_rot.as_euler('ZYX', degrees=degree)

    # Combine relative position and orientation
    relative_pose = np.concatenate([relative_pos, relative_euler[::-1]])
    return relative_pose


def body_to_world_pose(p1: np.ndarray, p2: np.ndarray, degree: bool = False) -> np.ndarray:
    """
    Transform a pose given in the body (drone) frame into the world (origin) frame.

    Args:
        p1 (np.ndarray): Pose of the body frame origin in world as [x, y, z, roll, pitch, yaw]
        p2 (np.ndarray): Pose expressed in the body frame as [x, y, z, roll, pitch, yaw]
        degree (bool): Whether the roll/pitch/yaw values are in degrees. Defaults to False (radians).

    Returns:
        np.ndarray: Pose of p2 expressed in the world frame as [x, y, z, roll, pitch, yaw]

    Note:
        This uses the same Euler convention as the other helpers in this file: euler angles are
        interpreted as (yaw, pitch, roll) when passed to scipy Rotation with the 'ZYX' sequence.
    """
    # positions
    pos1 = p1[:3]
    pos2 = p2[:3]

    # orientations: convert from [roll, pitch, yaw] to [yaw, pitch, roll] for 'ZYX'
    orient1 = p1[[-1, -2, -3]]
    orient2 = p2[[-1, -2, -3]]

    # build rotations
    rot1 = R.from_euler('ZYX', orient1, degrees=degree)
    rot2 = R.from_euler('ZYX', orient2, degrees=degree)

    # transform position and compose rotations
    world_pos = rot1.apply(pos2) + pos1
    world_rot = rot1 * rot2
    world_euler = world_rot.as_euler('ZYX', degrees=degree)

    # return in [x, y, z, roll, pitch, yaw] order
    return np.concatenate([world_pos, world_euler[::-1]])


def to_6d(p: np.array) -> np.array:
    """
    Convert a 4D point (x, y, z, yaw) to a 6D representation (set roll and pitch to zero).
    
    Args:
        p (np.array): Input array of shape (..., 4) with last dimension as (x, y, z, yaw)
        
    Returns:
        np.array: Output array of shape (..., 6) with last dimension as (x, y, z, roll=0, pitch=0, yaw)
    """
    assert p.shape[-1] == 4, "Input array must have last dimension of size 4."
    p_6d = np.zeros(p.shape[:-1] + (6,), dtype=p.dtype)
    p_6d[..., [0, 1, 2, 5]] = p[..., [0, 1, 2, 3]]
    return p_6d


def from_6d(p: np.array) -> np.array:
    """
    Convert a 6D point (x, y, z, roll, pitch, yaw) to a 4D representation (x, y, z, yaw).
    
    Args:
        p (np.array): Input array of shape (..., 6) with last dimension as (x, y, z, roll, pitch, yaw)
        
    Returns:
        np.array: Output array of shape (..., 4) with last dimension as (x, y, z, yaw)
    """
    assert p.shape[-1] == 6, "Input array must have last dimension of size 6."
    p_4d = np.zeros(p.shape[:-1] + (4,), dtype=p.dtype)
    p_4d[..., [0, 1, 2, 3]] = p[..., [0, 1, 2, 5]]
    return p_4d


def relative_pose_4d(p1: np.array, p2: np.array, degree=False) -> np.array:
    """
    Compute the relative pose from p1 to p2 in 4D (x, y, z, yaw).
    
    Args:
        p1 (np.array): Pose of P1 as [x, y, z, yaw] (units: m, radians if degree=False)
        p2 (np.array): Pose of P2 as [x, y, z, yaw] (units: m, radians if degree=False)

    Returns:
        np.array: Relative pose of P2 in P1's frame as [x, y, z, yaw] (units: m, radians if degree=False)
    """
    p1_6d = to_6d(p1)
    p2_6d = to_6d(p2)
    relative_6d = relative_pose(p1_6d, p2_6d, degree=degree)
    relative_4d = from_6d(relative_6d)
    return relative_4d


def body_to_world_pose_4d(p1: np.ndarray, p2: np.ndarray, degree: bool = False) -> np.ndarray:
    """
    Transform a pose given in the body (drone) frame into the world (origin) frame in 4D (x, y, z, yaw).

    Args:
        p1 (np.ndarray): Pose of the body frame origin in world as [x, y, z, yaw]
        p2 (np.ndarray): Pose expressed in the body frame as [x, y, z, yaw]
        degree (bool): Whether the yaw values are in degrees. Defaults to False (radians).

    Returns:
        np.ndarray: Pose of p2 expressed in the world frame as [x, y, z, yaw]
    """
    p1_6d = to_6d(p1)
    p2_6d = to_6d(p2)
    world_6d = body_to_world_pose(p1_6d, p2_6d, degree=degree)
    world_4d = from_6d(world_6d)
    return world_4d
