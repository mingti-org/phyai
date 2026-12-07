"""Unit tests for L1 transforms, SerialChain FK/IK, and trajectory interpolation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.contracts.pose import Pose, SerialChainProtocol
from src.kinematics.serial_chain import SerialChain
from src.kinematics.trajectory import interpolate_poses, quintic_profile
from src.kinematics.transforms import (
    axis_angle_to_matrix,
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
    rotation_vector,
    rotvec_to_matrix,
)


def _simple_6dof_declaration() -> dict:
    eye = np.eye(3).tolist()
    return {
        "schema": "serial_chain_fk_v1",
        "joint_names": [f"j{i}" for i in range(6)],
        "segments": [
            {
                "position": [0.0, 0.0, 0.1],
                "rotation": eye,
                "joint_index": 0,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [0.0, 0.0, 1.0],
            },
            {
                "position": [0.0, 0.0, 0.2],
                "rotation": eye,
                "joint_index": 1,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [0.0, 1.0, 0.0],
            },
            {
                "position": [0.0, 0.0, 0.25],
                "rotation": eye,
                "joint_index": 2,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [0.0, 1.0, 0.0],
            },
            {
                "position": [0.0, 0.0, 0.15],
                "rotation": eye,
                "joint_index": 3,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [1.0, 0.0, 0.0],
            },
            {
                "position": [0.0, 0.0, 0.1],
                "rotation": eye,
                "joint_index": 4,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [0.0, 1.0, 0.0],
            },
            {
                "position": [0.0, 0.0, 0.05],
                "rotation": eye,
                "joint_index": 5,
                "joint_position": [0.0, 0.0, 0.0],
                "joint_axis": [0.0, 0.0, 1.0],
            },
            {"position": [0.0, 0.0, 0.08], "rotation": eye, "joint_index": None},
        ],
    }


class TestTransformsAndChain(unittest.TestCase):
    def test_rotation_roundtrips(self) -> None:
        rot = axis_angle_to_matrix([0.3, -0.5, 0.8], 0.9)
        q = matrix_to_quat_wxyz(rot)
        np.testing.assert_allclose(quat_wxyz_to_matrix(q), rot, atol=1e-6)
        rv = rotation_vector(rot)
        np.testing.assert_allclose(rotvec_to_matrix(rv), rot, atol=1e-6)

    def test_serial_chain_protocol_fk_and_ik(self) -> None:
        chain = SerialChain.from_declaration(_simple_6dof_declaration())
        self.assertIsInstance(chain, SerialChainProtocol)
        q_target = np.array([0.2, 0.35, -0.4, 0.1, 0.25, -0.3], dtype=float)
        p_t, r_t = chain.forward(q_target)
        q_sol, ep, er = chain.solve_pose_ik(q_target + 0.08, p_t, r_t)
        self.assertLess(ep, 1e-3)
        self.assertLess(er, 5e-3)
        self.assertEqual(q_sol.shape, (6,))

    def test_quintic_and_interpolate_poses(self) -> None:
        s0, ds0 = quintic_profile(0.0)
        s1, ds1 = quintic_profile(1.0)
        self.assertAlmostEqual(s0, 0.0)
        self.assertAlmostEqual(ds0, 0.0)
        self.assertAlmostEqual(s1, 1.0)
        self.assertAlmostEqual(ds1, 0.0)

        p0 = Pose.identity()
        p1 = Pose.of(
            [0.05, 0.0, 0.0], axis_angle_to_matrix([0.0, 0.0, 1.0], math.radians(20.0))
        )
        traj = interpolate_poses(
            p0,
            p1,
            dt=0.02,
            linear_speed_m_s=0.05,
            terminal_speed_m_s=0.02,
            terminal_distance_m=0.02,
        )
        self.assertGreater(len(traj), 30)
        np.testing.assert_allclose(traj[-1].position_m, p1.position_m, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
