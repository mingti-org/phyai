"""Unit tests for CoaxialSeatController decoupled yaw-before-detent regime transitions."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.contracts.pose import Pose
from src.contracts.robot import Capabilities
from src.skills.insertion_seat import CoaxialSeatController


class TestInsertionSeatController(unittest.TestCase):
    def test_keyed_seat_probes_yaw_before_detent_even_above_26mm_depth(self) -> None:
        pose0 = Pose(position_m=np.array([0.0, 0.0, 0.08]), rotation=np.eye(3))
        ctrl = CoaxialSeatController(
            pose0=pose0,
            axis=np.array([0.0, 0.0, -1.0]),
            q_init=np.zeros(6),
            axial_preload_n=7.5,
            max_force_n=40.0,
            yaw_limit_rad=math.radians(25.0),
            yaw_rate=math.radians(15.0),
            dt=0.02,
        )
        caps = Capabilities(backend_name="mock", has_table=True, table_z_m=0.0)
        cur_pose = Pose(position_m=np.array([0.0, 0.0, 0.048]), rotation=np.eye(3))
        entered_yaw = False
        for _ in range(60):
            eff_f, _, done = ctrl._update_schedule(
                caps=caps,
                cur_pose=cur_pose,
                depth_m=0.032,
                contact_depth_m=0.0,
                lat_cur_m=0.0,
                f_ax_live=2.5,
                f_norm=2.5,
                recent_drop_mm=0.1,
                recent_net_drop_mm=0.1,
                is_compliant=True,
            )
            self.assertFalse(done)
            self.assertFalse(ctrl.state.detent_latched)
            self.assertLess(eff_f, 10.0)
            if ctrl.state.yaw_searching:
                entered_yaw = True
                break
        self.assertTrue(entered_yaw)

    def test_keyed_seat_escalates_to_detent_after_bounded_yaw_probe_exhausted(
        self,
    ) -> None:
        pose0 = Pose(position_m=np.array([0.0, 0.0, 0.08]), rotation=np.eye(3))
        ctrl = CoaxialSeatController(
            pose0=pose0,
            axis=np.array([0.0, 0.0, -1.0]),
            q_init=np.zeros(6),
            axial_preload_n=7.5,
            max_force_n=40.0,
            yaw_limit_rad=math.radians(10.0),
            yaw_rate=math.radians(40.0),
            dt=0.02,
        )
        caps = Capabilities(backend_name="mock", has_table=True, table_z_m=0.0)
        cur_pose = Pose(position_m=np.array([0.0, 0.0, 0.048]), rotation=np.eye(3))
        saw_yaw = False
        for _ in range(180):
            ctrl._update_schedule(
                caps=caps,
                cur_pose=cur_pose,
                depth_m=0.032,
                contact_depth_m=0.0,
                lat_cur_m=0.0,
                f_ax_live=2.5,
                f_norm=2.5,
                recent_drop_mm=0.1,
                recent_net_drop_mm=0.1,
                is_compliant=True,
            )
            if ctrl.state.yaw_searching:
                saw_yaw = True
            if ctrl.state.detent_latched:
                break
        self.assertTrue(saw_yaw)
        self.assertTrue(ctrl.state.yaw_probe_exhausted)
        self.assertTrue(ctrl.state.detent_latched)
        self.assertLessEqual(abs(ctrl.state.yaw_acc - ctrl.state.yaw_center), 0.02)


if __name__ == "__main__":
    unittest.main()
