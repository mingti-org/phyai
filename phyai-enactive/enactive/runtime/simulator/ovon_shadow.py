"""Sensor-free OVON expert; native-only imports, no model environment.

The independent simulator shares the live simulator's immutable pathfinder,
not its agent, physics state, observations, or episode counters.
"""

import math
import time

import numpy as np


class ShadowUnavailable(RuntimeError):
    pass


class OVONShadowTeacher:
    MAX_STEPS = 128

    def __init__(self, main_sim, pose_converter):
        import habitat_sim
        from habitat.core.simulator import SensorSuite

        config = main_sim.create_sim_config(SensorSuite([]))
        config.sim_cfg.create_renderer = False
        config.sim_cfg.load_semantic_mesh = False
        self.sim = habitat_sim.Simulator(config)
        # Use the exact live navmesh, including its agent-specific rebuild.
        # Do not recompute, reseed, or mutate this shared pathfinder.
        self.sim.pathfinder = main_sim.pathfinder
        self.pose_converter = pose_converter

    def close(self):
        self.sim.close()

    def _pose(self, state):
        q = state.rotation
        se2 = self.pose_converter(state.position, [q.x, q.y, q.z, q.w])
        return [float(se2[0]), float(se2[1]), float(state.position[1]),
                math.degrees(float(se2[2]))]

    def rollout(self, start, target, length_m):
        import habitat_sim

        started = time.perf_counter()
        agent = self.sim.get_agent(0)
        state = habitat_sim.AgentState()
        state.position = np.asarray(start.position, dtype=np.float32).copy()
        state.rotation = start.rotation
        agent.set_state(state, reset_sensors=True)
        poses = [self._pose(agent.get_state())]
        expected = self._pose(start)
        if not np.allclose(poses[0], expected, atol=1e-5, rtol=0):
            raise ShadowUnavailable('shadow_start_mismatch')
        follower = self.sim.make_greedy_follower(
            0, 0.25, stop_key=0, forward_key=1, left_key=2, right_key=3,
        )
        actions, collisions = [], []
        traveled = 0.0
        for _ in range(self.MAX_STEPS):
            try:
                action = follower.next_action_along(np.asarray(target, dtype=np.float32))
            except habitat_sim.errors.GreedyFollowerError as exc:
                raise ShadowUnavailable('shadow_follower_error') from exc
            if action is None or int(action) not in (0, 1, 2, 3):
                raise ShadowUnavailable('shadow_invalid_action')
            action = int(action)
            if action == 0:
                query = habitat_sim.ShortestPath()
                query.requested_start = agent.get_state().position
                query.requested_end = np.asarray(target, dtype=np.float32)
                if (not self.sim.pathfinder.find_path(query)
                        or not float(query.geodesic_distance) < 0.25):
                    raise ShadowUnavailable('shadow_stopped_outside_radius')
                reason = 'goal_reached'
                break
            observations = self.sim.step(action)
            poses.append(self._pose(agent.get_state()))
            actions.append(action)
            collisions.append(bool(observations['collided']))
            traveled += float(np.linalg.norm(np.asarray(poses[-1][:2]) - poses[-2][:2]))
            if traveled >= float(length_m):
                reason = 'path_length'
                break
        else:
            raise ShadowUnavailable('shadow_budget_exhausted')
        if not actions or traveled <= 1e-7:
            raise ShadowUnavailable('shadow_no_motion')
        return {
            'schema': 'ovon_fixed_goal_shadow_v1',
            'poses_global': poses, 'actions': actions, 'collisions': collisions,
            'traveled_m': traveled, 'requested_length_m': float(length_m),
            'stop_reason': reason,
            'rollout_ms': (time.perf_counter() - started) * 1000,
        }
