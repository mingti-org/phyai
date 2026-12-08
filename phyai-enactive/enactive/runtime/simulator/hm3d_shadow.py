"""Sensor-free fixed-goal HM3D teacher using the live native velocity action."""

import math

import numpy as np


class ShadowUnavailable(RuntimeError):
    pass


def measured_pose(state, converter):
    q = state.rotation
    p = converter(state.position, [q.x, q.y, q.z, q.w])
    return [float(p[0]), float(p[1]), float(state.position[1]), math.degrees(float(p[2]))]


def assert_pose_matches(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.allclose(a[:3], b[:3], atol=1e-4, rtol=0)
        or abs((a[3] - b[3] + 180) % 360 - 180) > 0.05
    ):
        raise RuntimeError("HM3D shadow/live pose mismatch")


class _NativeSimAdapter:
    """The minimal Habitat-Lab simulator API consumed by VelocityAction."""

    def __init__(self, sim):
        self.sim = sim
        self.config = sim.config
        self.pathfinder = sim.pathfinder
        self._prev_sim_obs = {}

    def get_agent_state(self):
        return self.sim.get_agent(0).get_state()

    def set_agent_state(self, position, rotation, reset_sensors=False):
        import habitat_sim
        from habitat_sim.utils.common import quat_from_coeffs

        state = habitat_sim.AgentState()
        state.position = position
        state.rotation = quat_from_coeffs(rotation)
        self.sim.get_agent(0).set_state(state, reset_sensors=reset_sensors)

    def step_filter(self, start, end):
        return self.sim.step_filter(start, end)


class HM3DShadowTeacher:
    def __init__(self, main_sim, action_type, velocity, converter, encode):
        import habitat_sim
        from habitat.core.simulator import SensorSuite

        config = main_sim.create_sim_config(SensorSuite([]))
        config.sim_cfg.create_renderer = False
        config.sim_cfg.load_semantic_mesh = False
        self.sim = habitat_sim.Simulator(config)
        self.sim.pathfinder = main_sim.pathfinder
        self.adapter = _NativeSimAdapter(self.sim)
        self.action = action_type(sim=self.adapter, config=velocity)
        self.velocity = velocity
        self.converter = converter
        self.encode = encode

    def close(self):
        self.sim.close()

    def distance(self, position, target):
        import habitat_sim

        query = habitat_sim.ShortestPath()
        query.requested_start = np.asarray(position, dtype=np.float32)
        query.requested_end = np.asarray(target, dtype=np.float32)
        if not self.sim.pathfinder.find_path(query) or not np.isfinite(query.geodesic_distance):
            raise ShadowUnavailable("fixed_target_unreachable")
        return query

    def rollout(self, start, target, length_m):
        agent = self.sim.get_agent(0)
        agent.set_state(start, reset_sensors=True)
        poses = [measured_pose(agent.get_state(), self.converter)]
        assert_pose_matches(measured_pose(start, self.converter), poses[0])
        dt = float(self.velocity.time_step)
        vmax = float(self.velocity.lin_vel_range[1])
        wmax = max(abs(float(v)) for v in self.velocity.ang_vel_range)
        # Enough time for repeated turns and translation, but never an unbounded rollout.
        budget = max(32, math.ceil(4 * (2 * math.pi / wmax + length_m / vmax) / dt))
        controls, collisions = [], []
        traveled = 0.0
        for _ in range(budget):
            state = agent.get_state()
            query = self.distance(state.position, target)
            if query.geodesic_distance < 0.1:
                reason = "goal_reached"
                break
            points = [np.asarray(p) for p in query.points]
            waypoint = next((p for p in points[1:] if np.linalg.norm((p - state.position)[[0, 2]]) > 1e-6), None)
            if waypoint is None:
                raise ShadowUnavailable("fixed_target_no_planar_motion")
            delta = waypoint - state.position
            heading = math.atan2(-float(delta[0]), -float(delta[2]))
            yaw = math.radians(poses[-1][3])
            error = (heading - yaw + math.pi) % (2 * math.pi) - math.pi
            # Rotate first; translation never shortcuts a navmesh corner.
            w = float(np.clip(error / dt, -wmax, wmax))
            v = 0.0 if abs(error) > 1e-4 else min(vmax, float(np.linalg.norm(delta[[0, 2]])) / dt)
            encoded = [
                self.encode(v, self.velocity.lin_vel_range),
                self.encode(w, self.velocity.ang_vel_range),
                self.encode(0, self.velocity.ang_vel_range_camera_pitch),
            ]
            linear, angular, _ = self.action._preprocess_action(*encoded)
            self.action._apply_velocity_action(float(linear[0]), float(angular[0]))
            controls.append([v, w, dt])
            collisions.append(bool(self.adapter._prev_sim_obs["collided"]))
            poses.append(measured_pose(agent.get_state(), self.converter))
            traveled += float(np.linalg.norm(np.asarray(poses[-1][:2]) - poses[-2][:2]))
            if traveled >= length_m:
                reason = "path_length"
                break
        else:
            raise ShadowUnavailable("shadow_budget_exhausted")
        if not controls or traveled <= 1e-7:
            raise ShadowUnavailable("shadow_no_motion")
        return {
            "schema": "hm3d_fixed_goal_shadow_v1",
            "poses_global": poses,
            "controls": controls,
            "collisions": collisions,
            "traveled_m": traveled,
            "requested_length_m": float(length_m),
            "stop_reason": reason,
        }
