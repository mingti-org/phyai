"""Explicit CPU-only native probe: python .../probe_hm3d_shadow_native.py NAVMESH."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS


def main():
    import habitat_sim
    from habitat.config.default_structured_configs import VelocityControlActionConfig
    from habitat.tasks.nav.nav import VelocityAction

    root = Path(__file__).resolve().parents[2]

    def load(name):
        spec = importlib.util.spec_from_file_location(name, root / "enactive/runtime/simulator" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    worker, shadow = load("hm3d_worker"), load("hm3d_shadow")

    class Action(worker.FixedCameraPitch, worker.SlidingVelocityAction, VelocityAction):
        pass

    def config(sliding):
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id = "NONE"
        cfg.create_renderer = False
        cfg.enable_physics = False
        cfg.allow_sliding = sliding
        return habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration()])

    pf = habitat_sim.PathFinder()
    assert pf.load_nav_mesh(sys.argv[1])
    pf.seed(19)
    pairs = []
    for _ in range(100):
        start, goal = pf.get_random_navigable_point(), pf.get_random_navigable_point()
        query = habitat_sim.ShortestPath()
        query.requested_start = start
        query.requested_end = goal
        if pf.find_path(query) and 2 < query.geodesic_distance < 8:
            pairs.append((start, goal))
        if len(pairs) == 3:
            break
    assert pairs
    velocity = VelocityControlActionConfig()
    for sliding in (False, True):
        teacher = shadow.HM3DShadowTeacher(
            NS(create_sim_config=lambda _, sliding=sliding: config(sliding), pathfinder=pf),
            Action,
            velocity,
            worker.habitat_pose_to_se2,
            worker.encode_velocity,
        )
        live = habitat_sim.Simulator(config(sliding))
        live.pathfinder = pf
        adapter = shadow._NativeSimAdapter(live)
        action = Action(sim=adapter, config=velocity)
        try:
            for start, goal in pairs:
                state = habitat_sim.AgentState()
                state.position = start
                live.get_agent(0).set_state(state)
                before = shadow.measured_pose(live.get_agent(0).get_state(), worker.habitat_pose_to_se2)
                rollout = teacher.rollout(live.get_agent(0).get_state(), goal, 1.5)
                shadow.assert_pose_matches(
                    before, shadow.measured_pose(live.get_agent(0).get_state(), worker.habitat_pose_to_se2)
                )
                for control, expected in zip(rollout["controls"], rollout["poses_global"][1:]):
                    v, w, dt = control
                    lin, ang, _ = action._preprocess_action(
                        worker.encode_velocity(v, velocity.lin_vel_range),
                        worker.encode_velocity(w, velocity.ang_vel_range),
                        worker.encode_velocity(0, velocity.ang_vel_range_camera_pitch),
                    )
                    action._apply_velocity_action(float(lin[0]), float(ang[0]), time_step=dt)
                    shadow.assert_pose_matches(
                        expected, shadow.measured_pose(live.get_agent(0).get_state(), worker.habitat_pose_to_se2)
                    )
                print("PASS", "sliding", sliding, "ticks", len(rollout["controls"]), "traveled", rollout["traveled_m"])
        finally:
            live.close()
            teacher.close()


if __name__ == "__main__":
    main()
