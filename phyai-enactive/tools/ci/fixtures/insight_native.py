"""Minimal native boundary for scheduler tests when private submodules are absent.

The fixed-service Grus check uses the real SDK. This substitute only exercises
Enactive's lifecycle, HTTP, queue and publication, never native physics/scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

from enactive.core.common.episode_scheduler_protocol import SchedulerClient, atomic_json
from tools.ci.fixtures.insight_protocol import probe_control, record_event, take_fault


class Record(SimpleNamespace):
    @classmethod
    def model_validate(cls, payload):
        return cls(**payload)

    def model_dump(self, **_kwargs):
        return {key: value.model_dump() if isinstance(value, Record) else value for key, value in vars(self).items()}


@dataclass(frozen=True)
class Sensor:
    name: str = "rgb"
    width: int = 6
    height: int = 4
    params: dict | None = None


@dataclass(frozen=True)
class TaskConfig:
    sensors: tuple = (Sensor(params={}),)
    metadata: dict | None = None
    scoring: object = None


class Episode(Record):
    @classmethod
    def from_dict(cls, payload):
        return cls(episode_id=payload["episode_id"], instruction="Find the door", scene=Record(**payload["scene"]))

    def to_dict(self):
        return self.model_dump()


class Backend:
    def open_scene(self, config):
        self.config = config
        self.scene_loads = [*getattr(self, "scene_loads", []), config]

    def reset(self, episode):
        self.episode_resets = [*getattr(self, "episode_resets", []), episode.episode_id]

    def runtime_attestation(self):
        return Record(backend_id="cpu-fixture", fixture=True)


def run_scored_episode(*, simulator, policy, episode, artifact_dir, adapter_descriptor, vis=None, **_kwargs):
    if os.environ.get("INSIGHT_FIXTURE_FAILURE") == "score":
        raise RuntimeError("fixture scoring error")
    simulator.reset(episode)
    sensor = simulator.config.sensors[0]
    pose = SimpleNamespace(x=10., y=20., z=2., yaw=math.pi / 2)
    policy.reset(episode.instruction, episode_id=episode.episode_id)
    frames = []
    for step in range(300):
        obs = SimpleNamespace(frame_id=step, pose=pose, rgb_views={
            name: np.full((sensor.height, sensor.width, 3), value, np.uint8)
            for value, name in enumerate(("front", "left", "right", "rear"))})
        result = policy.act(obs, episode_id=episode.episode_id, frame_id=step)
        if take_fault(probe_control(), "worker_error", episode.episode_id):
            raise RuntimeError("injected worker execution error")
        frames.append({"step": step, "action": result.action_name})
        if result.action_name == "STOP":
            break
        delta = result.waypoint["waypoints"][0]
        dx, dy = delta["forward_m"], delta["lateral_m"]
        limit = min(1., .25 / max(math.hypot(dx, dy), 1e-9))
        yaw = min(math.pi / 6, max(-math.pi / 6, delta["yaw_rad"]))
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        pose = SimpleNamespace(x=pose.x + limit * (c * dx - s * dy),
                               y=pose.y + limit * (s * dx + c * dy), z=pose.z, yaw=pose.yaw + yaw)
        policy.on_action_executed(action_limited=limit < 1 or yaw != delta["yaw_rad"])
    policy.finish(obs, episode_id=episode.episode_id)
    response = Record(output="policy_stop", metadata={"termination": {"policy_stop": True}})
    result = Record(episode_id=episode.episode_id, status="failed", response=response,
                    metrics={"success": 0., "spl": 0., "distance_to_goal": 2., "path_length": 1.})
    atomic_json(artifact_dir / episode.episode_id / "result.json", result.model_dump())
    atomic_json(artifact_dir / episode.episode_id / "trace.json", {"episode_id": episode.episode_id, "steps": frames})
    return result


def install(monkeypatch=None):
    def register(name, **members):
        for count in range(1, len(name.split(".")) + 1):
            prefix = ".".join(name.split(".")[:count])
            module = ModuleType(prefix)
            module.__path__ = []
            if count == len(name.split(".")):
                vars(module).update(members)
            if prefix not in sys.modules or count == len(name.split(".")):
                if monkeypatch:
                    monkeypatch.setitem(sys.modules, prefix, module)
                else:
                    sys.modules[prefix] = module
    register("insight_bench.contracts", AdapterDescriptor=Record, BenchmarkManifest=Record,
             EpisodeRunResult=Record, RuntimeAttestation=Record)
    register("insight_bench.runner", RunContext=Record, VisOptions=Record)
    register("insight_bench.runners.api", bind_scene_task=lambda config, episode: replace(
                 config, metadata={**config.metadata, "scene_path": episode.scene.asset_path}),
             open_vis_session=lambda context, **kw: None,
             run_scored_episode=run_scored_episode,
             summarize_episode_results=lambda **kw: Record(status="partial", fixture=True))
    register("insight_bench.vln_runtime.episodes", EpisodeSpec=Episode)
    register("insight_bench.vln_runtime.scoring", ScoreManager=lambda config: config)
    register("insight_bench.vln_runtime.suite", get_task_config=lambda name: TaskConfig(metadata={}))
    register("insight_bench.vln_runtime.policy.client", PolicyResponse=Record)


def instrument_backend(backend):
    control = probe_control()
    events = control.get("lifecycle_events")
    if not events:
        return backend
    def wrap(name):
        original = getattr(backend, name)
        def invoke(*args, **kwargs):
            asset = (getattr(getattr(args[0], "terrain", None), "usd_path", None)
                     or (getattr(args[0], "metadata", None) or {}).get("scene_path")) if name == "open_scene" else getattr(backend, "enactive_scene_path", None)
            common = {"method": name, "asset": asset, "worker": os.environ.get("ENACTIVE_SCHEDULER_WORKER"),
                      "generation": os.environ.get("ENACTIVE_SCHEDULER_GENERATION")}
            record_event(events, "lifecycle_start", **common)
            result = original(*args, **kwargs)
            record_event(events, "lifecycle_end", **common)
            return result
        setattr(backend, name, invoke)
    for name in ("open_scene", "reset"):
        wrap(name)
    return backend


def install_worker_faults():
    control = probe_control()
    original = SchedulerClient.complete
    def complete(self, task, row):
        episode_id = task["payload"]["episode_id"]
        if take_fault(control, "before_publish", episode_id):
            os._exit(12)
        if take_fault(control, "after_publish", episode_id):
            request = self.request
            def lost_complete(operation, **payload):
                if operation == "complete":
                    os._exit(13)
                return request(operation, **payload)
            self.request = lost_complete
        return original(self, task, row)
    SchedulerClient.complete = complete
    if control.get("fault", {}).get("kind") == "request_timeout":
        from enactive.evaluation.online import insight_runner as insight_worker
        from functools import partial
        insight_worker.EnactiveServerClient = partial(insight_worker.EnactiveServerClient, timeout=.2)


def main():
    install_worker_faults()
    if "--real" in sys.argv:
        from insight_bench.simulator import isaac
        original = isaac.load_camera_walk_backend
        isaac.load_camera_walk_backend = lambda backend_id: instrument_backend(original(backend_id))
        sys.argv = [sys.argv[0], "run"]
        from enactive.evaluation.online.insight_runner import main as run
        run()
    else:
        install()
        from enactive.evaluation.online.insight_runner import run_worker
        catalog = json.loads(Path(os.environ["ENACTIVE_EVALUATION_CATALOG"]).read_text())
        run_worker(catalog, instrument_backend(Backend()), SchedulerClient.from_environment(),
                   server_url=f"http://127.0.0.1:{os.environ['PORT']}/act", save_snapshots=False)


if __name__ == "__main__":
    main()
