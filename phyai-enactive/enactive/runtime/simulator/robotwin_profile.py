"""Isolated RoboTwin runtime profile used by the RoboTwin simulator client."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any

from .base import EpisodeSpec
from .native_worker import NativeWorkerProcess



def _worker_environment(robotwin_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment.update(
        {
            "ROBOTWIN_PATH": str(robotwin_root),
            "ASSETS_PATH": str(robotwin_root),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(robotwin_root)
            + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
        }
    )
    return environment


def _start_robotwin_worker(
    *,
    python: Path,
    robotwin_root: Path,
    task_name: str,
    config_name: str,
    num_episodes: int,
    trials_per_task: int,
    execute_horizon: int,
    seed: int,
    planner_backend: str,
    max_steps: int | None = None,
) -> NativeWorkerProcess:
    """Start RoboTwin with its native interpreter, arguments and environment."""

    if not python.is_file():
        raise FileNotFoundError(f"RoboTwin Python does not exist: {python}")
    if not (robotwin_root / "robotwin" / "envs" / "vector_env.py").is_file():
        raise FileNotFoundError(f"RoboTwin runtime is missing under {robotwin_root}")
    if not (robotwin_root / "task_config" / f"{config_name}.yml").is_file():
        raise FileNotFoundError(f"RoboTwin task config does not exist: {config_name!r}")

    worker = Path(__file__).with_name("robotwin_worker.py")
    worker_args = [
        "--robotwin-root",
        str(robotwin_root),
        "--task-name",
        task_name,
        "--config-name",
        config_name,
        "--num-episodes",
        str(num_episodes),
        "--trials-per-task",
        str(trials_per_task),
        "--execute-horizon",
        str(execute_horizon),
        "--seed",
        str(seed),
        "--planner-backend",
        planner_backend,
    ]
    if max_steps is not None:
        worker_args.extend(["--max-steps", str(max_steps)])
    return NativeWorkerProcess(
        python, {}, worker_script=worker, worker_args=tuple(worker_args),
        cwd=robotwin_root, environment=_worker_environment(robotwin_root),
    )


class RobotTwinEnvironmentProfile:
    """Own the RoboTwin worker lifecycle and benchmark episode catalog."""

    name = "robotwin"
    action_dim = 14
    temporal_action_chunks = False

    def __init__(
        self,
        *,
        env_root: Path,
        env_python: Path,
        env_config: str,
        env_variant: str,
        perception_resolution: int,
        num_episodes: int,
        trials_per_task: int,
        execute_horizon: int,
        seed: int,
        max_steps: int | None = None,
        worker_factory: Callable[..., Any] = _start_robotwin_worker,
    ) -> None:
        if num_episodes == 0 or num_episodes < -1:
            raise ValueError("RoboTwin num_episodes must be positive or -1 for all trials")
        if trials_per_task <= 0:
            raise ValueError("RoboTwin trials_per_task must be positive")
        if execute_horizon <= 0:
            raise ValueError("RoboTwin execute_horizon must be positive")
        if max_steps is not None and max_steps <= 0:
            raise ValueError("RoboTwin max_steps must be positive")
        if perception_resolution:
            raise ValueError("RoboTwin uses native calibrated camera resolutions")
        if not env_config.strip() or not env_variant.strip():
            raise ValueError("RoboTwin requires explicit env_config task and env_variant task configuration")

        self.env_root = Path(env_root)
        self.env_python = Path(env_python)
        self.task_name = str(env_config)
        self.config_name = str(env_variant)
        self.execute_horizon = int(execute_horizon)
        self.seed = int(seed)
        self.planner_backend = "mplib"
        self.max_steps = max_steps
        self._worker = worker_factory(
            python=self.env_python,
            robotwin_root=self.env_root,
            task_name=self.task_name,
            config_name=self.config_name,
            num_episodes=int(num_episodes),
            trials_per_task=int(trials_per_task),
            execute_horizon=self.execute_horizon,
            seed=self.seed,
            planner_backend=self.planner_backend,
            max_steps=self.max_steps,
        )
        raw_episodes = self._worker.hello.get("episodes")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            raise RuntimeError("RoboTwin worker did not expose any episodes")
        self._episodes = [
            EpisodeSpec(
                episode_id=str(item["episode_id"]),
                instruction=str(item.get("instruction") or ""),
                scene_id=str(item.get("scene_id") or self.task_name),
                extra=dict(item.get("extra") or {}),
            )
            for item in raw_episodes
        ]

    def episodes(self) -> list[EpisodeSpec]:
        return list(self._episodes)

    def reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        return self._worker.request(
            {
                "command": "reset",
                "episode_id": spec.episode_id,
                "seed": int(spec.extra["seed"]),
                "trial": int(spec.extra["trial"]),
            }
        )

    @staticmethod
    def _response(response: dict[str, Any]) -> dict[str, Any]:
        observation = response["observation"]
        return {
            **response,
            "success": bool(observation["task_success"]),
            "done": bool(observation["terminated"] or observation["truncated"]),
            "action_steps": int(observation["take_action_cnt"]),
            "frames": response.get("frames", [observation["rgb"]]),
        }

    def decorate_observation(self, observation, spec):
        result = dict(observation)
        if spec is not None:
            result["benchmark_instruction"] = spec.instruction
            result["max_act_calls"] = int(spec.extra["max_act_calls"])
        return result

    def termination_info(self, spec, *, success, action_steps):
        return {
            "reason": "success" if success else "max_steps",
            "success": success, "action_steps": action_steps,
            "task_name": self.task_name, "config_name": self.config_name,
            "episode_id": spec.episode_id, "seed": spec.extra["seed"],
        }

    def step(self, actions: list[list[float]]) -> dict[str, Any]:
        return self._response(self._worker.request({"command": "step", "actions": actions}))

    def execute_primitive(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._response(self._worker.request({"command": "primitive", "name": name, "arguments": arguments}))

    def backprojection_check(self) -> dict[str, Any]:
        return self._worker.request({"command": "backprojection_check"})

    def diagnostics(self) -> dict[str, Any]:
        return {
            "robotwin_root": str(self.env_root),
            "robotwin_python": str(self.env_python),
            "robotwin_task": self.task_name,
            "robotwin_config": self.config_name,
            "robotwin_planner_backend": self.planner_backend,
            "robotwin_worker_isolated": True,
        }

    def close(self) -> None:
        self._worker.close()


def build_robotwin_environment_profile(**options):
    return RobotTwinEnvironmentProfile(**options)
