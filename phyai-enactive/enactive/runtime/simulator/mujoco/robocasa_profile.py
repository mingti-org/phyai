"""RoboCasa environment profile for the shared MuJoCo simulator client."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any

from ..base import EpisodeSpec
from ..native_worker import NativeWorkerProcess


def _start_robocasa_worker(
    *,
    python: Path,
    robocasa_root: Path,
    task_name: str,
    split: str,
    num_episodes: int,
    trials_per_task: int,
    execute_horizon: int,
    seed: int,
    max_steps: int | None = None,
    perception_resolution: int = 0,
) -> NativeWorkerProcess:
    """Start RoboCasa with its native interpreter, arguments and environment."""

    if not python.is_file():
        raise FileNotFoundError(f"MuJoCo environment Python does not exist: {python}")
    if not robocasa_root.is_dir():
        raise FileNotFoundError(f"RoboCasa root does not exist: {robocasa_root}")
    package_root = robocasa_root / "robocasa"
    if not package_root.is_dir():
        raise FileNotFoundError(f"RoboCasa package root does not exist: {package_root}")

    worker = Path(__file__).with_name("robocasa_worker.py")
    environment = os.environ.copy()
    environment.update(
        {
            "MUJOCO_GL": environment.get("MUJOCO_GL", "egl"),
            "PYOPENGL_PLATFORM": environment.get("PYOPENGL_PLATFORM", "egl"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(robocasa_root)
            + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
        }
    )
    worker_args = [
        "--task-name",
        task_name,
        "--split",
        split,
        "--num-episodes",
        str(num_episodes),
        "--trials-per-task",
        str(trials_per_task),
        "--execute-horizon",
        str(execute_horizon),
        "--seed",
        str(seed),
        "--perception-resolution",
        str(perception_resolution),
    ]
    if max_steps is not None:
        worker_args.extend(["--max-steps", str(max_steps)])
    return NativeWorkerProcess(
        python, {}, worker_script=worker, worker_args=tuple(worker_args),
        cwd=robocasa_root, environment=environment,
    )


class RoboCasaEnvironmentProfile:
    """Own RoboCasa worker lifecycle and expose reset observations."""

    name = "robocasa"
    action_dim = 12
    temporal_action_chunks = False

    def __init__(
        self,
        *,
        env_root: Path,
        env_python: Path,
        env_variant: str,
        env_config: str,
        num_episodes: int,
        trials_per_task: int,
        execute_horizon: int,
        seed: int,
        max_steps: int | None,
        perception_resolution: int,
        worker_factory: Callable[..., Any] = _start_robocasa_worker,
    ) -> None:
        self.task_name = str(env_config).strip()
        if not self.task_name:
            raise ValueError("RoboCasa requires an explicit env_config task name")
        self.split = str(env_variant or "target").strip()
        if self.split not in {"pretrain", "target", "all", "none"}:
            raise ValueError("RoboCasa env_variant must be pretrain, target, all, or none")
        self.env_root = Path(env_root)
        self.env_python = Path(env_python)
        self.num_episodes = int(num_episodes)
        self.trials_per_task = int(trials_per_task)
        self.execute_horizon = int(execute_horizon)
        self.seed = int(seed)
        self.max_steps = max_steps
        self.perception_resolution = int(perception_resolution)
        self._worker_factory = worker_factory
        self._worker: Any | None = None
        self._specs: list[EpisodeSpec] = []

    def episodes(self) -> list[EpisodeSpec]:
        self._ensure_worker()
        return list(self._specs)

    def reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        worker = self._ensure_worker()
        try:
            return worker.request(
                {
                    "command": "reset",
                    "episode_id": spec.episode_id,
                    "task_id": int(spec.extra["task_id"]),
                    "trial_index": int(spec.extra["trial_index"]),
                    "seed": int(spec.extra["seed"]),
                }
            )
        except Exception:
            self._discard_worker(worker)
            raise

    def step(self, actions: list[list[float]]) -> dict[str, Any]:
        return self._ensure_worker().request({"command": "step", "actions": actions})

    def execute_primitive(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._ensure_worker().request({"command": "primitive", "name": name, "arguments": arguments})

    def decorate_observation(
        self,
        observation: dict[str, Any],
        spec: EpisodeSpec | None,
    ) -> dict[str, Any]:
        decorated = dict(observation)
        decorated["benchmark_instruction"] = str(
            spec.instruction if spec is not None else decorated.get("instruction", "")
        )
        if spec is not None:
            decorated["benchmark_task_id"] = int(spec.extra.get("task_id", 0))
            decorated["benchmark_trial_index"] = int(spec.extra.get("trial_index", 0))
            decorated["benchmark_seed"] = int(spec.extra.get("seed", self.seed))
            decorated["max_steps"] = int(spec.extra["max_steps"])
            decorated["max_act_calls"] = int(spec.extra["max_act_calls"])
        return decorated

    def available_scenes(self) -> list[dict[str, str]]:
        return [
            {
                "task_id": "0",
                "scene_id": self.task_name,
                "scene_ref": self.task_name,
            }
        ]

    def select_scene(self, target_task_id: str) -> tuple[EpisodeSpec | None, dict[str, Any]]:
        target = str(target_task_id).strip()
        if target not in {"", "0", self.task_name}:
            return None, {"ok": False, "message": f"unknown RoboCasa task id: {target!r}"}
        selected = self.episodes()[0]
        return selected, {
            "ok": True,
            "message": f"selected RoboCasa task {self.task_name}",
            "task_id": "0",
            "episode_id": selected.episode_id,
            "instruction": selected.instruction,
        }

    def next_episode(self, current: EpisodeSpec | None) -> tuple[EpisodeSpec | None, dict[str, Any]]:
        specs = self.episodes()
        if not specs:
            return None, {"ok": False, "message": "RoboCasa has no episodes"}
        if current is None:
            selected = specs[0]
        else:
            current_trial = int(current.extra.get("trial_index", -1))
            selected = next(
                (candidate for candidate in specs if int(candidate.extra.get("trial_index", -1)) > current_trial),
                specs[0],
            )
        return selected, {
            "ok": True,
            "message": (
                f"reset RoboCasa task {self.task_name} to seed {int(selected.extra.get('seed', self.seed))}"
            ),
            "task_id": "0",
            "episode_id": selected.episode_id,
            "instruction": selected.instruction,
        }

    def termination_info(
        self,
        spec: EpisodeSpec,
        *,
        success: bool,
        action_steps: int,
    ) -> dict[str, Any]:
        return {
            "reason": "success" if success else "max_steps",
            "success": success,
            "task_id": int(spec.extra["task_id"]),
            "trial_index": int(spec.extra["trial_index"]),
            "seed": int(spec.extra["seed"]),
            "suite": "robocasa365",
            "task_name": self.task_name,
            "split": self.split,
            "action_steps": int(action_steps),
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "env_variant": self.split,
            "env_config": self.task_name,
            "env_root": str(self.env_root),
            "env_python": str(self.env_python),
        }

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def _discard_worker(self, worker: Any) -> None:
        if self._worker is not worker:
            return
        try:
            worker.close()
        except Exception:
            pass
        finally:
            self._worker = None

    def _ensure_worker(self) -> Any:
        if self._worker is not None:
            return self._worker
        self._worker = self._worker_factory(
            python=self.env_python,
            robocasa_root=self.env_root,
            task_name=self.task_name,
            split=self.split,
            num_episodes=self.num_episodes,
            trials_per_task=self.trials_per_task,
            execute_horizon=self.execute_horizon,
            seed=self.seed,
            max_steps=self.max_steps,
            perception_resolution=self.perception_resolution,
        )
        raw_episodes = self._worker.hello.get("episodes")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            worker = self._worker
            self._discard_worker(worker)
            raise RuntimeError("RoboCasa worker did not expose any valid episodes")
        self._specs = [
            EpisodeSpec(
                episode_id=str(item["episode_id"]),
                instruction=str(item["instruction"]),
                scene_id=str(item["scene_id"]),
                extra={
                    "task_type": self.name,
                    "split": str(item["split"]),
                    "task_id": int(item["task_id"]),
                    "task_name": str(item["task_name"]),
                    "trial_index": int(item["trial_index"]),
                    "seed": int(item["seed"]),
                    "max_steps": int(item["max_steps"]),
                    "max_act_calls": int(item["max_act_calls"]),
                },
            )
            for item in raw_episodes
        ]
        return self._worker


def build_robocasa_environment_profile(**options: Any) -> RoboCasaEnvironmentProfile:
    return RoboCasaEnvironmentProfile(**options)


__all__ = ["RoboCasaEnvironmentProfile", "build_robocasa_environment_profile"]
