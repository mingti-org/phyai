"""LIBERO environment profile for the shared MuJoCo simulator client."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from ..base import EpisodeSpec
from ..native_worker import NativeWorkerProcess


LIBERO_SPATIAL_GUIDANCE = (
    "LIBERO benchmark left/right follow the named workspace regions, not the mirrored policy image: "
    "task-left = -world-y = canonical agentview image-right; task-right = +world-y = canonical "
    "agentview image-left. This fixed image relation applies only to agentview; re-ground wrist "
    "pixels because the wrist camera rotates with the end effector. Classify the scene frame from "
    "initial proprioceptive eef z before choosing any target z: about 0.68 means the living-room "
    "table (table z about 0.43, clean EEF floor about 0.44), about 1.17 means the kitchen table "
    "(table z about 0.90, clean EEF floor about 0.91), and about 0.26 means the low object table "
    "(table z about 0.0). These heights are sanity bounds, never object coordinates; derive live "
    "XYZ from RGB-D. Do not impose a fixed +/-0.30 m analytic workspace: official LIBERO tasks can "
    "require farther camera-grounded targets. Treat final_dist_m > 0.02 or converged=false as a failed "
    "move: retreat/re-localize before set_gripper, release, or contact."
)


def _libero_runtime_tmp_root() -> Path:
    root = Path.cwd() / "outputs" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    return root


class _LiberoWorkerProcess(NativeWorkerProcess):
    """Isolated native Pipe RPC for the isolated legacy LIBERO runtime."""

    def __init__(
        self,
        *,
        python: Path,
        libero_root: Path,
        variant: str,
        suite: str,
        num_episodes: int,
        trials_per_task: int,
        execute_horizon: int,
        seed: int,
        max_steps: int | None = None,
        perception_resolution: int = 0,
    ) -> None:
        if not python.is_file():
            raise FileNotFoundError(f"MuJoCo environment Python does not exist: {python}")
        package_root = (
            libero_root / "liberopro" / "liberopro" if variant == "pro" else libero_root / "libero" / "libero"
        )
        required = ("bddl_files", "init_files", "assets")
        missing = [name for name in required if not (package_root / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"LIBERO environment root is missing {missing!r} under {package_root}")

        self._config_dir = tempfile.TemporaryDirectory(
            prefix="enactive-libero-config-",
            dir=_libero_runtime_tmp_root(),
        )
        config_dir = Path(self._config_dir.name)
        datasets = config_dir / "datasets_unused"
        datasets.mkdir()
        (config_dir / "config.yaml").write_text(
            json.dumps(
                {
                    "benchmark_root": str(package_root),
                    "bddl_files": str(package_root / "bddl_files"),
                    "init_states": str(package_root / "init_files"),
                    "datasets": str(datasets),
                    "assets": str(package_root / "assets"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        worker = Path(__file__).with_name("libero_worker.py")
        environment = os.environ.copy()
        environment.update(
            {
                "LIBERO_CONFIG_PATH": str(config_dir),
                "LIBERO_RUNTIME_VARIANT": variant,
                "MUJOCO_GL": environment.get("MUJOCO_GL", "egl"),
                "PYOPENGL_PLATFORM": environment.get("PYOPENGL_PLATFORM", "egl"),
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": str(libero_root)
                + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
            }
        )
        command = [
            str(python),
            str(worker),
            "--suite",
            suite,
            "--variant",
            variant,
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
            command.extend(["--max-steps", str(max_steps)])
        super().__init__(
            python,
            {},
            worker_script=worker,
            worker_args=tuple(command[2:]),
            cwd=libero_root,
            environment=environment,
        )

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._config_dir.cleanup()


class LiberoEnvironmentProfile:
    """Own LIBERO worker lifecycle, episode metadata, and task controls."""

    name = "libero"
    action_dim = 7
    temporal_action_chunks = True
    native_action_receipts = True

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
        worker_factory: Callable[..., Any] = _LiberoWorkerProcess,
    ) -> None:
        self.variant = str(env_variant or "standard").strip().lower()
        if self.variant not in {"standard", "pro"}:
            raise ValueError("LIBERO env_variant must be 'standard' or 'pro'")
        self.suite = str(env_config or "libero_spatial").strip().lower()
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
        self._worker_has_reset = False
        self._specs: list[EpisodeSpec] = []

    def episodes(self) -> list[EpisodeSpec]:
        self._ensure_worker()
        return list(self._specs)

    def reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        # LIBERO flat init states do not restore randomized model fixture poses.
        # Match a fresh episode even when the caller keeps this profile alive.
        previous_specs = self._specs
        if self._worker is not None and self._worker_has_reset:
            self._discard_worker(self._worker)
        worker = self._ensure_worker()
        try:
            if previous_specs and self._catalogue_identity(self._specs) != self._catalogue_identity(previous_specs):
                raise RuntimeError("LIBERO episode catalogue changed between resets")
            result = worker.request(
                {
                    "command": "reset",
                    "episode_id": spec.episode_id,
                    "task_id": int(spec.extra["task_id"]),
                    "trial_index": int(spec.extra["trial_index"]),
                }
            )
            self._worker_has_reset = True
            return result
        except Exception:
            self._discard_worker(worker)
            if previous_specs:
                self._specs = previous_specs
            raise

    @staticmethod
    def _catalogue_identity(specs: list[EpisodeSpec]) -> list[tuple]:
        # Clients may decorate extra with transport fields such as backend.
        # Compare only the catalogue fields owned by this profile.
        keys = ("task_type", "split", "task_id", "trial_index", "max_steps", "max_act_calls")
        return [
            (spec.episode_id, spec.instruction, spec.scene_id, tuple(spec.extra[key] for key in keys)) for spec in specs
        ]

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
        decorated["high_policy_spatial_guidance"] = LIBERO_SPATIAL_GUIDANCE
        if spec is not None:
            decorated["benchmark_task_id"] = str(spec.extra.get("task_id", ""))
            decorated["benchmark_trial_index"] = int(spec.extra.get("trial_index", 0))
            decorated["max_steps"] = int(spec.extra["max_steps"])
            decorated["max_act_calls"] = int(spec.extra["max_act_calls"])
        return decorated

    def available_scenes(self) -> list[dict[str, str]]:
        scenes: list[dict[str, str]] = []
        seen: set[str] = set()
        for spec in self.episodes():
            task_id = str(spec.extra.get("task_id", ""))
            if not task_id or task_id in seen:
                continue
            seen.add(task_id)
            scenes.append(
                {
                    "task_id": task_id,
                    "scene_id": spec.scene_id,
                    "scene_ref": spec.instruction,
                }
            )
        return scenes

    def select_scene(self, target_task_id: str) -> tuple[EpisodeSpec | None, dict[str, Any]]:
        target = str(target_task_id).strip()
        selected = next(
            (candidate for candidate in self.episodes() if str(candidate.extra.get("task_id", "")) == target),
            None,
        )
        if selected is None:
            return None, {"ok": False, "message": f"unknown LIBERO task id: {target!r}"}
        return selected, {
            "ok": True,
            "message": f"selected LIBERO task {target}: {selected.instruction}",
            "task_id": target,
            "episode_id": selected.episode_id,
            "instruction": selected.instruction,
        }

    def next_episode(self, current: EpisodeSpec | None) -> tuple[EpisodeSpec | None, dict[str, Any]]:
        if current is None:
            return None, {"ok": False, "message": "LIBERO episode is not initialized"}
        task_id = int(current.extra["task_id"])
        candidates = [candidate for candidate in self.episodes() if int(candidate.extra.get("task_id", -1)) == task_id]
        if not candidates:
            return None, {"ok": False, "message": f"LIBERO task {task_id} has no trials"}
        current_trial = int(current.extra.get("trial_index", -1))
        selected = next(
            (candidate for candidate in candidates if int(candidate.extra.get("trial_index", -1)) > current_trial),
            candidates[0],
        )
        return selected, {
            "ok": True,
            "message": (f"reset LIBERO task {task_id} to trial {int(selected.extra.get('trial_index', 0))}"),
            "task_id": str(task_id),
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
            "suite": self.suite,
            "action_steps": int(action_steps),
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "env_variant": self.variant,
            "env_config": self.suite,
            "env_root": str(self.env_root),
            "env_python": str(self.env_python),
        }

    def close(self) -> None:
        if self._worker is not None:
            try:
                self._worker.close()
            finally:
                self._worker = None
                self._worker_has_reset = False

    def _discard_worker(self, worker: Any) -> None:
        if self._worker is not worker:
            return
        try:
            worker.close()
        except Exception:
            pass
        finally:
            self._worker = None
            self._worker_has_reset = False

    def _ensure_worker(self) -> Any:
        if self._worker is not None:
            return self._worker
        self._worker = self._worker_factory(
            python=self.env_python,
            libero_root=self.env_root,
            variant=self.variant,
            suite=self.suite,
            num_episodes=self.num_episodes,
            trials_per_task=self.trials_per_task,
            execute_horizon=self.execute_horizon,
            seed=self.seed,
            max_steps=self.max_steps,
            perception_resolution=self.perception_resolution,
        )
        previous_specs = self._specs
        try:
            raw_episodes = self._worker.hello.get("episodes")
            if not isinstance(raw_episodes, list) or not raw_episodes:
                unavailable = self._worker.hello.get("unavailable_tasks", [])
                raise RuntimeError(f"LIBERO worker did not expose any valid episodes: {unavailable}")
            self._specs = [
                EpisodeSpec(
                    episode_id=str(item["episode_id"]),
                    instruction=str(item["instruction"]),
                    scene_id=str(item["scene_id"]),
                    extra={
                        "task_type": "libero_pro" if self.variant == "pro" else self.name,
                        "split": str(item["split"]),
                        "task_id": int(item["task_id"]),
                        "trial_index": int(item["trial_index"]),
                        "max_steps": int(item["max_steps"]),
                        "max_act_calls": int(item["max_act_calls"]),
                    },
                )
                for item in raw_episodes
            ]
        except Exception:
            self._discard_worker(self._worker)
            self._specs = previous_specs
            raise
        return self._worker


def build_libero_environment_profile(**options: Any) -> LiberoEnvironmentProfile:
    return LiberoEnvironmentProfile(**options)


__all__ = ["LiberoEnvironmentProfile", "build_libero_environment_profile"]
