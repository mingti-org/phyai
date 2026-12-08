"""Shared profile-composed manipulation lifecycle for native environment clients."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import sys
from typing import Any, Protocol
import numpy as np

from enactive.core.common.json_utils import require_positive_int
from .base import EpisodeSpec, SimulatorClient, SimulatorClientCapabilities
from .continuous import CONTINUOUS_SCHEMA_VERSION, JOINT_ACTION_FORMAT, JOINT_EXECUTION_SEMANTICS


class ManipulationEnvironmentProfile(Protocol):
    """Task/session contract composed into the shared Manipulation client."""

    name: str
    action_dim: int
    temporal_action_chunks: bool

    def episodes(self) -> list[EpisodeSpec]: ...

    def reset(self, spec: EpisodeSpec) -> dict[str, Any]: ...

    def step(self, actions: list[list[float]]) -> dict[str, Any]: ...

    def decorate_observation(
        self,
        observation: dict[str, Any],
        spec: EpisodeSpec | None,
    ) -> dict[str, Any]: ...

    def termination_info(
        self,
        spec: EpisodeSpec,
        *,
        success: bool,
        action_steps: int,
    ) -> dict[str, Any]: ...

    def diagnostics(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class ManipulationSimulatorClient(SimulatorClient):
    """Drive a registered Manipulation environment profile through the shared client loop."""

    action_execution_semantics = (JOINT_EXECUTION_SEMANTICS,)
    capabilities = SimulatorClientCapabilities(
        action_step_frames=True,
    )
    deliver_stop_response = True

    def __init__(
        self,
        *,
        name: str,
        profile_builders: Mapping[str, Callable[..., ManipulationEnvironmentProfile]],
        env_profile: str,
        env_config: str,
        env_root: str | Path,
        env_python: str | Path,
        env_variant: str = "",
        num_episodes: int = 10,
        trials_per_task: int = 50,
        action_execute_horizon: int | None = None,
        seed: int = 7,
        max_steps: int | None = None,
        perception_resolution: int = 0,
    ) -> None:
        profile_name = str(env_profile or "").strip().lower()
        profile_builder = profile_builders.get(profile_name)
        if profile_builder is None:
            available = ", ".join(sorted(profile_builders))
            raise ValueError(f"Unknown Manipulation env_profile {profile_name!r}; available: {available}")
        self.name = name
        self.env_profile = profile_name
        self.env_config = str(env_config or "").strip()
        self.env_root = Path(env_root).expanduser().resolve()
        raw_python = Path(env_python).expanduser() if str(env_python).strip() else Path(sys.executable)
        # Resolving a virtualenv Python symlink bypasses that environment's site-packages.
        self.env_python = raw_python.absolute() if raw_python.is_absolute() else (Path.cwd() / raw_python).absolute()
        self.num_episodes = int(num_episodes)
        self.trials_per_task = int(trials_per_task)
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        self.seed = int(seed)
        self.max_steps = None if max_steps is None else int(max_steps)
        self.perception_resolution = int(perception_resolution)
        if self.num_episodes == 0 or self.num_episodes < -1:
            raise ValueError("Manipulation num_episodes must be positive or -1 for all episodes")
        if self.trials_per_task <= 0:
            raise ValueError("Manipulation trials_per_task must be positive")
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("Manipulation action_execute_horizon must be positive")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("Manipulation max_steps override must be positive")
        if self.perception_resolution < 0:
            raise ValueError("Manipulation perception_resolution must be non-negative")
        self._profile: ManipulationEnvironmentProfile = profile_builder(
            env_root=self.env_root,
            env_python=self.env_python,
            env_variant=str(env_variant),
            env_config=self.env_config,
            num_episodes=self.num_episodes,
            trials_per_task=self.trials_per_task,
            # This value only sizes the worker's conservative /act-call budget;
            # the response carries the actual server-resolved execution prefix.
            execute_horizon=self.chunk_execute_horizon or 1,
            seed=self.seed,
            max_steps=self.max_steps,
            perception_resolution=self.perception_resolution,
        )
        self.capabilities = SimulatorClientCapabilities(
            action_step_frames=True,
            episode_reset=callable(getattr(self._profile, "next_episode", None)),
            temporal_action_chunks=self._profile.temporal_action_chunks,
            post_action_observation=True,
            native_action_receipts=bool(getattr(self._profile, "native_action_receipts", False)),
        )
        self._last_execution_trace: dict[str, Any] = {}
        self._observation: dict[str, Any] | None = None
        self._current_spec: EpisodeSpec | None = None
        self._done = False
        self._success = False
        self._action_steps = 0
        self._render_frames: list[np.ndarray] = []
        self._awaiting_harness_finish = False
        self._instruction_provider = None
        self._instruction_revision = 0
        self._interactive_instruction = ""
        self._interactive_episode_id = ""

    @property
    def action_dim(self) -> int:
        return self._profile.action_dim

    def episodes(self) -> list[EpisodeSpec]:
        specs = self._profile.episodes()
        for spec in specs:
            spec.extra.setdefault("backend", self.name)
        return specs

    def reset(self, spec: EpisodeSpec) -> None:
        response = self._profile.reset(spec)
        self._current_spec = spec
        self._observation = dict(response["observation"])
        self._done = False
        self._success = False
        self._action_steps = 0
        self._render_frames.clear()
        self._last_execution_trace = {}
        self._awaiting_harness_finish = False
        self._interactive_instruction = ""
        self._interactive_episode_id = ""

    def set_instruction_provider(self, getter) -> None:
        """Use the shared dashboard instruction field for interactive task control."""

        self._instruction_provider = getter

    def _poll_instruction(self) -> None:
        if self._instruction_provider is None:
            return
        text, revision = self._instruction_provider()
        revision = int(revision)
        if revision == self._instruction_revision:
            return
        normalized = str(text or "").strip()
        if normalized and self._done and self._current_spec is not None:
            info = self.reset_episode(self._current_spec)
            if not info.get("ok"):
                raise RuntimeError(str(info.get("error") or info.get("message") or "Episode reset failed"))
        self._instruction_revision = revision
        self._interactive_instruction = normalized if revision > 0 else ""
        base_episode_id = (
            self._current_spec.episode_id if self._current_spec is not None else f"{self.env_profile}_interactive"
        )
        self._interactive_episode_id = f"{base_episode_id}:cmd-{revision:06d}" if self._interactive_instruction else ""

    def get_observation(self) -> dict[str, Any]:
        if self._observation is None:
            raise RuntimeError("Manipulation observation requested before reset")
        self._poll_instruction()
        observation = self._profile.decorate_observation(
            self._observation,
            self._current_spec,
        )
        observation["interactive_instruction"] = bool(self._interactive_instruction)
        if self._interactive_instruction:
            observation["instruction"] = self._interactive_instruction
            observation["episode_id"] = self._interactive_episode_id
        return observation

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Keep dashboard-only geometry out of the canonical policy request."""

        prepared = super().prepare_observation_for_act(obs)
        prepared.pop("manipulation_scene", None)
        return prepared

    def available_scenes(self) -> list[dict[str, str]]:
        available = getattr(self._profile, "available_scenes", None)
        return list(available()) if callable(available) else []

    def switch_scene(self, spec: EpisodeSpec, target_task_id: str) -> dict[str, Any]:
        del spec
        select = getattr(self._profile, "select_scene", None)
        if not callable(select):
            return {
                "ok": False,
                "message": f"Manipulation profile {self.env_profile!r} does not support scene selection",
            }
        selected, info = select(target_task_id)
        if selected is not None:
            previous = self._current_spec
            try:
                self.reset(selected)
            except Exception as exc:  # noqa: BLE001 - dashboard scene control must remain recoverable
                recovered = False
                recovery_error = ""
                if previous is not None:
                    try:
                        self.reset(previous)
                        recovered = True
                    except Exception as recovery_exc:  # noqa: BLE001
                        recovery_error = str(recovery_exc)
                return {
                    "ok": False,
                    "recovered": recovered,
                    "message": f"scene switch to task {target_task_id} failed",
                    "error": str(exc),
                    "recovery_error": recovery_error,
                    "task_id": str(previous.extra.get("task_id", "")) if recovered and previous else "",
                }
        return info

    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:
        next_episode = getattr(self._profile, "next_episode", None)
        if not callable(next_episode):
            return super().reset_episode(spec)
        current = self._current_spec or spec
        selected, info = next_episode(current)
        if selected is not None:
            self.reset(selected)
        return info

    def apply_actions(self, result: dict[str, Any]) -> None:
        if bool(result.get("stop", False)):
            status = result.get("high_policy_arguments", {}).get("status", "success")
            mode = result.get("high_policy_debug", {}).get("completion_mode", "environment")
            if status not in {"success", "failure"}:
                raise ValueError("Harness finish requires status success or failure")
            authority = (self._observation or {}).get("completion_authority", "environment")
            if status == "success" and mode == "environment" and authority == "environment" and not self._success:
                raise ValueError("Manipulation Harness VLA STOP requires the environment success predicate")
            self._done = True
            self._awaiting_harness_finish = False
            return
        if self._current_spec is None:
            raise RuntimeError("Manipulation action requested before reset")
        control_event = result.get("control_event")
        if isinstance(control_event, dict) and control_event.get("type") == "manipulation_primitive":
            name = str(control_event.get("name") or "")
            arguments = control_event.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise ValueError("manipulation primitive arguments must be a mapping")
            execute_primitive = getattr(self._profile, "execute_primitive", None)
            if not callable(execute_primitive):
                raise ValueError(f"Manipulation profile {self.env_profile!r} does not support analytic primitives")
            response = execute_primitive(name, arguments)
            self._apply_worker_response(response, harness_active=True)
            return
        self._execute_joint_chunk(result, subchunk=False)

    def _execute_joint_chunk(self, result: dict[str, Any], *, subchunk: bool) -> None:
        actions, execute_horizon = self._joint_action_chunk(result, subchunk=subchunk)
        response = self._profile.step(actions[:execute_horizon].tolist())
        self._apply_worker_response(response, harness_active=bool(result.get("high_policy_active", False)))

    def commit_action_slice(
        self, result: dict[str, Any], *, start: int, count: int, policy_call_complete: bool,
    ) -> tuple[dict[str, Any], np.ndarray]:
        actions, _ = self._joint_action_chunk(result)
        return super().commit_action_slice(
            {**result, "continuous_action": actions}, start=start, count=count,
            policy_call_complete=policy_call_complete,
        )

    def execute_committed_action_slice(self, result: dict[str, Any]) -> None:
        if not result.get("_enactive_committed_action_slice"):
            raise ValueError("temporal action slice must be committed before execution")
        if self._current_spec is None:
            raise RuntimeError("Manipulation action requested before reset")
        self._execute_joint_chunk(result, subchunk=True)

    def _joint_action_chunk(self, result: dict[str, Any], *, subchunk: bool = False) -> tuple[np.ndarray, int]:
        event = result.get("control_event")
        if result.get("stop") or (isinstance(event, dict) and event.get("type") == "manipulation_primitive"):
            raise ValueError("STOP and primitive responses cannot be executed as joint action chunks")
        if result.get("schema_version") != CONTINUOUS_SCHEMA_VERSION:
            raise ValueError(
                f"Manipulation requires schema_version={CONTINUOUS_SCHEMA_VERSION}, got {result.get('schema_version')!r}"
            )
        if result.get("execution_semantics") != JOINT_EXECUTION_SEMANTICS:
            raise ValueError(f"Manipulation requires execution_semantics={JOINT_EXECUTION_SEMANTICS!r}")
        if result.get("action_reference_frame") != "robot":
            raise ValueError("Manipulation joint actions require action_reference_frame=robot")
        if result.get("action_format") != JOINT_ACTION_FORMAT:
            raise ValueError(f"Manipulation requires action_format={JOINT_ACTION_FORMAT!r}")
        horizon = require_positive_int(result.get("action_horizon"), field="action_horizon")
        width = require_positive_int(result.get("valid_action_dim"), field="valid_action_dim")
        if width != self.action_dim:
            raise ValueError(f"Manipulation requires valid_action_dim={self.action_dim}, got {width}")
        actions = np.asarray(result.get("continuous_action"), dtype=np.float32)
        if actions.shape != (horizon, width) or not np.all(np.isfinite(actions)):
            raise ValueError(
                f"Manipulation joint actions must be finite with declared shape {(horizon, width)}, got {actions.shape}"
            )
        execute_horizon = require_positive_int(result.get("chunk_execute_horizon"), field="chunk_execute_horizon")
        if execute_horizon > horizon:
            raise ValueError(
                "Manipulation chunk_execute_horizon must select a non-empty action prefix: "
                f"horizon={horizon}, execute={execute_horizon}"
            )
        if (
            self.chunk_execute_horizon is not None
            and execute_horizon != self.chunk_execute_horizon
            and not subchunk
        ):
            raise ValueError(
                "Manipulation policy response did not honor the configured "
                "action_execute_horizon: "
                f"expected {self.chunk_execute_horizon}, got {execute_horizon}"
            )
        return actions, execute_horizon

    def _apply_worker_response(
        self,
        response: dict[str, Any],
        *,
        harness_active: bool,
    ) -> None:
        self._last_execution_trace = dict(response.get("debug_execution_trace") or response.get("execution") or {})
        self._observation = dict(response["observation"])
        self._success = bool(response["success"])
        worker_done = bool(response["done"])
        self._awaiting_harness_finish = bool(harness_active and self._success)
        self._done = bool(worker_done and not self._awaiting_harness_finish)
        self._action_steps = int(response["action_steps"])
        self._render_frames.extend(np.asarray(frame, dtype=np.uint8) for frame in response["frames"])

    def is_done(self) -> bool:
        return self._done

    def termination_info(self) -> dict[str, Any]:
        if self._current_spec is None:
            return {}
        return self._profile.termination_info(
            self._current_spec,
            success=self._success,
            action_steps=self._action_steps,
        )

    def drain_render_frames(self) -> list[np.ndarray]:
        frames = self._render_frames
        self._render_frames = []
        return frames

    def drain_debug_execution_trace(self) -> dict[str, Any]:
        trace = self._last_execution_trace
        self._last_execution_trace = {}
        return trace

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            "env_profile": self.env_profile,
            **self._profile.diagnostics(),
            "action_execute_horizon": (
                self.chunk_execute_horizon
                if self.chunk_execute_horizon is not None
                else "auto_half"
            ),
            "env_max_steps": self.max_steps,
            "env_perception_resolution": self.perception_resolution,
            "official_policy_client": False,
        }

    def close(self) -> None:
        self._profile.close()


def build_profile_client(
    *,
    name: str,
    profile_builders: Mapping[str, Callable[..., ManipulationEnvironmentProfile]],
    **options: Any,
) -> ManipulationSimulatorClient:
    """Compose a native profile into the shared client from backend deploy options."""

    return ManipulationSimulatorClient(
        name=name,
        profile_builders=profile_builders,
        env_profile=str(options.get("env_profile", "")),
        env_variant=str(options.get("env_variant", "")),
        env_config=str(options.get("env_config", "")),
        env_root=str(options.get("env_root", "")),
        env_python=str(options.get("env_python", "")),
        num_episodes=int(options.get("num_episodes", 10)),
        trials_per_task=int(options.get("trials_per_task", 50)),
        action_execute_horizon=(
            int(options["action_execute_horizon"])
            if options.get("action_execute_horizon") is not None
            else None
        ),
        seed=int(options.get("env_seed", 7)),
        max_steps=(int(options["env_max_steps"]) if options.get("env_max_steps") is not None else None),
        perception_resolution=int(options.get("env_perception_resolution", 0)),
    )
