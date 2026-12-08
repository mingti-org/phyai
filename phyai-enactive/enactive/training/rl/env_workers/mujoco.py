"""Automatic RLT episodes using the ordinary MuJoCo simulator client."""

from __future__ import annotations

from typing import Any

import numpy as np

from enactive.runtime.simulator.continuous import joint_action_response_fields
from enactive.runtime.simulator.mujoco.client import build_simulator_client


class MuJoCoRLEnvironment:
    """Keep native control inputs, measured proprioception and success distinct."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.action_dim = int(config["action_dim"])
        self.proprio_dim = int(config["proprio_dim"])
        self.max_steps = int(config["max_episode_steps"])
        self.source = "actor" if config["rollout_mode"] == "train" else "vla"
        self.active = False
        self.ready_for_episode = True
        self.recorder = None
        self.label = None
        self.steps = 0
        self._cursor = 0
        self._repeat = bool(config.get("repeat_episodes", False))
        self._observation_ready = False
        self._status: dict[str, Any] = {}
        self.client = self._new_client()
        try:
            if not self.client.capabilities.native_action_receipts:
                raise ValueError("MuJoCo RLT requires a native profile with confirmed action receipts")
            self._episodes = self.client.episodes()
            if not self._episodes:
                raise ValueError("Native simulator episode catalogue is empty")
            if self.client.action_dim != self.action_dim:
                raise ValueError("Native simulator and checkpoint action dimensions differ")
        except Exception:
            self.client.close()
            raise

    def _new_client(self) -> Any:
        cfg = self.config
        return build_simulator_client(
            env_profile=cfg["env_profile"],
            env_config=cfg["env_config"],
            env_root=cfg["env_root"],
            env_python=cfg["env_python"],
            env_variant=cfg.get("env_variant", ""),
            num_episodes=cfg["num_episodes"],
            trials_per_task=cfg["trials_per_task"],
            env_seed=cfg["seed"],
            env_max_steps=self.max_steps,
            action_execute_horizon=cfg["chunk_size"],
        )

    def update_status(self, **values: Any) -> None:
        self._status.update(values)

    def observe(self) -> dict[str, Any]:
        if not self._observation_ready:
            self.client.reset(self._episodes[0])
            self._observation_ready = True
        observation = self.client.get_observation()
        if self._repeat:
            observation = {**observation, "training_episode_sequence": max(self._cursor - 1, 0)}
        proprio = np.asarray(observation["proprio_state"], dtype=np.float32)
        if proprio.shape != (self.proprio_dim,) or not np.isfinite(proprio).all():
            raise ValueError("Native proprioception differs from env.mujoco.proprio_dim")
        return observation

    def begin_episode(self) -> dict[str, Any] | None:
        if not self._repeat and self._cursor >= len(self._episodes):
            return None
        # Each fixed initial state starts with a fresh SDK RNG, including after
        # recovery. A preceding episode must not change the next episode's reset.
        if self._cursor:
            self.client.close()
            self.client = self._new_client()
        self.client.reset(self._episodes[self._cursor % len(self._episodes)])
        self._observation_ready = True
        self._cursor += 1
        self.steps = 0
        self.active = True
        self.label = None
        self.update_status(phase="running", episode_index=self._cursor - 1)
        return self.observe()

    def execute(self, actions: Any, *, source: str, policy_version: int) -> dict[str, Any]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not np.isfinite(actions).all():
            raise ValueError("Native RLT actions must be finite [horizon, action_dim] commands")
        fields = joint_action_response_fields(
            actions, execute_horizon=int(self.config["chunk_size"]), consumer="MuJoCo RLT",
        )
        self.client.apply_actions({**fields, "stop": False})
        observation = self.observe()
        trace = self.client.drain_debug_execution_trace()
        executed = np.asarray(trace.get("actions", []), dtype=np.float32).reshape(-1, self.action_dim)
        count = int(observation["step_id"]) - self.steps
        if (
            trace.get("kind") != "native_action_input_v1"
            or trace.get("action_semantics") != "native_action_input"
            or trace.get("episode_id") != observation["episode_id"]
            or not 0 < count <= len(actions)
            or len(executed) != count
            or trace["action_steps_before"] != self.steps
            or trace["action_steps_after"] != int(observation["step_id"])
            or not np.array_equal(executed, actions[:count])
        ):
            raise RuntimeError("Native simulator did not confirm the executed action prefix")
        self.steps += count
        done = self.client.is_done()
        success = bool(observation["task_success"])
        if trace["done"] != done or trace["success"] != success:
            raise RuntimeError("Native execution receipt and observed outcome differ")
        if done:
            self.active = False
            self.label = "success" if success else "failure"
        if self.recorder is not None:
            self.recorder.record(observation, self.steps, source)
        # Native frames are already represented by the shared episode recorder.
        self.client.drain_render_frames()
        self.update_status(steps=self.steps, running=self.active, source=source, policy_version=policy_version)
        return {
            "actions": executed,
            # These are native controller inputs, not measured joint targets.
            "robot_targets": executed.tolist(),
            "terminated": done and success,
            "truncated": done and not success,
            "observation": observation,
            "q_eligible": True,
            "q_reason": "confirmed_native_steps",
            "forward_evidence": [trace],
        }

    def finish_episode(self, reason: str) -> None:
        self.active = False
        self.label = "discard"
        self.update_status(phase="failed", message=reason)

    def await_outcome(self) -> str:
        # A process interrupted before native completion has no reliable label.
        return self.label or "discard"

    def complete_label(self) -> None:
        self.label = None
        self.ready_for_episode = False

    def complete_episode(self, episode_id: str, *, sequence: int | None = None) -> None:
        # A finalized journal can be newer than the last three-worker snapshot.
        # Reconcile its catalogue position before collecting or saving again.
        if self._repeat:
            if type(sequence) is not int or sequence < 0:
                raise ValueError("Repeated episodes require their journal sequence")
            if self._episodes[sequence % len(self._episodes)].episode_id != episode_id:
                raise ValueError("Repeated episode identity differs from its catalogue sequence")
            if sequence > self._cursor:
                raise ValueError("Finalized episode skips an uncollected catalogue position")
            self._cursor = max(self._cursor, sequence + 1)
            return
        for index, spec in enumerate(self._episodes):
            if spec.episode_id == episode_id:
                self._cursor = max(self._cursor, index + 1)
                return
        raise ValueError("Finalized native episode is absent from the current catalogue")

    def set_ready(self, **status: Any) -> None:
        self.ready_for_episode = True
        self.update_status(phase="ready", **status)

    def snapshot_state(self) -> dict[str, Any]:
        return {
            **({"repeat_episodes": True} if self._repeat else {}),
            "next_episode": self._cursor,
            "episode_ids": [spec.episode_id for spec in self._episodes],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if state["episode_ids"] != [spec.episode_id for spec in self._episodes]:
            raise ValueError("Native episode catalogue differs from the RLT snapshot")
        if bool(state.get("repeat_episodes", False)) != self._repeat:
            raise ValueError("Native episode repeat contract differs from the RLT snapshot")
        cursor = state["next_episode"]
        if type(cursor) is not int or cursor < 0 or (not self._repeat and cursor > len(self._episodes)):
            raise ValueError("Native episode cursor is invalid")
        self._cursor = cursor

    def close(self) -> None:
        self.active = False
        self.client.close()
