"""Cobot episode collection using the shared robot gateway and dashboard."""

from __future__ import annotations

from collections.abc import Mapping
import math
import threading
import time
import uuid
from typing import Any

import numpy as np

from enactive.runtime.simulator.agx_cobot.gateway_client import AgxCobotGatewayClient


class CobotRLEnvironment:
    def __init__(self, config):
        self.config = dict(config)
        self.mock = self.config.get("mode", "gateway") == "mock"
        self.instruction = self.config["instruction"]
        self.max_steps = int(self.config.get("max_episode_steps", 300))
        self.motion_enabled = bool(self.config.get("motion_enabled", False))
        self.source = "vla"
        self.episode_id = self.steps = 0
        self.label = None
        self.awaiting_label = False
        self.ready_for_episode = True
        self._receipt_reliable = True
        self.recorder = None
        self._last_executed_action = None
        self.active = False
        self._closed = threading.Event()
        self._control_results = {}
        self._state_lock = threading.RLock()
        self._status = {
            "episode_id": 0,
            "steps": 0,
            "source": "vla",
            "phase": "ready",
            "running": False,
            "fixture": self.mock,
            "proprio": [0.0] * 14,
        }
        self.client = None
        self._requires_forward_evidence = False
        self.dashboard = None
        self._panel_thread = None
        self._starting = False
        self._cancel_start = False
        self._start_thread = None
        self._mock_state = np.zeros(14, dtype=np.float32)
        random = np.random.default_rng(int(self.config.get("seed", 1234)))
        self._mock_views = {
            name: random.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            for name in ("base", "left_wrist", "right_wrist")
        }
        if not self.mock:
            self.client = AgxCobotGatewayClient(
                self.config["gateway_url"], timeout=self.config.get("request_timeout", 15.0)
            )
            health = self.client.health()
            self._requires_forward_evidence = bool(health.get("controller_kind"))
            expected = self.config.get("contract_identity")
            if not expected or any(health.get(key) != value for key, value in expected.items()):
                raise RuntimeError("Gateway protocol, robot configuration or calibration identity differs")
            if bool(health.get("motion_enabled", False)) != self.motion_enabled:
                raise RuntimeError("Training and gateway motion flags disagree")
            self.client.claim()
        port = int(self.config.get("dashboard_port", 0))
        try:
            if port:
                from enactive.runtime.client.dashboard import Dashboard

                self.dashboard = Dashboard(
                    port=port,
                    host="127.0.0.1",
                    instruction=self.instruction,
                    autostart=False,
                    server_url=self.config.get("gateway_url", "mock"),
                )
                self.dashboard.set_operator_control_handler(self.control)
                self.dashboard.set_training_status(self._status)
                self.dashboard.start()
        except Exception:  # noqa: BLE001 - release the claimed session if dashboard startup fails
            if self.dashboard is not None:
                self.dashboard.stop()
            if self.client is not None:
                self.client.release()
            raise
        if self.client is not None or self.dashboard is not None:
            self._panel_thread = threading.Thread(target=self._refresh_panel, daemon=True)
            self._panel_thread.start()

    def _refresh_panel(self):
        while not self._closed.is_set():
            try:
                if self.client is not None:
                    status = self.client.status()
                    self.update_status(
                        episode_id=status["episode_id"],
                        resetting=status.get("resetting", False),
                        hardware_ready=status.get("hardware_ready", False),
                        message=str(status.get("hardware_error") or "").splitlines()[-1]
                        if status.get("hardware_error")
                        else "",
                    )
                    if self.dashboard is not None:
                        values = self.client.frames()
                        canonical = self.client.canonical_observation(values, self.instruction)
                        views = canonical["rgb_views"]
                        self.update_status(proprio=canonical["proprio_state"].tolist())
                else:
                    views = self._mock_views
                    self.update_status(proprio=self._mock_state.tolist())
                if self.dashboard is not None:
                    from enactive.runtime.simulator.agx_cobot.client import cobot_dashboard_scene

                    state = canonical["proprio_state"] if self.client is not None else self._mock_state
                    display_views = {"front": views["base"], "left": views["left_wrist"], "right": views["right_wrist"]}
                    self.dashboard.update_live_views(
                        display_views,
                        pose=None,
                        instruction=self.instruction,
                        meta={
                            "backend": "agx_cobot",
                            "episode_id": str(self.episode_id),
                            "manipulation_scene": cobot_dashboard_scene(state),
                        },
                    )
                    self.dashboard.set_server_status(True)
            except (OSError, RuntimeError, KeyError, ValueError) as error:
                if self.dashboard is not None:
                    self.dashboard.set_server_status(False, str(error))
            self._closed.wait(0.25)

    def update_status(self, **values):
        with self._state_lock:
            self._status.update(values)
            if self.dashboard is not None:
                self.dashboard.set_training_status(self._status)

    def _start_episode_async(self):
        try:
            if not self._cancel_start and not self._closed.is_set():
                self.client.start_episode()
            if self._cancel_start or self._closed.is_set():
                self.client.request("/v1/hold", {})
        except (OSError, RuntimeError, ValueError) as error:
            self.update_status(message=str(error), phase="ready")
        finally:
            with self._state_lock:
                self._starting = False
            self.update_status(starting=False)

    def control(self, body):
        action = str(body.get("action", ""))
        request_id = str(body.get("request_id", ""))
        if (
            not request_id
            and self.config.get("accept_sync_notifications", False)
            and self._requires_forward_evidence
            and action in {"intervention:policy", "intervention:hold"}
        ):
            # External notices are diagnostic; only controller segment evidence owns motion.
            with self._state_lock:
                self.update_status(
                    sync_notice=action.removeprefix("intervention:"),
                    sync_notices=self._status.get("sync_notices", 0) + 1,
                    sync_notice_monotonic=time.monotonic(),
                )
            return {"ok": True, "notification": action}
        if not request_id:
            raise ValueError("Each control requires a request_id")
        # State locking never encloses a slow bring-up or physical confirmation.
        # Stop remains callable while another request is waiting for hardware.
        current = self.client.status() if self.client is not None else self._status
        episode = int(current["episode_id"])
        with self._state_lock:
            if request_id in self._control_results:
                previous_action, response = self._control_results[request_id]
                if previous_action != action:
                    raise ValueError("Control request_id reused with a different action")
                return response
            if int(body.get("episode_id", -1)) != episode:
                raise ValueError("This control belongs to an older episode; refresh the panel")
            if action == "actor":
                if not self.active or self.config.get("rollout_mode") != "train":
                    raise ValueError("Actor switching requires an active RLT episode")
                self.source = "actor"
                self.update_status(actor_requested=True)
            elif action == "start":
                if self.client is None:
                    raise ValueError("Mock episodes start automatically")
                if self._starting or not self.ready_for_episode or self.awaiting_label or current.get("resetting"):
                    raise ValueError("Finish labeling, training and reset before starting")
                if current.get("hardware_error") and not current.get("enable_confirmation_failed"):
                    raise ValueError(str(current["hardware_error"]))
                self._starting = True
                self.update_status(starting=True, phase="starting")
                self._cancel_start = False
                self.source = "vla"
            elif action in {"success", "failure", "discard"}:
                if not self.active and not self.awaiting_label:
                    raise ValueError("No episode is awaiting an operator outcome")
                if self.label is not None:
                    raise ValueError("Outcome already recorded")
                self.label = action
                self.active = False
                self.update_status(running=False, phase="awaiting_label")
            elif action == "stop":
                self._cancel_start = True
                self.active = False
                self.update_status(
                    running=False, phase="awaiting_label" if self.ready_for_episode is False else "ready"
                )
            elif action == "episode_reset":
                if not self.ready_for_episode or self.awaiting_label or self.active:
                    raise ValueError("Finish the current episode before resetting")
            else:
                raise ValueError("Unsupported training control")
            response = {"ok": True, "action": action, "request_id": request_id}
            self._control_results[request_id] = (action, response)
            if len(self._control_results) > 256:
                self._control_results.pop(next(iter(self._control_results)))
        try:
            if action == "start":
                self._start_thread = threading.Thread(target=self._start_episode_async, daemon=True)
                self._start_thread.start()
            elif action == "episode_reset":
                if self.client is not None:
                    self.client.request("/v1/reset", {"request_id": request_id})
                else:
                    self._mock_state.fill(0)
            elif action in {"success", "failure", "discard", "stop"}:
                if self.client is not None:
                    self.client.request("/v1/hold", {})
        except (OSError, RuntimeError, ValueError):
            with self._state_lock:
                self._control_results.pop(request_id, None)
            raise
        return response

    def _mock_observation(self):
        return {
            "instruction": self.instruction,
            "rgb_views": self._mock_views,
            "proprio_state": self._mock_state.copy(),
            "episode_id": self.episode_id,
        }

    def observe(self):
        if self.mock:
            return self._mock_observation()
        values = self.client.observation()
        return self.client.canonical_observation(values, self.instruction)

    def begin_episode(self):
        self.label = None
        self.awaiting_label = False
        self._receipt_reliable = True
        self.source = "vla"
        if self.mock:
            self.episode_id += 1
            self.steps = 0
            self._last_executed_action = None
            self.active = True
            self._mock_state.fill(0)
            self.update_status(
                episode_id=self.episode_id, steps=0, running=True, phase="running", actor_requested=False
            )
            return self._mock_observation()
        while not self._closed.is_set():
            status = self.client.status()
            if status.get("restart_required") or (
                status.get("hardware_error") and not status.get("enable_confirmation_failed")
            ):
                # A latched hardware fault must block motion, not destroy the
                # operator UI and the learner while waiting for the next round.
                self.update_status(
                    phase="failed",
                    running=False,
                    hardware_ready=False,
                    message=status.get("hardware_error") or "Gateway requires restart",
                )
                self._closed.wait(0.1)
                continue
            if status.get("enable_confirmation_failed"):
                self.update_status(phase="ready", running=False, message=status["hardware_error"])
                self._closed.wait(0.1)
                continue
            if status.get("episode_active") and status.get("hardware_ready"):
                self.episode_id = int(status["episode_id"])
                self.steps = 0
                self._last_executed_action = None
                self.active = True
                self.update_status(
                    episode_id=self.episode_id, steps=0, running=True, phase="running", actor_requested=False
                )
                return self.observe()
            # The environment is the sole event consumer, including draining a
            # previous session's terminal outcome before a fresh operator start.
            if status.get("pending_event"):
                self.client.observation()
            self._closed.wait(0.1)
        return None

    def execute(self, actions, *, source, policy_version):
        actions = np.asarray(actions, dtype=np.float32)
        if self._last_executed_action is not None and len(actions):
            limit = float(self.config.get("action_continuity_max_delta", 0.5))
            if np.max(np.abs(actions[0] - self._last_executed_action)) > limit:
                self.finish_episode("action_continuity")
                return {
                    "actions": np.empty((0, 14), dtype=np.float32),
                    "rewards": np.empty(0),
                    "late_reward": 0.0,
                    "terminated": False,
                    "truncated": True,
                    "reason": "action_continuity",
                    "episode_id": self.episode_id,
                    "observation": self.observe(),
                    "requested_actions": [],
                    "robot_targets": [],
                    "clipped_steps": 0,
                    "q_eligible": False,
                    "q_reason": "action_continuity",
                }
        executed, rewards, robot_targets = [], [], []
        terminal = truncated = False
        reason = ""
        late_reward = 0.0
        observation = values = None
        step_evidence, handover = [], None
        for action in actions[: max(0, self.max_steps - self.steps)]:
            if not self.active or self._closed.is_set():
                truncated, reason = True, "shutdown"
                break
            if self.mock:
                self._mock_state = action.copy()
                executed.append(action.copy())
                robot_targets.append(action.copy())
                rewards.append(0.0)
                self.steps += 1
                observation = self._mock_observation()
            else:
                status = self.client.status()
                if int(status["episode_id"]) != self.episode_id:
                    raise RuntimeError("Episode changed during action execution")
                if not status.get("episode_active"):
                    values = self.client.observation()
                    observation = self.client.canonical_observation(values, self.instruction)
                    late_reward = float(values.get("reward", 0))
                    reason = str(values.get("event_type", "interrupted"))
                    terminal = reason in {"success", "failure"}
                    truncated = not terminal
                    break
                receipt = self.client.execute(action, self.episode_id, str(uuid.uuid4()))
                if receipt.get("paused"):
                    handover = {
                        "reason": str(receipt.get("pause_reason", "")),
                        "evidence": list(receipt.get("forward_evidence") or []),
                        "control": dict(receipt.get("control") or {}),
                    }
                    break
                step_evidence.extend(receipt.get("forward_evidence") or [])
                if not receipt.get("accepted") or int(receipt.get("executed_steps", 0)) != 1:
                    raise RuntimeError("Missing physical execution acknowledgement")
                actual = np.asarray(receipt["executed_action"], dtype=np.float32)
                if actual.shape != (14,) or not np.isfinite(actual).all():
                    raise RuntimeError("Invalid actual-action receipt")
                executed.append(actual)
                robot_targets.append(np.asarray(receipt["executed_target"], dtype=np.float32))
                self.steps += 1
                values = self.client.observation()
                observation = self.client.canonical_observation(values, self.instruction)
                rewards.append(float(values.get("reward", 0)))
                if bool(values.get("terminated", False)):
                    reason = str(values.get("event_type", "failure"))
                    terminal = reason in {"success", "failure"}
                    truncated = not terminal
                    break
        if self.steps >= self.max_steps and not (terminal or truncated):
            if self.mock:
                truncated, reason = True, "time_limit"
                self.label = str(self.config.get("mock_outcome", "success"))
            else:
                self.client.request("/v1/hold", {})
                values = self.client.observation()
                observation = self.client.canonical_observation(values, self.instruction)
                truncated, reason = True, "time_limit"
        if executed:
            self._last_executed_action = np.asarray(executed[-1]).copy()
        if handover is not None:
            self._last_executed_action = None
            observation = None
            if not (terminal or truncated):
                self.update_status(handover=handover["reason"], message="Human control: " + handover["reason"])
                resumed = self._wait_for_model_control()
                if resumed is not True:
                    truncated, reason = True, resumed
                else:
                    self.update_status(handover="", message="Model control resumed")
        if late_reward and rewards:
            rewards[-1] += late_reward
            late_reward = 0.0
        if terminal or truncated:
            self.active = False
        if observation is None:
            observation = self.observe()
            values = None
        if self.recorder is not None:
            self.recorder.record(observation, self.steps, source)
        self.update_status(
            steps=self.steps,
            source=source,
            running=self.active,
            episode_id=self.episode_id,
            policy_version=policy_version,
            message=reason,
        )
        if self._requires_forward_evidence or step_evidence or handover:
            control = values.get("observation_control") if values is not None else None
            sync = self._sync_summary(step_evidence, handover, len(executed), control)
        else:
            # Every non-mock step above has an accepted, finite execution ACK.
            eligible = bool(executed) and (not truncated or reason == "time_limit")
            sync = {
                "q_eligible": eligible,
                "q_reason": ("mock_execution" if self.mock else "confirmed_execution_ack")
                if eligible
                else (reason or "no_confirmed_steps"),
            }
        if self.mock and executed and self.config.get("rollout_mode") == "train":
            self.source = "actor"
        return {
            **sync,
            "actions": np.asarray(executed, dtype=np.float32).reshape(-1, 14),
            "requested_actions": actions[: len(executed)].tolist(),
            "robot_targets": np.asarray(robot_targets).reshape(-1, 14).tolist(),
            "clipped_steps": int(
                np.any(np.abs(np.asarray(executed).reshape(-1, 14) - actions[: len(executed)]) > 1e-5, axis=-1).sum()
            ),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "late_reward": late_reward,
            "terminated": terminal,
            "truncated": truncated,
            "reason": reason,
            "episode_id": self.episode_id,
            "observation": observation,
        }

    def _wait_for_model_control(self):
        """Block until the model demonstrably owns the arms again.  Returns True, or the reason it gave up.

        Evidence only: a FRESH read-only control snapshot saying `model`, seen twice in a row on the same local
        segment (so a flickering hand-over does not resume early).  Nothing is published while waiting, and the
        wait ends at once if the operator ends the episode or the environment closes.
        """
        max_wait = self.config.get("handover_max_wait_s")
        # A human may hold the arms for as long as they like, but losing sight of who owns them (stale heartbeat,
        # unreadable snapshot, sync gone) is a fault, not a long takeover: it gets its own, shorter limit so it
        # can never hide behind "human control" on the panel.
        lost_limit = float(self.config.get("control_lost_max_s", 10.0))
        max_age = float(self.config.get("handover_snapshot_max_age_s", 1.0))
        started = lost_since = time.monotonic()
        streak, last_index = 0, None
        while True:
            if self._closed.is_set():
                return "shutdown"
            if not self.active:
                return "operator_ended_episode"
            now = time.monotonic()
            if max_wait is not None and now - started > float(max_wait):
                return "handover_timeout"
            try:
                snapshot = self.client.control() if self.client is not None else {"available": False}
            except (OSError, RuntimeError, ValueError):
                snapshot = {"available": False}
            control = snapshot.get("control") or {}
            age = float(snapshot.get("age_s", float("inf")))
            fresh = snapshot.get("available") is True and math.isfinite(age) and 0 <= age <= max_age
            known = fresh and control.get("fresh") is True and control.get("owner") in ("model", "human", "idle")
            if known:
                lost_since = now
            elif now - lost_since > lost_limit:
                return "control_lost"
            if (
                fresh
                and control.get("owner") == "model"
                and control.get("fresh") is True
                and type(control.get("local_index")) is int
            ):
                same = last_index is None or control.get("local_index") == last_index
                streak = streak + 1 if same else 1
                last_index = control.get("local_index")
                if streak >= 2:
                    return True
            else:
                streak, last_index = 0, None
            self._closed.wait(0.1)

    def _sync_summary(self, step_evidence, handover, executed_count, observation_control):
        """Evidence for the whole chunk, and whether it may be a critic transition (it may not if cut off)."""
        from enactive.runtime.simulator.agx_cobot.sync_contract import chunk_q_eligibility, observation_control_verdict

        evidence = list(step_evidence)
        if handover is not None:
            evidence.extend(handover["evidence"])
        if handover is not None:
            eligible, why = False, "handover:" + handover["reason"]
        elif len(step_evidence) != executed_count:
            eligible, why = False, "missing_step_evidence"
        else:
            eligible, why = chunk_q_eligibility(evidence)
            if eligible:
                eligible, why = observation_control_verdict(evidence, observation_control)
        return {
            "forward_evidence": evidence,
            "q_eligible": bool(eligible),
            "q_reason": why,
            "handover": None
            if handover is None
            else {"reason": handover["reason"], "executed_steps": executed_count, "control": handover["control"]},
        }

    def finish_episode(self, reason):
        if self.client is not None and self.active:
            self.client.request("/v1/hold", {})
        self.active = False
        self.update_status(running=False, message=reason)

    def await_outcome(self):
        self.active = False
        self.awaiting_label = True
        self.update_status(running=False, phase="awaiting_label", awaiting_label=True)
        while self.label is None and not self._closed.wait(0.1):
            pass
        return self.label

    def complete_label(self):
        self.label = None
        self.awaiting_label = False
        self.ready_for_episode = False
        self.update_status(awaiting_label=False, phase="updating", running=False)

    def set_ready(self, **status):
        self.ready_for_episode = True
        self.update_status(phase="ready", **status)

    def complete_episode(self, episode_id: str) -> None:
        """Physical episodes advance through the operator's existing reset controls."""

    @staticmethod
    def check_execution(
        actions: np.ndarray,
        proprio: np.ndarray,
        previous_targets: list,
        encoding: dict[str, Any],
        limits: dict[str, Any],
    ) -> dict[str, Any]:
        return check_actor_execution(actions, proprio, previous_targets, encoding, limits)

    def snapshot_state(self) -> dict[str, Any]:
        return {"reset_target": self.client.status().get("reset_target") if self.client else [0.0] * 14}

    def restore_state(self, state: dict[str, Any]) -> None:
        if self.client and state["reset_target"] is not None:
            self.client.request("/v1/reset/target", {"target": state["reset_target"]})

    def close(self):
        self._closed.set()
        try:
            if self.client is not None:
                status = self.client.status()
                if status.get("episode_active"):
                    self.client.event("safety_stop", int(status["episode_id"]))
                    self.client.observation()
                self.client.request("/v1/hold", {})
                deadline = time.monotonic() + self.client.timeout
                while time.monotonic() < deadline:
                    status = self.client.status()
                    if (
                        not status["starting_worker"]
                        and not status["stopping_worker"]
                        and status["motion_state"] != "confirming"
                    ):
                        break
                    time.sleep(0.05)
                self.client.release()
        finally:
            if self._panel_thread is not None:
                self._panel_thread.join(timeout=2.0)
            if self.dashboard is not None:
                self.dashboard.stop()


EXECUTION_LIMITS = (
    "max_joint_step_rad",
    "max_gripper_step_m",
    "max_joint_second_diff_rad",
    "max_gripper_second_diff_m",
    "max_joint_anchor_error_rad",
    "max_gripper_anchor_error_m",
)


def validate_execution_guard(spec: Mapping[str, Any]) -> None:
    if (
        not isinstance(spec, Mapping)
        or set(spec) != set(EXECUTION_LIMITS)
        or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in spec.values())
    ):
        raise ValueError("Actor execution guard requires six explicit positive physical limits")


def check_actor_execution(
    actions: np.ndarray, proprio: np.ndarray, previous_targets: list, encoding: dict, spec: dict
) -> dict:
    validate_execution_guard(spec)
    actions, proprio = np.asarray(actions, dtype=np.float64), np.asarray(proprio, dtype=np.float64)
    joint = np.asarray(encoding["delta_mask"], dtype=bool)
    previous = np.asarray(previous_targets, dtype=np.float64).reshape(-1, len(joint))[-2:]
    if (
        actions.ndim != 2
        or actions.shape[1] != len(joint)
        or not len(actions)
        or proprio.shape != (len(joint),)
        or not joint.any()
        or joint.all()
        or not all(np.isfinite(x).all() for x in (actions, proprio, previous))
    ):
        raise ValueError("Invalid actor execution targets or observation")
    targets = actions * np.asarray(encoding["source_to_robot_scale"]) + np.asarray(encoding["source_to_robot_offset"])
    # Previous targets are real execution receipts, not unexecuted predictions.
    prefix = previous if len(previous) else proprio[None]
    sequence = np.concatenate((prefix, targets))
    steps = np.diff(sequence, axis=0)[len(prefix) - 1 :]
    second = np.diff(sequence, n=2, axis=0)
    metrics = {}
    for name, axes, unit in [("joint", joint, "rad"), ("gripper", ~joint, "m")]:
        metrics[f"max_{name}_step_{unit}"] = float(np.abs(steps[:, axes]).max())
        metrics[f"max_{name}_second_diff_{unit}"] = float(np.abs(second[:, axes]).max()) if len(second) else 0.0
        metrics[f"max_{name}_anchor_error_{unit}"] = float(np.abs(targets[0, axes] - proprio[axes]).max())
    checks = {key: math.isfinite(value) and value <= float(spec[key]) for key, value in metrics.items()}
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "scope": "sampled targets; nominal sequence differences, not measured velocity or acceleration",
    }
