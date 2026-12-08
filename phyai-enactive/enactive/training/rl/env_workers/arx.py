"""Stage 2 episodes on the resident ARX executor's authenticated lease."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
import uuid

import numpy as np

from enactive.data.dagger.arx_recording import RECORDING_HZ
from enactive.runtime.simulator.arx import ARX_ACTION_DIM, ARX_ARMS, ARX_CAMERA_VIEWS
from enactive.runtime.simulator.arx_rlt import ArxRLTRequestError, RLTControlSuperseded
from enactive.training.rl.backends.arx import OUTCOMES, executor_health_error
from enactive.training.rl.common.rlt_arx_replay import measured_step_positions
from enactive.training.rl.common.rlt_phase_rtc import (
    PHASE_ACTIONS,
    RTCPrefixSuperseded,
    require_executor_phase_capabilities,
)
from enactive.training.rl.common.rlt_schedule import validate_vla_warmup


_SENSOR_KEYS = tuple(f"image:{view}" for view in ARX_CAMERA_VIEWS) + tuple(f"joint:{arm}" for arm in ARX_ARMS)
_EXECUTOR_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError)
_ACTOR_PENDING = {
    "waiting_replay_seed": "Actor is waiting for replay warmup",
    "actor_not_eligible": "Actor is waiting for the required Critic updates",
    "policy_unsynced": "Actor is waiting for policy synchronization",
    "training_paused": "Actor control is paused",
}


class _ArxPrefixSuperseded(RLTControlSuperseded, RTCPrefixSuperseded):
    """Preserve the native supersession for local callers of the RTC adapter."""


def _is_timestamp(value):
    return type(value) in (int, float) and math.isfinite(value)


def _joint_rows(value):
    rows = np.asarray(value, dtype=np.float32)
    if rows.shape == (0,):
        rows = rows.reshape(0, ARX_ACTION_DIM)
    if rows.ndim != 2 or rows.shape[1] != ARX_ACTION_DIM or not np.isfinite(rows).all():
        raise ValueError("ARX actions and targets must contain 14 finite joint positions per step")
    return rows


def _fresh_terminal_observation(proof, raw, *, owner="model"):
    if not isinstance(proof, dict) or not isinstance(raw, dict):
        return False
    sensors = proof.get("sensor_received_at")
    if not isinstance(sensors, list) or len(sensors) != len(_SENSOR_KEYS):
        return False
    barrier = "handback_completed_at" if owner == "human" else "last_execution_completed_at"
    names = ("requested_at", "captured_at", barrier, "end_requested_at", "age_limit_s", "skew_limit_s")
    values = [proof.get(key) for key in names]
    if not all(_is_timestamp(value) for value in [*values, *sensors]):
        return False
    requested, captured, completed, ended, age, skew = values
    stamps = raw.get("sensor_timestamps")
    return (
        0 < age <= 0.2
        and 0 < skew <= 0.05
        and requested >= max(completed, ended)
        and min(sensors) > requested
        and captured >= max(sensors)
        and captured - min(sensors) <= age
        and max(sensors) - min(sensors) <= skew
        and raw.get("observation_captured_at") == captured
        and raw.get("observation_requested_at", requested) == requested
        and isinstance(stamps, dict)
        and [stamps.get(key) for key in _SENSOR_KEYS] == sensors
    )


class ArxRLEnvironment:
    def __init__(self, config):
        self.config = dict(config)
        self.mock = config.get("mode") == "mock"
        self.instruction = config["instruction"]
        self.motion_enabled = config.get("motion_enabled", False)
        self.rollout_mode = config.get("rollout_mode", "observe")
        self.read_only = self.rollout_mode == "observe" or (not self.mock and not self.motion_enabled)
        self.chunk_size = int(config["chunk_size"])
        self.max_steps = int(config.get("max_episode_steps", 1200))
        self.timeout = float(config.get("request_timeout", 30.0))
        self.vla_warmup = validate_vla_warmup(config)
        self.phased_replay = config.get("phased_replay")
        self.stage2_active = False
        self.stage2_segment_id = self.phase_epoch = self.insertion_start_step = 0
        self._phase_pending = self.stage2_outcome = None
        self._insertion_sealing = False
        if type(self.motion_enabled) is not bool or (
            self.motion_enabled and (self.mock or self.rollout_mode == "observe")
        ):
            raise ValueError("ARX motion requires an explicit live vla or train session")

        self.source = "vla"
        self.episode_id = self.steps = 0
        self.active = self.awaiting_label = self.ready_for_episode = False
        self.label = self.recorder = None
        self.client = self.dashboard = None
        self.lease_claimed = False
        self._condition = threading.Condition()
        self._closed = threading.Event()
        self._lease_lock = threading.RLock()
        self._heartbeat = None
        self._start_requested = self._starting = self._cancel_start = False
        self._executing = self._label_pending = False
        self._observation = self._last_execution = None
        self._end_event = self._end_reply = None
        self._controls = {}
        self._human_lock = threading.Lock()
        self._human = None
        self._teaching_ack = self._human_boundary = None
        self._handoff_pending = False
        self._handoff_uncertain = False
        self._human_recording_error = None
        self._last_gripper_targets = {}
        self._status = {
            "phase": "observe" if self.read_only else "initializing",
            "episode_id": 0,
            "running": False,
            "awaiting_label": False,
            "source": self.source,
            "fixture": self.mock,
            "lease_claimed": False,
            "checkpoint": config.get("checkpoint"),
            "gripper_unit": "rad",
            "run_id": config.get("run_output_dir"),
            "control_actions": [] if self.read_only else [
                "start", "stop", "success", "failure", "discard",
                *(["actor"] if self.rollout_mode == "train" else []),
            ],
        }
        if self.mock:
            self._initial_state = np.asarray(config["action_encoding"]["center"], dtype=np.float32)
            self._mock_state = self._initial_state.copy()
            self._mock_views = {name: np.zeros((224, 224, 3), dtype=np.uint8) for name in ARX_CAMERA_VIEWS}
        else:
            from enactive.runtime.simulator.arx_rlt import ArxRLTClient

            identity = config["contract_identity"]
            if not identity.get("robot_config_sha256") or "model_hz" not in identity:
                raise ValueError("Live ARX requires a resolved robot profile and clock")
            self.client = ArxRLTClient(
                config["executor_url"], token_file=config["executor_token_file"], timeout=self.timeout
            )
            self._check_health(self.client.health())

        port = int(config.get("dashboard_port", 0))
        if port:
            from enactive.runtime.client.dashboard import Dashboard

            self.dashboard = Dashboard(
                port=port, host="127.0.0.1", instruction=self.instruction, autostart=False,
                observer_mode=self.read_only, server_url=config.get("executor_url", "mock"),
            )
            self.dashboard.set_operator_control_handler(self.control)
            self.dashboard.set_server_status(True)
        self.update_status()
        if self.dashboard is not None:
            self.dashboard.start()
        if self.client is not None and not self.read_only:
            self._heartbeat = threading.Thread(target=self._keep_lease, name="arx-rlt-heartbeat", daemon=True)
            self._heartbeat.start()

    def _check_health(self, health, *, leased=False):
        error = executor_health_error(
            health, self.config["contract_identity"], chunk_size=self.chunk_size,
            motion_enabled=self.motion_enabled, leased=leased,
        )
        if error:
            raise RuntimeError(error)
        require_executor_phase_capabilities(health, self.phased_replay)
        if self.config.get("human_critic") and health.get("takeover_supported") is not True:
            raise RuntimeError("ARX executor does not support the configured human takeover")

    def _claim_lease(self):
        # Claim/release/heartbeat are serialized. Execute and end can overlap
        # so that an operator end immediately fences the current action chunk.
        with self._lease_lock:
            self._check_health(self.client.health())
            if self._closed.is_set() or self._cancel_start:
                raise RuntimeError("ARX episode start cancelled")
            try:
                health = self.client.request("claim")
            except _EXECUTOR_ERRORS as error:
                if getattr(error, "status_code", None) is None:
                    # A transport failure can hide a granted lease.
                    self.lease_claimed = True
                    self._release_lease()
                raise
            self.lease_claimed = True
            self._check_health(health, leased=True)
            self.update_status(lease_claimed=True)

    def _release_lease(self):
        with self._lease_lock:
            if not self.lease_claimed:
                return
            try:
                self.client.request("release")
            except _EXECUTOR_ERRORS as error:
                # Expiry is the fallback if the executor has gone away.
                self.update_status(lease_cleanup_error=str(error))
            finally:
                self.lease_claimed = False
                self.update_status(lease_claimed=False)

    def _keep_lease(self):
        while not self._closed.wait(2.0):
            try:
                with self._lease_lock:
                    if self.lease_claimed and not self._closed.is_set():
                        self.client.request("heartbeat")
            except _EXECUTOR_ERRORS as error:
                with self._condition:
                    self.active = self.ready_for_episode = False
                    self._closed.set()
                    self.update_status(phase="failed", running=False, lease_lost=True, message=str(error))
                self._release_lease()
                return

    @property
    def warmup_actor_ready(self):
        if self.vla_warmup is None:
            return True
        updates = self._status.get("critic_updates", 0)
        required = self.vla_warmup["actor_enable_after_critic_updates"]
        return (
            type(updates) is int and updates >= required
            and self._status.get("replay_seeded", True) is True
            and not self._status.get("warmup_failed", False)
        )

    def _actor_gate_reason(self):
        if self._status.get("replay_seeded", True) is not True:
            return "waiting_replay_seed"
        if not self.warmup_actor_ready:
            return "actor_not_eligible"
        if self._status.get("training_paused"):
            return "training_paused"
        if self._status.get("policy_synced") is not True:
            return "policy_unsynced"
        if not self.active or self.rollout_mode != "train":
            return "episode_inactive"
        return "ready"

    def update_status(self, **values):
        with self._condition:
            self._status.update(values)
            if self.phased_replay is not None:
                self._status.update(
                    phase_rtc_supported=True, stage2_active=self.stage2_active,
                    stage2_segment_id=self.stage2_segment_id, stage2_outcome=self.stage2_outcome,
                    phase_epoch=self.phase_epoch, insertion_start_step=self.insertion_start_step,
                    phase_handoff_pending=self._phase_pending is not None or self._insertion_sealing,
                    insertion_can_end=self.stage2_active and (
                        self.steps > self.insertion_start_step or self._human_boundary is not None
                    ),
                    effective_rtc_mode=self.effective_rtc_mode,
                )
            panel = self._status
            if self.vla_warmup is not None:
                reason = self._actor_gate_reason()
                eligible = self.warmup_actor_ready
                self._status.update(
                    warmup_actor_ready=eligible,
                    actor_control={
                        "schema": self.vla_warmup["schema"],
                        "eligible": eligible,
                        "critic_updates": self._status.get("critic_updates", 0),
                        "required_critic_updates": self.vla_warmup["actor_enable_after_critic_updates"],
                        "policy_synced": self._status.get("policy_synced") is True,
                        "policy_version": self._status.get("policy_version", 0),
                        "gate": {"allowed": reason == "ready", "reason": reason},
                        "route_selected": self.source == "actor",
                        "active": reason == "ready" and self._status["source"] == "actor",
                        "source": self._status["source"],
                    },
                )
                if not self._status.get("message") and reason in _ACTOR_PENDING:
                    panel = {**self._status, "message": _ACTOR_PENDING[reason]}
            if self.dashboard is not None:
                self.dashboard.set_training_status(panel)
            self._condition.notify_all()

    def _publish_observation(self, obs):
        self.update_status(proprio=obs["proprio_state"].tolist())
        if self.dashboard is not None:
            views = obs["rgb_views"]
            self.dashboard.update_live_views(
                {"front": views["base"], "left": views["left_wrist"], "right": views["right_wrist"]},
                pose=None, instruction=self.instruction, meta={"backend": "arx"},
            )

    def _mock_observation(self):
        return {
            "instruction": self.instruction,
            "episode_id": self.episode_id,
            "control_generation": self.episode_id,
            "proprio_state": self._mock_state.copy(),
            "rgb_views": self._mock_views,
        }

    @staticmethod
    def _check_observation(obs):
        state = np.asarray(obs["proprio_state"], dtype=np.float32)
        if state.shape != (ARX_ACTION_DIM,) or not np.isfinite(state).all():
            raise ValueError("ARX observation requires 14 finite joint positions")
        for key in ("episode_id", "control_generation"):
            if type(obs.get(key)) is not int or obs[key] < 0:
                raise ValueError(f"ARX observation omitted a valid {key}")
        if not all(name in obs["rgb_views"] for name in ARX_CAMERA_VIEWS):
            raise ValueError("ARX observation requires base and both wrist views")
        return {**obs, "proprio_state": state}

    def observe(self):
        if self._closed.is_set():
            raise RuntimeError("ARX environment is closed")
        if self.mock:
            with self._condition:
                obs = self._mock_observation()
        else:
            obs = self._check_observation(self.client.observation(self.instruction))
        self._publish_observation(obs)
        return obs

    def set_ready(self, **status):
        with self._condition:
            if self.active or self.awaiting_label or self._starting or self._start_requested:
                raise RuntimeError("Complete the current ARX episode before accepting a new start")
            self.ready_for_episode = not (self.read_only or self._closed.is_set() or status.get("training_paused"))
            phase = "ready" if self.ready_for_episode else "observe" if self.read_only else "failed"
            if self.vla_warmup is not None:
                status.setdefault("policy_synced", False)
            self.update_status(**{**status, "phase": phase, "running": False})

    @property
    def continuous_warmup_rtc(self):
        return (
            self.phased_replay is not None and bool(self.phased_replay["rtc_delay"])
            and self.vla_warmup is not None and not self.warmup_actor_ready and self.source == "vla"
        )

    @property
    def effective_rtc_mode(self):
        if self.active and not self.human_handoff_pending and self.phased_replay and self.phased_replay["rtc_delay"]:
            if not self.stage2_active or self.continuous_warmup_rtc:
                return "training_prefix"
        return "off"

    @property
    def phase_requires_handoff(self):
        if self._phase_pending is None:
            return False
        # Handback retires the previous model receipt and its RTC prefix.
        # Seal a pending insertion ending before admitting a new model action.
        ending_without_model_receipt = self._phase_pending != "stage2_start" and self._last_execution is None
        return ending_without_model_receipt or not self.continuous_warmup_rtc

    def apply_phase_boundary(self):
        """Consume an operator phase request after the collector drains its current receipt."""
        with self._condition:
            if not self.active or self._phase_pending is None:
                return None
            if self._executing or self.human_handoff_pending:
                raise RuntimeError("ARX phase boundary requires a drained execution receipt")
            action, preserve_rtc = self._phase_pending, not self.phase_requires_handoff
            self._phase_pending = None
            self.phase_epoch += 1
            self.stage2_active = action == "stage2_start"
            self._insertion_sealing = not self.stage2_active
            self.source = "vla"
            if self.stage2_active:
                self.stage2_segment_id = 1
                self.insertion_start_step = self.steps
                self._last_execution = self._human_boundary = None
                if self.rollout_mode == "train" and (self.vla_warmup is None or self._actor_gate_reason() == "ready"):
                    self.source = "actor"
            self.update_status(source=self.source, actor_requested=self.source == "actor")
            return {"action": action, "phase_epoch": self.phase_epoch, "step": self.steps, "preserve_rtc": preserve_rtc}

    def complete_insertion_boundary(self, outcome):
        with self._condition:
            self.stage2_outcome = outcome
            self._insertion_sealing = False
            self.update_status()

    def capture_insertion_end(self, action):
        """Pair the insertion's last receipt while retaining the surrounding episode lease."""
        with self._condition:
            if not self.active or self._executing or self.human_handoff_pending or not self._insertion_sealing:
                raise RuntimeError("ARX insertion ending requires a drained active session")
            last = self._last_execution
            human_boundary = self._human_boundary
            if human_boundary is not None and (
                human_boundary.get("stage2_segment_id") != self.stage2_segment_id
                or human_boundary.get("phase_epoch") != self.phase_epoch - 1
            ):
                human_boundary = None
            event = self._ending_event(action)
        if self.mock:
            reply = {"raw": self._mock_observation(), "fixture": True}
        else:
            reply = self._decode_ending(self.client.request("segment_end", event=event))
        return self._paired_ending(event, reply, last, human_boundary)

    @property
    def human_handoff_pending(self) -> bool:
        """Fence policy and RTC work while teaching authority changes or remains with the operator."""
        return self._handoff_pending or self._handoff_uncertain or self._teaching_ack is not None

    def begin_human_recording(self, root: Path) -> None:
        """Bind the training UUID before accepting a human takeover."""
        from enactive.data.dagger.arx_recording import ArxCorrectionRecorder

        with self._condition:
            if not self.active or self._human is not None:
                raise ValueError("ARX human recording requires a new active journal episode")
            self._human = ArxCorrectionRecorder(
                root, self.config["human_recording"], instruction=self.instruction,
                checkpoint=self.config["checkpoint"], run_id=self._status["run_id"], hardware_episode_id=self.episode_id,
            )
            self._human_recording_error = None
            self.update_status(
                human_recording_owner=root.name,
                human_control=False,
                human_recording={"mode": "independent", "state": "ready", "target_hz": RECORDING_HZ},
                control_actions=[*self._status["control_actions"], "takeover", "resume"],
            )

    def _human_handoff(self, action: str) -> None:
        from enactive.training.rl.common.rlt_arx_human import paired_handback, valid_authority

        with self._human_lock:
            with self._condition:
                teaching = self._teaching_ack
                episode = self.episode_id
                generation = (teaching or self._observation)["control_generation"]
                scope = ({
                    "stage2_segment_id": self.stage2_segment_id, "phase_epoch": self.phase_epoch,
                } if self.phased_replay is not None else {})
            if action == "resume":
                self._human.end(keep=self._human_recording_error is None)
            reply = self.client.request(
                action, episode_id=episode, control_generation=generation,
            )
            ack = {key: value for key, value in reply.items() if key != "observation"}
            new_generation = ack.get("control_generation")
            if (
                ack.get("episode_id") != episode
                or not valid_authority(ack.get("execution_authority"), episode, new_generation)
                or new_generation <= generation
            ):
                raise ValueError("ARX teaching acknowledgement does not belong to this episode")
            if action == "takeover":
                if ack.get("teaching") is not True:
                    raise ValueError("ARX executor did not acknowledge teaching")
                with self._condition:
                    self._condition.wait_for(lambda: not self._executing or not self.active, timeout=self.timeout)
                    self._teaching_ack = ack
                    self._human_boundary = None
                    # The recorder admission service checks this acknowledged teaching status.
                    self.update_status(source="human", phase="human", human_control=True)
                    if not self.active:
                        return
                    if self._executing:
                        raise RuntimeError("ARX model receipt did not settle before independent recording")
                self._human.begin({**ack, **scope}, self._last_gripper_targets)
                self.update_status(human_recording={"mode": "independent", "state": "recording", "target_hz": RECORDING_HZ})
            else:
                if not paired_handback(teaching, ack, episode):
                    raise ValueError("ARX handback authority differs from the teaching lease")
                observation = self._check_observation(self.client.decode_observation(reply["observation"], self.instruction))
                if observation["episode_id"] != episode or observation["control_generation"] != new_generation:
                    raise ValueError("ARX handback observation belongs to a different control generation")
                boundary = self._human.bind_handback(ack)
                with self._condition:
                    self._observation = observation
                    self._teaching_ack = None
                    self._human_boundary = {**boundary, **scope} if boundary is not None else None
                    self._last_execution = None
                    self._last_gripper_targets = {}
                    self._human_recording_error = None
                    self.update_status(
                        source=self.source, phase="running" if self.active else "awaiting_label", human_control=False,
                        human_recording={"mode": "independent", "state": "saved_boundary", "target_hz": RECORDING_HZ},
                    )
                self._publish_observation(observation)

    def wait_for_model_control(self, observation: dict) -> dict | None:
        """Block on a human boundary while the independent recorder captures its own frames."""
        while True:
            with self._condition:
                if not self.active or self._closed.is_set():
                    return None
                if not self.human_handoff_pending:
                    if self.steps >= self.max_steps:
                        break
                    return self._observation if (
                        self._observation["control_generation"] != observation["control_generation"]
                    ) else observation
                self._condition.wait(timeout=0.5)
            with self._human_lock:
                if self._teaching_ack is not None and self._human_recording_error is None and self.active:
                    try:
                        self._human.heartbeat()
                    except _EXECUTOR_ERRORS as error:
                        self._human_recording_error = str(error)
                        self.update_status(human_recording={"mode": "independent", "state": "failed", "error": str(error)})
        self.finish_episode("time_limit")
        return None

    def archive_human_recordings(self) -> list[dict]:
        if self.lease_claimed or self.active:
            raise ValueError("Archive ARX corrections after releasing the executor")
        return self._human.archive()

    def control(self, body):
        action, request_id = body.get("action"), body.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("ARX controls require a request_id")
        if self.read_only:
            raise ValueError("ARX observe mode is read-only")
        signature = (action, body.get("episode_id"))
        stop = action in ("stop", "hold")
        handoff = action in ("takeover", "resume") and self.config.get("human_critic") is not None
        cancel_start = False
        with self._condition:
            if self._closed.is_set():
                raise ValueError("ARX environment is closed")
            if request_id in self._controls:
                prior, result = self._controls[request_id]
                if signature != prior:
                    raise ValueError("ARX control request_id reused with a different action or episode")
                if result is None:
                    raise ValueError("ARX control is still pending")
                return result
            if type(body.get("episode_id")) is not int or body["episode_id"] != self.episode_id:
                raise ValueError("ARX episode changed. Refresh the dashboard before retrying")
            if body.get("run_id", self._status["run_id"]) != self._status["run_id"]:
                raise ValueError("Stale ARX training run control")
            if action == "start":
                if not self.ready_for_episode:
                    raise ValueError("ARX is waiting for the current label, update or start")
                self._start_requested = True
                self.ready_for_episode = False
                self.update_status(phase="starting", message="")
            elif action == "actor":
                if not self.active or self.rollout_mode != "train" or self.human_handoff_pending:
                    raise ValueError("Actor control requires an active ARX training episode")
                if self.phased_replay is not None and (not self.stage2_active or self._phase_pending is not None):
                    raise ValueError("Actor control is confined to the current insertion interval")
                if self.vla_warmup is not None:
                    reason = self._actor_gate_reason()
                    if reason != "ready":
                        raise ValueError(_ACTOR_PENDING.get(reason, "Actor control requires an active ARX episode"))
                self.source = "actor"
                self.update_status(source=self.source, actor_requested=True)
            elif action in PHASE_ACTIONS:
                if (
                    self.phased_replay is None or not self.active or self._phase_pending is not None
                    or self._insertion_sealing or self.label is not None or self._label_pending or self.human_handoff_pending
                ):
                    raise ValueError("ARX phase control requires an active session at an available boundary")
                if action == "stage2_start":
                    if self.stage2_segment_id:
                        raise ValueError("ARX supports one insertion interval per episode")
                elif not self.stage2_active or (self.steps <= self.insertion_start_step and self._human_boundary is None):
                    raise ValueError("ARX insertion ending requires a confirmed insertion action")
                self._phase_pending = action
                self.update_status()
            elif handoff:
                if (
                    not self.active or self._human is None or self._handoff_pending or self._label_pending
                    or self._handoff_uncertain or (action == "takeover" and self.steps >= self.max_steps)
                    or (self._teaching_ack is not None) == (action == "takeover")
                ):
                    raise ValueError("ARX human control must match the active teaching state")
                if self.phased_replay is not None and (
                    not self.stage2_active or self._phase_pending is not None or self._insertion_sealing
                ):
                    raise ValueError("ARX human correction is confined to the active insertion interval")
                self._handoff_pending = True
                self.update_status(control_pending=True)
            elif stop and (self._starting or self._start_requested):
                cancel_start = True
                self._cancel_start = True
                self._start_requested = False
                self.ready_for_episode = not self._starting
                self.update_status(phase="starting" if self._starting else "ready", message="Start cancelled")
            elif action in OUTCOMES:
                if self._label_pending or self.label is not None or not (self.active or self.awaiting_label):
                    raise ValueError("No unlabeled ARX episode is awaiting an outcome")
                if self.stage2_outcome is not None:
                    raise ValueError("The insertion outcome is already sealed. Stop the episode to finish")
                if self._insertion_sealing:
                    raise ValueError("Wait for the insertion receipt to be sealed")
                if action != "discard" and self.human_handoff_pending:
                    raise ValueError("Confirm ARX handback before labeling its outcome")
                self._label_pending = True
            elif action == "episode_reset":
                raise ValueError("Reset ARX at the executor's operator station between episodes")
            elif not stop:
                raise ValueError("Unsupported ARX training control")
            self._controls[request_id] = (signature, None)
        try:
            if cancel_start:
                self._release_lease()
            elif stop:
                self.finish_episode("stop")
            elif handoff:
                self._human_handoff(action)
            elif action in OUTCOMES:
                self.finish_episode(action)
                if not self.mock and action != "discard":
                    ending = self.end_result()
                    if not ending["reliable"]:
                        message = f"Discard this episode because ARX terminal evidence was unavailable ({ending['reason']})"
                        self.update_status(message=message)
                        raise ValueError(message)
                with self._condition:
                    if self._closed.is_set():
                        raise ValueError("ARX environment closed while confirming the outcome")
                    self.label = action
                    self._label_pending = False
                    self.update_status(label=action)
        except _EXECUTOR_ERRORS as error:
            with self._condition:
                del self._controls[request_id]
                if action in OUTCOMES:
                    self._label_pending = False
                if handoff:
                    if action == "takeover" and self._teaching_ack is None:
                        self._handoff_uncertain = True
                    self._human_recording_error = str(error)
                    self.update_status(
                        human_recording={"mode": "independent", "state": "failed", "error": str(error)},
                    )
            raise
        finally:
            if handoff:
                with self._condition:
                    self._handoff_pending = False
                    self.update_status(control_pending=False)
        with self._condition:
            result = {"ok": True, "action": action, "request_id": request_id}
            self._controls[request_id] = (signature, result)
            if len(self._controls) > 256:
                for old_id, (_, old_result) in self._controls.items():
                    if old_result is not None and old_id != request_id:
                        del self._controls[old_id]
                        break
            return result

    def begin_episode(self):
        if self.read_only:
            raise RuntimeError("ARX observe mode cannot start episodes")
        auto_mock = self.mock and self.config.get("mock_outcome") is not None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed.is_set() or self._start_requested or (auto_mock and self.ready_for_episode)
                )
                if self._closed.is_set():
                    return None
                self.ready_for_episode = self._start_requested = self._cancel_start = False
                self._starting = True
            try:
                if self.mock:
                    with self._condition:
                        self.episode_id += 1
                        self._mock_state = self._initial_state.copy()
                        obs = self._mock_observation()
                else:
                    self._claim_lease()
                    if self._cancel_start or self._closed.is_set():
                        raise RuntimeError("ARX episode start cancelled")
                    obs = self._check_observation(self.client.decode_observation(
                        self.client.request("continue"), self.instruction,
                    ))
                with self._condition:
                    if self._cancel_start or self._closed.is_set():
                        raise RuntimeError("ARX episode start cancelled")
                    self._starting = False
                    self.episode_id, self.steps, self.source = obs["episode_id"], 0, "vla"
                    self.stage2_active = False
                    self.stage2_segment_id = self.phase_epoch = self.insertion_start_step = 0
                    self._phase_pending = self.stage2_outcome = None
                    self._insertion_sealing = False
                    self._observation, self._last_execution = obs, None
                    self._teaching_ack = self._human_boundary = None
                    self._handoff_uncertain = False
                    self._last_gripper_targets = {}
                    self.label = self._end_event = self._end_reply = None
                    self.active, self.awaiting_label = True, False
                    self.update_status(
                        phase="running", running=True, steps=0, source="vla", episode_id=self.episode_id,
                        awaiting_label=False, label=None, actor_requested=False, message="",
                    )
            except _EXECUTOR_ERRORS as error:
                self._release_lease()
                with self._condition:
                    self._starting = False
                    self.ready_for_episode = not self._closed.is_set()
                    self.update_status(phase="ready" if self.ready_for_episode else "failed", message=str(error))
                continue
            self._publish_observation(obs)
            return obs

    def commit_prefix(self, actions, *, expected_generation=None):
        actions = _joint_rows(actions)
        with self._condition:
            if self.human_handoff_pending or (
                expected_generation is not None and expected_generation != self._observation["control_generation"]
            ):
                raise _ArxPrefixSuperseded("ARX human handoff superseded the RTC prefix")
            if self.effective_rtc_mode != "training_prefix" or self._executing:
                raise RuntimeError("ARX cannot commit an RTC prefix outside the VLA boundary")
            episode, generation = self.episode_id, self._observation["control_generation"]
        if self.mock:
            return uuid.uuid4().hex, actions.copy()
        try:
            reply = self.client.request(
                "commit_prefix", actions=actions.tolist(), episode_id=episode, control_generation=generation,
            )
        except RLTControlSuperseded as error:
            raise _ArxPrefixSuperseded(str(error)) from error
        except ArxRLTRequestError as error:
            if error.operation != "commit_prefix" or error.code != RLTControlSuperseded.code:
                raise
            raise RTCPrefixSuperseded(str(error)) from error
        authority = reply["execution_authority"]
        targets = _joint_rows(reply["robot_targets"])
        if (
            targets.shape != actions.shape or authority.get("episode_id") != episode
            or authority.get("generation") != generation or not reply.get("commit_id")
        ):
            raise ValueError("ARX RTC commitment differs from the current execution boundary")
        return reply["commit_id"], targets

    def _execution_receipt(self, actions, episode, generation, source, policy_version, *, stride, offset, commit_id):
        if self.mock:
            with self._condition:
                if not self.active:
                    return self._empty_receipt()
                samples = []
                if stride > 1:
                    for step, target in enumerate(actions[:-1], 1):
                        if (offset + step) % stride in {0, self.chunk_size % stride}:
                            self._mock_state = target.copy()
                            samples.append({"step": step, "observation": self._mock_observation()})
                self._mock_state = actions[-1].copy()
                return {
                    "actions": actions.copy(),
                    "robot_targets": actions.tolist(),
                    "observation": self._mock_observation(),
                    "q_eligible": True,
                    "result_id": uuid.uuid4().hex,
                    "execution_authority": {
                        "schema": "mock_arx_v1", "episode_id": episode, "generation": generation,
                    },
                    "measured_qpos_after_steps": None,
                    "truncated": False,
                    **({"stride_observations": samples} if samples else {}),
                }
        try:
            value = self.client.request(
                "execute", actions=actions.tolist(), episode_id=episode,
                control_generation=generation, source=source, policy_version=policy_version,
                **({"replay_stride": stride, "step_offset": offset} if stride > 1 else {}),
                **({"commit_id": commit_id} if commit_id is not None else {}),
            )
        except _EXECUTOR_ERRORS as error:
            with self._condition:
                if getattr(error, "code", None) == "control_superseded":
                    if self.human_handoff_pending or self._observation["control_generation"] != generation:
                        return self._empty_receipt(handoff=True)
                    if not self.active:
                        return self._empty_receipt()
            raise
        executed, targets = _joint_rows(value["actions"]), _joint_rows(value["robot_targets"])
        count = value["valid_count"]
        if type(count) is not int or count != len(executed) or count != len(targets) or count > len(actions):
            raise ValueError("ARX execution receipt has an inconsistent confirmed step count")
        obs = self._check_observation(self.client.decode_observation(value["observation"], self.instruction))
        if obs["episode_id"] != episode:
            raise ValueError("ARX execution receipt belongs to a different episode")
        authority, result_id = value.get("execution_authority"), value.get("result_id")
        if count and (
            not isinstance(result_id, str) or not result_id
            or not isinstance(authority, dict)
            or authority.get("schema") != "leased_executor_v1"
            or not authority.get("executor_id") or not authority.get("lease_id")
            or authority.get("episode_id") != episode or authority.get("generation") != generation
        ):
            raise ValueError("ARX execution receipt omitted matching lease authority or result identity")
        stable = obs["control_generation"] == generation
        complete = count == len(actions) and value.get("truncated") is False
        receipts = value.get("receipts")
        measured = None
        if isinstance(receipts, list) and all(isinstance(step, dict) for step in receipts):
            measured = measured_step_positions(receipts, count, action_dim=ARX_ACTION_DIM)
        samples = []
        for sample in value.get("stride_observations", ()):
            step = sample["step"]
            raw = self._check_observation(self.client.decode_observation(sample["observation"], self.instruction))
            if (
                type(step) is not int or not 0 < step < count or stride == 1
                or (offset + step) % stride not in {0, self.chunk_size % stride}
                or raw["episode_id"] != episode or raw["control_generation"] != generation
                or (samples and step <= samples[-1]["step"])
            ):
                raise ValueError("ARX stride observation is not bound to the confirmed execution")
            samples.append({"step": step, "observation": raw})
        return {
            "actions": executed,
            "robot_targets": targets.tolist(),
            "observation": obs,
            "q_eligible": stable and count > 0 and value.get("q_eligible") is True,
            "result_id": result_id,
            "execution_authority": authority,
            "measured_qpos_after_steps": measured.numpy() if measured is not None else None,
            "truncated": not (stable and complete),
            **({"stride_observations": samples} if samples else {}),
            **({"handover": value["handover"]} if value.get("handover") is not None else {}),
        }

    def _empty_receipt(self, *, handoff=False):
        return {
            "actions": np.empty((0, ARX_ACTION_DIM), dtype=np.float32),
            "robot_targets": [],
            "observation": self._observation,
            "q_eligible": False,
            "q_reason": "control_boundary",
            "result_id": None,
            "execution_authority": None,
            "measured_qpos_after_steps": None,
            "terminated": False,
            "truncated": not handoff,
            **({"handover": {"reason": "human_control_boundary"}} if handoff else {}),
        }

    def execute(
        self, actions, *, source, policy_version, replay_stride=1, step_offset=0, commit_id=None,
        expected_generation=None,
    ):
        if self.read_only:
            raise RuntimeError("ARX observe mode cannot execute actions")
        actions = _joint_rows(actions)
        if not 0 < len(actions) <= self.chunk_size:
            raise ValueError("ARX action chunk must fit the configured execution horizon")
        with self._condition:
            if not self.active:
                if self._observation is None:
                    raise RuntimeError("Start an ARX episode before executing actions")
                return self._empty_receipt()
            if self.human_handoff_pending or (
                expected_generation is not None and expected_generation != self._observation["control_generation"]
            ):
                return self._empty_receipt(handoff=True)
            if self._executing:
                raise RuntimeError("An ARX action chunk is already in flight")
            if self.phase_requires_handoff:
                return {**self._empty_receipt(), "truncated": False}
            if self.phased_replay and source == "actor" and not self.stage2_active:
                raise ValueError("ARX actor cannot execute outside insertion")
            if source not in ("vla", "actor") or (source == "actor" and self.source != "actor"):
                raise ValueError("ARX action source lacks operator authority")
            if source == "actor" and self.vla_warmup is not None and self._actor_gate_reason() != "ready":
                raise RuntimeError("ARX actor control is pending warmup, synchronization or learner admission")
            self._executing = True
            episode, generation = self.episode_id, self._observation["control_generation"]
            actions = actions[: self.max_steps - self.steps]
        try:
            receipt = self._execution_receipt(
                actions, episode, generation, source, policy_version,
                stride=replay_stride, offset=step_offset, commit_id=commit_id,
            )
            obs = receipt["observation"]
            with self._condition:
                count = len(receipt["actions"])
                self.steps += count
                handoff = self.human_handoff_pending or bool(receipt.get("handover")) or (
                    self._observation["control_generation"] != generation
                )
                if not handoff:
                    self._observation = obs
                if count and self._teaching_ack is None and self._observation["control_generation"] == generation:
                    self._last_gripper_targets = {str(dim): receipt["robot_targets"][-1][dim] for dim in (6, 13)}
                    if not handoff:
                        self._last_execution = (receipt["result_id"], receipt["execution_authority"])
                timely = self.active and not self._closed.is_set()
                q_eligible = receipt["q_eligible"] and not self._closed.is_set() and not handoff
                time_limit = self.steps >= self.max_steps and not handoff
                interrupted = (receipt["truncated"] or not timely) and not handoff
                self.update_status(steps=self.steps, policy_version=policy_version, **({"source": source} if not handoff else {}))
        finally:
            with self._condition:
                self._executing = False
                self._condition.notify_all()
        if interrupted or time_limit:
            self.finish_episode("time_limit" if time_limit and not interrupted else "control_boundary")
            if self.mock and time_limit and not interrupted and self.config.get("mock_outcome") is not None:
                with self._condition:
                    if (
                        self.label is None and not self._label_pending
                        and (self._end_event or {}).get("kind") == "time_limit"
                    ):
                        self.label = self.config["mock_outcome"]
                        self.update_status(label=self.label)
        if self.recorder is not None and count:
            self.recorder.record(obs, self.steps, source)
        self._publish_observation(obs)
        return {
            **receipt,
            "q_eligible": q_eligible,
            "q_reason": ("mock_execution" if self.mock else "confirmed_execution") if q_eligible else "control_boundary",
            "terminated": self.label in ("success", "failure"),
            "truncated": interrupted or time_limit,
            **({"handover": {"reason": "human_control_boundary"}} if handoff else {}),
        }

    def _ending_event(self, reason):
        return {
            "schema": "rlt_end_event_v1", "event_id": uuid.uuid4().hex,
            "episode_id": self.episode_id, "at": time.time(), "kind": reason, "reason": reason,
        }

    def _decode_ending(self, reply):
        if not isinstance(reply, dict):
            raise ValueError("ARX executor returned an invalid ending receipt")
        if reply.get("observation") is not None:
            reply = dict(reply)
            reply["raw"] = self._check_observation(
                self.client.decode_observation(reply.pop("observation"), self.instruction),
            )
        return reply

    def finish_episode(self, reason):
        with self._condition:
            if self._end_event is not None or self._observation is None or self._closed.is_set():
                return
            self.active = self.ready_for_episode = False
            self.awaiting_label = True
            event = self._ending_event(reason)
            self._phase_pending = None
            self._insertion_sealing = False
            self._end_event = event
            self.update_status(phase="awaiting_label", running=False, awaiting_label=True, message=reason)
        try:
            if self._human is not None:
                with self._human_lock:
                    if self._human.active is not None:
                        try:
                            self._human.end(keep=reason != "discard")
                        except _EXECUTOR_ERRORS as error:
                            self.update_status(human_recording={"mode": "independent", "state": "failed", "error": str(error)})
            if self.mock:
                with self._condition:
                    reply = {"raw": self._mock_observation(), "fixture": True}
            elif self.lease_claimed:
                reply = self._decode_ending(self.client.request("end", event=event))
            else:
                reply = {"reason": "lease_unclaimed"}
        except _EXECUTOR_ERRORS as error:
            reply = {"reason": f"ARX ending failed ({error})"}
        finally:
            # The executor has captured its terminal observation. Labeling and
            # learner feature extraction can proceed with the robot released.
            self._release_lease()
        with self._condition:
            self._end_reply = reply
            self._condition.notify_all()

    def end_result(self):
        """Return the end barrier and any paired, fresh terminal observation."""
        with self._condition:
            event = self._end_event
            if event is None:
                return self._paired_ending(None, {"reason": "episode_has_no_end_event"}, None)
            self._condition.wait_for(
                lambda: (self._end_reply is not None and not self._executing) or self._closed.is_set(),
                timeout=self.timeout,
            )
            if self._end_reply is None or self._executing:
                return self._paired_ending(event, {"reason": "ending_receipt_unavailable"}, None)
            reply, last, human_boundary = self._end_reply, self._last_execution, self._human_boundary
        return self._paired_ending(event, reply, last, human_boundary)

    def _paired_ending(self, event, reply, last, human_boundary=None):
        missing = {
            "schema": "rlt_end_result_v1", "event": event, "status": "missing", "owner": "unknown",
            "result_id": None, "execution_authority": None, "reliable": False,
        }
        if event is not None and event["kind"] == "execution_error":
            return {**missing, "reason": "execution_error"}
        if reply.get("owner") == "human" and last is None and human_boundary is not None:
            raw = reply.get("raw")
            handback = human_boundary["handback"]
            if (
                reply.get("schema") == "rlt_end_result_v1" and reply.get("event") == event
                and reply.get("status") == "observed" and reply.get("handback") == handback
                and event is not None
                and reply.get("execution_authority") == handback["execution_authority"]
                and raw and raw["episode_id"] == event["episode_id"]
                and raw["control_generation"] == handback["control_generation"]
                and reply.get("terminal_evidence", {}).get("handback_completed_at") == handback.get("completed_at")
                and _fresh_terminal_observation(reply.get("terminal_evidence"), raw, owner="human")
            ):
                return {**reply, "human_boundary": human_boundary, "reliable": True}
            return {**missing, "reason": "human_terminal_unpaired_or_stale"}
        if last is None:
            return {**missing, "reason": reply.get("reason") or "no_confirmed_execution"}
        result_id, authority = last
        if self.mock:
            return {
                **missing, **reply, "status": "observed", "owner": "model", "reliable": True,
                "result_id": result_id, "execution_authority": authority,
            }
        raw = reply.get("raw")
        if (
            reply.get("schema") != "rlt_end_result_v1" or reply.get("event") != event
            or reply.get("status") != "observed" or reply.get("owner") != "model"
            or reply.get("result_id") != result_id or reply.get("execution_authority") != authority
            or not raw or raw["episode_id"] != event["episode_id"]
            or raw["control_generation"] != authority["generation"]
        ):
            return {
                **missing,
                "reason": reply.get("reason") or "terminal_execution_unpaired",
                "terminal_evidence": reply.get("terminal_evidence"),
            }
        if not _fresh_terminal_observation(reply.get("terminal_evidence"), raw):
            return {**missing, "reason": "terminal_observation_stale", "terminal_evidence": reply.get("terminal_evidence")}
        return {**reply, "reliable": True}

    def await_outcome(self):
        self.finish_episode("interrupted")
        with self._condition:
            self.awaiting_label = self.label is None and not self._closed.is_set()
            self.update_status(
                running=False, awaiting_label=self.awaiting_label,
                phase="awaiting_label" if self.awaiting_label else "updating",
            )
            self._condition.wait_for(lambda: self.label is not None or self._closed.is_set())
            return self.label

    def complete_label(self):
        with self._condition:
            if self.active or self._starting:
                raise RuntimeError("Finish the ARX episode before completing its label")
            self.awaiting_label = self.ready_for_episode = False
            self._observation = None
            if self._human is not None:
                self._human = self._teaching_ack = self._human_boundary = None
                self.update_status(
                    human_control=False,
                    control_actions=[
                        action for action in self._status["control_actions"] if action not in {"takeover", "resume"}
                    ],
                )
            label, self.label = self.label, None
            self.update_status(phase="updating", running=False, awaiting_label=False, label=label)
        self._release_lease()

    def complete_episode(self, episode_id):
        """The journal acknowledges the episode. The next start is operator-owned."""

    def snapshot_state(self):
        with self._condition:
            return {"episode_id": self.episode_id}

    def restore_state(self, state):
        with self._condition:
            if self.active or self._starting or self.lease_claimed:
                raise RuntimeError("ARX restore requires an idle, unleased environment")
            self.episode_id = int(state["episode_id"])
            self.steps, self.source = 0, "vla"
            self.ready_for_episode = self.awaiting_label = self._start_requested = False
            self.label = self._observation = self._last_execution = self._end_event = self._end_reply = None
            self.stage2_active = self._insertion_sealing = False
            self.stage2_segment_id = self.phase_epoch = self.insertion_start_step = 0
            self._phase_pending = self.stage2_outcome = None
            self._human = self._teaching_ack = self._human_boundary = None
            self._handoff_pending = self._handoff_uncertain = False
            self._human_recording_error = None
            self._last_gripper_targets = {}
            if self.mock:
                self._mock_state = self._initial_state.copy()
            self.update_status(episode_id=self.episode_id, steps=0, source=self.source, running=False, awaiting_label=False)

    def close(self):
        with self._condition:
            self._closed.set()
            self.active = self.ready_for_episode = self._start_requested = False
            self.update_status(running=False)
        self._release_lease()
        if self._heartbeat is not None and self._heartbeat is not threading.current_thread():
            self._heartbeat.join(timeout=2.0)
        if self.dashboard is not None:
            self.dashboard.stop()
