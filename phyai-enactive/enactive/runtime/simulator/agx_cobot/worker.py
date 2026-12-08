#!/usr/bin/env python3
"""ROS 2 hardware worker for :mod:`enactive.runtime.simulator.agx_cobot.client`.

The worker intentionally imports only the robot's system ROS installation and
NumPy.  Policy transport, checkpoint loading, artifacts, and the episode loop
remain in the parent Enactive process.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid


# Direct script execution must also work in the SDK's isolated interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from enactive.core.common import ros  # noqa: E402
from enactive.runtime.simulator.agx_cobot import sync_contract  # noqa: E402
from enactive.runtime.simulator.control import ControlCancelled  # noqa: E402
from enactive.runtime.simulator.agx_cobot.intervention import AgxInterventionRuntime  # noqa: E402
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle  # noqa: E402


_PROTOCOL_OUT = sys.stdout.buffer
_SEND_LOCK = threading.Lock()
_CAMERA_VIEWS = ("base", "left_wrist", "right_wrist")
_ARMS = ("left", "right")
_ACTION_DIM = 14
_DELTA_NUMERIC_ATOL = 1e-6


class SyncPaused(Exception):
    """cobot_sync only: RLT stops publishing because the model no longer (or not yet) owns the arms.

    This is NOT a fault.  A human taking over is the expected path, so it must not latch the gateway.
    ``execute`` turns it into a result with ``paused=True``.
    """

    def __init__(self, reason, *, published=0):
        super().__init__(reason)
        self.reason = str(reason)
        self.published = int(published)


class CobotSafetyError(RuntimeError):
    """An operator-actionable safety stop that does not need a traceback."""

    def __init__(self, message, *, reason="safety", joint_indices=()):
        super().__init__(message)
        self.reason = str(reason or "safety")
        self.joint_indices = tuple(
            sorted(
                {
                    int(index)
                    for index in joint_indices
                    if 0 <= int(index) < _ACTION_DIM
                }
            )
        )


def _error_response(exc):
    response = {"ok": False, "error": str(exc)}
    if isinstance(exc, CobotSafetyError):
        response["error_kind"] = "safety"
        response["safety_issue"] = {
            "reason": exc.reason,
            "joint_indices": list(exc.joint_indices),
        }
    else:
        response["traceback"] = traceback.format_exc()
    return response


def ordered_joint_positions(message, joint_names, np):
    """Read seven joint positions, preferring explicit message names."""

    positions = np.asarray(message.position, dtype=np.float64).reshape(-1)
    names = [str(name).strip() for name in message.name]
    if names and all(name in names for name in joint_names):
        index = {name: idx for idx, name in enumerate(names)}
        positions = np.asarray([positions[index[name]] for name in joint_names], dtype=np.float64)
    elif positions.shape != (len(joint_names),):
        raise ValueError(
            "joint feedback must name all configured joints or contain exactly %d positions" % len(joint_names)
        )
    if positions.shape != (7,) or not np.isfinite(positions).all():
        raise ValueError("joint feedback must contain seven finite positions")
    return positions


def validate_per_step_deltas(values, current, maximum_delta, np):
    """Reject real step-limit violations while tolerating float32 transport noise."""

    path = np.concatenate((current[None, :], values), axis=0)
    deltas = np.abs(np.diff(path, axis=0))
    violations = deltas > maximum_delta[None, :] + _DELTA_NUMERIC_ATOL
    if not np.any(violations):
        return
    step_index, dim_index = (int(value) for value in np.argwhere(violations)[0])
    raise ValueError(
        "Cobot joint target exceeds configured per-step delta limits: "
        "step=%d dim=%d delta=%.8f limit=%.8f"
        % (
            step_index,
            dim_index,
            deltas[step_index, dim_index],
            maximum_delta[dim_index],
        )
    )


def limit_per_step_deltas(values, current, maximum_delta, np):
    """Rate-limit a target path against the latest joint feedback."""

    limited = np.empty_like(values)
    previous = current.copy()
    for step_index, target in enumerate(values):
        previous = previous + np.clip(target - previous, -maximum_delta, maximum_delta)
        limited[step_index] = previous
    return limited


def position_limit_violations(values, minimum, maximum, mask, np):
    """Return per-value violations only for dimensions with absolute limits enabled."""

    array = np.asarray(values)
    enabled = np.asarray(mask, dtype=np.bool_)
    return (
        (array < minimum - _DELTA_NUMERIC_ATOL)
        | (array > maximum + _DELTA_NUMERIC_ATOL)
    ) & enabled


def select_bringup_commands(config, missing_images, missing_joints, publisher_counts):
    """Select only fully absent sensor groups with no live ROS publishers."""

    bringup = config.get("bringup")
    if not isinstance(bringup, dict):
        return {}
    selected = {}
    image_topics = config.get("image_topics") or {}
    joint_topics = config.get("joint_state_topics") or {}
    if set(missing_images) == set(_CAMERA_VIEWS) and not any(
        int(publisher_counts.get(str(topic), 0)) > 0 for topic in image_topics.values()
    ):
        selected["cameras"] = tuple(bringup.get("camera_command") or ())
    if set(missing_joints) == set(_ARMS) and not any(
        int(publisher_counts.get(str(topic), 0)) > 0 for topic in joint_topics.values()
    ):
        selected["joints"] = tuple(bringup.get("joint_command") or ())
    return {name: command for name, command in selected.items() if command}


def render_bringup_command(command, motion_enabled):
    enabled = "true" if bool(motion_enabled) else "false"
    return tuple(str(value).replace("{motion_enabled}", enabled) for value in command)


def terminate_process_group(process, grace_s=5.0):
    """Stop a launch process and every descendant left in its session group."""

    process_group = int(process.pid)
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + float(grace_s)
    while time.monotonic() < deadline:
        try:
            os.killpg(process_group, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


class Ros2CobotRuntime:
    _sync_mode = False

    def __init__(self, config, motion_enabled, np, *, initially_armed=True):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState

        self.config = dict(config)
        self.motion_enabled = bool(motion_enabled)
        self._motion_authorized = bool(initially_armed and self.motion_enabled)
        self.np = np
        self.rclpy = rclpy
        self.JointState = JointState
        self.enabled_arms = tuple(str(arm) for arm in self.config["enabled_arms"])
        self._condition = threading.Condition()
        self._images = {}
        self._joint_positions = {}
        self._received_at = {}
        self._closed = False
        self._bringup_attempted = False
        self._bringup_processes = {}
        self._last_published_command = None
        self._command_owner = str(uuid.uuid4())
        self._sync_mode = (self.config.get("controller") or {}).get("kind") == "cobot_sync"
        if self._sync_mode:
            self._motion_authorized = False
            self._init_sync_state()

        rclpy.init(args=None)
        self.node = rclpy.create_node(str(self.config["node_name"]))
        self.executor = MultiThreadedExecutor(num_threads=4)
        # A separate callback group keeps image decoding from delaying control feedback.
        self._control_callback_group = MutuallyExclusiveCallbackGroup()
        self.executor.add_node(self.node)
        self._subscriptions = []
        for view, topic in self.config["image_topics"].items():
            self._subscriptions.append(
                self.node.create_subscription(
                    Image,
                    str(topic),
                    lambda msg, key=str(view): self._on_image(key, msg),
                    qos_profile_sensor_data,
                )
            )
        for arm, topic in self.config["joint_state_topics"].items():
            self._subscriptions.append(
                self.node.create_subscription(
                    JointState,
                    str(topic),
                    lambda msg, key=str(arm): self._on_joint_state(key, msg),
                    qos_profile_sensor_data,
                    callback_group=self._control_callback_group,
                )
            )
        self._publishers = {
            arm: self.node.create_publisher(JointState, str(topic), 10)
            for arm, topic in self.config["joint_command_topics"].items()
            if arm in self.enabled_arms
        }
        self._confirm_enabled_clients = None
        if self._sync_mode:
            self._setup_sync_io(JointState)
        self._spin_thread = threading.Thread(
            target=self.executor.spin,
            name="agx-cobot-ros2",
            daemon=True,
        )
        self._spin_thread.start()
        self._intervention = None
        if self.config.get("intervention") is not None:
            self._intervention = AgxInterventionRuntime(self, self.config["intervention"])
            self._intervention.start()

    def _check_control_cancel(self):
        controller = getattr(self, "_intervention", None)
        if controller is not None:
            controller.check_execution()

    def _init_sync_state(self):
        contract = sync_contract
        controller = self.config["controller"]
        self._sync_contract = contract
        self._sync_tracker = contract.ControlSegmentTracker(
            stale_s=float(controller.get("segment_stale_s", contract.DEFAULT_SEGMENT_STALE_S)))
        steps = max(1, int(round(float(self.config["publish_hz"]) / float(self.config["model_hz"]))))
        self._sync_ledger = contract.ForwardedCommandLedger(
            arms=self.enabled_arms, max_open=steps + 2,
            timeout_s=float(controller.get("echo_timeout_s", contract.DEFAULT_ECHO_TIMEOUT_S)))
        self._sync_pending = []
        self._sync_step_started = None
        self._sync_step_segment = None
        self._sync_anchor_segment = None

    def _setup_sync_io(self, JointState):
        contract = self._sync_contract
        group = self._control_callback_group
        for arm in self.enabled_arms:
            self._subscriptions.append(self.node.create_subscription(
                JointState, contract.RECORD_ACTION_TOPICS[arm],
                lambda msg, key=arm: self._on_sync_echo(key, msg), 10, callback_group=group))
        self._subscriptions.append(self.node.create_subscription(
            JointState, contract.RECORD_SEGMENT_TOPIC, self._on_sync_segment, 10, callback_group=group))

    def _on_sync_segment(self, message):
        with self._condition:
            self._sync_tracker.observe(time.monotonic(), message.position)
            self._condition.notify_all()

    def _on_sync_echo(self, arm, message):
        with self._condition:
            self._sync_ledger.on_echo(arm, time.monotonic(), message.position)
            self._condition.notify_all()

    def _sync_fault(self, message, joint_indices=()):
        self._motion_authorized = False
        self._last_published_command = None
        raise CobotSafetyError(message, reason="controller_disconnected", joint_indices=joint_indices)

    def _check_sync_controller(self):
        """Graph ownership: one sync node on /policy_* and /joint_*, us the only /policy_* publisher."""
        contract = self._sync_contract
        controller = self.config["controller"]
        sync_node = controller["sync_node_name"]
        own = self.config["node_name"]
        feedback_names = controller.get("feedback_node_names") or {}
        problems = []

        def names(infos):
            return [info.node_name for info in infos]

        def expect(label, infos, wanted):
            if names(infos) != wanted:
                problems.append("%s: %s (expected %s)" % (label, names(infos), wanted))

        for arm in _ARMS:
            enabled = arm in self.enabled_arms
            policy = contract.POLICY_TOPICS[arm]
            expect(policy + " subscribers", self.node.get_subscriptions_info_by_topic(policy), [sync_node])
            expect(policy + " publishers", self.node.get_publishers_info_by_topic(policy), [own] if enabled else [])
            joint = contract.SHARED_JOINT_TOPICS[arm]
            expect(joint + " publishers", self.node.get_publishers_info_by_topic(joint), [sync_node])
            echo = contract.RECORD_ACTION_TOPICS[arm]
            expect(echo + " publishers", self.node.get_publishers_info_by_topic(echo), [sync_node])
            feedback = self.node.get_publishers_info_by_topic(self.config["joint_state_topics"][arm])
            if arm in feedback_names:
                expect(self.config["joint_state_topics"][arm] + " publishers", feedback, [feedback_names[arm]])
            elif len(feedback) != 1:
                problems.append("%s publishers: %s (expected exactly one)"
                                % (self.config["joint_state_topics"][arm], names(feedback)))
        expect(contract.RECORD_SEGMENT_TOPIC + " publishers",
               self.node.get_publishers_info_by_topic(contract.RECORD_SEGMENT_TOPIC), [sync_node])
        if problems:
            self._sync_fault("cobot_sync ownership conflict: " + "; ".join(problems))

    def _sync_quiet_s(self):
        return float(self.config["controller"].get(
            "resync_quiet_s", self._sync_contract.DEFAULT_RESYNC_QUIET_S))

    def _sync_segment_ok_locked(self, now):
        """Reason this step may no longer continue, or None.  Caller holds ``self._condition``.

        A step is bound to the control segment it STARTED in.  Once any later segment has been observed the step is
        void for good: control coming back to the model is a NEW segment, never a resumption of the old step.  Checked before every publish, around every tracking wait and at the end of the step.
        """
        index = self._sync_step_segment
        if index is None:
            return None
        status = self._sync_tracker.segment_status(index, now)
        if status == "same":
            return None
        return "control_segment_changed" if status in ("superseded", "not_model", "gone") else "control_unknown"

    def _sync_require_same_segment(self):
        with self._condition:
            self._sync_check_echo_mismatch_locked()
            reason = self._sync_segment_ok_locked(time.monotonic())
            published = len(self._sync_pending)
        if reason:
            raise SyncPaused(reason, published=published)

    def _sync_begin_step(self):
        """Gate before anything is published: a broken graph is a fault, a missing owner is a pause."""
        contract = self._sync_contract
        self._sync_pending = []
        self._sync_step_started = None
        self._sync_step_segment = None
        self._check_sync_controller()
        now = time.monotonic()
        with self._condition:
            owner = self._sync_tracker.owner(now)
            if owner != contract.OWNER_MODEL:
                raise SyncPaused("control_unknown" if owner == contract.OWNER_UNKNOWN else "owner_%s" % owner)
            ledger = self._sync_ledger
            if ledger.desynced and not ledger.resync(now, quiet_s=self._sync_quiet_s()):
                raise SyncPaused("ledger_resync_pending")
            ledger.prune()
            segment = self._sync_tracker.current
            if self._last_published_command is not None and self._sync_anchor_segment != segment.index:
                # A control boundary passed since our last command (hand-back, INFER<->DAGGER, sync
                # restart): the old anchor says nothing about where the arms are now.
                self._last_published_command = None
            self._sync_pending = []
            self._sync_step_started = None
            self._sync_step_segment = segment.index

    def _publish_sync(self, command, *, apply_offsets, wait_for_receipt):
        published_at = time.monotonic()
        with self._condition:
            self._sync_check_echo_mismatch_locked()
            if not self._sync_tracker.model_may_publish(published_at):
                # Commands already queued cannot be recalled; execute() turns this into a pause result,
                # which cancels them and drops the anchor.
                in_flight = len(self._sync_pending)
                raise SyncPaused("control_changed_mid_step" if in_flight else "owner_changed", published=in_flight)
            # "The owner is the model" is not enough: a quick model -> human -> model flip leaves the model in
            # charge of a NEW segment.  Publishing the old step's remaining interpolation points into it would
            # replay a stale target, so the step's own segment must still be the current one.
            reason = self._sync_segment_ok_locked(published_at)
            if reason:
                raise SyncPaused(reason, published=len(self._sync_pending))
            ok, why = self._sync_ledger.can_publish()
            if not ok:
                self._sync_fault("cobot_sync refuses to publish: %s" % why)
            values = {}
            for arm in self.enabled_arms:
                start = _ARMS.index(arm) * 7
                values[arm] = [float(v) for v in command[start:start + 7]]
            # Record BEFORE publishing so an echo can never arrive for an unknown command.
            seq = self._sync_ledger.publish(published_at, values)
            self._sync_pending.append(seq)
            if self._sync_step_started is None:
                self._sync_step_started = published_at
        for arm in self.enabled_arms:
            message = self.JointState()
            message.header.stamp = self.node.get_clock().now().to_msg()
            message.header.frame_id = "enactive-rlt-sync:%s:%d" % (self._command_owner, seq)
            message.name = list(self.config["joint_names"])
            message.position = values[arm]
            self._publishers[arm].publish(message)
        self._last_publish_at = published_at
        if not wait_for_receipt:
            return
        self._wait_forward_confirmation()
        self._last_published_command = command.copy()
        if apply_offsets:
            self._last_published_command -= self.np.asarray(self.config["command_offsets"], dtype=self.np.float64)
        self._sync_anchor_segment = self._sync_step_segment

    def _wait_forward_confirmation(self):
        with self._condition:
            seqs = list(self._sync_pending)
            hard_stop = self._last_publish_at + float(self._sync_ledger.timeout_s) + 0.25
            while True:
                now = time.monotonic()
                status = self._sync_ledger.aggregate(seqs, now)
                self._sync_check_echo_mismatch_locked()
                if status.kind != "pending" or now >= hard_stop:
                    break
                self._condition.wait(timeout=0.004)
            if status.kind == "confirmed":
                return status
            segment = self._sync_tracker.current
            if (not self._sync_tracker.model_may_publish(now) or segment is None
                    or segment.index != self._sync_step_segment):
                # Sync stopped forwarding because the phase changed under us: an expected hand-over race.
                raise SyncPaused("control_changed_mid_step", published=len(seqs))
        self._sync_fault("cobot_sync forwarded command not confirmed (%s: %s); nothing is retried"
                         % (status.kind, status.reason or "-"))

    def _sync_check_echo_mismatch_locked(self):
        """Resolve a racing ownership label within the current step's original echo budget."""
        reason = self._sync_ledger.desynced
        if not reason or not reason.startswith("value_mismatch:"):
            return
        started, step_segment = self._sync_step_started, self._sync_step_segment
        deadline = started + self._sync_ledger.timeout_s if started is not None else time.monotonic()
        while True:
            now = time.monotonic()
            segment = self._sync_tracker.current
            if (
                segment is not None
                and step_segment is not None
                and segment.index > step_segment
                and segment.started <= deadline
                and not segment.start_uncertain
                and self._sync_tracker.fresh(now)
            ):
                raise SyncPaused("control_changed_mid_step", published=len(self._sync_pending))
            remaining = deadline - now
            if remaining <= 0:
                self._sync_fault(
                    "cobot_sync forwarded command not confirmed (ambiguous: %s); nothing is retried" % reason
                )
            self._condition.wait(timeout=remaining)

    def _sync_finish_step(self):
        """Evidence for the whole execute call, taken after the feedback wait (the observation follows it)."""
        contract = self._sync_contract
        with self._condition:
            self._sync_check_echo_mismatch_locked()
            now = time.monotonic()
            seqs = list(self._sync_pending)
            status = self._sync_ledger.aggregate(seqs, now)
            window = self._sync_tracker.window_evidence(self._sync_step_started, now, now)
            evidence = contract.build_evidence(
                status, window, seq_first=min(seqs), seq_last=max(seqs),
                published_at=self._sync_step_started, finished_at=now)
            evidence["worker_id"] = self._command_owner
            control = self._sync_tracker.snapshot(now)
            self._sync_ledger.prune()
        return {"forward_evidence": [evidence], "control": control, "hardware_ack": False}

    def _sync_pause_result(self, paused):
        """A pause is a normal outcome: nothing was executed, nothing is latched, the arms are not touched."""
        contract = self._sync_contract
        now = time.monotonic()
        self._last_published_command = None
        with self._condition:
            seqs = list(self._sync_pending)
            evidence = []
            if seqs:
                self._sync_ledger.cancel_outstanding(now)
                status = self._sync_ledger.aggregate(seqs, now)
                window = self._sync_tracker.window_evidence(self._sync_step_started, now, now)
                evidence = [contract.build_evidence(status, window, seq_first=min(seqs), seq_last=max(seqs),
                                                    published_at=self._sync_step_started, finished_at=now)]
            control = self._sync_tracker.snapshot(now)
            have = set(self._joint_positions)
            positions = (self.np.concatenate([self._joint_positions[arm] for arm in _ARMS], axis=0).copy()
                         if have == set(_ARMS) else None)
        if positions is None:
            self._sync_fault("cobot_sync paused without joint feedback")
        return {"executed_steps": 0, "published_commands": len(seqs), "paused": True,
                "pause_reason": paused.reason, "executed_target": positions.tolist(),
                "forward_evidence": evidence, "control": control, "hardware_ack": False,
                "timing": {"publish_times_monotonic": [], "max_publish_lateness_s": 0.0,
                           "finished_at_monotonic": now}}

    def _confirm_sync(self):
        """No service call, no command, no enable: only checks that the model could be driven right now."""
        contract = self._sync_contract
        self._wait_for_controllers(float(self.config.get("observation_timeout_s", 15.0)))
        self._joint_feedback_snapshot()
        self._check_sync_controller()
        now = time.monotonic()
        with self._condition:
            owner = self._sync_tracker.owner(now)
            if owner != contract.OWNER_MODEL:
                self._sync_fault("cobot_sync does not give the model control (owner=%s); the operator must "
                                 "enter a model phase in the original GUI first" % owner)
            if self._sync_ledger.desynced and not self._sync_ledger.resync(now, quiet_s=self._sync_quiet_s()):
                self._sync_fault("cobot_sync forward ledger has not been quiet long enough to trust again")
            control = self._sync_tracker.snapshot(now)
        self._last_published_command = None
        self._motion_authorized = True
        return {"confirmed": True, "arms": list(self.enabled_arms), "hardware_ack": False, "control": control}

    def _sync_revoke(self):
        """RLT-side only: stop our own output.  It does not hold, stop or soften any arm."""
        now = time.monotonic()
        with self._condition:
            cancelled = self._sync_ledger.cancel_outstanding(now)
        self._motion_authorized = False
        self._last_published_command = None
        return {"held": False, "authorized": False, "output_paused": True,
                "cancelled_in_flight": cancelled, "hardware_ack": False}

    def observe_joints(self):
        """Fresh proprio only for the action loop; images belong to observations."""
        positions, timestamps = self._joint_feedback_snapshot(
            timeout_s=float(self.config["tracking_timeout_s"]),
        )
        result = {"joint_positions": positions, "sensor_timestamps": timestamps}
        if self._sync_mode:
            # Read-only: who owns the arms right now.  Lets the parent wait for a hand-back without ever
            # publishing a command (a probe that publishes would itself be an unsafe "resume").
            now = time.monotonic()
            with self._condition:
                result["control"] = self._sync_tracker.snapshot(now)
        return result

    def _on_image(self, view, message):
        try:
            image = ros.decode_image(message, self.np)
        except Exception as exc:
            print("agx_cobot image decode failed for %s: %s" % (view, exc), file=sys.stderr)
            return
        with self._condition:
            self._images[view] = image
            self._received_at["image:%s" % view] = time.monotonic()
            self._condition.notify_all()

    def _on_joint_state(self, arm, message):
        try:
            positions = ordered_joint_positions(message, self.config["joint_names"], self.np)
        except Exception as exc:
            print("agx_cobot joint decode failed for %s: %s" % (arm, exc), file=sys.stderr)
            return
        with self._condition:
            self._joint_positions[arm] = positions
            self._received_at["joint:%s" % arm] = time.monotonic()
            self._condition.notify_all()

    def _snapshot_ready(self, now):
        if set(self._images) != set(_CAMERA_VIEWS) or set(self._joint_positions) != set(_ARMS):
            return False
        timestamps = list(self._received_at.values())
        if len(timestamps) != len(_CAMERA_VIEWS) + len(_ARMS):
            return False
        if now - min(timestamps) > float(self.config["max_sensor_age_s"]):
            return False
        return max(timestamps) - min(timestamps) <= float(self.config["max_sensor_skew_s"])

    def _wait_for_snapshot(self, timeout_s):
        deadline = time.monotonic() + float(timeout_s)
        with self._condition:
            while not self._snapshot_ready(time.monotonic()):
                self._check_control_cancel()
                if any(process.poll() is not None for process in self._bringup_processes.values()):
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=min(remaining, 0.2))
            return True

    def _missing_inputs(self):
        return ros.missing_inputs(self._condition, self._images, self._joint_positions, _CAMERA_VIEWS, _ARMS)

    def _start_missing_bringup(self):
        self._bringup_attempted = True
        missing_images, missing_joints = self._missing_inputs()
        topics = tuple(self.config["image_topics"].values()) + tuple(
            self.config["joint_state_topics"].values()
        )
        publisher_counts = {
            str(topic): int(self.node.count_publishers(str(topic)))
            for topic in topics
        }
        commands = select_bringup_commands(
            self.config,
            missing_images,
            missing_joints,
            publisher_counts,
        )
        for name, command in commands.items():
            command = render_bringup_command(command, self._motion_authorized)
            print(
                "agx_cobot auto-starting %s bring-up: %s" % (name, " ".join(command)),
                file=sys.stderr,
            )
            self._bringup_processes[name] = subprocess.Popen(
                list(command),
                cwd=os.path.expanduser("~"),
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                stderr=sys.stderr,
                start_new_session=True,
            )
        return tuple(commands)

    def _sensor_timeout(self):
        missing_images, missing_joints = self._missing_inputs()
        process_status = {
            name: process.poll()
            for name, process in self._bringup_processes.items()
        }
        raise RuntimeError(
            "timed out waiting for synchronized Cobot sensors; "
            "missing_images=%r missing_joints=%r auto_bringup_status=%r"
            % (missing_images, missing_joints, process_status)
        )

    def observe(self):
        bringup = self.config.get("bringup")
        ready = False
        if isinstance(bringup, dict) and not self._bringup_attempted:
            ready = self._wait_for_snapshot(float(bringup["probe_timeout_s"]))
            if not ready:
                started = self._start_missing_bringup()
                timeout_s = (
                    float(bringup["startup_timeout_s"])
                    if started
                    else float(self.config["observation_timeout_s"])
                )
                ready = self._wait_for_snapshot(timeout_s)
        else:
            ready = self._wait_for_snapshot(float(self.config["observation_timeout_s"]))
        if not ready:
            self._sensor_timeout()
        with self._condition:
            positions = self.np.concatenate([self._joint_positions[arm] for arm in _ARMS], axis=0)
            result = {
                "images": {view: self._images[view].copy() for view in _CAMERA_VIEWS},
                "joint_positions": positions.copy(),
                "sensor_timestamps": dict(self._received_at),
            }
            if self._sync_mode:
                control = self._sync_tracker.snapshot(time.monotonic())
                result["observation_control"] = {**control, "worker_id": self._command_owner}
            return result

    def _joint_feedback_snapshot(self, *, newer_than=None, timeout_s=None, step_index=None):
        wait_s = float(self.config["observation_timeout_s"] if timeout_s is None else timeout_s)
        maximum_age_s = float(self.config["max_sensor_age_s"])
        deadline = time.monotonic() + wait_s
        with self._condition:
            while True:
                self._check_control_cancel()
                now = time.monotonic()
                missing = [
                    arm
                    for arm in _ARMS
                    if arm not in self._joint_positions
                    or "joint:%s" % arm not in self._received_at
                ]
                stale = []
                for arm in self.enabled_arms:
                    received_at = self._received_at.get("joint:%s" % arm)
                    threshold = (
                        newer_than.get(arm)
                        if isinstance(newer_than, dict)
                        else newer_than
                    )
                    if received_at is None:
                        stale.append(arm)
                    elif threshold is not None and received_at <= threshold:
                        stale.append(arm)
                    elif newer_than is None and now - received_at > maximum_age_s:
                        stale.append(arm)
                if not missing and not stale:
                    positions = self.np.concatenate(
                        [self._joint_positions[arm] for arm in _ARMS],
                        axis=0,
                    ).copy()
                    timestamps = {arm: float(self._received_at["joint:%s" % arm]) for arm in _ARMS}
                    return positions, timestamps

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    affected = tuple(arm for arm in _ARMS if arm in set(missing).union(stale))
                    ages = []
                    for arm in affected:
                        received_at = self._received_at.get("joint:%s" % arm)
                        age = "missing" if received_at is None else "%.3f" % (now - received_at)
                        ages.append("%s:%s" % (arm, age))
                    phase = "after_command" if newer_than is not None else "before_command"
                    step = "" if step_index is None else " step=%d" % int(step_index)
                    joint_indices = [
                        arm_index * 7 + joint_index
                        for arm_index, arm in enumerate(_ARMS)
                        if arm in affected
                        for joint_index in range(7)
                    ]
                    raise CobotSafetyError(
                        "Cobot joint feedback stale: phase=%s%s arms=%s wait_s=%.3f "
                        "last_feedback_age_s=%s" % (phase, step, ",".join(affected), wait_s, ",".join(ages)),
                        reason="joint_feedback_stale",
                        joint_indices=joint_indices,
                    )
                self._condition.wait(timeout=min(remaining, 0.2))

    def _latest_joint_positions(self):
        deadline = time.monotonic() + float(self.config["observation_timeout_s"])
        with self._condition:
            while set(self._joint_positions) != set(_ARMS):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("timed out waiting for Cobot joint feedback")
                self._condition.wait(timeout=min(remaining, 0.2))
            return self.np.concatenate(
                [self._joint_positions[arm] for arm in _ARMS],
                axis=0,
            ).copy()

    def _tracking_violations(self, feedback, target):
        enabled_mask = self.np.zeros(_ACTION_DIM, dtype=self.np.bool_)
        for arm_index, arm in enumerate(_ARMS):
            if arm in self.enabled_arms:
                enabled_mask[arm_index * 7 : (arm_index + 1) * 7] = True
        maximum = self.np.asarray(
            self.config["max_tracking_error"],
            dtype=self.np.float64,
        )
        tracking_mask = self.np.asarray(
            self.config.get("tracking_error_mask", [True] * _ACTION_DIM),
            dtype=self.np.bool_,
        )
        error = self.np.abs(feedback - target)
        violations = enabled_mask & tracking_mask & (error > maximum)
        return error, maximum, self.np.flatnonzero(violations)

    def _raise_tracking_error(
        self,
        feedback,
        target,
        feedback_timestamps,
        *,
        step_index,
        tracking_wait_s,
        feedback_samples,
    ):
        error, maximum, indices = self._tracking_violations(feedback, target)
        if indices.size == 0:
            return
        ratios = error[indices] / maximum[indices]
        dimension = int(indices[int(self.np.argmax(ratios))])
        arm_index, joint_index = divmod(dimension, 7)
        arm = _ARMS[arm_index]
        joint = str(self.config["joint_names"][joint_index])
        violating_joints = ",".join(
            "%s/%s"
            % (
                _ARMS[int(index) // 7],
                self.config["joint_names"][int(index) % 7],
            )
            for index in indices
        )
        feedback_age_s = max(0.0, time.monotonic() - feedback_timestamps[arm])
        raise CobotSafetyError(
            "Cobot tracking error: step=%d arm=%s joint=%s feedback=%.6f target=%.6f "
            "error=%.6f limit=%.6f feedback_age_s=%.3f tracking_wait_s=%.3f "
            "feedback_samples=%d violations=%d violating_joints=%s"
            % (
                int(step_index),
                arm,
                joint,
                feedback[dimension],
                target[dimension],
                error[dimension],
                maximum[dimension],
                feedback_age_s,
                float(tracking_wait_s),
                int(feedback_samples),
                int(indices.size),
                violating_joints,
            ),
            reason="tracking_error",
            joint_indices=indices,
        )

    def _wait_for_tracking(self, target, *, command_at, step_index):
        tracking_timeout_s = float(self.config["tracking_timeout_s"])
        wait_for_convergence = bool(
            self.config.get("wait_for_tracking_convergence", True)
        )
        sensor_timeout_s = float(self.config["max_sensor_age_s"])
        deadline = float(command_at) + tracking_timeout_s
        newer_than = float(command_at)
        feedback_samples = 0
        latest = None

        while True:
            self._check_control_cancel()
            if self._sync_mode:
                self._sync_require_same_segment()
            if feedback_samples == 0:
                wait_s = sensor_timeout_s
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    feedback, feedback_timestamps = latest
                    self._raise_tracking_error(
                        feedback,
                        target,
                        feedback_timestamps,
                        step_index=step_index,
                        tracking_wait_s=time.monotonic() - float(command_at),
                        feedback_samples=feedback_samples,
                    )
                    return
                wait_s = min(sensor_timeout_s, remaining)

            try:
                feedback, feedback_timestamps = self._joint_feedback_snapshot(
                    newer_than=newer_than,
                    timeout_s=wait_s,
                    step_index=step_index,
                )
            except CobotSafetyError as error:
                if self._sync_mode and error.reason in {"tracking_error", "joint_feedback_stale"}:
                    self._sync_require_same_segment()
                if latest is None or time.monotonic() < deadline:
                    raise
                feedback, feedback_timestamps = latest
                self._raise_tracking_error(
                    feedback,
                    target,
                    feedback_timestamps,
                    step_index=step_index,
                    tracking_wait_s=time.monotonic() - float(command_at),
                    feedback_samples=feedback_samples,
                )
                return

            if self._sync_mode:
                self._sync_require_same_segment()
            feedback_samples += 1
            latest = (feedback, feedback_timestamps)
            _, _, indices = self._tracking_violations(feedback, target)
            if indices.size == 0:
                return feedback, feedback_timestamps
            if not wait_for_convergence:
                self._raise_tracking_error(
                    feedback,
                    target,
                    feedback_timestamps,
                    step_index=step_index,
                    tracking_wait_s=time.monotonic() - float(command_at),
                    feedback_samples=feedback_samples,
                )
                return
            if time.monotonic() >= deadline:
                self._raise_tracking_error(
                    feedback,
                    target,
                    feedback_timestamps,
                    step_index=step_index,
                    tracking_wait_s=time.monotonic() - float(command_at),
                    feedback_samples=feedback_samples,
                )
                return
            newer_than = {
                arm: feedback_timestamps[arm]
                for arm in self.enabled_arms
            }

    def _validate_targets(self, targets, current):
        values = self.np.asarray(targets, dtype=self.np.float64)
        if values.ndim != 2 or values.shape[1] != _ACTION_DIM or values.shape[0] == 0:
            raise ValueError("Cobot joint targets must have shape [steps, 14]")
        if not self.np.isfinite(values).all():
            raise ValueError("Cobot joint targets must be finite")
        minimum = self.np.asarray(self.config["position_min"], dtype=self.np.float64)
        maximum = self.np.asarray(self.config["position_max"], dtype=self.np.float64)
        position_limit_mask = self.np.asarray(
            self.config.get("position_limit_mask", [True] * _ACTION_DIM),
            dtype=self.np.bool_,
        )
        if current.shape != (_ACTION_DIM,) or not self.np.isfinite(current).all():
            raise ValueError("Cobot joint feedback must contain 14 finite values")
        feedback_violations = position_limit_violations(
            current, minimum, maximum, position_limit_mask, self.np
        )
        if self.np.any(feedback_violations):
            raise CobotSafetyError(
                "Cobot joint feedback exceeds configured position limits; check joint order and units",
                reason="position_limit",
                joint_indices=self.np.flatnonzero(feedback_violations),
            )
        target_violations = position_limit_violations(
            values,
            minimum[None, :],
            maximum[None, :],
            position_limit_mask[None, :],
            self.np,
        )
        if self.np.any(target_violations):
            raise CobotSafetyError(
                "Cobot joint target exceeds configured position limits",
                reason="position_limit",
                joint_indices=self.np.flatnonzero(self.np.any(target_violations, axis=0)),
            )
        for arm_index, arm in enumerate(_ARMS):
            if arm in self.enabled_arms:
                continue
            start = arm_index * 7
            if not self.np.allclose(
                values[:, start : start + 7],
                current[None, start : start + 7],
                rtol=0.0,
                atol=1e-6,
            ):
                raise CobotSafetyError(
                    "Cobot target attempted to move a disabled arm",
                    reason="disabled_arm_target",
                    joint_indices=range(start, start + 7),
                )
        max_delta = self.np.asarray(self.config["max_step_delta"], dtype=self.np.float64)
        return limit_per_step_deltas(values, current, max_delta, self.np)

    def _publish(self, positions, *, apply_offsets=True, wait_for_receipt=True):
        controller = getattr(self, "_intervention", None)
        if controller is not None:
            return controller.publish(lambda: self._publish_unchecked(positions, apply_offsets=apply_offsets))
        return self._publish_unchecked(positions, apply_offsets=apply_offsets, wait_for_receipt=wait_for_receipt)

    def _publish_unchecked(self, positions, *, apply_offsets=True, wait_for_receipt=True):
        command = self.np.asarray(positions, dtype=self.np.float64)
        if apply_offsets:
            command = command + self.np.asarray(self.config["command_offsets"], dtype=self.np.float64)
        minimum = self.np.asarray(self.config["position_min"], dtype=self.np.float64)
        maximum = self.np.asarray(self.config["position_max"], dtype=self.np.float64)
        position_limit_mask = self.np.asarray(
            self.config.get("position_limit_mask", [True] * _ACTION_DIM),
            dtype=self.np.bool_,
        )
        command_violations = position_limit_violations(
            command, minimum, maximum, position_limit_mask, self.np
        )
        if self.np.any(command_violations):
            raise CobotSafetyError(
                "Cobot command plus configured offset exceeds position limits",
                reason="position_limit",
                joint_indices=self.np.flatnonzero(command_violations),
            )
        if self._sync_mode:
            return self._publish_sync(command, apply_offsets=apply_offsets, wait_for_receipt=wait_for_receipt)
        for arm_index, arm in enumerate(_ARMS):
            if arm not in self.enabled_arms:
                continue
            start = arm_index * 7
            message = self.JointState()
            message.header.stamp = self.node.get_clock().now().to_msg()
            message.name = list(self.config["joint_names"])
            message.position = [float(value) for value in command[start : start + 7]]
            self._publishers[arm].publish(message)

    def execute(self, targets, *, record_feedback=False):
        try:
            return self._execute_targets(targets, record_feedback=record_feedback)
        except SyncPaused as paused:
            return self._sync_pause_result(paused)

    def _execute_targets(self, targets, *, record_feedback=False):
        if not self.motion_enabled:
            raise RuntimeError("agx_cobot worker is observation-only; motion is not enabled")
        if not self._motion_authorized:
            raise RuntimeError("agx_cobot worker motion is not authorized; confirm physical enable first")
        if self._sync_mode:
            self._sync_begin_step()
        disconnected = [
            arm
            for arm, publisher in self._publishers.items()
            if publisher.get_subscription_count() < 1
        ]
        if disconnected:
            joint_indices = [
                arm_index * 7 + joint_index
                for arm_index, arm in enumerate(_ARMS)
                if arm in disconnected
                for joint_index in range(7)
            ]
            raise CobotSafetyError(
                "Cobot command topics have no controller subscriber for enabled arms: %s"
                % disconnected,
                reason="controller_disconnected",
                joint_indices=joint_indices,
            )
        current, current_timestamps = self._joint_feedback_snapshot(step_index=0)
        values = self._validate_targets(targets, current)
        feedback_trace = []
        if record_feedback:
            feedback_trace.append(
                {
                    "target_index": 0,
                    "positions": current.tolist(),
                    "timestamps": {
                        arm: float(timestamp)
                        for arm, timestamp in current_timestamps.items()
                    },
                }
            )
        interpolation_steps = max(
            1,
            int(round(float(self.config["publish_hz"]) / float(self.config["model_hz"]))),
        )
        period = 1.0 / float(self.config["publish_hz"])
        previous = current
        published = 0
        deadline = time.monotonic()
        last_command_at = None
        for target_index, target in enumerate(values):
            if last_command_at is not None:
                feedback, feedback_timestamps = self._wait_for_tracking(
                    previous,
                    command_at=last_command_at,
                    step_index=target_index,
                )
                if record_feedback:
                    feedback_trace.append(
                        {
                            "target_index": int(target_index),
                            "positions": feedback.tolist(),
                            "timestamps": {
                                arm: float(timestamp)
                                for arm, timestamp in feedback_timestamps.items()
                            },
                        }
                    )
            for index in range(1, interpolation_steps + 1):
                self._check_control_cancel()
                alpha = float(index) / float(interpolation_steps)
                positions = previous + (target - previous) * alpha
                if self._sync_mode:
                    self._publish(positions, wait_for_receipt=index == interpolation_steps)
                else:
                    self._publish(positions)
                last_command_at = time.monotonic()
                published += 1
                deadline += period
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            previous = target
        feedback, feedback_timestamps = self._wait_for_tracking(
            previous,
            command_at=last_command_at,
            step_index=int(values.shape[0]),
        )
        if record_feedback:
            feedback_trace.append(
                {
                    "target_index": int(values.shape[0]),
                    "positions": feedback.tolist(),
                    "timestamps": {
                        arm: float(timestamp)
                        for arm, timestamp in feedback_timestamps.items()
                    },
                }
            )
        result = {
            "executed_steps": int(values.shape[0]),
            "published_commands": published,
            "executed_target": previous.tolist(),
        }
        if record_feedback:
            result["feedback_trace"] = feedback_trace
        if self._sync_mode:
            self._sync_require_same_segment()
            result.update(self._sync_finish_step())
        return result

    def _wait_for_controllers(self, timeout_s):
        """Wait for every enabled command topic to acquire its controller."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            disconnected = [
                arm for arm, publisher in self._publishers.items()
                if publisher.get_subscription_count() < 1
            ]
            if not disconnected:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                joint_indices = [
                    arm_index * 7 + joint_index
                    for arm_index, arm in enumerate(_ARMS)
                    if arm in disconnected
                    for joint_index in range(7)
                ]
                raise CobotSafetyError(
                    "Cobot command topics have no controller subscriber for enabled arms: %s"
                    % disconnected,
                    reason="controller_disconnected",
                    joint_indices=joint_indices,
                )
            time.sleep(min(0.1, remaining))


    def _confirm_ros_driver_enabled(self):
        """Confirm externally enabled motors without controlling the hardware."""

        if self._confirm_enabled_clients is None:
            from std_srvs.srv import Trigger
            self.Trigger = Trigger
            self._confirm_enabled_clients = {
                arm: self.node.create_client(Trigger, self.config["joint_confirm_enable_service_topics"][arm])
                for arm in self.enabled_arms
            }
        timeout_s = float(self.config["observation_timeout_s"])
        errors = []
        joint_indices = []
        for arm, client in self._confirm_enabled_clients.items():
            start = _ARMS.index(arm) * 7
            try:
                if not client.wait_for_service(timeout_sec=timeout_s):
                    raise RuntimeError("service unavailable")
                request = self.Trigger.Request()
                future = client.call_async(request)
                deadline = time.monotonic() + timeout_s
                while not future.done() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if not future.done():
                    raise RuntimeError("service timed out")
                response = future.result()
                if response is None or not bool(response.success):
                    detail = "" if response is None else str(response.message)
                    raise RuntimeError(
                        detail or "driver did not confirm physical enable"
                    )
            except Exception as exc:
                errors.append("%s: %s" % (arm, exc))
                joint_indices.extend(range(start, start + 7))
        if errors:
            raise CobotSafetyError(
                "Cobot PiPER physical enable confirmation failed: %s"
                % "; ".join(errors),
                reason="controller_disconnected",
                joint_indices=joint_indices,
            )


    def confirm_enabled(self):
        """Authorize motion only after the driver confirms physical enable."""

        self._motion_authorized = False
        if not self.motion_enabled:
            return {"confirmed": False, "arms": list(self.enabled_arms)}
        if self._sync_mode:
            return self._confirm_sync()
        bringup = self.config.get("bringup")
        timeout_s = (
            bringup.get("startup_timeout_s", 45.0)
            if isinstance(bringup, dict)
            else self.config.get("observation_timeout_s", 15.0)
        )
        self._wait_for_controllers(timeout_s)
        current, _ = self._joint_feedback_snapshot()
        try:
            self._confirm_ros_driver_enabled()
            self._motion_authorized = True
            command_at = time.monotonic()
            self._publish(current, apply_offsets=False)
            self._joint_feedback_snapshot(
                newer_than=command_at,
                timeout_s=float(self.config["observation_timeout_s"]),
            )
        except Exception:
            self._motion_authorized = False
            raise
        return {"confirmed": True, "arms": list(self.enabled_arms)}


    def hold_and_revoke(self):
        """Hold the current pose and revoke software motion authorization."""

        if self._sync_mode:
            return self._sync_revoke()
        if not self.motion_enabled:
            self._motion_authorized = False
            return {"held": False, "authorized": False}
        hold_error = None
        if self._motion_authorized:
            try:
                self._publish(self._latest_joint_positions(), apply_offsets=False)
            except Exception as exc:
                hold_error = str(exc)
        self._motion_authorized = False
        result = {"held": hold_error is None, "authorized": False}
        if hold_error is not None:
            result["hold_error"] = hold_error
        return result


    def hold(self):
        controller = getattr(self, "_intervention", None)
        if controller is not None and controller.gate is not None:
            command = {"episode_id": controller.gate.episode_id, "source": "hold", "reason": "hold"}
            command["control_epoch"] = controller.admit(command)
            return controller.transition(command)
        if self._sync_mode:
            return self._sync_revoke()
        if self._motion_authorized:
            self._publish(self._latest_joint_positions(), apply_offsets=False)
        return {"held": bool(self._motion_authorized)}

    def capture(self, *, start, end, dataset_dir, episode_index, instruction, service_name, timeout_s):
        """Start/stop the external data_tools capture service."""

        service = str(service_name or "/data_tools_dataCapture/capture_service")
        if getattr(self, "_capture_service_name", None) != service:
            # The generated service client is reusable, but the service name is
            # configurable for deployments that run a namespaced capture node.
            from data_msgs.srv import CaptureService
            self.CaptureService = CaptureService
            if getattr(self, "_capture_client", None) is not None:
                self.node.destroy_client(self._capture_client)
            self._capture_client = self.node.create_client(
                CaptureService, service, callback_group=self._control_callback_group
            )
            self._capture_service_name = service
        timeout = float(timeout_s)
        if not self.np.isfinite(timeout) or timeout <= 0:
            raise ValueError("capture service timeout must be positive")
        if not self._capture_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("capture service is unavailable: %s" % service)
        request = self.CaptureService.Request()
        request.start = bool(start)
        request.end = bool(end)
        request.episode_index = int(episode_index)
        request.dataset_dir = str(dataset_dir or "")
        request.instructions = str(instruction or "")
        request.task_name = "cobot_magic_2"
        request.task_descriptions = str(instruction or "")
        request.task_id = "agx_cobot_live"
        future = self._capture_client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("capture service request timed out: %s" % service)
            time.sleep(min(0.05, remaining))
        response = future.result()
        if response is None:
            raise RuntimeError("capture service returned no response")
        return {"success": bool(response.success), "message": str(response.message)}

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if getattr(self, "_intervention", None) is not None:
                self._intervention.close()
        finally:
            for process in reversed(tuple(self._bringup_processes.values())):
                terminate_process_group(process)
            try:
                self.executor.shutdown(timeout_sec=2.0)
            except Exception:
                pass
            self._spin_thread.join(timeout=2.0)
            try:
                self.node.destroy_node()
            finally:
                if self.rclpy.ok():
                    self.rclpy.shutdown()


def _dispatch(runtime, command):
    name = command.get("command")
    controller = getattr(runtime, "_intervention", None)
    if name == "observe":
        return controller.observe(runtime.observe) if controller is not None else runtime.observe()
    if name == "observe_joints":
        return controller.observe(runtime.observe_joints) if controller is not None else runtime.observe_joints()
    if name == "execute":
        def execute():
            return runtime.execute(command.get("joint_targets"), record_feedback=bool(command.get("record_feedback", False)))
        return controller.execute(command.get("joint_targets"), command.get("control_epoch"), execute) if controller is not None else execute()
    if name == "primitive":
        from enactive.runtime.simulator.agx_cobot.cartesian import execute_cartesian_primitive
        return execute_cartesian_primitive(runtime, command.get("name"), command.get("arguments"))
    if name in {"confirm_enabled", "hold_and_revoke", "hold"}:
        return getattr(runtime, name)()
    if name in {"capture_start", "capture_stop"}:
        return runtime.capture(start=name == "capture_start", end=name == "capture_stop",
                               dataset_dir=command.get("dataset_dir", ""), episode_index=command.get("episode_index", -1),
                               instruction=command.get("instruction", ""), service_name=command.get("service_name", ""),
                               timeout_s=command.get("timeout_s", 15.0))
    if controller is not None:
        if name == "control_begin":
            return controller.begin_episode(str(command["episode_id"]))
        if name == "control_source":
            return controller.transition(command)
        if name == "control_state":
            return controller.gate.snapshot() if controller.gate is not None else {"phase": "DISABLED", "events": []}
    raise ValueError("unknown agx_cobot worker command: %r" % name)


def _send(value):
    with _SEND_LOCK:
        write_framed_pickle(_PROTOCOL_OUT, value)


def _run():
    runtime = None
    executor = None
    sys.stdout = sys.stderr
    try:
        first = read_framed_pickle(sys.stdin.buffer)
        if not isinstance(first, dict) or first.get("command") != "start":
            raise ValueError("agx_cobot worker first command must be start")
        import numpy as np
        runtime = Ros2CobotRuntime(first.get("config") or {}, bool(first.get("motion_enabled", False)), np,
                                  initially_armed=bool(first["initially_armed"]))
        _send({"ok": True, "ros_distro": os.environ.get("ROS_DISTRO", ""),
               "motion_enabled": runtime.motion_enabled, "motion_authorized": runtime._motion_authorized})
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cobot-executor")

        def reply(future, request_id):
            try:
                result = {"ok": True, **future.result()}
            except ControlCancelled:
                result = {"ok": True, "cancelled": True}
            except Exception as exc:
                result = _error_response(exc)
            _send({**result, "request_id": request_id})

        while True:
            command = read_framed_pickle(sys.stdin.buffer)
            request_id = command["request_id"]
            name = command.get("command")
            try:
                controller = runtime._intervention
                if name == "close":
                    if controller is not None and controller.gate is not None:
                        controller.gate.fault("worker_close")
                    executor.shutdown(wait=True)
                    runtime.close()
                    _send({"ok": True, "request_id": request_id})
                    return
                if name == "control_source":
                    if controller is None:
                        raise ValueError("human intervention is not configured")
                    command["control_epoch"] = controller.admit(command)
                future = executor.submit(_dispatch, runtime, command)
                future.add_done_callback(lambda future, rid=request_id: reply(future, rid))
            except Exception as exc:
                _send({**_error_response(exc), "request_id": request_id})
    except EOFError:
        pass
    except Exception as exc:
        _send(_error_response(exc))
    finally:
        if runtime is not None:
            if runtime._intervention is not None and runtime._intervention.gate is not None:
                runtime._intervention.gate.fault("worker_close")
            if executor is not None:
                executor.shutdown(wait=True)
            runtime.close()


if __name__ == "__main__":
    _run()
