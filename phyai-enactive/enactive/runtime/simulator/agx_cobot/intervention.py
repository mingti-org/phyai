"""AGX-only human input adapter behind the shared command gate; no policy code."""

from __future__ import annotations

import threading
import time

from enactive.runtime.simulator.control import ControlArbiter, ControlCancelled, validate_intervention_config


class AgxInterventionRuntime:
    def __init__(self, runtime, config):
        self.runtime = runtime
        self.config = validate_intervention_config(
            config,
            command_topics=runtime.config["joint_command_topics"].values(),
            feedback_topics=runtime.config["joint_state_topics"].values(),
        )
        self.gate = None
        self.local = threading.local()
        self.master = {}
        self.master_lock = threading.Lock()
        self.closed = threading.Event()
        self.thread = None
        self.last_human_command = None
        self.last_human_command_at = None

    def start(self):
        r = self.runtime
        for arm, topic in self.config["master_state_topics"].items():
            r._subscriptions.append(
                r.node.create_subscription(
                    r.JointState, topic, lambda msg, arm=arm: self.on_master(arm, msg), 1,
                    callback_group=r._control_callback_group,
                )
            )
        self.thread = threading.Thread(target=self._human_loop, name="cobot-human-input", daemon=True)
        self.thread.start()

    def on_master(self, arm, message):
        r = self.runtime
        # Reject malformed input rather than preserving a deceptively fresh timestamp.
        try:
            names = list(message.name)
            values = r.np.asarray(
                [message.position[names.index(name)] for name in r.config["joint_names"]], dtype=float
            )
            if values.shape != (7,) or not r.np.isfinite(values).all():
                raise ValueError("invalid master joint state")
        except (ValueError, IndexError, TypeError):
            with self.master_lock:
                self.master.pop(arm, None)
            return
        with self.master_lock:
            self.master[arm] = (values, time.monotonic())

    def begin_episode(self, episode_id):
        if self.gate is not None and self.gate.phase != "ENDED":
            raise RuntimeError("previous intervention episode has not ended")
        self.gate = ControlArbiter(episode_id)
        return self.gate.snapshot()

    def admit(self, command):
        """Called by the IPC receiver, not queued behind a long execute call."""
        if self.gate is None or str(command.get("episode_id")) != self.gate.episode_id:
            raise ValueError("intervention episode identity mismatch")
        epoch = self.gate.begin(str(command["source"]), reason=str(command.get("reason", "operator")))
        with self.runtime._condition:
            self.runtime._condition.notify_all()
        return epoch

    def check_execution(self):
        token = getattr(self.local, "token", None)
        if token is not None:
            if getattr(self.local, "gate", None) is not self.gate:
                raise ControlCancelled("command belongs to a previous episode")
            self.gate.check(*token)

    def observe(self, callback):
        # Read-only waits are interruptible as well, so they cannot indefinitely
        # sit in front of a queued handover acknowledgement.
        gate = self.gate
        if gate is None:
            return callback()
        self.local.gate, self.local.token = gate, (gate.epoch, None)
        try:
            return callback()
        finally:
            self.local.token = None

    def publish(self, publisher):
        token = getattr(self.local, "token", None)
        if self.gate is None or token is None:
            raise ControlCancelled("no active intervention command token")
        self.check_execution()
        self._exclusive()
        self.gate.publish(*token, publisher)

    def _exclusive(self):
        r = self.runtime
        if any(
            r.node.count_publishers(topic) != 1
            for arm, topic in r.config["joint_command_topics"].items()
            if arm in r.enabled_arms
        ):
            raise RuntimeError("final command topic has an unexpected publisher; ownership is not exclusive")

    def _master_target(self):
        r = self.runtime
        with self.master_lock:
            samples = [self.master.get(arm) for arm in ("left", "right")]
            if any(item is None or time.monotonic() - item[1] > self.config["max_master_age_s"] for item in samples):
                raise RuntimeError("master input missing or stale")
            if abs(samples[0][1] - samples[1][1]) > r.config["max_sensor_skew_s"]:
                raise RuntimeError("master input timestamp skew")
            raw = r.np.concatenate([item[0] for item in samples])
        return raw * r.np.asarray(self.config["master_scale"]) + r.np.asarray(self.config["master_offset"])

    def _hold_confirmed(self, epoch):
        r = self.runtime
        self._exclusive()
        self.gate.check(epoch)
        current, _ = r._joint_feedback_snapshot(timeout_s=self.config["handover_timeout_s"])
        self.gate.hold(epoch, lambda: r._publish_unchecked(current, apply_offsets=False))
        started = time.monotonic()
        previous, stamps = r._joint_feedback_snapshot(newer_than=started, timeout_s=self.config["handover_timeout_s"])
        deadline = started + self.config["handover_timeout_s"]
        while time.monotonic() < deadline:
            self.gate.check(epoch)
            current, newer = r._joint_feedback_snapshot(
                newer_than=stamps, timeout_s=max(0.001, deadline - time.monotonic())
            )
            dt = r.np.repeat([newer[arm] - stamps[arm] for arm in ("left", "right")], 7)
            if r.np.all(dt > 0) and r.np.all(r.np.abs(current - previous) / dt <= self.config["max_stop_velocity"]):
                self.gate.check(epoch)
                return current
            previous, stamps = current, newer
        raise TimeoutError("fresh feedback did not confirm the robot stopped")

    def transition(self, command):
        epoch = int(command["control_epoch"])
        source = str(command["source"])
        self.local.token = None
        if source == "end" and self.gate.snapshot()["phase"] == "ENDED":
            return {**self.gate.snapshot(), "stopped": True}
        try:
            current = self._hold_confirmed(epoch)
            if source == "human":
                target = self._master_target() + self.runtime.np.asarray(self.runtime.config["command_offsets"])
                if self.runtime.np.any(self.runtime.np.abs(target - current) > self.config["max_alignment_delta"]):
                    raise RuntimeError("master/slave joints or grippers are not aligned")
                self.last_human_command = None
                self.last_human_command_at = None
                self.gate.confirm(epoch, "human")
            elif source in {"hold", "end"}:
                self.gate.confirm(epoch, source)
            # TO_POLICY remains closed until a fresh first action passes validation.
            return {**self.gate.snapshot(), "stopped": True}
        except ControlCancelled:
            raise
        except Exception as exc:
            self.gate.fault(str(exc))
            raise

    def execute(self, targets, epoch, callback):
        if self.gate is None:
            raise ControlCancelled("no intervention episode")
        self.gate.check(epoch)
        if self.gate.phase == "TO_POLICY":
            r = self.runtime
            current, _ = r._joint_feedback_snapshot()
            values = r.np.asarray(targets, dtype=float)
            if values.ndim != 2 or values.shape[1] != 14 or not len(values) or not r.np.isfinite(values).all():
                raise ValueError("invalid first policy chunk")
            delta = r.np.abs(values[0] + r.np.asarray(r.config["command_offsets"]) - current)
            if r.np.any(delta > r.np.asarray(r.config["max_initial_delta"])):
                self.gate.fault("resumed policy action is not continuous with current feedback")
                raise RuntimeError("resumed policy action continuity check failed")
            self.gate.confirm(epoch, "policy")
        self.local.gate = self.gate
        self.local.token = (epoch, "policy")
        try:
            self.gate.check(epoch, "policy")
            return callback()
        except ControlCancelled:
            return {"cancelled": True, "executed_steps": 0}
        except Exception as exc:
            self.gate.fault(str(exc))
            raise
        finally:
            self.local.token = None

    def human_step(self):
        r = self.runtime
        gate = self.gate
        if gate is None or gate.snapshot()["phase"] != "HUMAN":
            return
        epoch = gate.epoch
        self.local.gate = gate
        self.local.token = (epoch, "human")
        try:
            current, _ = r._joint_feedback_snapshot(timeout_s=self.config["max_master_age_s"])
            target = self._master_target()
            if any(p.get_subscription_count() < 1 for p in r._publishers.values()):
                raise RuntimeError("human command controller disconnected")
            if self.last_human_command is not None:
                _, _, indices = r._tracking_violations(current, self.last_human_command)
                if len(indices):
                    if time.monotonic() - self.last_human_command_at >= r.config["tracking_timeout_s"]:
                        raise RuntimeError("human tracking error: feedback did not follow the previous command")
                    return  # do not advance the target while feedback is outside tolerance
            offsets = r.np.asarray(r.config["command_offsets"])
            # Validate/limit in physical coordinates; apply offsets exactly once.
            physical = r._validate_targets(r.np.asarray([target + offsets]), current)[0]
            delta = r.np.asarray(r.config["max_step_delta"]) * r.config["model_hz"] / r.config["publish_hz"]
            physical = current + r.np.clip(physical - current, -delta, delta)
            r._publish(physical - offsets)
            self.last_human_command = physical
            self.last_human_command_at = time.monotonic()
        finally:
            self.local.token = None

    def _human_loop(self):
        period = 1.0 / self.runtime.config["publish_hz"]
        while not self.closed.wait(period):
            try:
                self.human_step()
            except ControlCancelled:
                pass
            except Exception as exc:
                if self.gate is not None:
                    self.gate.fault(str(exc))
                    try:
                        self._hold_confirmed(self.gate.epoch)
                    except Exception:
                        pass  # gate stays closed; error is visible in its event log

    def close(self):
        self.closed.set()
        if self.gate is not None and self.gate.phase != "ENDED":
            self.gate.fault("worker_close")
            self._hold_confirmed(self.gate.epoch)
        if self.thread is not None:
            self.thread.join(timeout=self.config["handover_timeout_s"] + 0.5)
