"""Robot control handover and worker IPC contracts; no native ROS or hardware."""
import pytest
from enactive.runtime.simulator.control import ControlArbiter, ControlCancelled, validate_intervention_config

def verified_config():
    return {
        "master_state_topics": {"left": "/readonly/master_left", "right": "/readonly/master_right"},
        "master_scale": [1.0] * 14,
        "master_offset": [0.0] * 14,
        "max_alignment_delta": [0.02] * 14,
        "max_stop_velocity": [0.03] * 14,
        "max_master_age_s": 0.2,
        "handover_timeout_s": 1.0,
    }

@pytest.mark.parametrize(
    "missing",
    [
        "master_state_topics",
        "master_scale",
        "max_alignment_delta",
        "max_stop_velocity",
    ],
)
def test_intervention_config_requires_explicit_verified_values(missing):
    config = verified_config()
    del config[missing]
    with pytest.raises(ValueError):
        validate_intervention_config(config)

def test_arbiter_fences_stale_policy_and_stale_ack():
    gate = ControlArbiter("episode0")
    first = gate.begin("policy")
    gate.confirm(first, "policy")
    sent = []
    gate.publish(first, "policy", lambda: sent.append("policy"))
    second = gate.begin("human")
    with pytest.raises(ControlCancelled):
        gate.publish(first, "policy", lambda: sent.append("stale"))
    with pytest.raises(ControlCancelled):
        gate.confirm(first, "policy")
    gate.confirm(second, "human")
    assert sent == ["policy"]
    assert gate.snapshot()["control_source"] == "human"

def test_ending_cannot_be_overwritten_by_resume_ack():
    gate = ControlArbiter("episode0")
    old = gate.begin("policy")
    end = gate.begin("end")
    with pytest.raises(ControlCancelled):
        gate.confirm(old, "policy")
    gate.confirm(end, "end")
    with pytest.raises(ControlCancelled):
        gate.begin("human")
    assert gate.snapshot()["phase"] == "ENDED"

def test_control_end_request_is_idempotent_until_confirmed():
    gate = ControlArbiter("e")
    end = gate.begin("end")
    assert gate.begin("end") == end
    gate.confirm(end, "end")
    assert gate.begin("end") == end

class FakeRuntime:
    """No ROS init: reuse only pure validation/ownership methods."""

    def __init__(self):
        import numpy as np
        import threading
        from types import SimpleNamespace
        from enactive.runtime.simulator.agx_cobot.worker import Ros2CobotRuntime

        self.np = np
        self.enabled_arms = ("left", "right")
        self.config = dict(
            joint_command_topics=dict(left="/cmdL", right="/cmdR"),
            joint_state_topics=dict(left="/stateL", right="/stateR"),
            command_offsets=[0.0] * 14,
            max_initial_delta=[0.1] * 14,
            max_step_delta=[0.05] * 14,
            model_hz=10,
            publish_hz=100,
            max_sensor_skew_s=0.1,
            max_tracking_error=[0.001] * 14,
            tracking_timeout_s=0.01,
            position_min=[-1.0] * 14,
            position_max=[1.0] * 14,
            joint_names=["j" + str(i) for i in range(7)],
        )
        self.node = SimpleNamespace(count_publishers=lambda _: 1)
        self._publishers = {arm: SimpleNamespace(get_subscription_count=lambda: 1) for arm in self.enabled_arms}
        self._condition = threading.Condition()
        self.current = np.zeros(14)
        self.published = []
        self.stamp = 0.0
        self._validate_targets = Ros2CobotRuntime._validate_targets.__get__(self)
        self._tracking_violations = Ros2CobotRuntime._tracking_violations.__get__(self)

    def _joint_feedback_snapshot(self, **kwargs):
        import time

        self.controller.check_execution()
        self.stamp = max(time.monotonic(), self.stamp + 0.001)
        return self.current.copy(), dict(left=self.stamp, right=self.stamp)

    def _publish_unchecked(self, values, *, apply_offsets=True):
        self.published.append(
            self.np.asarray(values) + (self.np.asarray(self.config["command_offsets"]) if apply_offsets else 0)
        )

    def _publish(self, values):
        self.controller.publish(lambda: self._publish_unchecked(values))

def runtime_controller():
    from enactive.runtime.simulator.agx_cobot.intervention import AgxInterventionRuntime

    runtime = FakeRuntime()
    controller = runtime.controller = AgxInterventionRuntime(runtime, verified_config())
    controller.begin_episode("e")
    return runtime, controller

def switch(controller, source):
    cmd = dict(source=source, episode_id="e")
    cmd["control_epoch"] = controller.admit(cmd)
    return controller.transition(cmd)

def set_master(runtime, controller, value=0.0):
    from types import SimpleNamespace

    for arm in ("left", "right"):
        controller.on_master(arm, SimpleNamespace(name=runtime.config["joint_names"], position=[value] * 7))

def test_worker_human_policy_cycle_never_reuses_policy_epoch():
    runtime, controller = runtime_controller()
    first = switch(controller, "policy")["control_epoch"]
    controller.execute([[0.0] * 14], first, lambda: runtime._publish(runtime.current))
    set_master(runtime, controller)
    switch(controller, "human")
    controller.human_step()
    sent = len(runtime.published)
    with pytest.raises(ControlCancelled):
        controller.execute([[0.0] * 14], first, lambda: runtime._publish(runtime.current))
    assert len(runtime.published) == sent
    resumed = switch(controller, "policy")["control_epoch"]
    assert controller.gate.phase == "TO_POLICY"
    controller.execute([[0.01] * 14], resumed, lambda: runtime._publish(runtime.current))
    assert controller.gate.phase == "POLICY"
    assert switch(controller, "end")["phase"] == "ENDED"

def test_worker_refuses_stale_or_misaligned_master():
    runtime, controller = runtime_controller()
    with pytest.raises(RuntimeError, match="stale"):
        switch(controller, "human")
    set_master(runtime, controller, 0.2)
    with pytest.raises(RuntimeError, match="aligned"):
        switch(controller, "human")
    assert controller.gate.owner is None

def test_worker_human_tracking_faults_instead_of_sending_more_commands():
    import time

    runtime, controller = runtime_controller()
    set_master(runtime, controller)
    switch(controller, "human")
    set_master(runtime, controller, 0.05)
    controller.human_step()
    sent = len(runtime.published)
    time.sleep(0.02)  # Feedback remains stationary despite a commanded move.
    with pytest.raises(RuntimeError, match="tracking"):
        controller.human_step()
    assert len(runtime.published) == sent

def test_worker_checks_exclusive_publishers_before_any_hold():
    runtime, controller = runtime_controller()
    runtime.node.count_publishers = lambda _: 2
    with pytest.raises(RuntimeError, match="exclusive"):
        switch(controller, "policy")
    assert not runtime.published

def test_cancel_interrupts_actual_feedback_wait_without_ros():
    import threading
    import time
    from enactive.runtime.simulator.agx_cobot.worker import Ros2CobotRuntime

    runtime, controller = runtime_controller()
    runtime._intervention = controller
    runtime.config.update(observation_timeout_s=5.0, max_sensor_age_s=1.0)
    runtime._joint_positions = dict(left=runtime.np.zeros(7), right=runtime.np.zeros(7))
    runtime._received_at = {"joint:left": time.monotonic(), "joint:right": time.monotonic()}
    runtime._check_control_cancel = Ros2CobotRuntime._check_control_cancel.__get__(runtime)
    feedback = Ros2CobotRuntime._joint_feedback_snapshot.__get__(runtime)
    epoch = controller.gate.begin("policy")
    controller.gate.confirm(epoch, "policy")
    entered, responses = threading.Event(), []

    def wait():
        entered.set()
        return feedback(newer_than=time.monotonic(), timeout_s=5)

    thread = threading.Thread(target=lambda: responses.append(controller.execute([[0.0] * 14], epoch, wait)))
    thread.start()
    assert entered.wait(1)
    controller.admit(dict(source="human", episode_id="e"))
    thread.join(0.5)
    assert not thread.is_alive(), "cancellation must wake feedback wait, not wait its original timeout"
    assert responses == [dict(cancelled=True, executed_steps=0)]
    assert not runtime.published

def test_worker_futures_are_matched_by_request_id_not_reply_order():
    import io
    import queue
    import threading
    from types import SimpleNamespace
    from enactive.runtime.simulator.agx_cobot.client import _AgxCobotWorkerProcess

    worker = object.__new__(_AgxCobotWorkerProcess)
    worker._request_lock = threading.Lock()
    worker._pending_lock = threading.Lock()
    worker._pending = {}
    worker._sequence = 0
    worker._reader_error = None
    worker._process = SimpleNamespace(stdin=io.BytesIO())
    execute = worker.request_async(dict(command="execute", joint_targets=[[0.0] * 14]))
    takeover = worker.request_async(dict(command="control_source", source="human", episode_id="e"))
    replies = queue.Queue()
    for value in (dict(ok=True, request_id=2, phase="HUMAN"), dict(ok=True, request_id=1, cancelled=True), EOFError()):
        replies.put(value)

    def read():
        result = replies.get(timeout=1)
        if isinstance(result, BaseException):
            raise result
        return result

    worker._read_response = read
    worker._read_responses()
    assert takeover.result()["phase"] == "HUMAN"
    assert execute.result()["cancelled"]
    assert not worker._pending

def test_previous_episode_thread_token_cannot_publish_in_new_episode():
    runtime, controller = runtime_controller()
    old = controller.gate
    old_epoch = old.begin("human")
    old.confirm(old_epoch, "human")
    old.confirm(old.begin("end"), "end")
    controller.begin_episode("next")
    epoch = controller.gate.begin("human")
    controller.gate.confirm(epoch, "human")
    assert epoch == old_epoch  # Epochs repeat, episode ownership must not.
    controller.local.token = (old_epoch, "human")
    controller.local.gate = old
    with pytest.raises(ControlCancelled):
        runtime._publish(runtime.current)
    assert not runtime.published


def test_worker_pipe_accepts_takeover_while_execute_is_running(tmp_path, monkeypatch):
    """Use the real framed pipe, reader, receiver and command queue; replace only robot I/O."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time
    from enactive.runtime.simulator.agx_cobot import client as agx_cobot

    worker_entry = tmp_path / "worker.py"
    repo = Path(__file__).resolve().parents[2]
    worker_entry.write_text(f'''
import sys
sys.path.insert(0, {str(repo)!r})
import time
from enactive.runtime.simulator.agx_cobot import worker as worker
from enactive.runtime.simulator.agx_cobot.intervention import AgxInterventionRuntime
from tools.ci.test_cobot_intervention import FakeRuntime, verified_config

class Robot(FakeRuntime, worker.Ros2CobotRuntime):
    def __init__(self, config, motion_enabled, np, *, initially_armed):
        super().__init__()
        self.motion_enabled = motion_enabled
        self._motion_authorized = initially_armed
        self._intervention = self.controller = AgxInterventionRuntime(self, verified_config())

    def execute(self, targets, *, record_feedback=False):
        while True:
            self.controller.check_execution()
            time.sleep(0.01)

    def close(self):
        self.controller.close()

worker.Ros2CobotRuntime = Robot
worker._run()
''')
    popen = subprocess.Popen

    def launch(argv, **kwargs):
        return popen([*argv[:-1], str(worker_entry)], **kwargs)

    monkeypatch.setattr(agx_cobot.ros, "build_environment", lambda *args, **kwargs: dict(os.environ))
    monkeypatch.setattr(agx_cobot.subprocess, "Popen", launch)
    worker = agx_cobot._AgxCobotWorkerProcess(
        python=Path(sys.executable), config=agx_cobot.load_agx_cobot_config(agx_cobot.AGX_COBOT_DEFAULT_CONFIG),
        motion_enabled=True,
    )
    try:
        worker.request({"command": "control_begin", "episode_id": "e"})
        state = worker.request({"command": "control_source", "episode_id": "e", "source": "policy"})
        execution = worker.request_async({"command": "execute", "joint_targets": [[0.0] * 14],
                                          "control_epoch": state["control_epoch"]})
        time.sleep(0.05)
        started = time.monotonic()
        transition = worker.request_async({"command": "control_source", "episode_id": "e", "source": "hold"})
        assert execution.result(timeout=2)["cancelled"] is True
        assert transition.result(timeout=2)["phase"] == "SAFE_HOLD"
        assert time.monotonic() - started < 1.0
    finally:
        worker.close()
    assert worker._process.poll() == 0
