"""Interactive capture through the shared deploy loop, with robot transport replaced."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from enactive.runtime.client.dashboard import Dashboard
from enactive.runtime.client.deploy import run_episodes
from enactive.runtime.client.rollout_capture import RolloutCaptureConfig, RolloutCaptureSession
from enactive.runtime.simulator.agx_cobot.client import _read_rollout_sensor_coverage
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClientCapabilities
from tools.ci.test_client_intervention import FakeBackend, FakeClient


class CapturingRobot(FakeBackend):
    name = "agx_cobot"
    motion_enabled = True
    human_intervention_enabled = True
    capabilities = SimulatorClientCapabilities(
        post_action_observation=True, human_intervention=True,
        interruptible_execution=True, rollout_capture=True,
    )
    config = SimpleNamespace(enabled_arms=("left", "right"))

    def __init__(self):
        super().__init__()
        self.recording = False

    def episodes(self):
        return [EpisodeSpec("e", "place cube", "offline")]

    def reset(self, spec):
        pass

    def reset_episode_history(self):
        pass

    def reset_episode(self, spec):
        raise AssertionError("Outcome labels must not move the robot")

    def prepare_observation_for_act(self, observation):
        return dict(observation)

    def pose_xyyaw(self):
        return 0.0, 0.0, 0.0

    def is_done(self):
        return False

    def termination_info(self):
        return {}

    def handle_policy_error(self):
        self.events.append("policy_error")

    def _write_sensors(self):
        from PIL import Image

        stamp = time.time()
        for view in ("front", "left", "right"):
            directory = self.raw / "camera" / "color" / view
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(directory / f"{stamp}.jpg")
        for arm in ("puppetLeft", "puppetRight"):
            directory = self.raw / "arm" / "jointState" / arm
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{stamp}.json").write_text(json.dumps({"position": [0.0] * 7}))

    def start_rollout_capture(self, **kwargs):
        assert not self.recording
        self.recording = True
        self.events.append("capture_start")
        self.raw = Path(kwargs["dataset_dir"]) / f"episode{kwargs['episode_index']}"
        self.raw.mkdir(parents=True)
        self.started = time.time()
        self._write_sensors()
        return {"success": True}

    def stop_rollout_capture(self, **kwargs):
        assert self.recording
        self._write_sensors()
        (self.raw / "statistic.txt").write_text(str(time.time() - self.started))
        self.recording = False
        self.events.append("capture_stop")
        return {"success": True, "sensor_coverage": _read_rollout_sensor_coverage(self.raw)}

    def close(self):
        self.events.append("close")


class Policy(FakeClient):
    def reset_action_overlap(self):
        pass

    def end_episode(self, **kwargs):
        return {"ok": True}


def test_full_episode_keeps_one_recording_through_two_corrections(tmp_path, monkeypatch):
    from enactive.runtime.client.intervention import InterventionSession

    class Finished(BaseException):
        pass

    backend, client = CapturingRobot(), Policy()
    deadline = time.monotonic() + 10

    class Operator(Dashboard):
        corrections = 0
        seen_human = False

        def set_intervention_state(self, phase, **kwargs):
            super().set_intervention_state(phase, **kwargs)
            assert backend.recording
            if phase == "POLICY":
                self.request_control("intervention:human" if self.corrections < 2 else "rollout_label:success")
            elif phase == "HUMAN":
                self.seen_human = True

        def finish_control(self, control):
            super().finish_control(control)
            if control == "intervention:human" and self.seen_human:
                self.corrections += 1
                self.seen_human = False
                self.request_control("intervention:policy")

        def wait_until_running(self):
            if "capture_stop" in backend.events:
                raise Finished()
            self.set_instruction("place cube")

    original_pump = InterventionSession.pump

    def bounded_pump(self):
        assert time.monotonic() < deadline, f"Intervention timed out in {self.state}"
        original_pump(self)

    monkeypatch.setattr(InterventionSession, "pump", bounded_pump)
    dashboard = Operator(autostart=False, mode="rollout", instruction="place cube", human_intervention=True)
    capture = RolloutCaptureSession(backend, RolloutCaptureConfig(enabled=True, output_dir=tmp_path / "raw"))
    with pytest.raises(Finished):
        run_episodes(backend, client, tmp_path / "client", max_act_calls=20, dashboard=dashboard,
                     rollout_capture=capture, human_intervention=True, save_snapshots=False)
    assert backend.events.count("capture_start") == backend.events.count("capture_stop") == 1
    assert backend.events.count("human") == 2
    assert "policy_error" not in backend.events
    assert backend.events[-1] == "close" and backend.gate.phase == "ENDED"
    assert len({obs["control_epoch"] for obs in client.observations}) == 3
    assert [obs["frame"] for obs in client.observations] == sorted({obs["frame"] for obs in client.observations})
    raw = tmp_path / "raw" / "episode0"
    outcome = json.loads((raw / "outcome.json").read_text())
    assert outcome["outcome"] == "success" and outcome["capture_complete_ok"]
    assert all(bounds["count"] == 2 for bounds in outcome["sensor_coverage"].values())
    records = [json.loads(line) for line in (raw / "control_events.jsonl").read_text().splitlines()]
    assert {r["episode_id"] for r in records} == {"e"} and records[-1]["phase"] == "ENDED"
    assert capture.episode is None
    result = next((tmp_path / "client").rglob("client_result.json"))
    assert json.loads(result.read_text())["rollout_outcome"] == "success"


def test_cobot_new_episode_changes_identity_without_changing_identity_mid_episode(tmp_path):
    from tools.ci.test_agx_cobot_client import _client

    client = _client(tmp_path, motion_enabled=False)
    try:
        client.reset(client.episodes()[0])
        first = client.get_observation()["episode_id"]
        assert client.get_observation()["episode_id"] == first
        client.reset_episode_history()
        second = client.get_observation()["episode_id"]
        assert second != first and client.get_observation()["episode_id"] == second
    finally:
        client.close()
