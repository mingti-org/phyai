"""OVON canonical client contracts using a tiny fake native worker."""

from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from enactive.runtime.client.deploy import _run_one_episode
from enactive.runtime.simulator import SIMULATOR_CLIENTS
from enactive.runtime.simulator import ovon
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.inference.navigation.action_execution import trajectory_endpoint_requests_stop


ROOT = Path(__file__).resolve().parents[2]


def response(*, stop=False, chunk=None, horizon=8):
    return CanonicalAdapter(debug_dir_fallback=Path(".")).action_response(
        SimulatorActionPlan(
            wants_stop=stop,
            action_chunk=np.zeros((16, 4), dtype=np.float32) if chunk is None else chunk,
            trajectory_representation="step_delta",
            execute_horizon=horizon,
        )
    )


class Worker:
    def __init__(self, python, options, *, worker_script=None):
        self.commands = []
        self.views = options["rgb_view_names"]
        self.native_step = 0
        self.hello = {
            "ovon_commit": ovon.OVON_COMMIT,
            "actions": {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"},
            "max_episode_steps": 500,
            "config": {"habitat": {"simulator": {"forward_step_size": 0.25, "turn_angle": 30}}},
            "versions": {},
            "episodes": [
                {
                    "dataset_index": index,
                    "episode_id": "0",
                    "scene_id": f"hm3d/val/scene{index}/scene{index}.basis.glb",
                    "object_category": "bench",
                }
                for index in range(2)
            ],
        }

    def request(self, command):
        self.commands.append(command)
        if command["command"] == "reset":
            self.native_step = 0
            done = False
        else:
            self.native_step += 1
            done = command["action"] == 0 or self.native_step >= 500
        return {
            "pose": [0.0, 0.0, 0.0],
            "rgb_views": {
                name: np.full((3, 4, 3), index, dtype=np.uint8)
                for index, name in enumerate(self.views)
            },
            "depth": np.ones((3, 4), dtype=np.float32),
            "camera_height": 1.5,
            "native_step": self.native_step,
            "done": done,
            "termination_reason": "model_stop" if done else "",
            "metrics": {
                "distance_to_goal": 1.0,
                "success": 0.0,
                "spl": 0.0,
                "soft_spl": 0.25,
            },
            "execution": {},
        }

    def close(self):
        pass


def make_client(monkeypatch, tmp_path, views=("front",), worker=Worker):
    monkeypatch.setattr(ovon, "NativeWorkerProcess", worker)
    client = ovon.OVONSimulatorClient(
        env_root="/not-opened",
        env_python=sys.executable,
        output=str(tmp_path),
        current_view_names=tuple(views),
        scenes_dir="/scenes",
    )
    client.reset(client.episodes()[0])
    return client


def test_default_task_enables_sliding_and_resolves_budget_from_worker_options(monkeypatch, tmp_path):
    class ConfigWorker(Worker):
        def __init__(self, python, options, *, worker_script=None):
            config = Path(options["config"])
            assert config == ovon.DEFAULT_CONFIG
            native = yaml.safe_load(config.read_text())["habitat"]
            assert native["simulator"]["habitat_sim_v0"]["allow_sliding"] is True
            assert options["max_episode_steps"] == 500
            super().__init__(python, options)

    client = make_client(monkeypatch, tmp_path, worker=ConfigWorker)
    client.close()


@pytest.mark.parametrize("views", [("front",), NAVIGATION_RGB_VIEWS])
def test_prompt_views_and_canonical_observation(monkeypatch, tmp_path, views):
    client = make_client(monkeypatch, tmp_path, views)
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {"observation": client.prepare_observation_for_act(client.get_observation())}
    )
    assert "ovon" in SIMULATOR_CLIENTS
    assert parsed.instruction == "Find a bench."
    assert list(parsed.rgb_views) == list(views)
    assert parsed.raw["navigation_task"] == "objectnav"
    assert parsed.raw["stop_endpoint_threshold_m"] == 0.1
    assert parsed.raw["motion_yaw_tolerance_deg"] == 15.0


@pytest.mark.parametrize("category", ["plant", "sofa", "tv stand", "refrigerator"])
def test_open_vocabulary_category_is_not_relabelled(monkeypatch, tmp_path, category):
    class CategoryWorker(Worker):
        def __init__(self, python, options, *, worker_script=None):
            super().__init__(python, options)
            self.hello["episodes"][0]["object_category"] = category

    client = make_client(monkeypatch, tmp_path, worker=CategoryWorker)
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {"observation": client.prepare_observation_for_act(client.get_observation())}
    )
    assert parsed.instruction == f"Find a {category}."
    assert client.episodes()[0].extra["object_category"] == category
    assert client._worker.hello["episodes"][0]["object_category"] == category
    client.close()


def test_explicit_stop_threshold_reaches_policy_request(monkeypatch, tmp_path):
    monkeypatch.setenv("ENACTIVE_SIM_OVON_STOP_ENDPOINT_THRESHOLD_M", "0.25")
    client = make_client(monkeypatch, tmp_path)
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {"observation": client.prepare_observation_for_act(client.get_observation())}
    )
    assert parsed.raw["stop_endpoint_threshold_m"] == 0.25
    client.close()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_stop_threshold_rejected(monkeypatch, tmp_path, value):
    monkeypatch.setenv("ENACTIVE_SIM_OVON_STOP_ENDPOINT_THRESHOLD_M", value)
    with pytest.raises(ValueError, match="STOP endpoint threshold"):
        make_client(monkeypatch, tmp_path)


def test_continuous_chunk_uses_habitat_discrete_actions():
    forward = np.zeros((16, 4), dtype=np.float32)
    forward[:, 0] = 0.25 / 8
    actions, diagnostics = ovon.discrete_actions_from_response(
        response(chunk=forward), step_size=0.25, turn_angle_deg=30
    )
    assert actions == [1]
    assert not diagnostics["forward_fallback"]

    turn = np.zeros((16, 4), dtype=np.float32)
    turn[0, 3] = 30
    actions, _ = ovon.discrete_actions_from_response(
        response(chunk=turn), step_size=0.25, turn_angle_deg=30
    )
    assert actions == [2]


def test_stop_and_empty_non_stop_are_distinct(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    client.apply_actions(response(stop=True))
    assert client._worker.commands[-1] == {
        "command": "step", "action": 0, "execution_owner": "student"
    }
    assert client.is_done()

    actions, diagnostics = ovon.discrete_actions_from_response(
        response(), step_size=0.25, turn_angle_deg=30
    )
    assert actions == [1] and diagnostics["forward_fallback"]


def test_ovon_endpoint_stop_preserves_meaningful_turn():
    assert trajectory_endpoint_requests_stop(
        0.25, 7.5, motion_yaw_tolerance_deg=15.0, preserve_net_yaw=True, threshold_m=0.25
    )
    # OVON turns in 30 degree increments.  A 10 degree residual rounds to no
    # native turn and must be STOP rather than the empty-plan forward fallback.
    assert trajectory_endpoint_requests_stop(
        0.25, 10, motion_yaw_tolerance_deg=15.0, preserve_net_yaw=True, threshold_m=0.25
    )
    assert not trajectory_endpoint_requests_stop(
        0.25, 30, motion_yaw_tolerance_deg=15.0, preserve_net_yaw=True, threshold_m=0.25
    )


def test_one_episode_delivers_stop_and_episode_end_ack(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    ended = []
    policy = NS(
        act=lambda _: response(stop=True),
        end_episode=lambda **kwargs: ended.append(kwargs) or {"status": "success"},
    )
    row = _run_one_episode(
        client,
        policy,
        tmp_path,
        spec=client.episodes()[0],
        episode_index=0,
    )
    assert client._worker.commands[-1] == {
        "command": "step", "action": 0, "execution_owner": "student"
    }
    assert row["termination_info"]["schema"] == "ovon_episode_result_v1"
    assert row["termination_info"]["native_complete"]
    assert row["server_episode_end"] == {"status": "success"}
    assert ended[0]["observation"]["native_step"] == 1


def test_invalid_benchmark_episode_skips_policy_and_keeps_typed_result(monkeypatch, tmp_path):
    class InvalidWorker(Worker):
        def request(self, command):
            row = super().request(command)
            if command["command"] == "reset":
                row.update(
                    {
                        "done": True,
                        "termination_reason": "invalid_benchmark_episode",
                        "benchmark_error": {
                            "kind": "non_finite_native_metrics",
                            "metrics": ["distance_to_goal", "spl", "soft_spl"],
                            "episode_geodesic_distance": 4.5,
                        },
                        "metrics": {
                            "distance_to_goal": None,
                            "success": 0.0,
                            "spl": None,
                            "soft_spl": None,
                        },
                    }
                )
            return row

    client = make_client(monkeypatch, tmp_path, worker=InvalidWorker)
    ended = []
    policy = NS(
        act=lambda _: pytest.fail("policy must not run for a terminal reset"),
        end_episode=lambda **kwargs: ended.append(kwargs) or {"status": "not_started"},
    )
    row = _run_one_episode(
        client,
        policy,
        tmp_path,
        spec=client.episodes()[0],
        episode_index=0,
    )
    assert row["num_act_calls"] == 0
    assert row["termination_kind"] == "invalid_benchmark_episode"
    assert row["termination_info"]["benchmark_valid"] is False
    assert row["termination_info"]["metrics"]["distance_to_goal"] is None
    assert ended == []
    assert row["server_episode_end_skipped"] == "policy_not_started"
    assert "server_episode_end" not in row
    assert "server_episode_end_error" not in row


def test_ovon_launcher_uses_explicit_client_python(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    python = tmp_path / "client-python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$OUT/arguments"\n')
    python.chmod(0o755)
    env = {
        **os.environ,
        "REPO_ROOT": str(tmp_path),
        "OUT": str(output),
        "GPU": "0",
        "PORT": "12345",
        "TARGET": "0",
        "OVON_ROOT": "/data/ovon",
        "OVON_PYTHON": "/native/python",
        "OVON_SCENES_DIR": "/data/scenes",
        "ENACTIVE_CLIENT_PYTHON": str(python),
    }
    subprocess.run(
        ["bash", str(ROOT / "scripts/entrypoints/eval/clients/ovon.sh")],
        env=env,
        check=True,
    )
    arguments = (output / "arguments").read_text().splitlines()
    assert arguments[arguments.index("--backend") + 1] == "ovon"
    assert arguments[arguments.index("--timeout") + 1] == "0"
    assert arguments[arguments.index("--eval-split") + 1] == "val_seen"
