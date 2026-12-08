from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from enactive.runtime.simulator.habitat import HabitatSimulatorClient
from enactive.runtime.simulator.base import EpisodeSpec
from enactive.runtime.simulator.remote.habitat.service import HabitatFarmWorkerService
from enactive.runtime.simulator.remote.habitat import service


HABITAT_HOOK = Path(__file__).resolve().parents[2] / "scripts/entrypoints/eval/clients/habitat.sh"


@pytest.mark.parametrize("entrypoint", ["live", "farm"])
def test_habitat_default_config_loads_from_benchmark(tmp_path, monkeypatch, entrypoint):
    monkeypatch.chdir(tmp_path)
    benchmark = tmp_path / "benchmark"
    config = benchmark / "scripts/eval/configs/vln_r2r_no_oracle.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    if entrypoint == "farm":
        monkeypatch.setattr(
            service, "NativeWorkerProcess",
            lambda python, request, **options: HabitatSimulatorClient(**request["options"]),
        )
        client = HabitatFarmWorkerService(env_id="test")._new_client({"root": "benchmark"})
    else:
        client = HabitatSimulatorClient(config_path="", habitat_root="benchmark")
    episode = SimpleNamespace(episode_id="70", scene_id="scene-1")
    native = SimpleNamespace(Env=lambda *, config: SimpleNamespace(episodes=[episode]))

    def get_config(config_path):
        assert Path(config_path) == config
        assert Path.cwd() == benchmark
        return {}

    monkeypatch.setattr(client, "_import_habitat", lambda: (native, get_config))
    monkeypatch.setattr(client, "_configure_habitat_config", lambda *args: None)
    assert [item.episode_id for item in client.episodes()] == ["70"]


def test_habitat_missing_config_fails_before_entering_benchmark(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "benchmark").mkdir()
    client = HabitatSimulatorClient(config_path="missing.yaml", habitat_root="benchmark")
    monkeypatch.setattr(client, "_import_habitat", lambda: pytest.fail("unexpected Habitat import"))
    with pytest.raises(FileNotFoundError, match=r"benchmark/missing\.yaml"):
        client.episodes()
    assert Path.cwd() == tmp_path


@pytest.mark.parametrize("episode_id, scene", [("missing", "room"), ("known", "missing")])
def test_habitat_reset_does_not_use_a_different_episode(episode_id, scene):
    client = HabitatSimulatorClient(config_path="")
    known = SimpleNamespace(episode_id="known", scene_id="room")
    client._env = SimpleNamespace(
        current_episode=known,
        episodes=[known],
        reset=lambda: pytest.fail("invalid episode must fail before native reset"),
    )

    with pytest.raises(ValueError, match="Habitat episode not found"):
        client.reset(EpisodeSpec(episode_id, "requested task", scene))

    assert client._env.current_episode is known


def test_habitat_farm_reset_uses_each_slots_configuration(monkeypatch):
    worker = HabitatFarmWorkerService(env_id="test", default_client={"eval_split": "val_unseen"})
    worker.start({"slots_per_worker": 2})
    opened = []
    closed = []

    def new_client(config):
        split = config["eval_split"]
        opened.append(split)

        def request(message):
            if message["command"] == "observation":
                return {"observation": {"split": split}}
            assert message["command"] == "reset"
            return {"ok": True}

        return SimpleNamespace(
            request=request,
            close=lambda: closed.append(split),
        )

    monkeypatch.setattr(worker, "_new_client", new_client)
    worker.reset({"slot_index": 0})
    worker.reset({"slot_index": 1, "client": {"eval_split": "val_seen"}})
    worker.reset({"slot_index": 0, "client": {"eval_split": "val_seen"}})

    assert worker.observation({"slot_index": 0})["observation"]["split"] == "val_seen"
    assert opened == ["val_unseen", "val_seen", "val_seen"]
    assert closed == ["val_unseen"]

    worker.reset({"slot_index": 0})
    assert worker.observation({"slot_index": 0})["observation"]["split"] == "val_unseen"
    assert worker.observation({"slot_index": 1})["observation"]["split"] == "val_seen"
    worker.reset({"slot_index": 1, "client": {"eval_split": "val_seen"}})
    assert opened == ["val_unseen", "val_seen", "val_seen", "val_unseen"]


def test_habitat_farm_failed_reset_discards_its_client(monkeypatch):
    worker = HabitatFarmWorkerService(env_id="test")
    opened = []
    closed = []

    def new_client(config):
        index = len(opened)
        opened.append(config)

        def request(message):
            assert message["command"] == "reset"
            if message["episode"].episode_id == "missing":
                raise RuntimeError("invalid episode")
            return {"ok": True}

        return SimpleNamespace(request=request, close=lambda: closed.append(index))

    monkeypatch.setattr(worker, "_new_client", new_client)
    assert worker.reset({"episode": {"episode_id": "one"}})["ok"]
    with pytest.raises(RuntimeError, match="invalid episode"):
        worker.reset({"episode": {"episode_id": "missing"}})
    assert closed == [0]
    assert worker.health()["active_slots"] == 0
    assert worker.reset({"episode": {"episode_id": "two"}})["ok"]
    assert len(opened) == 2


def test_habitat_farm_serves_other_slots_during_a_slow_reset(monkeypatch):
    worker = HabitatFarmWorkerService(env_id="test")
    worker.start({"slots_per_worker": 2})
    reset_entered, release_reset = Event(), Event()

    def new_client(config):
        def request(message):
            if message["command"] == "reset" and config.get("slow"):
                reset_entered.set()
                assert release_reset.wait(timeout=10)
            return {"done": True}

        return SimpleNamespace(request=request, close=lambda: None)

    monkeypatch.setattr(worker, "_new_client", new_client)
    worker.reset({"slot_index": 1})
    with service._worker_server(worker, host="127.0.0.1", port=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                reset = pool.submit(
                    service.post_json, f"{base}/reset",
                    {"slot_index": 0, "client": {"slow": True}}, timeout=10,
                )
                try:
                    assert reset_entered.wait(timeout=3)
                    neighbor = pool.submit(service.post_json, f"{base}/done", {"slot_index": 1}, timeout=3)
                    assert neighbor.result(timeout=3)["done"] is True
                    close = pool.submit(service.post_json, f"{base}/close", {"slot_index": 0}, timeout=10)
                    assert not close.done()
                finally:
                    release_reset.set()
                assert reset.result(timeout=3)["ok"] is True
                assert close.result(timeout=3)["ok"] is True
        finally:
            server.shutdown()
            thread.join(timeout=3)
            worker.stop()


@pytest.mark.parametrize("initialized", [True, False])
def test_habitat_hook_bootstrap(tmp_path, initialized):
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    if initialized:
        evaluator = benchmark / "scripts/eval/eval_main.py"
        evaluator.parent.mkdir(parents=True)
        evaluator.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        interpreter = tmp_path / ".venv/bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(sys.executable)
    result = subprocess.run(
        ["bash", str(HABITAT_HOOK)],
        env={
            **os.environ,
            "REPO_ROOT": str(tmp_path),
            "OUT": str(output),
            "PORT": "19998",
            "GPU": "0",
            "IDS": "70,76",
            "HABITAT_ROOT": "benchmark",
            "HABITAT_PYTHON": ".venv/bin/python",
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if initialized:
        assert result.returncode == 0, (result.stderr, (output / "client.log").read_text())
        args = json.loads((output / "client.log").read_text())
        for flag, expected in (("--policy-port", "19998"), ("--eval_episode_ids", "70,76")):
            assert args[args.index(flag) + 1] == expected
    else:
        assert result.returncode == 2
        assert "git submodule update --init -- benchmarks/Habitat-Navigation-Benchmark" in result.stderr
