from __future__ import annotations

from types import SimpleNamespace

import pytest

from enactive.training.rl.backends.ue import UEBackend
from enactive.training.rl.env_workers import ue as runtime
from enactive.training.rl.env_workers import ue_dispatch
from enactive.runtime.simulator.remote.ue.worker_client import build_start_payload, build_supervisor_payload


def test_preflight_and_environment_send_the_same_worker_protocol(monkeypatch) -> None:
    worker = {
        "env_id": "ue-1", "url": "http://worker:9010/", "ue_worker_url": "http://ue:9020",
        "slots_per_worker": 2, "host": "worker", "launcher": "launch.cmd", "ue_log": "ue.log",
    }
    supervisor = {"url": "http://supervisor:9000", "start_services": True, "service_host": "0.0.0.0"}
    config = {"workers": [worker], "env": {"ue": {"worker_supervisor": supervisor, "gateway_port": 5810}}}
    plan = SimpleNamespace(config=config, model_max_chunks=8)
    env = runtime.UEEnv.__new__(runtime.UEEnv)
    env.workers = [worker]
    env.worker_supervisor = supervisor
    env.gateway_url = "http://127.0.0.1:5810"
    env.model_max_chunks = 8
    calls = []
    monkeypatch.setattr(ue_dispatch, "post_worker_control", lambda *args: calls.append(args))
    monkeypatch.setattr(ue_dispatch, "wait_for_workers_ready", lambda *args, **kwargs: None)

    env._start_workers()
    env._start_worker_services()

    backend = UEBackend()
    assert calls == [
        (worker["url"], "start", backend.worker_start_payload(plan, worker)),
        (supervisor["url"], "start_services", backend.worker_supervisor_payload(config)),
    ]
    assert calls[0][2]["slots_per_worker"] == 2
    assert calls[1][2]["workers"][0]["port"] == 9010


def test_worker_payload_keeps_explicit_ports_and_caller_gateway() -> None:
    worker = {"env_id": "ue-1", "url": "http://[::1]:9010/", "service_port": 9011, "ue_worker_url": "http://ue:9020"}
    assert build_supervisor_payload([worker], {})["workers"][0]["port"] == 9011
    assert build_start_payload(worker, gateway_url="http://gateway:5812/", model_max_chunks=7) == {
        "gateway_url": "http://gateway:5812", "model_max_chunks": 7,
        "ue_worker_url": "http://ue:9020", "slots_per_worker": 1,
    }


@pytest.mark.parametrize("slots", [0, -1])
def test_worker_start_rejects_invalid_slot_count(slots) -> None:
    with pytest.raises(ValueError, match="slots_per_worker"):
        build_start_payload(
            {"ue_worker_url": "http://ue:9020", "slots_per_worker": slots},
            gateway_url="http://gateway:5810", model_max_chunks=8,
        )


@pytest.mark.parametrize("backend,require_running,expected_requests", [
    ("ue", True, 2), ("habitat", True, 1),
    ("ue", False, 1), ("habitat", False, 1),
])
def test_shared_health_polling_preserves_backend_readiness(
    monkeypatch, backend, require_running, expected_requests,
) -> None:
    from enactive.runtime.simulator.remote import http
    from enactive.runtime.simulator.remote.habitat.worker_client import wait_for_habitat_workers_ready
    from enactive.runtime.simulator.remote.ue.worker_client import wait_for_workers_ready

    calls = []

    def health(url, *, timeout):
        calls.append((url, timeout))
        return {
            "ok": True, "running": require_running,
            "last_next_batch_time": 0.0 if len(calls) == 1 else 1.0,
        }

    monkeypatch.setattr(http, "check_worker_health", health)
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
    if backend == "ue":
        result = wait_for_workers_ready(["http://worker/"], require_ue_ready=require_running)
    else:
        result = wait_for_habitat_workers_ready(["http://worker/"], require_running=require_running)
    assert len(calls) == expected_requests
    assert result[0]["ok"]
