from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from enactive.runtime.inference.service import create_policy_app


def test_policy_service_runs_one_shutdown_coordinator() -> None:
    calls: list[str] = []

    async def close() -> None:
        calls.append("close")

    app = create_policy_app(
        status=lambda: {"status": "ok"},
        reset=lambda: {"status": "reset"},
        act=lambda _request: {"stop": False},
        close=close,
    )

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/healthz").json() == {"status": "ok"}
        assert calls == []

    assert calls == ["close"]


def test_policy_service_does_not_run_sync_callbacks_on_the_event_loop() -> None:
    reset_started = threading.Event()
    release_reset = threading.Event()

    def reset() -> dict[str, str]:
        reset_started.set()
        assert release_reset.wait(2.0)
        return {"status": "reset"}

    app = create_policy_app(
        status=lambda: {"status": "ok"},
        reset=reset,
        act=lambda _request: {"stop": False},
    )

    with TestClient(app) as client:
        reset_result: list[int] = []
        reset_thread = threading.Thread(
            target=lambda: reset_result.append(client.post("/reset").status_code),
        )
        reset_thread.start()
        assert reset_started.wait(1.0)

        started = time.monotonic()
        response = client.get("/health")
        elapsed = time.monotonic() - started

        assert response.json() == {"status": "ok"}
        assert elapsed < 0.5
        release_reset.set()
        reset_thread.join(timeout=2.0)
        assert reset_result == [200]
