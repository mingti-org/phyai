"""Slow successful responses must not discard episodes or kill sibling sessions."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.request

import pytest
import requests

from enactive.runtime.client.policy import EnactiveServerClient, episode_end_event_id
from enactive.evaluation.online.dynamic_pool import PoolSupervisor, ProcessSpec
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler


@pytest.fixture
def slow_policy():
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(payload)
            time.sleep(.1)
            body = json.dumps({"ok": True, "event_id": payload["event_id"]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass  # The pre-fix client abandoned an otherwise valid response.
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_port, received
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_unlimited_inference_also_waits_for_session_finalization(slow_policy, monkeypatch):
    port, received = slow_policy
    original = requests.post
    def compressed_deadline(*args, **kwargs):
        if isinstance(kwargs.get("timeout"), (int, float)):
            kwargs["timeout"] = .01
        return original(*args, **kwargs)
    monkeypatch.setattr(requests, "post", compressed_deadline)
    client = EnactiveServerClient(f"http://127.0.0.1:{port}/act", timeout=0)
    client._active_identity = ("assignment", "env", "episode")
    client._active_observation = dict(zip(("assignment_id", "env_id", "episode_id"), client._active_identity))
    result = client.end_episode(termination_kind="model_stop")
    assert result["ok"] and client._active_identity is None
    assert len(received) == 1


def test_slow_cleanup_ack_preserves_shared_server_and_sibling(tmp_path, slow_policy, monkeypatch):
    port, received = slow_policy
    scheduler = EpisodeScheduler(tmp_path, [{"key": k} for k in ("slow", "sibling")], {}, lambda *_: None)
    specs = [ProcessSpec("server:0", "server", 0, [], Path.cwd(), {}, port=port)]
    for worker in ("0", "1"):
        key = "worker:" + worker
        scheduler.state["processes"][key] = {"generation": 1, "closed": False}
        specs.append(ProcessSpec(key, "worker", 0, [], Path.cwd(), {}, server_key="server:0",
                                 session_end_event_id=episode_end_event_id))
        base = {"worker": worker, "generation": 1, "token": scheduler.token}
        lease = scheduler.dispatch({**base, "operation": "claim"})["task"]
        event = {**base, "key": lease["key"], "lease_id": lease["lease_id"]}
        scheduler.dispatch({**event, "operation": "start"})
        scheduler.dispatch({**event, "operation": "session", "identity": {
            "assignment_id": worker, "env_id": worker, "episode_id": lease["key"]}})
    manager = PoolSupervisor(scheduler, specs)
    manager.ready.add("server:0")
    server, sibling = object(), SimpleNamespace(returncode=None)
    manager.processes.update({"server:0": server, "worker:1": sibling})
    original = urllib.request.urlopen
    def compressed_deadline(*args, **kwargs):
        if kwargs.get("timeout") is not None:
            kwargs["timeout"] = .01
        return original(*args, **kwargs)
    monkeypatch.setattr(urllib.request, "urlopen", compressed_deadline)
    failures = []
    monkeypatch.setattr(manager, "_server_failure", lambda *args: failures.append(args))
    try:
        manager._close("worker:0", reason="worker exited")
        assert not failures
        assert manager.processes == {"server:0": server, "worker:1": sibling}
        assert scheduler.state["episodes"]["slow"]["status"] == "retry_wait"
        assert scheduler.state["episodes"]["sibling"]["status"] == "running"
        assert len(received) == 1
    finally:
        manager.server.close()
        scheduler.close()
