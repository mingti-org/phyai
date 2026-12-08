"""Fixed H16 HTTP service using the production identity/session registry."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time

import json_numpy
import numpy as np

from enactive.runtime.inference.navigation.session_runtime import PolicySessionRuntime, SessionRuntimeRegistry
from enactive.runtime.simulator.continuous import canonical_continuous_response_fields


def probe_control():
    path = os.environ.get("INSIGHT_PROBE_CONTROL")
    return json.loads(Path(path).read_text()) if path else {}


def record_event(path, kind, **payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps({"kind": kind, "time": time.time(), "pid": os.getpid(), **payload}, allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, data)
    finally:
        os.close(descriptor)


def take_fault(control, kind, episode_id):
    fault = control.get("fault", {})
    if fault.get("kind") != kind or fault.get("episode_id") != episode_id:
        return False
    try:
        Path(fault["once_file"]).touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


async def wait_gate(control, name):
    deadline = time.monotonic() + control.get("gate_timeout", 240)
    path = Path(control["gate_dir"]) / name
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"probe gate timed out: {path}")
        await asyncio.sleep(.02)


def serve(port, events):
    control = probe_control()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    registry = SessionRuntimeRegistry(PolicySessionRuntime,
        session_capacity=int(os.environ.get("ENACTIVE_POLICY_SESSION_CAPACITY", "1")),
        inference_concurrency=int(os.environ.get("ENACTIVE_POLICY_INFERENCE_CONCURRENCY", "1")),
        failure_factory=lambda category, message: {"error": f"{category}: {message}"})

    def call(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=control.get("gate_timeout", 240) + 10)

    def log(kind, **payload):
        record_event(events, kind, port=port, **payload)

    async def act(runtime, obs):
        count = runtime.next_request_sequence
        assert obs["step_id"] == count
        history = [sample["seq"] for sample in obs["history_samples"]]
        assert history == [count]
        views = {name: {"shape": list(value.shape), "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
                 for name, value in obs["rgb_views"].items()}
        assert set(views) == {"front", "left", "right", "rear"}
        identity = dict(zip(("assignment_id", "env_id", "episode_id"), runtime.identity))
        log("act", step=obs["step_id"], history=history, views=views, identity=identity,
            request_id=obs["request_id"], request_sequence=obs["request_sequence"],
            state=np.asarray(obs["state_xyzyaw"]).tolist())
        if count == 0 and obs["episode_id"] in control.get("start_gate_ids", []):
            log("gate", name="start", identity=identity)
            await wait_gate(control, "start")
        if count == 1 and obs["episode_id"] == control.get("hold_episode_id"):
            log("gate", name="hold", identity=identity)
            await wait_gate(control, "hold")
        if take_fault(control, "server_exit", obs["episode_id"]):
            os._exit(17)
        actions = np.tile([0.03, -0.02, 0.4, 1.0], (16, 1)).astype(np.float32)
        if count == 0:
            actions[2] = [0.6, 0.8, -0.7, 60.0]
        else:
            actions[:, 0] = -0.03
        result = {"stop": count >= 2}
        if not result["stop"]:
            result.update(canonical_continuous_response_fields(actions, trajectory_representation="step_delta",
                                                               execute_horizon=8, consumer="fixture"))
        return result

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, payload, status=200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                self.wfile.write(json_numpy.dumps(payload).encode())
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.reply({"status": "ok", "action_chunking_modes": ["sync"],
                        "model_id": "fixed-h16-protocol-fixture", **call(registry.metrics())})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            payload = json_numpy.loads(raw.decode())
            try:
                if self.path == "/episode_end":
                    identity = tuple(payload[field] for field in ("assignment_id", "env_id", "episode_id"))
                    result = call(registry.end(identity=identity, event_id=payload["event_id"], payload=payload))
                    result = {"status": "success", "event_id": result["event_id"]}
                    log("episode_end", **payload)
                    if take_fault(control, "ack_lost", payload["episode_id"]):
                        self.close_connection = True
                        return
                elif self.path == "/act":
                    obs = payload["observation"]
                    identity = tuple(obs[field] for field in ("assignment_id", "env_id", "episode_id"))
                    result = call(registry.handle(identity=identity, request_id=obs["request_id"],
                        request_sequence=obs["request_sequence"], reset=obs["reset"],
                        payload_hash=hashlib.sha256(raw).hexdigest(), payload=obs, mutate=act))
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    if take_fault(control, "request_timeout", obs["episode_id"]):
                        time.sleep(1)
                else:
                    raise ValueError(f"unexpected endpoint: {self.path}")
                self.reply(result)
            except Exception as exc:
                log("protocol_error", error=str(exc))
                self.reply({"error": str(exc)}, 500)

    log("server_started", session_capacity=registry.capacity)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        call(registry.close())
        loop.call_soon_threadsafe(loop.stop)
        thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--events", required=True)
    args = parser.parse_args()
    serve(args.port, args.events)
