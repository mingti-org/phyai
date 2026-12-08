"""Subprocess fixture: no CUDA, no model weights and no simulator assets."""

import argparse
import json
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from enactive.core.common.episode_scheduler_protocol import SCHEMA, SchedulerClient, atomic_json


def worker(*, recycle_on_scene_change=False, hang_on_recycle=False):
    client = SchedulerClient.from_environment()
    scene_path = None
    if hang_on_recycle:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        response = client.claim(scene_path=scene_path, recycle_on_scene_change=recycle_on_scene_change)
        if response.get("stop"):
            if hang_on_recycle and response.get("reason") == "scene_change":
                while True:
                    time.sleep(1)
            return
        task = response.get("task")
        if task is None:
            time.sleep(response["wait_seconds"])
            continue
        payload = task["payload"]
        once = Path(payload.get("once_file", task["result_path"] + ".once"))
        once.parent.mkdir(parents=True, exist_ok=True)
        if payload.get("crash_before_start") and not once.exists():
            once.touch()
            os._exit(12)
        client.start(task)
        scene_path = payload.get("scene_path")
        start = time.time()
        if payload.get("crash_always"):
            os._exit(13)
        delay = payload.get("delay", 0)
        if task["generation"] == 1:
            delay = payload.get("first_generation_delay", delay)
        time.sleep(delay)
        if payload.get("publish_gate"):
            while not Path(payload["publish_gate"]).exists():
                time.sleep(.01)
        row = {"id": task["key"], "worker": client.worker, "generation": client.generation,
               "scene_path": scene_path, "start": start,
               "end": time.time(), "success": False}
        if payload.get("row"):
            row = payload["row"]
        if payload.get("collection"):
            from enactive.data.dagger.record_io import append_record, record_index_receipt
            index = Path(task["result_path"]).parent / "dagger_samples" / "all_samples.jsonl"
            index.parent.mkdir(parents=True, exist_ok=True)
            crash = payload.get("crash_after_records") and not once.exists()
            append_record(index, {"assignment_id": task["lease_id"], "env_id": client.worker,
                "episode_id": payload["episode_id"], "scene_id": payload["scene_path"],
                "step_id": 1, "image_path": str(index.parent / "frame.png"),
                "teacher_actions_discrete": [1], "loss_weights": [1.0], "correction_weight": 1.0,
                "failure_type": "failed-attempt" if crash else "committed"})
            if crash:
                once.touch()
                os._exit(19)
            row["server_episode_end"] = {"status": "success", "dagger_receipt": record_index_receipt(index)}
        if payload.get("crash_after_publish") and not once.exists():
            once.touch()
            path = Path(task["result_path"])
            atomic_json(path, row)
            atomic_json(path.parent / "completion.json", {"schema": SCHEMA, "key": task["key"],
                        "lease_id": task["lease_id"], "result_path": str(path)})
            os._exit(14)
        client.complete(task, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("worker", "server", "empty-worker", "recycling-worker", "recycling-worker-hang"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.kind == "worker":
        worker()
    elif args.kind.startswith("recycling-worker"):
        worker(recycle_on_scene_change=True, hang_on_recycle=args.kind.endswith("-hang"))
    elif args.kind == "server":
        signal.signal(signal.SIGUSR1, lambda *_: os._exit(17))
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"status": "success"}).encode())
            def log_message(self, *_args):
                pass
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
