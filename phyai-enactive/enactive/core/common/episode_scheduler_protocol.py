"""Small JSON control protocol, also imported by Python 3.9 native clients."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from collections.abc import Callable
from pathlib import Path

from enactive.core.common.file_lock import FileLock
from enactive.core.common.json_utils import atomic_write_path


SCHEMA = "enactive_episode_scheduler_v1"
MAX_MESSAGE_BYTES = 1024 * 1024


class SchedulerResultRejected(RuntimeError):
    """The coordinator rejected a native result before committing the lease."""


def atomic_json(path, payload):
    with atomic_write_path(Path(path)) as temporary:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())


def stable_digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def episode_seed(benchmark_seed, dataset_identity, episode_key, repetition_id=0):
    return int(stable_digest([int(benchmark_seed), dataset_identity, episode_key, repetition_id])[:8], 16)


def completion_pointer(*, lease_id: str, key: str, path: Path) -> dict[str, str]:
    return {"schema": SCHEMA, "lease_id": lease_id, "key": key, "result_path": str(path)}


def process_identity(pid=None):
    pid = int(pid or os.getpid())
    stat = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "start_ticks": int(stat[19]),
        "pgid": int(stat[2]),
        "hostname": socket.gethostname(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def register_native_process(marker: Path, pid: int) -> None:
    """Record the native process identity under its supervised generation."""
    owner = json.loads(marker.read_text(encoding="utf-8"))
    group = os.getpgrp()
    child = process_identity(pid)
    if owner["pid"] != group or owner != process_identity(group) or child["pgid"] != group:
        raise RuntimeError("native worker does not belong to the registered process group")
    atomic_json(marker.with_name("native_process.json"), {"owner": owner, "child": child})


class SchedulerClient:
    """One short connection per control event; no policy tensors cross this socket."""

    def __init__(self, address, token, worker, generation):
        host, port = address.rsplit(":", 1)
        if host != "127.0.0.1":
            raise ValueError("scheduler control must be local to this node")
        self.address = (host, int(port))
        self.token = token
        self.worker = str(worker)
        self.generation = int(generation)

    @classmethod
    def from_environment(cls):
        address = os.environ.get("ENACTIVE_SCHEDULER_ADDRESS")
        if not address:
            return None
        return cls(address, os.environ["ENACTIVE_SCHEDULER_TOKEN"],
                   os.environ["ENACTIVE_SCHEDULER_WORKER"], os.environ["ENACTIVE_SCHEDULER_GENERATION"])

    def request(self, operation, **payload):
        message = dict(payload, operation=operation, token=self.token,
                       worker=self.worker, generation=self.generation)
        encoded = json.dumps(message, allow_nan=False).encode("utf-8") + b"\n"
        if len(encoded) > MAX_MESSAGE_BYTES:
            raise ValueError("scheduler control message too large")
        with socket.create_connection(self.address, timeout=30) as connection:
            connection.sendall(encoded)
            with connection.makefile("rb") as stream:
                response = stream.readline(MAX_MESSAGE_BYTES + 1)
        if len(response) > MAX_MESSAGE_BYTES or not response.endswith(b"\n"):
            raise RuntimeError("invalid scheduler response")
        result = json.loads(response)
        if not result.get("ok"):
            error_type = SchedulerResultRejected if result.get("result_rejected") is True else RuntimeError
            raise error_type(result.get("error", "scheduler request failed"))
        return result

    def claim(self, *, scene_path=None, recycle_on_scene_change=False):
        payload = {"scene_path": scene_path} if scene_path else {}
        if recycle_on_scene_change:
            payload["recycle_on_scene_change"] = True
        return self.request("claim", **payload)

    def start(self, task):
        return self.request("start", lease_id=task["lease_id"], key=task["key"])

    def complete(
        self, task: dict, row: dict, *, validate_result: Callable[[dict, Path], None] | None = None,
    ) -> dict:
        """Publish one native result per lease and allow identical notifications to be retried."""
        path = Path(task["result_path"])
        marker = path.with_name("completion.json")
        pointer = completion_pointer(lease_id=task["lease_id"], key=task["key"], path=path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(path.with_name(".completion.lock")):
            already_published = marker.exists()
            if already_published:
                if json.loads(marker.read_text(encoding="utf-8")) != pointer:
                    raise ValueError("completion pointer does not match active lease")
                previous_result = json.loads(path.read_text(encoding="utf-8"))
                if stable_digest(previous_result) != stable_digest(row):
                    raise ValueError("episode result differs from the already published result")
            else:
                atomic_json(path, row)
            if validate_result is not None:
                validate_result(task, path)
            if not already_published:
                atomic_json(marker, pointer)
            try:
                return self.request("complete", lease_id=task["lease_id"], key=task["key"])
            except SchedulerResultRejected:
                marker.unlink()
                raise

    def session(self, task, identity):
        return self.request("session", key=task["key"], lease_id=task["lease_id"], identity=identity)

    def error(self, task, message, *, invalid=False):
        from enactive.core.common.policy_protocol import resource_error_kind
        # This does NOT release the lease. The supervisor first confirms process exit.
        return self.request("error", key=task["key"], lease_id=task["lease_id"],
                            error=f"{type(message).__name__}: {message}"[:4000], invalid=bool(invalid),
                            error_kind=resource_error_kind(message))


def supervised_exec():
    """Write identity BEFORE exec; children inherit the registered process group."""
    marker = Path(os.environ["ENACTIVE_PROCESS_MARKER"])
    atomic_json(marker, process_identity())
    # No child may initialize a simulator/model until the supervisor persists its identity.
    permit = marker.with_name("permit.json")
    deadline = time.monotonic() + 30
    while not permit.is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("supervisor did not acknowledge process registration")
        time.sleep(0.02)
    command = sys.argv[1:]
    if not command:
        raise ValueError("missing supervised command")
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    supervised_exec()
