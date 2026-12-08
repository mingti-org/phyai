"""Single-owner, durable episode leases. Benchmark adapters own result validity."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import socketserver
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from enactive.core.common.file_lock import FileLock
from enactive.core.common.episode_scheduler_protocol import (
    MAX_MESSAGE_BYTES, SCHEMA, atomic_json, completion_pointer, stable_digest,
)


TERMINAL = {"completed", "exhausted", "invalid"}
RETRY_DELAYS = (5.0, 15.0, 30.0)
JOURNAL_SCHEMA = "enactive_episode_scheduler_journal_v1"
JOURNAL_CHECKPOINT_INTERVAL = 1024


class _TrackedDict(dict):
    def __init__(self, value, *, path, changed):
        dict.__init__(self)
        self._path = path
        self._changed = changed
        for key, item in value.items():
            dict.__setitem__(self, key, _tracked(item, path=(*path, key), changed=changed))

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, _tracked(value, path=(*self._path, key), changed=self._changed))
        self._changed((*self._path, key))

    def __delitem__(self, key):
        dict.__delitem__(self, key)
        self._changed((*self._path, key))

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]


class _TrackedList(list):
    def __init__(self, value, *, path, changed):
        list.__init__(self, (_tracked(item, path=(*path, index), changed=changed)
                             for index, item in enumerate(value)))
        self._path = path
        self._changed = changed

    def append(self, value):
        list.append(self, _tracked(value, path=(*self._path, len(self)), changed=self._changed))
        self._changed(self._path)

    def extend(self, values):
        for value in values:
            self.append(value)

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            value = [_tracked(item, path=self._path, changed=self._changed) for item in value]
        else:
            value = _tracked(value, path=(*self._path, key), changed=self._changed)
        list.__setitem__(self, key, value)
        self._changed(self._path)

    def pop(self, index=-1):
        value = list.pop(self, index)
        self._changed(self._path)
        return value


def _tracked(value, *, path, changed):
    if isinstance(value, dict) and not isinstance(value, _TrackedDict):
        return _TrackedDict(value, path=path, changed=changed)
    if isinstance(value, list) and not isinstance(value, _TrackedList):
        return _TrackedList(value, path=path, changed=changed)
    return value


def _apply_update(state, path, value, *, delete=False):
    target = state
    for key in path[:-1]:
        target = target[key]
    if delete:
        target.pop(path[-1], None)
    else:
        target[path[-1]] = value


class EpisodeScheduler:
    def __init__(
        self, output: Path, tasks: list[dict], contract: dict,
        validate_result: Callable[[dict, Path], None], *, clock=time.time,
        persistence_mode: str = "snapshot",
    ):
        if persistence_mode not in {"snapshot", "journal"}:
            raise ValueError("scheduler persistence_mode must be snapshot or journal")
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self._file_lock = FileLock(self.output / "scheduler.lock", blocking=False)
        self._file_lock.acquire()
        self.lock = threading.RLock()
        self.clock = clock
        self.validate_result = validate_result
        self.path = self.output / "scheduler_state.json"
        self.journal_path = self.output / "scheduler_journal.jsonl"
        self.persistence_mode = persistence_mode
        self._journal_sequence = 0
        self._journal_saves = 0
        self._dirty_paths = set()
        self._checkpoint_pending = False
        self.token = secrets.token_hex(32)
        self.allow_claims = True
        try:
            keys = [task["key"] for task in tasks]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate requested episode keys")
            for task in tasks:
                stage = task.get("payload", {}).get("scheduling_stage", 0)
                if type(stage) is not int or stage < 0:
                    raise ValueError("scheduling_stage must be a non-negative integer")
            identity = {"contract": contract, "tasks": tasks}
            if self.path.is_file():
                state = json.loads(self.path.read_text())
                self._journal_sequence = int(state.pop("_journal_sequence", 0))
                self._replay_journal(state)
                if state.get("schema") != SCHEMA or state.get("identity") != identity:
                    raise ValueError("scheduler resume contract/episode population mismatch")
            else:
                if (self.output / "run_manifest.json").exists() or (self.output / "result.json").exists():
                    raise ValueError("static Run has no scheduler ledger; use a new output directory")
                state = {
                    "schema": SCHEMA, "run_id": secrets.token_hex(12), "identity": identity,
                    "status": "running", "prefer_retry": False, "processes": {},
                    "process_failures": {}, "process_generations": {}, "resource": {},
                    "episodes": {task["key"]: {"task": task, "status": "pending", "attempts": 0,
                                               "history": []} for task in tasks},
                }
            self.state = (
                _tracked(state, path=(), changed=self._mark_dirty)
                if persistence_mode == "journal"
                else state
            )
            if not self.path.is_file():
                self.checkpoint()
            for row in self.state["episodes"].values():
                if row["status"] == "completed":
                    self._validate_published(row)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._file_lock.release()

    def _mark_dirty(self, path):
        if not path:
            return
        if path[0] in {"episodes", "processes", "process_generations", "process_failures"} and len(path) >= 2:
            path = path[:2]
        else:
            path = path[:1]
        self._dirty_paths.add(tuple(path))

    def _replay_journal(self, state):
        if not self.journal_path.is_file():
            return
        raw_data = self.journal_path.read_bytes()
        if raw_data and not raw_data.endswith(b"\n"):
            # A crash may leave only the final append partially written.  The
            # coordinator lock is already held here, so discard precisely that
            # uncommitted tail before any later append can join onto it.
            valid_length = raw_data.rfind(b"\n") + 1
            with self.journal_path.open("r+b") as stream:
                stream.truncate(valid_length)
                stream.flush()
                os.fsync(stream.fileno())
            raw_data = raw_data[:valid_length]
        raw_lines = raw_data.splitlines(keepends=True)
        expected = self._journal_sequence + 1
        for raw in raw_lines:
            event = json.loads(raw)
            sequence = int(event.get("sequence", -1))
            content = {"sequence": sequence, "updates": event.get("updates")}
            if event.get("schema") != JOURNAL_SCHEMA or event.get("sha256") != stable_digest(content):
                raise ValueError("invalid scheduler journal event")
            if sequence <= self._journal_sequence:
                continue
            if sequence != expected:
                raise ValueError("scheduler journal sequence gap")
            for update in event["updates"]:
                _apply_update(state, update["path"], update.get("value"), delete=bool(update.get("delete")))
            self._journal_sequence = sequence
            expected += 1

    def checkpoint(self):
        self._checkpoint_pending = True
        journal_mode = self.persistence_mode == "journal"
        snapshot = self.state
        if journal_mode or self._journal_sequence:
            snapshot = {**snapshot, "_journal_sequence": self._journal_sequence}
        atomic_json(self.path, snapshot)
        if journal_mode:
            with self.journal_path.open("w", encoding="utf-8") as stream:
                stream.flush()
                os.fsync(stream.fileno())
        self._dirty_paths.clear()
        self._journal_saves = 0
        self._checkpoint_pending = False

    def save(self):
        if self.persistence_mode == "snapshot" or self._checkpoint_pending:
            self.checkpoint()
            return
        if not self._dirty_paths:
            return
        updates = []
        for path in sorted(self._dirty_paths):
            value = self.state
            missing = False
            for key in path:
                if not isinstance(value, dict) or key not in value:
                    missing = True
                    break
                value = value[key]
            updates.append({"path": list(path), **({"delete": True} if missing else {"value": value})})
        self._checkpoint_pending = True
        self._journal_sequence += 1
        content = {"sequence": self._journal_sequence, "updates": updates}
        event = {"schema": JOURNAL_SCHEMA, **content, "sha256": stable_digest(content)}
        with self.journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._dirty_paths.clear()
        self._journal_saves += 1
        self._checkpoint_pending = False
        if self._journal_saves >= JOURNAL_CHECKPOINT_INTERVAL:
            self.checkpoint()

    def snapshot(self):
        with self.lock:
            counts = dict(Counter(row["status"] for row in self.state["episodes"].values()))
            return {"expected": len(self.state["episodes"]), "counts": counts,
                    "finished": all(row["status"] in TERMINAL for row in self.state["episodes"].values())}

    def _validate_published(self, row):
        path = Path(row["lease"]["result_path"])
        completion = json.loads(path.with_name("completion.json").read_text(encoding="utf-8"))
        expected = completion_pointer(lease_id=row["lease"]["lease_id"], key=row["task"]["key"], path=path)
        if completion != expected:
            raise ValueError("completion pointer does not match active lease")
        self.validate_result(row["task"], path)

    def _row(self, message):
        row = self.state["episodes"][message["key"]]
        lease = row.get("lease", {})
        if any(lease.get(key) != message.get(key) for key in ("lease_id", "worker", "generation")):
            raise ValueError("stale or foreign episode lease")
        return row

    def dispatch(self, message):
        if not hmac.compare_digest(str(message.get("token", "")), self.token):
            raise ValueError("invalid scheduler token")
        with self.lock:
            worker = str(message["worker"])
            process = self.state["processes"].get("worker:" + worker)
            if not process or process["generation"] != int(message["generation"]) or process.get("closed") or process.get("closing"):
                raise ValueError("unregistered worker generation")
            if self._checkpoint_pending:
                self.checkpoint()
            operation = message["operation"]
            if operation == "claim":
                return self._claim(worker, int(message["generation"]), message.get("scene_path"),
                                   recycle_on_scene_change=message.get("recycle_on_scene_change", False))
            row = self._row(message)
            if operation == "start":
                if row["status"] == "leased":
                    row["attempts"] += 1
                    row["status"] = "running"
                    row["started_at"] = self.clock()
                    self.save()
                elif row["status"] != "running":
                    raise ValueError("episode cannot start in " + row["status"])
            elif operation == "complete":
                if row["status"] not in {"running", "completed"}:
                    raise ValueError("episode completion without START")
                try:
                    self._validate_published(row)
                except (ValueError, KeyError, TypeError) as exc:
                    if row["status"] == "running":
                        return {"ok": False, "error": str(exc), "result_rejected": True}
                    raise
                if row["status"] == "running":
                    row["status"] = "completed"
                    row["completed_at"] = self.clock()
                    self.save()
            elif operation == "error":
                if row["status"] not in {"leased", "running"}:
                    raise ValueError("error for inactive episode")
                row["error"] = str(message.get("error", "worker error"))
                row["error_kind"] = str(message.get("error_kind", "execution_error"))
                row["invalid"] = row.get("invalid", False) or bool(message.get("invalid", False))
                self.save()
            elif operation == "session":
                if row["status"] != "running":
                    raise ValueError("session registration requires START")
                identity = message["identity"]
                if not all(isinstance(identity.get(k), str) and identity[k]
                           for k in ("assignment_id", "env_id", "episode_id")):
                    raise ValueError("incomplete policy session identity")
                row["session"] = identity
                self.save()
            else:
                raise ValueError("unknown scheduler operation")
            return {"ok": True}

    def _claim(self, worker, generation, scene_path=None, *, recycle_on_scene_change=False):
        process = self.state["processes"]["worker:" + worker]
        if process.get("stop_reason"):
            # A lost stop response must never let this generation acquire new work.
            return {"ok": True, "stop": True, "reason": process["stop_reason"]}
        active_rows = []
        for row in self.state["episodes"].values():
            status = row["status"]
            if status in TERMINAL:
                continue
            active_rows.append(row)
            if status not in {"leased", "running"}:
                continue
            lease = row.get("lease", {})
            if lease.get("worker") == worker:
                if lease["generation"] != generation:
                    raise ValueError("previous worker generation still owns a lease")
                return {"ok": True, "task": lease}
        if not active_rows:
            process["stop_reason"] = "finished"
            self.save()
            return {"ok": True, "stop": True, "reason": "finished"}
        if not self.allow_claims:
            return {"ok": True, "wait_seconds": 1.0}
        fresh, retries = [], []
        now = self.clock()
        active_stage = min(row["task"].get("payload", {}).get("scheduling_stage", 0)
                           for row in active_rows)
        for row in active_rows:
            if row["task"].get("payload", {}).get("scheduling_stage", 0) != active_stage:
                continue
            if row["status"] == "pending":
                (retries if row["attempts"] else fresh).append(row)
            elif row["status"] == "retry_wait" and row["retry_at"] <= now:
                retries.append(row)
        first, second = (retries, fresh) if self.state["prefer_retry"] else (fresh, retries)
        available = first or second
        if not available:
            return {"ok": True, "wait_seconds": 0.5}
        row = next((item for item in available
                    if scene_path and item["task"].get("payload", {}).get("scene_path") == scene_path), available[0])
        if (recycle_on_scene_change and scene_path
                and row["task"].get("payload", {}).get("scene_path") != scene_path):
            # Select using the usual fairness/stage rules, but retire before a
            # different asset is leased. Only an actual lease advances fairness.
            process["stop_reason"] = "scene_change"
            self.save()
            return {"ok": True, "stop": True, "reason": "scene_change"}
        self.state["prefer_retry"] = not bool(row["attempts"])
        lease_id = secrets.token_hex(12)
        directory = self.output / "attempts" / stable_digest(row["task"]["key"])[:20] / lease_id
        lease = {**row["task"], "lease_id": lease_id, "worker": worker, "generation": generation,
                 "run_id": self.state["run_id"], "result_path": str(directory / "result.json")}
        row.update(status="leased", lease=lease, error="", error_kind="", invalid=False, session=None)
        self.save()
        return {"ok": True, "task": lease}

    def recover_published(self, worker, generation):
        """After native exit, recover committed results without re-ending sessions."""
        with self.lock:
            for row in self.state["episodes"].values():
                lease = row.get("lease", {})
                if (row["status"] != "running" or lease.get("worker") != str(worker)
                        or lease.get("generation") != generation):
                    continue
                try:
                    self._validate_published(row)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                else:
                    row.update(status="completed", completed_at=self.clock())
            self.save()

    def release_dead_worker(self, worker, generation, reason):
        """Caller must confirm native exit AND policy release before exposing any retry."""
        with self.lock:
            for row in self.state["episodes"].values():
                lease = row.get("lease", {})
                if (row["status"] not in {"leased", "running"}
                        or lease.get("worker") != str(worker) or lease.get("generation") != generation):
                    continue
                row["history"].append({"lease": lease, "attempts": row["attempts"],
                                       "error_kind": row.get("error_kind", ""),
                                       "error": row.get("error") or str(reason), "ended_at": self.clock()})
                if row.get("invalid"):
                    row["status"] = "invalid"
                elif row["attempts"] >= 4:
                    row["status"] = "exhausted"
                elif row["status"] == "leased":
                    row["status"] = "pending"
                else:
                    row["status"] = "retry_wait"
                    row["retry_at"] = self.clock() + RETRY_DELAYS[row["attempts"] - 1]
            self.save()

    def result_paths(self):
        with self.lock:
            return [Path(row["lease"]["result_path"]) for row in self.state["episodes"].values()
                    if row["status"] == "completed"]


class SchedulerServer:
    def __init__(self, scheduler):
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(30)
                try:
                    raw = self.rfile.readline(MAX_MESSAGE_BYTES + 1)
                    if len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
                        raise ValueError("invalid scheduler control frame")
                    result = scheduler.dispatch(json.loads(raw))
                except Exception as exc:  # A bad request must not kill sibling workers.
                    result = {"ok": False, "error": str(exc)}
                self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")

        class Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            request_queue_size = 128

        self.server = Server(("127.0.0.1", 0), Handler)
        self.address = "%s:%d" % self.server.server_address
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
