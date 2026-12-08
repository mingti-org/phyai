"""Shared process supervisor for single-node benchmark evaluation and collection."""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from enactive.core.common.policy_protocol import resource_error_kind, validate_episode_end
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler, SchedulerServer
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.worker_resources import OOMEvents, owns_listening_port, stop_owned_group


@dataclass
class ProcessSpec:
    key: str
    kind: str
    gpu: int
    command: list[str]
    cwd: Path
    environment: dict[str, str]
    server_key: str = ""
    port: int = 0
    session_end_event_id: Callable[[dict], str] | None = None


def check_resume_paths(output, paths):
    if any(Path(path).resolve() != Path(output).resolve() for path in paths):
        raise ValueError("dynamic evaluation resumes its own output ledger, not another/legacy Run")


class PoolSupervisor:
    def __init__(self, scheduler, specs, *, oom_events=None, startup_timeout=480.0, poll_seconds=0.5):
        self.scheduler = scheduler
        self.specs = {spec.key: spec for spec in specs}
        self.oom_events = oom_events if oom_events is not None else OOMEvents()
        self.startup_timeout = startup_timeout
        self.poll_seconds = poll_seconds
        self.processes = {}
        self.logs = {}
        self.ready = set()
        self.next_launch = {}
        self.server = SchedulerServer(scheduler)
        # A new explicit invocation gets its configured pool, not a permanent
        # no-spawn latch inherited from a previous OOM. Episode attempts persist.
        if scheduler.state["processes"]:
            scheduler.state["previous_invocation"] = {
                "resource": scheduler.state["resource"],
                "process_failures": scheduler.state["process_failures"],
            }
        scheduler.state["resource"] = {"worker_launch_blocked": False, "reason": "", "oom_events": 0}
        scheduler.state["process_failures"] = {}
        self.reason = ""
        self.cleanup_errors = []

    def _recover(self):
        for key, record in list(self.scheduler.state["processes"].items()):
            if record.get("closed"):
                continue
            marker = Path(record["marker"])
            identity = record.get("identity")
            if identity is None and marker.is_file():
                identity = json.loads(marker.read_text())
            if identity is not None:
                stop_owned_group(identity, marker=marker)
            elif marker.with_name("permit.json").exists():
                raise RuntimeError("permitted old process has no verifiable identity")
            # No permit means the wrapper cannot exec a model or environment. It
            # times out by itself; there is no old episode execution to duplicate.
            record["closed"] = True
            self.scheduler.save()
        # All old policy services AND native groups must be gone before any
        # interrupted lease becomes visible, regardless of ledger insertion order.
        for key, record in self.scheduler.state["processes"].items():
            if key.startswith("worker:"):
                worker = key.split(":", 1)[1]
                self.scheduler.recover_published(worker, record["generation"])
                self.scheduler.release_dead_worker(worker, record["generation"], "coordinator recovery")

    def _check_ports(self):
        # Recovery owns teardown of this Run's old listeners. Any listener left
        # afterwards is foreign and must never be terminated by admission.
        for spec in self.specs.values():
            if spec.kind != "server":
                continue
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                # Closed HTTP connections in TIME_WAIT must not block an immediate resume.
                # SO_REUSEADDR still refuses a port with a live listening socket.
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    listener.bind(("127.0.0.1", spec.port))
                except OSError as exc:
                    raise RuntimeError(f"Port {spec.port} is unavailable") from exc

    @property
    def worker_launch_blocked(self):
        return self.scheduler.state["resource"]["worker_launch_blocked"]

    def _block_launch(self, reason):
        with self.scheduler.lock:
            resource = self.scheduler.state["resource"]
            if not resource["worker_launch_blocked"]:
                resource.update(worker_launch_blocked=True, reason=reason)
                self.scheduler.save()
                print(f"[dynamic-pool] stop replenishing workers: {reason}", flush=True)

    def _check_oom(self):
        delta = self.oom_events.observe_oom()
        if delta:
            self.scheduler.state["resource"]["oom_events"] += delta
            self._block_launch("CPU OOM in this cgroup scope; victim attribution unknown")
        with self.scheduler.lock:
            for row in self.scheduler.state["episodes"].values():
                if row["status"] in {"leased", "running"} and row.get("error_kind") in {"cpu_oom", "unknown_termination"}:
                    self._block_launch(row["error_kind"] + " reported by worker " + row["lease"]["worker"])

    def _inspect_failure(self, key, code):
        self._check_oom()
        record = self.scheduler.state["processes"][key]
        directory = Path(record["marker"]).parent
        # The real client hooks redirect Python/native stderr to client.log;
        # launcher.log only contains bootstrap/shell failures. Inspect this
        # generation's bounded tails, never previous attempts or memory usage.
        names = ("server.log",) if self.specs[key].kind == "server" else ("launcher.log", "client.log")
        tails = []
        for name in names:
            log = directory / name
            if not log.is_file():
                continue
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 16384))
                tails.append(handle.read().decode(errors="replace"))
        kind = resource_error_kind("\n".join(tails))
        if kind == "cpu_oom":
            self._block_launch("CPU OOM in " + key + " failure log")
        elif kind == "unknown_termination" or code is not None and (code < 0 or 128 < code < 193):
            kind = "unknown_termination"
            self._block_launch(f"unknown forced termination: {key} exited {code}")
        record["error_kind"] = kind

    def _spawn(self, spec):
        self._check_oom()
        with self.scheduler.lock:
            if self.worker_launch_blocked:
                return
            generations = self.scheduler.state["process_generations"]
            generation = generations.get(spec.key, 0) + 1
            generations[spec.key] = generation
            directory = self.scheduler.output / "processes" / spec.key.replace(":", "_") / str(generation)
            marker = directory / "process.json"
            directory.mkdir(parents=True, exist_ok=True)
            record = {"generation": generation, "marker": str(marker), "closed": False,
                      "started_at": time.time(), "kind": spec.kind, "gpu": spec.gpu}
            self.scheduler.state["processes"][spec.key] = record
            record = self.scheduler.state["processes"][spec.key]
            self.scheduler.save()
        env = dict(spec.environment)
        env.update(ENACTIVE_PROCESS_MARKER=str(marker), OUT=str(directory),
                   ENACTIVE_SIM_DEBUG_DIR=str(directory / "enactive_server_snapshots"))
        if spec.kind == "worker":
            env.update(ENACTIVE_SCHEDULER_ADDRESS=self.server.address,
                       ENACTIVE_SCHEDULER_TOKEN=self.scheduler.token,
                       ENACTIVE_SCHEDULER_WORKER=spec.key.split(":", 1)[1],
                       ENACTIVE_SCHEDULER_GENERATION=str(generation))
        log = (directory / ("server.log" if spec.kind == "server" else "launcher.log")).open("a")
        self.logs[spec.key] = log
        from enactive.core.common import episode_scheduler_protocol as _protocol

        wrapper = Path(_protocol.__file__)
        try:
            process = subprocess.Popen([sys.executable, str(wrapper), *spec.command], cwd=spec.cwd, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except (OSError, MemoryError) as exc:
            if resource_error_kind(exc) == "cpu_oom":
                self._block_launch("CPU OOM while spawning " + spec.key)
            log.close()
            self.logs.pop(spec.key, None)
            record["closed"] = True
            self._failure(spec.key, "spawn failed")
            return
        self.processes[spec.key] = process
        deadline = time.monotonic() + 30
        while not marker.is_file() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if marker.is_file():
            with self.scheduler.lock:
                record["identity"] = json.loads(marker.read_text())
                self.scheduler.save()
                self._check_oom()
                if self.worker_launch_blocked:
                    self._close(spec.key, reason="worker launches blocked before exec")
                else:
                    atomic_json(marker.with_name("permit.json"), {"generation": generation})
        else:
            if process.poll() is not None:
                self._inspect_failure(spec.key, process.returncode)
            self._close(spec.key, failed=True, reason="process registration failed")

    def _failure(self, key, reason):
        with self.scheduler.lock:
            failures = self.scheduler.state["process_failures"]
            failures[key] = failures.get(key, 0) + 1
            self.next_launch[key] = time.monotonic() + (5, 15, 30)[min(failures[key] - 1, 2)]
            self.scheduler.save()
        print(f"[dynamic-pool] {key} failure={failures[key]}/4: {reason}", flush=True)

    def _close(self, key, *, failed=False, reason="closed"):
        process = self.processes.get(key)
        record = self.scheduler.state["processes"][key]
        if record.get("identity"):
            stop_owned_group(record["identity"], marker=record["marker"], process=process)
        elif process is not None and process.poll() is None:
            if Path(record["marker"]).with_name("permit.json").exists():
                raise RuntimeError("cannot close a permitted process without a verified identity")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        active_rows = []
        with self.scheduler.lock:
            record["closing"] = True
            for row in self.scheduler.state["episodes"].values():
                lease = row.get("lease", {})
                if (key == "worker:" + lease.get("worker", "")
                        and lease.get("generation") == record["generation"]
                        and row["status"] in {"leased", "running"}):
                    active_rows.append(row)
            started_episode = any(row["status"] == "running" for row in active_rows)
            if key.startswith("worker:"):
                self.scheduler.recover_published(key.split(":", 1)[1], record["generation"])
            sessions = [row["session"] for row in active_rows
                        if row["status"] != "completed" and row.get("session")]
            self.scheduler.save()
        self.processes.pop(key, None)
        self.ready.discard(key)
        if key in self.logs:
            self.logs.pop(key).close()
        server_key = self.specs[key].server_key
        if sessions and server_key in self.processes:
            event_id = self.specs[key].session_end_event_id
            if event_id is None:
                raise RuntimeError("scheduled policy sessions require their native end-event contract")
            try:
                if server_key not in self.ready:
                    raise ValueError("policy service is not ready to confirm release")
                for identity in sessions:
                    payload = {**identity, "event_id": event_id(identity),
                               "termination_kind": "execution_error"}
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{self.specs[server_key].port}/episode_end",
                        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                    # An end request waits for this session's in-flight inference
                    # and finalizer. A local read deadline must not kill a healthy
                    # shared service and all of its other episodes.
                    with urllib.request.urlopen(request, timeout=None) as response:
                        validate_episode_end(json.loads(response.read()), payload["event_id"])
            except (OSError, ValueError) as exc:
                if resource_error_kind(exc) == "cpu_oom":
                    self._block_launch("CPU OOM during policy release")
                # Kill the service first. No retry can overlap a leaked session.
                self._server_failure(server_key, "policy session release failed")
        with self.scheduler.lock:
            if key.startswith("worker:"):
                self.scheduler.release_dead_worker(key.split(":", 1)[1], record["generation"], reason)
            record.update(closed=True, closing=False, reason=reason,
                          returncode=process.returncode if process else None)
            self.scheduler.save()
        if failed and not started_episode:
            self._failure(key, reason)

    def _available(self, key):
        return (self.scheduler.state["process_failures"].get(key, 0) < 4
                and time.monotonic() >= self.next_launch.get(key, 0))

    def _server_failure(self, key, reason):
        self.ready.discard(key)
        self._close(key, failed=True, reason=reason)
        for worker in list(self.processes):
            if self.specs[worker].kind == "worker" and self.specs[worker].server_key == key:
                self._close(worker, reason=reason)

    def _inspect(self):
        for key, process in list(self.processes.items()):
            if key not in self.processes:
                continue
            spec = self.specs[key]
            code = process.poll()
            if (spec.kind == "worker" and code in (None, 0)
                    and self.scheduler.state["processes"][key].get("stop_reason") == "scene_change"):
                # Completion was acknowledged before the recycle request. Use
                # bounded group teardown even if native close never returns.
                self._check_oom()
                self._close(key, reason="scene change")
                continue
            if code is not None:
                self._inspect_failure(key, code)
            if spec.kind == "server":
                if code is not None:
                    self._server_failure(key, f"policy service exited {code}")
                elif key not in self.ready:
                    try:
                        with socket.create_connection(("127.0.0.1", spec.port), timeout=0.1):
                            if owns_listening_port(self.scheduler.state["processes"][key]["identity"], spec.port):
                                self.ready.add(key)
                    except OSError:
                        pass
                    started = self.scheduler.state["processes"][key]["started_at"]
                    if key not in self.ready and time.time() - started > self.startup_timeout:
                        self._server_failure(key, "policy startup timeout or foreign listener")
            elif code is not None:
                expected = self.scheduler.state["processes"][key].get("stop_reason") == "finished"
                self._close(key, failed=code != 0 or not expected, reason=f"worker exited {code}")

    def _admit(self):
        # Fixed configured slots; ordinary failures use the existing bounded
        # restart policy. CPU OOM only freezes launches, never episode claims.
        for spec in self.specs.values():
            if spec.key in self.processes or not self._available(spec.key):
                continue
            if spec.kind == "server" or spec.server_key in self.ready:
                self._spawn(spec)
            if self.worker_launch_blocked:
                break

    def _has_viable_worker(self):
        for spec in self.specs.values():
            if spec.kind != "worker":
                continue
            if spec.key in self.processes and spec.server_key in self.ready:
                return True
            if (not self.worker_launch_blocked
                    and self.scheduler.state["process_failures"].get(spec.key, 0) < 4
                    and self.scheduler.state["process_failures"].get(spec.server_key, 0) < 4):
                return True
        return False

    def run(self):
        previous_handlers = {}
        def cancelled(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, cancelled)
        try:
            self._recover()
            if not self.scheduler.snapshot()["finished"]:
                self._check_ports()
            last_report = 0.0
            while not self.scheduler.snapshot()["finished"]:
                self._inspect()
                if self.scheduler.snapshot()["finished"]:
                    break
                self._admit()
                if not self._has_viable_worker():
                    self.reason = "no healthy executable worker slots"
                    break
                now = time.monotonic()
                if now - last_report >= 10:
                    print(f"[dynamic-pool] {json.dumps(self.scheduler.snapshot())} "
                          f"running_workers={sum(self.specs[k].kind == 'worker' for k in self.processes)}", flush=True)
                    with self.scheduler.lock:
                        self.scheduler.save()
                    last_report = now
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            self.reason = "cancelled"
            raise
        except Exception as exc:
            self.reason = f"coordinator error: {type(exc).__name__}: {exc}"
            raise
        finally:
            self.scheduler.allow_claims = False
            # Do not hide cleanup failures; no lease can be released before this succeeds.
            try:
                for key in sorted(list(self.processes), key=lambda k: self.specs[k].kind != "server"):
                    if key not in self.processes:
                        continue
                    try:
                        self._close(key, reason="pool shutdown")
                    except Exception as exc:
                        # Continue closing other owned groups, but never free the
                        # lease of an unconfirmed group or report a clean shutdown.
                        self.cleanup_errors.append(f"{key}: {type(exc).__name__}: {exc}")
                if self.cleanup_errors:
                    self.reason = (self.reason + "; " if self.reason else "") + "process cleanup incomplete"
                    raise RuntimeError("; ".join(self.cleanup_errors))
            finally:
                self.server.close()
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
                with self.scheduler.lock:
                    counts = self.scheduler.snapshot()["counts"]
                    self.scheduler.state["status"] = (
                        "cancelled" if self.reason.startswith("cancelled") else "complete"
                        if not self.reason and counts.get("completed", 0) == len(self.scheduler.state["episodes"])
                        else "incomplete")
                    self.scheduler.state["reason"] = self.reason
                    self.scheduler.state["cleanup_errors"] = self.cleanup_errors
                    self.scheduler.state["results_complete"] = counts.get("completed", 0) == len(self.scheduler.state["episodes"])
                    self.scheduler.save()
        return self.scheduler.snapshot()


def run_dynamic_pool(*, output, tasks, contract, validate_result, specs, finalize=None,
                     persistence_mode="snapshot"):
    scheduler = EpisodeScheduler(
        Path(output), tasks, contract, validate_result, persistence_mode=persistence_mode
    )
    try:
        supervisor = PoolSupervisor(scheduler, specs)
        supervisor.run()
        return scheduler.state, scheduler.result_paths()
    finally:
        try:
            scheduler.checkpoint()
            if finalize is not None:
                finalize(scheduler.state, scheduler.result_paths())
        finally:
            scheduler.close()
