#!/usr/bin/env python3
"""Parallel multi-UE SpaceSim evaluation batch runner with OOM auto-pause.

Dispatches episodes from a 5-column manifest (``idx, mode, max_steps, budget_s, episode_id``)
across ``N`` isolated SpaceSim ``runtime_worker.py`` endpoints (typically 4 UE workers).
Each worker slot owns exactly one SpaceSim URL + credentials file and spawns an isolated
``evals/run_mission.py`` subprocess per episode. SGLang serves stateless OpenAI
``/v1/chat/completions`` requests, so every episode maintains complete history/context
isolation inside its own subprocess while sharing SGLang's RadixAttention prefix cache.

If an OOM pattern appears in ``--server-log`` (or the SGLang server process exits), the runner
immediately stops dispatching new episodes, terminates active episode subprocesses cleanly,
and writes ``state="interrupted"`` with an OOM message to ``evaluation-status.json``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

OOM_PATTERN = re.compile(
    r"OutOfMemoryError|CUDA out of memory|Not enough memory|"
    r"CUBLAS_STATUS_ALLOC_FAILED|Failed to allocate",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EpisodeSpec:
    idx: str
    mode: str
    max_steps: int
    budget_s: int
    episode_id: str
    instruction: str = ""
    capture_initial_state: str = ""


@dataclass(frozen=True)
class WorkerEndpoint:
    slot: int
    url: str
    credentials: str


def parse_manifest(path: Path) -> List[EpisodeSpec]:
    items: List[EpisodeSpec] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 5:
            parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Invalid manifest row (expected 5+ columns): {raw!r}")
        instruction = parts[5].strip() if len(parts) >= 6 else ""
        capture_init = parts[6].strip() if len(parts) >= 7 else ""
        items.append(
            EpisodeSpec(
                idx=parts[0],
                mode=parts[1],
                max_steps=int(parts[2]),
                budget_s=int(parts[3]),
                episode_id=parts[4],
                instruction=instruction,
                capture_initial_state=capture_init,
            )
        )
    return items


def parse_worker_endpoints(specs: Sequence[str]) -> List[WorkerEndpoint]:
    endpoints: List[WorkerEndpoint] = []
    for raw in specs:
        for chunk in raw.split(","):
            token = chunk.strip()
            if not token:
                continue
            if "|" not in token:
                raise ValueError(
                    f"Worker endpoint must be '<url>|<credentials_path>', got: {token!r}"
                )
            url, cred = token.split("|", 1)
            endpoints.append(
                WorkerEndpoint(
                    slot=len(endpoints), url=url.strip(), credentials=cred.strip()
                )
            )
    if not endpoints:
        raise ValueError("At least one SpaceSim worker endpoint is required")
    return endpoints


def detect_oom(server_log: Optional[Path]) -> Optional[str]:
    if server_log is None or not server_log.is_file():
        return None
    try:
        # Read tail (up to 512 KB) to keep periodic polling fast on long logs.
        size = server_log.stat().st_size
        with server_log.open("rb") as f:
            if size > 524288:
                f.seek(size - 524288)
            text = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return None
    m = OOM_PATTERN.search(text)
    if not m:
        return None
    # Return the matching line for diagnostics.
    start = text.rfind("\n", 0, m.start()) + 1
    end = text.find("\n", m.end())
    if end == -1:
        end = len(text)
    return text[start:end].strip()[:240]


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _atomic_write_json(path: Path, doc: dict) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def _extract_mission_row(
    spec: EpisodeSpec, rc: int, out_file: Path
) -> Tuple[str, str, str, str]:
    status, cycles, csteps, elapsed = "no_result", "-", "-", "-"
    if out_file.is_file():
        try:
            d = json.loads(out_file.read_text(encoding="utf-8"))
            m = d.get("mission") or {}
            ev = d.get("evaluation") or {}
            status = str(m.get("status", "unknown"))
            cycles = str(m.get("total_cycles", "-"))
            csteps = str(ev.get("control_steps", "-"))
            elapsed = f"{float(m.get('elapsed_s', 0.0)):.1f}"
        except Exception as exc:
            status = f"parse_err:{exc}"
    return status, cycles, csteps, elapsed


def _already_completed(out_file: Path) -> bool:
    if not out_file.is_file():
        return False
    try:
        d = json.loads(out_file.read_text(encoding="utf-8"))
        status = str((d.get("mission") or {}).get("status", ""))
        return status not in ("", "error", "no_result")
    except (OSError, ValueError, TypeError):
        return False


class ParallelSpaceSimRunner:
    """Coordinates N SpaceSim UE workers sharing one stateless SGLang backend."""

    def __init__(
        self,
        *,
        manifest: Sequence[EpisodeSpec],
        run_dir: Path,
        workers: Sequence[WorkerEndpoint],
        job_id: str,
        node: str,
        env_name: str = "spacesim_dual_floating",
        action_mode: str = "midlevel_ik",
        continuous_video: bool = True,
        build_replay: bool = True,
        skip_completed: bool = False,
        server_log: Optional[Path] = None,
        server_pid: Optional[int] = None,
        oom_poll_s: float = 2.0,
        enable_thinking: Optional[bool] = None,
        monitor_period: Optional[float] = None,
        python_exe: str = sys.executable,
        repo_root: Optional[Path] = None,
        command_builder: Optional[
            Callable[[EpisodeSpec, WorkerEndpoint, Path, Path], List[str]]
        ] = None,
    ) -> None:
        self.manifest = list(manifest)
        self.run_dir = run_dir.resolve()
        self.workers = list(workers)
        self.job_id = job_id
        self.node = node
        self.env_name = env_name
        self.action_mode = action_mode
        self.continuous_video = continuous_video
        self.build_replay = build_replay
        self.skip_completed = skip_completed
        self.server_log = server_log
        self.server_pid = server_pid
        self.oom_poll_s = max(0.1, float(oom_poll_s))
        self.enable_thinking = enable_thinking
        self.monitor_period = (
            None if monitor_period is None else max(1.0, float(monitor_period))
        )
        self.python_exe = python_exe
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.command_builder = command_builder

        self.logs_dir = self.run_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.run_dir / f"summary-{self.job_id}.tsv"
        self.status_path = self.run_dir / "evaluation-status.json"
        self.lock_path = self.run_dir / ".catalog.lock"

        self._state_lock = threading.Lock()
        self._active_procs: Dict[int, subprocess.Popen] = {}
        self._active_labels: Dict[int, str] = {}
        self._completed = 0
        self._failed = 0
        self._results: Dict[str, str] = {}
        self._stop_event = threading.Event()
        self._oom_reason: Optional[str] = None
        self._fatal_reason: Optional[str] = None
        self._signal_reason: Optional[str] = None

    def request_stop(self, reason: str) -> None:
        """Signal-safe stop flag setter (no lock acquisition; polled by health watcher)."""
        self._signal_reason = str(reason)

    def build_command(
        self, spec: EpisodeSpec, worker: WorkerEndpoint, out_file: Path, rec_dir: Path
    ) -> List[str]:
        """Public helper returning the mission CLI command for one episode and worker."""
        return self._default_cmd(spec, worker, out_file, rec_dir)

    def _default_cmd(
        self, spec: EpisodeSpec, worker: WorkerEndpoint, out_file: Path, rec_dir: Path
    ) -> List[str]:
        cmd = [
            self.python_exe,
            str(self.repo_root / "evals/run_mission.py"),
            "--env",
            self.env_name,
            "--action-mode",
            self.action_mode,
            "--spacesim-url",
            worker.url,
            "--spacesim-credentials",
            worker.credentials,
            "--max-control-steps",
            str(spec.max_steps),
            "--budget-s",
            str(spec.budget_s),
            "--out",
            str(out_file),
            "--record-dir",
            str(rec_dir),
        ]
        if self.env_name == "spacesim_capture_service":
            cmd.extend(["--spacesim-task", spec.episode_id])
            if spec.capture_initial_state:
                cmd.extend(
                    ["--spacesim-capture-initial-state", spec.capture_initial_state]
                )
        else:
            cmd.extend(["--spacesim-episode", spec.episode_id])
        if self.continuous_video:
            cmd.append("--continuous-video")
        if self.enable_thinking is True:
            cmd.append("--thinking")
        elif self.enable_thinking is False:
            cmd.append("--no-thinking")
        if self.monitor_period is not None:
            cmd.extend(["--monitor-period", str(self.monitor_period)])
        if spec.instruction:
            cmd.extend(["--spacesim-instruction", spec.instruction])
        return cmd

    def _write_status(self, state: str, error: Optional[str] = None) -> None:
        with self._state_lock:
            active_list = [
                f"w{s}:{lbl}" for s, lbl in sorted(self._active_labels.items())
            ]
            doc = {
                "state": state,
                "job_id": self.job_id,
                "node": self.node,
                "workers": len(self.workers),
                "completed": self._completed,
                "total": len(self.manifest),
                "failed": self._failed,
                "active_episodes": active_list,
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            if active_list:
                doc["current_episode"] = ", ".join(active_list)
            if error:
                doc["error"] = error
        with self.lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _atomic_write_json(self.status_path, doc)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _rewrite_summary(self) -> None:
        header = "idx\tmode\tepisode_id\texit_code\tstatus\tcycles\tcontrol_steps\tmax_steps\telapsed_s\tworker\n"
        with self._state_lock:
            rows = [
                self._results[spec.idx]
                for spec in self.manifest
                if spec.idx in self._results
            ]
            tmp = (
                self.summary_path.parent
                / f".{self.summary_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(header + "".join(r + "\n" for r in rows), encoding="utf-8")
            os.replace(tmp, self.summary_path)

    def _terminate_active(self) -> None:
        with self._state_lock:
            procs = list(self._active_procs.values())
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + 5.0
        for proc in procs:
            rem = max(0.0, deadline - time.monotonic())
            if proc.poll() is None:
                try:
                    proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    def _watch_health(self) -> None:
        while not self._stop_event.wait(self.oom_poll_s):
            if self._signal_reason:
                self._stop_event.set()
                self._terminate_active()
                return
            oom_line = detect_oom(self.server_log)
            if oom_line:
                with self._state_lock:
                    if self._oom_reason is None:
                        self._oom_reason = f"paused_oom: {oom_line}"
                print(
                    f"\nPAUSED: Detected OOM in {self.server_log}: {oom_line}",
                    flush=True,
                )
                self._stop_event.set()
                self._terminate_active()
                return
            if not _pid_alive(self.server_pid):
                with self._state_lock:
                    if self._fatal_reason is None:
                        self._fatal_reason = (
                            f"SGLang server pid {self.server_pid} exited unexpectedly"
                        )
                print(f"\nFATAL: {self._fatal_reason}", flush=True)
                self._stop_event.set()
                self._terminate_active()
                return
        # If stopped externally (e.g. SIGTERM/SIGINT signal handler), terminate child workers
        # from this regular thread rather than acquiring locks inside the signal handler.
        if self._signal_reason:
            self._terminate_active()

    def _worker_loop(
        self, worker: WorkerEndpoint, pending: "queue.Queue[EpisodeSpec]"
    ) -> None:
        env = dict(os.environ)
        env["SPACEMIND_BATCH_STATUS_MANAGED"] = "1"
        while not self._stop_event.is_set():
            oom_line = detect_oom(self.server_log)
            if oom_line:
                with self._state_lock:
                    if self._oom_reason is None:
                        self._oom_reason = f"paused_oom: {oom_line}"
                self._stop_event.set()
                self._terminate_active()
                return
            try:
                spec = pending.get_nowait()
            except queue.Empty:
                return

            out_file = self.run_dir / f"mission-{spec.idx}-{spec.episode_id}.json"
            rec_dir = self.run_dir / f"recording-{spec.idx}-{spec.episode_id}"
            ep_log = self.logs_dir / f"ep-{spec.idx}-{spec.episode_id}.log"
            rep_log = self.logs_dir / f"replay-{spec.idx}-{spec.episode_id}.log"

            if self.skip_completed and _already_completed(out_file):
                status, cycles, csteps, elapsed = _extract_mission_row(
                    spec, 0, out_file
                )
                row = f"{spec.idx}\t{spec.mode}\t{spec.episode_id}\t0\t{status}\t{cycles}\t{csteps}\t{spec.max_steps}\t{elapsed}\tskip"
                with self._state_lock:
                    self._completed += 1
                    self._results[spec.idx] = row
                self._rewrite_summary()
                self._write_status("running")
                print(
                    f"[w{worker.slot}] SKIP [{spec.idx}/{len(self.manifest)}] {spec.episode_id} ({status})",
                    flush=True,
                )
                continue

            label = f"{spec.idx}:{spec.mode}:{spec.episode_id}"
            with self._state_lock:
                self._active_labels[worker.slot] = label
            self._write_status("running")
            print(
                f"[w{worker.slot} -> {worker.url}] START [{spec.idx}/{len(self.manifest)}] "
                f"mode={spec.mode} episode={spec.episode_id} max_steps={spec.max_steps}",
                flush=True,
            )

            cmd = (
                self.command_builder(spec, worker, out_file, rec_dir)
                if self.command_builder is not None
                else self._default_cmd(spec, worker, out_file, rec_dir)
            )
            ep_rc = 0
            if self._stop_event.is_set() or self._signal_reason:
                with self._state_lock:
                    self._active_labels.pop(worker.slot, None)
                return
            with ep_log.open("wb") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=str(self.repo_root),
                )
                terminate_now = False
                with self._state_lock:
                    self._active_procs[worker.slot] = proc
                    if self._stop_event.is_set() or self._signal_reason:
                        terminate_now = True
                if terminate_now:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    ep_rc = proc.wait()
                finally:
                    with self._state_lock:
                        self._active_procs.pop(worker.slot, None)
                        self._active_labels.pop(worker.slot, None)

            if self._stop_event.is_set() or self._signal_reason:
                return

            oom_line = detect_oom(self.server_log)
            if oom_line:
                with self._state_lock:
                    if self._oom_reason is None:
                        self._oom_reason = f"paused_oom: {oom_line}"
                self._stop_event.set()
                self._terminate_active()
                return

            if (
                self.build_replay
                and (rec_dir / "calls.jsonl").is_file()
                and (rec_dir / "calls.jsonl").stat().st_size > 0
            ):
                with rep_log.open("wb") as rfh:
                    subprocess.run(
                        [
                            self.python_exe,
                            str(self.repo_root / "tools/build_replay.py"),
                            str(rec_dir),
                        ],
                        stdout=rfh,
                        stderr=subprocess.STDOUT,
                        cwd=str(self.repo_root),
                        check=False,
                    )

            status, cycles, csteps, elapsed = _extract_mission_row(
                spec, ep_rc, out_file
            )
            row = (
                f"{spec.idx}\t{spec.mode}\t{spec.episode_id}\t{ep_rc}\t{status}\t"
                f"{cycles}\t{csteps}\t{spec.max_steps}\t{elapsed}\tw{worker.slot}"
            )
            with self._state_lock:
                self._completed += 1
                if ep_rc != 0:
                    self._failed += 1
                self._results[spec.idx] = row
            self._rewrite_summary()
            self._write_status("running")
            print(f"[w{worker.slot}] DONE  {row}", flush=True)

    def run(self) -> int:
        self._rewrite_summary()
        self._write_status("running")
        pending: "queue.Queue[EpisodeSpec]" = queue.Queue()
        for spec in self.manifest:
            pending.put(spec)

        watcher = threading.Thread(target=self._watch_health, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
                futs = [
                    pool.submit(self._worker_loop, w, pending) for w in self.workers
                ]
                for f in futs:
                    f.result()
        finally:
            self._stop_event.set()
            watcher.join(timeout=2.0)

        if self._oom_reason:
            self._write_status("interrupted", error=self._oom_reason)
            return 2
        if self._signal_reason:
            self._write_status("interrupted", error=self._signal_reason)
            return 130
        if self._fatal_reason:
            self._write_status("error", error=self._fatal_reason)
            return 1
        final_err = f"finished-with-{self._failed}-errors" if self._failed else None
        self._write_status("completed", error=final_err)
        print("\n=== PARALLEL SPACESIM BATCH SUMMARY ===", flush=True)
        print(self.summary_path.read_text(encoding="utf-8"), end="", flush=True)
        return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--worker",
        action="append",
        required=True,
        help="SpaceSim worker spec '<url>|<credentials_path>' (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--job-id",
        default=f"parallel-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}",
    )
    parser.add_argument("--node", default=os.environ.get("HOSTNAME", "local"))
    parser.add_argument("--env", default="spacesim_dual_floating")
    parser.add_argument("--action-mode", default="midlevel_ik")
    parser.add_argument("--no-continuous-video", action="store_true")
    parser.add_argument("--no-build-replay", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--server-log", type=Path, default=None)
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--oom-poll-s", type=float, default=2.0)
    parser.add_argument("--monitor-period", type=float, default=None)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable model thinking mode for all episode subprocesses (default: enabled).",
    )
    args = parser.parse_args(argv)

    manifest = parse_manifest(args.manifest)
    workers = parse_worker_endpoints(args.worker)
    runner = ParallelSpaceSimRunner(
        manifest=manifest,
        run_dir=args.run_dir,
        workers=workers,
        job_id=args.job_id,
        node=args.node,
        env_name=args.env,
        action_mode=args.action_mode,
        continuous_video=not args.no_continuous_video,
        build_replay=not args.no_build_replay,
        skip_completed=args.skip_completed,
        server_log=args.server_log,
        server_pid=args.server_pid,
        oom_poll_s=args.oom_poll_s,
        enable_thinking=args.thinking,
        monitor_period=args.monitor_period,
    )

    def _handle_sig(signum, _frame):
        # Never acquire any threading lock inside a signal handler.
        runner.request_stop(f"interrupted_by_signal_{signum}")

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
