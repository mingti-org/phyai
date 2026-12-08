"""HTTP services for remote Habitat online-RL farms."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.error import URLError

import numpy as np

from enactive.core.common.wire_io import encode_image
from enactive.runtime.simulator.remote.http import post_json, urlopen_no_proxy
from enactive.runtime.simulator import EpisodeSpec
from enactive.runtime.simulator.native_worker import NativeWorkerProcess

logger = logging.getLogger(__name__)


class _SlotConnectionLost(RuntimeError):
    pass


@dataclass
class _Slot:
    client: NativeWorkerProcess | None = None
    client_config: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def close(self) -> None:
        client = self.client
        self.client = None
        self.client_config = None
        if client is not None:
            client.close()


class HabitatFarmWorkerService:
    """Serve one process worth of remote Habitat simulator slots."""

    def __init__(
        self,
        *,
        env_id: str,
        default_client: dict[str, Any] | None = None,
    ) -> None:
        self.env_id = str(env_id or "habitat_worker")
        self.default_client = dict(default_client or {})
        self.project_root = Path.cwd().resolve()
        self._lock = threading.RLock()
        self._slots: list[_Slot] = []
        self._running = False
        self._last_error = ""
        self._debug_status: dict[str, Any] = {}

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "env_id": self.env_id,
                "running": self._running,
                "slots": len(self._slots),
                "active_slots": sum(slot.client is not None for slot in self._slots),
                "last_error": self._last_error,
                "debug_status": dict(self._debug_status),
            }

    def start(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = dict(payload or {})
        retired_slots = []
        with self._lock:
            slot_count = int(payload.get("slots_per_worker", len(self._slots) or 1) or 1)
            if slot_count <= 0:
                raise ValueError("slots_per_worker must be positive")
            if len(self._slots) != slot_count:
                retired_slots, self._slots = self._slots, [_Slot() for _ in range(slot_count)]
            self.default_client = self._client_config(payload)
            self._running = True
            self._last_error = ""
            response = self.health()
        self._close_slots(retired_slots)
        return response

    def stop(self, _payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            retired_slots, self._slots = self._slots, [_Slot() for _ in self._slots]
            self._running = False
            response = self.health()
        self._close_slots(retired_slots)
        return response

    def episodes(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            client_cfg = self._client_config(payload or {})
        client = self._new_client(client_cfg)
        try:
            episodes = [_episode_to_payload(spec) for spec in client.request({"command": "episodes"})["episodes"]]
        finally:
            client.close()
        return {"ok": True, "episodes": episodes}

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._locked_slot(payload) as (index, slot):
            with self._lock:
                client_cfg = self._client_config(payload)
            episode = _episode_from_payload(payload.get("episode") or {})
            if client_cfg != slot.client_config:
                slot.close()
            command = {"command": "reset", "episode": episode}
            try:
                if slot.client is not None:
                    try:
                        self._request_client(index, slot, command)
                    except _SlotConnectionLost:
                        pass
                if slot.client is None:
                    slot.client = self._new_client(client_cfg)
                    slot.client_config = client_cfg
                    self._request_client(index, slot, command)
            except Exception:
                try:
                    slot.close()
                except Exception:
                    logger.exception("Failed to close Habitat slot after reset error")
                raise
            with self._lock:
                if not self._is_current_slot(index, slot):
                    raise RuntimeError(f"Habitat slot_index={index} was replaced during reset")
                self._running = True
                self._last_error = ""
            return {
                "ok": True,
                "env_id": self.env_id,
                "slot_index": index,
                "episode": _episode_to_payload(episode),
            }

    def observation(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self._request_slot(payload, {"command": "observation"})
        return {"ok": True, "observation": _jsonable_observation(result["observation"])}

    def actions(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = payload.get("result")
        if not isinstance(result, dict):
            result = {}
        return {"ok": True, **self._request_slot(payload, {"command": "actions", "result": result})}

    def done(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, **self._request_slot(payload, {"command": "done"})}

    def metrics(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self._request_slot(payload, {"command": "metrics"})
        return {"ok": True, "metrics": _jsonable(result["metrics"])}

    def close(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._locked_slot(payload) as (index, slot):
            slot.close()
            return {"ok": True, "slot_index": index}

    def debug_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._debug_status = _jsonable(payload)
            return {"ok": True, "env_id": self.env_id}

    def _client_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = dict(self.default_client)
        incoming = payload.get("client")
        if isinstance(incoming, dict):
            client.update(incoming)
        return client

    def _new_client(self, cfg: dict[str, Any]) -> NativeWorkerProcess:
        config_path = str(cfg.get("config_path", cfg.get("habitat_config", "")))
        root = str(cfg.get("root", cfg.get("habitat_root", "benchmarks/Habitat-Navigation-Benchmark")))
        root_path = self._resolve_path(root, base=self.project_root)
        if config_path:
            config_path = str(
                self._resolve_path(
                    config_path,
                    base=self.project_root,
                    fallback_base=root_path,
                )
            )
        video_base_dir = str(cfg.get("video_base_dir", ""))
        if video_base_dir.strip():
            video_base_dir = str(self._resolve_path(video_base_dir, base=self.project_root))
        return NativeWorkerProcess(
            Path(sys.executable),
            {"options": {
                "config_path": config_path,
                "num_episodes": int(cfg.get("num_episodes", 10)),
                "camera_height": float(cfg.get("camera_height", 0.88)),
                "max_act_calls": int(cfg.get("max_act_calls", 200)),
                "habitat_root": str(root_path),
                "eval_split": cfg.get("eval_split"),
                "success_distance": cfg.get("success_distance"),
                "sim_gpu": cfg.get("sim_gpu"),
                "save_video": bool(cfg.get("save_video", False)),
                "video_base_dir": video_base_dir,
                "video_fps": int(cfg.get("video_fps", 6)),
            }},
            worker_module="enactive.runtime.simulator.remote.habitat.slot_worker",
            cwd=self.project_root,
            environment=os.environ.copy(),
        )

    def _resolve_path(
        self,
        path: str,
        *,
        base: Path,
        fallback_base: Path | None = None,
    ) -> Path:
        raw = Path(str(path)).expanduser()
        if raw.is_absolute():
            return raw.resolve()
        primary = (base / raw).resolve()
        if primary.exists() or fallback_base is None:
            return primary
        fallback = (fallback_base / raw).resolve()
        return fallback if fallback.exists() else primary

    def _is_current_slot(self, index: int, slot: _Slot) -> bool:
        return index < len(self._slots) and self._slots[index] is slot

    @contextmanager
    def _locked_slot(self, payload: dict[str, Any]) -> Iterator[tuple[int, _Slot]]:
        index = int(payload.get("slot_index", 0))
        if index < 0:
            raise ValueError("slot_index must be non-negative")
        with self._lock:
            if not self._slots:
                self._slots = [_Slot()]
            if index >= len(self._slots):
                raise ValueError(f"slot_index={index} out of range for {len(self._slots)} slots")
            slot = self._slots[index]
        with slot.lock:
            with self._lock:
                if not self._is_current_slot(index, slot):
                    raise RuntimeError(f"Habitat slot_index={index} was replaced")
            yield index, slot

    def _request_slot(self, payload: dict[str, Any], command: dict[str, Any]) -> dict[str, Any]:
        with self._locked_slot(payload) as (index, slot):
            return self._request_client(index, slot, command)

    def _request_client(self, index: int, slot: _Slot, command: dict[str, Any]) -> dict[str, Any]:
        if slot.client is None:
            raise RuntimeError(f"Habitat slot_index={index} has not been reset")
        try:
            return slot.client.request(command)
        except (EOFError, OSError) as exc:
            error = f"Habitat slot_index={index} worker disconnected. Call reset to rebuild the slot."
            with self._lock:
                if self._is_current_slot(index, slot):
                    self._last_error = error
            try:
                slot.close()
            except Exception:
                logger.exception("Failed to close disconnected Habitat slot_index=%s", index)
            raise _SlotConnectionLost(error) from exc

    @staticmethod
    def _close_slots(slots: list[_Slot]) -> None:
        failure = None
        for slot in slots:
            try:
                with slot.lock:
                    slot.close()
            except Exception as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure


class HabitatFarmSupervisor:
    """Launch and stop Habitat farm worker-service processes."""

    def __init__(
        self,
        *,
        project_root: Path,
        log_dir: Path,
        python_executable: str | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.log_dir = Path(log_dir).resolve()
        self.python_executable = str(python_executable or sys.executable)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._processes: dict[int, subprocess.Popen] = {}
        self._worker_specs: dict[int, dict[str, Any]] = {}
        self._log_handles: dict[int, Any] = {}
        self._log_paths: dict[int, Path] = {}

    def health(self) -> dict[str, Any]:
        with self._lock:
            workers = []
            for port in sorted(set(self._worker_specs) | set(self._processes)):
                spec = dict(self._worker_specs.get(port) or {"port": port})
                process = self._processes.get(port)
                running = process is not None and process.poll() is None
                workers.append(
                    {
                        "env_id": str(spec.get("env_id", "")),
                        "port": port,
                        "url": str(spec.get("url", f"http://127.0.0.1:{port}")),
                        "running": running,
                        "pid": process.pid if running else None,
                        "returncode": None if running or process is None else process.returncode,
                        "log_path": str(self._log_paths.get(port, "")),
                    }
                )
            return {
                "ok": True,
                "project_root": str(self.project_root),
                "log_dir": str(self.log_dir),
                "workers": workers,
            }

    def start_services(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = dict(payload or {})
        workers = payload.get("workers") or []
        if not isinstance(workers, list):
            raise ValueError("workers must be a list")
        with self._lock:
            for worker in workers:
                spec = self._normalize_worker(worker, payload)
                port = int(spec["port"])
                process = self._processes.get(port)
                if process is not None and process.poll() is None:
                    self._worker_specs[port] = spec
                    continue
                self._close_log(port)
                log_path = self._next_log_path(port)
                log_handle = log_path.open("ab", buffering=0)
                process = subprocess.Popen(
                    self._command(spec),
                    cwd=str(self.project_root),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                )
                self._processes[port] = process
                self._worker_specs[port] = spec
                self._log_handles[port] = log_handle
                self._log_paths[port] = log_path
                logger.info("started Habitat worker service port=%s pid=%s", port, process.pid)
            return self.health()

    def stop_services(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = dict(payload or {})
        requested = {
            int(self._normalize_worker(worker, payload)["port"])
            for worker in payload.get("workers", [])
            if isinstance(worker, dict)
        }
        with self._lock:
            ports = requested or set(self._processes)
            for port in sorted(ports):
                spec = self._worker_specs.get(port) or {"port": port}
                self._post_stop(spec)
                process = self._processes.get(port)
                if process is not None and process.poll() is None:
                    self._terminate(process)
                self._processes.pop(port, None)
                self._worker_specs.pop(port, None)
                self._close_log(port)
                self._log_paths.pop(port, None)
            return self.health()

    def _normalize_worker(self, worker: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(worker, dict):
            raise ValueError("each worker must be a mapping")
        port = int(worker.get("port", worker.get("service_port", 0)) or 0)
        url = str(worker.get("url", "")).strip().rstrip("/")
        if port <= 0:
            if ":" not in url:
                raise ValueError("each worker requires port/service_port or URL with port")
            port = int(url.rsplit(":", 1)[1])
        host = str(worker.get("host", payload.get("service_host", "0.0.0.0")))
        if not url:
            url = f"http://127.0.0.1:{port}"
        return {
            "env_id": str(worker.get("env_id", f"habitat_{port}")),
            "host": host,
            "port": port,
            "url": url,
        }

    def _command(self, spec: dict[str, Any]) -> list[str]:
        return [
            self.python_executable,
            "-m",
            "enactive.runtime.simulator.remote.habitat.service",
            "worker",
            "--env-id",
            str(spec["env_id"]),
            "--host",
            str(spec["host"]),
            "--port",
            str(spec["port"]),
        ]

    def _post_stop(self, spec: dict[str, Any]) -> None:
        url = str(spec.get("url", f"http://127.0.0.1:{int(spec['port'])}")).rstrip("/")
        try:
            post_json(f"{url}/v1/stop", {}, timeout=5.0)
        except (OSError, RuntimeError, URLError, ValueError) as exc:
            logger.warning("failed to stop Habitat worker service through HTTP: %s", exc)

    def _terminate(self, process: subprocess.Popen) -> None:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
        else:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def _next_log_path(self, port: int) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"habitat_worker_{port}_{stamp}.log"

    def _close_log(self, port: int) -> None:
        handle = self._log_handles.pop(port, None)
        if handle is not None:
            handle.close()


def serve_worker(*, env_id: str, host: str, port: int) -> int:
    service = HabitatFarmWorkerService(env_id=env_id)
    server = _worker_server(service, host=host, port=port)
    logger.info("Habitat worker service listening on %s:%s env_id=%s", host, port, env_id)
    try:
        server.serve_forever()
    finally:
        try:
            server.server_close()
        finally:
            service.stop({})
    return 0


def serve_supervisor(
    *,
    host: str,
    port: int,
    project_root: Path,
    log_dir: Path,
    python_executable: str | None = None,
) -> int:
    supervisor = HabitatFarmSupervisor(
        project_root=project_root,
        log_dir=log_dir,
        python_executable=python_executable,
    )
    server = _supervisor_server(supervisor, host=host, port=port)
    logger.info("Habitat farm supervisor listening on %s:%s", host, port)
    try:
        server.serve_forever()
    finally:
        supervisor.stop_services({})
        server.server_close()
    return 0


def _worker_server(
    service: HabitatFarmWorkerService,
    *,
    host: str,
    port: int,
) -> ThreadingHTTPServer:
    """Serve independent slot requests concurrently."""

    class Handler(_JsonHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/v1/health", "/v1/status"}:
                self._send_json(service.health())
                return
            self._send_json({"ok": False, "error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
                if self.path == "/v1/start":
                    result = service.start(payload)
                elif self.path == "/v1/stop":
                    result = service.stop(payload)
                elif self.path == "/v1/episodes":
                    result = service.episodes(payload)
                elif self.path == "/v1/reset":
                    result = service.reset(payload)
                elif self.path == "/v1/observation":
                    result = service.observation(payload)
                elif self.path == "/v1/actions":
                    result = service.actions(payload)
                elif self.path == "/v1/done":
                    result = service.done(payload)
                elif self.path == "/v1/metrics":
                    result = service.metrics(payload)
                elif self.path == "/v1/close":
                    result = service.close(payload)
                elif self.path == "/v1/debug_status":
                    result = service.debug_status(payload)
                else:
                    self._send_json({"ok": False, "error": "not found"}, status=404)
                    return
                self._send_json(result)
            except Exception as exc:  # noqa: BLE001
                logger.exception("worker request failed: %s", self.path)
                self._send_json({"ok": False, "error": str(exc)}, status=409)

    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.daemon_threads = False
    return server


def _supervisor_server(
    supervisor: HabitatFarmSupervisor,
    *,
    host: str,
    port: int,
) -> ThreadingHTTPServer:
    class Handler(_JsonHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/v1/health", "/v1/status"}:
                self._send_json(supervisor.health())
                return
            self._send_json({"ok": False, "error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
                if self.path == "/v1/start_services":
                    result = supervisor.start_services(payload)
                elif self.path == "/v1/stop_services":
                    result = supervisor.stop_services(payload)
                else:
                    self._send_json({"ok": False, "error": "not found"}, status=404)
                    return
                self._send_json(result)
            except Exception as exc:  # noqa: BLE001
                logger.exception("supervisor request failed: %s", self.path)
                self._send_json({"ok": False, "error": str(exc)}, status=409)

    return ThreadingHTTPServer((host, int(port)), Handler)


class _JsonHandler(BaseHTTPRequestHandler):
    server_version = "enactive-habitat-farm/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - %s", self.client_address[0], fmt % args)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("HTTP JSON request must be an object")
        return payload

    def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(_jsonable(payload), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _episode_to_payload(spec: EpisodeSpec) -> dict[str, Any]:
    return {
        "episode_id": str(spec.episode_id),
        "instruction": str(spec.instruction),
        "scene_id": str(spec.scene_id),
        "extra": _jsonable(dict(spec.extra or {})),
    }


def _episode_from_payload(payload: dict[str, Any]) -> EpisodeSpec:
    if not isinstance(payload, dict):
        payload = {}
    return EpisodeSpec(
        episode_id=str(payload.get("episode_id", payload.get("task_id", ""))),
        instruction=str(payload.get("instruction", "Move forward.")),
        scene_id=str(payload.get("scene_id", "")),
        extra=dict(payload.get("extra") or {}),
    )


def _jsonable_observation(obs: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in dict(obs or {}).items():
        if key == "rgb":
            encoded = encode_image(value)
            out[key] = encoded if encoded is not None else _numpy_payload(value)
        elif key == "depth":
            out[key] = _numpy_payload(value)
        else:
            out[key] = _jsonable(value)
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.size > 2048:
            return _numpy_payload(value)
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _numpy_payload(value: Any) -> dict[str, Any]:
    array = np.ascontiguousarray(np.asarray(value))
    return {
        "__numpy__": base64.b64encode(array.tobytes()).decode("ascii"),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }


def _health(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    with urlopen_no_proxy(str(url).rstrip("/") + "/v1/health", timeout=timeout) as response:
        payload = json.load(response)
    return payload if isinstance(payload, dict) else {"ok": False, "payload": payload}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_worker = sub.add_parser("worker", help="Start one Habitat worker service.")
    p_worker.add_argument("--env-id", default="habitat_worker")
    p_worker.add_argument("--host", default="0.0.0.0")
    p_worker.add_argument("--port", type=int, required=True)

    p_supervisor = sub.add_parser("supervisor", help="Start a Habitat farm supervisor.")
    p_supervisor.add_argument("--host", default="0.0.0.0")
    p_supervisor.add_argument("--port", type=int, default=5899)
    p_supervisor.add_argument("--project-root", type=Path, default=Path.cwd())
    p_supervisor.add_argument("--log-dir", type=Path, default=Path("outputs/rl/habitat_farm/logs"))
    p_supervisor.add_argument("--python", dest="python_executable")

    p_health = sub.add_parser("health", help="Check a worker or supervisor URL.")
    p_health.add_argument("url")
    p_health.add_argument("--timeout", type=float, default=5.0)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "worker":
        return serve_worker(env_id=args.env_id, host=args.host, port=args.port)
    if args.command == "supervisor":
        return serve_supervisor(
            host=args.host,
            port=args.port,
            project_root=args.project_root,
            log_dir=args.log_dir,
            python_executable=args.python_executable,
        )
    if args.command == "health":
        print(json.dumps(_health(args.url, timeout=args.timeout), indent=2, ensure_ascii=False))
        return 0
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
