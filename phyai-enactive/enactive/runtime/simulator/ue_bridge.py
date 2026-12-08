"""Relay between NavBench's push transport and the Enactive UE live client.

NavBench posts an observation to ``POST /act`` and waits for the action in the
HTTP response. The live deployment client uses a pull/push bridge instead:
``GET /obs`` followed by ``POST /act``. This relay joins those two transports
without putting policy-server or dashboard logic inside Unreal Engine.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from threading import Condition
from typing import Any
from urllib.parse import parse_qs, urlparse

from enactive.runtime.simulator.remote.http import read_http_json_body


logger = logging.getLogger("enactive_simulator.ue_bridge")


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    from enactive.core.common.json_utils import load_json_object

    return load_json_object(path, artifact_name=label, encoding="utf-8-sig")


def _scene_directory(root: Path, scene_ref: str) -> Path:
    normalized = str(scene_ref).strip().replace("\\", "/")
    logical = PurePosixPath(normalized)
    if not normalized or logical.is_absolute() or ".." in logical.parts:
        raise ValueError(f"invalid SceneLibrary directory: {scene_ref!r}")
    path = (root / Path(*logical.parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"SceneLibrary directory escapes root: {scene_ref!r}") from exc
    return path


def _finite_number(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _default_scene_start(scene_dir: Path) -> dict[str, float]:
    payload = _load_json_object(scene_dir / "spawns.json", "scene spawns")
    spawns = payload.get("spawns")
    if not isinstance(spawns, list) or not spawns:
        raise ValueError(f"scene has no spawns: {scene_dir}")
    default_spawn_id = str(payload.get("default_spawn_id", "")).strip()
    selected = next(
        (
            spawn
            for spawn in spawns
            if isinstance(spawn, dict)
            and default_spawn_id
            and str(spawn.get("spawn_id", "")).strip() == default_spawn_id
        ),
        None,
    )
    if selected is None:
        selected = next((spawn for spawn in spawns if isinstance(spawn, dict)), None)
    if selected is None:
        raise ValueError(f"scene has no valid spawn object: {scene_dir}")
    location = selected.get("location")
    rotation = selected.get("rotation") or {}
    if not isinstance(location, dict) or not isinstance(rotation, dict):
        raise ValueError(f"scene default spawn has invalid transform: {scene_dir}")
    return {
        "x": _finite_number(location.get("x"), field="spawn x"),
        "y": _finite_number(location.get("y"), field="spawn y"),
        "z": _finite_number(location.get("z"), field="spawn z"),
        "yaw_deg": _finite_number(rotation.get("yaw", 0.0), field="spawn yaw"),
    }


def materialize_interactive_scene_config(
    template_path: str | Path,
    scene_library_root: str | Path,
    output_path: str | Path,
) -> Path:
    """Expand a live UE template with every locally loadable SceneLibrary scene."""

    template = Path(template_path).expanduser().resolve()
    scene_root = Path(scene_library_root).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    config = _load_json_object(template, "interactive scene template")
    manifest = _load_json_object(scene_root / "manifest.json", "SceneLibrary manifest")
    scenes = manifest.get("scenes")
    tasks = config.get("tasks")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError(f"SceneLibrary manifest has no scenes: {scene_root / 'manifest.json'}")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"interactive scene template has no tasks: {template}")

    legacy_scene_fields = {"map", "scene_id", "lcc_scene_dir", "scene_config"}
    interactive_tasks = [
        {key: value for key, value in task.items() if key not in legacy_scene_fields}
        for task in tasks
        if isinstance(task, dict) and bool(task.get("interactive", False))
    ]
    if not interactive_tasks:
        raise ValueError(f"interactive scene template has no interactive tasks: {template}")
    task_defaults = interactive_tasks[0]
    seen_refs = {
        str(task.get("scene_ref", "")).strip().replace("\\", "/")
        for task in interactive_tasks
    }
    seen_task_ids = {str(task.get("task_id", "")).strip() for task in interactive_tasks}

    scene_entries: list[tuple[dict[str, Any], bool]] = []
    manifest_refs: set[str] = set()
    for entry in scenes:
        if not isinstance(entry, dict):
            raise ValueError("SceneLibrary manifest scene entries must be objects")
        scene_ref = str(entry.get("directory", "")).strip().replace("\\", "/")
        manifest_refs.add(scene_ref)
        scene_entries.append((entry, True))

    # Interactive deployment should also expose valid scenes copied into the
    # library after the manifest was authored. A scene is loadable only when it
    # has both scene_config.json and spawns.json; incomplete directories stay
    # out of the dropdown instead of failing the whole live deployment.
    for scene_config_path in sorted(
        scene_root.rglob("scene_config.json"),
        key=lambda path: path.relative_to(scene_root).as_posix().lower(),
    ):
        scene_dir = scene_config_path.parent
        scene_ref = scene_dir.relative_to(scene_root).as_posix()
        if scene_ref in manifest_refs or not (scene_dir / "spawns.json").is_file():
            continue
        scene_payload = _load_json_object(scene_config_path, "scene config")
        scene_entries.append(
            (
                {
                    "scene_id": str(scene_payload.get("scene_id", "")).strip() or scene_dir.name,
                    "directory": scene_ref,
                    "scene_config": scene_config_path.relative_to(scene_root).as_posix(),
                },
                False,
            )
        )

    for entry, manifest_entry in scene_entries:
        scene_ref = str(entry.get("directory", "")).strip().replace("\\", "/")
        if scene_ref in seen_refs:
            continue
        scene_dir = _scene_directory(scene_root, scene_ref)
        scene_config = _scene_directory(
            scene_root,
            str(entry.get("scene_config", f"{scene_ref}/scene_config.json")),
        )
        if not scene_dir.is_dir() or not scene_config.is_file():
            raise ValueError(f"manifest scene is incomplete: {scene_ref}")
        slug = re.sub(r"[^a-z0-9]+", "_", scene_ref.lower()).strip("_")
        task_id = f"ue_live_{slug}"
        suffix = 2
        while task_id in seen_task_ids:
            task_id = f"ue_live_{slug}_{suffix}"
            suffix += 1

        try:
            start = _default_scene_start(scene_dir)
        except ValueError:
            if manifest_entry:
                raise
            logger.warning("Skipping discovered scene with invalid spawns: %s", scene_ref)
            continue

        task = dict(task_defaults)
        task.update(
            {
                "task_id": task_id,
                "interactive": True,
                "instruction": "",
                "scene_ref": scene_ref,
                "start": start,
            }
        )
        interactive_tasks.append(task)
        seen_refs.add(scene_ref)
        seen_task_ids.add(task_id)

    config["tasks"] = interactive_tasks
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return output


def load_scene_catalog(config_path: str | Path) -> list[dict[str, str]]:
    """Read the interactive task catalog shared with the UE BenchConfig."""

    path = Path(config_path).expanduser().resolve()
    root = json.loads(path.read_text(encoding="utf-8-sig"))
    tasks = root.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"scene config has no tasks: {path}")
    scenes: list[dict[str, str]] = []
    seen_task_ids: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict) or not bool(task.get("interactive", False)):
            continue
        task_id = str(task.get("task_id", "")).strip()
        scene_ref = str(task.get("scene_ref", "")).strip().replace("\\", "/")
        if not task_id or not scene_ref or task_id in seen_task_ids:
            continue
        scene_id = str(task.get("scene_id", "")).strip() or PurePosixPath(scene_ref).name
        scenes.append({"task_id": task_id, "scene_id": scene_id, "scene_ref": scene_ref})
        seen_task_ids.add(task_id)
    if not scenes:
        raise ValueError(f"scene config has no interactive tasks: {path}")
    return scenes


class UEBridgeState:
    def __init__(
        self,
        *,
        action_wait_timeout: float = 20.0,
        observation_wait_timeout: float = 300.0,
        scene_catalog: list[dict[str, str]] | None = None,
    ) -> None:
        self.action_wait_timeout = float(action_wait_timeout)
        self.observation_wait_timeout = float(observation_wait_timeout)
        self._condition = Condition()
        self._observation: dict[str, Any] | None = None
        self._observation_sequence = 0
        self._last_observation_at: float | None = None
        self._preview: dict[str, Any] | None = None
        self._preview_sequence = 0
        self._preview_epoch = 0
        self._last_preview_at: float | None = None
        self._pending_action: dict[str, Any] | None = None
        self._pending_action_sequence = 0
        self._reset_count = 0
        self._idle_hold_count = 0
        self._ue_request_waiting = False
        self._pending_control: dict[str, Any] | None = None
        self._control_request_count = 0
        self._dispatched_control: dict[str, Any] | None = None
        self._dispatched_control_sequence = 0
        self._last_control_ack: dict[str, Any] | None = None
        self._scene_catalog = [dict(scene) for scene in (scene_catalog or [])]
        self._scene_task_ids = {
            str(scene.get("task_id", "")).strip()
            for scene in self._scene_catalog
            if str(scene.get("task_id", "")).strip()
        }

    def submit_observation(self, request_payload: dict[str, Any]) -> dict[str, Any]:
        observation = request_payload.get("observation")
        if not isinstance(observation, dict):
            raise ValueError("UE /act payload must contain an observation object")

        with self._condition:
            if (
                self._dispatched_control is not None
                and self._observation_sequence >= self._dispatched_control_sequence
            ):
                self._last_control_ack = {
                    "type": self._dispatched_control["type"],
                    "request_id": self._dispatched_control["request_id"],
                }
                self._dispatched_control = None
                self._dispatched_control_sequence = 0
            self._observation = dict(observation)
            self._observation_sequence += 1
            self._last_observation_at = time.time()
            sequence = self._observation_sequence
            self._pending_action = None
            self._pending_action_sequence = 0
            self._condition.notify_all()

            if self._pending_control is not None:
                action = self._control_response(self._pending_control)
                self._dispatched_control = dict(self._pending_control)
                self._dispatched_control_sequence = sequence
                self._pending_control = None
                return action

            deadline = time.monotonic() + self.action_wait_timeout
            self._ue_request_waiting = True
            try:
                while self._pending_action_sequence != sequence:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._idle_hold_count += 1
                        return self._idle_hold_response()
                    self._condition.wait(remaining)

                action = dict(self._pending_action or {})
                self._pending_action = None
                self._pending_action_sequence = 0
                return action
            finally:
                self._ue_request_waiting = False

    def wait_for_observation(self, *, after: int = 0) -> dict[str, Any]:
        with self._condition:
            deadline = time.monotonic() + self.observation_wait_timeout
            while self._observation is None or self._observation_sequence <= int(after):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for UE observation after sequence {after}")
                self._condition.wait(remaining)
            result = dict(self._observation)
            result["_bridge_sequence"] = self._observation_sequence
            if self._last_control_ack is not None:
                result["_bridge_control_ack"] = dict(self._last_control_ack)
            return result

    def submit_preview(self, request_payload: dict[str, Any]) -> int:
        """Publish an interactive UE preview without touching the /act state machine."""

        preview = request_payload.get("preview")
        if not isinstance(preview, dict):
            raise ValueError("UE /preview payload must contain a preview object")
        if not any(
            preview.get(field)
            for field in (
                "rgb_front",
                "rgb_left",
                "rgb_right",
                "rgb_rear",
                "dashboard_rgb_overhead",
            )
        ):
            raise ValueError("UE /preview payload must contain at least one RGB view")

        with self._condition:
            published = dict(preview)
            published["_bridge_preview_epoch"] = self._preview_epoch
            self._preview = published
            self._preview_sequence += 1
            self._last_preview_at = time.time()
            sequence = self._preview_sequence
            self._condition.notify_all()
            return sequence

    def wait_for_preview(
        self,
        *,
        after: int = 0,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Long-poll the latest interactive preview on an independent sequence."""

        with self._condition:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while self._preview is None or self._preview_sequence <= int(after):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"timed out waiting for UE preview after sequence {after}"
                    )
                self._condition.wait(remaining)
            result = dict(self._preview)
            result["_bridge_preview_sequence"] = self._preview_sequence
            return result

    def submit_action(self, action: dict[str, Any]) -> int:
        with self._condition:
            if self._observation is None or self._observation_sequence <= 0:
                raise ValueError("cannot submit an action before the first UE observation")
            self._pending_action = dict(action)
            self._pending_action_sequence = self._observation_sequence
            self._condition.notify_all()
            return self._pending_action_sequence

    def reset(self) -> None:
        with self._condition:
            self._pending_action = None
            self._pending_action_sequence = 0
            self._pending_control = None
            self._dispatched_control = None
            self._dispatched_control_sequence = 0
            self._last_control_ack = None
            self._preview = None
            self._preview_epoch += 1
            self._reset_count += 1
            self._condition.notify_all()

    def request_scene_control(
        self,
        control_type: str,
        *,
        target_task_id: str = "",
    ) -> dict[str, Any]:
        control_type = str(control_type).strip().lower()
        if control_type not in {"scene_reset", "switch_scene", "episode_reset"}:
            raise ValueError(f"unsupported scene control type: {control_type}")
        target_task_id = str(target_task_id).strip()
        if control_type == "switch_scene":
            if not target_task_id:
                raise ValueError("switch_scene requires target_task_id")
            if self._scene_task_ids and target_task_id not in self._scene_task_ids:
                raise ValueError(f"unknown target_task_id: {target_task_id}")
        with self._condition:
            in_flight = self._pending_control or self._dispatched_control
            if in_flight is not None:
                return {
                    "ok": True,
                    "accepted": False,
                    "request_id": in_flight["request_id"],
                    "observation_sequence": self._observation_sequence,
                    "message": "scene control already pending",
                }

            self._control_request_count += 1
            request_prefix = control_type.replace("_", "-")
            control = {
                "type": control_type,
                "request_id": f"{request_prefix}-{self._control_request_count}",
            }
            if target_task_id:
                control["target_task_id"] = target_task_id
            if self._ue_request_waiting and self._observation_sequence > 0:
                self._pending_action = self._control_response(control)
                self._pending_action_sequence = self._observation_sequence
                self._dispatched_control = dict(control)
                self._dispatched_control_sequence = self._observation_sequence
            else:
                self._pending_control = dict(control)
            self._condition.notify_all()
            return {
                "ok": True,
                "accepted": True,
                "request_id": control["request_id"],
                "observation_sequence": self._observation_sequence,
                "message": f"{control_type} queued for UE",
            }

    def request_scene_reset(self) -> dict[str, Any]:
        """Backward-compatible next-scene control."""

        return self.request_scene_control("scene_reset")

    def scene_catalog(self) -> dict[str, Any]:
        with self._condition:
            observation = dict(self._observation or {})
            return {
                "ok": True,
                "scenes": [dict(scene) for scene in self._scene_catalog],
                "current_task_id": str(observation.get("task_id", "")),
                "current_scene_id": str(observation.get("scene_id", "")),
            }

    def status(self) -> dict[str, Any]:
        with self._condition:
            observation_age_s = (
                max(0.0, time.time() - self._last_observation_at)
                if self._last_observation_at is not None
                else None
            )
            preview_age_s = (
                max(0.0, time.time() - self._last_preview_at)
                if self._last_preview_at is not None
                else None
            )
            return {
                "ok": True,
                "observation_sequence": self._observation_sequence,
                "has_observation": self._observation is not None,
                "last_observation_at": self._last_observation_at,
                "last_observation_age_s": observation_age_s,
                "preview_sequence": self._preview_sequence,
                "preview_epoch": self._preview_epoch,
                "has_preview": self._preview is not None,
                "last_preview_at": self._last_preview_at,
                "last_preview_age_s": preview_age_s,
                "ue_waiting_for_action": (
                    self._ue_request_waiting
                    and self._pending_action_sequence != self._observation_sequence
                ),
                "reset_count": self._reset_count,
                "idle_hold_count": self._idle_hold_count,
                "pending_control": (
                    dict(self._pending_control or self._dispatched_control)
                    if self._pending_control is not None or self._dispatched_control is not None
                    else None
                ),
                "last_control_ack": (
                    dict(self._last_control_ack)
                    if self._last_control_ack is not None
                    else None
                ),
                "available_scene_count": len(self._scene_catalog),
            }

    @staticmethod
    def _control_response(control: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "type": str(control["type"]),
            "request_id": str(control["request_id"]),
        }
        if control.get("target_task_id"):
            payload["target_task_id"] = str(control["target_task_id"])
        return {
            "schema_version": 2,
            "control": payload,
        }

    @staticmethod
    def _idle_hold_response() -> dict[str, Any]:
        return {
            "schema_version": 2,
            "control_mode": "continuous",
            "stop": False,
            "action_horizon": 16,
            "valid_action_dim": 4,
            "execution_semantics": "canonical_relative_v1",
            "continuous_action": [[0.0, 0.0, 0.0, 0.0] for _ in range(16)],
            "chunk_execute_horizon": 1,
            "idle_hold": True,
        }


class UEBridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address, state: UEBridgeState):
        super().__init__(server_address, UEBridgeRequestHandler)
        self.bridge_state = state


class UEBridgeRequestHandler(BaseHTTPRequestHandler):
    server: UEBridgeHTTPServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path in {"/", "/health", "/healthz"}:
                self._send_json(self.server.bridge_state.status())
                return
            if parsed.path == "/obs":
                raw_after = parse_qs(parsed.query).get("after", ["0"])[0]
                observation = self.server.bridge_state.wait_for_observation(after=int(raw_after))
                self._send_json(observation)
                return
            if parsed.path == "/preview":
                query = parse_qs(parsed.query)
                raw_after = query.get("after", ["0"])[0]
                raw_timeout = query.get("timeout", ["15"])[0]
                preview = self.server.bridge_state.wait_for_preview(
                    after=int(raw_after),
                    timeout=min(30.0, max(0.0, float(raw_timeout))),
                )
                self._send_json(preview)
                return
            if parsed.path == "/scenes":
                self._send_json(self.server.bridge_state.scene_catalog())
                return
            self._send_json({"ok": False, "error": "not_found"}, 404)
        except TimeoutError as exc:
            if parsed.path == "/preview":
                self._send_empty(204)
            else:
                self._send_json({"ok": False, "error": str(exc)}, 504)
        except (TypeError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, 400)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            if parsed.path == "/act" and isinstance(payload.get("observation"), dict):
                action = self.server.bridge_state.submit_observation(payload)
                self._send_json(action)
                return
            if parsed.path == "/preview":
                sequence = self.server.bridge_state.submit_preview(payload)
                self._send_json({"ok": True, "preview_sequence": sequence})
                return
            if parsed.path == "/act":
                sequence = self.server.bridge_state.submit_action(payload)
                self._send_json({"ok": True, "observation_sequence": sequence})
                return
            if parsed.path == "/reset":
                self.server.bridge_state.reset()
                self._send_json(self.server.bridge_state.status())
                return
            if parsed.path in {"/scene_reset", "/next_scene"}:
                self._send_json(self.server.bridge_state.request_scene_reset())
                return
            if parsed.path == "/switch_scene":
                self._send_json(self.server.bridge_state.request_scene_control(
                    "switch_scene",
                    target_task_id=str(payload.get("target_task_id", "")),
                ))
                return
            if parsed.path == "/episode_reset":
                self._send_json(self.server.bridge_state.request_scene_control("episode_reset"))
                return
            self._send_json({"ok": False, "error": "not_found"}, 404)
        except TimeoutError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 504)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, 400)

    def _read_json(self) -> dict[str, Any]:
        return read_http_json_body(self)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def log_message(self, fmt: str, *args) -> None:
        logger.debug("%s - %s", self.address_string(), fmt % args)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8900,
    *,
    action_wait_timeout: float = 20.0,
    observation_wait_timeout: float = 300.0,
    scene_catalog: list[dict[str, str]] | None = None,
) -> UEBridgeHTTPServer:
    state = UEBridgeState(
        action_wait_timeout=action_wait_timeout,
        observation_wait_timeout=observation_wait_timeout,
        scene_catalog=scene_catalog,
    )
    return UEBridgeHTTPServer((host, int(port)), state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--action-wait-timeout", type=float, default=20.0)
    parser.add_argument("--observation-wait-timeout", type=float, default=300.0)
    parser.add_argument("--scene-config", default="", help="interactive BenchConfig used to populate scene controls")
    parser.add_argument(
        "--scene-library-root",
        default="",
        help="SceneLibrary root used to expand the interactive scene template",
    )
    parser.add_argument(
        "--resolved-scene-config",
        default="",
        help="generated BenchConfig shared by the bridge and Unreal Engine",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [ue-bridge] %(message)s")
    scene_config = str(args.scene_config).strip()
    scene_root = str(args.scene_library_root).strip()
    resolved_scene_config = str(args.resolved_scene_config).strip()
    if scene_root or resolved_scene_config:
        if not scene_config or not scene_root or not resolved_scene_config:
            parser.error(
                "--scene-config, --scene-library-root, and --resolved-scene-config "
                "must be provided together"
            )
        scene_config = str(
            materialize_interactive_scene_config(
                scene_config,
                scene_root,
                resolved_scene_config,
            )
        )
        logger.info("Generated UE live scene config: %s", scene_config)
    scene_catalog = load_scene_catalog(scene_config) if scene_config else []
    server = create_server(
        args.host,
        args.port,
        action_wait_timeout=args.action_wait_timeout,
        observation_wait_timeout=args.observation_wait_timeout,
        scene_catalog=scene_catalog,
    )
    logger.info("UE live bridge listening on http://%s:%d", args.host, args.port)
    logger.info("UE live bridge scene catalog: %d interactive tasks", len(scene_catalog))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
