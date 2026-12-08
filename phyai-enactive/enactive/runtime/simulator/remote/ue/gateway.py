"""UE gateway used by the RL environment."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from enactive.runtime.simulator.remote.http import read_http_json_body


_MAX_RESPONSE_ERRORS = 128


def record_gateway_response_error(
    run_state: dict[str, Any],
    *,
    path: str,
    status: int,
    payload: dict[str, Any],
    exc: BaseException,
) -> None:
    details = _response_error_details(payload)
    errors = run_state.setdefault("response_errors", [])
    event = {
        "time": time.time(),
        "path": str(path),
        "status": int(status),
        "assignment_id": str(details.get("assignment_id", "")),
        "batch_id": str(details.get("batch_id", "")),
        "step_id": details.get("step_id"),
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    errors.append(event)
    del errors[:-_MAX_RESPONSE_ERRORS]


def _response_error_details(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("observation", "outcome"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            merged = dict(payload)
            merged.update(nested)
            return merged
    return payload


@dataclass(frozen=True)
class GatewayEvent:
    assignment_id: str
    kind: str
    payload: dict[str, Any]
    token: str | None = None


@dataclass
class _AssignmentState:
    events: deque[GatewayEvent] = field(default_factory=deque)
    actions: dict[str, dict[str, Any]] = field(default_factory=dict)
    step_tokens: dict[int, str] = field(default_factory=dict)
    step_actions: dict[int, dict[str, Any]] = field(default_factory=dict)
    next_token: int = 0
    policy_version: int = 0
    last_step_id: int | None = None
    completed: bool = False


class UEEnvGateway:
    """Coordinate one blocked UE request per registered assignment."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._states: dict[str, _AssignmentState] = {}

    def register_assignments(self, assignments: list[str | dict[str, Any]]) -> None:
        with self._condition:
            for assignment in assignments:
                if isinstance(assignment, dict):
                    assignment_id = str(assignment.get("assignment_id", "")).strip()
                    policy_version = int(assignment.get("policy_version", 0))
                else:
                    assignment_id = str(assignment).strip()
                    policy_version = 0
                if not assignment_id:
                    raise ValueError("assignment_id must be non-empty")
                self._states[assignment_id] = _AssignmentState(policy_version=policy_version)
            self._condition.notify_all()

    def submit_observation(
        self,
        request_payload: dict[str, Any],
        timeout: float | None = None,
    ) -> dict[str, Any]:
        observation = request_payload.get("observation") or {}
        assignment_id = str(observation.get("assignment_id", "")).strip()
        with self._condition:
            state = self._get_state(assignment_id)
            if state.completed:
                raise ValueError(f"assignment {assignment_id} is completed")
            policy_version = int(observation.get("policy_version", state.policy_version))
            if policy_version != state.policy_version:
                raise ValueError(
                    f"policy_version mismatch for {assignment_id}: "
                    f"expected {state.policy_version}, got {policy_version}"
                )
            step_id = observation.get("step_id")
            if step_id is not None:
                step_id = int(step_id)
                if step_id in state.step_actions:
                    return dict(state.step_actions[step_id])
                if step_id in state.step_tokens:
                    token = state.step_tokens[step_id]
                    self._wait_for(
                        lambda: step_id in state.step_actions or token in state.actions,
                        timeout,
                    )
                    if step_id in state.step_actions:
                        return dict(state.step_actions[step_id])
                    return dict(state.actions[token])
                if state.last_step_id is not None and step_id <= state.last_step_id:
                    raise ValueError(f"duplicate or stale step_id for {assignment_id}: {step_id}")
                state.last_step_id = step_id
            token = f"{assignment_id}:{state.next_token}"
            state.next_token += 1
            if step_id is not None:
                state.step_tokens[step_id] = token
            state.events.append(GatewayEvent(assignment_id, "observation", observation, token))
            self._condition.notify_all()
            self._wait_for(lambda: token in state.actions, timeout)
            action = dict(state.actions[token])
            if step_id is not None:
                state.step_actions[step_id] = action
            else:
                state.actions.pop(token, None)
            return action

    def submit_episode_end(self, outcome: dict[str, Any]) -> None:
        assignment_id = str(outcome.get("assignment_id", "")).strip()
        with self._condition:
            state = self._get_state(assignment_id)
            if state.completed:
                raise ValueError(f"assignment {assignment_id} is already completed")
            policy_version = int(outcome.get("policy_version", state.policy_version))
            if policy_version != state.policy_version:
                raise ValueError(
                    f"policy_version mismatch for {assignment_id}: "
                    f"expected {state.policy_version}, got {policy_version}"
                )
            state.completed = True
            state.events.append(GatewayEvent(assignment_id, "outcome", outcome))
            self._condition.notify_all()

    def wait_event(self, assignment_id: str, timeout: float | None = None) -> GatewayEvent:
        with self._condition:
            state = self._get_state(assignment_id)
            self._wait_for(lambda: bool(state.events), timeout)
            return state.events.popleft()

    def submit_action(self, token: str | None, action_payload: dict[str, Any]) -> None:
        if token is None:
            raise ValueError("observation event has no action token")
        with self._condition:
            assignment_id, separator, _ = token.rpartition(":")
            if not separator:
                raise ValueError(f"invalid action token: {token}")
            state = self._get_state(assignment_id)
            payload = dict(action_payload)
            payload_assignment_id = str(
                payload.get("assignment_id", assignment_id)
            ).strip()
            if payload_assignment_id != assignment_id:
                raise ValueError(
                    f"action assignment_id mismatch: expected {assignment_id}, "
                    f"got {payload_assignment_id}"
                )
            policy_version = int(
                payload.get("policy_version", state.policy_version)
            )
            if policy_version != state.policy_version:
                raise ValueError(
                    f"policy_version mismatch for {assignment_id}: "
                    f"expected {state.policy_version}, got {policy_version}"
                )
            continuous_action = payload.get("continuous_action")
            if not isinstance(continuous_action, list) or not continuous_action:
                raise ValueError("continuous_action must be a non-empty list")
            state.actions[token] = payload
            for step_id, step_token in state.step_tokens.items():
                if step_token == token:
                    state.step_actions[step_id] = dict(payload)
                    break
            self._condition.notify_all()

    def completed_assignment_ids(self, assignment_ids: list[str]) -> list[str]:
        """Return registered assignments that have published an outcome."""
        with self._condition:
            return [
                assignment_id
                for assignment_id in assignment_ids
                if assignment_id in self._states
                and self._states[assignment_id].completed
            ]

    def _get_state(self, assignment_id: str) -> _AssignmentState:
        if not assignment_id or assignment_id not in self._states:
            raise ValueError(f"unknown assignment_id: {assignment_id!r}")
        return self._states[assignment_id]

    def _wait_for(self, predicate, timeout: float | None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not predicate():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("gateway wait timed out")
            self._condition.wait(remaining)


def create_gateway_server(
    gateway: UEEnvGateway,
    *,
    host: str = "0.0.0.0",
    port: int = 5810,
    timeout: float = 120.0,
    model_name: str = "enactive",
    capture_width: int = 640,
    capture_height: int = 480,
    model_max_chunks: int = 0,
) -> ThreadingHTTPServer:
    """Expose the in-process gateway through the UE worker HTTP protocol."""
    run_state = {"run_directory": "", "batches": {}, "response_errors": []}

    def health_payload() -> dict:
        return {
            "ok": True,
            "model_name": model_name,
            "run_directory": run_state["run_directory"],
            "capture_resolution": {
                "width": int(capture_width),
                "height": int(capture_height),
            },
            "model_max_chunks": int(model_max_chunks),
            "inference_timeout_sec": float(timeout),
            "response_error_count": len(run_state["response_errors"]),
            "recent_response_errors": list(run_state["response_errors"][-8:]),
        }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/health", "/v1/health"}:
                self._send(health_payload())
                return
            if parsed.path == "/v1/batch_status":
                batch_id = str(parse_qs(parsed.query).get("batch_id", [""])[0]).strip()
                if not batch_id or batch_id not in run_state["batches"]:
                    self._send({"ok": False, "error": "unknown_batch"}, 404)
                    return
                self._send(run_state["batches"][batch_id])
                return
            if parsed.path == "/v1/gateway_status":
                self._send(
                    {
                        "ok": True,
                        "run_directory": run_state["run_directory"],
                        "batches": run_state["batches"],
                        "response_errors": list(run_state["response_errors"]),
                    }
                )
                return
            if parsed.path not in {"/health", "/v1/health"}:
                self._send({"ok": False, "error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
                if self.path in {"/act", "/v1/observation"}:
                    result = gateway.submit_observation(payload, timeout=timeout)
                elif self.path in {"/episode_end", "/v1/episode_end"}:
                    gateway.submit_episode_end(payload)
                    result = {"ok": True}
                elif self.path == "/run/start":
                    run_state["run_directory"] = str(payload.get("run_directory", "")).strip()
                    if not run_state["run_directory"]:
                        raise ValueError("run_directory must be non-empty")
                    result = health_payload()
                elif self.path == "/v1/batch_end":
                    batch_id = str(payload.get("batch_id", "")).strip()
                    env_id = str(payload.get("env_id", "")).strip()
                    if not batch_id or not env_id:
                        raise ValueError("batch_id and env_id must be non-empty")
                    status = dict(payload)
                    assignment_ids = [
                        str(value) for value in payload.get("assignment_ids", [])
                    ]
                    if bool(status.get("ok", False)):
                        completed = set(
                            gateway.completed_assignment_ids(assignment_ids)
                        )
                        missing = [
                            assignment_id
                            for assignment_id in assignment_ids
                            if assignment_id not in completed
                        ]
                        status["missing_assignment_ids"] = missing
                        if missing:
                            status["ok"] = False
                            status["error"] = "missing_episode_outcomes"
                    run_state["batches"][batch_id] = status
                    result = {"ok": bool(status.get("ok", False))}
                else:
                    self._send({"ok": False, "error": "not_found"}, 404)
                    return
                self._send(result, source_payload=payload)
            except (TimeoutError, ValueError) as exc:
                self._send({"ok": False, "error": str(exc)}, 409)

        def _read_json(self) -> dict:
            return read_http_json_body(self)

        def _send(
            self,
            payload: dict,
            status: int = 200,
            *,
            source_payload: dict[str, Any] | None = None,
        ) -> None:
            body = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                record_gateway_response_error(
                    run_state,
                    path=self.path,
                    status=status,
                    payload=source_payload or payload,
                    exc=exc,
                )

        def log_message(self, format: str, *args) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


__all__ = [
    "GatewayEvent",
    "UEEnvGateway",
    "create_gateway_server",
    "record_gateway_response_error",
]
