"""Environment RPC for a resident ARX deployment client."""

from __future__ import annotations

import base64
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from contextlib import contextmanager
import hashlib
import hmac
import io
import json
import logging
import math
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid

import numpy as np

from .arx import ARX_ACTION_DIM, ARX_ARMS, ARX_CAMERA_VIEWS
from .control import ControlArbiter, ControlCancelled


ARX_RLT_PROTOCOL = "enactive_arx_rlt_v2"
_LOGGER = logging.getLogger(__name__)
_POST_OPERATIONS = frozenset({
    "claim", "observe", "start", "continue", "commit_prefix", "execute", "segment_end", "end",
    "hold", "release", "heartbeat", "takeover", "resume",
})
_HUMAN_HANDOFF = frozenset({"takeover", "resume"})
_SENSOR_KEYS = tuple(f"image:{name}" for name in ARX_CAMERA_VIEWS) + tuple(f"joint:{arm}" for arm in ARX_ARMS)


class RLTControlSuperseded(ValueError):
    code = "control_superseded"


class ArxRLTRequestError(RuntimeError):
    def __init__(self, operation: str, status_code: int, message: str, code: str = "request_rejected"):
        self.operation, self.status_code, self.message, self.code = operation, status_code, message, code
        super().__init__(operation, status_code, message, code)

    def __str__(self) -> str:
        return f"ARX {self.operation} rejected ({self.status_code}): {self.message}"


def read_executor_token(path: str | Path) -> str:
    token = Path(path).expanduser().read_text().strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token) is None:
        raise ValueError("ARX executor token must contain 32–256 URL-safe characters")
    return token


def validate_executor_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1"}
        or not parsed.port
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("ARX executor_url must be a loopback HTTP origin with an explicit port")
    return url.rstrip("/")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ArxRLTClient:
    """Use the loopback executor endpoint, directly or through an SSH tunnel."""

    def __init__(self, url: str, *, token_file: str | Path, timeout: float = 30.0):
        self.url = validate_executor_url(url)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("ARX executor timeout must be positive and finite")
        self.owner = uuid.uuid4().hex
        self._token = read_executor_token(token_file)
        self._http = build_opener(ProxyHandler({}), _NoRedirect())

    def _json(self, operation: str, body=None) -> dict:
        headers = {"Authorization": f"Bearer {self._token}"}
        data = None
        if body is not None:
            data = json.dumps(body, allow_nan=False).encode()
            headers["Content-Type"] = "application/json"
        request = Request(f"{self.url}/rlt/{operation}", data=data, headers=headers)
        try:
            with self._http.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                try:
                    result = json.load(error)
                except (ValueError, OSError):
                    result = {}
            if not isinstance(result, dict):
                result = {}
            raise ArxRLTRequestError(
                operation, error.code, str(result.get("error") or error.reason),
                str(result.get("code") or "request_rejected"),
            ) from None

    def request(self, operation: str, **body) -> dict:
        if operation not in _POST_OPERATIONS:
            raise ValueError("Unknown ARX executor operation")
        body.setdefault("request_id", uuid.uuid4().hex)
        return self._json(operation, {**body, "owner": self.owner})

    def health(self) -> dict:
        return self._json("health")

    def observation(self, instruction: str) -> dict:
        return self.decode_observation(self.request("observe"), instruction)

    @staticmethod
    def decode_observation(value: dict, instruction: str) -> dict:
        with np.load(io.BytesIO(base64.b64decode(value["arrays"], validate=True)), allow_pickle=False) as arrays:
            return {
                "instruction": instruction,
                "proprio_state": arrays["proprio_state"].copy(),
                "rgb_views": {key: arrays[key].copy() for key in ARX_CAMERA_VIEWS},
                "episode_id": value["episode_id"],
                "control_generation": value["control_generation"],
                "observation_requested_at": value["requested_at"],
                "observation_captured_at": value["captured_at"],
                "sensor_timestamps": value["sensor_timestamps"],
            }


def _pack_observation(observation: dict, *, episode: int, generation: int) -> dict:
    stream = io.BytesIO()
    np.savez(stream, proprio_state=observation["proprio_state"], **observation["rgb_views"])
    return {
        "arrays": base64.b64encode(stream.getvalue()).decode("ascii"),
        "episode_id": episode,
        "control_generation": generation,
        "sensor_timestamps": observation["sensor_timestamps"],
        "requested_at": observation["observation_requested_at"],
        "captured_at": observation["observation_captured_at"],
    }


class ArxRLTExecutor:
    """Run queued RPCs on the deployment loop at its paused boundary."""

    def __init__(self, backend: Any, *, idle, on_claim, token_file: str | Path, lease_seconds: float = 15.0):
        self.backend, self._idle, self._on_claim = backend, idle, on_claim
        self._token = read_executor_token(token_file)
        self._chunk_size = backend.chunk_execute_horizon
        if type(self._chunk_size) is not int or self._chunk_size < 1:
            raise ValueError("ARX RLT requires an explicit action execution horizon")
        self._lease_seconds = float(lease_seconds)
        if not math.isfinite(self._lease_seconds) or self._lease_seconds <= 0:
            raise ValueError("ARX executor lease must be positive and finite")
        self._config_hash = hashlib.sha256(backend.config_path.read_bytes()).hexdigest()
        self._executor_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._requests = queue.Queue(maxsize=8)
        self._owner: str | None = None
        self._expiry = 0.0
        self._generation = 0
        self._episode = 0
        self._control: ControlArbiter | None = None
        self._epoch: int | None = None
        self._active = False
        self._end_pending = False
        self._needs_barrier = False
        self._barrier_retry_at = 0.0
        self._teaching = False
        self._handoff_pending = None
        self._last_handback = None
        self._end_result: dict | None = None
        self._segment_result: dict | None = None
        self._last_result: dict | None = None
        self._prefix: tuple[str, np.ndarray] | None = None
        self._executions: dict[str, tuple[str, dict | None]] = {}

    def health(self) -> dict:
        with self._lock:
            return {
                "protocol": ARX_RLT_PROTOCOL,
                "executor_id": self._executor_id,
                "robot_config_sha256": self._config_hash,
                "chunk_size": self._chunk_size,
                "model_hz": self.backend.config.model_hz,
                "motion_enabled": bool(self.backend.motion_enabled),
                "continuation_supported": True,
                "segment_end_supported": True,
                "committed_prefix_supported": callable(getattr(self.backend, "commit_rlt_prefix", None)),
                "stride_observations_supported": True,
                "takeover_supported": self._takeover_supported(),
                "leased": self._owner is not None,
                "episode_id": self._episode,
                "control_generation": self._generation,
                "active": self._active,
                "teaching": self._teaching,
            }

    @contextmanager
    def operator_action(self, action: str):
        """Fence ordinary controls and allow an operator stop to cancel the lease."""
        with self._lock:
            if self._owner is not None or self._needs_barrier or self._teaching:
                if action not in {"pause", "stop"}:
                    raise RuntimeError("ARX Stage 2 owns the executor; stop or finish the episode first")
                self._revoke()
            yield

    def _revoke(self) -> None:
        if self._control is not None:
            self._control.fault("rlt_lease_revoked")
        self._owner = None
        self._generation += 1
        self._active = self._end_pending = False
        self._prefix = None
        self._handoff_pending = None
        self._needs_barrier = True

    def _takeover_supported(self) -> bool:
        return bool(getattr(self.backend, "rlt_takeover_supported", lambda: False)())

    def submit(self, operation: str, body: dict, *, timeout: float = 30.0) -> dict:
        owner, request_id = body.get("owner"), body.get("request_id")
        if operation not in _POST_OPERATIONS:
            raise ValueError("Unknown ARX executor operation")
        if not all(isinstance(value, str) and 8 <= len(value) <= 128 for value in (owner, request_id)):
            raise ValueError("ARX executor requires an owner and request identity")
        with self._lock:
            if operation == "heartbeat":
                self._authorize(owner)
                self._expiry = time.monotonic() + self._lease_seconds
                return self.health()
            if self._needs_barrier:
                raise RLTControlSuperseded("ARX control recovery is awaiting worker confirmation")
            if operation not in {"claim", "observe"}:
                self._authorize(owner)
            if operation in {"end", "segment_end"}:
                self._validate_end(body, segment=operation == "segment_end")
            if operation == "segment_end" and (self._teaching or self._handoff_pending is not None):
                raise RLTControlSuperseded("ARX insertion ending requires completed handback")
            if operation in _HUMAN_HANDOFF:
                if (
                    not self._takeover_supported() or not self._active or self._end_pending
                    or self._handoff_pending is not None or self._teaching == (operation == "takeover")
                    or body.get("episode_id") != self._episode or body.get("control_generation") != self._generation
                ):
                    raise RLTControlSuperseded("ARX teaching request does not own this episode generation")
            future: Future = Future()
            try:
                self._requests.put_nowait((operation, body, self._generation, time.monotonic(), future))
            except queue.Full:
                raise RuntimeError("ARX executor request queue is full") from None
            if operation in {"hold", "release", "end"}:
                self._end_pending = True
            if operation in _HUMAN_HANDOFF:
                self._handoff_pending = operation
                self._prefix = None
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            future.cancel()
            with self._lock:
                if owner == self._owner:
                    self._revoke()
            raise RuntimeError("ARX executor request timed out") from None

    def _authorize(self, owner: str) -> None:
        if owner != self._owner or time.monotonic() >= self._expiry:
            raise ValueError("ARX executor lease is absent or expired")

    def _complete_barrier(self) -> None:
        self.backend.quiesce_rlt()
        if self._teaching:
            self.backend.set_rlt_teaching(False)
        with self._lock:
            self._teaching = False
            self._needs_barrier = False
            self._barrier_retry_at = 0.0

    def tick(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._owner is not None and now >= self._expiry:
                self._revoke()
            recover = self._needs_barrier and now >= self._barrier_retry_at
        if recover:
            try:
                self._complete_barrier()
            except (OSError, RuntimeError, ValueError) as error:
                with self._lock:
                    self._barrier_retry_at = time.monotonic() + 1.0
                _LOGGER.warning("ARX control recovery is awaiting worker confirmation: %s", error)
        try:
            operation, body, generation, submitted_at, future = self._requests.get_nowait()
        except queue.Empty:
            return
        if not future.set_running_or_notify_cancel():
            return
        try:
            with self._lock:
                if generation != self._generation:
                    raise RLTControlSuperseded("ARX request predates a control transition")
                if self._needs_barrier:
                    raise RLTControlSuperseded("ARX control recovery is awaiting worker confirmation")
                if operation not in {"claim", "observe"}:
                    self._authorize(body["owner"])
            future.set_result(self._dispatch(operation, body, generation, submitted_at))
        except Exception as error:
            if operation in {"start", "continue", "execute", "end", "segment_end", *_HUMAN_HANDOFF} and not isinstance(
                error, RLTControlSuperseded
            ):
                with self._lock:
                    if generation == self._generation and body["owner"] == self._owner:
                        self._revoke()
            future.set_exception(error)

    def _observe(self, generation: int) -> dict:
        return _pack_observation(self.backend.get_observation(fresh=True), episode=self._episode, generation=generation)

    def _dispatch(self, operation: str, body: dict, generation: int, submitted_at: float) -> dict:
        if operation == "claim":
            with self._lock:
                if self._needs_barrier or generation != self._generation:
                    raise RLTControlSuperseded("ARX claim predates a confirmed control boundary")
                if self._owner == body["owner"]:
                    return self.health()
                if self._owner is not None or self._teaching or not self._idle():
                    raise ValueError("Pause ordinary ARX execution before claiming the executor")
                self._on_claim()
                self._owner = body["owner"]
                self._expiry = time.monotonic() + self._lease_seconds
                self._generation += 1
                return self.health()
        if operation == "observe":
            with self._lock:
                if self._teaching or self._handoff_pending is not None:
                    raise RLTControlSuperseded("ARX observations require model control during an active episode")
                if self._owner is not None:
                    self._authorize(body["owner"])
                elif not self._idle():
                    raise ValueError("Pause ordinary ARX execution before observing through RLT")
            return self._observe(generation)
        if operation in {"start", "continue"}:
            with self._lock:
                if generation != self._generation:
                    raise RLTControlSuperseded("ARX continuation predates a control transition")
                self._authorize(body["owner"])
                if self._active or self._end_pending or self._teaching or not self._idle() or not self.backend.rlt_continuation_ready():
                    raise ValueError("Stage 2 continuation requires an enabled, paused ARX executor")
                self._episode += 1
                self._generation += 1
                generation = self._generation
                self._control = ControlArbiter(str(self._episode))
                self._epoch = self._control.begin("policy", reason="stage2_continue")
                self._control.confirm(self._epoch, "policy")
                self._active = True
                self._last_result = self._end_result = self._segment_result = self._prefix = None
                self._last_handback = None
                self._executions.clear()
            return self._observe(generation)
        if operation == "commit_prefix":
            with self._lock:
                self._check_execution_generation(body, generation)
                if (
                    not self._active or self._end_pending or self._prefix is not None
                    or self._teaching or self._handoff_pending is not None
                ):
                    raise RLTControlSuperseded("ARX cannot commit another prefix at this boundary")
                commands = self._action_chunk(body)
                if len(commands) >= self._chunk_size:
                    raise ValueError("ARX RTC commitment must leave room for a new suffix")
                committed = self.backend.commit_rlt_prefix(commands)
                if committed.shape != commands.shape or not np.isfinite(committed).all():
                    raise ValueError("ARX committed prefix differs from its action shape")
                self._prefix = (body["request_id"], committed.copy())
                return {
                    "commit_id": body["request_id"],
                    "robot_targets": committed.tolist(),
                    "execution_authority": self._authority(body["owner"], generation),
                }
        if operation == "execute":
            return self._execute(body, generation)
        if operation in _HUMAN_HANDOFF:
            return self._switch_teaching(body, generation, enabled=operation == "takeover")
        if operation in {"end", "segment_end"}:
            return self._end(body, generation, submitted_at, segment=operation == "segment_end")
        with self._lock:
            if generation != self._generation:
                raise RLTControlSuperseded("ARX stop predates a control transition")
            if operation == "release":
                self._revoke()
            else:
                if self._control is not None:
                    self._control.fault("rlt_hold")
                self._active = self._end_pending = False
                self._prefix = None
                self._handoff_pending = None
                self._generation += 1
                self._needs_barrier = True
        self._complete_barrier()
        return self.health()

    def _authority(self, owner: str, generation: int) -> dict:
        return {
            "schema": "leased_executor_v1",
            "executor_id": self._executor_id,
            "lease_id": hashlib.sha256(owner.encode()).hexdigest(),
            "episode_id": self._episode,
            "generation": generation,
        }

    def _check_execution_generation(self, body: dict, generation: int) -> None:
        if (
            generation != self._generation
            or body.get("control_generation") != generation
            or body.get("episode_id") != self._episode
        ):
            raise RLTControlSuperseded("ARX action does not belong to the active episode generation")

    def _action_chunk(self, body: dict) -> np.ndarray:
        actions = np.asarray(body.get("actions"), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != ARX_ACTION_DIM or not 0 < len(actions) <= self._chunk_size:
            raise ValueError("Invalid ARX execution chunk shape")
        if not np.isfinite(actions).all():
            raise ValueError("ARX execution chunk contains non-finite targets")
        return actions

    def _switch_teaching(self, body: dict, generation: int, *, enabled: bool) -> dict:
        with self._lock:
            operation = "takeover" if enabled else "resume"
            if generation != self._generation or self._handoff_pending != operation:
                raise RLTControlSuperseded("ARX teaching request predates a control transition")
            if not self._active or self._end_pending:
                self._handoff_pending = None
                raise RLTControlSuperseded("ARX episode ended before the teaching transition")
            self._prefix = None
            source = "human" if enabled else "policy"
            epoch = self._control.begin(source, reason="dagger_takeover" if enabled else "dagger_handback")
            if enabled:
                self._teaching = True
        self.backend.quiesce_rlt()
        self.backend.set_rlt_teaching(enabled)
        next_generation = generation + 1
        observation = self._observe(next_generation) if not enabled else None
        with self._lock:
            self._authorize(body["owner"])
            if generation != self._generation:
                raise RLTControlSuperseded("ARX teaching transition lost its lease")
            self._control.confirm(epoch, source)
            self._epoch = epoch
            self._generation = next_generation
            self._teaching = enabled
            self._handoff_pending = None
            self._last_result = self._last_handback = None
            acknowledgement = {
                "episode_id": self._episode,
                "control_generation": next_generation,
                "teaching": enabled,
                "execution_authority": self._authority(body["owner"], next_generation),
            }
            if not enabled:
                acknowledgement["completed_at"] = time.monotonic()
                self._last_handback = acknowledgement.copy()
                acknowledgement["observation"] = observation
            return acknowledgement

    def _execute(self, body: dict, generation: int) -> dict:
        request_id = body["request_id"]
        signature = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
        with self._lock:
            self._check_execution_generation(body, generation)
            if self._teaching or self._handoff_pending is not None:
                raise RLTControlSuperseded("ARX model execution is suspended for human control")
            if request_id in self._executions:
                previous, receipt = self._executions[request_id]
                if previous != signature or receipt is None:
                    raise RLTControlSuperseded("Repeated ARX action has changed or its receipt has expired")
                return receipt
            if not self._active or self._end_pending:
                raise RLTControlSuperseded("ARX episode is stopping")
            if len(self._executions) >= 4096:
                raise RuntimeError("ARX episode exceeded the executor request limit")
            actions = self._action_chunk(body)
            stride, offset = body.get("replay_stride", 1), body.get("step_offset", 0)
            if type(stride) is not int or not 1 <= stride <= self._chunk_size or type(offset) is not int or offset < 0:
                raise ValueError("Invalid ARX stride observation grid")
            commit_id = body.get("commit_id")
            if commit_id is not None:
                if (
                    self._prefix is None or commit_id != self._prefix[0]
                    or not np.array_equal(actions, self._prefix[1][: len(actions)])
                ):
                    raise RLTControlSuperseded("ARX execution differs from the committed RTC prefix")
            self._prefix = None
            self._executions[request_id] = signature, None
            control, epoch = self._control, self._epoch
            trajectory = f"{self._executor_id}:{self._episode}:{generation}"
            if self._segment_result is not None:
                # The insertion barrier retired the previous native trajectory.
                trajectory += ":post-insertion"
        targets, receipts, stride_observations = [], [], []
        for target in actions:
            with self._lock:
                if self._end_pending or self._handoff_pending or self._generation != generation or time.monotonic() >= self._expiry:
                    break
            published = {}

            def publish(target=target, published=published):
                kwargs = {"committed": True} if commit_id is not None else {}
                published.update(self.backend.execute_rlt_step(target, trajectory_id=trajectory, **kwargs))

            try:
                control.publish(epoch, "policy", publish)
            except ControlCancelled:
                break
            if published["executed_steps"] != 1:
                raise RuntimeError("ARX worker did not confirm the committed step")
            if commit_id is not None and not np.array_equal(np.asarray(published["last_joint_target"], np.float32), target):
                raise RuntimeError("ARX worker executed different targets from the RTC prefix")
            targets.append(published["last_joint_target"])
            receipts.append(published)
            step = len(targets)
            if stride > 1 and step < len(actions) and (offset + step) % stride in {0, self._chunk_size % stride}:
                stride_observations.append({"step": step, "observation": self._observe(generation)})
        observation = self._observe(generation)
        with self._lock:
            authority = self._authority(body["owner"], generation)
            stable = (
                generation == self._generation and time.monotonic() < self._expiry
                and not self._teaching and self._handoff_pending is None
            )
            receipt = {
                "actions": targets,
                "robot_targets": targets,
                "receipts": receipts,
                "valid_count": len(targets),
                "truncated": len(targets) < len(actions),
                "control_generation": generation,
                "result_id": request_id,
                "execution_authority": authority,
                "observation": observation,
                "q_eligible": stable and bool(targets),
            }
            if stride_observations:
                receipt["stride_observations"] = [item for item in stride_observations if item["step"] < len(targets)]
            if receipt["q_eligible"]:
                self._last_result = {
                    "result_id": request_id,
                    "authority": authority,
                    "completed_at": receipts[-1]["completed_at"],
                }
            self._executions[request_id] = signature, receipt
            cached = [key for key, (_, value) in self._executions.items() if value is not None]
            if len(cached) > 8:
                oldest = cached[0]
                self._executions[oldest] = self._executions[oldest][0], None
        return receipt

    def _validate_end(self, body: dict, *, segment: bool = False) -> dict:
        event = body.get("event")
        if (
            not isinstance(event, dict)
            or event.get("schema") != "rlt_end_event_v1"
            or event.get("episode_id") != self._episode
            or not isinstance(event.get("event_id"), str)
            or not event["event_id"]
        ):
            raise ValueError("ARX ending event does not match the active episode")
        cached = self._segment_result if segment else self._end_result
        if cached is not None and event != cached["event"]:
            raise RLTControlSuperseded("ARX episode already has an ending event")
        return event

    def _end(self, body: dict, generation: int, submitted_at: float, *, segment: bool = False) -> dict:
        with self._lock:
            if generation != self._generation:
                raise RLTControlSuperseded("ARX end predates a control transition")
            event = self._validate_end(body, segment=segment)
            cached = self._segment_result if segment else self._end_result
            if cached is not None:
                return cached
            if self._control is None or not self._active:
                raise ValueError("No active ARX episode to end")
            if segment and (self._end_pending or self._teaching or self._handoff_pending is not None):
                raise RLTControlSuperseded("ARX insertion ending requires a stable model-control boundary")
            if not segment:
                stop_epoch = self._control.begin("end", reason="stage2_end")
                self._active = False
                self._control.confirm(stop_epoch, "end")
            self._prefix = None
        self.backend.quiesce_rlt()
        if not segment and self._teaching:
            # A stopped teaching interval has no paired handback result for replay.
            self.backend.set_rlt_teaching(False)
            with self._lock:
                self._teaching = False
        observed = self._observe(generation)
        authority = self._authority(body["owner"], generation)
        last = self._last_result or {}
        handback = self._last_handback if not last else None
        completed = handback["completed_at"] if handback else last.get("completed_at", 0.0)
        stamps = [observed["sensor_timestamps"].get(key) for key in _SENSOR_KEYS]
        minimum = max(completed, submitted_at, observed["requested_at"])
        fresh = all(isinstance(value, (int, float)) and minimum < value <= observed["captured_at"] for value in stamps)
        fresh = fresh and max(stamps) - min(stamps) <= 0.05 and observed["captured_at"] - min(stamps) <= 0.2
        with self._lock:
            if segment and (generation != self._generation or self._end_pending or self._handoff_pending is not None):
                raise RLTControlSuperseded("ARX insertion ending was superseded by a control transition")
            paired = fresh and generation == self._generation and (
                handback.get("execution_authority") == authority if handback else last.get("authority") == authority
            )
            result = {
                "schema": "rlt_end_result_v1",
                "event": event,
                "status": "observed" if paired else "missing",
                "owner": ("human" if handback else "model") if paired else "unknown",
                "result_id": last.get("result_id") if paired else None,
                "execution_authority": authority,
                "observation": observed,
                "terminal_evidence": {
                    "requested_at": observed["requested_at"],
                    "captured_at": observed["captured_at"],
                    "sensor_received_at": stamps,
                    **({"handback_completed_at": completed} if handback else {
                        "last_execution_completed_at": last.get("completed_at"),
                    }),
                    "end_requested_at": submitted_at,
                    "age_limit_s": 0.2,
                    "skew_limit_s": 0.05,
                },
                **({"handback": handback} if paired and handback else {}),
            }
            if segment:
                self._segment_result = result
            else:
                self._end_result = result
            return result

    def rpc_router(self):
        from fastapi import APIRouter, Body, Header, HTTPException
        from fastapi.responses import JSONResponse

        router = APIRouter(prefix="/rlt", include_in_schema=False)

        def authenticate(authorization: str):
            if not hmac.compare_digest(authorization.encode(), f"Bearer {self._token}".encode()):
                raise HTTPException(status_code=401, detail="Executor authentication required")

        @router.get("/health")
        def health(authorization: str = Header(default="")):
            authenticate(authorization)
            return self.health()

        @router.post("/{operation}")
        def request(operation: str, body: dict = Body(...), authorization: str = Header(default="")):
            authenticate(authorization)
            try:
                return self.submit(operation, body)
            except (ValueError, RuntimeError, OSError) as exc:
                return JSONResponse(
                    status_code=409, content={"error": str(exc), "code": getattr(exc, "code", "request_rejected")}
                )

        return router
