"""Shared policy HTTP transport, request sequencing and episode-session release."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import json_numpy
import numpy as np
import requests

from enactive.core.common.policy_protocol import validate_episode_end
from enactive.core.common.profiling import PROFILE_HEADER, PROFILE_ID_HEADER, PROFILE_VERSION, enabled
from enactive.core.common.action_chunking import (
    normalize_action_chunking_mode, normalize_rtc_strategy, resolve_action_chunking_mode,
    resolve_rtc_latency_delay, resolve_rtc_strategy, resolve_rtc_overlap_window,
    rtc_strategy_max_prefix_steps,
)

_MAX_REPLAN_ROUNDS = 4
_MAX_REPLAN_ACK_POST_ATTEMPTS = 3
_MAX_EPISODE_END_POST_ATTEMPTS = 3



def episode_end_event_id(identity: Mapping[str, str], *, prefix: str = "deploy-episode-end") -> str:
    values = [identity[key] for key in ("assignment_id", "env_id", "episode_id")]
    digest = hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest}"


class PolicyServerProtocolError(RuntimeError):
    """The policy server replied, but not with a valid deployment response."""


@dataclass(frozen=True)
class _PendingReplanAck:
    original_request_id: str
    rounds: int
    control_event: dict[str, Any]
    body: str


def _http_timeout(timeout_s: float) -> float | tuple[float, None]:
    return (10.0, None) if float(timeout_s) <= 0 else float(timeout_s)


def _retryable_policy_post(exc: requests.RequestException) -> bool:
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    return status_code is None or int(status_code) >= 500


def _replan_ack(result: dict[str, Any]) -> dict[str, Any]:
    event = result.get("control_event")
    if not isinstance(event, dict) or event.get("type") != "high_policy_replan":
        raise ValueError("replan_required response must include control_event.type='high_policy_replan'")
    token = str(event.get("token") or "").strip()
    if not token:
        raise ValueError("replan_required control_event must include a non-empty token")
    return {
        "type": "high_policy_replan_ack",
        "token": token,
    }


def _replan_observation(
    original: dict[str, Any], control_event: dict[str, Any], rounds: int
) -> dict[str, Any]:
    return {
        **original,
        "control_event": control_event,
        "request_id": f"{original['request_id']}:replan-{rounds}",
    }


def _is_duration(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < float("inf")


def _record_server_timing(record: dict[str, Any], response: requests.Response) -> None:
    header = response.headers.get(PROFILE_HEADER)
    if header is None:
        return
    try:
        server = json.loads(header)
        if not isinstance(server, dict) or server.get("request_id") != record["request_id"]:
            return
        metrics = {
            key: float(server[key])
            for key in ("server_to_headers_ms", "server_body_receive_ms", "handler_ms", "response_encode_dispatch_ms")
            if _is_duration(server.get(key))
        }
    except (ValueError, OverflowError):
        return
    received = server.get("request_bytes_received")
    if type(received) is int and received >= 0:
        metrics["request_bytes_received"] = received
    record["server"] = {"request_id": server["request_id"], **metrics}
    server_ms = metrics.get("server_to_headers_ms")
    receive_ms = metrics.get("server_body_receive_ms")
    if server_ms is not None:
        record["non_server_residual_ms"] = record["http_wall_ms"] - server_ms
        if receive_ms is not None:
            record["server_processing_ms"] = server_ms - receive_ms
            record["transport_and_client_residual_ms"] = record["http_wall_ms"] - record["server_processing_ms"]


def _post_act(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    body: str | None = None,
    profile_attempts: list[dict[str, Any]] | None = None,
    serialize_ms: float = 0.0,
) -> requests.Response:
    observation = payload.get("observation")
    control_event = observation.get("control_event") if isinstance(observation, dict) else None
    is_replan_ack = bool(isinstance(control_event, dict) and control_event.get("type") == "high_policy_replan_ack")
    attempts = _MAX_REPLAN_ACK_POST_ATTEMPTS if is_replan_ack else 1
    if body is None:
        started = time.perf_counter() if profile_attempts is not None else 0.0
        body = json_numpy.dumps(payload)
        if profile_attempts is not None:
            serialize_ms = (time.perf_counter() - started) * 1000.0
    request_bytes = len(body.encode("utf-8")) if profile_attempts is not None else 0
    for attempt in range(attempts):
        headers = {"Content-Type": "application/json"}
        record = None
        if profile_attempts is not None:
            attempt_id = uuid.uuid4().hex
            headers[PROFILE_ID_HEADER] = attempt_id
            record = {
                "request_id": attempt_id, "attempt": attempt + 1, "request_bytes": request_bytes,
                "serialize_ms": serialize_ms if attempt == 0 else 0.0,
            }
            if isinstance(observation, dict):
                for key in ("request_id", "request_sequence", "client_session_id", "assignment_id",
                            "env_id", "episode_id", "step_id"):
                    value = observation.get(key)
                    if type(value) in (str, int):
                        record["logical_request_id" if key == "request_id" else key] = value
            profile_attempts.append(record)
            http_started = time.perf_counter()
        try:
            response = requests.post(
                url,
                data=body,
                headers=headers,
                timeout=_http_timeout(timeout),
            )
            if record is not None:
                record.update(http_wall_ms=(time.perf_counter() - http_started) * 1000.0,
                              response_bytes=len(response.content), status_code=response.status_code)
                _record_server_timing(record, response)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if record is not None:
                if "http_wall_ms" not in record:
                    record["http_wall_ms"] = (time.perf_counter() - http_started) * 1000.0
                record["error_type"] = type(exc).__name__
            if not is_replan_ack or not _retryable_policy_post(exc) or attempt + 1 >= attempts:
                response = getattr(exc, "response", None)
                detail = str(getattr(response, "text", "") or "").strip()
                if detail:
                    if len(detail) > 1000:
                        detail = detail[:1000] + "... [truncated]"
                    raise requests.HTTPError(
                        f"{exc}; server response: {detail}",
                        response=response,
                        request=getattr(exc, "request", None),
                    ) from exc
                raise
    raise RuntimeError("unreachable replan ACK retry state")


def policy_response_is_stop(result: dict[str, Any]) -> bool:
    """Read the explicit model STOP verdict shared by every action transport."""
    if "stop" not in result:
        raise PolicyServerProtocolError("policy response is missing the explicit boolean stop verdict")
    verdict = result["stop"]
    if not isinstance(verdict, (bool, np.bool_)):
        raise PolicyServerProtocolError(f"policy response stop must be boolean, got {type(verdict).__name__}")
    return bool(verdict)


def _validate_policy_result(result: dict[str, Any]) -> None:
    raw_actions = result.get("actions")
    actions = list(raw_actions) if raw_actions is not None else []
    if policy_response_is_stop(result):
        return
    motion_fields = (
        "continuous_action",
        "trajectory",
        "oracle_goal_gps",
    )
    if actions or any(result.get(key) is not None for key in motion_fields):
        return
    control_event = result.get("control_event")
    if isinstance(control_event, dict) and control_event.get("type") == "manipulation_primitive":
        return
    raise PolicyServerProtocolError("non-stop policy response does not contain an executable action")


class EnactiveServerClient:
    """HTTP client for the embodiment-agnostic Enactive ``/act`` server."""

    def __init__(
        self,
        url: str,
        debug_output_path: str | None = None,
        timeout: float = 300.0,
        action_chunking: str = "sync",
        rtc_strategy: str = "auto",
        rtc_max_prefix_steps: int | None = None,
        navigation_task: str | None = None,
    ):
        self.url = url
        self.navigation_task = navigation_task
        self.debug_output_path = debug_output_path
        self.timeout = timeout
        self._runtime_status: dict[str, Any] = {}
        self._client_session_id = uuid.uuid4().hex
        self._context_lock = threading.Lock()
        self._context_revision = 0
        self._intervention_context = None
        self._context_ready = False
        self._ending = False
        self._local_assignment_id = uuid.uuid4().hex
        self._active_identity: tuple[str, str, str] | None = None
        self._active_observation: dict[str, Any] | None = None
        self._active_attempt_undelivered = False
        self._sequence_identity: tuple[str, str, str] | None = None
        self._next_request_sequence = 0
        self._request_sequences: dict[str, int] = {}
        self._pending_replan_ack: _PendingReplanAck | None = None
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None
        self._action_chunking = normalize_action_chunking_mode(action_chunking)
        self._rtc_strategy = normalize_rtc_strategy(rtc_strategy)
        if rtc_max_prefix_steps is not None and int(rtc_max_prefix_steps) <= 0:
            raise ValueError("rtc_max_prefix_steps must be a positive integer")
        self._rtc_max_prefix_steps = (
            int(rtc_max_prefix_steps) if rtc_max_prefix_steps is not None else None
        )
        self._backend_temporal_action_chunks: bool | None = None
        self._pending_rtc_overlap: tuple[dict[str, Any], int, int] | None = None

    def set_progress_callback(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        self._progress_callback = callback

    def _poll_runtime_progress(self, stop: threading.Event) -> None:
        callback = self._progress_callback
        if callback is None:
            return
        status_url = self.url.rsplit("/act", 1)[0] + "/"
        last_signature = ""
        while not stop.is_set():
            try:
                response = requests.get(status_url, timeout=2.0)
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    self._runtime_status = dict(payload)
                    progress = {
                        "high_policy_event_episode_id": payload.get("high_policy_event_episode_id", ""),
                        "high_policy_events": payload.get("high_policy_events", []),
                        "high_policy_live_output_active": payload.get("high_policy_live_output_active", False),
                        "high_policy_live_output": payload.get("high_policy_live_output", ""),
                        "high_policy_live_output_round": payload.get("high_policy_live_output_round"),
                    }
                    signature = json.dumps(progress, sort_keys=True, default=str)
                    if signature != last_signature:
                        callback(progress)
                        last_signature = signature
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.35)

    @staticmethod
    def _observation_identity(
        observation: dict[str, Any] | None,
    ) -> tuple[str, str, str] | None:
        if not isinstance(observation, dict):
            return None
        identity = (
            str(observation.get("assignment_id") or "").strip(),
            str(observation.get("env_id") or "").strip(),
            str(observation.get("episode_id") or "").strip(),
        )
        return identity if all(identity) else None

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        profile_attempts = [] if enabled() else None
        progress_stop = threading.Event()
        progress_thread = None
        if self._progress_callback is not None:
            progress_thread = threading.Thread(
                target=self._poll_runtime_progress,
                args=(progress_stop,),
                name="enactive-policy-progress",
                daemon=True,
            )
            progress_thread.start()
        try:
            result = self._act_locked(obs, profile_attempts=profile_attempts)
            if profile_attempts is not None:
                result["_profile"] = {"schema_version": PROFILE_VERSION, "http_attempts": profile_attempts}
            return result
        except Exception as exc:
            if profile_attempts is not None:
                exc._enactive_profile = profile_attempts
            raise
        finally:
            progress_stop.set()
            if progress_thread is not None:
                progress_thread.join(timeout=1.0)
            callback = self._progress_callback
            if callback is not None and self._runtime_status:
                progress = {
                    "high_policy_event_episode_id": self._runtime_status.get("high_policy_event_episode_id", ""),
                    "high_policy_events": self._runtime_status.get("high_policy_events", []),
                    "high_policy_live_output_active": False,
                    "high_policy_live_output": "",
                    "high_policy_live_output_round": None,
                }
                try:
                    callback(progress)
                except Exception:  # noqa: BLE001 - progress cleanup must not mask /act
                    pass

    def _with_local_identity(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Own standalone episode scope; leave scheduler and stateless identities intact."""
        prepared = dict(observation)
        if (prepared.get("request_scope", "episode") == "episode"
                and str(prepared.get("episode_id") or "").strip()
                and not any(key in prepared for key in ("assignment_id", "env_id"))):
            prepared.update(assignment_id=self._local_assignment_id, env_id="local")
        return prepared

    def _act_locked(
        self, obs: dict[str, Any], *, profile_attempts: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        with self._context_lock:
            original_obs = self._with_local_identity(obs)
            active_observation = self._active_observation
            active_identity = self._active_identity or self._observation_identity(active_observation)
            revision = self._context_revision
        identity = self._observation_identity(original_obs)
        if identity is not None and active_identity is not None and identity != active_identity:
            self.end_episode(
                termination_kind="superseded",
                observation=active_observation,
            )
            with self._context_lock:
                original_obs = self._with_local_identity(obs)
                revision = self._context_revision
            identity = self._observation_identity(original_obs)
        if self.navigation_task is not None:
            original_obs["navigation_task"] = self.navigation_task
        action_chunking = self.resolved_action_chunking()
        if self._action_chunking != "sync":
            original_obs["action_chunking"] = action_chunking
        rtc_strategy = self.resolved_rtc_strategy()
        if action_chunking == "rtc" and rtc_strategy is not None:
            original_obs["rtc_strategy"] = rtc_strategy
            if self._rtc_max_prefix_steps is not None:
                original_obs["rtc_max_prefix_steps"] = self._rtc_max_prefix_steps
        original_obs.setdefault("client_session_id", self._client_session_id)
        session_id = original_obs["client_session_id"]
        if not isinstance(session_id, str) or not session_id.strip():
            raise PolicyServerProtocolError("client_session_id must be a non-empty string")
        original_obs["client_session_id"] = session_id.strip()
        original_obs.setdefault(
            "request_id",
            uuid.uuid4().hex if original_obs.get("request_scope") == "stateless" else self._stable_request_id(original_obs),
        )
        with self._context_lock:
            self._check_response_context_locked(original_obs, revision)
            active_observation = self._active_observation
            if (identity is not None and identity == self._observation_identity(active_observation)
                    and original_obs["client_session_id"] != active_observation["client_session_id"]):
                raise PolicyServerProtocolError("client_session_id conflicts with the active episode")
            if identity is not None and identity != self._sequence_identity:
                self._sequence_identity = identity
                self._next_request_sequence = 0
                self._request_sequences = {}
                self._pending_replan_ack = None
            pending_ack = self._pending_replan_ack if identity is not None else None
        request_obs = original_obs
        replan_rounds = 0
        if pending_ack is not None:
            if pending_ack.original_request_id != original_obs["request_id"]:
                raise PolicyServerProtocolError("retry the pending high-policy replan ACK with the same observation")
            replan_rounds = pending_ack.rounds
            request_obs = _replan_observation(original_obs, pending_ack.control_event, replan_rounds)
        while True:
            with self._context_lock:
                self._check_response_context_locked(request_obs, revision)
                request_obs = self._attach_request_sequence(request_obs)
            payload: dict[str, Any] = {"observation": request_obs}
            if self.debug_output_path:
                payload["debug_output_path"] = str(self.debug_output_path)
            body = None
            serialize_ms = 0.0
            if replan_rounds:
                started = time.perf_counter() if profile_attempts is not None else 0.0
                body = json_numpy.dumps(payload, sort_keys=True)
                if profile_attempts is not None:
                    serialize_ms = (time.perf_counter() - started) * 1000.0
            if pending_ack is not None:
                if pending_ack.body != body:
                    raise PolicyServerProtocolError("retry the pending high-policy replan ACK with the same observation")
                pending_ack = None
            initial_attempt = False
            attempted_observation = None
            if identity is not None:
                # A lost response can leave the server owning this attempted session.
                with self._context_lock:
                    self._check_response_context_locked(request_obs, revision)
                    initial_attempt = self._active_identity is None and (
                        self._active_observation is None or self._active_attempt_undelivered
                    )
                    attempted_observation = dict(request_obs)
                    self._active_observation = attempted_observation
                    self._active_attempt_undelivered = False
            try:
                resp = _post_act(self.url, payload, timeout=self.timeout, body=body,
                                 profile_attempts=profile_attempts, serialize_ms=serialize_ms)
            except requests.RequestException as exc:
                if initial_attempt and not replan_rounds and isinstance(exc, requests.ConnectTimeout):
                    with self._context_lock:
                        if self._active_observation is attempted_observation:
                            self._active_attempt_undelivered = True
                if identity is not None and body is not None and _retryable_policy_post(exc):
                    pending_ack = _PendingReplanAck(
                        original_obs["request_id"], replan_rounds, request_obs["control_event"], body
                    )
                    with self._context_lock:
                        if revision == self._context_revision:
                            self._pending_replan_ack = pending_ack
                raise
            attempt_record = profile_attempts[-1] if profile_attempts else None
            started = time.perf_counter() if attempt_record is not None else 0.0
            try:
                result = json_numpy.loads(resp.text)
                if isinstance(result, str):
                    result = json_numpy.loads(result)
            finally:
                if attempt_record is not None:
                    attempt_record["response_decode_ms"] = (time.perf_counter() - started) * 1000.0
            if not isinstance(result, dict):
                raise ValueError(f"unexpected /act response: {type(result)!r}")
            server_profile = result.pop("_profile", None)
            if (attempt_record is not None and isinstance(server_profile, dict)
                    and server_profile.get("request_id") == attempt_record["request_id"]
                    and server_profile.get("schema_version") == PROFILE_VERSION
                    and isinstance(server_profile.get("server_events"), list)):
                events = []
                for event in server_profile["server_events"]:
                    if (not isinstance(event, dict) or not isinstance(event.get("name"), str)
                            or not _is_duration(event.get("elapsed_s"))):
                        continue
                    timing = {"name": event["name"], "elapsed_s": event["elapsed_s"]}
                    if isinstance(event.get("error_type"), str):
                        timing["error_type"] = event["error_type"]
                    events.append(timing)
                attempt_record["server_events"] = events
            if result.get("error"):
                raise RuntimeError(f"policy server rejected observation: {result['error']}")
            if not bool(result.get("replan_required", False)):
                result = dict(result)
                _validate_policy_result(result)
                result["replan_rounds"] = replan_rounds
                pending_rtc_overlap = None
                if action_chunking == "rtc" and result.get("continuous_action") is not None:
                    actions = np.asarray(result["continuous_action"])
                    execute_horizon = int(result.get("chunk_execute_horizon", 0) or 0)
                    try:
                        if actions.ndim != 2:
                            raise ValueError(f"continuous_action shape={actions.shape}")
                        if rtc_strategy is None:
                            raise ValueError("RTC did not resolve a prefix strategy")
                        max_prefix_steps = rtc_strategy_max_prefix_steps(
                            rtc_strategy,
                            self._runtime_status,
                            action_horizon=actions.shape[0],
                            requested_max_prefix_steps=self._rtc_max_prefix_steps,
                        )
                        overlap_start, overlap_count = resolve_rtc_overlap_window(
                            action_horizon=actions.shape[0],
                            execute_horizon=execute_horizon,
                            max_prefix_steps=max_prefix_steps,
                        )
                    except ValueError as exc:
                        raise PolicyServerProtocolError(
                            f"invalid RTC policy response: {exc}"
                        ) from exc
                    pending_rtc_overlap = (
                        dict(result),
                        overlap_start,
                        overlap_count,
                    )
                self._commit_response(request_obs, revision=revision, pending_rtc_overlap=pending_rtc_overlap)
                return result
            self._commit_response(request_obs, revision=revision, pending_rtc_overlap=None)
            if replan_rounds >= _MAX_REPLAN_ROUNDS:
                raise RuntimeError(
                    f"policy server exceeded the maximum of {_MAX_REPLAN_ROUNDS} transparent replan rounds"
                )
            replan_rounds += 1
            request_obs = _replan_observation(original_obs, _replan_ack(result), replan_rounds)

    def _check_response_context_locked(self, observation: dict[str, Any], revision: int) -> None:
        if "control_epoch" in observation and (
            not self._context_ready or self._intervention_context != (
                self._observation_identity(observation), observation["control_epoch"], "reset_for_resume"
            )
        ):
            raise PolicyServerProtocolError("stale intervention response after control changed")
        if revision != self._context_revision or self._ending:
            raise PolicyServerProtocolError("stale policy response after episode or control context changed")

    def _commit_response(self, observation: dict[str, Any], *, revision: int, pending_rtc_overlap) -> None:
        with self._context_lock:
            self._check_response_context_locked(observation, revision)
            self._commit_request_sequence(observation)
            identity = self._observation_identity(observation)
            if identity is not None:
                self._active_identity = identity
                self._pending_replan_ack = None
            self._pending_rtc_overlap = pending_rtc_overlap

    def _attach_request_sequence(
        self,
        observation: dict[str, Any],
    ) -> dict[str, Any]:
        identity = self._observation_identity(observation)
        if identity is None:
            return dict(observation)
        request_id = str(observation.get("request_id") or "").strip()
        if not request_id:
            raise PolicyServerProtocolError(
                "canonical observation requires request_id"
            )
        sequence = self._request_sequences.get(request_id)
        if sequence is None:
            sequence = self._next_request_sequence
            self._request_sequences[request_id] = sequence
        prepared = dict(observation)
        prepared["request_sequence"] = sequence
        prepared["reset"] = sequence == 0
        return prepared

    def _commit_request_sequence(self, observation: dict[str, Any]) -> None:
        sequence = observation.get("request_sequence")
        if sequence == self._next_request_sequence:
            self._next_request_sequence += 1

    def _stable_request_id(self, observation: dict[str, Any]) -> str:
        previous = observation.get("last_primitive_result")
        previous_identity = None
        if isinstance(previous, dict):
            previous_identity = {
                "action": previous.get("action"),
                "sequence": previous.get("sequence"),
                "task_success": previous.get("task_success"),
            }
        identity = {
            "client_session_id": self._client_session_id,
            "assignment_id": observation.get("assignment_id"),
            "env_id": observation.get("env_id"),
            "episode_id": observation.get("episode_id"),
            "step_id": observation.get("step_id"),
            "control_epoch": observation.get("control_epoch"),
            "instruction": observation.get("instruction"),
            "previous_result": previous_identity,
        }
        digest = hashlib.sha256(
            json.dumps(identity, ensure_ascii=True, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return f"deploy-{digest}"

    def policy_context(self, *, episode_id: str, control_epoch: int, operation: str) -> dict[str, Any]:
        """Change the control generation of the existing canonical policy session."""
        if type(control_epoch) is not int or control_epoch < 0 or operation not in {"invalidate", "reset_for_resume"}:
            raise ValueError("invalid policy control epoch or operation")
        with self._context_lock:
            if self._ending:
                raise PolicyServerProtocolError("policy episode is ending")
            owner = self._with_local_identity({"episode_id": episode_id})
            if self._active_observation is not None and self._active_observation.get("episode_id") == episode_id:
                owner = self._active_observation
            identity = self._observation_identity(owner)
            if identity is None:
                raise ValueError("policy context requires an episode identity")
            active_identity = self._active_identity or self._observation_identity(self._active_observation)
            if active_identity is not None and active_identity != identity:
                raise PolicyServerProtocolError("policy context conflicts with the active episode")
            payload = {**dict(zip(("assignment_id", "env_id", "episode_id"), identity)),
                       "client_session_id": owner.get("client_session_id", self._client_session_id),
                       "control_epoch": control_epoch, "operation": operation}
            context = (identity, control_epoch, operation)
            previous = self._intervention_context
            if previous is not None and (previous[0] != identity or control_epoch < previous[1]
                                        or (control_epoch == previous[1] and operation != previous[2])):
                raise PolicyServerProtocolError("stale or conflicting policy context request")
            if previous != context:
                self._context_revision += 1
                self._intervention_context = context
                self._context_ready = False
                self._active_identity = identity
                self._active_observation = dict(payload)
                self._active_attempt_undelivered = False
            revision = self._context_revision
        response = requests.post(self.url.rsplit("/act", 1)[0] + "/policy_context", json=payload,
                                 timeout=min(self.timeout, 15.0) if self.timeout > 0 else 15.0)
        response.raise_for_status()
        result = response.json()
        if result.get("ok") is not True or any(result.get(key) != value for key, value in payload.items()):
            raise PolicyServerProtocolError("policy context acknowledgement mismatch")
        with self._context_lock:
            if revision == self._context_revision and operation == "reset_for_resume" and not self._context_ready:
                self._sequence_identity = identity
                self._next_request_sequence = 0
                self._request_sequences = {}
                self._pending_replan_ack = None
                self.reset_action_overlap()
                self._context_ready = True
        return result

    def reset_action_overlap(self) -> None:
        """Discard pending action overlap when the environment changes."""
        self._pending_rtc_overlap = None

    def end_episode(
        self,
        *,
        termination_kind: str,
        observation: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Release the episode, or return None when there is no session to end."""

        with self._context_lock:
            active_observation = self._active_observation or {}
            active_identity = self._active_identity or self._observation_identity(active_observation)
            if observation is not None and active_identity is not None:
                owner = dict(zip(("assignment_id", "env_id", "episode_id"), active_identity))
                owner["client_session_id"] = active_observation.get("client_session_id", self._client_session_id)
                if any(key in observation and str(observation[key] or "").strip() != value
                       for key, value in owner.items()):
                    raise PolicyServerProtocolError("episode_end identity conflicts with the active session")
                observation = {**active_observation, **owner, **observation}
            explicit_identity = self._observation_identity(observation)
            source = observation if explicit_identity is not None else active_observation
            identity = explicit_identity or active_identity
            if identity is None:
                return None
            if active_identity == identity and self._active_attempt_undelivered:
                self._clear_episode_context_locked(identity)
                return None
            if not self._ending:
                self._context_revision += 1
                self._context_ready = False
                self._ending = active_identity == identity
            revision = self._context_revision
        assignment_id, env_id, episode_id = identity
        payload: dict[str, Any] = {
            "assignment_id": assignment_id,
            "env_id": env_id,
            "episode_id": episode_id,
            "client_session_id": source.get("client_session_id", self._client_session_id),
            "event_id": episode_end_event_id(dict(zip(("assignment_id", "env_id", "episode_id"), identity))),
            "termination_kind": str(termination_kind or "client_end"),
        }
        if isinstance(source, dict):
            if isinstance(source.get("last_primitive_result"), dict):
                payload["last_primitive_result"] = source["last_primitive_result"]
            if (source.get("environment_success_available", True)
                    and isinstance(source.get("task_success"), (bool, np.bool_))):
                payload["task_success"] = bool(source["task_success"])
            trajectory = source.get("client_trajectory_xyyaw_m")
            if trajectory is not None:
                payload["client_trajectory_xyyaw_m"] = trajectory
        endpoint = self.url.rsplit("/act", 1)[0] + "/episode_end"
        body = json_numpy.dumps(payload)
        response = None
        for attempt in range(_MAX_EPISODE_END_POST_ATTEMPTS):
            try:
                response = requests.post(
                    endpoint,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    timeout=_http_timeout(self.timeout),
                )
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                if not _retryable_policy_post(exc) or attempt + 1 >= _MAX_EPISODE_END_POST_ATTEMPTS:
                    raise
        if response is None:
            raise RuntimeError("episode_end produced no response")
        result = validate_episode_end(response.json(), payload["event_id"])
        with self._context_lock:
            if revision == self._context_revision and active_identity == identity:
                self._clear_episode_context_locked(identity)
        return result

    def _clear_episode_context_locked(self, identity: tuple[str, str, str]) -> None:
        self._context_revision += 1
        if identity[:2] == (self._local_assignment_id, "local"):
            self._local_assignment_id = uuid.uuid4().hex
        self._active_identity = None
        self._active_observation = None
        self._active_attempt_undelivered = False
        self._pending_rtc_overlap = None
        self._sequence_identity = None
        self._next_request_sequence = 0
        self._request_sequences = {}
        self._pending_replan_ack = None
        self._intervention_context = None
        self._context_ready = False
        self._ending = False

    def health(self) -> bool:
        return self.health_status()[0]

    def health_status(self) -> tuple[bool, str]:
        """Report HTTP readiness and cache successful runtime metadata."""
        try:
            resp = requests.get(self.url.rsplit("/act", 1)[0] + "/", timeout=5)
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
        status = f"HTTP {resp.status_code}"
        if not 200 <= resp.status_code < 300:
            return False, status
        try:
            payload = resp.json()
        except (TypeError, ValueError):
            payload = {}
        if isinstance(payload, dict):
            self._runtime_status = dict(payload)
        return True, status

    def runtime_status(self) -> dict[str, Any]:
        return dict(self._runtime_status)

    def resolved_action_chunking(self) -> str:
        resolved = resolve_action_chunking_mode(
            self._action_chunking,
            self._runtime_status,
            rtc_strategy=self._rtc_strategy,
        )
        if resolved != "rtc" or self._backend_temporal_action_chunks is not False:
            return resolved
        if self._action_chunking == "auto":
            return "sync"
        raise ValueError(
            "action-chunking=rtc requires a backend that supports temporal action subchunks"
        )

    def configure_action_chunking_backend(self, *, temporal_action_chunks: bool) -> str:
        self._backend_temporal_action_chunks = bool(temporal_action_chunks)
        return self.resolved_action_chunking()

    def resolved_rtc_strategy(self) -> str | None:
        if self.resolved_action_chunking() != "rtc":
            return None
        return resolve_rtc_strategy(
            self._rtc_strategy,
            self._runtime_status,
            action_chunking="rtc",
        )

    def rtc_overlap_slice(self) -> tuple[dict[str, Any], int, int] | None:
        if self.resolved_action_chunking() != "rtc" or self._pending_rtc_overlap is None:
            return None
        result, start, count = self._pending_rtc_overlap
        return dict(result), start, count

    def record_rtc_latency(
        self,
        result: dict[str, Any],
        *,
        measured_ms: float,
        model_hz: float,
    ) -> dict[str, int | float]:
        """Use measured policy latency to resize the next canonical overlap."""

        pending = self._pending_rtc_overlap
        max_prefix_steps = pending[2] if pending is not None else 0
        measured_steps, scheduled_steps = resolve_rtc_latency_delay(
            measured_ms,
            model_hz=model_hz,
            max_prefix_steps=max_prefix_steps,
        )
        if pending is not None:
            previous_result, overlap_start, _ = pending
            self._pending_rtc_overlap = (
                (previous_result, overlap_start, scheduled_steps)
                if scheduled_steps > 0
                else None
            )
        timing = {
            "rtc_inference_ms": float(measured_ms),
            "rtc_model_hz": float(model_hz),
            "rtc_measured_delay_steps": measured_steps,
            "rtc_scheduled_delay_steps": scheduled_steps,
        }
        result.update(timing)
        result["rtc_delay"] = scheduled_steps
        return timing
