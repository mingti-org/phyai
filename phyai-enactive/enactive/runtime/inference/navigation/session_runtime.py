"""Identity-scoped runtime ownership for the canonical navigation policy."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from threading import Event
from typing import Any


IdentityKey = tuple[str, str, str]
Mutation = Callable[
    ["PolicySessionRuntime", Mapping[str, Any]],
    Awaitable[dict[str, Any]] | dict[str, Any],
]
FailureFactory = Callable[[str, str], dict[str, Any]]
RuntimeFactory = Callable[[IdentityKey], "PolicySessionRuntime"]
NonfatalExceptionPredicate = Callable[[Exception], bool]
Finalizer = Callable[
    ["PolicySessionRuntime", Mapping[str, Any]],
    Awaitable[dict[str, Any]] | dict[str, Any],
]


class SessionRuntimeError(ValueError):
    """Raised when a canonical session lifecycle contract is violated."""


@dataclass
class PolicySessionRuntime:
    """All mutable policy state owned by exactly one canonical episode."""

    identity: IdentityKey
    episode_state: Any = field(default_factory=dict)
    collector: Any = None
    high_policy_state: Any = None
    policy_state: Any = None
    reference_cache: dict[str, Any] = field(default_factory=dict)
    artifact_context: dict[str, Any] = field(default_factory=dict)
    recorder_sequence: int = 0
    poisoned: bool = False
    poison_response: dict[str, Any] | None = None
    request_cache: dict[str, tuple[str, dict[str, Any]]] = field(
        default_factory=dict
    )
    next_request_sequence: int = 0
    closed: bool = False
    high_policy_cancel_event: Event = field(default_factory=Event, init=False, repr=False, compare=False)

    def validate_cached_replay(self, payload: Mapping[str, Any], response: Mapping[str, Any]) -> None:
        """Check policy-specific expiry before replaying a committed request."""

    async def reinitialize(self) -> None:
        self.policy_state = None
        for value in (
            self.collector,
            self.high_policy_state,
            self.episode_state,
        ):
            callback = getattr(value, "reset_episode", None) or getattr(
                value, "reset", None
            )
            if callable(callback):
                result = callback()
                if inspect.isawaitable(result):
                    await result
        self.reference_cache.clear()
        self.artifact_context.clear()
        self.recorder_sequence = 0
        self.poisoned = False
        self.poison_response = None
        self.request_cache.clear()
        self.next_request_sequence = 0

    async def close(self, *, aborted: bool) -> None:
        if self.closed:
            return
        self.policy_state = None
        failures: list[Exception] = []
        for value in (
            self.collector,
            self.artifact_context,
            self.high_policy_state,
        ):
            callback = getattr(value, "abort", None) if aborted else None
            callback = callback or getattr(value, "flush", None)
            callback = callback or getattr(value, "close", None)
            if callable(callback):
                try:
                    result = callback()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    failures.append(exc)
        self.closed = True
        if failures:
            details = "; ".join(f"{type(exc).__name__}: {exc}" for exc in failures)
            raise RuntimeError(f"session resource close failed: {details}")


@dataclass
class _Entry:
    runtime: PolicySessionRuntime | None = None
    state: str = "active"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    end_event_id: str | None = None
    end_result: dict[str, Any] | None = None
    close_owner: str | None = None
    end_task: asyncio.Task[dict[str, Any]] | None = None


class SessionRuntimeRegistry:
    """Own canonical session capacity, ordering, idempotency, and shutdown."""

    def __init__(
        self,
        runtime_factory: RuntimeFactory,
        *,
        session_capacity: int,
        failure_factory: FailureFactory,
        inference_concurrency: int = 1,
        nonfatal_exception: NonfatalExceptionPredicate | None = None,
    ) -> None:
        self._require_positive_int(session_capacity, "session_capacity")
        self._require_positive_int(inference_concurrency, "inference_concurrency")
        self._runtime_factory = runtime_factory
        self._capacity = session_capacity
        self._failure_factory = failure_factory
        self._nonfatal_exception = nonfatal_exception
        self._lock = asyncio.Lock()
        self._entries: dict[IdentityKey, _Entry] = {}
        self._tombstones: dict[IdentityKey, tuple[str, dict[str, Any]]] = {}
        self._admitting = True
        self._inference_semaphore = asyncio.Semaphore(inference_concurrency)
        self._poisoned_count = 0
        self._orphan_reconciled = 0
        self._end_failures = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    async def metrics(self) -> dict[str, int]:
        async with self._lock:
            return {
                "active_sessions": sum(
                    entry.state == "active" for entry in self._entries.values()
                ),
                "closing_sessions": sum(
                    entry.state == "closing" for entry in self._entries.values()
                ),
                "session_capacity": self._capacity,
                "poisoned": self._poisoned_count,
                "orphan_reconciled": self._orphan_reconciled,
                "end_failures": self._end_failures,
            }

    async def handle(
        self,
        *,
        identity: IdentityKey,
        request_id: str,
        request_sequence: int,
        reset: bool,
        payload_hash: str,
        payload: Mapping[str, Any],
        mutate: Mutation,
    ) -> dict[str, Any]:
        self._validate_request(
            identity,
            request_id,
            request_sequence,
            payload_hash,
        )
        async with self._lock:
            if not self._admitting:
                raise SessionRuntimeError("session registry is closing")
            entry = self._entries.get(identity)
            if entry is None:
                if identity in self._tombstones:
                    raise SessionRuntimeError("episode identity has ended")
                if not reset or request_sequence != 0:
                    raise SessionRuntimeError(
                        "new identity requires reset=true and request_sequence=0"
                    )
                active = sum(
                    item.state in {"active", "closing"}
                    for item in self._entries.values()
                )
                if active >= self._capacity:
                    raise SessionRuntimeError("session capacity is full")
                entry = _Entry()
                self._entries[identity] = entry

        async with entry.lock:
            async with self._lock:
                if (
                    self._entries.get(identity) is not entry
                    or entry.state != "active"
                ):
                    raise SessionRuntimeError(
                        "episode identity is closing or ended"
                    )
            runtime = await self._runtime_for_entry(identity, entry)
            cached = runtime.request_cache.get(request_id)
            if cached is not None:
                cached_hash, response = cached
                if cached_hash != payload_hash:
                    raise SessionRuntimeError(
                        "request_id was reused with a different payload"
                    )
                if (
                    reset
                    and runtime.next_request_sequence != request_sequence + 1
                ):
                    raise SessionRuntimeError(
                        "reset request_id belongs to an earlier session generation"
                    )
                runtime.validate_cached_replay(payload, response)
                return dict(response)
            if runtime.poisoned:
                assert runtime.poison_response is not None
                return dict(runtime.poison_response)
            if reset:
                if request_sequence != 0:
                    raise SessionRuntimeError(
                        "reset request requires request_sequence=0"
                    )
            elif request_sequence != runtime.next_request_sequence:
                raise SessionRuntimeError(
                    "stale or out-of-order request: "
                    f"expected {runtime.next_request_sequence}, "
                    f"got {request_sequence}"
                )
            mutation_started = False
            try:
                if reset and runtime.next_request_sequence != 0:
                    mutation_started = True
                    await runtime.reinitialize()
                async with self._inference_semaphore:
                    mutation_started = True
                    response = mutate(runtime, payload)
                    if inspect.isawaitable(response):
                        response = await response
                if not isinstance(response, dict):
                    raise TypeError("policy mutation must return an object")
                runtime.request_cache[request_id] = (
                    payload_hash,
                    dict(response),
                )
                runtime.next_request_sequence = request_sequence + 1
                runtime.recorder_sequence += 1
                return dict(response)
            except asyncio.CancelledError as exc:
                if mutation_started:
                    await self._poison_runtime(
                        runtime,
                        request_id=request_id,
                        payload_hash=payload_hash,
                        category="inference_cancelled",
                        message=str(exc) or "inference request was cancelled",
                    )
                raise
            except Exception as exc:
                if self._nonfatal_exception is not None and self._nonfatal_exception(
                    exc
                ):
                    raise
                return await self._poison_runtime(
                    runtime,
                    request_id=request_id,
                    payload_hash=payload_hash,
                    category="inference",
                    message=f"{type(exc).__name__}: {exc}",
                )

    async def _poison_runtime(
        self,
        runtime: PolicySessionRuntime,
        *,
        request_id: str,
        payload_hash: str,
        category: str,
        message: str,
    ) -> dict[str, Any]:
        response = self._failure_factory(category, message)
        if not isinstance(response, dict):
            raise TypeError("failure_factory must return an object")
        runtime.policy_state = None
        runtime.poisoned = True
        runtime.poison_response = dict(response)
        runtime.request_cache[request_id] = (payload_hash, dict(response))
        async with self._lock:
            self._poisoned_count += 1
        return dict(response)

    async def end(
        self,
        *,
        identity: IdentityKey,
        event_id: str,
        payload: Mapping[str, Any],
        finalize: Finalizer | None = None,
    ) -> dict[str, Any]:
        self._validate_identity(identity)
        if not isinstance(event_id, str) or not event_id.strip():
            raise SessionRuntimeError("event_id must be non-empty")

        async with self._lock:
            tombstone = self._tombstones.get(identity)
            if tombstone is not None:
                prior_id, result = tombstone
                if prior_id != event_id:
                    raise SessionRuntimeError(
                        "ended identity received a different event_id"
                    )
                return dict(result)
            entry = self._entries.get(identity)
            if entry is None:
                raise SessionRuntimeError("unknown episode identity")
            if entry.state == "closing":
                if entry.end_event_id != event_id:
                    raise SessionRuntimeError(
                        "closing identity received a different event_id"
                    )
                end_task = entry.end_task
                if end_task is None:
                    raise SessionRuntimeError("session registry is closing")
            else:
                entry.state = "closing"
                entry.end_event_id = event_id
                entry.close_owner = "episode_end"
                if entry.runtime is not None:
                    entry.runtime.high_policy_cancel_event.set()
                end_task = asyncio.create_task(
                    self._finish_end(
                        identity=identity,
                        entry=entry,
                        event_id=event_id,
                        payload=payload,
                        finalize=finalize,
                    )
                )
                entry.end_task = end_task

        # The registry owns the finalizer task. A disconnected HTTP caller may
        # cancel its await without abandoning the session in "closing" state.
        return dict(await asyncio.shield(end_task))

    async def _finish_end(
        self,
        *,
        identity: IdentityKey,
        entry: _Entry,
        event_id: str,
        payload: Mapping[str, Any],
        finalize: Finalizer | None,
    ) -> dict[str, Any]:
        async with entry.lock:
            result = {"ok": True, "event_id": event_id}
            failures: list[Exception] = []
            try:
                try:
                    if entry.runtime is not None:
                        if finalize is not None:
                            try:
                                finalized = finalize(entry.runtime, payload)
                                if inspect.isawaitable(finalized):
                                    finalized = await finalized
                                if not isinstance(finalized, dict):
                                    raise TypeError(
                                        "session finalizer must return an object"
                                    )
                                finalized_event_id = finalized.get("event_id")
                                if (
                                    finalized_event_id is not None
                                    and finalized_event_id != event_id
                                ):
                                    raise SessionRuntimeError(
                                        "session finalizer returned a different event_id"
                                    )
                                result = dict(finalized)
                                result["event_id"] = event_id
                            except Exception as exc:
                                failures.append(exc)
                        try:
                            await entry.runtime.close(aborted=False)
                        except Exception as exc:
                            failures.append(exc)
                    if failures:
                        details = "; ".join(f"{type(exc).__name__}: {exc}" for exc in failures)
                        result = {
                            "ok": False,
                            "event_id": event_id,
                            "error": details,
                        }
                except Exception as exc:
                    result = {
                        "ok": False,
                        "event_id": event_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures.append(exc)
                if failures:
                    async with self._lock:
                        self._end_failures += 1
                return result
            finally:
                async with self._lock:
                    entry.state = "ended"
                    entry.end_result = dict(result)
                    self._entries.pop(identity, None)
                    self._tombstones[identity] = (event_id, dict(result))
                    entry.ended.set()

    async def close(self) -> None:
        abort_entries: list[tuple[IdentityKey, _Entry]] = []
        wait_entries: list[_Entry] = []
        async with self._lock:
            if not self._admitting and not self._entries:
                return
            self._admitting = False
            entries = list(self._entries.items())
            for identity, entry in entries:
                if entry.state == "active":
                    entry.state = "closing"
                    entry.close_owner = "shutdown"
                    entry.end_event_id = self._shutdown_event_id(identity)
                    if entry.runtime is not None:
                        entry.runtime.high_policy_cancel_event.set()
                    abort_entries.append((identity, entry))
                else:
                    wait_entries.append(entry)

        failures: list[Exception] = []
        for identity, entry in abort_entries:
            async with entry.lock:
                close_error: Exception | None = None
                try:
                    if entry.runtime is not None:
                        await entry.runtime.close(aborted=True)
                except Exception as exc:
                    close_error = exc
                    failures.append(exc)
                finally:
                    async with self._lock:
                        if self._entries.get(identity) is entry:
                            self._entries.pop(identity, None)
                            event_id = entry.end_event_id or self._shutdown_event_id(identity)
                            result = {
                                "ok": close_error is None,
                                "event_id": event_id,
                                "aborted": True,
                            }
                            if close_error is not None:
                                result["error"] = str(close_error)
                            entry.state = "ended"
                            entry.end_event_id = event_id
                            entry.end_result = result
                            self._tombstones[identity] = (event_id, result)
                            self._orphan_reconciled += 1
                            entry.ended.set()

        # An explicit episode_end already owns its finalizer. Wait only after
        # every orphaned active session has been reconciled, so one slow
        # finalizer cannot prevent the other slots from closing.
        for entry in wait_entries:
            await entry.ended.wait()
        if failures:
            details = "; ".join(f"{type(exc).__name__}: {exc}" for exc in failures)
            raise RuntimeError(f"session registry close failed: {details}")

    async def _runtime_for_entry(
        self,
        identity: IdentityKey,
        entry: _Entry,
    ) -> PolicySessionRuntime:
        if entry.runtime is not None:
            return entry.runtime
        try:
            runtime = self._runtime_factory(identity)
            if runtime.identity != identity:
                raise SessionRuntimeError(
                    "runtime factory returned the wrong identity"
                )
        except Exception:
            async with self._lock:
                if self._entries.get(identity) is entry:
                    self._entries.pop(identity, None)
                entry.state = "ended"
                entry.ended.set()
            raise
        entry.runtime = runtime
        return runtime

    @staticmethod
    def _shutdown_event_id(identity: IdentityKey) -> str:
        encoded = json.dumps(identity, separators=(",", ":")).encode("utf-8")
        return f"shutdown-{hashlib.sha256(encoded).hexdigest()}"

    @classmethod
    def _validate_request(
        cls,
        identity: IdentityKey,
        request_id: str,
        request_sequence: int,
        payload_hash: str,
    ) -> None:
        cls._validate_identity(identity)
        if not isinstance(request_id, str) or not request_id.strip():
            raise SessionRuntimeError("request_id must be non-empty")
        if (
            isinstance(request_sequence, bool)
            or not isinstance(request_sequence, int)
            or request_sequence < 0
        ):
            raise SessionRuntimeError(
                "request_sequence must be a non-negative integer"
            )
        if (
            not isinstance(payload_hash, str)
            or len(payload_hash) != 64
            or any(char not in "0123456789abcdef" for char in payload_hash)
        ):
            raise SessionRuntimeError(
                "payload_hash must be a lowercase SHA-256 digest"
            )

    @staticmethod
    def _validate_identity(identity: IdentityKey) -> None:
        if len(identity) != 3 or not all(
            isinstance(item, str) and item.strip() for item in identity
        ):
            raise SessionRuntimeError("episode identity must be complete")

    @staticmethod
    def _require_positive_int(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


__all__ = [
    "IdentityKey",
    "PolicySessionRuntime",
    "SessionRuntimeError",
    "SessionRuntimeRegistry",
]
