from __future__ import annotations

import asyncio
import hashlib
from typing import Any

import numpy as np
import pytest

from enactive.core.common.wire_io import policy_payload_digest
from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.runtime.inference.navigation.session_runtime import (
    PolicySessionRuntime,
    SessionRuntimeError,
    SessionRuntimeRegistry,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_native_metrics_require_json_null_before_transport(value) -> None:
    with pytest.raises(ValueError):
        policy_payload_digest({"metrics": {"distance_to_goal": value}})
    native_unavailable = {"metrics": {"distance_to_goal": None}}
    assert policy_payload_digest(native_unavailable) != policy_payload_digest(
        {"metrics": {"distance_to_goal": str(value)}}
    )


class _Probe:
    def __init__(self) -> None:
        self.reset_count = 0
        self.closed: list[bool] = []

    def reset(self) -> None:
        self.reset_count += 1

    def flush(self) -> None:
        self.closed.append(False)

    def abort(self) -> None:
        self.closed.append(True)


class _FailingProbe(_Probe):
    def flush(self) -> None:
        super().flush()
        raise RuntimeError("flush failed")


class _FailingAbortProbe(_Probe):
    def abort(self) -> None:
        super().abort()
        raise RuntimeError("abort failed")


def _registry(
    *,
    capacity: int = 2,
    inference_concurrency: int = 1,
    nonfatal_exception=None,
):
    created: dict[tuple[str, str, str], PolicySessionRuntime] = {}

    def factory(identity: tuple[str, str, str]) -> PolicySessionRuntime:
        runtime = PolicySessionRuntime(
            identity=identity,
            episode_state={"history": []},
            collector=_Probe(),
            high_policy_state=_Probe(),
        )
        created[identity] = runtime
        return runtime

    registry = SessionRuntimeRegistry(
        factory,
        session_capacity=capacity,
        inference_concurrency=inference_concurrency,
        nonfatal_exception=nonfatal_exception,
        failure_factory=lambda category, message: {
            "runtime_failure": {
                "category": category,
                "message": message,
                "retryable": False,
            }
        },
    )
    return registry, created


def test_session_registry_isolates_state_and_enforces_request_order() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=2)
        a = ("assignment-a", "env-a", "episode-a")
        b = ("assignment-b", "env-b", "episode-b")

        async def mutate(
            runtime: PolicySessionRuntime,
            payload: dict[str, Any],
        ) -> dict[str, Any]:
            runtime.episode_state["history"].append(payload["token"])
            return {"token": payload["token"]}

        first = await registry.handle(
            identity=a,
            request_id="a-0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("a0"),
            payload={"token": "a0"},
            mutate=mutate,
        )
        await registry.handle(
            identity=b,
            request_id="b-0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("b0"),
            payload={"token": "b0"},
            mutate=mutate,
        )
        replay = await registry.handle(
            identity=a,
            request_id="a-0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("a0"),
            payload={"token": "ignored"},
            mutate=mutate,
        )
        assert replay == first
        assert created[a].episode_state["history"] == ["a0"]
        assert created[b].episode_state["history"] == ["b0"]

        with pytest.raises(SessionRuntimeError, match="different payload"):
            await registry.handle(
                identity=a,
                request_id="a-0",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("changed"),
                payload={"token": "changed"},
                mutate=mutate,
            )
        with pytest.raises(SessionRuntimeError, match="out-of-order"):
            await registry.handle(
                identity=a,
                request_id="a-2",
                request_sequence=2,
                reset=False,
                payload_hash=_digest("a2"),
                payload={"token": "a2"},
                mutate=mutate,
            )
        with pytest.raises(SessionRuntimeError, match="capacity"):
            await registry.handle(
                identity=("assignment-c", "env-c", "episode-c"),
                request_id="c-0",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("c0"),
                payload={"token": "c0"},
                mutate=mutate,
            )
        await registry.close()

    asyncio.run(scenario())


def test_session_registry_keeps_interleaved_frame_histories_isolated() -> None:
    async def scenario() -> None:
        created: dict[tuple[str, str, str], PolicySessionRuntime] = {}

        def factory(identity: tuple[str, str, str]) -> PolicySessionRuntime:
            runtime = PolicySessionRuntime(
                identity=identity,
                episode_state=HistoryBuffer(
                    max_len=2,
                    height=2,
                    width=2,
                    understander_memory_size=2,
                ),
            )
            created[identity] = runtime
            return runtime

        registry = SessionRuntimeRegistry(
            factory,
            session_capacity=2,
            failure_factory=lambda category, message: {
                "category": category,
                "message": message,
            },
        )
        a = ("assignment-a", "env-a", "episode-a")
        b = ("assignment-b", "env-b", "episode-b")
        a_next = ("assignment-a-next", "env-a", "episode-a-next")

        async def add_frame(
            runtime: PolicySessionRuntime,
            payload: dict[str, Any],
        ) -> dict[str, Any]:
            frame = np.full((2, 2, 3), payload["color"], dtype=np.uint8)
            runtime.episode_state.update(
                frame,
                np.asarray([payload["sequence"], 0.0, 0.0, 0.0], dtype=np.float32),
                instruction=runtime.identity[2],
            )
            return {"ok": True}

        for identity, request_id, sequence, color in (
            (a, "a-0", 0, [255, 0, 0]),
            (b, "b-0", 0, [0, 0, 255]),
            (a, "a-1", 1, [255, 0, 0]),
            (b, "b-1", 1, [0, 0, 255]),
        ):
            await registry.handle(
                identity=identity,
                request_id=request_id,
                request_sequence=sequence,
                reset=sequence == 0,
                payload_hash=_digest(request_id),
                payload={"sequence": sequence, "color": color},
                mutate=add_frame,
            )

        await registry.end(identity=a, event_id="end-a", payload={})
        await registry.handle(
            identity=a_next,
            request_id="a-next-0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("a-next-0"),
            payload={"sequence": 0, "color": [0, 255, 0]},
            mutate=add_frame,
        )

        for frame in created[a].episode_state.understander_raw_frames:
            np.testing.assert_array_equal(frame, np.full((2, 2, 3), [255, 0, 0]))
        for frame in created[b].episode_state.understander_raw_frames:
            np.testing.assert_array_equal(frame, np.full((2, 2, 3), [0, 0, 255]))
        for frame in created[a_next].episode_state.understander_raw_frames:
            np.testing.assert_array_equal(frame, np.full((2, 2, 3), [0, 255, 0]))
        await registry.close()

    asyncio.run(scenario())


def test_session_registry_poison_is_sticky_and_shutdown_is_idempotent() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")

        async def fail(
            _runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            raise RuntimeError("inference failed")

        failed = await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=fail,
        )
        replay = await registry.handle(
            identity=identity,
            request_id="r1",
            request_sequence=0,
            reset=False,
            payload_hash=_digest("r1"),
            payload={},
            mutate=lambda _runtime, _payload: {"unexpected": True},
        )
        assert replay == failed
        assert (await registry.metrics())["poisoned"] == 1

        await registry.close()
        await registry.close()
        assert created[identity].collector.closed == [True]
        assert (await registry.metrics())["orphan_reconciled"] == 1

    asyncio.run(scenario())


def test_session_registry_end_is_idempotent_and_rejects_identity_reuse() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=lambda _runtime, _payload: {"ok": True},
        )
        first = await registry.end(
            identity=identity,
            event_id="end-1",
            payload={},
        )
        second = await registry.end(
            identity=identity,
            event_id="end-1",
            payload={},
        )
        assert second == first
        assert created[identity].collector.closed == [False]

        with pytest.raises(SessionRuntimeError, match="different event_id"):
            await registry.end(
                identity=identity,
                event_id="end-2",
                payload={},
            )
        with pytest.raises(SessionRuntimeError, match="has ended"):
            await registry.handle(
                identity=identity,
                request_id="reuse",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("reuse"),
                payload={},
                mutate=lambda _runtime, _payload: {"ok": True},
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_first_caller", [False, True])
def test_inflight_episode_end_retry_joins_one_finalizer(cancel_first_caller) -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=2)
        identity = ("assignment-a", "env-a", "episode-a")
        sibling = ("assignment-b", "env-b", "episode-b")
        for index, current in enumerate((identity, sibling)):
            await registry.handle(
                identity=current,
                request_id=f"r{index}",
                request_sequence=0,
                reset=True,
                payload_hash=_digest(f"r{index}"),
                payload={},
                mutate=lambda _runtime, _payload: {"ok": True},
            )
        entered = asyncio.Event()
        release = asyncio.Event()
        finalizer_calls = 0

        async def finalize(_runtime, _payload):
            nonlocal finalizer_calls
            finalizer_calls += 1
            entered.set()
            await release.wait()
            return {"status": "success"}

        caller = asyncio.create_task(registry.end(
            identity=identity, event_id="end-a", payload={}, finalize=finalize,
        ))
        retry = None
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            if cancel_first_caller:
                caller.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await caller
            with pytest.raises(SessionRuntimeError, match="different event_id"):
                await registry.end(identity=identity, event_id="another-end", payload={})

            retry = asyncio.create_task(registry.end(
                identity=identity, event_id="end-a", payload={}, finalize=finalize,
            ))
            await asyncio.sleep(0)
            if retry.done():
                await retry  # Surface an incorrect rejection instead of hiding it in cleanup.
            assert not retry.done()
            assert finalizer_calls == 1
            assert created[identity].collector.closed == []
            await registry.handle(
                identity=sibling, request_id="sibling-next", request_sequence=1,
                reset=False, payload_hash=_digest("sibling-next"), payload={},
                mutate=lambda runtime, _payload: runtime.episode_state.update(alive=True) or {"ok": True},
            )

            release.set()
            result = await asyncio.wait_for(retry, timeout=2)
            assert result == {"status": "success", "event_id": "end-a"}
            if not cancel_first_caller:
                assert await caller == result
            assert finalizer_calls == 1
            assert created[identity].collector.closed == [False]
            assert created[identity].high_policy_state.closed == [False]
            assert created[sibling].episode_state["alive"] is True
            assert created[sibling].collector.closed == []
            assert created[sibling].high_policy_state.closed == []
            metrics = await registry.metrics()
            assert metrics["active_sessions"] == 1
            assert metrics["closing_sessions"] == 0
        finally:
            release.set()
            await asyncio.gather(*[task for task in (caller, retry) if task is not None], return_exceptions=True)
            await registry.close()

    asyncio.run(scenario())


def test_inference_concurrency_is_explicit() -> None:
    async def scenario() -> None:
        registry, _created = _registry(capacity=2, inference_concurrency=2)
        entered = 0
        maximum = 0
        release = asyncio.Event()

        async def mutate(
            _runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal entered, maximum
            entered += 1
            maximum = max(maximum, entered)
            if entered == 2:
                release.set()
            await release.wait()
            entered -= 1
            return {"ok": True}

        await asyncio.gather(
            *(
                registry.handle(
                    identity=("assignment", f"env-{index}", "episode"),
                    request_id=f"r-{index}",
                    request_sequence=0,
                    reset=True,
                    payload_hash=_digest(str(index)),
                    payload={},
                    mutate=mutate,
                )
                for index in range(2)
            )
        )
        assert maximum == 2
        await registry.close()

    asyncio.run(scenario())


def test_nonfatal_mutation_error_does_not_poison_or_advance_session() -> None:
    class ExpectedRequestError(ValueError):
        pass

    async def scenario() -> None:
        registry, _created = _registry(
            capacity=1,
            nonfatal_exception=lambda exc: isinstance(exc, ExpectedRequestError),
        )
        identity = ("assignment", "env", "episode")

        with pytest.raises(ExpectedRequestError, match="bad request"):
            await registry.handle(
                identity=identity,
                request_id="rejected",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("rejected"),
                payload={},
                mutate=lambda _runtime, _payload: (_ for _ in ()).throw(
                    ExpectedRequestError("bad request")
                ),
            )

        accepted = await registry.handle(
            identity=identity,
            request_id="accepted",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("accepted"),
            payload={},
            mutate=lambda _runtime, _payload: {"ok": True},
        )
        assert accepted == {"ok": True}
        assert (await registry.metrics())["poisoned"] == 0
        await registry.close()

    asyncio.run(scenario())


def test_shutdown_waits_for_explicit_episode_end_owner() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=lambda _runtime, _payload: {"ok": True},
        )
        finalizer_entered = asyncio.Event()
        release_finalizer = asyncio.Event()
        finalizer_calls = 0

        async def finalize(
            _runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal finalizer_calls
            finalizer_calls += 1
            finalizer_entered.set()
            await release_finalizer.wait()
            return {"status": "finished"}

        end_task = asyncio.create_task(
            registry.end(
                identity=identity,
                event_id="end-1",
                payload={},
                finalize=finalize,
            )
        )
        await finalizer_entered.wait()
        close_task = asyncio.create_task(registry.close())
        await asyncio.sleep(0)
        assert not close_task.done()

        release_finalizer.set()
        result, _ = await asyncio.gather(end_task, close_task)
        assert result == {"status": "finished", "event_id": "end-1"}
        assert finalizer_calls == 1
        assert created[identity].collector.closed == [False]
        metrics = await registry.metrics()
        assert metrics["orphan_reconciled"] == 0
        assert metrics["active_sessions"] == 0
        assert metrics["closing_sessions"] == 0

    asyncio.run(scenario())


def test_resource_close_attempts_every_owner_before_reporting_failure() -> None:
    async def scenario() -> None:
        collector = _FailingProbe()
        high_policy = _Probe()
        runtime = PolicySessionRuntime(
            identity=("assignment", "env", "episode"),
            collector=collector,
            high_policy_state=high_policy,
        )

        with pytest.raises(RuntimeError, match="flush failed"):
            await runtime.close(aborted=False)

        assert runtime.closed is True
        assert collector.closed == [False]
        assert high_policy.closed == [False]

    asyncio.run(scenario())


def test_cancelled_end_caller_does_not_abandon_registry_finalizer() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=lambda _runtime, _payload: {"ok": True},
        )
        entered = asyncio.Event()
        release = asyncio.Event()

        async def finalize(
            _runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            entered.set()
            await release.wait()
            return {"status": "finished"}

        caller = asyncio.create_task(
            registry.end(
                identity=identity,
                event_id="end-1",
                payload={},
                finalize=finalize,
            )
        )
        await entered.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        close_task = asyncio.create_task(registry.close())
        await asyncio.sleep(0)
        assert not close_task.done()
        release.set()
        await close_task

        assert created[identity].collector.closed == [False]
        metrics = await registry.metrics()
        assert metrics["active_sessions"] == 0
        assert metrics["closing_sessions"] == 0

    asyncio.run(scenario())


def test_shutdown_continues_after_one_session_resource_fails() -> None:
    async def scenario() -> None:
        created: dict[tuple[str, str, str], PolicySessionRuntime] = {}

        def factory(identity: tuple[str, str, str]) -> PolicySessionRuntime:
            collector = (
                _FailingAbortProbe()
                if identity[1] == "env-failing"
                else _Probe()
            )
            runtime = PolicySessionRuntime(identity=identity, collector=collector)
            created[identity] = runtime
            return runtime

        registry = SessionRuntimeRegistry(
            factory,
            session_capacity=2,
            failure_factory=lambda category, message: {
                "category": category,
                "message": message,
            },
        )
        identities = [
            ("assignment", "env-failing", "episode"),
            ("assignment", "env-healthy", "episode"),
        ]
        for index, identity in enumerate(identities):
            await registry.handle(
                identity=identity,
                request_id=f"r{index}",
                request_sequence=0,
                reset=True,
                payload_hash=_digest(f"r{index}"),
                payload={},
                mutate=lambda _runtime, _payload: {"ok": True},
            )

        with pytest.raises(RuntimeError, match="abort failed"):
            await registry.close()

        assert created[identities[0]].collector.closed == [True]
        assert created[identities[1]].collector.closed == [True]
        metrics = await registry.metrics()
        assert metrics["orphan_reconciled"] == 2
        assert metrics["active_sessions"] == 0
        assert metrics["closing_sessions"] == 0

    asyncio.run(scenario())


def test_cancellation_after_mutation_starts_poison_session_without_reexecution() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        entered = asyncio.Event()
        release = asyncio.Event()
        mutation_calls = 0

        async def mutate(
            runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal mutation_calls
            mutation_calls += 1
            runtime.episode_state["history"].append("partially-mutated")
            entered.set()
            await release.wait()
            return {"ok": True}

        caller = asyncio.create_task(
            registry.handle(
                identity=identity,
                request_id="r0",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("r0"),
                payload={},
                mutate=mutate,
            )
        )
        await entered.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        poisoned = await registry.handle(
            identity=identity,
            request_id="r1",
            request_sequence=0,
            reset=False,
            payload_hash=_digest("r1"),
            payload={},
            mutate=lambda _runtime, _payload: {"unexpected": True},
        )
        assert poisoned["runtime_failure"]["category"] == "inference_cancelled"
        assert mutation_calls == 1
        assert created[identity].episode_state["history"] == [
            "partially-mutated"
        ]
        assert (await registry.metrics())["poisoned"] == 1
        await registry.close()

    asyncio.run(scenario())


def test_failed_episode_finalizer_still_closes_runtime_resources() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=lambda _runtime, _payload: {"ok": True},
        )

        def finalize(
            _runtime: PolicySessionRuntime,
            _payload: dict[str, Any],
        ) -> dict[str, Any]:
            raise RuntimeError("artifact finalization failed")

        result = await registry.end(
            identity=identity,
            event_id="end-1",
            payload={},
            finalize=finalize,
        )

        assert result["ok"] is False
        assert "artifact finalization failed" in result["error"]
        assert created[identity].collector.closed == [False]
        assert created[identity].closed is True
        assert (await registry.metrics())["end_failures"] == 1

    asyncio.run(scenario())


def test_reset_requires_a_fresh_request_id_after_session_progress() -> None:
    async def scenario() -> None:
        registry, created = _registry(capacity=1)
        identity = ("assignment", "env", "episode")
        await registry.handle(
            identity=identity,
            request_id="initial-reset",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("initial-reset"),
            payload={},
            mutate=lambda _runtime, _payload: {"step": 0},
        )
        await registry.handle(
            identity=identity,
            request_id="step-1",
            request_sequence=1,
            reset=False,
            payload_hash=_digest("step-1"),
            payload={},
            mutate=lambda _runtime, _payload: {"step": 1},
        )

        with pytest.raises(SessionRuntimeError, match="earlier session generation"):
            await registry.handle(
                identity=identity,
                request_id="initial-reset",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("initial-reset"),
                payload={},
                mutate=lambda _runtime, _payload: {"unexpected": True},
            )

        reset = await registry.handle(
            identity=identity,
            request_id="fresh-reset",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("fresh-reset"),
            payload={},
            mutate=lambda _runtime, _payload: {"reset": True},
        )
        assert reset == {"reset": True}
        assert created[identity].collector.reset_count == 1
        await registry.close()

    asyncio.run(scenario())


def test_cancellation_while_waiting_for_inference_does_not_poison_session():
    async def scenario():
        registry, created = _registry(capacity=2, inference_concurrency=1)
        entered, release = asyncio.Event(), asyncio.Event()
        first_id, second_id = ("a", "e", "first"), ("a", "e", "second")
        mutated = []

        async def mutate(runtime, payload):
            mutated.append(runtime.identity)
            if runtime.identity == first_id:
                entered.set()
                await release.wait()
            return {"ok": True}

        def request(identity):
            return registry.handle(identity=identity, request_id="r0", request_sequence=0,
                                   reset=True, payload_hash=_digest(identity[-1]), payload={}, mutate=mutate)

        first = asyncio.create_task(request(first_id))
        await asyncio.wait_for(entered.wait(), 2)
        second = asyncio.create_task(request(second_id))
        await asyncio.sleep(0)
        assert second_id in created and mutated == [first_id]
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        assert not created[second_id].poisoned
        release.set()
        await first
        assert await request(second_id) == {"ok": True}
        assert mutated == [first_id, second_id]
        await registry.close()

    asyncio.run(scenario())
