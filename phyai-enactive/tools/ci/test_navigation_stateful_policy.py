from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.runtime.inference.navigation.session_runtime import (
    PolicySessionRuntime,
    SessionRuntimeRegistry,
)
from enactive.runtime.inference.common.stateful_policy import (
    POLICY_MEMORY_MODE_BYPASS,
    POLICY_MEMORY_MODE_EPISODE,
    POLICY_MEMORY_MODE_RESET_EACH_ACTION,
    commit_stateful_policy_candidate,
    normalize_policy_memory_mode,
    pop_stateful_policy_candidate,
    prepare_stateful_policy_call,
    validate_stateful_policy_startup,
)
from enactive.runtime.simulator.base import SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter


@dataclass(frozen=True)
class _State:
    sequence: int
    fast_value: float


class _StatefulModel:
    def __init__(self) -> None:
        self.initial_calls = 0
        self.action_calls = 0
        self.inputs: list[_State] = []

    def initial_policy_state(self, batch_size: int, *, device) -> _State:
        assert batch_size == 1
        assert torch.device(device).type == "cpu"
        self.initial_calls += 1
        return _State(sequence=0, fast_value=0.0)

    def get_action(
        self,
        *,
        policy_state: _State,
        memory_bypass: bool,
    ) -> dict:
        self.action_calls += 1
        self.inputs.append(policy_state)
        return {
            "valid": True,
            "action_pred": torch.zeros(1, 16, 4),
            "policy_state": _State(
                sequence=policy_state.sequence + 1,
                fast_value=(policy_state.fast_value if memory_bypass else policy_state.fast_value + 1.0),
            ),
        }


def _capabilities(enabled: bool):
    return SimpleNamespace(supports_stateful_policy=enabled)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _canonical_response(tmp_path, result: dict) -> dict:
    chunk = result["action_pred"][0].detach().cpu().numpy()
    response = CanonicalAdapter(debug_dir_fallback=tmp_path).action_response(
        SimulatorActionPlan(
            wants_stop=False,
            action_chunk=chunk,
            trajectory_representation="step_delta",
            execute_horizon=8,
            action_transport="chunk",
        )
    )
    return json.loads(json.dumps(response, allow_nan=False))


def test_startup_and_memory_modes_are_capability_gated() -> None:
    model = _StatefulModel()
    enabled = _capabilities(True)
    disabled = _capabilities(False)

    validate_stateful_policy_startup(
        model=model,
        capabilities=enabled,
        memory_mode="episode",
    )
    validate_stateful_policy_startup(
        model=object(),
        capabilities=disabled,
        memory_mode="episode",
    )
    ordinary_call = prepare_stateful_policy_call(
        model=object(),
        capabilities=disabled,
        current_state=None,
        memory_mode="episode",
        batch_size=1,
        device="cpu",
    )
    assert ordinary_call.enabled is False
    assert ordinary_call.kwargs == {}
    with pytest.raises(ValueError, match="stateful-policy capability"):
        validate_stateful_policy_startup(
            model=object(),
            capabilities=disabled,
            memory_mode="bypass",
            )
    with pytest.raises(ValueError, match="must be one of"):
        normalize_policy_memory_mode("unknown")


@pytest.mark.parametrize(
    ("mode", "expected_persisted", "expected_bypass"),
    (
        (POLICY_MEMORY_MODE_EPISODE, _State(1, 1.0), False),
        (POLICY_MEMORY_MODE_RESET_EACH_ACTION, None, False),
        (POLICY_MEMORY_MODE_BYPASS, _State(1, 0.0), True),
    ),
)
def test_candidate_is_staged_and_committed_by_memory_mode(
    mode: str,
    expected_persisted: _State | None,
    expected_bypass: bool,
) -> None:
    model = _StatefulModel()
    runtime = PolicySessionRuntime(identity=("a", "e", "p"))
    call = prepare_stateful_policy_call(
        model=model,
        capabilities=_capabilities(True),
        current_state=runtime.policy_state,
        memory_mode=mode,
        batch_size=1,
        device="cpu",
    )
    assert call.kwargs["memory_bypass"] is expected_bypass
    result = model.get_action(**call.kwargs)
    candidate = pop_stateful_policy_candidate(result, call)

    assert runtime.policy_state is None
    assert "policy_state" not in result
    commit_stateful_policy_candidate(
        runtime,
        candidate,
        memory_mode=mode,
    )
    assert runtime.policy_state == expected_persisted


def test_invalid_or_in_place_candidate_is_never_committed() -> None:
    model = _StatefulModel()
    call = prepare_stateful_policy_call(
        model=model,
        capabilities=_capabilities(True),
        current_state=None,
        memory_mode="episode",
        batch_size=1,
        device="cpu",
    )
    invalid = {
        "valid": False,
        "policy_state": call.input_state,
    }
    assert pop_stateful_policy_candidate(invalid, call) is None
    assert "policy_state" not in invalid

    with pytest.raises(RuntimeError, match="new immutable"):
        pop_stateful_policy_candidate(
            {
                "valid": True,
                "policy_state": call.input_state,
            },
            call,
        )


def test_control_only_response_preserves_committed_state() -> None:
    runtime = PolicySessionRuntime(identity=("a", "e", "p"))
    committed = _State(sequence=3, fast_value=2.5)
    runtime.policy_state = committed

    commit_stateful_policy_candidate(
        runtime,
        None,
        memory_mode=POLICY_MEMORY_MODE_EPISODE,
    )

    assert runtime.policy_state is committed


def test_canonical_h16_transaction_commits_once_and_retry_is_idempotent(
    tmp_path,
) -> None:
    async def scenario() -> None:
        model = _StatefulModel()
        created: dict[tuple[str, str, str], PolicySessionRuntime] = {}

        def factory(identity):
            runtime = PolicySessionRuntime(identity=identity)
            created[identity] = runtime
            return runtime

        registry = SessionRuntimeRegistry(
            factory,
            session_capacity=2,
            failure_factory=lambda category, message: {
                "runtime_failure": {
                    "category": category,
                    "message": message,
                }
            },
        )
        identity = ("assignment", "env", "episode")

        def mutate(runtime, _payload):
            call = prepare_stateful_policy_call(
                model=model,
                capabilities=_capabilities(True),
                current_state=runtime.policy_state,
                memory_mode="episode",
                batch_size=1,
                device="cpu",
            )
            result = model.get_action(**call.kwargs)
            candidate = pop_stateful_policy_candidate(result, call)
            response = _canonical_response(tmp_path, result)
            commit_stateful_policy_candidate(
                runtime,
                candidate,
                memory_mode="episode",
            )
            return response

        first = await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=mutate,
        )
        retry = await registry.handle(
            identity=identity,
            request_id="r0",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("r0"),
            payload={},
            mutate=mutate,
        )
        second = await registry.handle(
            identity=identity,
            request_id="r1",
            request_sequence=1,
            reset=False,
            payload_hash=_digest("r1"),
            payload={},
            mutate=mutate,
        )

        assert retry == first
        assert model.action_calls == 2
        assert model.inputs == [_State(0, 0.0), _State(1, 1.0)]
        assert created[identity].policy_state == _State(2, 2.0)
        for response in (first, second):
            assert response["schema_version"] == 2
            assert np.asarray(response["continuous_action"]).shape == (
                16,
                4,
            )
            assert response["chunk_execute_horizon"] == 8
            assert "policy_state" not in json.dumps(response)
        await registry.close()

    asyncio.run(scenario())


def test_postprocess_failure_discards_candidate_and_fatal_poison_releases_old_state(
    tmp_path,
) -> None:
    class ExpectedRequestError(ValueError):
        pass

    async def scenario() -> None:
        model = _StatefulModel()
        created: dict[tuple[str, str, str], PolicySessionRuntime] = {}

        def factory(identity):
            runtime = PolicySessionRuntime(identity=identity)
            runtime.policy_state = _State(4, 4.0)
            created[identity] = runtime
            return runtime

        registry = SessionRuntimeRegistry(
            factory,
            session_capacity=2,
            nonfatal_exception=lambda exc: isinstance(
                exc,
                ExpectedRequestError,
            ),
            failure_factory=lambda category, message: {
                "runtime_failure": {
                    "category": category,
                    "message": message,
                }
            },
        )
        identity = ("assignment", "env", "episode")

        def fail_after_model(runtime, _payload):
            call = prepare_stateful_policy_call(
                model=model,
                capabilities=_capabilities(True),
                current_state=runtime.policy_state,
                memory_mode="episode",
                batch_size=1,
                device="cpu",
            )
            result = model.get_action(**call.kwargs)
            pop_stateful_policy_candidate(result, call)
            raise ExpectedRequestError("wire rejected")

        with pytest.raises(ExpectedRequestError, match="wire rejected"):
            await registry.handle(
                identity=identity,
                request_id="nonfatal",
                request_sequence=0,
                reset=True,
                payload_hash=_digest("nonfatal"),
                payload={},
                mutate=fail_after_model,
            )
        assert created[identity].policy_state == _State(4, 4.0)

        def fatal_after_model(runtime, _payload):
            call = prepare_stateful_policy_call(
                model=model,
                capabilities=_capabilities(True),
                current_state=runtime.policy_state,
                memory_mode="episode",
                batch_size=1,
                device="cpu",
            )
            result = model.get_action(**call.kwargs)
            candidate = pop_stateful_policy_candidate(result, call)
            _canonical_response(tmp_path, result)
            assert candidate == _State(5, 5.0)
            raise RuntimeError("DAgger boundary failed")

        failed = await registry.handle(
            identity=identity,
            request_id="fatal",
            request_sequence=0,
            reset=True,
            payload_hash=_digest("fatal"),
            payload={},
            mutate=fatal_after_model,
        )
        assert failed["runtime_failure"]["category"] == "inference"
        assert created[identity].policy_state is None
        await registry.close()

    asyncio.run(scenario())


def _request(episode, sequence=0, *, request_id=None, reset=None):
    from tools.ci.test_navigation_handler_ownership import Request

    observation = {
        "assignment_id": "run", "env_id": episode, "episode_id": episode,
        "request_id": request_id or f"{episode}-{sequence}", "request_sequence": sequence,
    }
    if reset is not None:
        observation["reset"] = reset
    return Request({"observation": observation})


def test_actual_handler_commits_isolated_sessions_once_after_final_response(tmp_path):
    from tools.ci.test_navigation_handler_ownership import _handler

    async def scenario():
        handler = _handler(tmp_path)
        model = _StatefulModel()
        seen = {}

        async def infer(runtime, request):
            seen[runtime.identity[-1]] = runtime
            call = prepare_stateful_policy_call(
                model=model, capabilities=_capabilities(True), current_state=runtime.policy_state,
                memory_mode="episode", batch_size=1, device="cpu",
            )
            result = model.get_action(**call.kwargs)
            request.state.enactive_policy_state_candidate = pop_stateful_policy_candidate(result, call)
            assert runtime.policy_state is None or runtime.policy_state == call.input_state
            return _canonical_response(tmp_path, result)

        handler._act_impl = infer
        first = _request("one")
        first_response, _ = await asyncio.gather(handler.act(first), handler.act(_request("two")))
        assert seen["one"].policy_state == seen["two"].policy_state == _State(1, 1.)
        assert seen["one"].policy_state is not seen["two"].policy_state
        assert first.state.enactive_policy_state_candidate is None
        assert await handler.act(_request("one")) == first_response
        assert model.action_calls == 2
        await handler.act(_request("one", 1))
        assert seen["one"].policy_state == _State(2, 2.)
        assert seen["two"].policy_state == _State(1, 1.)
        assert "policy_state" not in json.dumps(first_response)

        async def no_artifacts(*args, **kwargs):
            return False
        handler._submit_episode_artifacts = no_artifacts
        await handler.act(_request("one", request_id="reset-one", reset=True))
        assert seen["one"].policy_state == _State(1, 1.)
        assert seen["two"].policy_state == _State(1, 1.)
        await handler.session_registry.end(
            identity=seen["one"].identity, event_id="end-one", payload={},
        )
        assert seen["one"].policy_state is None
        assert seen["two"].policy_state == _State(1, 1.)
        await handler.session_registry.close()
        assert seen["two"].policy_state is None

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["wire", "dagger", "runtime_metadata", "model"])
def test_actual_handler_never_commits_candidate_after_failed_response(tmp_path, monkeypatch, failure):
    from enactive.runtime.inference.navigation import handler as module
    from tools.ci.test_navigation_handler_ownership import _handler

    async def scenario():
        handler = _handler(tmp_path)
        runtime = handler._new_navigation_session(("run", "one", "one"))
        prior = runtime.policy_state = _State(4, 4.)
        request = _request("one")

        async def infer(runtime, request):
            request.state.enactive_policy_state_candidate = _State(5, 5.)
            if failure == "model":
                raise RuntimeError("model failure")
            return {"action": float("nan") if failure == "wire" else 1}

        def reject(*args, **kwargs):
            raise ValueError("boundary rejected")
        if failure == "dagger":
            monkeypatch.setattr(module, "enforce_dagger_response_boundary", reject)
        elif failure == "runtime_metadata":
            handler._runtime_metadata = reject
        handler._act_impl = infer
        with pytest.raises((ValueError, RuntimeError)):
            await handler._act_with_runtime(runtime, request)
        assert runtime.policy_state is prior
        assert request.state.enactive_policy_state_candidate is None

    asyncio.run(scenario())


def test_cancelled_handler_request_releases_candidate_and_poisoned_session_state(tmp_path):
    from tools.ci.test_navigation_handler_ownership import _handler

    async def scenario():
        handler = _handler(tmp_path)
        ready = asyncio.Event()
        held = {}
        request = _request("one")

        async def infer(runtime, request):
            held["runtime"] = runtime
            runtime.policy_state = _State(4, 4.)
            request.state.enactive_policy_state_candidate = _State(5, 5.)
            ready.set()
            await asyncio.Event().wait()

        handler._act_impl = infer
        pending = asyncio.create_task(handler.act(request))
        await ready.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert held["runtime"].poisoned
        assert held["runtime"].policy_state is None
        assert request.state.enactive_policy_state_candidate is None

    asyncio.run(scenario())


def test_prepared_replan_retry_commits_original_candidate_without_another_model_update(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from enactive.runtime.inference.navigation import replan_control
    from tools.ci.test_navigation_handler_ownership import _handler

    async def scenario():
        handler = _handler(tmp_path)
        handler.request_recorder = SimpleNamespace(record=lambda *args, **kwargs: None)
        runtime = handler._new_navigation_session(("run", "one", "one"))
        prior = runtime.policy_state = _State(4, 4.)
        candidate = _State(5, 5.)
        ledger = runtime.episode_state.high_policy_replan
        ledger.begin("ack")
        ledger.prepare(
            "ack", SimulatorActionPlan(wants_stop=False, action_chunk=np.ones((16, 4)),
                                        trajectory_representation="step_delta", execute_horizon=8),
            policy_state_candidate=candidate,
        )
        serialize = replan_control.wire_safe_action_response
        failed = False

        def serialize_once(response):
            nonlocal failed
            if not failed:
                failed = True
                raise HTTPException(status_code=422, detail="temporary response rejection")
            return serialize(response)

        monkeypatch.setattr(replan_control, "wire_safe_action_response", serialize_once)
        observation = SimpleNamespace(raw={"control_event": {"type": "high_policy_replan_ack", "token": "ack"}})

        async def infer(runtime, request):
            control = handler._handle_replan_control(runtime, {}, observation, action_transport="chunk")
            request.state.enactive_policy_state_candidate = control.policy_state_candidate
            return control.early_response

        handler._act_impl = infer
        with pytest.raises(HTTPException):
            await handler._act_with_runtime(runtime, _request("one"))
        assert runtime.policy_state is prior
        assert ledger.prepared_for("ack").policy_state_candidate is candidate
        response = await handler._act_with_runtime(runtime, _request("one"))
        assert runtime.policy_state is candidate
        assert ledger.prepared_for("ack") is None
        assert np.asarray(response["continuous_action"]).shape == (16, 4)
        assert response["chunk_execute_horizon"] == 8
        await handler._act_with_runtime(runtime, _request("one"))
        assert runtime.policy_state is candidate

    asyncio.run(scenario())


@pytest.mark.parametrize("trained_delay", [0, 1])
def test_real_ttt_model_health_preserves_core_rtc_strategies(tmp_path, trained_delay):
    from enactive.core.common.action_chunking import resolve_action_prefix_request
    from enactive.data.dagger.schema import DaggerConfig
    from enactive.runtime.inference.common.precision import load_inference_runtime
    from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler
    from enactive.runtime.inference.navigation.high_policy import HighPolicyConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory

    model = LayerwiseModel(_tiny_action_flow_generator_memory())
    model.generator.flow_model.config.rtc_training_max_delay_steps = trained_delay
    handler = NavigationPolicyHandler.__new__(NavigationPolicyHandler)
    handler.model = model
    handler.stream_capabilities = model.stream_capabilities
    handler.config = SimpleNamespace(
        low_policy_mode="model", prompt_path="cot_current4view_only.py",
        visual_memory_config={}, visual_memory_history_diagnostics={},
        high_policy=HighPolicyConfig(), policy_memory_mode="episode",
    )
    handler.collector_config = DaggerConfig()
    handler.inference_runtime = load_inference_runtime(compute_precision="fp32")
    handler.dtype = torch.float32
    handler.adapter = SimpleNamespace(name="canonical")
    handler.num_understander_images = 1
    handler.prompt_module = SimpleNamespace(CURRENT_VIEW_NAMES=("front", "left", "right", "rear"))
    status = handler._runtime_metadata()
    assert status["stateful_policy_enabled"]
    assert status["policy_memory_mode"] == "episode"
    assert "rtc" in status["action_chunking_modes"]
    expected = {"training_free", "trained_prefix"} if trained_delay else {"training_free"}
    assert set(status["rtc_strategies"]) == expected
    for strategy in expected:
        mode, resolved, prefix = resolve_action_prefix_request({
            "action_chunking": "rtc", "rtc_strategy": strategy,
            "client_capabilities": {"temporal_action_chunks": True},
            "rtc_action_prefix": [[0., 0., 0., 0.]],
        }, status)
        assert mode == "rtc" and resolved == strategy and prefix.shape == (1, 4)
    if not trained_delay:
        with pytest.raises(ValueError, match="RTC|rtc"):
            resolve_action_prefix_request({
                "action_chunking": "rtc", "rtc_strategy": "trained_prefix",
                "client_capabilities": {"temporal_action_chunks": True},
                "rtc_action_prefix": [[0., 0., 0., 0.]],
            }, status)


@pytest.mark.parametrize("candidate", [None, "missing"])
def test_stateful_capability_requires_explicit_nonempty_candidate(candidate):
    call = prepare_stateful_policy_call(
        model=_StatefulModel(), capabilities=_capabilities(True), current_state=None,
        memory_mode="episode", batch_size=1, device="cpu",
    )
    result = {} if candidate == "missing" else {"policy_state": candidate}
    with pytest.raises(RuntimeError):
        pop_stateful_policy_candidate(result, call)
