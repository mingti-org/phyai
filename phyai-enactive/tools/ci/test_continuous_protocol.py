"""CI contracts for continuous simulator transport."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import pytest
import requests
import json_numpy
import torch

from enactive.runtime.inference.navigation.action_execution import (
    select_continuous_action_response,
    validate_dagger_backend,
)
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
from enactive.core.common.action_chunking import (
    RTC_STRATEGY_TRAINED_PREFIX,
    RTC_STRATEGY_TRAINING_FREE,
    resolve_action_chunking_mode,
    resolve_rtc_latency_delay,
    resolve_rtc_strategy,
    resolve_rtc_overlap_window,
    supported_action_chunking_modes,
    supported_rtc_strategies,
    validate_rtc_response_horizons,
)
from enactive.runtime.client.policy import (
    PolicyServerProtocolError,
    EnactiveServerClient,
    policy_response_is_stop,
    _replan_ack,
)
from enactive.runtime.client.deploy import (
    _run_one_episode,
)
from enactive.runtime.client.dashboard import Dashboard
from enactive.core.common.wire_io import encode_image
from enactive.runtime.simulator.base import (
    EpisodeSpec,
    SimulatorActionPlan,
    SimulatorClient,
    SimulatorClientCapabilities,
)
from enactive.runtime.simulator.canonical import (
    CANONICAL_OBSERVATION_PROTOCOL,
    CanonicalAdapter,
)
from enactive.runtime.simulator.continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    REPLAN_ACK_CONTROL_PROTOCOL,
    canonical_continuous_client_capabilities,
    canonical_response_to_trajectory,
    default_chunk_execute_horizon,
    resolve_client_chunk_execute_horizon,
    validate_segment_replan_capability,
)
from enactive.runtime.simulator.go2 import Go2Adapter, Go2SimulatorClient
from enactive.runtime.simulator.habitat import HabitatAdapter, HabitatSimulatorClient
from enactive.runtime.simulator.ue import UEAdapter, UESimulatorClient


ROOT = Path(__file__).resolve().parents[2]
HAS_NAVBENCH_SOURCE = (ROOT / "benchmarks/UE-Navigation-Benchmark/configs/benchmark/profiles/navbench-standard.json").is_file()


def _chunk() -> np.ndarray:
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = 0.1
    return chunk


def _motion_plan(*, transport: str = "chunk") -> SimulatorActionPlan:
    return SimulatorActionPlan(
        wants_stop=False,
        action_chunk=_chunk(),
        trajectory_representation="step_delta",
        execute_horizon=8,
        action_transport=transport,
    )


@pytest.mark.parametrize("policy_contract", ["navigation", "manipulation"])
def test_action_chunking_uses_handler_and_checkpoint_capabilities_not_task_name(
    policy_contract: str,
) -> None:
    status = {
        "online_policy_contract": policy_contract,
        "action_chunking_modes": ["auto", "sync", "rtc"],
        "rtc_strategies": [RTC_STRATEGY_TRAINED_PREFIX],
        "rtc_training_max_delay_steps": 4,
    }
    assert resolve_action_chunking_mode("auto", status) == "rtc"
    assert resolve_action_chunking_mode("rtc", status) == "rtc"
    assert (
        resolve_rtc_strategy("auto", status, action_chunking="rtc")
        == RTC_STRATEGY_TRAINED_PREFIX
    )


def test_action_chunking_is_invariant_to_all_identity_metadata() -> None:
    expected = {
        mode: resolve_action_chunking_mode(
            mode,
            {
                "action_chunking_modes": ["auto", "sync", "rtc"],
                "rtc_strategies": [RTC_STRATEGY_TRAINED_PREFIX],
                "rtc_training_max_delay_steps": 4,
            },
        )
        for mode in ("auto", "sync", "rtc")
    }
    for identity in (
        {},
        {"online_policy_contract": "navigation", "simulator_name": "habitat"},
        {"online_policy_contract": "manipulation", "simulator_name": "agx_cobot"},
        {"online_policy_contract": "future_task", "backend": "future_backend"},
    ):
        status = {
            **identity,
            "action_chunking_modes": ["auto", "sync", "rtc"],
            "rtc_strategies": [RTC_STRATEGY_TRAINED_PREFIX],
            "rtc_training_max_delay_steps": 4,
        }
        assert {
            mode: resolve_action_chunking_mode(mode, status)
            for mode in ("auto", "sync", "rtc")
        } == expected


@pytest.mark.parametrize("requested", ["auto", "sync", "rtc"])
@pytest.mark.parametrize("checkpoint_support", [False, True])
@pytest.mark.parametrize("handler_support", [False, True])
@pytest.mark.parametrize("backend_support", [False, True])
def test_action_chunking_capability_cross_product(
    requested: str,
    checkpoint_support: bool,
    handler_support: bool,
    backend_support: bool,
) -> None:
    client = EnactiveServerClient("http://policy/act", action_chunking=requested)
    client._runtime_status = {
        "action_chunking_modes": supported_action_chunking_modes(
            action_prefix_conditioning=handler_support,
            trained_delay=4 if checkpoint_support else 0,
        ),
        "rtc_strategies": supported_rtc_strategies(
            action_prefix_conditioning=handler_support,
            trained_delay=4 if checkpoint_support else 0,
        ),
        "rtc_training_max_delay_steps": 4 if checkpoint_support else 0,
    }
    expected_rtc = checkpoint_support and handler_support and backend_support

    if requested == "sync":
        assert client.configure_action_chunking_backend(
            temporal_action_chunks=backend_support
        ) == "sync"
    elif requested == "auto":
        assert client.configure_action_chunking_backend(
            temporal_action_chunks=backend_support
        ) == ("rtc" if expected_rtc else "sync")
    elif expected_rtc:
        assert client.configure_action_chunking_backend(
            temporal_action_chunks=backend_support
        ) == "rtc"
    else:
        with pytest.raises(ValueError):
            client.configure_action_chunking_backend(
                temporal_action_chunks=backend_support
            )


def test_action_chunking_requires_both_handler_support_and_trained_prefixes() -> None:
    assert resolve_action_chunking_mode(
        "auto",
        {
            "action_chunking_modes": ["auto", "sync"],
            "rtc_training_max_delay_steps": 4,
        },
    ) == "sync"
    with pytest.raises(ValueError, match="policy handler"):
        resolve_action_chunking_mode(
            "rtc",
            {
                "action_chunking_modes": ["auto", "sync"],
                "rtc_training_max_delay_steps": 4,
            },
            rtc_strategy="trained-prefix",
        )
    assert resolve_action_chunking_mode(
        "auto",
        {
            "action_chunking_modes": ["auto", "sync", "rtc"],
            "rtc_training_max_delay_steps": 0,
        },
    ) == "sync"
    with pytest.raises(ValueError, match="checkpoint trained"):
        resolve_action_chunking_mode(
            "rtc",
            {
                "action_chunking_modes": ["auto", "sync", "rtc"],
                "rtc_training_max_delay_steps": 0,
            },
            rtc_strategy="trained-prefix",
        )


def test_training_free_rtc_strategy_does_not_require_prefix_training() -> None:
    status = {
        "action_chunking_modes": ["auto", "sync", "rtc"],
        "rtc_strategies": [RTC_STRATEGY_TRAINING_FREE],
        "rtc_training_max_delay_steps": 0,
        "policy_action_horizon": 50,
    }

    assert resolve_action_chunking_mode("auto", status) == "rtc"
    assert (
        resolve_rtc_strategy("auto", status, action_chunking="auto")
        == RTC_STRATEGY_TRAINING_FREE
    )
    assert (
        resolve_rtc_strategy("training-free", status, action_chunking="rtc")
        == RTC_STRATEGY_TRAINING_FREE
    )
    assert resolve_rtc_overlap_window(
        action_horizon=50,
        execute_horizon=22,
        max_prefix_steps=5,
    ) == (22, 5)

    with pytest.raises(ValueError, match="training-free"):
        resolve_action_chunking_mode(
            "rtc",
            {
                "action_chunking_modes": ["auto", "sync"],
                "rtc_strategies": [],
                "rtc_training_max_delay_steps": 0,
            },
            rtc_strategy="training-free",
        )


def test_rtc_horizon_contract_has_one_strict_overlap_definition() -> None:
    assert resolve_rtc_overlap_window(
        action_horizon=50,
        execute_horizon=25,
        trained_delay=10,
    ) == (25, 10)
    assert resolve_rtc_overlap_window(
        action_horizon=50,
        execute_horizon=45,
        trained_delay=10,
    ) == (45, 5)
    validate_rtc_response_horizons(
        prefix_length=10,
        execute_horizon=25,
        action_horizon=50,
    )
    with pytest.raises(ValueError, match="prefix < execute"):
        validate_rtc_response_horizons(
            prefix_length=25,
            execute_horizon=25,
            action_horizon=50,
        )
    with pytest.raises(ValueError, match="non-empty overlap and postfix"):
        resolve_rtc_overlap_window(
            action_horizon=16,
            execute_horizon=16,
            trained_delay=4,
        )


def test_navigation_rtc_prefix_uses_the_leading_checkpoint_action_statistics() -> None:
    normalizer = object.__new__(MetadataNormalizer)
    normalizer.action_norm_mode = "q99"
    normalizer.action_q01 = torch.tensor(
        [[0.0, 10.0], [10.0, 20.0], [20.0, 30.0]],
        dtype=torch.float64,
    )
    normalizer.action_q99 = normalizer.action_q01 + 10.0
    normalizer.action_min = normalizer.action_q01
    normalizer.action_max = normalizer.action_q99
    normalizer.device = "cpu"
    normalizer.dtype = torch.float64

    normalized = normalizer.normalize_action_prefix(
        np.asarray([[5.0, 15.0], [15.0, 25.0]], dtype=np.float32)
    )

    np.testing.assert_allclose(normalized, np.zeros((2, 2), dtype=np.float32))


def test_rtc_loop_executes_each_row_once_and_conditions_on_committed_prefix(
    monkeypatch,
    tmp_path: Path,
) -> None:
    requests_seen: list[dict] = []
    chunks = [
        np.arange(12, dtype=np.float32).reshape(6, 2),
        np.arange(12, 24, dtype=np.float32).reshape(6, 2),
    ]

    class _Response:
        def __init__(self, chunk: np.ndarray, prefix_length: int) -> None:
            self.text = json_numpy.dumps(
                {
                    "stop": False,
                    "continuous_action": chunk,
                    "action_horizon": 6,
                    "chunk_execute_horizon": 3,
                    "rtc_prefix_length": prefix_length,
                }
            )

        def raise_for_status(self) -> None:
            return None

    responses = iter((_Response(chunks[0], 0), _Response(chunks[1], 2)))

    def fake_post(url, data, headers, timeout):
        del url, headers, timeout
        requests_seen.append(json_numpy.loads(data))
        return next(responses)

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)

    class _TemporalBackend(SimulatorClient):
        name = "temporal_test"
        capabilities = SimulatorClientCapabilities(temporal_action_chunks=True)

        def __init__(self) -> None:
            self.executed: list[np.ndarray] = []
            self.step_id = 0

        def episodes(self) -> list[EpisodeSpec]:
            return [EpisodeSpec("rtc-loop", "test")]

        def reset(self, spec: EpisodeSpec) -> None:
            del spec
            self.executed = []
            self.step_id = 0

        def get_observation(self) -> dict:
            return {
                "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                "instruction": "test",
                "episode_id": "rtc-loop",
                "step_id": self.step_id,
            }

        def commit_action_slice(self, result, *, start, count, policy_call_complete):
            committed, prefix = super().commit_action_slice(
                result,
                start=start,
                count=count,
                policy_call_complete=policy_call_complete,
            )
            if not policy_call_complete:
                prefix = np.ascontiguousarray(prefix.copy())
                prefix[:, 0] += 100.0
                committed["continuous_action"] = prefix
                committed["actions"] = prefix
            return committed, prefix

        def apply_actions(self, result: dict) -> None:
            actions = np.asarray(result["continuous_action"], dtype=np.float32)
            count = int(result["chunk_execute_horizon"])
            self.executed.append(np.ascontiguousarray(actions[:count]))
            self.step_id += count

        def is_done(self) -> bool:
            return False

        def rtc_feedback_trace(self) -> list[dict]:
            return [{"action_step": 2, "positions": [1.0, 2.0]}]

    client = EnactiveServerClient(
        "http://policy/act",
        action_chunking="rtc",
    )
    client._runtime_status = {
        "online_policy_contract": "navigation",
        "action_chunking_modes": ["auto", "sync", "rtc"],
        "rtc_training_max_delay_steps": 2,
    }
    assert client.configure_action_chunking_backend(temporal_action_chunks=True) == "rtc"
    record_latency = client.record_rtc_latency
    monkeypatch.setattr(
        client,
        "record_rtc_latency",
        lambda result, *, measured_ms, model_hz: record_latency(
            result,
            measured_ms=67.0,
            model_hz=model_hz,
        ),
    )
    backend = _TemporalBackend()
    spec = backend.episodes()[0]
    backend.reset(spec)
    dashboard = Dashboard(autostart=True)

    _run_one_episode(
        backend,
        client,
        tmp_path,
        spec=spec,
        episode_index=0,
        max_act_calls=2,
        save_snapshots=False,
        dashboard=dashboard,
    )

    committed_overlap = chunks[0][3:5].copy()
    committed_overlap[:, 0] += 100.0
    np.testing.assert_array_equal(
        requests_seen[1]["observation"]["rtc_action_prefix"],
        committed_overlap,
    )
    assert requests_seen[1]["observation"]["rtc_strategy"] == RTC_STRATEGY_TRAINED_PREFIX
    assert len(backend.executed) == 3
    np.testing.assert_array_equal(backend.executed[0], chunks[0][0:3])
    np.testing.assert_array_equal(backend.executed[1], committed_overlap)
    np.testing.assert_array_equal(backend.executed[2], chunks[1][2:3])
    artifact = json.loads(next(tmp_path.glob("**/client_result.json")).read_text())
    comparison = dashboard._state["rtc_action_chunks"]
    assert comparison["dimensions"] == []
    np.testing.assert_array_equal(comparison["previous"]["continuous_action"], chunks[0])
    np.testing.assert_array_equal(comparison["current"]["continuous_action"], chunks[1])
    np.testing.assert_array_equal(comparison["current"]["rtc_action_prefix"], committed_overlap)
    assert all(step["action_execution_status"] == "completed" for step in artifact["steps"])
    assert artifact["steps"][0]["action_chunking"] == "rtc"
    assert artifact["steps"][0]["rtc_strategy"] == RTC_STRATEGY_TRAINED_PREFIX
    assert artifact["steps"][0]["rtc_prefix_length"] == 0
    assert artifact["steps"][0]["rtc_action_prefix"] is None
    assert artifact["steps"][1]["rtc_prefix_length"] == 2
    np.testing.assert_array_equal(
        artifact["steps"][1]["rtc_action_prefix"],
        committed_overlap,
    )
    assert artifact["rtc_feedback_trace"] == [
        {"action_step": 2, "positions": [1.0, 2.0]}
    ]


def test_rtc_auto_falls_back_for_non_temporal_backend_and_explicit_mode_fails() -> None:
    status = {
        "online_policy_contract": "manipulation",
        "action_chunking_modes": ["auto", "sync", "rtc"],
        "rtc_strategies": [RTC_STRATEGY_TRAINED_PREFIX],
        "rtc_training_max_delay_steps": 2,
    }
    auto = EnactiveServerClient("http://policy/act", action_chunking="auto")
    auto._runtime_status = status
    assert auto.configure_action_chunking_backend(temporal_action_chunks=False) == "sync"

    explicit = EnactiveServerClient("http://policy/act", action_chunking="rtc")
    explicit._runtime_status = status
    with pytest.raises(ValueError, match="backend"):
        explicit.configure_action_chunking_backend(temporal_action_chunks=False)


def _replan_plan(*, transport: str = "chunk") -> SimulatorActionPlan:
    return SimulatorActionPlan(
        wants_stop=False,
        replan_required=True,
        action_transport=transport,
        extra={
            "control_event": {
                "type": "high_policy_replan",
                "token": "token-1",
            }
        },
    )


def test_canonical_schema_v2_is_emitted_and_strictly_validated() -> None:
    response = Go2Adapter(debug_dir_fallback=Path("/tmp")).action_response(_motion_plan())
    assert response["schema_version"] == CONTINUOUS_SCHEMA_VERSION == 2
    assert canonical_response_to_trajectory(response, consumer="test").shape == (8, 4)

    missing = dict(response)
    missing.pop("schema_version")
    with pytest.raises(ValueError, match="schema_version"):
        canonical_response_to_trajectory(missing, consumer="test")

    wrong = {**response, "schema_version": 3}
    with pytest.raises(ValueError, match="schema_version"):
        canonical_response_to_trajectory(wrong, consumer="test")


@pytest.mark.parametrize("adapter_cls", [CanonicalAdapter, Go2Adapter, pytest.param(UEAdapter, marks=pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out"))])
def test_continuous_adapters_keep_schema_on_motion_stop_and_replan(adapter_cls) -> None:
    adapter = adapter_cls(debug_dir_fallback=Path("/tmp"))
    responses = [
        adapter.action_response(_motion_plan()),
        adapter.action_response(SimulatorActionPlan(wants_stop=True, action_transport="chunk")),
        adapter.action_response(_replan_plan()),
    ]

    for response in responses:
        assert response["schema_version"] == 2
        assert response["control_mode"] == "continuous"


@pytest.mark.parametrize("adapter_cls", [CanonicalAdapter, HabitatAdapter, pytest.param(UEAdapter, marks=pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out"))])
def test_free_form_stop_text_is_metadata_not_execution_authority(adapter_cls) -> None:
    plan = SimulatorActionPlan(
        wants_stop=False,
        action_chunk=_chunk(),
        trajectory_representation="step_delta",
        execute_horizon=8,
        action_transport="chunk",
        extra={"raw_text": "STOP"},
    )

    response = adapter_cls(debug_dir_fallback=Path("/tmp")).action_response(plan)

    assert response["stop"] is False
    assert response["raw_text"] == "STOP"
    assert canonical_response_to_trajectory(response, consumer="test").shape == (8, 4)


def test_habitat_chunk_uses_schema_v2_but_legacy_discrete_does_not() -> None:
    adapter = HabitatAdapter(debug_dir_fallback=Path("/tmp"))
    chunk_response = adapter.action_response(_motion_plan())
    chunk_stop = adapter.action_response(SimulatorActionPlan(wants_stop=True, action_transport="chunk"))
    chunk_replan = adapter.action_response(_replan_plan())
    legacy = adapter.action_response(
        SimulatorActionPlan(
            wants_stop=False,
            discrete_actions=[1],
            action_transport="discrete",
        )
    )

    assert chunk_response["schema_version"] == 2
    assert chunk_stop["schema_version"] == 2
    assert chunk_replan["schema_version"] == 2
    assert legacy == {"actions": [1], "stop": False}


def test_go2_history_preparation_preserves_base_capabilities() -> None:
    client = object.__new__(Go2SimulatorClient)
    client._consume_history_samples = lambda: []

    prepared = client.prepare_observation_for_act({"step_id": 3})

    assert prepared["step_id"] == 3
    assert prepared["client_capabilities"] == canonical_continuous_client_capabilities()
    assert REPLAN_ACK_CONTROL_PROTOCOL in prepared["client_capabilities"]["control_protocols"]


@pytest.mark.parametrize(
    ("action_horizon", "execute_horizon"),
    [(1, 1), (10, 5), (16, 8), (50, 25)],
)
def test_default_chunk_execute_horizon_is_half_the_model_chunk(
    action_horizon: int,
    execute_horizon: int,
) -> None:
    assert default_chunk_execute_horizon(action_horizon) == execute_horizon
    assert (
        resolve_client_chunk_execute_horizon(
            {"client_capabilities": canonical_continuous_client_capabilities()},
            action_horizon=action_horizon,
        )
        == execute_horizon
    )


def test_explicit_chunk_execute_horizon_overrides_auto_and_legacy_uses_half_chunk() -> None:
    assert (
        resolve_client_chunk_execute_horizon(
            {
                "client_capabilities": canonical_continuous_client_capabilities(
                    chunk_execute_horizon=3,
                )
            },
            action_horizon=16,
        )
        == 3
    )
    assert (
        resolve_client_chunk_execute_horizon(
            {},
            action_horizon=50,
        )
        == 25
    )


def test_chunk_execute_horizon_is_independent_of_action_semantics() -> None:
    capabilities = canonical_continuous_client_capabilities(
        execution_semantics=["joint_action_v1"],
        chunk_execute_horizon=25,
    )
    assert (
        resolve_client_chunk_execute_horizon(
            {"client_capabilities": capabilities},
            action_horizon=50,
        )
        == 25
    )


@pytest.mark.parametrize("value", [True, 2.5, "2", None])
def test_explicit_chunk_execute_horizon_requires_an_integer(value) -> None:
    capabilities = {**canonical_continuous_client_capabilities(), "chunk_execute_horizon": value}
    with pytest.raises(ValueError, match=r"client_capabilities\.chunk_execute_horizon"):
        resolve_client_chunk_execute_horizon({"client_capabilities": capabilities}, action_horizon=16)


@pytest.mark.parametrize(
    ("latency_ms", "model_hz", "cap", "expected"),
    (
        (0.0, 30.0, 5, (0, 0)),
        (1.0, 30.0, 5, (1, 1)),
        (51.0, 30.0, 5, (2, 2)),
        (300.0, 30.0, 5, (9, 5)),
    ),
)
def test_gzq_rtc_latency_delay_is_ceil_and_capped(
    latency_ms: float,
    model_hz: float,
    cap: int,
    expected: tuple[int, int],
) -> None:
    """Lock the selected gzq 3e8f/00b delay contract into the canonical helper."""

    assert resolve_rtc_latency_delay(
        latency_ms,
        model_hz=model_hz,
        max_prefix_steps=cap,
    ) == expected


def test_gzq_rtc_latency_updates_canonical_overlap_and_skips_empty_slice() -> None:
    """Cover gzq 6678c82c's zero-delay guard on the canonical client path."""
    client = EnactiveServerClient("http://policy/act", action_chunking="rtc")
    client._runtime_status = {
        "action_chunking_modes": ["auto", "sync", "rtc"],
        "rtc_strategies": [RTC_STRATEGY_TRAINED_PREFIX],
        "rtc_training_max_delay_steps": 5,
    }
    client.configure_action_chunking_backend(temporal_action_chunks=True)
    result = {
        "continuous_action": np.zeros((16, 4), dtype=np.float32),
        "action_horizon": 16,
        "chunk_execute_horizon": 8,
    }
    client._pending_rtc_overlap = (result, 8, 5)

    timing = client.record_rtc_latency(result, measured_ms=51.0, model_hz=30.0)
    assert timing == {
        "rtc_inference_ms": 51.0,
        "rtc_model_hz": 30.0,
        "rtc_measured_delay_steps": 2,
        "rtc_scheduled_delay_steps": 2,
    }
    assert client.rtc_overlap_slice() == (result, 8, 2)
    assert result["rtc_delay"] == 2

    client.record_rtc_latency(result, measured_ms=0.0, model_hz=30.0)
    assert client.rtc_overlap_slice() is None


def test_canonical_adapter_parses_one_client_normalized_contract() -> None:
    adapter = CanonicalAdapter(debug_dir_fallback=Path("/tmp"))
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    observation = adapter.parse_request(
        {
            "assignment_id": "assignment-outer",
            "request_id": "request-outer",
            "observation": {
                "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
                "backend": "go2",
                "rgb": rgb,
                "rgb_left": rgb + 1,
                "state_xyzyaw": [1.0, 2.0, 0.42, 30.0],
                "instruction": "Find the lab door.",
                "assignment_id": "assignment-1",
                "env_id": "env-3",
                "request_id": "request-7",
                "reset": True,
                "episode_id": "episode-1",
                "scene_id": "scene-1",
                "step_id": 3,
                "task_type": "realworld",
                "split": "live",
                "client_trajectory_xyyaw_m": [[0.0, 0.0, 0.0], [1.0, 2.0, 30.0]],
                "history_samples": [
                    {
                        "seq": 0,
                        "timestamp_s": 1.5,
                        "rgb": rgb,
                        "state_xyzyaw": [0.8, 1.8, 0.42, 28.0],
                    }
                ],
            },
        }
    )

    np.testing.assert_allclose(observation.state_xyzyaw, [1.0, 2.0, 0.42, 30.0])
    assert observation.instruction == "Find the lab door."
    assert observation.assignment_id == "assignment-1"
    assert observation.env_id == "env-3"
    assert observation.request_id == "request-7"
    assert observation.reset is True
    assert observation.task_type == "realworld"
    assert observation.split == "live"
    assert observation.raw["backend"] == "go2"
    assert observation.raw["rgb_left"].shape == (4, 6, 3)
    np.testing.assert_allclose(
        observation.client_trajectory_xyyaw,
        [[0.0, 0.0, 0.0], [1.0, 2.0, 30.0]],
    )
    assert len(observation.history_samples) == 1
    np.testing.assert_allclose(
        observation.history_samples[0]["state_xyzyaw"],
        [0.8, 1.8, 0.42, 28.0],
    )


def test_canonical_adapter_does_not_accept_outer_identity_aliases() -> None:
    observation = CanonicalAdapter(debug_dir_fallback=Path("/tmp")).parse_request({
        "assignment_id": "outer", "env_id": "outer", "episode_id": "outer", "request_id": "outer",
        "reset": True, "step_id": 7,
        "observation": {"rgb": np.zeros((4, 6, 3), dtype=np.uint8), "state_xyzyaw": [0, 0, 0, 0]},
    })
    assert observation.assignment_id == ""
    assert observation.env_id == ""
    assert observation.episode_id == ""
    assert observation.request_id == ""
    assert observation.step_id is None
    assert observation.reset is False


def test_canonical_reset_is_client_boundary_not_instruction_fallback() -> None:
    adapter = CanonicalAdapter(debug_dir_fallback=Path("/tmp"))
    observation = adapter.parse_request(
        {
            "observation": {
                "rgb": np.zeros((4, 6, 3), dtype=np.uint8),
                "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
                "instruction": "new wording",
                "episode_id": "episode-1",
                "step_id": 5,
            }
        }
    )

    decision = adapter.detect_reset(
        prev_episode_id="episode-1",
        prev_instruction="old wording",
        prev_step_id=4,
        obs=observation,
    )
    assert not decision.should_reset


def test_go2_client_emits_canonical_state_without_losing_legacy_pose_fields() -> None:
    client = object.__new__(Go2SimulatorClient)
    client._using_fourcam = False
    client.camera_height = 0.42
    client.camera_pitch_deg = 30.0
    client.instr = "Walk forward."
    client._episode_tag = "go2_live_1"
    client.camera_views = ("front",)

    obs = client._build_observation_payload(
        {"front": np.zeros((4, 6, 3), dtype=np.uint8)},
        None,
        x_forward=1.25,
        y_left=-0.5,
        yaw_deg=15.0,
        step_id=7,
    )

    assert obs["wire_protocol"] == CANONICAL_OBSERVATION_PROTOCOL
    np.testing.assert_allclose(obs["state_xyzyaw"], [1.25, -0.5, 0.42, 15.0])
    assert obs["x_forward"] == 1.25
    assert obs["y_left"] == -0.5


def test_habitat_client_emits_model_frame_canonical_state() -> None:
    client = object.__new__(HabitatSimulatorClient)
    client._instr_provider = None
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    client._obs = {
        "rgb": rgb,
        "rgb_left": rgb + 1,
        "rgb_right": rgb + 2,
        "rgb_rear": rgb + 3,
        "gps": np.array([1.0, -0.5], dtype=np.float32),
        "compass": np.array([np.deg2rad(90.0)], dtype=np.float32),
    }
    client.camera_height = 0.88
    client._camera_pitch_deg = 0.0
    client._instr = "Go to the chair."
    client._eid = "hab-1"
    client._calls = 2
    client._scene = "scene-1"
    client.task_type = "vln"
    client.eval_split = "val_seen"
    client._client_trajectory_xyyaw = []
    client._reference_path_gps = None
    client._last_action_trace = []

    obs = client.get_observation()

    assert obs["wire_protocol"] == CANONICAL_OBSERVATION_PROTOCOL
    np.testing.assert_allclose(obs["state_xyzyaw"], [1.0, 0.5, 0.88, 90.0])
    assert obs["backend"] == "habitat"
    np.testing.assert_allclose(obs["gps"], [1.0, -0.5])


def test_ue_client_emits_canonical_state_metrics_and_rejects_direct_oracle() -> None:
    client = object.__new__(UESimulatorClient)
    client._motion_yaw_tolerance_deg = 5.0
    client.instr = "Find the shelf."
    client.num_eps = 1
    client._origin = (100.0, -50.0, 88.0, -90.0)
    client._last = {
        "image": encode_image(np.zeros((4, 6, 3), dtype=np.uint8)),
        "pos_xyz_cm": [125.0, -75.0, 88.0],
        "yaw_deg": -75.0,
        "goal_xyz_cm": [150.0, -100.0, 88.0],
        "metrics": {
            "reference_path_xy_cm": [
                [100.0, -50.0],
                [150.0, -100.0],
            ],
            "actual_pose_trajectory_xyzyaw_cm_deg": [
                [100.0, -50.0, 88.0, -90.0],
                [125.0, -75.0, 88.0, -75.0],
            ],
        },
    }
    client._spec = EpisodeSpec(
        episode_id="ue-1",
        instruction=client.instr,
        scene_id="ue-scene",
        extra={"task_type": "objectnav", "split": "val_seen", "backend": "ue"},
    )
    client._calls = 4
    client._instr_provider = None
    client._live_episode_id = ""
    client._reference_gps_cache = None
    client._goal_gps_cache = None

    obs = client.get_observation()

    assert obs["wire_protocol"] == CANONICAL_OBSERVATION_PROTOCOL
    np.testing.assert_allclose(obs["state_xyzyaw"], [0.25, 0.25, 0.0, 75.0])
    np.testing.assert_allclose(
        obs["client_trajectory_xyyaw_m"],
        [[0.0, 0.0, 90.0], [0.25, 0.25, 75.0]],
    )
    np.testing.assert_allclose(obs["metrics"]["reference_path_gps"], [[0.0, 0.0], [0.5, 0.5]])
    np.testing.assert_allclose(obs["metrics"]["goal_gps"], [0.5, 0.5])
    assert not hasattr(client, "_oracle_goal_ue_cm")
    with pytest.raises(ValueError, match="does not support oracle rejoin"):
        client.apply_actions({"oracle_goal_gps": [0.5, 0.25]})


def test_ue_live_client_accepts_unified_canonical_observations_without_legacy_pose(
    ue_follower_yaw_tolerance,
) -> None:
    client = UESimulatorClient(
        instruction="Move forward.",
        ue_bridge_url="http://ue-bridge",
        max_act_calls=10,
    )
    client._spec = EpisodeSpec(
        episode_id="ue-live",
        instruction=client.instr,
        scene_id="scene-1",
        extra={"task_type": "realworld", "split": "live", "backend": "ue"},
    )
    client._last = {
        "image": encode_image(np.zeros((4, 6, 3), dtype=np.uint8)),
        "state_xyzyaw": [4.0, 2.0, 0.0, 30.0],
        "episode_id": "ue-live",
        "scene_id": "scene-1",
        "step_id": 0,
        "client_trajectory_xyyaw_m": [
            [3.0, 2.0, 20.0],
            [4.0, 2.0, 30.0],
        ],
    }

    first = client.get_observation()

    assert first["motion_yaw_tolerance_deg"] == ue_follower_yaw_tolerance
    np.testing.assert_allclose(first["state_xyzyaw"], [4.0, 2.0, 0.0, 30.0])
    np.testing.assert_allclose(
        first["client_trajectory_xyyaw_m"],
        [[4.0, 2.0, 30.0]],
    )
    assert first["reset"] is True
    assert first["env_id"].startswith("ue-live-")
    assert first["assignment_id"] == f"{first['env_id']}:ue-live"

    client._calls = 1
    client._last = {
        **client._last,
        "state_xyzyaw": [5.0, 3.0, 0.0, 45.0],
        "step_id": 1,
        "client_trajectory_xyyaw_m": [
            [3.0, 2.0, 20.0],
            [4.0, 2.0, 30.0],
            [5.0, 3.0, 45.0],
        ],
    }
    second = client.get_observation()

    np.testing.assert_allclose(second["state_xyzyaw"], [5.0, 3.0, 0.0, 45.0])
    np.testing.assert_allclose(
        second["client_trajectory_xyyaw_m"],
        [[4.0, 2.0, 30.0], [5.0, 3.0, 45.0]],
    )
    np.testing.assert_allclose(client.pose_xyyaw(), [1.0, 1.0, 15.0])
    assert second["env_id"] == first["env_id"]
    assert second["assignment_id"] == first["assignment_id"]
    assert second["reset"] is False


def test_ue_live_reset_accepts_canonical_observation_without_pos_xyz_cm(
    monkeypatch,
    ue_follower_yaw_tolerance,
) -> None:
    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True}

    monkeypatch.setattr(
        "enactive.runtime.simulator.ue.requests.post",
        lambda *args, **kwargs: _Response(),
    )
    client = UESimulatorClient(
        instruction="Move forward.",
        ue_bridge_url="http://ue-bridge",
    )
    client._fetch = lambda **kwargs: {
        "image": encode_image(np.zeros((4, 6, 3), dtype=np.uint8)),
        "state_xyzyaw": [2.0, -1.0, 0.0, 90.0],
        "episode_id": "ue-live",
        "scene_id": "scene-1",
    }

    client.reset(EpisodeSpec("ue-live", "Move forward.", "scene-1"))

    np.testing.assert_allclose(client._canonical_origin_state, [2.0, -1.0, 0.0, 90.0])
    assert client._origin is None
    assert client.get_observation()["motion_yaw_tolerance_deg"] == ue_follower_yaw_tolerance


def test_policy_client_episode_end_releases_identity_with_terminal_trajectory(
    monkeypatch,
) -> None:
    posted: list[tuple[str, dict]] = []

    class _Response:
        text = json_numpy.dumps({"stop": True})

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"status": "success", "event_id": posted[-1][1]["event_id"]}

    def fake_post(url, *, data=None, headers=None, timeout=None, **kwargs):
        del headers, timeout, kwargs
        posted.append((url, json_numpy.loads(data)))
        return _Response()

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    client = EnactiveServerClient("http://policy:10000/act")
    observation = {
        "assignment_id": "assignment-1",
        "env_id": "env-1",
        "episode_id": "episode-1",
        "step_id": 0,
        "reset": True,
        "client_trajectory_xyyaw_m": [[0.0, 0.0, 0.0], [1.0, 0.5, 10.0]],
    }

    client.act(observation)
    assert posted[0][1]["observation"]["request_sequence"] == 0
    assert posted[0][1]["observation"]["step_id"] == 0
    result = client.end_episode(
        termination_kind="model_stop",
        observation=observation,
    )

    assert result == {"status": "success", "event_id": posted[-1][1]["event_id"]}
    assert posted[-1][0] == "http://policy:10000/episode_end"
    assert posted[-1][1]["assignment_id"] == "assignment-1"
    assert posted[-1][1]["env_id"] == "env-1"
    assert posted[-1][1]["episode_id"] == "episode-1"
    assert posted[-1][1]["termination_kind"] == "model_stop"
    np.testing.assert_allclose(
        posted[-1][1]["client_trajectory_xyyaw_m"],
        observation["client_trajectory_xyyaw_m"],
    )
    assert client._active_identity is None


def test_policy_client_episode_end_retries_the_same_terminal_event(monkeypatch) -> None:
    posted: list[tuple[str, dict]] = []

    class _Response:
        text = json_numpy.dumps({"stop": True})

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"status": "success", "event_id": posted[-1][1]["event_id"]}

    outcomes = iter(
        [
            _Response(),
            requests.ConnectionError("terminal response lost"),
            _Response(),
        ]
    )

    def fake_post(url, *, data=None, headers=None, timeout=None, **kwargs):
        del headers, timeout, kwargs
        posted.append((url, json_numpy.loads(data)))
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    client = EnactiveServerClient("http://policy:10000/act")
    observation = {
        "assignment_id": "assignment-1",
        "env_id": "env-1",
        "episode_id": "episode-1",
        "step_id": 0,
    }

    client.act(observation)
    client.end_episode(
        termination_kind="model_stop",
        observation=observation,
    )

    terminal_posts = [item for item in posted if item[0].endswith("/episode_end")]
    assert len(terminal_posts) == 2
    assert terminal_posts[0] == terminal_posts[1]
    assert client._active_identity is None


def test_ue_client_normalizes_base64_depth_before_canonical_server() -> None:
    depth_mm = np.array([[0, 250], [1250, 65535]], dtype=np.uint16)
    ok, encoded = cv2.imencode(".png", depth_mm)
    assert ok
    depth_png = base64.b64encode(encoded.tobytes()).decode("ascii")

    client = object.__new__(UESimulatorClient)
    prepared = client.prepare_observation_for_act(
        {
            "image": encode_image(np.zeros((2, 2, 3), dtype=np.uint8)),
            "depth": depth_png,
            "state_xyzyaw": [0.0, 0.0, 0.88, 0.0],
            "instruction": "Move forward.",
        }
    )

    assert isinstance(prepared["depth"], np.ndarray)
    assert prepared["depth"].dtype == np.float32
    np.testing.assert_allclose(
        prepared["depth"],
        [[0.0, 0.25], [1.25, 65.535]],
        rtol=1e-6,
    )
    parsed = CanonicalAdapter(debug_dir_fallback=Path("/tmp")).parse_request({"observation": prepared})
    np.testing.assert_allclose(parsed.depth, prepared["depth"])


def test_canonical_server_rejects_encoded_depth_without_echoing_payload() -> None:
    with pytest.raises(ValueError, match="client-normalized numeric array") as exc_info:
        CanonicalAdapter(debug_dir_fallback=Path("/tmp")).parse_request(
            {
                "observation": {
                    "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                    "depth": "iVBORw0KGgo" + "x" * 1000,
                    "state_xyzyaw": [0.0, 0.0, 0.88, 0.0],
                }
            }
        )
    assert "xxxxx" not in str(exc_info.value)


def test_segment_scheduler_requires_ack_capability_for_every_transport() -> None:
    with pytest.raises(ValueError, match="control_protocols"):
        validate_segment_replan_capability({}, scheduler="segment")
    with pytest.raises(ValueError, match="control_protocols"):
        validate_segment_replan_capability(
            {
                "client_capabilities": {
                    "action_transports": ["chunk"],
                    "execution_semantics": ["canonical_relative_v1"],
                }
            },
            scheduler="segment",
        )

    validate_segment_replan_capability(
        {
            "client_capabilities": canonical_continuous_client_capabilities(),
        },
        scheduler="segment",
    )
    validate_segment_replan_capability({}, scheduler="off")


def test_python_client_rejects_empty_replan_token() -> None:
    with pytest.raises(ValueError, match="non-empty token"):
        _replan_ack(
            {
                "replan_required": True,
                "control_event": {
                    "type": "high_policy_replan",
                    "token": "",
                },
            }
        )


@pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out")
def test_habitat_dagger_corrections_and_ue_teacher_chunk_contract_remain_valid() -> None:
    validate_dagger_backend(
        enabled=True,
        execute_corrections=True,
        supports_oracle_goal=HabitatAdapter.supports_oracle_goal,
        simulator_name="habitat",
    )

    teacher_chunk = _chunk() * 2.0
    selected = select_continuous_action_response(
        enabled=True,
        model_action_chunk=_chunk(),
        trajectory_representation="step_delta",
        low_policy_mode="model",
        student_execute_horizon=1,
        nominal_execute_horizon=8,
        wants_stop=False,
        dagger_record={
            "execute_teacher": True,
            "teacher_wants_stop": False,
            "teacher_execute_horizon": 8,
            "execute_teacher_action_chunk": teacher_chunk,
        },
    )
    response = UEAdapter(debug_dir_fallback=Path("/tmp")).action_response(
        SimulatorActionPlan(
            wants_stop=False,
            action_chunk=selected.chunk,
            execute_horizon=selected.execute_horizon,
            trajectory_representation=selected.trajectory_representation,
            action_transport="chunk",
        )
    )

    assert response["schema_version"] == 2
    assert response["chunk_execute_horizon"] == 8
    np.testing.assert_allclose(response["continuous_action"], teacher_chunk)


def test_deploy_client_retries_only_the_same_replan_ack_payload(monkeypatch) -> None:
    class _Response:
        def __init__(self, payload):
            self.text = json_numpy.dumps(payload)

        def raise_for_status(self):
            return None

    calls = []
    outcomes = iter(
        [
            _Response(
                {
                    "replan_required": True,
                    "control_event": {
                        "type": "high_policy_replan",
                        "token": "segment-9",
                    },
                }
            ),
            requests.ConnectionError("response lost"),
            _Response(
                {
                    "stop": False,
                    "high_policy_plan_id": "plan-9",
                    "continuous_action": _chunk().tolist(),
                }
            ),
        ]
    )

    def fake_post(url, data, headers, timeout):
        del url, headers, timeout
        calls.append(json_numpy.loads(data))
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    result = EnactiveServerClient("http://policy/act").act(
        {
            "assignment_id": "assignment-1",
            "env_id": "env-1",
            "episode_id": "episode-1",
            "step_id": 4,
        }
    )

    assert result["high_policy_plan_id"] == "plan-9"
    assert len(calls) == 3
    assert calls[0]["observation"]["request_sequence"] == 0
    assert calls[0]["observation"]["step_id"] == 4
    assert calls[1]["observation"]["request_sequence"] == 1
    assert calls[1]["observation"]["step_id"] == 4
    assert calls[1] == calls[2]
    assert calls[1]["observation"]["control_event"] == {
        "type": "high_policy_replan_ack",
        "token": "segment-9",
    }


def test_deploy_client_does_not_retry_ordinary_motion_request(monkeypatch) -> None:
    calls = 0

    def fake_post(*args, **kwargs):
        nonlocal calls
        del args, kwargs
        calls += 1
        raise requests.ConnectionError("ordinary request is not idempotent")

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    with pytest.raises(requests.ConnectionError):
        EnactiveServerClient("http://policy/act").act({"step_id": 4})
    assert calls == 1


@pytest.mark.parametrize("status_code", [404, 503])
def test_deploy_client_health_rejects_unsuccessful_responses(monkeypatch, status_code) -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = b'{"status":"ok","action_chunking_modes":["sync"]}'
    monkeypatch.setattr("enactive.runtime.client.policy.requests.get", lambda *_args, **_kwargs: response)
    client = EnactiveServerClient("http://testserver/act")

    assert client.health_status() == (True, "HTTP 200")
    good_status = client.runtime_status()
    response.status_code = status_code
    response._content = b'{"detail":"unavailable"}'

    assert not client.health()
    assert client.health_status() == (False, f"HTTP {status_code}")
    assert client.runtime_status() == good_status


def test_deploy_client_zero_timeout_keeps_connect_deadline_but_waits_for_act_response(
    monkeypatch,
) -> None:
    observed_timeout = None

    class _Response:
        text = json_numpy.dumps({"stop": False, "continuous_action": _chunk().tolist()})

        def raise_for_status(self) -> None:
            return None

    def fake_post(*args, **kwargs):
        nonlocal observed_timeout
        del args
        observed_timeout = kwargs["timeout"]
        return _Response()

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)

    result = EnactiveServerClient("http://policy/act", timeout=0).act({"step_id": 4})

    assert result["stop"] is False
    assert observed_timeout == (10.0, None)


def test_deploy_client_polls_bounded_high_policy_progress_during_act(monkeypatch) -> None:
    polled = threading.Event()
    projected = threading.Event()
    updates: list[dict] = []

    class _HealthResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "high_policy_event_episode_id": "episode-1",
                "high_policy_events": [{"sequence": 1, "kind": "tool_call", "name": "back_project"}],
                "high_policy_live_output_active": True,
                "high_policy_live_output": "摘要：正在定位",
                "high_policy_live_output_round": 2,
            }

    class _ActResponse:
        text = json_numpy.dumps(
            {
                "stop": False,
                "continuous_action": _chunk().tolist(),
            }
        )

        def raise_for_status(self) -> None:
            return None

    def fake_get(*args, **kwargs):
        del args, kwargs
        polled.set()
        return _HealthResponse()

    def fake_post(*args, **kwargs):
        del args, kwargs
        assert projected.wait(timeout=1.0)
        return _ActResponse()

    def record_progress(progress: dict) -> None:
        updates.append(progress)
        if progress.get("high_policy_live_output_active"):
            projected.set()

    monkeypatch.setattr("enactive.runtime.client.policy.requests.get", fake_get)
    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    client = EnactiveServerClient("http://policy/act")
    client.set_progress_callback(record_progress)

    result = client.act({"step_id": 4})

    assert result["stop"] is False
    assert updates[-1]["high_policy_event_episode_id"] == "episode-1"
    assert updates[-1]["high_policy_events"][0]["name"] == "back_project"
    assert any(update["high_policy_live_output"] == "摘要：正在定位" for update in updates)
    assert updates[-1]["high_policy_live_output_active"] is False
    assert updates[-1]["high_policy_live_output"] == ""


def test_deploy_client_surfaces_server_error_detail(monkeypatch) -> None:
    response = requests.Response()
    response.status_code = 422
    response.url = "http://policy/act"
    response._content = b'{"detail":{"error":"observation.depth must be client-normalized"}}'
    monkeypatch.setattr(
        "enactive.runtime.client.policy.requests.post",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(requests.HTTPError, match="client-normalized"):
        EnactiveServerClient("http://policy/act").act({"step_id": 4})


def test_realworld_stop_requires_an_explicit_model_verdict() -> None:
    assert policy_response_is_stop({"stop": True}) is True
    assert policy_response_is_stop({"stop": False}) is False

    with pytest.raises(PolicyServerProtocolError, match="explicit boolean stop"):
        policy_response_is_stop({})
    with pytest.raises(PolicyServerProtocolError, match="must be boolean"):
        policy_response_is_stop({"stop": "false"})


@pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out")
def test_simulator_adapters_receive_client_trajectory_and_artifact_context() -> None:
    trajectory = [[0.0, 0.0, 0.0], [1.0, 0.5, 90.0]]
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    common = {
        "instruction": "Turn left at the shelf.",
        "episode_id": "episode-1",
        "scene_id": "scene-1",
        "step_id": 1,
        "task_type": "vln",
        "split": "val_seen",
        "client_trajectory_xyyaw_m": trajectory,
    }
    habitat = HabitatAdapter(debug_dir_fallback=Path("/tmp")).parse_request(
        {
            "observation": {
                **common,
                "rgb": rgb,
                "rgb_views": {
                    "front": rgb,
                    "left": rgb + 1,
                    "right": rgb + 2,
                    "rear": rgb + 3,
                },
                "gps": [1.0, -0.5],
                "yaw": np.deg2rad(90.0),
                "camera_height": 0.88,
            }
        }
    )
    ue = UEAdapter(debug_dir_fallback=Path("/tmp")).parse_request(
        {
            "observation": {
                **common,
                "image": encode_image(np.zeros((4, 6, 3), dtype=np.uint8)),
                "pos_xyz_cm": [100.0, -50.0, 88.0],
                "yaw_deg": -90.0,
            }
        }
    )

    for observation in (habitat, ue):
        assert observation.task_type == "vln"
        assert observation.split == "val_seen"
        np.testing.assert_allclose(observation.client_trajectory_xyyaw, trajectory)


@pytest.mark.skipif(not HAS_NAVBENCH_SOURCE, reason="private NavBench submodule is not checked out")
def test_ue_adapter_converts_navbench_native_trajectory_to_model_frame() -> None:
    adapter = UEAdapter(debug_dir_fallback=Path("/tmp"))
    observation = adapter.parse_request(
        {
            "observation": {
                "instruction": "Find the shelf.",
                "episode_id": "episode-ue-1",
                "step_id": 0,
                "task_type": "objectnav",
                "split": "val_seen",
                "image": encode_image(np.zeros((4, 6, 3), dtype=np.uint8)),
                "pos_xyz_cm": [100.0, -50.0, 88.0],
                "yaw_deg": -90.0,
                "metrics": {
                    "actual_pose_trajectory_xyzyaw_cm_deg": [
                        [100.0, -50.0, 88.0, -90.0],
                        [125.0, -75.0, 88.0, -75.0],
                    ]
                },
            }
        }
    )

    np.testing.assert_allclose(
        observation.client_trajectory_xyyaw,
        [[0.0, 0.0, 90.0], [0.25, 0.25, 75.0]],
    )

    terminal = adapter.parse_episode_end_trajectory(
        {
            "actual_pose_trajectory_xyzyaw_cm_deg": [
                [100.0, -50.0, 88.0, -90.0],
                [150.0, -100.0, 88.0, -60.0],
            ]
        }
    )
    np.testing.assert_allclose(
        terminal,
        [[0.0, 0.0, 90.0], [0.5, 0.5, 60.0]],
    )


@pytest.mark.parametrize("actions", [[], [0]])
def test_deploy_client_rejects_missing_stop_verdict(
    monkeypatch, actions,
) -> None:
    class _Response:
        text = json_numpy.dumps({"actions": actions})

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "enactive.runtime.client.policy.requests.post",
        lambda *args, **kwargs: _Response(),
    )

    with pytest.raises(PolicyServerProtocolError, match="explicit boolean stop"):
        EnactiveServerClient("http://policy/act").act({"step_id": 4})


def test_deploy_client_rejects_explicit_non_stop_without_motion(monkeypatch) -> None:
    class _Response:
        text = json_numpy.dumps({"stop": False, "actions": []})

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "enactive.runtime.client.policy.requests.post",
        lambda *args, **kwargs: _Response(),
    )

    with pytest.raises(PolicyServerProtocolError, match="executable action"):
        EnactiveServerClient("http://policy/act").act({"step_id": 4})


@pytest.mark.parametrize("state", [None, [0, 1, 2], [[0, 1, 2, 3]], [0, 1, 2, float("nan")], [0, float("inf"), 2, 3], [0, 1, 2, "invalid"]])
def test_canonical_pose_rejects_invalid_vectors_without_scalar_fallback(state):
    observation = {"state_xyzyaw": state, "x": 0, "y": 0, "z": 1.25, "yaw": 0}
    with pytest.raises(ValueError, match="finite.*vector"):
        CanonicalAdapter._parse_state_xyzyaw(observation)


def test_teacher_execution_requires_explicit_stop_and_does_not_follow_label_keys():
    from enactive.runtime.inference.navigation.action_execution import select_discrete_teacher_actions

    student = np.array([[0.25, 0.0, 0.0, 0.0]], dtype=np.float32)
    kwargs = dict(enabled=True, model_action_chunk=student, trajectory_representation="step_delta",
                  low_policy_mode="model", student_execute_horizon=1, nominal_execute_horizon=1,
                  wants_stop=False)
    # Label or execution-list presence alone never authorizes a correction.
    for record in ({"teacher_action_chunk": [[9.0, 0.0, 0.0, 0.0]]},
                   {"execute_teacher_actions": [0]},
                   {"execute_teacher": False, "execute_teacher_actions": [0]}):
        selected = select_continuous_action_response(**kwargs, dagger_record=record)
        np.testing.assert_array_equal(selected.chunk, student)
    with pytest.raises(KeyError, match="teacher_wants_stop"):
        select_discrete_teacher_actions(dagger_record={"execute_teacher_actions": [0]}, nominal_execute_horizon=1)
    with pytest.raises(KeyError, match="teacher_wants_stop"):
        select_continuous_action_response(**kwargs, dagger_record={"execute_teacher": True, "execute_teacher_actions": [0]})
    selected = select_continuous_action_response(
        **kwargs, dagger_record={"execute_teacher": True, "teacher_wants_stop": True})
    assert selected.chunk is None
