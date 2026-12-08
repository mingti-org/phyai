from __future__ import annotations

from types import SimpleNamespace

import pytest

from enactive.runtime.inference.navigation.request_protocol import (
    SimulatorRequestPreparationError,
    prepare_simulator_request,
    resolve_request_stop_gate,
)
from enactive.runtime.inference.navigation.prompting import compose_prompt_context
from enactive.runtime.inference.navigation.stop_gate import StopGateConfig
from enactive.runtime.inference.navigation.goal_text import parse_online_local_goal
from enactive.runtime.simulator.continuous import canonical_continuous_client_capabilities


class _FakeSimulator:
    action_transport = "discrete"
    supported_action_transports = ("chunk", "discrete")

    def parse_request(self, req_data):
        observation = req_data.get("observation", {})
        return SimpleNamespace(
            raw=observation,
            step_id=observation.get("step_id"),
        )


def test_prepare_simulator_request_normalizes_transport_and_execution_report() -> None:
    prepared = prepare_simulator_request(
        {
            "observation": {
                "step_id": 3,
                "executed_actions": [1, 2],
                "client_capabilities": canonical_continuous_client_capabilities(),
            }
        },
        simulator=_FakeSimulator(),
        high_policy_scheduler="off",
    )

    assert prepared.action_transport == "chunk"
    assert prepared.reported_executed_actions == [1, 2]


@pytest.mark.parametrize("capabilities", [None, {}, {"action_transports": ["chunk"]}])
def test_chunk_request_requires_explicit_execution_capability(capabilities):
    from enactive.runtime.simulator.canonical import CanonicalAdapter
    from pathlib import Path

    observation = {} if capabilities is None else {"client_capabilities": capabilities}
    with pytest.raises(SimulatorRequestPreparationError, match="client_capabilities|execution_semantics"):
        prepare_simulator_request(
            {"observation": observation},
            simulator=CanonicalAdapter(debug_dir_fallback=Path("/tmp")),
            high_policy_scheduler="off",
        )


@pytest.mark.parametrize("name", ["", "generic", "unified", "enactive"])
def test_simulator_registry_rejects_retired_adapter_names(name, tmp_path):
    from enactive.runtime.simulator import create_simulator_adapter

    with pytest.raises(ValueError, match="Unknown simulator adapter"):
        create_simulator_adapter(name, debug_dir_fallback=tmp_path)
    assert create_simulator_adapter("canonical", debug_dir_fallback=tmp_path).name == "canonical"


def test_prepare_error_preserves_the_selected_transport() -> None:
    with pytest.raises(SimulatorRequestPreparationError) as exc_info:
        prepare_simulator_request(
            {
                "observation": {
                    "executed_actions": "invalid",
                    "client_capabilities": canonical_continuous_client_capabilities(),
                }
            },
            simulator=_FakeSimulator(),
            high_policy_scheduler="off",
        )
    assert exc_info.value.action_transport == "chunk"


@pytest.mark.parametrize("backend", ["hm3d", "ovon", "habitat"])
def test_native_student_step_capability_crosses_client_request(backend):
    from enactive.runtime.simulator.hm3d import HM3DSimulatorClient
    from enactive.runtime.simulator.ovon import OVONSimulatorClient
    from enactive.runtime.simulator.habitat import HabitatSimulatorClient

    client_class = {"hm3d": HM3DSimulatorClient, "ovon": OVONSimulatorClient,
                    "habitat": HabitatSimulatorClient}[backend]
    client = client_class.__new__(client_class)
    client.chunk_execute_horizon = 8
    observation = client.prepare_observation_for_act({"backend": "unrelated", "depth": [1.0]})
    prepared = prepare_simulator_request(
        {"observation": observation}, simulator=_FakeSimulator(),
        high_policy_scheduler="off",
    )
    assert prepared.native_step_student is (backend != "habitat")
    assert prepared.action_transport == "chunk"


def test_request_stop_gate_clamps_override_and_applies_segment_policy() -> None:
    base = StopGateConfig(max_endpoint_dist_m=0.25, progress_force_stop=True)
    sim_obs = SimpleNamespace(raw={"stop_endpoint_threshold_m": 4.0})

    config, threshold, source = resolve_request_stop_gate(
        sim_obs,
        base_config=base,
        scheduler="segment",
    )

    assert threshold == 1.0
    assert source == "observation.stop_endpoint_threshold_m"
    assert config.max_endpoint_dist_m == 1.0
    assert not config.progress_force_stop
    assert base.max_endpoint_dist_m == 0.25


@pytest.mark.parametrize("value", ["false", 1, None])
def test_native_step_capability_rejects_non_boolean_values(value):
    capabilities = canonical_continuous_client_capabilities()
    capabilities["native_step_student"] = value
    with pytest.raises(SimulatorRequestPreparationError, match="must be a boolean"):
        prepare_simulator_request(
            {"observation": {"client_capabilities": capabilities}},
            simulator=_FakeSimulator(), high_policy_scheduler="off",
        )


def test_objectnav_stop_override_does_not_leak_to_other_backends() -> None:
    from enactive.runtime.inference.navigation.action_execution import trajectory_endpoint_requests_stop

    base = StopGateConfig(max_endpoint_dist_m=0.25)
    for backend, tolerance in (("hm3d", 7.5), ("ovon", 15.0), ("habitat", 7.5), ("evtbench", 0.001)):
        raw = {"backend": backend}
        if backend in {"hm3d", "ovon"}:
            raw["stop_endpoint_threshold_m"] = 0.1
        config, threshold, _ = resolve_request_stop_gate(
            SimpleNamespace(raw=raw), base_config=base, scheduler="off"
        )
        assert threshold == (0.1 if backend in {"hm3d", "ovon"} else 0.25)
        assert base.max_endpoint_dist_m == 0.25
        assert trajectory_endpoint_requests_stop(
            0.18, 0.0, motion_yaw_tolerance_deg=tolerance, preserve_net_yaw=True, threshold_m=threshold
        ) == (backend not in {"hm3d", "ovon"})
        assert trajectory_endpoint_requests_stop(
            0.09, 0.0, motion_yaw_tolerance_deg=tolerance, preserve_net_yaw=True, threshold_m=threshold
        )
        assert not trajectory_endpoint_requests_stop(
            0.09, 30.0, motion_yaw_tolerance_deg=tolerance, preserve_net_yaw=True, threshold_m=threshold
        )


def test_online_goal_parser_keeps_forward_left_up_sign_convention() -> None:
    goal = parse_online_local_goal(
        "forward: 120 cm backward; lateral: 30 cm right; up: 5 cm down"
    )
    assert goal is not None
    assert goal.xy == (-1.2, -0.3)
    assert goal.up_m == -0.05


def test_high_policy_prompt_context_uses_one_composition_contract() -> None:
    high_policy = SimpleNamespace(to_prompt_context=lambda **_: "turn left at the chair")
    appended = compose_prompt_context(
        "go to the table",
        "progress",
        high_policy,
        instruction_mode="append",
    )
    assert appended.effective_instruction == "go to the table\nturn left at the chair"
    assert appended.summary_context == "progress"

    contextual = compose_prompt_context(
        "go to the table",
        "progress",
        high_policy,
        instruction_mode="context",
    )
    assert contextual.effective_instruction == "go to the table"
    assert contextual.summary_context == "progress\n\nturn left at the chair"


@pytest.mark.parametrize("backend", ["habitat", "hm3d", "ovon", "insight", "evtbench", "ue", "new_backend"])
def test_native_yaw_contract_does_not_depend_on_backend_name(backend):
    from enactive.runtime.simulator.base import navigation_stop_policy

    assert navigation_stop_policy({"backend": backend, "motion_yaw_tolerance_deg": 2.5}) == (2.5, True)
    assert navigation_stop_policy({"backend": backend}) == (None, False)


@pytest.mark.parametrize("value", [None, True, "5", 0, -1, float("nan"), float("inf"), 180])
def test_native_yaw_contract_rejects_invalid_declared_values(value):
    from enactive.runtime.simulator.base import navigation_stop_policy

    with pytest.raises(ValueError, match="motion_yaw_tolerance_deg"):
        navigation_stop_policy({"motion_yaw_tolerance_deg": value})


def test_bad_native_yaw_is_rejected_during_request_preparation():
    with pytest.raises(SimulatorRequestPreparationError, match="motion_yaw_tolerance_deg"):
        prepare_simulator_request(
            {"observation": {"client_capabilities": canonical_continuous_client_capabilities(),
                             "motion_yaw_tolerance_deg": None}},
            simulator=_FakeSimulator(), high_policy_scheduler="off",
        )


@pytest.mark.parametrize("value", [None, True, "0.2", [], [0.2], float("nan"), float("inf")])
def test_stop_threshold_rejects_malformed_override(value):
    with pytest.raises(ValueError, match="stop_endpoint_threshold_m must be a finite number"):
        resolve_request_stop_gate(
            SimpleNamespace(raw={"stop_endpoint_threshold_m": value}),
            base_config=StopGateConfig(max_endpoint_dist_m=0.25), scheduler="off",
        )


@pytest.mark.parametrize("name", ["stop_max_endpoint_dist_m", "stop_threshold_m"])
def test_retired_stop_threshold_names_do_not_control_execution(name):
    _, threshold, source = resolve_request_stop_gate(
        SimpleNamespace(raw={name: 0.75}),
        base_config=StopGateConfig(max_endpoint_dist_m=0.25), scheduler="off",
    )
    assert (threshold, source) == (0.25, "env_default")
