from __future__ import annotations

import argparse
import asyncio
import base64
from collections import OrderedDict, UserDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import copy
import dataclasses
import json
from io import BytesIO
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import json_numpy
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from cli.commands.launch import add_server_args
from enactive.runtime.inference.common.openai_responses import (
    ResponsesClientConfig,
    ResponsesRequestError,
    ResponsesTransientError,
)
from enactive.runtime.inference.manipulation.high_policy.config import (
    CodexHarnessConfig,
    ManipulationHighPolicyConfig,
)
from enactive.runtime.inference.manipulation.high_policy.contract import (
    ARM_ANALYTIC_PRIMITIVES,
    ManipulationHighPolicyInput,
    ManipulationHighPolicyOutput,
)
from enactive.runtime.inference.manipulation.high_policy.registry import (
    build_manipulation_high_policy,
    registered_manipulation_high_policy_modes,
)
from enactive.runtime.inference.navigation.high_policy.registry import registered_high_policy_modes
from enactive.runtime.inference.manipulation.handler import (
    ManipulationPolicyHandler,
    ManipulationRequestCancelled,
    ManipulationSessionConflict,
    create_manipulation_policy_app,
)
from enactive.runtime.inference.manipulation.server_config import ManipulationServerConfig
from enactive.runtime.inference.manipulation.high_policy.codex_harness import CodexHarnessHighPolicy
from enactive.runtime.inference.manipulation.high_policy.codex_harness.prompt import (
    VLA_DOUBLED_DEFAULT_CHUNKS,
    initial_user_prompt,
    observation_prompt,
    system_prompt,
    tools_for,
)
from enactive.runtime.inference.manipulation.high_policy.codex_harness.sam3 import (
    LocalSam3Runtime,
    Sam3Segment,
)
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.mujoco.libero_profile import LIBERO_SPATIAL_GUIDANCE
from enactive.runtime.simulator.mujoco.client import build_simulator_client as build_mujoco_client


@pytest.fixture(autouse=True)
def _isolate_harness_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep default harness artifacts and memory inside each test's directory."""
    monkeypatch.chdir(tmp_path)


def _response(name: str, arguments: dict) -> dict:
    return {
        "tool_calls": [
            {
                "name": name,
                "call_id": f"call-{name}",
                "arguments": arguments,
            }
        ]
    }


def _planner_input(
    *,
    success: bool = False,
    step_id: int = 0,
    eef_z: float = 1.10,
    gripper_qpos: float = 0.04,
    last_result: dict | None = None,
    instruction: str = "put the bowl on the plate",
    calibrated_wrist: bool = False,
    high_resolution: bool = False,
    benchmark_seed: int = 0,
) -> ManipulationHighPolicyInput:
    proprio = np.zeros(8, dtype=np.float32)
    proprio[2] = eef_z
    proprio[-2:] = gripper_qpos
    planner_input = ManipulationHighPolicyInput(
        episode_id="libero_goal:task-00:trial-00",
        scene_id="libero_goal/task_00",
        step_id=step_id,
        instruction=instruction,
        rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        rgb_views={"base": np.zeros((8, 8, 3), dtype=np.uint8)},
        proprio_state=proprio,
        task_success=success,
        supported_primitives=("move_to", "release"),
        last_primitive_result=dict(last_result or {}),
        depth_m=np.ones((8, 8), dtype=np.float32),
        camera_to_world=np.eye(4, dtype=np.float64),
        metadata={
            "eef_poses": {"left": {"position_xyz": proprio[:3].tolist(),
                "quaternion_xyzw": [0., 0., 0., 1.], "frame": "mujoco_world",
                "gripper_opening_m": 2. * gripper_qpos}},
            "geometry_frame": "mujoco_world",
            "manipulation_capabilities": {"arms": ["left"], "dual_arm": False, "mobile_base": False, "grasp_macros": True},
            "proprio_schema": ["eef_x", "eef_y", "eef_z", "axis_angle_x", "axis_angle_y", "axis_angle_z", "left_gripper_qpos", "right_gripper_qpos"],
            "task_memory_key": "libero_goal_task_00",
            "benchmark_suite": "libero_10_task",
            "benchmark_task_id": 0,
            "benchmark_seed": benchmark_seed,
            "perception_resolution": 1024,
            "high_policy_spatial_guidance": LIBERO_SPATIAL_GUIDANCE,
        },
    )
    if calibrated_wrist:
        planner_input.rgb_views["left_wrist"] = np.zeros((8, 8, 3), dtype=np.uint8)
        planner_input.depth_views["left_wrist"] = np.ones((8, 8), dtype=np.float32)
        planner_input.camera_to_world_views["left_wrist"] = np.eye(4, dtype=np.float64)
    if high_resolution:
        for name in ("agentview_high", "wrist_high"):
            planner_input.rgb_views[name] = np.zeros((8, 8, 3), dtype=np.uint8)
            planner_input.depth_views[name] = np.ones((8, 8), dtype=np.float32)
            planner_input.camera_to_world_views[name] = np.eye(4, dtype=np.float64)
    return planner_input


def _planner(
    tmp_path: Path,
    responses: list[dict],
    *,
    strict: bool = True,
    sam3_checkpoint: str = "",
    vla_pick_contract: str = "memory_guided",
) -> CodexHarnessHighPolicy:
    replay = tmp_path / "responses.json"
    replay.write_text(json.dumps({"responses": responses}), encoding="utf-8")
    return CodexHarnessHighPolicy(
        CodexHarnessConfig(
            response_path=str(replay),
            task_memory_dir=str(tmp_path / "task_memory"),
            global_memory_path=str(tmp_path / "global_memory.jsonl"),
            artifact_dir=str(tmp_path / "agent_artifacts"),
            learn_memory=True,
            sam3_checkpoint=sam3_checkpoint,
            vla_pick_contract=vla_pick_contract,
            strict=strict,
        ),
        client_config=ResponsesClientConfig(),
    )


@pytest.mark.parametrize("high_resolution", [False, True])
def test_harness_camera_images_keep_base_wrist_roles_at_both_resolutions(
    tmp_path, monkeypatch, high_resolution,
) -> None:
    captured = []

    def post_responses_tools(**kwargs):
        captured.append(kwargs["input_items"])
        return {"id": "camera-response", "output": [{
            "type": "function_call", "call_id": "release-1", "name": "release", "arguments": "{}",
        }]}

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", strict=True, learn_memory=False,
                           artifact_dir=str(tmp_path), task_memory_dir=str(tmp_path / "memory"),
                           global_memory_path=str(tmp_path / "global.jsonl")),
        client_config=ResponsesClientConfig(responses_base_url="https://example.test", api_key="test"),
    )
    observation = _planner_input(calibrated_wrist=True, high_resolution=high_resolution)
    rows, cols, channels = np.indices((8, 8, 3))
    for index, name in enumerate(observation.rgb_views):
        observation.rgb_views[name] = (rows * 13 + cols * 3 + channels * 29 + index * 61).astype(np.uint8)
    observation.rgb = observation.rgb_views["base"]
    planner.plan(observation)
    images = [
        part["image_url"] for item in captured[0] if item.get("role") == "user"
        for part in item["content"] if part["type"] == "input_image"
    ]
    expected_names = ("agentview_high", "wrist_high") if high_resolution else ("base", "left_wrist")
    assert len(images) == len(expected_names)
    for url, name in zip(images, expected_names, strict=True):
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            np.testing.assert_array_equal(image, observation.rgb_views[name])


def test_codex_harness_configuration_uses_one_high_policy_yaml() -> None:
    parser = argparse.ArgumentParser()
    add_server_args(parser)

    defaults = parser.parse_args(["checkpoint"])
    explicit = parser.parse_args(
        [
            "checkpoint",
            "--high-policy",
            "codex_harness",
            "--high-policy-config",
            "scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml",
        ]
    )
    config_path = (
        Path(__file__).resolve().parents[2] / "scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml"
    )
    resolved = ManipulationHighPolicyConfig.from_yaml(config_path)

    assert CodexHarnessConfig().progress_timeout_s == 300.0
    assert CodexHarnessConfig().summary_stall_timeout_s == 120.0
    assert CodexHarnessConfig().max_stalled_tool_rounds == 3
    assert CodexHarnessConfig().response_retries == 2
    assert CodexHarnessConfig().response_retry_base_delay_s == 5.0
    assert CodexHarnessConfig().response_retry_max_delay_s == 30.0
    assert defaults.high_policy is None
    assert defaults.high_policy_config is None
    assert explicit.high_policy == "codex_harness"
    assert explicit.high_policy_config.endswith("manipulation__codex_harness_libero_pro.yaml")
    assert resolved.mode == "codex_harness"
    assert resolved.codex_harness.progress_timeout_s == 300.0
    assert resolved.codex_harness.summary_stall_timeout_s == 120.0
    assert resolved.codex_harness.response_retry_base_delay_s == 5.0
    assert resolved.codex_harness.response_retry_max_delay_s == 30.0
    assert resolved.codex_harness.sam3_checkpoint == "checkpoints/sam3/sam3.pt"
    assert resolved.codex_harness.sam3_device == "cuda"
    assert resolved.codex_harness.vla_pick_contract == "grasp_only"
    assert resolved.codex_harness.reference_memory_dir == ""
    assert resolved.codex_harness.artifact_dir == "outputs/eval/harness-vla/agent-artifacts"
    assert resolved.codex_harness.learn_memory is False
    assert not any(
        option.startswith("--manipulation-high-policy-")
        for action in parser._actions
        for option in action.option_strings
    )
    high_policy_action = next(action for action in parser._actions if action.dest == "high_policy")
    assert tuple(high_policy_action.choices) == (
        "off",
        *sorted({*registered_high_policy_modes(), *registered_manipulation_high_policy_modes()}),
    )


def test_configured_harness_ignores_ambient_openai_key_and_allows_dedicated_override(
    monkeypatch,
) -> None:
    config_path = (
        Path(__file__).resolve().parents[2] / "scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml"
    )
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", "checkpoint")
    monkeypatch.setenv("ENACTIVE_SIM_INFERENCE_RUNTIME", "runtime.yaml")
    monkeypatch.setenv("ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG", str(config_path))
    monkeypatch.delenv("ENACTIVE_MANIPULATION_HIGH_POLICY", raising=False)
    monkeypatch.delenv("ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-shell-key")

    config = ManipulationServerConfig.from_env()

    assert config.high_policy.client.api_key == ""

    monkeypatch.setenv("ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY", "dedicated-key")
    overridden = ManipulationServerConfig.from_env()

    assert overridden.high_policy.client.api_key == "dedicated-key"


@pytest.mark.parametrize("recipe,tool_contract", [
    ("manipulation__codex_harness_libero_pro.yaml", "macros"),
    ("manipulation__codex_harness_single_chunk.yaml", "single_chunk"),
])
def test_harness_registry_constructs_each_shipped_recipe(monkeypatch, recipe, tool_contract):
    from enactive.runtime.inference.manipulation.high_policy.codex_harness import policy, session

    config_path = Path(__file__).resolve().parents[2] / "scripts/configs/high_policy" / recipe
    config = ManipulationHighPolicyConfig.from_yaml(config_path)
    perception = Mock(return_value=object())
    endpoint = Mock(return_value=("https://fixture.test/responses", config.codex_harness.model, "fixture"))
    response = _response("finish", {"success": False})
    transport = Mock(return_value=response)
    monkeypatch.setattr(policy, "LocalSam3Runtime", perception)
    monkeypatch.setattr(session, "resolve_endpoint_model_key", endpoint)
    monkeypatch.setattr(session, "post_responses_tools", transport)

    planner = build_manipulation_high_policy(config)
    assert isinstance(planner, CodexHarnessHighPolicy)
    assert planner.config.vla_tool_contract == tool_contract
    assert planner._response("fixture", [], [], planner_round=1, cancel_event=None) == response
    perception.assert_called_once_with(config.codex_harness.sam3_checkpoint, device=config.codex_harness.sam3_device)
    endpoint.assert_called_once_with(config.codex_harness.model, config.client)
    assert transport.call_args.kwargs["max_output_tokens"] == config.codex_harness.max_output_tokens

    assert build_manipulation_high_policy(
        ManipulationHighPolicyConfig.from_yaml(config_path, provider_override="off"),
    ) is None
    assert perception.call_count == transport.call_count == 1


def test_codex_harness_retries_transient_responses_stream_error(
    monkeypatch,
) -> None:
    attempts = 0
    observed_kwargs: list[dict] = []

    def post_responses_tools(**kwargs):
        nonlocal attempts
        observed_kwargs.append(dict(kwargs))
        attempts += 1
        if attempts == 1:
            raise ResponsesTransientError("stream_read_error")
        return _response(
            "move_to",
            {
                "xyz": [0.1, 0.2, 0.3],
                "gripper": -1.0,
                "max_steps": 40,
                "target_yaw": None,
            },
        )

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.sleep",
        lambda _seconds: None,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            model="test-model",
            response_retries=2,
            strict=True,
        ),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    assert attempts == 2
    assert all(kwargs["parallel_tool_calls"] is False for kwargs in observed_kwargs)
    assert all(kwargs["reasoning_summary"] == "auto" for kwargs in observed_kwargs)
    assert all(callable(kwargs["stream_event_callback"]) for kwargs in observed_kwargs)
    assert all(kwargs["timeout_s"] <= 300.0 for kwargs in observed_kwargs)
    retry_events = [event for event in output.events if event["kind"] == "planner_retry"]
    assert len(retry_events) == 1
    assert retry_events[0]["status"] == "ok"
    assert "重试成功" in retry_events[0]["detail"]
    assert not [event for event in output.events if event["kind"] == "error"]


def test_codex_harness_uses_full_retry_budget_across_stream_and_http_errors(
    monkeypatch,
) -> None:
    attempts = 0

    def post_responses_tools(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ResponsesTransientError("stream_read_error")
        if attempts == 2:
            raise ResponsesTransientError("Responses HTTP 502 Bad Gateway")
        return _response(
            "move_to",
            {
                "xyz": [0.1, 0.2, 0.3],
                "gripper": -1.0,
                "max_steps": 40,
                "target_yaw": None,
            },
        )

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.sleep",
        lambda _seconds: None,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", response_retries=2, strict=True),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    assert attempts == 3
    retry_events = [event for event in output.events if event["kind"] == "planner_retry"]
    assert [event["status"] for event in retry_events] == ["error", "ok"]
    assert "Responses HTTP 502 Bad Gateway" in retry_events[0]["detail"]
    assert "第 2/2 次重试成功" in retry_events[1]["detail"]


def test_codex_harness_respects_retry_after_with_configured_cap(monkeypatch) -> None:
    attempts = 0
    delays: list[float] = []

    def post_responses_tools(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ResponsesTransientError(
                "Responses HTTP 503 Service Unavailable",
                status_code=503,
                request_id="request-503",
                retry_after_s=45.0,
            )
        return _response(
            "move_to",
            {
                "xyz": [0.1, 0.2, 0.3],
                "gripper": -1.0,
                "max_steps": 40,
                "target_yaw": None,
            },
        )

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.sleep",
        delays.append,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            model="test-model",
            response_retries=1,
            response_retry_base_delay_s=5.0,
            response_retry_max_delay_s=30.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    assert delays == [30.0]
    retry_event = next(event for event in output.events if event["kind"] == "planner_retry")
    assert retry_event["status"] == "ok"


def test_codex_harness_keeps_one_episode_conversation_with_real_instructions(
    monkeypatch,
) -> None:
    captured: list[dict] = []
    responses = iter(
        (
            {
                "id": "response-1",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "move_to",
                        "arguments": json.dumps(
                            {
                                "xyz": [0.1, 0.2, 0.3],
                                "gripper": -1.0,
                                "max_steps": 40,
                                "target_yaw": None,
                            }
                        ),
                    }
                ],
            },
            {
                "id": "response-2",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-2",
                        "name": "release",
                        "arguments": "{}",
                    }
                ],
            },
            {
                "id": "response-3",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-3",
                        "name": "move_to",
                        "arguments": json.dumps(
                            {
                                "xyz": [0.0, 0.0, 0.4],
                                "gripper": -1.0,
                                "max_steps": 40,
                                "target_yaw": None,
                            }
                        ),
                    }
                ],
            },
        )
    )

    def post_responses_tools(**kwargs):
        captured.append(
            {
                key: copy.deepcopy(value)
                for key, value in kwargs.items()
                if key not in {"stream_event_callback", "cancel_event"}
            }
        )
        return next(responses)

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", strict=True),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    first = planner.plan(_planner_input(step_id=0))
    second = planner.plan(
        _planner_input(
            step_id=1,
            last_result={"action": "move_to", "final_dist_m": 0.004, "converged": True},
        )
    )
    next_episode = dataclasses.replace(
        _planner_input(step_id=0),
        episode_id="libero_goal:task-00:trial-01",
    )
    third = planner.plan(next_episode)

    assert [first.action, second.action, third.action] == ["move_to", "release", "move_to"]
    assert len(captured) == 3
    assert all(call["instructions"] == captured[0]["instructions"] for call in captured)
    assert "ROLE AND EVALUATION" in captured[0]["instructions"]
    assert "put the bowl on the plate" not in captured[0]["instructions"]

    second_items = captured[1]["input_items"]
    second_user_texts = [
        part["text"]
        for item in second_items
        if item.get("role") == "user"
        for part in item.get("content", [])
        if part.get("type") == "input_text" and not part.get("text", "").startswith("Camera pixel frame:")
    ]
    assert len(second_user_texts) == 2
    assert second_user_texts[0].startswith("CELL\n")
    assert second_user_texts[0].count("Task-Specific Memory") == 1
    assert second_user_texts[1].startswith("OBSERVATION\n")
    assert "CELL\n" not in second_user_texts[1]
    call_index = next(i for i, item in enumerate(second_items) if item.get("call_id") == "call-1")
    result_index = next(
        i
        for i, item in enumerate(second_items)
        if item.get("type") == "function_call_output" and item.get("call_id") == "call-1"
    )
    latest_user_index = max(i for i, item in enumerate(second_items) if item.get("role") == "user")
    assert call_index < result_index < latest_user_index
    assert "final_dist_m" in second_items[result_index]["output"]

    reset_items = captured[2]["input_items"]
    assert len([item for item in reset_items if item.get("role") == "user"]) == 1
    assert not [item for item in reset_items if item.get("type") == "function_call_output"]
    assert "trial-01" in reset_items[0]["content"][0]["text"]


def test_codex_harness_retry_keeps_primitive_receipt_only_in_structured_history(monkeypatch) -> None:
    captured = []

    def post_responses_tools(**kwargs):
        captured.append(copy.deepcopy(kwargs["input_items"]))
        if len(captured) == 1:
            return _response("move_to", {"xyz": [0.1, 0.2, 0.3]})
        if len(captured) == 2:
            raise ResponsesTransientError("first handoff failed", status_code=503)
        return _response("vla_act", {"prompt": "Slide the bowl toward the plate."})

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", vla_tool_contract="single_chunk", strict=True, response_retries=0),
        client_config=ResponsesClientConfig(responses_url="http://127.0.0.1:9/v1/responses", api_key="test-key"),
    )
    initial = _planner_input(last_result={"action": "vla_act", "sequence": 0, "steps_used": 1})
    initial.metadata["request_id"] = "reset"
    assert planner.plan(initial).action == "move_to"
    assert "Recovered previous primitive result" in captured[0][-1]["content"][0]["text"]
    receipt = {"action": "move_to", "sequence": 1, "converged": False, "steps_used": 3}
    followup = _planner_input(step_id=3, last_result=receipt)
    followup.metadata["request_id"] = "move-receipt"
    with pytest.raises(ResponsesTransientError, match="first handoff failed"):
        planner.plan(followup)
    assert planner.plan(followup).action == "vla_act"
    assert captured[2] == captured[1]
    [result] = [item for item in captured[2] if item.get("type") == "function_call_output"]
    assert result["call_id"] == "call-move_to"
    assert json.loads(result["output"]) == receipt


def test_codex_harness_prunes_old_images_but_keeps_two_most_recent() -> None:
    image_url = "data:image/png;base64," + ("A" * (3 * 1024 * 1024))
    items = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": f"observation {index}"},
                {"type": "input_image", "image_url": image_url, "detail": "high"},
            ],
        }
        for index in range(4)
    ]

    pruned = CodexHarnessHighPolicy._prune_history_images(items)

    assert [item["content"][1]["type"] for item in pruned] == [
        "input_text",
        "input_text",
        "input_image",
        "input_image",
    ]
    assert pruned[0]["content"][1]["text"] == "[earlier camera image omitted to bound request size]"


def test_codex_harness_projects_only_visible_stream_output_and_clears_it(
    monkeypatch,
) -> None:
    live_statuses: list[dict] = []

    def post_responses_tools(**kwargs):
        callback = kwargs["stream_event_callback"]
        callback(
            {
                "type": "response.reasoning_summary_text.delta",
                "delta": (
                    "**Confirming single tool call per turn**"
                    "**Clarifying one-tool-per-turn rule**"
                    "**先确认目标****先确认目标**"
                ),
            }
        )
        callback({"type": "response.output_text.delta", "delta": "目标仍在篮筐内。"})
        callback({"type": "response.output_text.delta", "delta": "No further action taken this turn."})
        callback({"type": "response.reasoning_text.delta", "delta": "hidden chain of thought"})
        callback(
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "name": "move_to"},
            }
        )
        callback({"type": "response.function_call_arguments.delta", "delta": '{"xyz":[0.1,0.2,0.3]}'})
        live_statuses.append(planner.status())
        return _response(
            "move_to",
            {
                "xyz": [0.1, 0.2, 0.3],
                "gripper": -1.0,
                "max_steps": 40,
                "target_yaw": None,
            },
        )

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", strict=True),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    assert planner.plan(_planner_input()).action == "move_to"

    live = live_statuses[0]
    assert live["high_policy_live_output_active"] is True
    assert live["high_policy_live_output_round"] == 1
    assert live["high_policy_live_output"] == "摘要：目标仍在篮筐内。"
    assert "Confirming" not in live["high_policy_live_output"]
    assert "one-tool-per-turn" not in live["high_policy_live_output"]
    assert "No further action" not in live["high_policy_live_output"]
    assert "工具：" not in live["high_policy_live_output"]
    assert "参数：" not in live["high_policy_live_output"]
    assert "hidden chain of thought" not in live["high_policy_live_output"]
    finished = planner.status()
    assert finished["high_policy_live_output_active"] is False
    assert finished["high_policy_live_output"] == ""
    assert finished["high_policy_live_output_round"] is None


def test_codex_harness_retries_completed_text_without_required_function_call(monkeypatch) -> None:
    attempts = 0

    def post_responses_tools(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return {
                "id": "text-only",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "wait"}]}],
            }
        return _response(
            "move_to",
            {"xyz": [0.1, 0.2, 0.3], "gripper": -1.0, "max_steps": 40, "target_yaw": None},
        )

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        post_responses_tools,
    )
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.sleep",
        lambda _seconds: None,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model="test-model", strict=True),
        client_config=ResponsesClientConfig(
            responses_base_url="https://example.test",
            api_key="secret",
        ),
    )

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    assert attempts == 2
    retry_events = [event for event in output.events if event["kind"] == "planner_retry"]
    assert len(retry_events) == 1
    assert "重试成功" in retry_events[0]["detail"]


def test_codex_harness_aborts_repeated_protocol_summary_early(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=60.0,
            summary_stall_timeout_s=5.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(2)
    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "**Confirming final channel usage****Selecting final channel**",
        }
    )
    clock[0] += 6.0

    with pytest.raises(ResponsesTransientError, match="repeated protocol text for 6.0s"):
        planner._consume_live_stream_event(
            {
                "type": "response.reasoning_summary_text.delta",
                "delta": "**Selecting final channel**",
            }
        )


def test_codex_harness_aborts_observed_planning_protocol_summary_early(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=60.0,
            summary_stall_timeout_s=5.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(2)
    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": ("**Planning response block structure****Choosing designated communication channel**"),
        }
    )
    assert planner.status()["high_policy_live_output"] == ""
    clock[0] += 6.0

    with pytest.raises(ResponsesTransientError, match="repeated protocol text for 6.0s"):
        planner._consume_live_stream_event(
            {
                "type": "response.reasoning_summary_text.delta",
                "delta": "**Determining single-tool usage per turn**",
            }
        )


def test_codex_harness_summary_progress_resets_protocol_stall_timer(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=60.0,
            summary_stall_timeout_s=5.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(2)
    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "**Confirming final channel usage****Selecting final channel**",
        }
    )
    clock[0] += 4.0
    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "Inspecting the basket interior before choosing the next action.",
        }
    )
    clock[0] += 4.0

    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "**Selecting final channel**",
        }
    )
    clock[0] += 6.0

    with pytest.raises(ResponsesTransientError, match="repeated protocol text for 6.0s"):
        planner._consume_live_stream_event(
            {
                "type": "response.reasoning_summary_text.delta",
                "delta": "**Selecting final channel**",
            }
        )


def test_codex_harness_output_progress_resets_protocol_stall_timer(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=60.0,
            summary_stall_timeout_s=5.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(2)
    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "**Confirming final channel usage****Selecting final channel**",
        }
    )
    clock[0] += 4.0
    planner._consume_live_stream_event(
        {
            "type": "response.output_text.delta",
            "delta": "Inspecting the basket interior before choosing the next action.",
        }
    )
    clock[0] += 4.0

    planner._consume_live_stream_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "**Selecting final channel**",
        }
    )


def test_codex_harness_semantic_output_renews_progress_lease(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=10.0,
            summary_stall_timeout_s=5.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(1)
    planner._consume_live_stream_event({"type": "response.output_text.delta", "delta": "正在检查目标位置。"})
    clock[0] += 9.0
    planner._consume_live_stream_event({"type": "response.output_text.delta", "delta": "目标仍在视野中。"})
    clock[0] += 2.0

    planner._consume_live_stream_event({"type": "response.output_text.delta", "delta": "准备选择动作。"})


def test_codex_harness_aborts_after_semantic_progress_stalls(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=10.0,
            summary_stall_timeout_s=10.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(1)
    planner._consume_live_stream_event({"type": "response.output_text.delta", "delta": "正在检查目标位置。"})
    clock[0] += 11.0

    with pytest.raises(ResponsesTransientError, match="no semantic progress.*11.0s"):
        planner._consume_live_stream_event({"type": "response.output_text.delta", "delta": "正在检查目标位置。"})


def test_codex_harness_heartbeat_does_not_renew_semantic_progress(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=10.0,
            summary_stall_timeout_s=10.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(1)
    clock[0] += 11.0

    with pytest.raises(ResponsesTransientError, match="no semantic progress.*11.0s"):
        planner._consume_live_stream_event({"type": "response.in_progress"})


def test_codex_harness_completed_function_call_satisfies_progress_lease(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.time.monotonic",
        lambda: clock[0],
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            progress_timeout_s=10.0,
            summary_stall_timeout_s=10.0,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )
    planner._start_live_output(1)
    clock[0] += 11.0

    planner._consume_live_stream_event(
        {
            "type": "response.completed",
            "response": _response("move_to", {"xyz": [0.0, 0.0, 0.0]}),
        }
    )


def test_codex_harness_back_projects_before_selecting_one_analytic_primitive(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response("back_project", {"row": 2, "col": 3}),
            _response("move_to", {"xyz": [3.0, 2.0, 1.0], "gripper": -1.0, "max_steps": 40, "target_yaw": None}),
        ],
    )

    output = planner.plan(_planner_input())

    assert output.is_analytic
    assert output.action == "move_to"
    assert output.arguments["xyz"] == [3.0, 2.0, 1.0]
    assert [(event["kind"], event["name"]) for event in output.events] == [
        ("planner", "codex_harness"),
        ("tool_call", "back_project"),
        ("decision", "move_to"),
    ]
    assert [event["status"] for event in output.events] == ["ok", "ok", "running"]
    assert [event.get("semantic_step") for event in output.events] == [None, 1, 2]
    assert output.debug["semantic_step"] == 2
    assert planner.status()["high_policy_events"] == output.events


def test_codex_harness_allows_more_than_eight_tool_rounds_with_new_evidence(tmp_path: Path) -> None:
    responses = [_response("back_project", {"row": index // 8, "col": index % 8}) for index in range(9)]
    responses.append(
        _response(
            "move_to",
            {"xyz": [0.1, 0.2, 0.3], "gripper": -1.0, "max_steps": 40, "target_yaw": None},
        )
    )
    planner = _planner(tmp_path, responses)

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    assert len([event for event in output.events if event["kind"] == "tool_call"]) == 9
    assert output.debug["tool_round"] == 10


def test_codex_harness_finishes_bounded_repeated_tool_stall(tmp_path: Path) -> None:
    repeated = _response("back_project", {"row": 2, "col": 3})
    planner = _planner(tmp_path, [repeated, repeated, repeated, repeated])
    output = planner.plan(_planner_input())
    assert output.requests_finish and output.arguments["status"] == "failure"
    assert output.arguments["reason"] == "planner_stall"
    assert planner._replay_index == 4


def test_codex_harness_rejects_parallel_semantic_calls_and_replans(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            {
                "tool_calls": [
                    {
                        "name": "back_project",
                        "call_id": "call-ground",
                        "arguments": {"row": 2, "col": 3},
                    },
                    {
                        "name": "move_to",
                        "call_id": "call-move",
                        "arguments": {
                            "xyz": [3.0, 2.0, 1.0],
                            "gripper": -1.0,
                            "max_steps": 40,
                            "target_yaw": None,
                        },
                    },
                ]
            },
            _response(
                "move_to",
                {
                    "xyz": [3.0, 2.0, 1.0],
                    "gripper": -1.0,
                    "max_steps": 40,
                    "target_yaw": None,
                },
            ),
        ],
    )

    output = planner.plan(_planner_input())

    assert output.action == "move_to"
    invalid = next(event for event in output.events if event["name"] == "multiple_tool_calls")
    assert invalid["status"] == "error"
    assert not [event for event in output.events if event["kind"] == "tool_result"]


def test_codex_harness_back_projects_live_wrist_rgbd(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])

    result = planner._back_project(
        {"camera": "left_wrist", "row": 2, "col": 3},
        _planner_input(calibrated_wrist=True),
    )

    assert result == {
        "camera": "wrist",
        "resolution": "low",
        "pixel": [2, 3],
        "depth_m": 1.0,
        "world_xyz": [3.0, 2.0, 1.0],
        "step": 0,
        "image_size": [8, 8],
        "source_artifact": "left_wrist",
    }


def test_codex_harness_sam3_mask_uses_current_calibrated_view(
    monkeypatch,
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], sam3_checkpoint="checkpoints/sam3/sam3.pt")
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    observed_local: dict = {}

    def segment(image, *, text_prompt, point, min_score):
        observed_local.update(
            image_shape=list(image.shape),
            text_prompt=text_prompt,
            point=point,
            min_score=min_score,
        )
        return Sam3Segment(
            found=True,
            score=0.91,
            box=[2.0, 2.0, 5.0, 5.0],
            mask=mask,
        )

    monkeypatch.setattr(planner._sam3, "segment", segment)

    result = planner._segment(
        {
            "camera": "left_wrist",
            "prompt": "the tomato sauce",
            "point": None,
            "min_score": 0.9,
        },
        _planner_input(calibrated_wrist=True),
    )

    assert result["found"] is True
    assert result["camera"] == "wrist"
    assert result["resolution"] == "low"
    assert result["centroid_pixel"] == [4, 4]
    assert result["world_xyz"] == [3.5, 3.5, 1.0]
    assert result["overlay_attached"] is True
    assert result["_attached_images"][0]["image_url"].startswith("data:image/png;base64,")
    assert observed_local == {
        "image_shape": [8, 8, 3],
        "text_prompt": "the tomato sauce",
        "point": None,
        "min_score": 0.9,
    }
    specs = {item["name"]: item for item in tools_for(("move_to",), sam3_available=True)}
    assert "segment" in specs


def test_codex_harness_local_sam3_selects_top_mask_without_rpc() -> None:
    masks = np.zeros((2, 4, 4), dtype=np.float32)
    masks[1, 1:3, 1:3] = 1.0

    result = LocalSam3Runtime._select_top(
        masks=masks,
        scores=np.asarray([0.3, 0.9], dtype=np.float32),
        boxes=np.asarray([[0, 0, 1, 1], [1, 1, 3, 3]], dtype=np.float32),
        min_score=0.2,
    )

    assert result.found is True
    assert result.mask is not None
    assert result.mask.sum() == 4
    assert result.score == pytest.approx(0.9)
    assert result.box == [1.0, 1.0, 3.0, 3.0]


def test_codex_harness_local_sam3_availability_includes_device(
    monkeypatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(LocalSam3Runtime, "_dependency_available", staticmethod(lambda: True))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    cuda_runtime = LocalSam3Runtime(str(checkpoint), device="cuda")
    cpu_runtime = LocalSam3Runtime(str(checkpoint), device="cpu")

    assert cuda_runtime.available is False
    assert cuda_runtime.status()["sam3_device_available"] is False
    assert cpu_runtime.available is True
    assert cpu_runtime.status()["sam3_device_available"] is True


def test_codex_harness_local_sam3_loads_explicit_checkpoint_without_hf(
    monkeypatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.write_bytes(b"fixture")
    observed: dict = {}
    model = SimpleNamespace(inst_interactive_predictor=object())

    class FakeProcessor:
        def __init__(self, loaded_model, *, device, confidence_threshold):
            observed.update(
                processor_model=loaded_model,
                processor_device=device,
                confidence_threshold=confidence_threshold,
            )

    def build_sam3_image_model(**kwargs):
        observed["builder"] = dict(kwargs)
        return model

    sam3_module = types.ModuleType("sam3")
    sam3_module.__path__ = []
    sam3_model = types.ModuleType("sam3.model")
    sam3_model.__path__ = []
    processor_module = types.ModuleType("sam3.model.sam3_image_processor")
    processor_module.Sam3Processor = FakeProcessor
    builder_module = types.ModuleType("sam3.model_builder")
    builder_module.build_sam3_image_model = build_sam3_image_model
    monkeypatch.setitem(sys.modules, "sam3", sam3_module)
    monkeypatch.setitem(sys.modules, "sam3.model", sam3_model)
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_image_processor", processor_module)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", builder_module)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    runtime = LocalSam3Runtime(str(checkpoint), device="cuda")
    runtime._ensure_loaded()

    assert observed["builder"] == {
        "device": "cuda",
        "checkpoint_path": str(checkpoint),
        "load_from_HF": False,
        "enable_inst_interactivity": True,
    }
    assert observed["processor_model"] is model
    assert observed["processor_device"] == "cuda"
    assert observed["confidence_threshold"] == 0.0


def test_codex_harness_rejects_legacy_external_sam3_endpoint_config() -> None:
    with pytest.raises(ValueError, match="sam3_endpoint"):
        ManipulationHighPolicyConfig.from_mapping(
            {
                "provider": "codex_harness",
                "codex_harness": {"sam3_endpoint": "http://127.0.0.1:8114"},
            }
        )


def test_codex_harness_rejects_invalid_local_sam3_device() -> None:
    with pytest.raises(ValueError, match="sam3_device"):
        CodexHarnessConfig(sam3_device="cuda:1")  # type: ignore[arg-type]


def test_codex_harness_rejects_sam_candidate_with_conflicting_visible_color(
    monkeypatch,
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], sam3_checkpoint="checkpoints/sam3/sam3.pt")
    mask = np.ones((8, 8), dtype=bool)
    planner_input = _planner_input(high_resolution=True)
    planner_input.rgb_views["agentview_high"] = np.full((8, 8, 3), [220, 35, 30], dtype=np.uint8)

    monkeypatch.setattr(
        planner._sam3,
        "segment",
        lambda *_args, **_kwargs: Sam3Segment(
            found=True,
            score=0.95,
            box=[0.0, 0.0, 7.0, 7.0],
            mask=mask,
        ),
    )

    result = planner._segment({"camera": "agentview_high", "prompt": "white mug"}, planner_input)

    assert result["found"] is True
    assert result["color_identity_match"] is False
    assert "requests white" in result["identity_mismatch"]
    assert "rejected by visible-color identity check" in result["error"]
    assert result["overlay_attached"] is True


def test_codex_harness_disambiguates_white_mug_from_yellow_and_white_mug() -> None:
    image = np.full((8, 8, 3), 230, dtype=np.uint8)
    image[:, 5:] = np.asarray([220, 190, 35], dtype=np.uint8)
    profile = CodexHarnessHighPolicy._mask_color_profile(image, np.ones((8, 8), dtype=bool))

    assert CodexHarnessHighPolicy._color_identity_warning("white mug", profile) is not None
    assert CodexHarnessHighPolicy._color_identity_warning("white and yellow mug", profile) is None
    assert CodexHarnessHighPolicy._color_identity_warning("red mug", profile) is not None


def test_codex_harness_exposes_capability_selected_tool_contract() -> None:
    specs = tools_for(ARM_ANALYTIC_PRIMITIVES, sam3_available=True)
    expected = OrderedDict(
        [
            ("read_text_file", (["path", "max_chars"], ["path"])),
            ("write_text_file", (["path", "content"], ["path", "content"])),
            ("execute_program", (["code"], ["code"])),
            ("list_dir", (["path"], [])),
            ("finish", (["status", "summary"], ["status", "summary"])),
            ("view_driver_state", (["step", "camera"], [])),
            (
                "move_to",
                (
                    [
                        "xyz",
                        "gripper",
                        "tol",
                        "step_clip",
                        "max_steps",
                        "action_scale",
                        "target_yaw",
                        "yaw_step_clip",
                    ],
                    ["xyz"],
                ),
            ),
            (
                "vla_pick",
                (["prompt", "max_chunks", "lift_thresh", "gripper_closed_thresh"], ["prompt"]),
            ),
            ("vla_doubled", (["prompt", "max_chunks"], ["prompt"])),
            ("release", (["max_steps"], [])),
            ("set_gripper", (["gripper", "steps"], [])),
            (
                "rotate_wrist",
                (["target_yaw", "delta_yaw", "gripper", "max_steps", "tol", "step_clip"], []),
            ),
            (
                "rotate_pitch",
                (["target_pitch", "delta_pitch", "gripper", "max_steps", "tol", "step_clip"], []),
            ),
            (
                "move_pose",
                (
                    [
                        "xyz",
                        "target_pitch",
                        "target_yaw",
                        "gripper",
                        "step_clip",
                        "pitch_step",
                        "yaw_step",
                        "tol",
                        "ori_tol",
                        "action_scale",
                        "max_steps",
                    ],
                    ["xyz"],
                ),
            ),
            ("view_camera_meta", (["camera", "step"], [])),
            ("segment", (["prompt", "camera", "step", "point", "min_score"], [])),
            (
                "back_project",
                (
                    [
                        "row",
                        "col",
                        "step",
                        "camera",
                        "row_range",
                        "col_range",
                        "z_min",
                        "z_max",
                    ],
                    [],
                ),
            ),
        ]
    )

    assert [spec["name"] for spec in specs] == list(expected)
    for spec in specs:
        properties, required = expected[spec["name"]]
        assert list(spec["parameters"]["properties"]) == properties
        assert spec["parameters"].get("required", []) == required
        assert spec["parameters"]["additionalProperties"] is False
        assert spec["strict"] is False


def test_codex_harness_file_tools_execute_the_declared_contract(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner._episode_id = "episode-a"
    target = planner._episode_artifact_dir() / "audit.json"

    written = planner._execute_local_tool(
        "write_text_file",
        {"path": str(target), "content": '{"status":"stuck"}'},
        _planner_input(),
    )
    read = planner._execute_local_tool(
        "read_text_file",
        {"path": str(target), "max_chars": 10},
        _planner_input(),
    )
    listed = planner._execute_local_tool(
        "list_dir",
        {"path": str(target.parent)},
        _planner_input(),
    )

    assert written["bytes_written"] == len('{"status":"stuck"}'.encode())
    assert read["size"] == len('{"status":"stuck"}')
    assert read["content"].startswith('{"status"')
    assert "[TRUNCATED" in read["content"]
    assert listed["files"] == ["audit.json"]


def test_codex_harness_retains_all_states_and_five_calibrated_observations(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    for step in range(7):
        planner._record_observation(_planner_input(step_id=step, high_resolution=True))

    oldest = planner._execute_local_tool("view_driver_state", {"step": 0}, _planner_input(step_id=6))
    newest = planner._execute_local_tool("view_driver_state", {"step": 6}, _planner_input(step_id=6))
    camera_meta = planner._execute_local_tool(
        "view_camera_meta",
        {"camera": "wrist_high", "step": 6},
        _planner_input(step_id=6),
    )

    assert set(planner._driver_state_history) == set(range(7))
    assert set(planner._observation_history) == set(range(2, 7))
    assert "image_retention" in oldest
    assert newest["available_images"][:2] == ["agentview_high", "wrist_high"]
    assert len(newest["_attached_images"]) == 2
    assert camera_meta["camera_meta"]["image_shape"] == [8, 8]
    with pytest.raises(ValueError, match="latest five steps"):
        planner._execute_local_tool(
            "back_project",
            {"step": 0, "row": 1, "col": 1},
            _planner_input(step_id=6),
        )


@pytest.mark.parametrize("status", ["failure", "stuck"])
def test_codex_harness_finish_allows_honest_unsuccessful_outcomes(
    status: str,
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])

    output = planner._terminal_output(
        {
            "name": "finish",
            "arguments": {"status": status, "summary": "attempt is unrecoverable"},
        },
        _planner_input(success=False),
        semantic_step=1, round_index=0,
    )

    assert output.requests_finish
    assert output.arguments == {"status": status}
    assert output.summary == "attempt is unrecoverable"
    assert output.debug["finish_status"] == status


def test_codex_harness_doubled_macro_matches_reference_default_budget(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])

    macro = planner._start_vla_macro(
        "doubled",
        {"prompt": "close the microwave"},
        _planner_input(instruction="put the white mug in the microwave and close it"),
    )

    assert VLA_DOUBLED_DEFAULT_CHUNKS == 20
    assert macro["max_chunks"] == VLA_DOUBLED_DEFAULT_CHUNKS


def test_codex_harness_accepts_reference_full_task_vla_recipes(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(instruction="put both the alphabet soup and the butter in the basket")

    delivery = planner._start_vla_macro(
        "doubled",
        {
            "prompt": "put both the alphabet soup and the butter in the basket",
            "max_chunks": 80,
        },
        planner_input,
    )
    planner._active_vla = None
    pick_delivery = planner._start_vla_macro(
        "pick",
        {
            "prompt": "pick up the cup and place it in the back compartment of the caddy",
            "max_chunks": 50,
            "lift_thresh": 0.5,
            "gripper_closed_thresh": 0.0,
        },
        planner_input,
    )

    assert delivery["max_chunks"] == 80
    assert pick_delivery["prompt"].endswith("back compartment of the caddy")
    assert pick_delivery["max_chunks"] == 50
    assert pick_delivery["lift_thresh"] == 0.5
    assert pick_delivery["gripper_closed_thresh"] == 0.0


def test_codex_harness_region_back_projection_uses_world_extent_midpoint(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input()
    depth = np.ones((8, 8), dtype=np.float32)
    depth[2:6, 2:6] = 2.0
    planner_input.depth_m = depth

    result = planner._project_region(
        {
            "camera": "base",
            "row_range": [2, 6],
            "col_range": [2, 6],
            "z_min": 1.5,
            "z_max": 2.5,
        },
        planner_input,
    )

    assert result["center_xyz"] == [7.0, 7.0, 2.0]
    assert result["median_xyz"] == [7.0, 7.0, 2.0]
    assert result["n_valid"] == 16
    assert result["z_band"] == [1.5, 2.5]


def test_codex_harness_segment_preserves_exactly_one_prompt_mode(
    monkeypatch,
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], sam3_checkpoint="checkpoints/sam3/sam3.pt")
    observed: list[dict] = []
    monkeypatch.setattr(
        planner,
        "_segment",
        lambda arguments, planner_input, **_kwargs: observed.append(dict(arguments)) or {"found": False},
    )
    planner_input = _planner_input()

    planner._record_observation(planner_input)
    planner._execute_local_tool(
        "segment",
        {
            "camera": "agentview_high",
            "prompt": "tomato sauce bottle near back",
        },
        planner_input,
    )
    planner._execute_local_tool(
        "segment",
        {
            "camera": "agentview_high",
            "point": [703, 430],
        },
        planner_input,
    )

    assert observed[0]["prompt"] == "tomato sauce bottle near back"
    assert "point" not in observed[0]
    assert "min_score" not in observed[0]
    assert "prompt" not in observed[1]
    assert observed[1]["point"] == [703, 430]
    assert "min_score" not in observed[1]


def test_codex_harness_allows_home_pose_pick_and_records_optional_coarse_to_fine(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    arguments = {
        "prompt": "pick up the bowl",
        "max_chunks": 24,
        "lift_thresh": 0.05,
        "gripper_closed_thresh": 0.06,
    }

    macro = planner._start_vla_macro("pick", arguments, planner_input)
    assert macro["max_chunks"] == 24
    assert not any(planner._grasp_grounding.values())
    planner._active_vla = None

    coarse = planner._back_project(
        {"camera": "agentview_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(coarse)
    grounding_id = planner._grasp_grounding["grounding_id"]
    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 1,
            "target_xyz": [3.0, 2.0, 1.15],
            "final_eef_pos": [3.0, 2.0, 1.15],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )
    fine = planner._back_project(
        {"camera": "wrist_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(fine)
    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 2,
            "target_xyz": [3.0, 2.0, 1.10],
            "final_eef_pos": [3.0, 2.0, 1.10],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "fine_correction",
        }
    )

    macro = planner._start_vla_macro("pick", arguments, planner_input)
    assert macro["max_chunks"] == 24
    assert all(
        planner._grasp_grounding[name]
        for name in (
            "coarse_grounded",
            "coarse_approached",
            "fine_grounded",
            "fine_corrected",
        )
    )


@pytest.mark.parametrize("actual_height", [0.10, 0.149, 0.201, 0.25])
def test_codex_harness_coarse_gate_rejects_actual_pose_outside_15_to_20_cm(
    tmp_path: Path,
    actual_height: float,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    coarse = planner._back_project(
        {"camera": "agentview_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(coarse)
    grounding_id = planner._grasp_grounding["grounding_id"]

    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 1,
            "target_xyz": [3.0, 2.0, 1.15],
            "final_eef_pos": [3.0, 2.0, 1.0 + actual_height],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )

    assert planner._grasp_grounding["coarse_approached"] is False


def test_codex_harness_coarse_gate_uses_actual_pose_and_matching_grounding_id(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    coarse = planner._back_project(
        {"camera": "agentview_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(coarse)
    grounding_id = planner._grasp_grounding["grounding_id"]

    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 1,
            "target_xyz": [3.0, 2.0, 1.15],
            "final_eef_pos": [3.0, 2.0, 1.10],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )
    assert planner._grasp_grounding["coarse_approached"] is False

    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 2,
            "target_xyz": [9.0, 9.0, 9.0],
            "final_eef_pos": [3.0, 2.0, 1.15],
            "final_dist_m": 0.01,
            "grounding_id": "stale-grounding",
            "grounding_stage": "coarse_approach",
        }
    )
    assert planner._grasp_grounding["coarse_approached"] is False

    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 3,
            "target_xyz": [9.0, 9.0, 9.0],
            "final_eef_pos": [3.0, 2.0, 1.15],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )
    assert planner._grasp_grounding["coarse_approached"] is True


def test_codex_harness_coarse_gate_honors_verified_controller_tolerance(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    coarse = planner._back_project(
        {"camera": "agentview_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(coarse)

    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 1,
            "target_xyz": [3.0, 2.0, 1.15],
            "final_eef_pos": [3.0, 2.0, 1.149],
            "final_dist_m": 0.001,
            "position_tolerance_m": 0.012,
            "position_reached": True,
            "converged": True,
            "grounding_id": planner._grasp_grounding["grounding_id"],
            "grounding_stage": "coarse_approach",
        }
    )

    assert planner._grasp_grounding["coarse_approached"] is True


def test_codex_harness_binds_coarse_approach_to_matching_candidate(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    mug = {
        "camera": "agentview",
        "resolution": "high",
        "world_xyz": [-0.1042, -0.2797, 0.9791],
    }
    microwave = {
        "camera": "agentview",
        "resolution": "high",
        "world_xyz": [-0.0661, 0.3197, 1.1074],
    }
    planner._record_grounding(mug)
    mug_grounding_id = mug["grounding_id"]
    planner._record_grounding(microwave)

    decision = planner._terminal_output(
        {
            "name": "move_to",
            "arguments": {
                "xyz": [-0.1042, -0.2797, 1.1591],
                "gripper": -1,
            },
        },
        planner_input,
        semantic_step=1, round_index=0,
    )

    assert decision.arguments["grounding_id"] == mug_grounding_id
    assert decision.arguments["grounding_stage"] == "coarse_approach"
    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 1,
            "final_eef_pos": [-0.1042, -0.2797, 1.1591],
            "final_dist_m": 0.01,
            "grounding_id": mug_grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )
    assert planner._grasp_grounding["grounding_id"] == mug_grounding_id
    assert planner._grasp_grounding["coarse_approached"] is True

    wrist = {
        "camera": "wrist",
        "resolution": "high",
        "world_xyz": [-0.108, -0.281, 0.98],
    }
    planner._record_grounding(wrist)
    assert "grounding_error" not in wrist
    assert planner._grasp_grounding["fine_grounded"] is True


def test_codex_harness_restores_grounding_metadata_omitted_by_client_result(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    target = {
        "camera": "agentview",
        "resolution": "high",
        "world_xyz": [-0.1042, -0.2797, 0.9791],
    }
    planner._record_grounding(target)
    decision = planner._terminal_output(
        {
            "name": "move_to",
            "arguments": {"xyz": [-0.1042, -0.2797, 1.1591], "gripper": -1},
        },
        planner_input,
        semantic_step=1, round_index=0,
    )
    planner._pending_terminal_call = {
        "call_id": "call-move",
        "name": "move_to",
        "arguments": dict(decision.arguments),
    }
    client_result = {
        "action": "move_to",
        "sequence": 1,
        "final_eef_pos": [-0.1042, -0.2797, 1.1591],
        "final_dist_m": 0.01,
    }

    planner._record_previous_result(client_result)

    assert client_result["grounding_id"] == target["grounding_id"]
    assert client_result["grounding_stage"] == "coarse_approach"
    assert planner._grasp_grounding["coarse_approached"] is True


def test_codex_harness_does_not_bind_unrelated_motion_to_latest_grounding(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    planner._record_grounding(
        {
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": [-0.1, -0.28, 0.98],
        }
    )

    decision = planner._terminal_output(
        {
            "name": "move_to",
            "arguments": {"xyz": [0.2, 0.2, 1.2], "gripper": -1},
        },
        planner_input,
        semantic_step=1, round_index=0,
    )

    assert "grounding_id" not in decision.arguments
    assert "grounding_stage" not in decision.arguments


def test_codex_harness_records_distinct_coarse_to_fine_results_with_same_legacy_sequence(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(high_resolution=True)
    coarse = planner._back_project(
        {"camera": "agentview_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(coarse)
    grounding_id = planner._grasp_grounding["grounding_id"]
    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 25,
            "target_xyz": [3.0, 2.0, 1.15],
            "final_eef_pos": [3.0, 2.0, 1.15],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "coarse_approach",
        }
    )
    fine = planner._back_project(
        {"camera": "wrist_high", "row": 2, "col": 3},
        planner_input,
    )
    planner._record_grounding(fine)
    planner._record_previous_result(
        {
            "action": "move_to",
            "sequence": 25,
            "target_xyz": [3.0, 2.0, 1.10],
            "final_eef_pos": [3.0, 2.0, 1.10],
            "final_dist_m": 0.01,
            "grounding_id": grounding_id,
            "grounding_stage": "fine_correction",
        }
    )

    assert planner._grasp_grounding["fine_corrected"] is True
    execution_results = [
        event for event in planner.status()["high_policy_events"] if event["kind"] == "execution_result"
    ]
    assert [event["result"]["target_xyz"] for event in execution_results] == [
        [3.0, 2.0, 1.15],
        [3.0, 2.0, 1.10],
    ]


def test_codex_harness_loads_seed_zero_reference_memory_for_unseen_seed(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    task_dir = reference / "results_10_pert"
    memory_dir = reference / "memory"
    task_dir.mkdir(parents=True)
    memory_dir.mkdir()
    (task_dir / "10_task_t0_s0.json").write_text(
        '{"suite":"libero_10_task","task_id":0,"seed":0,"success":true}',
        encoding="utf-8",
    )
    (task_dir / "recipe_10_task_t0_s0.jsonl").write_text(
        '{"action":"vla_pick","prompt":"pick up the bowl"}\n',
        encoding="utf-8",
    )
    (task_dir / "10_swap_t0_s0.json").write_text(
        '{"suite":"libero_10_swap","topology":"BACK_MIDDLE_SENTINEL"}',
        encoding="utf-8",
    )
    (task_dir / "recipe_10_swap_t0_s0.jsonl").write_text(
        '{"action":"vla_pick","prompt":"pick up the sibling object"}\n',
        encoding="utf-8",
    )
    (memory_dir / "MEMORY.md").write_text(
        "# Global rules\nRe-localize every target.\n" + "index detail\n" * 800 + "INDEX_TAIL_SENTINEL\n",
        encoding="utf-8",
    )
    (memory_dir / "bowl_grasp.md").write_text(
        "Use the visible bowl rim.\n" + "bowl detail\n" * 500 + "LEAF_TAIL_SENTINEL\n",
        encoding="utf-8",
    )
    (memory_dir / "microwave_pose.md").write_text(
        "For microwave insertion, co-vary the pose. [[pitch_control]]\n",
        encoding="utf-8",
    )
    (memory_dir / "pitch_control.md").write_text(
        "Use rotate_pitch before move_pose through the opening.\n",
        encoding="utf-8",
    )
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(
        planner.config,
        reference_memory_dir=str(reference),
    )
    planner_input = _planner_input(instruction="pick up the bowl")
    planner_input.metadata["benchmark_seed"] = 7

    task_memory = planner._read_task_memory(planner_input)
    global_memory = planner._read_global_memory(planner_input)

    assert '"suite":"libero_10_task"' in task_memory
    assert "Seed-0 task reference" in task_memory
    assert "literal coordinates as stale" in task_memory
    assert "Same-fixture sibling reference" in task_memory
    assert "shared fixture topology" in task_memory
    assert "Do not copy the sibling target identity" in task_memory
    assert "BACK_MIDDLE_SENTINEL" in task_memory
    assert "Global rules" in global_memory
    assert "visible bowl rim" in global_memory
    assert "INDEX_TAIL_SENTINEL" in global_memory
    assert "LEAF_TAIL_SENTINEL" in global_memory

    microwave_memory = planner._read_global_memory(_planner_input(instruction="put the mug in the microwave"))
    assert "co-vary the pose" in microwave_memory
    assert "rotate_pitch before move_pose" in microwave_memory


def test_codex_harness_prioritizes_exact_memory_frontmatter_alias(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    memory_dir = reference / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")
    instruction = "put both the alphabet soup and the tomato sauce in the basket"
    (memory_dir / "ordered_dual_can.md").write_text(
        f"---\nname: ordered-dual-can\naliases:\n  - {instruction}\n---\nEXACT_ALIAS_RECIPE\n",
        encoding="utf-8",
    )
    (memory_dir / "generic_tomato_sauce_basket.md").write_text(
        "tomato sauce alphabet soup basket cream cheese " * 100,
        encoding="utf-8",
    )
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(
        planner.config,
        reference_memory_dir=str(reference),
    )

    memory = planner._read_global_memory(_planner_input(instruction=instruction))
    selected = [
        line.removeprefix("Relevant memory leaf: ")
        for line in memory.splitlines()
        if line.startswith("Relevant memory leaf: ")
    ]

    assert selected[0] == "ordered_dual_can.md"
    assert "EXACT_ALIAS_RECIPE" in memory


def test_codex_harness_updates_one_semantic_action_with_execution_result(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "move_to",
                {
                    "xyz": [0.1, 0.2, 0.3],
                    "gripper": -1.0,
                    "max_steps": 40,
                    "target_yaw": None,
                },
            ),
            _response("finish", {"status": "success", "summary": "predicate verified"}),
        ],
    )

    first = planner.plan(_planner_input())
    second = planner.plan(
        _planner_input(
            success=True,
            step_id=5,
            last_result={
                "action": "move_to",
                "sequence": 5,
                "final_dist_m": 0.008,
                "task_success": True,
            },
        )
    )

    assert first.debug["semantic_step"] == 1
    assert second.debug["semantic_step"] == 2
    move_decision = next(event for event in second.events if event["kind"] == "decision" and event["name"] == "move_to")
    move_result = next(
        event for event in second.events if event["kind"] == "execution_result" and event["name"] == "move_to"
    )
    assert move_decision["semantic_step"] == move_result["semantic_step"] == 1
    assert move_decision["status"] == "ok"
    assert move_decision["result"]["final_dist_m"] == 0.008
    finish_decision = next(
        event for event in second.events if event["kind"] == "decision" and event["name"] == "finish"
    )
    assert finish_decision["semantic_step"] == 2
    assert finish_decision["status"] == "ok"


def test_manipulation_handler_projects_bounded_high_policy_events() -> None:
    output = ManipulationHighPolicyOutput(
        enabled=True,
        action="move_to",
        events=[
            {
                "sequence": 1,
                "kind": "tool_call",
                "name": "back_project",
                "status": "running",
            }
        ],
    )

    handler = object.__new__(ManipulationPolicyHandler)
    handler.high_policy = SimpleNamespace(finalize_episode=lambda **kwargs: None, name="test_provider")
    fields = handler._high_policy_response_fields(output)

    assert fields["high_policy_mode"] == "test_provider"
    assert fields["high_policy_events"] == output.events
    assert fields["high_policy_events"] is not output.events


def test_manipulation_handler_hides_stale_events_while_cancellation_is_pending() -> None:
    handler = object.__new__(ManipulationPolicyHandler)
    handler.metadata = {"checkpoint": "fixture"}
    handler._lifecycle_lock = threading.Lock()
    handler._active_cancel_event = threading.Event()
    handler._active_cancel_event.set()
    handler._active_client_session_id = "client-a"
    handler._active_episode_id = "episode-a"
    handler._response_cache = OrderedDict()
    handler.high_policy = SimpleNamespace(finalize_episode=lambda **kwargs: None,
        status=lambda: {
            "high_policy_event_episode_id": "old-episode",
            "high_policy_events": [{"sequence": 1, "name": "old-step"}],
            "high_policy_live_output_active": True,
            "high_policy_live_output": "old output",
            "high_policy_live_output_round": 3,
        }
    )

    status = handler.status()

    assert status["active_request"] is True
    assert status["request_cancel_pending"] is True
    assert status["high_policy_event_episode_id"] == ""
    assert status["high_policy_events"] == []
    assert status["high_policy_live_output_active"] is False
    assert status["high_policy_live_output"] == ""
    assert status["high_policy_live_output_round"] is None


JOINT_CAPABILITIES = {"action_transports": ["chunk"], "execution_semantics": ["joint_action_v1"]}


def test_manipulation_handler_caches_requests_and_rejects_a_second_client(manipulation_session_handler) -> None:
    handler = manipulation_session_handler
    handler.high_policy = SimpleNamespace(finalize_episode=lambda **kwargs: None, name="test", reset=lambda: None)
    handler.simulator = SimpleNamespace(
        parse_request=lambda request: SimpleNamespace(
            raw=request["observation"],
            request_id=request["observation"]["request_id"],
            episode_id=request["observation"]["episode_id"],
            step_id=request["observation"]["step_id"],
        )
    )
    calls = 0

    def infer_observation(_observation, *, cancel_event=None, **_):
        del cancel_event
        nonlocal calls
        calls += 1
        return {"stop": False, "control_event": {"type": "manipulation_primitive"}}

    handler._infer_observation = infer_observation
    request = {
        "observation": {
            "client_capabilities": JOINT_CAPABILITIES,
            "client_session_id": "client-a",
            "request_id": "request-1",
            "episode_id": "episode-a",
            "assignment_id": "assignment-a", "env_id": "env-a",
            "request_sequence": 0, "reset": True,
            "step_id": 0,
        }
    }

    first = handler.infer(request, payload_hash="a" * 64)
    second = handler.infer(request, payload_hash="a" * 64)

    assert first == second
    assert first is not second
    assert calls == 1
    other = {
        "observation": {
            "client_capabilities": JOINT_CAPABILITIES,
            "client_session_id": "client-b",
            "request_id": "request-2",
            "episode_id": "episode-b",
            "assignment_id": "assignment-b", "env_id": "env-b",
            "request_sequence": 0, "reset": True,
            "step_id": 0,
        }
    }
    with pytest.raises(ManipulationSessionConflict, match="active client"):
        handler.infer(other, payload_hash="b" * 64)


def test_low_policy_only_manipulation_episode_end_is_idempotent(manipulation_session_handler) -> None:
    handler = manipulation_session_handler
    handler.high_policy = None
    identity = dict(assignment_id="assignment-a", env_id="env-a", episode_id="episode-a",
                    client_session_id="client-a")
    handler.infer({"observation": {**identity, "request_id": "request-0", "request_sequence": 0,
                                    "reset": True, "client_capabilities": JOINT_CAPABILITIES}})
    ended = handler.release_session(**identity, event_id="end-0")
    assert ended == {"status": "success", "event_id": "end-0"}
    assert handler.release_session(**identity, event_id="end-0") == ended


def test_visual_history_has_session_lifecycle_without_high_policy(manipulation_session_handler) -> None:
    import torch

    handler = manipulation_session_handler
    handler._seed = 5
    handler.device = torch.device("cpu")
    handler.high_policy = None
    handler._visual_memory_history_config = {
        "num_frames": 3, "interval_seconds": 1.0, "views": ["base"],
    }
    handler.model_runtime_metadata = {"policy_image_views": ["base"]}
    handler._visual_history = []
    handler._visual_history_clock = None
    handler.simulator = SimpleNamespace(parse_request=lambda payload: SimpleNamespace(
        raw=payload, episode_id=payload["episode_id"], request_id=payload["request_id"],
        step_id=0, rgb_views={"base": np.full((2, 2, 3), payload["value"], dtype=np.uint8)},
        proprio_state=None,
    ))

    def infer(observation, *, cancel_event=None, **_):
        del cancel_event
        inputs, pending, clock = handler._visual_memory_inputs(observation)
        handler._visual_history, handler._visual_history_clock = pending, clock
        return {"values": [int(frame[0, 0, 0]) for frame in inputs["visual_memory_frames"]["base"]]}

    handler._infer_observation = infer
    request = {"assignment_id": "assignment-a", "env_id": "env-a", "client_session_id": "a",
               "episode_id": "one", "request_id": "r1", "request_sequence": 0, "reset": True,
               "timestamp_s": 0.0, "value": 1, "client_capabilities": JOINT_CAPABILITIES}
    assert handler.infer(request)["values"] == [1, 1, 1]
    assert handler.infer(request)["values"] == [1, 1, 1]
    assert len(handler._visual_history) == 1
    next_request = {**request, "request_id": "r2", "request_sequence": 1, "reset": False,
                    "timestamp_s": 1.0, "value": 2}
    assert handler.infer(next_request)["values"] == [1, 1, 2]
    with pytest.raises(ManipulationSessionConflict, match="active client"):
        handler.infer({**next_request, "client_session_id": "b", "request_id": "r3"})
    handler.release_session(assignment_id="assignment-a", env_id="env-a", client_session_id="a",
                            episode_id="one", event_id="end-one")
    # Explicit episode end clears history before accepting a fresh, lower timestamp.
    assert handler.infer({**request, "episode_id": "two", "request_id": "r4", "value": 9})["values"] == [9, 9, 9]
    handler.release_session(assignment_id="assignment-a", env_id="env-a", client_session_id="a",
                            episode_id="two", event_id="end-two")
    assert handler._visual_history == []
    assert handler._visual_history_clock is None
    assert not handler._response_cache
    assert handler.infer({**request, "assignment_id": "assignment-b", "client_session_id": "b",
                          "request_id": "r5"})["values"] == [1, 1, 1]


def test_manipulation_handler_reset_cancels_and_invalidates_inflight_request(manipulation_session_handler) -> None:
    handler = manipulation_session_handler
    resets: list[bool] = []
    handler.high_policy = SimpleNamespace(finalize_episode=lambda **kwargs: None, name="test", reset=lambda: resets.append(True))
    handler.simulator = SimpleNamespace(
        parse_request=lambda request: SimpleNamespace(
            raw=request["observation"],
            request_id=request["observation"]["request_id"],
            episode_id=request["observation"]["episode_id"],
            step_id=request["observation"]["step_id"],
        )
    )
    inference_started = threading.Event()

    def infer_observation(_observation, *, cancel_event=None, **_):
        assert cancel_event is not None
        inference_started.set()
        assert cancel_event.wait(2.0)
        return {"stop": False, "control_event": {"type": "manipulation_primitive"}}

    handler._infer_observation = infer_observation
    request = {
        "observation": {
            "client_capabilities": JOINT_CAPABILITIES,
            "client_session_id": "client-a",
            "request_id": "request-1",
            "episode_id": "episode-a",
            "assignment_id": "assignment-a", "env_id": "env-a",
            "request_sequence": 0, "reset": True,
            "step_id": 0,
        }
    }
    errors: list[Exception] = []

    def infer() -> None:
        try:
            handler.infer(request, payload_hash="a" * 64)
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=infer)
    worker.start()
    assert inference_started.wait(1.0)

    handler.reset()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], ManipulationRequestCancelled)
    assert handler._response_cache == OrderedDict()
    assert handler._active_client_session_id == ""
    assert handler._active_episode_id == ""
    assert handler._active_cancel_event is None
    assert len(resets) >= 1


@pytest.fixture
def manipulation_session_handler():
    handler = object.__new__(ManipulationPolicyHandler)
    handler._expected_action_shape = (2, 3)
    handler.metadata = {}
    handler.model_runtime_metadata = {}
    handler._request_lock = threading.RLock()
    handler._lifecycle_lock = threading.Lock()
    handler._close_lock = threading.Lock()
    handler._closed = False
    handler._request_generation = 0
    handler._active_cancel_event = None
    handler._response_cache = OrderedDict()
    handler._active_client_session_id = ""
    handler._active_episode_id = ""
    handler._active_identity = None
    handler._episode_end_pending = False
    handler._next_request_sequence = 0
    handler._ended_sessions = {}
    handler._visual_history = []
    handler._visual_history_clock = None
    handler._seed = 0
    handler.device = SimpleNamespace(type="cpu")
    handler.high_policy = SimpleNamespace(finalize_episode=lambda **kwargs: None, reset=lambda: None, close=lambda: None)
    handler.simulator = SimpleNamespace(parse_request=lambda request: SimpleNamespace(
        raw=request["observation"], request_id=request["observation"]["request_id"],
        episode_id=request["observation"]["episode_id"], step_id=request["observation"]["request_sequence"],
    ))
    handler._infer_observation = lambda _observation, **_: {"stop": False}
    return handler


def test_manipulation_lifespan_cancels_and_drains_before_releasing_sam3(
    manipulation_session_handler, tmp_path, monkeypatch,
) -> None:
    handler = manipulation_session_handler
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(sam3_checkpoint=str(checkpoint)), client_config=ResponsesClientConfig(),
    )
    handler.high_policy = planner
    sam = planner._sam3
    monkeypatch.setattr(sam, "_dependency_available", lambda: True)
    monkeypatch.setattr(sam, "_device_available", lambda: True)
    model, processor, torch_module = object(), object(), object()
    image_state, fingerprint = {"embedding": object()}, ("image",)
    sam._model, sam._processor, sam._torch = model, processor, torch_module
    sam._image_state, sam._image_fingerprint = image_state, fingerprint
    close_planner = Mock(wraps=planner.close)
    monkeypatch.setattr(planner, "close", close_planner)

    handler.reset()
    assert sam.available and sam._model is model and sam._image_state is image_state
    assert sam._image_fingerprint is fingerprint

    entered, cancelled, finish = (threading.Event() for _ in range(3))
    request = {"observation": {
        "client_capabilities": JOINT_CAPABILITIES,
        "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
        "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0, "reset": True,
    }}

    def infer_observation(_observation, *, cancel_event, **_):
        entered.set()
        assert cancel_event.wait(5)
        cancelled.set()
        assert finish.wait(5)
        assert sam._model is model
        return {"stop": False}

    handler._infer_observation = infer_observation

    async def run_lifespan():
        app = create_manipulation_policy_app(handler)
        async with app.router.lifespan_context(app):
            active = asyncio.create_task(asyncio.to_thread(handler.infer, request))
            assert await asyncio.to_thread(entered.wait, 5)
        with pytest.raises(ManipulationRequestCancelled):
            await active

    with ThreadPoolExecutor(max_workers=1) as executor:
        shutdown = executor.submit(lambda: asyncio.run(run_lifespan()))
        try:
            assert cancelled.wait(5)
            assert not shutdown.done()
            close_planner.assert_not_called()
        finally:
            finish.set()
        shutdown.result(timeout=5)

    handler.close()
    close_planner.assert_called_once_with()
    planner.close()
    assert not sam.available and not sam.status()["sam3_loaded"]
    assert sam._model is sam._processor is sam._torch is None
    assert sam._image_state is sam._image_fingerprint is None
    assert handler._active_identity is None and not handler._response_cache
    with pytest.raises(ManipulationSessionConflict, match="closed"):
        handler.infer(request)
    with pytest.raises(RuntimeError, match="closed"):
        planner.plan(_planner_input())
    with pytest.raises(RuntimeError, match="closed"):
        sam.segment(np.zeros((2, 2, 3), np.uint8), text_prompt="cube", point=None, min_score=0)


def test_sam3_close_waits_for_active_segmentation(monkeypatch) -> None:
    sam = LocalSam3Runtime("", device="cpu")
    entered, finish, closing = (threading.Event() for _ in range(3))

    class Processor:
        def set_text_prompt(self, **_kwargs):
            entered.set()
            assert finish.wait(5)
            assert sam._processor is self
            return {}

    sam._model = object()
    sam._processor = Processor()
    monkeypatch.setattr(sam, "_state_for_image", lambda _image: {})

    def close():
        closing.set()
        sam.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        segment = executor.submit(
            sam.segment, np.zeros((2, 2, 3), np.uint8), text_prompt="cube", point=None, min_score=0,
        )
        try:
            assert entered.wait(5)
            shutdown = executor.submit(close)
            assert closing.wait(5)
            with pytest.raises(FutureTimeoutError):
                shutdown.result(timeout=0.05)
        finally:
            finish.set()
        assert not segment.result(timeout=5).found
        shutdown.result(timeout=5)

    sam.close()
    assert sam._processor is None


def test_manipulation_canonical_identity_sequence_and_episode_end_are_idempotent(
    manipulation_session_handler,
) -> None:
    handler = manipulation_session_handler
    first = {"observation": {
        "client_capabilities": JOINT_CAPABILITIES,
        "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
        "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0,
        "reset": True,
    }}
    assert handler.infer(first, payload_hash="a" * 64) == {"stop": False}
    assert handler.infer(first, payload_hash="a" * 64) == {"stop": False}
    with pytest.raises(ManipulationSessionConflict, match="expected 1"):
        handler.infer({"observation": {
            "client_capabilities": JOINT_CAPABILITIES,
            **{key: first["observation"][key] for key in ("assignment_id", "env_id", "episode_id", "client_session_id")},
            "request_id": "request-2", "request_sequence": 2, "reset": False,
        }}, payload_hash="b" * 64)
    ended = handler.release_session(
        assignment_id="assignment-a", env_id="env-a", episode_id="episode-a", event_id="end-0", client_session_id="client-a",
    )
    assert ended == {"status": "success", "event_id": "end-0"}
    assert handler.release_session(
        assignment_id="assignment-a", env_id="env-a", episode_id="episode-a", event_id="end-0", client_session_id="client-a",
    ) == ended
    with pytest.raises(ManipulationSessionConflict, match="different event_id"):
        handler.release_session(
            assignment_id="assignment-a", env_id="env-a", episode_id="episode-a", event_id="end-1", client_session_id="client-a",
        )


@pytest.mark.parametrize("body", [None, {}, {"assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a"}])
def test_manipulation_http_reset_only_clears_idle_sessions(
    manipulation_session_handler, body,
) -> None:
    handler = manipulation_session_handler
    request = {"observation": {
        "client_capabilities": JOINT_CAPABILITIES,
        "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
        "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0,
        "reset": True,
    }}
    with TestClient(create_manipulation_policy_app(handler)) as client:
        assert client.post("/reset", json=body).status_code == 200
        assert client.post("/act", json=request).status_code == 200
        generation = handler._request_generation
        assert client.post("/reset", json=body).status_code == 409
        assert handler._active_identity == ("assignment-a", "env-a", "episode-a")
        assert handler._request_generation == generation
        # A denied manual reset must not clear or alter the cached response.
        assert client.post("/act", json=request).status_code == 200
        assert handler._next_request_sequence == 1


@pytest.mark.parametrize("end_episode", [False, True])
def test_manipulation_http_episode_end_cancels_while_manual_reset_preserves_active_request(
    manipulation_session_handler, end_episode,
) -> None:
    handler = manipulation_session_handler
    started, finish, cancelled = threading.Event(), threading.Event(), threading.Event()
    responses = []
    planner_state, finalized = [], []
    handler.high_policy.reset = planner_state.clear
    handler.high_policy.finalize_episode = lambda **result: finalized.append((list(planner_state), result))

    def infer_observation(_observation, *, cancel_event, **_):
        planner_state.append("in-flight planner context")
        started.set()
        deadline = time.monotonic() + 2.0
        while not finish.is_set() and time.monotonic() < deadline:
            if cancel_event.wait(0.01):
                cancelled.set()
                break
        assert cancelled.is_set() or finish.is_set(), "HTTP lifecycle request could not reach in-flight inference"
        return {"stop": False}

    handler._infer_observation = infer_observation
    observation = {"assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
                   "client_capabilities": JOINT_CAPABILITIES,
                   "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0, "reset": True}
    with TestClient(create_manipulation_policy_app(handler)) as client:
        worker = threading.Thread(target=lambda: responses.append(client.post("/act", json={"observation": observation})))
        worker.start()
        try:
            assert started.wait(1.0)
            if end_episode:
                terminal = {**observation, "event_id": "end-0", "task_success": True}
                response = client.post("/episode_end", json=terminal)
            else:
                response = client.post("/reset")
            if not end_episode:
                assert response.status_code == 409
                assert not cancelled.is_set()
                assert not handler._active_cancel_event.is_set()
                finish.set()
            else:
                assert response.status_code == 200
                assert cancelled.is_set()
                assert handler._active_identity is None
                assert client.post("/episode_end", json=terminal).json() == response.json()
                assert finalized == [(["in-flight planner context"], {
                    "termination_kind": "episode_end", "last_primitive_result": None, "task_success": True,
                })]
                assert planner_state == []
                assert handler._response_cache == {}
        finally:
            finish.set()
            worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert responses[0].status_code == (409 if end_episode else 200)


@pytest.mark.parametrize("transition", ["before_invalidate", "after_invalidate"])
def test_manipulation_episode_end_cannot_cancel_or_clear_replacement_assignment(
    manipulation_session_handler, monkeypatch, transition,
) -> None:
    handler = manipulation_session_handler
    identity = ("assignment-a", "env-a", "episode-a")
    replacement = ("assignment-b", "env-a", "episode-a")
    handler._claim_session("client-a", "episode-a", identity=identity, request_sequence=0, reset=True)
    paused, proceed = threading.Event(), threading.Event()
    errors = []
    invalidate = handler._invalidate_active_request

    def pause_invalidation(*args, **kwargs):
        if transition == "before_invalidate":
            paused.set()
            assert proceed.wait(2.0)
        result = invalidate(*args, **kwargs)
        if transition == "after_invalidate":
            paused.set()
            assert proceed.wait(2.0)
        return result

    monkeypatch.setattr(handler, "_invalidate_active_request", pause_invalidation)

    def end_old_episode():
        try:
            handler.release_session(assignment_id=identity[0], env_id=identity[1], episode_id=identity[2], client_session_id="client-a", event_id="end-old")
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=end_old_episode)
    worker.start()
    try:
        assert paused.wait(1.0)
        with handler._request_lock:
            handler._reset_locked(release_session=True)
            handler._claim_session("client-a", "episode-a", identity=replacement, request_sequence=0, reset=True)
            replacement_cancel = threading.Event()
            with handler._lifecycle_lock:
                handler._active_cancel_event = replacement_cancel
        proceed.set()
    finally:
        proceed.set()
        worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ManipulationSessionConflict)
    assert handler._active_identity == replacement
    assert not replacement_cancel.is_set()


@pytest.mark.parametrize("same_event", [False, True])
@pytest.mark.parametrize("phase", ["both_invalidated", "before_invalidate", "after_prior_read"])
def test_manipulation_concurrent_episode_end_commits_exactly_one_event(
    manipulation_session_handler, monkeypatch, same_event, phase,
) -> None:
    handler = manipulation_session_handler
    identity = ("assignment-a", "env-a", "episode-a")
    handler._claim_session("client-a", "episode-a", identity=identity, request_sequence=0, reset=True)
    ready, proceed = threading.Event(), threading.Event()
    barrier = threading.Barrier(2)
    responses, errors = [], []
    invalidate = handler._invalidate_active_request
    reset = handler._reset_locked
    resets = []

    def invalidate_together(*args, **kwargs):
        if phase == "before_invalidate" and threading.current_thread().name == "second-end":
            ready.set()
            assert proceed.wait(2.0)
        result = invalidate(*args, **kwargs)
        if phase == "both_invalidated":
            barrier.wait(timeout=2.0)
        return result

    def record_reset(**kwargs):
        resets.append(True)
        return reset(**kwargs)

    monkeypatch.setattr(handler, "_invalidate_active_request", invalidate_together)
    monkeypatch.setattr(handler, "_reset_locked", record_reset)
    if phase == "after_prior_read":
        handler._ended_sessions = UserDict()
        read_prior = handler._ended_sessions.get

        def pause_prior_read(key, default=None):
            prior = read_prior(key, default)
            if threading.current_thread().name == "second-end" and not ready.is_set():
                ready.set()
                assert proceed.wait(2.0)
            return prior

        monkeypatch.setattr(handler._ended_sessions, "get", pause_prior_read)

    def end(event_id):
        try:
            responses.append(handler.release_session(
                assignment_id=identity[0], env_id=identity[1], episode_id=identity[2],
                client_session_id="client-a", event_id=event_id,
            ))
        except Exception as exc:
            errors.append(exc)

    second_event = "end-0" if same_event else "end-1"
    workers = [threading.Thread(target=end, args=(second_event,), name="second-end")]
    workers[0].start()
    try:
        if phase == "both_invalidated":
            workers.append(threading.Thread(target=end, args=("end-0",), name="first-end"))
            workers[1].start()
        else:
            assert ready.wait(1.0)
            end("end-0")
            proceed.set()
    finally:
        proceed.set()
        for worker in workers:
            worker.join(timeout=2.0)
    assert all(not worker.is_alive() for worker in workers)
    assert len(resets) == 1
    assert len(responses) == (2 if same_event else 1)
    assert all(response == responses[0] for response in responses)
    assert len(errors) == (0 if same_event else 1)
    if errors:
        assert isinstance(errors[0], ManipulationSessionConflict)
        assert "different event_id" in str(errors[0])
    assert handler._ended_sessions[identity] == (responses[0]["event_id"], responses[0])


def test_manipulation_http_numpy_retry_ignores_object_order_but_rejects_changed_values(
    manipulation_session_handler,
) -> None:
    handler = manipulation_session_handler
    observation = {
        "client_capabilities": JOINT_CAPABILITIES,
        "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
        "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0,
        "reset": True, "proprio": np.array([1.0, 2.0], dtype=np.float32),
    }
    with TestClient(create_manipulation_policy_app(handler)) as client:
        first = client.post("/act", content=json_numpy.dumps({"observation": observation}))
        reordered = dict(reversed(list(observation.items())))
        replay = client.post("/act", content=json_numpy.dumps({"observation": reordered}, indent=2))
        assert first.status_code == replay.status_code == 200
        assert first.json() == replay.json()
        assert handler._next_request_sequence == 1
        changed = {**observation, "proprio": np.array([1.0, 3.0], dtype=np.float32)}
        assert client.post("/act", content=json_numpy.dumps({"observation": changed})).status_code == 409
        invalid = {**observation, "timestamp_s": float("nan")}
        assert client.post("/act", content=json_numpy.dumps({"observation": invalid})).status_code == 422


@pytest.mark.parametrize("nested", [False, True])
def test_manipulation_http_episode_end_uses_exact_identity_and_replays_ack(
    manipulation_session_handler, nested,
) -> None:
    handler = manipulation_session_handler
    identity = {"assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a", "client_session_id": "client-a"}
    first = {"observation": {**identity, "client_capabilities": JOINT_CAPABILITIES,
                             "request_id": "request-0", "request_sequence": 0, "reset": True}}
    with TestClient(create_manipulation_policy_app(handler)) as client:
        assert client.post("/act", json=first).status_code == 200
        for supplied in (
            {},
            {"episode_id": "episode-a"},
            {"assignment_id": "assignment-a", "env_id": "env-a"},
            {**identity, "episode_id": "other"},
            {**identity, "client_session_id": "other"},
        ):
            payload = {"observation": supplied} if nested else supplied
            response = client.post("/episode_end", json={**payload, "event_id": "end-0"})
            assert response.status_code == 409
            assert handler._active_identity == ("assignment-a", "env-a", "episode-a")
            assert handler._next_request_sequence == 1
        payload = {"observation": identity} if nested else identity
        assert client.post("/episode_end", json=payload).status_code == 422
        payload = {**payload, "event_id": "end-0"}
        ended = client.post("/episode_end", json=payload)
        assert ended.status_code == 200
        assert ended.json() == {"status": "success", "event_id": "end-0"}
        assert handler._active_identity is None
        assert client.post("/episode_end", json=payload).json() == ended.json()
        assert client.post("/episode_end", json={**payload, "event_id": "end-1"}).status_code == 409
        assert client.post("/act", json=first).status_code == 409


def test_manipulation_http_session_cannot_be_bypassed_by_incomplete_identity(
    manipulation_session_handler,
) -> None:
    handler = manipulation_session_handler
    identity = {"assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a", "client_session_id": "client-a"}
    first = {"observation": {**identity, "client_capabilities": JOINT_CAPABILITIES,
                             "request_id": "request-0", "request_sequence": 0, "reset": True}}
    with TestClient(create_manipulation_policy_app(handler)) as client:
        assert client.post("/act", json=first).status_code == 200
        incomplete = {"observation": {"episode_id": "other", "client_session_id": "client-a", "request_id": "incomplete",
                                      "request_sequence": 0, "client_capabilities": JOINT_CAPABILITIES}}
        assert client.post("/act", json=incomplete).status_code == 409
        conflicting = {**identity, "event_id": "end-0", "observation": {**identity, "episode_id": "other"}}
        assert client.post("/episode_end", json=conflicting).status_code == 409
        assert handler._active_identity == ("assignment-a", "env-a", "episode-a")
        # Reset through the canonical /act contract clears earlier replay entries.
        second = {"observation": {**first["observation"], "request_id": "request-1", "request_sequence": 1, "reset": False}}
        assert client.post("/act", json=second).status_code == 200
        assert ("episode", "client-a", "request-0") in handler._response_cache
        reset = {"observation": {**first["observation"], "request_id": "fresh-reset"}}
        assert client.post("/act", json=reset).status_code == 200
        assert handler._next_request_sequence == 1
        assert ("episode", "client-a", "request-0") not in handler._response_cache


def test_manipulation_http_route_cancels_inference_after_client_disconnect() -> None:
    inference_started = threading.Event()
    inference_cancelled = threading.Event()

    class Handler:
        def status(self):
            return {}

        def reset(self):
            return None

        def close(self):
            return None

        def release_session(self, **_kwargs):
            return None

        def cancel_request(self, cancel_event):
            cancel_event.set()
            return True

        def infer(self, _payload, *, payload_hash, cancel_event):
            assert payload_hash
            inference_started.set()
            assert cancel_event.wait(2.0)
            inference_cancelled.set()
            raise ManipulationRequestCancelled("disconnected")

    app = create_manipulation_policy_app(Handler())
    body = json.dumps({"observation": {"assignment_id": "assignment-a", "env_id": "env-a",
                                        "episode_id": "episode-a", "client_session_id": "client-a",
                                        "request_id": "request-0", "request_sequence": 0, "reset": True}}).encode()
    receive_messages = iter(
        [
            {"type": "http.request", "body": body, "more_body": False},
            {"type": "http.disconnect"},
        ]
    )
    sent: list[dict] = []

    async def receive():
        return next(receive_messages, {"type": "http.disconnect"})

    async def send(message):
        sent.append(dict(message))

    async def run_request() -> None:
        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/act",
                "raw_path": b"/act",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 9998),
            },
            receive,
            send,
        )

    asyncio.run(run_request())

    assert inference_started.is_set()
    assert inference_cancelled.wait(1.0)
    assert any(message.get("status") == 499 for message in sent)


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (ResponsesTransientError("Responses HTTP 502 Bad Gateway"), 504),
        (ResponsesRequestError("Responses HTTP 401 Unauthorized"), 502),
    ],
)
def test_manipulation_http_route_maps_responses_failures(
    error: RuntimeError,
    expected_status: int,
) -> None:
    class Handler:
        def status(self):
            return {}

        def reset(self):
            return None

        def close(self):
            return None

        def release_session(self, **_kwargs):
            return None

        def cancel_request(self, _cancel_event):
            return False

        def infer(self, _payload, *, payload_hash, cancel_event):
            assert payload_hash
            assert not cancel_event.is_set()
            raise error

    with TestClient(create_manipulation_policy_app(Handler())) as client:
        response = client.post("/act", json={"observation": {
            "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
            "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0, "reset": True,
        }})

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(error)


def test_codex_harness_rejects_finish_without_environment_success(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response("finish", {"status": "success", "summary": "looks done"}),
            _response(
                "move_to",
                {
                    "xyz": [0.1, 0.2, 0.3],
                    "gripper": -1.0,
                    "max_steps": 40,
                    "target_yaw": None,
                },
            ),
        ],
    )

    output = planner.plan(_planner_input(success=False))

    assert output.action == "move_to"
    rejection = next(event for event in output.events if event["kind"] == "tool_call" and event["name"] == "finish")
    assert rejection["status"] == "error"
    assert "environment task_success is false" in rejection["result"]["error"]


def test_codex_harness_writes_task_memory_after_verified_finish(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [_response("move_to", {"xyz": [0.1, 0.2, 0.3], "gripper": -1.0})],
    )

    output = planner.plan(_planner_input(success=True))

    assert output.requests_finish
    assert output.debug["source"] == "environment_success"
    assert not list((tmp_path / "task_memory").glob("*"))
    planner.finalize_episode(termination_kind="model_stop", task_success=True)
    memory_files = sorted((tmp_path / "task_memory").glob("*"))
    assert {path.suffix for path in memory_files} == {".json", ".jsonl"}
    assert json.loads(next(path for path in memory_files if path.suffix == ".json").read_text())["success"] is True


def test_codex_harness_finishes_without_another_response_after_vla_environment_success(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_pick",
                {
                    "prompt": "pick up the bowl",
                    "max_chunks": 6,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.06,
                },
            ),
            _response("move_to", {"xyz": [0.1, 0.2, 0.3], "gripper": -1.0}),
        ],
    )

    first = planner.plan(_planner_input())
    finished = planner.plan(
        _planner_input(
            success=True,
            step_id=5,
            last_result={
                "action": "vla_act",
                "sequence": 1,
                "eef_z_trace": [1.1, 1.0],
                "gripper_opening_trace": [0.08, 0.04],
                "task_success": True,
            },
        )
    )

    assert first.is_vla
    assert finished.requests_finish
    assert finished.debug["source"] == "environment_success"
    macro_result = next(event for event in finished.events if event["kind"] == "macro_result")
    assert macro_result["result"]["reason"] == "environment_success"


def test_codex_harness_evaluation_does_not_overwrite_seed_zero_memory(tmp_path: Path) -> None:
    replay = tmp_path / "responses.json"
    replay.write_text(
        json.dumps({"responses": [_response("finish", {"status": "success", "summary": "done"})]}),
        encoding="utf-8",
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            response_path=str(replay),
            task_memory_dir=str(tmp_path / "task_memory"),
            global_memory_path=str(tmp_path / "global_memory.jsonl"),
            learn_memory=False,
            strict=True,
        ),
        client_config=ResponsesClientConfig(),
    )

    assert planner.plan(_planner_input(success=True)).requests_finish
    assert not (tmp_path / "task_memory").exists()
    assert not (tmp_path / "global_memory.jsonl").exists()


def test_codex_harness_rejects_durable_memory_writes_outside_seed_zero(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [_response("finish", {"status": "success", "summary": "done"})],
        strict=True,
    )

    output = planner.plan(_planner_input(success=True, benchmark_seed=9))

    assert output.requests_finish
    memory_status = planner.status()["manipulation_high_policy_memory"]
    assert memory_status["learning_allowed"] is False
    assert memory_status["benchmark_seed"] == 9
    assert not (tmp_path / "task_memory").exists()
    assert not (tmp_path / "global_memory.jsonl").exists()


def test_codex_harness_continues_pick_until_structured_grasp_heuristic(monkeypatch, tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_pick",
                {
                    "prompt": "pick up the black bowl",
                    "max_chunks": 6,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.06,
                },
            ),
            _response("view_driver_state", {}),
            _response("segment", {"camera": "agentview_high", "prompt": "black bowl"}),
            _response(
                "move_to",
                {
                    "xyz": [0.0, 0.2, 1.2],
                    "gripper": 1.0,
                    "max_steps": 40,
                    "target_yaw": None,
                },
            ),
        ],
    )
    monkeypatch.setattr(type(planner._sam3), "available", property(lambda self: True))
    monkeypatch.setattr(
        planner,
        "_segment",
        lambda *_args, **_kwargs: {
            "found": True,
            "step": 10,
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": [0.0, 0.0, 1.02],
        },
    )

    first = planner.plan(_planner_input(high_resolution=True))
    planner._grasp_grounding["coarse_xyz"] = [0.0, 0.0, 0.95]
    second = planner.plan(
        _planner_input(
            high_resolution=True,
            step_id=5,
            eef_z=0.96,
            gripper_qpos=0.035,
            last_result={
                "action": "vla_act",
                "sequence": 5,
                "eef_z_trace": [1.10, 1.02, 0.96],
                "gripper_opening_trace": [0.08, 0.075, 0.07],
            },
        )
    )
    third = planner.plan(
        _planner_input(
            high_resolution=True,
            step_id=10,
            eef_z=1.02,
            gripper_qpos=0.02,
            last_result={
                "action": "vla_act",
                "sequence": 10,
                "eef_z_trace": [0.96, 0.99, 1.02],
                "gripper_opening_trace": [0.07, 0.05, 0.04],
            },
        )
    )

    assert first.is_vla and first.arguments["skill"] == "pick"
    assert second.is_vla and second.debug["continuation"] is True
    assert third.is_analytic and third.arguments["gripper"] == 1.0
    assert first.debug["semantic_step"] == second.debug["semantic_step"] == 1
    vla_decisions = [event for event in third.events if event["kind"] == "decision" and event["name"] == "vla_act"]
    assert len(vla_decisions) == 1
    assert vla_decisions[0]["semantic_step"] == 1
    assert vla_decisions[0]["status"] == "ok"
    assert vla_decisions[0]["progress"] == {"current": 2, "total": 6, "unit": "chunk"}
    assert vla_decisions[0]["result"]["reason"] == "pick_heuristic"
    macro_outputs = [
        json.loads(item["output"])
        for item in planner._conversation_items
        if item.get("type") == "function_call_output" and item.get("call_id") == "call-vla_pick"
    ]
    assert len(macro_outputs) == 1
    assert macro_outputs[0]["reason"] == "pick_heuristic"
    assert macro_outputs[0]["chunks_used"] == 2
    assert macro_outputs[0]["retention_assessment"] == "object_possible"
    assert macro_outputs[0]["transport_allowed"] is False
    assert third.debug["semantic_step"] == 4


def test_codex_harness_requires_visual_check_after_likely_air_grasp(monkeypatch, tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response("vla_pick", {"prompt": "pick up the black bowl", "max_chunks": 2}),
            _response("move_to", {"xyz": [0.0, 0.2, 1.2], "gripper": 1.0}),
            _response("view_driver_state", {}),
            _response("segment", {"camera": "agentview_high", "prompt": "black bowl"}),
            _response("release", {}),
        ],
    )
    monkeypatch.setattr(type(planner._sam3), "available", property(lambda self: True))
    monkeypatch.setattr(
        planner,
        "_segment",
        lambda *_args, **_kwargs: {
            "found": True,
            "step": 5,
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": [0.0, 0.0, 1.0],
        },
    )

    planner.plan(_planner_input(high_resolution=True))
    planner._grasp_grounding["coarse_xyz"] = [0.0, 0.0, 1.0]
    result = planner.plan(
        _planner_input(
            high_resolution=True,
            step_id=5,
            eef_z=1.02,
            gripper_qpos=0.001,
            last_result={
                "action": "vla_act",
                "sequence": 5,
                "eef_z_trace": [1.10, 0.95, 1.02],
                "gripper_opening_trace": [0.08, 0.003, 0.002],
            },
        )
    )

    assert result.is_analytic
    rejected = [
        event
        for event in result.events
        if event["kind"] == "tool_call" and event["name"] == "move_to" and event["status"] == "error"
    ]
    assert len(rejected) == 1
    assert "likely air grasp" in rejected[0]["result"]["error"]


def test_codex_harness_rejects_open_gripper_move_before_pick_retention_check(monkeypatch, tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response("vla_pick", {"prompt": "pick up the black bowl", "max_chunks": 2}),
            _response("move_to", {"xyz": [0.0, 0.2, 1.2], "gripper": -1.0}),
            _response("view_driver_state", {}),
            _response("segment", {"camera": "agentview_high", "prompt": "black bowl"}),
            _response("release", {}),
        ],
    )
    monkeypatch.setattr(type(planner._sam3), "available", property(lambda self: True))
    monkeypatch.setattr(
        planner,
        "_segment",
        lambda *_args, **_kwargs: {
            "found": True,
            "step": 5,
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": [0.0, 0.0, 1.0],
        },
    )

    planner.plan(_planner_input(high_resolution=True))
    planner._grasp_grounding["coarse_xyz"] = [0.0, 0.0, 1.0]
    result = planner.plan(
        _planner_input(
            high_resolution=True,
            step_id=5,
            eef_z=1.02,
            gripper_qpos=0.001,
            last_result={
                "action": "vla_act",
                "sequence": 5,
                "eef_z_trace": [1.10, 0.95, 1.02],
                "gripper_opening_trace": [0.08, 0.003, 0.002],
            },
        )
    )

    assert result.action == "release"
    rejected = [
        event
        for event in result.events
        if event["kind"] == "tool_call" and event["name"] == "move_to" and event["status"] == "error"
    ]
    assert len(rejected) == 1
    assert "keep gripper=+1" in rejected[0]["result"]["error"]


def test_codex_harness_preserves_target_source_across_pick_retry(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner._episode_instruction = "pick up the cup and place it in the back compartment of the caddy"
    planner_input = _planner_input(step_id=0, eef_z=1.05, gripper_qpos=0.04)
    mug_source = [-0.1074, 0.0307, 0.9574]
    planner._record_grounding(
        {
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": mug_source,
        },
        planner_input,
        prompt="white ceramic mug with yellow interior",
    )
    planner._record_grounding(
        {
            "camera": "agentview",
            "resolution": "high",
            "world_xyz": [-0.3865, -0.1455, 0.9718],
        },
        planner_input,
        prompt="brown wooden desk organizer with compartments",
    )

    planner._start_vla_macro(
        "pick",
        {"prompt": "pick up the white and yellow cup", "max_chunks": 8},
        planner_input,
    )
    assert planner._active_vla["source_xyz"] == mug_source
    planner._active_vla["chunks_used"] = 8
    planner._active_vla["final_gripper_opening"] = 0.07
    planner._finish_vla_macro(success=False, reason="max_chunks")
    assert planner._pick_retention_check is None
    assert planner._pick_recovery["source_xyz"] == mug_source

    planner._start_vla_macro(
        "pick",
        {
            "prompt": "pick up the cup and place it in the back compartment of the caddy",
            "max_chunks": 8,
        },
        planner_input,
    )
    assert planner._active_vla["source_xyz"] == mug_source
    planner._active_vla["chunks_used"] = 8
    planner._active_vla["final_gripper_opening"] = 0.02
    planner._finish_vla_macro(success=False, reason="max_chunks")

    retention = {"step": 80, "state": {"proprio": [0.0] * 8}}
    planner._record_pick_retention_observation(retention)
    source_result = {
        "found": True,
        "camera": "agentview",
        "resolution": "high",
        "step": 80,
        "world_xyz": [-0.0643, 0.0109, 1.0625],
    }
    planner._record_pick_source_observation({"prompt": "cup"}, source_result)

    assert source_result["pick_source_check"]["source_object_present"] is False
    assert source_result["pick_source_check"]["transport_allowed"] is True
    transport = planner._terminal_output(
        {"name": "move_to", "arguments": {"xyz": [-0.08, 0.06, 1.24], "gripper": 1.0}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    assert transport.action == "move_to"
    assert planner._gripper_hold_active is True
    assert planner._pick_retention_check is None


def test_codex_harness_marks_existing_fine_pose_as_corrected(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input(eef_z=1.06)
    planner_input.proprio_state[:2] = [0.11, 0.09]
    planner_input.metadata["eef_poses"]["left"]["position_xyz"] = planner_input.proprio_state[:3].tolist()
    planner._grasp_grounding = {
        "grounding_id": "target-1",
        "coarse_grounded": True,
        "coarse_approached": True,
        "fine_grounded": False,
        "fine_corrected": False,
        "coarse_xyz": [0.1, 0.1, 0.9],
    }
    planner._record_grounding(
        {
            "camera": "wrist",
            "resolution": "high",
            "world_xyz": [0.1, 0.1, 0.95],
        },
        planner_input,
    )

    assert planner._grasp_grounding["fine_grounded"] is True
    assert planner._grasp_grounding["fine_corrected"] is True
    correction = planner._grasp_grounding["fine_correction"]
    assert correction["source"] == "current_pose_already_within_tolerance"


def test_codex_harness_hold_lock_prevents_analytic_silent_drop(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner._grasp_macros_supported = planner._supports_grasp_macros(_planner_input())
    planner._episode_instruction = "put the black bowl on the plate"
    planner._grasp_grounding["coarse_xyz"] = [0.0, 0.0, 1.0]
    planner._last_eef_pos = (0.0, 0.0, 1.0)
    planner._record_previous_result({"action": "set_gripper", "gripper": 1.0, "steps_used": 15, "sequence": 1})
    planner_input = dataclasses.replace(
        _planner_input(),
        supported_primitives=("move_to", "move_pose", "rotate_wrist", "release"),
    )

    with pytest.raises(ValueError, match="gripper must be \\+1"):
        planner._terminal_output(
            {
                "name": "move_pose",
                "arguments": {"xyz": [0.0, 0.0, 1.0], "gripper": -1.0},
            },
            planner_input,
            semantic_step=1, round_index=0,
        )
    with pytest.raises(ValueError, match="gripper must be \\+1"):
        planner._terminal_output(
            {"name": "rotate_wrist", "arguments": {"delta_yaw": 0.1, "gripper": -1.0}},
            planner_input,
            semantic_step=1, round_index=0,
        )
    with pytest.raises(ValueError, match="analytic grasp verification pending"):
        planner._terminal_output(
            {"name": "release", "arguments": {}},
            planner_input,
            semantic_step=1, round_index=0,
        )

    lift = planner._terminal_output(
        {"name": "move_to", "arguments": {"xyz": [0.0, 0.0, 1.08], "gripper": 1.0}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    assert lift.action == "move_to"
    planner._record_previous_result(
        {
            "action": "move_to",
            "final_eef_pos": [0.0, 0.0, 1.08],
            "converged": True,
            "sequence": 2,
        }
    )
    assert planner._pick_retention_check["lift_completed"] is True
    with pytest.raises(ValueError, match="view_driver_state"):
        planner._terminal_output(
            {"name": "release", "arguments": {}},
            planner_input,
            semantic_step=1, round_index=0,
        )
    retention = {}
    planner._record_pick_retention_observation(retention)
    assert retention["pick_retention_check"]["transport_allowed"] is False
    source_result = {
        "found": True,
        "camera": "agentview",
        "resolution": "high",
        "step": 0,
        "world_xyz": [0.0, 0.0, 1.0],
    }
    planner._record_pick_source_observation({"prompt": "black bowl"}, source_result)
    assert source_result["pick_source_check"]["source_object_present"] is True

    release = planner._terminal_output(
        {"name": "release", "arguments": {}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    assert release.action == "release"
    planner._record_previous_result({"action": "release", "gripper": -1.0, "steps_used": 20, "sequence": 3})
    move = planner._terminal_output(
        {"name": "move_pose", "arguments": {"xyz": [0.0, 0.0, 1.0], "gripper": -1.0}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    assert move.action == "move_pose"


def test_codex_harness_release_requires_live_object_inside_grounded_destination(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")
    planner._episode_instruction = "pick up the cup and place it in the back compartment of the caddy"
    planner._gripper_hold_active = True
    planner._placement_groundings = [
        {
            "step": 140,
            "world_xyz": [-0.453, -0.152, 0.958],
            "world_max_xyz": [-0.452, -0.104, 0.970],
            "prompt": "back compartment opening of the caddy",
        }
    ]
    planner_input = dataclasses.replace(
        _planner_input(step_id=140, instruction=planner._episode_instruction),
        supported_primitives=("move_to", "move_pose", "release"),
    )

    with pytest.raises(ValueError, match="current high-resolution agentview"):
        planner._terminal_output(
            {"name": "release", "arguments": {}},
            planner_input,
            semantic_step=1, round_index=0,
        )

    planner._held_object_grounding = {
        "step": 140,
        "world_xyz": [-0.319, -0.138, 1.107],
        "eef_xyz": [-0.299, -0.121, 1.091],
        "object_from_eef_xyz": [-0.020, -0.017, 0.016],
        "source": "text",
    }
    with pytest.raises(ValueError, match="not yet inside the grounded destination"):
        planner._terminal_output(
            {"name": "release", "arguments": {}},
            planner_input,
            semantic_step=1, round_index=0,
        )

    planner._held_object_grounding["world_xyz"] = [-0.405, -0.142, 1.105]
    release = planner._terminal_output(
        {"name": "release", "arguments": {}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    assert release.action == "release"


def test_codex_harness_tracks_destination_separately_from_task_object(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")
    planner._episode_instruction = "pick up the cup and place it in the back compartment of the caddy"
    planner._gripper_hold_active = True

    destination = {
        "found": True,
        "camera": "agentview",
        "resolution": "high",
        "step": 140,
        "world_xyz": [-0.453, -0.152, 0.958],
    }
    planner._record_grounding(destination, prompt="back compartment opening of the caddy")
    assert destination["placement_grounding"]["world_xyz"] == [-0.453, -0.152, 0.958]
    assert len(planner._placement_groundings) == 1

    held = {
        "found": True,
        "camera": "agentview",
        "resolution": "high",
        "step": 140,
        "world_xyz": [-0.319, -0.138, 1.107],
    }
    planner._record_grounding(held, prompt="white ceramic mug with yellow interior")
    assert "placement_grounding" not in held
    assert len(planner._placement_groundings) == 1


def test_codex_harness_grasp_only_round_vessel_recovery_is_owned_by_high_policy(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")
    planner._episode_instruction = "pick up the cup and place it in the back compartment of the caddy"
    planner._gripper_hold_active = True
    planner_input = dataclasses.replace(
        _planner_input(instruction=planner._episode_instruction),
        supported_primitives=("move_to", "move_pose", "rotate_wrist", "rotate_pitch", "release"),
    )

    rotation = planner._terminal_output(
        {"name": "rotate_wrist", "arguments": {"delta_yaw": 0.5, "gripper": 1.0}},
        planner_input,
        semantic_step=1, round_index=0,
    )
    recovery = planner._terminal_output(
        {
            "name": "move_pose",
            "arguments": {
                "xyz": [-0.3, -0.1, 1.1],
                "target_pitch": -0.2,
                "gripper": 1.0,
            },
        },
        planner_input,
        semantic_step=1, round_index=0,
    )

    assert rotation.action == "rotate_wrist"
    assert recovery.action == "move_pose"


def test_codex_harness_exposes_reference_vla_prompt_contract() -> None:
    planner_input = _planner_input()
    rendered = "\n".join(
        (
            system_prompt(),
            initial_user_prompt(
                planner_input,
                task_memory="",
                global_memory="",
                artifact_dir="outputs/eval/harness-vla/agent-artifacts/test",
            ),
            observation_prompt(planner_input),
        )
    )
    rendered = " ".join(rendered.split())
    specs = {item["name"]: item for item in tools_for(("move_to", "release"))}
    pick = specs["vla_pick"]["parameters"]["properties"]

    assert "verified task recipe" in rendered
    assert "full-task prompt" in rendered
    assert "larger tool budget" in rendered
    assert "generic guidance must not block it" in rendered
    assert "Do not request benchmark definitions" in rendered
    assert "Use the supplied camera names and their image labels" in rendered
    assert "Treat color, shape, relation, and destination class" in rendered
    assert "A projected pixel is a visible surface point" in rendered
    assert "Task-Specific and Global Memory provide recipe choices" in rendered
    assert "Literal coordinates in memory are stale" in rendered
    assert "Treat a VLA success heuristic as evidence" in rendered
    assert "held-object and destination geometry" in rendered
    assert "default max_steps: 40" in rendered
    assert "task-left = -world-y = canonical agentview image-right" in rendered
    assert "task-right = +world-y = canonical agentview image-left" in rendered
    assert "about 0.68 means the living-room table" in rendered
    assert "about 1.17 means the kitchen table" in rendered
    assert "final_dist_m > 0.02" in rendered
    assert "1024px high-resolution" in rendered
    assert "white mug" not in rendered
    assert "yellow-and-white mug" not in rendered
    assert pick["prompt"]["type"] == "string"
    assert "VLA prompt" in pick["prompt"]["description"]
    assert pick["max_chunks"]["type"] == "integer"
    assert "minimum" not in pick["max_chunks"]
    assert "maximum" not in pick["max_chunks"]
    assert pick["lift_thresh"]["type"] == "number"
    assert "minimum" not in pick["lift_thresh"]
    assert "maximum" not in pick["lift_thresh"]


def test_codex_harness_exposes_official_grasp_only_contract() -> None:
    planner_input = _planner_input()
    rendered = "\n".join(
        (
            system_prompt(vla_pick_contract="grasp_only"),
            initial_user_prompt(
                planner_input,
                task_memory="legacy full-task recipe",
                global_memory="Pi0 only does the grasp",
                artifact_dir="outputs/eval/harness-vla/agent-artifacts/test",
                vla_pick_contract="grasp_only",
            ),
        )
    )

    assert "VLA PICK CONTRACT: grasp_only" in rendered
    assert "must not own transport, placement, or release" in rendered
    assert "legacy full-task vla_pick recipe" in rendered
    assert "current contract overrides it" in rendered
    assert "vla_pick_contract: grasp_only" in rendered


def test_codex_harness_grasp_only_prompt_matches_official_hybrid_stage_contract() -> None:
    rendered = " ".join(system_prompt(vla_pick_contract="grasp_only").split())

    assert "preserve the grasp pose established by the Low Policy" in rendered
    assert "Measure the live object-from-EEF offset" in rendered
    assert "descend vertically in stages" in rendered
    assert "task-specific memory already establishes" in rendered
    assert "never append them to the Low Policy grasp prompt" in rendered
    assert "drifts away in XYZ has failed" in rendered


def test_codex_harness_grasp_only_rejects_full_task_contact_driver(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(planner.config, vla_pick_contract="grasp_only")

    with pytest.raises(ValueError, match="grasp_only vla_pick rejected"):
        planner._start_vla_macro(
            "pick",
            {
                "prompt": "pick up the cup and place it in the back compartment of the caddy",
                "max_chunks": 50,
                "lift_thresh": 0.5,
                "gripper_closed_thresh": 0.0,
            },
            _planner_input(),
        )

    assert planner._active_vla is None


def test_codex_harness_grasp_only_rejects_full_task_prompt_with_normal_thresholds(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")

    with pytest.raises(ValueError, match="target-local grasp prompt"):
        planner._start_vla_macro(
            "pick",
            {
                "prompt": "pick up the cup and place it in the back compartment of the caddy",
                "max_chunks": 8,
                "lift_thresh": 0.05,
                "gripper_closed_thresh": 0.06,
            },
            _planner_input(),
        )

    assert planner._active_vla is None


def test_codex_harness_grasp_only_accepts_target_local_retry_prompt(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")

    arguments = planner._start_vla_macro(
        "pick",
        {
            "prompt": "pick up the cup",
            "max_chunks": 8,
            "lift_thresh": 0.05,
            "gripper_closed_thresh": 0.06,
        },
        _planner_input(),
    )

    assert arguments["prompt"] == "pick up the cup"


def test_codex_harness_retention_uses_mug_cup_alias(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [], vla_pick_contract="grasp_only")
    planner._episode_instruction = "pick up the cup and place it in the caddy"
    planner._pick_retention_check = {
        "source": "vla_pick",
        "source_check_required": True,
        "retention_observation_step": 80,
        "source_xyz": [-0.1074, 0.0307, 0.9574],
    }
    result = {
        "found": True,
        "camera": "agentview",
        "resolution": "high",
        "step": 80,
        "world_xyz": [-0.0581, 0.017, 1.1284],
    }

    planner._record_pick_source_observation(
        {"prompt": "white and yellow ceramic mug"},
        result,
    )

    assert result["pick_source_check"]["source_object_present"] is False
    assert result["pick_source_check"]["transport_allowed"] is True


def test_codex_harness_memory_guided_keeps_full_task_contact_driver(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])

    arguments = planner._start_vla_macro(
        "pick",
        {
            "prompt": "pick up the cup and place it in the back compartment of the caddy",
            "max_chunks": 50,
            "lift_thresh": 0.5,
            "gripper_closed_thresh": 0.0,
        },
        _planner_input(),
    )

    assert arguments == {
        "prompt": "pick up the cup and place it in the back compartment of the caddy",
        "skill": "pick",
        "max_chunks": 50,
        "lift_thresh": 0.5,
        "gripper_closed_thresh": 0.0,
    }


def test_codex_harness_sam3_prompt_strips_internal_and_brand_names() -> None:
    rendered = system_prompt(sam3_available=True)

    assert "plain semantic prompt" in rendered
    assert "Inspect the returned mask overlay" in rendered


def test_codex_harness_exposes_reference_pose_controls_and_orientation_guidance() -> None:
    planner_input = _planner_input(instruction="insert the object into the compartment")
    rendered = "\n".join(
        (
            system_prompt(),
            initial_user_prompt(
                planner_input,
                task_memory="",
                global_memory="",
                artifact_dir="outputs/eval/harness-vla/agent-artifacts/test",
            ),
            observation_prompt(planner_input),
        )
    )
    specs = {item["name"]: item for item in tools_for(("move_to", "move_pose", "rotate_wrist", "rotate_pitch"))}
    move_to = specs["move_to"]["parameters"]
    move_pose = specs["move_pose"]["parameters"]
    rotate_wrist = specs["rotate_wrist"]["parameters"]
    rotate_pitch = specs["rotate_pitch"]["parameters"]

    assert set(move_to["properties"]) == {
        "xyz",
        "gripper",
        "tol",
        "step_clip",
        "max_steps",
        "action_scale",
        "target_yaw",
        "yaw_step_clip",
    }
    assert set(move_pose["properties"]) == {
        "xyz",
        "target_pitch",
        "target_yaw",
        "gripper",
        "step_clip",
        "pitch_step",
        "yaw_step",
        "tol",
        "ori_tol",
        "action_scale",
        "max_steps",
    }
    assert {"target_yaw", "delta_yaw", "tol", "step_clip"}.issubset(rotate_wrist["properties"])
    assert {"target_pitch", "delta_pitch", "tol", "step_clip"}.issubset(rotate_pitch["properties"])
    assert move_pose["required"] == ["xyz"]
    assert "Treat each end-effector target as" in rendered
    assert "position plus orientation" in rendered
    assert "Inspect primitive convergence fields" in rendered


def test_codex_harness_reference_primitive_budgets_are_optional_and_unbounded() -> None:
    specs = {
        item["name"]: item["parameters"]["properties"]
        for item in tools_for(("move_to", "move_pose", "rotate_wrist", "rotate_pitch", "set_gripper", "release"))
    }
    budget_fields = {
        "vla_pick": "max_chunks",
        "vla_doubled": "max_chunks",
        "move_to": "max_steps",
        "move_pose": "max_steps",
        "rotate_wrist": "max_steps",
        "rotate_pitch": "max_steps",
        "set_gripper": "steps",
        "release": "max_steps",
    }

    for tool_name, field_name in budget_fields.items():
        schema = specs[tool_name][field_name]
        assert schema["type"] == "integer"
        assert "minimum" not in schema
        assert "maximum" not in schema


def test_codex_harness_pose_tools_preserve_reference_optional_targets(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = dataclasses.replace(
        _planner_input(),
        supported_primitives=("move_to", "move_pose", "rotate_wrist", "rotate_pitch"),
    )

    pose = planner._terminal_output(
        {
            "name": "move_pose",
            "arguments": {
                "xyz": [0.0, 0.0, 1.0],
                "target_pitch": None,
                "target_yaw": None,
            },
        },
        planner_input,
        semantic_step=1, round_index=0,
    )
    rotate = planner._terminal_output(
        {
            "name": "rotate_pitch",
            "arguments": {"target_pitch": 0.5, "delta_pitch": 0.1},
        },
        planner_input,
        semantic_step=1, round_index=0,
    )

    assert pose.action == "move_pose"
    assert pose.arguments["target_pitch"] is None
    assert rotate.arguments == {
        "target_pitch": 0.5,
        "delta_pitch": 0.1,
    }


def test_codex_harness_preserves_reference_prompt_without_semantic_filtering(
    tmp_path: Path,
) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_pick",
                {
                    "prompt": (
                        "Pick up the yellow mug carefully and do not touch the red mug, "
                        "the white mug, either plate, or the robot base."
                    ),
                    "max_chunks": 8,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.06,
                },
            ),
            _response(
                "vla_pick",
                {
                    "prompt": "Grasp the yellow-and-white mug.",
                    "max_chunks": 24,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.06,
                },
            ),
        ],
    )

    output = planner.plan(_planner_input())

    assert output.is_vla
    assert output.arguments["prompt"].startswith("Pick up the yellow mug carefully")
    assert output.arguments["max_chunks"] == 8


def test_codex_harness_preserves_reference_pick_budget_and_contact_driver_threshold(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner_input = _planner_input()
    planner_input.depth_views = {}

    arguments = planner._start_vla_macro(
        "pick",
        {
            "prompt": "turn on the stove",
            "max_chunks": 28,
            "lift_thresh": 999,
            "gripper_closed_thresh": 0.0,
        },
        planner_input,
    )

    assert arguments["max_chunks"] == 28
    assert arguments["lift_thresh"] == 999.0
    assert arguments["gripper_closed_thresh"] == 0.0


def test_codex_harness_allows_vla_doubled_for_verified_delivery_recipe(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_doubled",
                {"prompt": "Place the held mug on the left plate.", "max_chunks": 8},
            ),
            _response(
                "vla_doubled",
                {"prompt": "Close the bottom drawer.", "max_chunks": 8},
            ),
        ],
    )

    output = planner.plan(_planner_input())

    assert output.is_vla
    assert output.arguments["skill"] == "doubled"
    assert output.arguments["prompt"] == "Place the held mug on the left plate."


def test_codex_harness_does_not_override_reference_prompt_identity(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_pick",
                {
                    "prompt": "Pick up the red-patterned white mug.",
                    "max_chunks": 8,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.02,
                },
            ),
            _response(
                "vla_pick",
                {
                    "prompt": "Pick up the yellow-and-white mug.",
                    "max_chunks": 8,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.02,
                },
            ),
        ],
    )

    output = planner.plan(
        _planner_input(
            instruction=("Put the white mug on the left plate and put the yellow-and-white mug on the right plate.")
        )
    )

    assert output.is_vla
    assert output.arguments["prompt"] == "Pick up the red-patterned white mug."


def test_codex_harness_records_recovery_context_without_blocking_reference_retry(
    tmp_path: Path,
) -> None:
    planner = _planner(tmp_path, [])
    planner._pick_recovery = {
        "failed_prompt": "Grasp the yellow mug.",
        "failure_reason": "max_chunks",
        "grounded": False,
        "fine_grounded": False,
        "repositioned": False,
    }

    retry = planner._start_vla_macro(
        "pick",
        {
            "prompt": "Put the yellow mug on the right plate.",
            "max_chunks": 40,
            "lift_thresh": 0.05,
            "gripper_closed_thresh": 0.06,
        },
        _planner_input(),
    )

    assert retry["prompt"] == "Put the yellow mug on the right plate."
    assert retry["max_chunks"] == 40
    assert planner._pick_recovery is None
    assert "pick_recovery_context" in planner._trace[-1]


def test_codex_harness_retry_ladder_accepts_original_multi_target_task(tmp_path: Path) -> None:
    planner = _planner(tmp_path, [])
    instruction = "Put the white mug on the left plate and put the yellow mug on the right plate."
    planner._pick_recovery = {
        "failed_prompt": "Grasp the yellow mug.",
        "failure_reason": "max_chunks",
        "grounded": True,
        "repositioned": True,
    }

    arguments = planner._start_vla_macro(
        "pick",
        {
            "prompt": instruction,
            "max_chunks": 24,
            "lift_thresh": 0.05,
            "gripper_closed_thresh": 0.06,
        },
        _planner_input(instruction=instruction),
    )

    assert arguments["prompt"] == instruction
    assert arguments["max_chunks"] == 24


def test_codex_harness_persists_structured_pick_failure_memory(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_pick",
                {
                    "prompt": "Grasp the tomato sauce.",
                    "max_chunks": 1,
                    "lift_thresh": 0.05,
                    "gripper_closed_thresh": 0.06,
                },
            ),
            _response(
                "move_to",
                {
                    "xyz": [0.0, 0.0, 1.0],
                    "gripper": -1.0,
                    "max_steps": 20,
                    "target_yaw": None,
                },
            ),
        ],
    )

    assert planner.plan(_planner_input()).is_vla
    planner.plan(
        _planner_input(
            step_id=5,
            last_result={
                "action": "vla_act",
                "sequence": 5,
                "eef_z_trace": [1.10, 1.00],
                "gripper_opening_trace": [0.08, 0.08],
            },
        )
    )

    memory_path = tmp_path / "global_memory.jsonl"
    assert not memory_path.exists()
    planner.finalize_episode(termination_kind="max_steps", task_success=False)
    memory = json.loads(memory_path.read_text(encoding="utf-8").splitlines()[-1])
    assert memory["source"] == "automatic_vla_pick_failure"
    assert "post_min_ascent_m=0.0000" in memory["failure_model"]
    assert "wrist RGB-D refinement" in memory["success_rule"]
    memory_status = planner.status()["manipulation_high_policy_memory"]
    assert memory_status["global_memory_available"] is True
    assert memory_status["global_memory_loaded"] is True


def test_codex_harness_doubled_macro_stops_at_chunk_budget(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        [
            _response(
                "vla_doubled",
                {"prompt": "press the button", "max_chunks": 2},
            ),
            _response(
                "move_to",
                {
                    "xyz": [0.0, 0.0, 1.0],
                    "gripper": -1.0,
                    "max_steps": 20,
                    "target_yaw": None,
                },
            ),
        ],
    )
    chunk_result = {
        "action": "vla_act",
        "eef_z_trace": [1.10, 1.09],
        "gripper_opening_trace": [0.08, 0.08],
    }

    assert planner.plan(_planner_input()).is_vla
    assert planner.plan(_planner_input(step_id=5, last_result={**chunk_result, "sequence": 5})).is_vla
    assert planner.plan(_planner_input(step_id=10, last_result={**chunk_result, "sequence": 10})).is_analytic


def test_canonical_primitive_response_is_executed_by_mujoco_client(tmp_path: Path) -> None:
    response = CanonicalAdapter(debug_dir_fallback=tmp_path).action_response(
        SimulatorActionPlan(
            wants_stop=False,
            extra={
                "control_event": {
                    "type": "manipulation_primitive",
                    "name": "release",
                    "arguments": {"max_steps": 5},
                },
                "high_policy_active": True,
            },
        )
    )

    class Profile:
        action_dim = 7
        temporal_action_chunks = True
        def __init__(self) -> None:
            self.commands: list[dict] = []

        def execute_primitive(self, name: str, arguments: dict) -> dict:
            command = {"command": "primitive", "name": name, "arguments": arguments}
            self.commands.append(command)
            return {
                "observation": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8), "task_success": False},
                "done": False,
                "success": False,
                "action_steps": 5,
                "frames": [],
            }

    profile = Profile()
    client = build_mujoco_client(
        env_profile="libero",
        env_config="libero_goal",
        env_root=tmp_path,
        env_python=Path(__file__),
    )
    client._profile = profile  # type: ignore[assignment]
    client._current_spec = EpisodeSpec(
        "episode",
        "instruction",
        extra={"task_id": 0, "trial_index": 0},
    )

    client.apply_actions(response)

    assert profile.commands == [{"command": "primitive", "name": "release", "arguments": {"max_steps": 5}}]
    assert response["control_mode"] == "manipulation_primitive"


def test_mujoco_waits_for_verified_harness_finish_after_environment_success(tmp_path: Path) -> None:
    client = build_mujoco_client(
        env_profile="libero",
        env_config="libero_goal",
        env_root=tmp_path,
        env_python=Path(__file__),
    )
    client._current_spec = EpisodeSpec(
        "episode",
        "instruction",
        extra={"task_id": 0, "trial_index": 0},
    )
    client._apply_worker_response(
        {
            "observation": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8), "task_success": True},
            "done": True,
            "success": True,
            "action_steps": 12,
            "frames": [],
        },
        harness_active=True,
    )

    assert not client.is_done()
    client.apply_actions({"stop": True})
    assert client.is_done()
    assert client.termination_info()["success"] is True


@pytest.mark.parametrize("mode,task_allowed,global_allowed", [
    ("full", True, True), ("no_task_memory", False, True), ("none", False, False),
])
def test_harness_memory_ablation_applies_to_file_tools_and_context(tmp_path, mode, task_allowed, global_allowed):
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(planner.config, memory_mode=mode)
    observation = _planner_input()
    planner._task_key = planner._memory_key(observation)
    task = Path(planner.config.task_memory_dir) / f"{planner._task_key}_s0.json"
    task.parent.mkdir()
    task.write_text('TASK_SENTINEL')
    global_path = Path(planner.config.global_memory_path)
    global_path.write_text('GLOBAL_SENTINEL')
    assert ("TASK_SENTINEL" in planner._read_task_memory(observation)) is task_allowed
    assert ("GLOBAL_SENTINEL" in planner._read_global_memory(observation)) is global_allowed
    assert ("content" in planner._read_text_file({"path": str(task)})) is task_allowed
    assert ("content" in planner._read_text_file({"path": str(global_path)})) is global_allowed
    assert "error" in planner._write_text_file({"path": str(task), "content": "overwrite"})
    assert task.read_text() == 'TASK_SENTINEL'
    assert "error" not in planner._write_text_file({"path": "note.txt", "content": "episode note"})
    assert planner._read_text_file({"path": "note.txt"})["content"] == "episode note"


def test_harness_file_tools_resolve_symlinks_and_do_not_bypass_memory_ablation(tmp_path):
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(planner.config, memory_mode="none")
    output = planner._episode_artifact_dir()
    output.mkdir(parents=True)
    secret = tmp_path / "outside.txt"
    secret.write_text("private")
    (output / "escape").symlink_to(secret)
    assert "error" in planner._read_text_file({"path": "escape"})
    assert "error" in planner._write_text_file({"path": "escape", "content": "changed"})
    # A configured persistent directory remains disabled even when placed beneath output.
    nested_memory = output / "memory"
    nested_memory.mkdir()
    (nested_memory / "task.txt").write_text("recipe")
    planner.config = dataclasses.replace(planner.config, task_memory_dir=str(nested_memory))
    assert "error" in planner._read_text_file({"path": "memory/task.txt"})
    assert secret.read_text() == "private"


@pytest.mark.parametrize("score", [True, False, None])
def test_harness_visual_finish_uses_independent_score_for_learning(tmp_path, score):
    planner = _planner(tmp_path, [_response("finish", {"status": "success", "summary": "looks done"})])
    planner.config = dataclasses.replace(planner.config, completion_mode="planner_visual_environment_scored")
    observation = _planner_input(success=True, last_result={
        "success": True, "task_success": True, "nested": {"reward": 1.0, "done": True},
    })
    observation.metadata["nested"] = {"success": True, "reward": 1.0}
    output = planner.plan(observation)
    assert output.action == "finish" and output.arguments["status"] == "success"
    assert not planner._last_planner_input.task_success
    assert planner._last_planner_input.metadata["nested"] == {}
    assert planner._last_planner_input.last_primitive_result == {"success": True, "nested": {}}
    task_root = Path(planner.config.task_memory_dir)
    assert not task_root.exists()
    planner._notes.append({"failure_model": "recheck contact", "success_rule": "confirm placement"})
    planner.finalize_episode(termination_kind="model_stop", task_success=score,
                             last_primitive_result={"task_success": score})
    assert task_root.exists() is (score is True)
    global_path = Path(planner.config.global_memory_path)
    assert global_path.exists() is (score is not None)
    if score is not None:
        lines = global_path.read_text().splitlines()
        assert json.loads(lines[0])["environment_success"] is score
        planner.finalize_episode(termination_kind="model_stop", task_success=score)
        assert global_path.read_text().splitlines() == lines
    trace = [json.loads(line) for line in planner._complete_trace_path().read_text().splitlines()]
    assert [entry["environment_success"] for entry in trace if entry["event"] == "episode_end"] == [score]
    with pytest.raises(ValueError, match="already finalized"):
        planner.plan(observation)


def test_harness_planner_budget_stops_with_failure_after_bounded_calls(tmp_path):
    planner = _planner(tmp_path, [_response("release", {})] * 3)
    planner.config = dataclasses.replace(planner.config, max_planner_turns=1)
    assert planner.plan(_planner_input()).action == "release"
    decision = planner.plan(_planner_input(step_id=1, last_result={"command": "release", "ok": True}))
    assert decision.action == "finish" and decision.arguments["status"] == "failure"
    assert decision.arguments["reason"] == "planner_turn_limit"
    assert planner._replay_index == 1


def test_harness_raw_joint_proprio_never_becomes_cartesian_geometry(tmp_path):
    planner = _planner(tmp_path, [])
    observation = _planner_input()
    observation.metadata.pop("eef_poses")
    observation.proprio_state[:3] = [3.0, 2.0, 1.0]
    planner._record_observation(observation)
    assert planner._eef_position(observation) is None
    assert planner._gripper_opening(observation) is None
    assert planner._last_eef_pos is None
    with pytest.raises(ValueError, match="explicit EEF"):
        planner._eef_z_gripper(observation)


def test_harness_dual_arm_geometry_requires_selected_effector(tmp_path):
    planner = _planner(tmp_path, [])
    observation = _planner_input()
    observation.metadata["manipulation_capabilities"]["arms"] = ["left", "right"]
    observation.metadata["eef_poses"]["right"] = {
        **observation.metadata["eef_poses"]["left"], "position_xyz": [0.8, -0.4, 1.2],
    }
    assert planner._eef_position(observation) is None
    with pytest.raises(ValueError, match="explicit supported arm"):
        planner._select_tool_arm("move_to", {}, observation)
    planner._select_tool_arm("move_to", {"arm": "right"}, observation)
    np.testing.assert_allclose(planner._eef_position(observation), [0.8, -0.4, 1.2])
    bound = planner._tools_for_input(observation, tools_for(ARM_ANALYTIC_PRIMITIVES))
    move = next(tool for tool in bound if tool["name"] == "move_to")
    assert move["parameters"]["properties"]["arm"]["enum"] == ["left", "right"]
    assert "arm" in move["parameters"]["required"]
    assert not {"vla_pick", "vla_doubled"} & {tool["name"] for tool in bound}


def test_harness_moving_geometry_frame_invalidates_spatial_evidence(tmp_path):
    planner = _planner(tmp_path, [])
    observation = _planner_input()
    observation.metadata["geometry_frame_id"] = "robot_base@0"
    planner._record_observation(observation)
    planner._coarse_groundings["old"] = {"world_xyz": [1, 2, 3]}
    planner._held_object_grounding = {"world_xyz": [1, 2, 3]}
    planner._placement_groundings.append({"world_xyz": [1, 2, 3]})
    planner._grasp_grounding["fine_accepted"] = True
    observation.metadata["geometry_frame_id"] = "robot_base@1"
    planner._record_observation(observation)
    assert not planner._coarse_groundings
    assert planner._held_object_grounding is None
    assert not planner._placement_groundings
    assert not planner._grasp_grounding.get("fine_accepted", False)


def test_manipulation_episode_end_delivers_final_score_once(manipulation_session_handler):
    handler = manipulation_session_handler
    seen = []
    handler.high_policy.finalize_episode = lambda **kwargs: seen.append(kwargs)
    observation = {"assignment_id": "a", "env_id": "e", "episode_id": "one",
                   "client_capabilities": JOINT_CAPABILITIES,
                   "client_session_id": "client", "request_id": "r0", "request_sequence": 0, "reset": True}
    handler.infer({"observation": observation}, payload_hash="a" * 64)
    kwargs = dict(assignment_id="a", env_id="e", episode_id="one", event_id="end0",
                  client_session_id="client",
                  termination_kind="model_stop", task_success=False,
                  last_primitive_result={"command": "finish", "ok": True})
    assert handler.release_session(**kwargs) == handler.release_session(**kwargs)
    assert seen == [{"termination_kind": "model_stop", "task_success": False,
                     "last_primitive_result": {"command": "finish", "ok": True}}]


@pytest.mark.parametrize("failed_path", ["trace", "task_memory", "global_memory"])
def test_harness_end_consumes_grounded_receipt_once_on_storage_failure(
    tmp_path, manipulation_session_handler, monkeypatch, failed_path,
):
    program = _response("execute_program", {"code": (
        'point = back_project(row=2, col=3, camera="agentview_high")\n'
        'move_to(arm="left", xyz=[point["world_xyz"][0], point["world_xyz"][1], point["world_xyz"][2] + 0.17])'
    )})
    planner = _planner(tmp_path, [program, program])
    handler = manipulation_session_handler
    handler.high_policy = planner
    handler.simulator = CanonicalAdapter(debug_dir_fallback=tmp_path)
    handler._infer_observation = ManipulationPolicyHandler._infer_observation.__get__(handler)
    frame = _planner_input(high_resolution=True)
    identity = {
        "assignment_id": "assignment-a", "env_id": "env-a",
        "episode_id": frame.episode_id, "client_session_id": "client-a",
    }
    observation = {
        **frame.metadata, **identity, "instruction": frame.instruction,
        "client_capabilities": JOINT_CAPABILITIES,
        "request_id": "request-0", "request_sequence": 0, "reset": True, "step_id": 0,
        "state_xyzyaw": [0.0] * 4, "proprio_state": frame.proprio_state.tolist(),
        "rgb_views": {name: image.tolist() for name, image in frame.rgb_views.items()},
        "depth_views": {name: depth.tolist() for name, depth in frame.depth_views.items()},
        "camera_to_world_views": {name: matrix.tolist() for name, matrix in frame.camera_to_world_views.items()},
        "manipulation_primitives": ["move_to"],
    }
    with TestClient(create_manipulation_policy_app(handler), raise_server_exceptions=False) as client:
        act = client.post("/act", json={"observation": observation})
        assert act.status_code == 200, act.text
        move = act.json()["control_event"]
        assert move["name"] == "move_to"
        grounding_id = move["arguments"]["grounding_id"]
        target = move["arguments"]["xyz"]
        planner._notes.append({"success_rule": "retain independent score"})
        terminal = {
            **identity, "event_id": "end-0", "task_success": True,
            "last_primitive_result": {
                "action": "move_to", "sequence": 1, "final_eef_pos": target, "final_dist_m": 0.01,
            },
        }

        trace_path = planner._complete_trace_path()
        if failed_path == "trace":
            append_trace = planner._append_complete_trace

            def fail_terminal_trace(record):
                if record["event"] == "episode_end":
                    raise OSError("terminal trace write failed after ingesting the final receipt")
                append_trace(record)

            monkeypatch.setattr(planner, "_append_complete_trace", fail_terminal_trace)
            assert client.post("/episode_end", json=terminal).status_code == 500
            assert handler._active_identity is not None
            monkeypatch.setattr(planner, "_append_complete_trace", append_trace)
        elif failed_path == "task_memory":
            (tmp_path / "task_memory").touch()
        else:
            (tmp_path / "global_memory.jsonl").mkdir()

        ack = client.post("/episode_end", json=terminal)
        assert ack.status_code == 200, ack.text
        assert ack.json() == client.post("/episode_end", json=terminal).json() == {
            "status": "success", "event_id": "end-0",
        }
        assert handler._active_identity is None
        replacement = {**observation, "assignment_id": "assignment-b", "request_id": "replacement-0"}
        assert client.post("/act", json={"observation": replacement}).status_code == 200

    endings = [entry for entry in map(json.loads, trace_path.read_text().splitlines()) if entry["event"] == "episode_end"]
    assert [end["environment_success"] for end in endings] == [True]
    if failed_path != "task_memory":
        [learned_trace] = (tmp_path / "task_memory").glob("*.jsonl")
        receipts = [entry["result"] for entry in map(json.loads, learned_trace.read_text().splitlines())
                    if entry.get("result", {}).get("action") == "move_to"]
        assert [receipt.get("grounding_id") for receipt in receipts] == [grounding_id]
    if failed_path != "global_memory":
        [note] = map(json.loads, (tmp_path / "global_memory.jsonl").read_text().splitlines())
        assert note["environment_success"] is True


def test_harness_native_parameter_binding_preserves_robot_conventions(tmp_path):
    planner = _planner(tmp_path, [])
    observation = _planner_input()
    observation.metadata["geometry_frame"] = "robot_base"
    observation.metadata["manipulation_capabilities"] = {
        "arms": ["right"], "grasp_macros": False,
        "gripper_command": {"open": 1.0, "close": -1.0},
        "primitive_parameters": {
            "move_to": ["arm", "xyz", "tol", "max_steps"],
            "set_gripper": ["arm", "gripper", "steps"],
        },
    }
    bound = planner._tools_for_input(observation, tools_for(ARM_ANALYTIC_PRIMITIVES))
    by_name = {tool["name"]: tool for tool in bound}
    move = by_name["move_to"]["parameters"]
    assert set(move["properties"]) == {"arm", "xyz", "tol", "max_steps"}
    assert set(move["required"]) == {"xyz"}
    assert "robot_base" in move["properties"]["xyz"]["description"]
    gripper = by_name["set_gripper"]["parameters"]
    assert "1.0 open, -1.0 close" in gripper["properties"]["gripper"]["description"]
    arguments = {"xyz": [0.1, 0.2, 0.3]}
    planner._select_tool_arm("move_to", arguments, observation)
    assert arguments["arm"] == "right"
    assert not {"vla_pick", "vla_doubled"} & by_name.keys()
    planner._record_previous_result({"action": "set_gripper", "gripper": 1.0})
    assert not planner._gripper_hold_active and planner._pick_retention_check is None


def test_harness_nullable_reasoning_omits_actual_responses_payload_fields(tmp_path, monkeypatch):
    import enactive.runtime.inference.common.openai_responses as transport

    monkeypatch.setattr(transport, "load_codex_config", lambda: {})
    monkeypatch.setattr(transport, "load_codex_auth", lambda: {})
    captured = []
    def send(_endpoint, *, payload, **kwargs):
        captured.append(payload)
        return {"output": [{"type": "function_call", "call_id": "release-1",
                            "name": "release", "arguments": "{}"}]}
    monkeypatch.setattr(transport, "_post_sse", send)
    planner = _planner(tmp_path, [])
    planner._replay = []
    planner.config = dataclasses.replace(planner.config, response_path="", model="local-model",
                                         reasoning_effort=None, reasoning_summary=None)
    planner.client_config = ResponsesClientConfig(
        responses_url="http://127.0.0.1:8000/v1/responses",
        api_key="test-key",
    )
    assert planner.plan(_planner_input()).action == "release"
    assert captured and "reasoning" not in captured[0]


@pytest.mark.parametrize("available", [True, False])
def test_harness_end_receipt_distinguishes_failed_and_unavailable_scoring(monkeypatch, available):
    from enactive.runtime.client.policy import EnactiveServerClient
    posted = []
    def post(url, *, data, **kwargs):
        posted.append(json_numpy.loads(data))
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"status": "success", "event_id": posted[-1]["event_id"]})
    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", post)
    client = EnactiveServerClient("http://fixture/act")
    observation = {"assignment_id": "a", "env_id": "e", "episode_id": "one",
                   "task_success": False, "environment_success_available": available,
                   "last_primitive_result": {"command": "finish", "ok": True}}
    client._active_identity = ("a", "e", "one")
    client.end_episode(termination_kind="model_stop", observation=observation)
    assert ("task_success" in posted[0]) is available
    if available:
        assert posted[0]["task_success"] is False
    assert posted[0]["last_primitive_result"] == observation["last_primitive_result"]


@pytest.mark.parametrize("authority", ["environment", "high_policy_visual"])
def test_harness_client_stop_respects_declared_completion_authority(authority):
    from enactive.runtime.simulator.manipulation import ManipulationSimulatorClient
    client = object.__new__(ManipulationSimulatorClient)
    client._success = False
    client._done = False
    client._awaiting_harness_finish = True
    client._observation = {"completion_authority": authority}
    response = {"stop": True, "high_policy_arguments": {"status": "success"}}
    if authority == "environment":
        with pytest.raises(ValueError, match="environment success"):
            client.apply_actions(response)
    else:
        client.apply_actions(response)
        assert client._done and not client._success


def test_harness_environment_end_rejects_untyped_score_before_mutation(manipulation_session_handler):
    handler = manipulation_session_handler
    with pytest.raises(ValueError, match="boolean or null"):
        handler.release_session(task_success="true")
    with pytest.raises(ValueError, match="mapping or null"):
        handler.release_session(last_primitive_result="done")
    assert handler._ended_sessions == {}


@pytest.mark.parametrize("action_dim", [12, 14, 23])
def test_single_chunk_uses_checkpoint_actions_without_7d_grasp_transforms(tmp_path, action_dim):
    planner = _planner(tmp_path, [])
    planner.config = dataclasses.replace(planner.config, vla_tool_contract="single_chunk")
    observation = _planner_input()
    observation.metadata["manipulation_capabilities"]["grasp_macros"] = False
    observation.proprio_state = np.zeros(action_dim, dtype=np.float32)
    bound = planner._tools_for_input(observation, tools_for((), vla_tool_contract="single_chunk"))
    assert "vla_act" in {tool["name"] for tool in bound}
    assert not {"vla_pick", "vla_doubled"} & {tool["name"] for tool in bound}
    output = planner._terminal_output(
        {"name": "vla_act", "arguments": {"prompt": "Move the object to the requested target."}},
        observation, semantic_step=1, round_index=0,
    )
    assert output.is_vla
    actions = np.arange(3 * action_dim, dtype=np.float32).reshape(3, action_dim)
    np.testing.assert_array_equal(planner.transform_vla_actions(actions), actions)
    with pytest.raises(ValueError, match="does not support grasp macros"):
        planner._terminal_output({"name": "vla_pick", "arguments": {"prompt": "Pick up the object."}},
                                 observation, semantic_step=1, round_index=0)


@pytest.mark.parametrize("completion_reason", [
    "task_success", "environment_success", "terminated", "truncated",
    "episode_already_terminated",
])
@pytest.mark.parametrize("completion_mode", ["environment", "planner_visual_environment_scored"])
def test_harness_completion_reasons_in_two_turn_driver_history(
    tmp_path, monkeypatch, completion_reason, completion_mode,
):
    captured = []
    responses = iter([
        {"output": [{"type": "function_call", "call_id": f"release-{turn}",
                     "name": "release", "arguments": "{}"}]}
        for turn in range(2)
    ])

    def driver(**kwargs):
        captured.append(copy.deepcopy(kwargs["input_items"]))
        return next(responses)

    monkeypatch.setattr(
        "enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools",
        driver,
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(
            model="test-model", completion_mode=completion_mode, strict=True,
            task_memory_dir=str(tmp_path / "memory"),
            global_memory_path=str(tmp_path / "global.jsonl"),
            artifact_dir=str(tmp_path / "artifacts"),
        ),
        client_config=ResponsesClientConfig(responses_base_url="https://example.test", api_key="test"),
    )
    reasons = {
        key: completion_reason
        for key in ("reason", "interruption_reason", "stop_reason", "termination_reason")
    }
    diagnostics = [
        {"reason": "safety_abort"},
        {"interruption_reason": "action_validation_failed"},
        {"stop_reason": "max_steps"},
        {"termination_reason": "max_steps"},
    ]
    receipt = {
        "command": "release", "success": True, "actual_executed_steps": 2,
        "interruption_reason": completion_reason,
        "nested": [reasons], "diagnostics": diagnostics,
        # Only owned reason fields carry completion enums; free text is not a classifier.
        "note": completion_reason,
    }
    initial = _planner_input()
    initial.metadata["execution"] = {"nested": [reasons], "diagnostics": diagnostics}
    assert planner.plan(initial).action == "release"
    followup = _planner_input(step_id=1, last_result=receipt)
    followup.metadata["execution"] = copy.deepcopy(initial.metadata["execution"])
    assert planner.plan(followup).action == "release"
    assert len(captured) == 2
    pending_output = next(
        item for item in captured[1]
        if item.get("type") == "function_call_output" and item["call_id"] == "release-0"
    )
    actual_receipt = json.loads(pending_output["output"])
    expected = copy.deepcopy(receipt)
    expected_metadata = copy.deepcopy(initial.metadata["execution"])
    if completion_mode == "planner_visual_environment_scored":
        expected.pop("interruption_reason")
        expected["nested"] = [{}]
        expected_metadata["nested"] = [{}]
    assert actual_receipt == expected
    assert planner._last_planner_input.metadata["execution"] == expected_metadata
    assert next(
        item for item in planner._conversation_items
        if item.get("type") == "function_call_output" and item["call_id"] == "release-0"
    ) == pending_output
    # The first observation and its receipt are retained in the second driver call.
    assert sum(item.get("role") == "user" for item in captured[1]) == 2
    # Sanitization creates planner-owned views without changing environment/scoring data.
    assert followup.last_primitive_result == receipt
    assert initial.metadata["execution"]["nested"] == [reasons]


def test_program_plans_one_action_per_fresh_observation_and_real_receipt(tmp_path):
    code = '''
pose = observation["eef_poses"]["left"]["position_xyz"]
receipt = observation["last_primitive_result"]
if "converged" in receipt and not receipt["converged"]:
    move_to(arm="left", xyz=[pose[0], pose[1], pose[2] + 0.02])
else:
    move_to(arm="left", xyz=[pose[0] + 0.01, pose[1], pose[2]])
write_text_file(path="must-not-run.txt", content="second action path")
'''
    responses = [_response("execute_program", {"code": code}) for _ in range(3)]
    for index, response in enumerate(responses):
        response["tool_calls"][0]["call_id"] = f"program-{index}"
    planner = _planner(tmp_path, responses)
    for step, (height, receipt, expected) in enumerate([
        (1.10, {}, [0.01, 0.0, 1.10]),
        (1.20, {"action": "move_to", "converged": False, "sequence": 1}, [0.0, 0.0, 1.22]),
        (1.22, {"action": "move_to", "converged": True, "sequence": 2}, [0.01, 0.0, 1.22]),
    ]):
        output = planner.plan(_planner_input(step_id=step, eef_z=height, last_result=receipt))
        assert output.action == "move_to"
        assert output.arguments["xyz"] == pytest.approx(expected)
        assert planner._pending_terminal_call["call_id"] == f"program-{step}"
    returned = [item for item in planner._conversation_items if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in returned] == ["program-0", "program-1"]
    assert json.loads(returned[0]["output"])["converged"] is False
    assert not list(tmp_path.rglob("must-not-run.txt"))
    planner.reset()
    assert planner._pending_terminal_call is None
    assert not planner._conversation_items


def test_program_uses_existing_grounding_and_action_validation(tmp_path):
    planner = _planner(tmp_path, [
        _response("execute_program", {"code": 'point = back_project(row=2, col=3, camera="base")\nmove_to(arm="left", xyz=point["world_xyz"])'}),
    ])
    result = planner.plan(_planner_input())
    assert result.action == "move_to"
    assert result.arguments["xyz"] == pytest.approx([3.0, 2.0, 1.0])
    assert any(item.get("program_tool") == "back_project" for item in planner._trace)


@pytest.mark.parametrize("code", [
    "import os",
    "observation.__class__",
    'open("/tmp/program-side-effect", "w")',
    'execute_program(code="nested")',
    'set_gripper(gripper=1.0)',  # Not advertised by this client.
    'finish(status="success", summary="unverified")',
    'finish(status="invalid", summary="invalid")',
    'move_to(arm="unknown", xyz=[0, 0, 1])',
    'move_to(arm="left", xyz=[0, 0, 1], arbitrary=True)',
    'move_to(arm="left", xyz=[1, 2, 3], xyz=[4, 5, 6])',
    'segment(prompt="bowl", camera="base")',
    'x = 1 / 0',
    'x = observation["missing"]',
    'while True:\n    x = 1',
    'for x in observation["eef_poses"]:\n    for y in [1, 2, 3]:\n        value = y',  # No action selected.
    'items = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]\nfor a in items:\n    for b in items:\n        for c in items:\n            value = c',
])
def test_program_errors_return_to_shared_planner_without_executing_an_action(tmp_path, code):
    planner = _planner(tmp_path, [
        _response("execute_program", {"code": code}),
        _response("move_to", {"xyz": [0.1, 0.2, 1.1]}),
    ])
    output = planner.plan(_planner_input())
    assert output.action == "move_to"
    assert output.arguments["xyz"] == [0.1, 0.2, 1.1]
    rejection = next(event for event in output.events if event["name"] == "execute_program")
    assert rejection["status"] == "error"
    assert rejection["result"]["error"]


def test_program_loop_obeys_cancellation_without_leaking_locals():
    from enactive.runtime.inference.common.openai_responses import ResponsesCancelledError
    from enactive.runtime.inference.manipulation.high_policy.codex_harness.program import run_program

    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if checks == 8:
            raise ResponsesCancelledError("cancelled")

    with pytest.raises(ResponsesCancelledError):
        run_program("for x in [1, 2, 3, 4, 5]:\n    value = x * 2", observation={},
                    call_tool=lambda *_: pytest.fail("unexpected tool"), check_cancelled=cancel)
    with pytest.raises(KeyError, match="value"):
        run_program("move_to(xyz=value)", observation={},
                    call_tool=lambda *_: pytest.fail("unexpected tool"), check_cancelled=lambda: None)


def test_program_decision_uses_existing_handler_retry_cache_and_session_end(
    tmp_path, manipulation_session_handler,
):
    planner = _planner(tmp_path, [_response("execute_program", {
        "code": 'move_to(arm="left", xyz=[0.1, 0.2, 1.1])',
    })])
    handler = manipulation_session_handler
    handler.high_policy = planner

    def infer(observation, *, cancel_event=None, **_):
        decision = planner.plan(_planner_input(step_id=observation.step_id), cancel_event=cancel_event)
        return CanonicalAdapter(debug_dir_fallback=tmp_path).action_response(SimulatorActionPlan(
            wants_stop=False, extra={"control_event": {
                "type": "manipulation_primitive", "name": decision.action, "arguments": decision.arguments,
            }},
        ))

    handler._infer_observation = infer
    request = {"observation": {
        "client_capabilities": JOINT_CAPABILITIES,
        "assignment_id": "assignment-a", "env_id": "env-a", "episode_id": "episode-a",
        "client_session_id": "client-a", "request_id": "request-0", "request_sequence": 0, "reset": True,
    }}
    first = handler.infer(request, payload_hash="a" * 64)
    assert first["control_mode"] == "manipulation_primitive"
    assert first["control_event"]["name"] == "move_to"
    assert handler.infer(request, payload_hash="a" * 64) == first
    assert planner._replay_index == 1
    handler.release_session(assignment_id="assignment-a", env_id="env-a", episode_id="episode-a",
                            client_session_id="client-a", event_id="end-0")
    assert planner._pending_terminal_call is None
    assert not planner._conversation_items


def test_program_cannot_read_completion_oracles(tmp_path):
    planner = _planner(tmp_path, [_response("execute_program", {"code": '''
receipt = observation["last_primitive_result"]
if "task_success" in receipt or "reward" in receipt:
    move_to(arm="left", xyz=[9, 9, 9])
else:
    move_to(arm="left", xyz=[0.1, 0.2, 1.1])
'''} )])
    planner.config = dataclasses.replace(planner.config, completion_mode="planner_visual_environment_scored")
    output = planner.plan(_planner_input(last_result={"task_success": True, "reward": 1.0}))
    assert output.arguments["xyz"] == [0.1, 0.2, 1.1]


def test_program_grounded_move_receipt_updates_the_shared_execution_state(tmp_path):
    code = '''
point = back_project(row=2, col=3, camera="agentview_high")
move_to(arm="left", xyz=[point["world_xyz"][0], point["world_xyz"][1], point["world_xyz"][2] + 0.17])
'''
    program = _response("execute_program", {"code": code})
    program["tool_calls"][0]["call_id"] = "grounded-program-0"
    planner = _planner(tmp_path, [
        program,
        _response("finish", {"status": "failure", "summary": "End fixture episode"}),
    ])
    decision = planner.plan(_planner_input(high_resolution=True))
    assert decision.action == "move_to"
    assert decision.arguments["grounding_stage"] == "coarse_approach"
    semantic_events = [event for event in decision.events if event["kind"] != "planner"]
    assert [(event["kind"], event["name"], event["semantic_step"]) for event in semantic_events] == [
        ("tool_call", "back_project", 1), ("decision", "move_to", 1),
    ]
    grounding_id = decision.arguments["grounding_id"]
    # The environment returns physical feedback, without planner-only grounding fields.
    receipt = {
        "action": "move_to", "sequence": 1,
        "target_xyz": decision.arguments["xyz"],
        "final_eef_pos": decision.arguments["xyz"], "final_dist_m": 0.01,
    }
    finished = planner.plan(_planner_input(step_id=1, high_resolution=True, last_result=receipt))
    assert finished.debug["semantic_step"] == 2
    assert next(event for event in finished.events if event["kind"] == "execution_result")["semantic_step"] == 1
    assert planner._coarse_groundings[grounding_id]["coarse_approached"] is True
    completed = next(item for item in planner._conversation_items
                     if item.get("type") == "function_call_output"
                     and item["call_id"] == "grounded-program-0")
    observed = json.loads(completed["output"])
    assert observed["action"] == "move_to"
    assert observed["grounding_id"] == grounding_id
    assert observed["grounding_stage"] == "coarse_approach"
    assert observed["final_eef_pos"] == decision.arguments["xyz"]


@pytest.mark.parametrize("program", [False, True])
@pytest.mark.parametrize("name,arguments", [
    ("move_to", {}),
    ("move_to", {"xyz": [0.1]}),
    ("move_to", {"xyz": [0.1, 0.2, 1.1], "unexpected": 1}),
    ("move_to", {"xyz": [True, 0.2, 1.1]}),
    ("move_to", {"xyz": ["0.1", 0.2, 1.1]}),
    ("move_to", {"xyz": [float("inf"), 0.2, 1.1]}),
    ("finish", {"status": "unknown", "summary": "Invalid status"}),
    ("write_text_file", {"path": "invalid-content.txt", "content": 123}),
    ("set_gripper", {"gripper": 1.0}),  # Not advertised by this client.
])
def test_ordinary_and_program_tools_reject_the_same_invalid_calls(tmp_path, program, name, arguments):
    if program:
        values = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        if name == "move_to" and arguments.get("xyz", [0])[0] == float("inf"):
            values = values.replace("inf", "1e309")
        call = _response("execute_program", {"code": f"{name}({values})"})
    else:
        call = _response(name, arguments)
    planner = _planner(tmp_path, [call, _response("move_to", {"xyz": [0.4, 0.5, 1.2]})])
    decision = planner.plan(_planner_input())
    assert decision.action == "move_to"
    assert decision.arguments["xyz"] == [0.4, 0.5, 1.2]
    assert any(event.get("status") == "error" and event.get("name") == call["tool_calls"][0]["name"]
               for event in decision.events)
    assert not list(tmp_path.rglob("invalid-content.txt"))
    for path in tmp_path.rglob("complete_high_policy_trace.jsonl"):
        for line in path.read_text().splitlines():
            json.loads(line, parse_constant=lambda token: pytest.fail(f"Non-JSON diagnostic: {token}"))


@pytest.mark.parametrize("program", [False, True])
@pytest.mark.parametrize("arms", [("left",), ("left", "right")])
def test_tool_arm_requirement_matches_available_effectors(tmp_path, program, arms):
    call = (_response("execute_program", {"code": "move_to(xyz=[0.1, 0.2, 1.1])"})
            if program else _response("move_to", {"xyz": [0.1, 0.2, 1.1]}))
    planner = _planner(tmp_path, [call, _response("move_to", {"arm": "right", "xyz": [0.4, 0.5, 1.2]})])
    observation = _planner_input()
    observation.metadata["manipulation_capabilities"]["arms"] = list(arms)
    if len(arms) > 1:
        observation.metadata["eef_poses"]["right"] = copy.deepcopy(observation.metadata["eef_poses"]["left"])
    decision = planner.plan(observation)
    if len(arms) == 1:
        assert decision.arguments["xyz"] == [0.1, 0.2, 1.1]
        assert planner._selected_arm == "left"
    else:
        assert decision.arguments == {"arm": "right", "xyz": [0.4, 0.5, 1.2]}
        assert planner._selected_arm == "right"


@pytest.mark.parametrize("program", [False, True])
def test_tool_cancellation_prevents_followup_actions_and_resets_session(tmp_path, monkeypatch, program):
    from enactive.runtime.inference.common.openai_responses import ResponsesCancelledError

    call = (_response("execute_program", {"code": 'list_dir()\nmove_to(xyz=[0.1, 0.2, 1.1])'})
            if program else _response("list_dir", {}))
    planner = _planner(tmp_path, [call, _response("move_to", {"xyz": [0.1, 0.2, 1.1]})])
    cancelled = threading.Event()
    executed = []

    def local_tool(name, arguments, planner_input):
        executed.append(name)
        cancelled.set()
        return {"files": []}

    monkeypatch.setattr(planner, "_execute_local_tool", local_tool)
    with pytest.raises(ResponsesCancelledError):
        planner.plan(_planner_input(), cancel_event=cancelled)
    assert executed == ["list_dir"]
    assert planner._pending_terminal_call is None
    assert not any(row.get("action") for row in planner._trace)
    planner.reset()
    assert planner._tool_specs is None
    assert not planner._conversation_items


@pytest.mark.parametrize("mode", ["", "none", "disabled", None])
def test_manipulation_registry_rejects_undeclared_disabled_aliases(mode):
    from enactive.runtime.inference.manipulation.high_policy.registry import build_manipulation_high_policy

    with pytest.raises(ValueError, match="Unknown manipulation high-policy mode"):
        build_manipulation_high_policy(ManipulationHighPolicyConfig(mode=mode))
    with pytest.raises(ValueError, match="provider"):
        ManipulationHighPolicyConfig.from_mapping({"provider": mode})
    assert build_manipulation_high_policy(ManipulationHighPolicyConfig(mode="off")) is None
