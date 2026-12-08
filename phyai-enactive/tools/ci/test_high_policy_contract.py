from __future__ import annotations

from dataclasses import replace
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

from enactive.runtime.inference.manipulation.high_policy.config import ManipulationHighPolicyConfig
from enactive.runtime.inference.navigation.high_policy import (
    HighPolicyConfig,
    HighPolicyInput,
    HighPolicyOutput,
    build_high_policy,
)
from enactive.runtime.inference.navigation.high_policy.config import LingBotMapConfig, MRRConfig
from enactive.runtime.inference.navigation.high_policy.registry import (
    high_policy_supports_segment_scheduler,
    registered_high_policy_modes,
    resolve_high_policy_mode,
)


def test_high_policy_registry_is_navigation_owned_and_config_driven() -> None:
    assert registered_high_policy_modes() == ("codex_agent", "mrr")
    assert build_high_policy(HighPolicyConfig()) is None

    config = replace(
        HighPolicyConfig(mode="mrr"),
        mrr=MRRConfig(
            mllm_provider="heuristic",
            require_lingbot=False,
            lingbot=LingBotMapConfig(enabled=False),
        ),
    )
    policy = build_high_policy(config)
    assert policy is not None
    assert policy.name == "mrr"
    assert not policy.map_backend.enabled


def test_high_policy_registry_accepts_only_canonical_provider_names() -> None:
    assert resolve_high_policy_mode("codex_agent") == "codex_agent"
    assert high_policy_supports_segment_scheduler("codex_agent") is True
    for alias in ("codex-agent", "agentic", "qwen_enactive", "qwen-enactive", "none", "false"):
        with pytest.raises(ValueError):
            resolve_high_policy_mode(alias)
    assert resolve_high_policy_mode("off") is None
    assert high_policy_supports_segment_scheduler("mrr") is False


def test_high_policy_prompt_rendering_uses_explicit_config() -> None:
    output = HighPolicyOutput(
        enabled=True,
        selected_candidate_id="frontier-2",
        local_waypoint_xyyaw=(1.0, -0.5, 15.0),
        route_hint="Turn left at the chair.",
        confidence=0.75,
    )

    assert output.to_prompt_context(style="mrr_instruction") == "Turn left at the chair."
    detailed = output.to_prompt_context(style="mrr_subgoal", target_mode="full")
    assert "frontier-2" in detailed
    assert "dx=1.00m" in detailed


def test_high_policy_environment_is_parsed_once(monkeypatch) -> None:
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "codex_agent")
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY_CODEX_AGENT_MAX_IMAGES", "7")
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY_PROMPT_STYLE", "mrr_subgoal")

    config = HighPolicyConfig.from_env()

    assert config.mode == "codex_agent"
    assert config.scheduler == "segment"
    assert config.codex_agent.max_images == 7
    assert config.prompt_style == "mrr_subgoal"


@pytest.mark.parametrize("field,value", [("every_n_env_steps", 0), ("segment_max_action_calls", -1)])
def test_yaml_and_environment_reject_the_same_invalid_values(monkeypatch, tmp_path, field, value):
    path = tmp_path / "policy.yaml"
    path.write_text(f"provider: codex_agent\n{field}: {value}\n")
    with pytest.raises(ValueError, match=f"{field} must be positive"):
        HighPolicyConfig.from_yaml(path)
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "codex_agent")
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY_" + field.upper(), str(value))
    with pytest.raises(ValueError, match=f"{field} must be positive"):
        HighPolicyConfig.from_env()


def test_nested_environment_override_preserves_yaml_sibling_fields(monkeypatch, tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("provider: mrr\nmrr:\n  lingbot:\n    max_frames: 8\n    image_size: 224\n")
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY_CONFIG", str(path))
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY_MRR_LINGBOT_MAX_FRAMES", "1032")
    config = HighPolicyConfig.from_env()
    assert config.mrr.lingbot.model_max_frame_num == 1048
    assert config.mrr.lingbot.image_size == 224


@pytest.mark.parametrize("config_type,provider,section,field", [
    (HighPolicyConfig, "codex_agent", "codex_agent", "max_images"),
    (ManipulationHighPolicyConfig, "codex_harness", "codex_harness", "max_planner_turns"),
])
def test_high_policy_yaml_rejects_duplicates_and_unknowns_without_breaking_merges(
    tmp_path, config_type, provider, section, field,
):
    yaml_path = tmp_path / "recipe.yaml"
    yaml_path.write_text(f"provider: {provider}\nprovider: {provider}\n")
    with pytest.raises(ValueError, match="duplicate key 'provider'"):
        config_type.from_yaml(yaml_path)
    yaml_path.write_text(f"provider: {provider}\n{section}:\n  {field}: 3\n  {field}: 6\n")
    with pytest.raises(ValueError, match=f"duplicate key '{field}'"):
        config_type.from_yaml(yaml_path, provider_override="off")
    yaml_path.write_text(f"provider: {provider}\n{section}:\n  <<: {{{field}: 3}}\n  {field}: 6\n")
    assert getattr(getattr(config_type.from_yaml(yaml_path), section), field) == 6
    assert config_type.from_yaml(yaml_path, provider_override="off").mode == "off"
    yaml_path.write_text(f"provider: {provider}\n{section}:\n  typo: 3\n")
    with pytest.raises(ValueError, match="unknown fields: typo"):
        config_type.from_yaml(yaml_path)
    yaml_path.write_text(f"provider: off\n{section}: {{}}\n")
    with pytest.raises(ValueError, match="inactive providers"):
        config_type.from_yaml(yaml_path)


@pytest.mark.parametrize("config_type,provider,client", [
    (HighPolicyConfig, "codex_agent", "codex_client"),
    (ManipulationHighPolicyConfig, "codex_harness", "client"),
])
def test_high_policy_yaml_endpoint_choice_is_unambiguous(config_type, provider, client):
    payload = {"provider": provider, client: {"responses_base_url": "https://base.test"}}
    assert getattr(config_type.from_mapping(payload), client).responses_base_url == "https://base.test"
    payload[client]["responses_url"] = "https://other.test/responses"
    with pytest.raises(ValueError, match="either responses_base_url or responses_url"):
        config_type.from_mapping(payload)


@pytest.mark.parametrize("mrr,field", [
    ({"lingbot_ground_axes": 2}, "lingbot_ground_axes"),
    ({"lingbot_ground_axes": [0, 0]}, "permutation"),
    ({"lingbot_ground_axes": [0, 3]}, "permutation"),
    ({"lingbot_height_axis": 2}, "permutation"),
    ({"path_evidence_mode": "virtal"}, "path_evidence_mode"),
    ({"render_up_mode": "vertical"}, "render_up_mode"),
    ({"render_prune_backend": "clpi"}, "render_prune_backend"),
    ({"lingbot_to_enactive_mode": "swap"}, "lingbot_to_enactive_mode"),
    ({"mllm_provider": "code"}, "mllm_provider"),
    ({"scale_min": 10.0}, "scale_min"),
    ({"render_min_valid_ratio": 1.2}, "render_min_valid_ratio"),
    ({"lingbot": {"map_scope": "persistent_kv_online"}}, "map_scope is derived"),
    ({"lingbot": {"patch_size": 16}}, "image_size must be divisible"),
])
def test_mrr_configuration_rejects_invalid_mapping_values(mrr, field):
    with pytest.raises(ValueError, match=field):
        HighPolicyConfig.from_mapping({"provider": "mrr", "mrr": mrr})


def test_mrr_preserves_calibration_and_checks_required_map_at_construction():
    config = HighPolicyConfig.from_mapping({
        "provider": "mrr",
        "mrr": {"lingbot_ground_axes": [2, 1], "lingbot_height_axis": 0, "mllm_provider": "heuristic"},
    })
    with pytest.raises(ValueError, match=r"require_lingbot requires .*model_path"):
        build_high_policy(config)
    assert build_high_policy(replace(config, mode="off")) is None
    configured = replace(config, mrr=replace(config.mrr, lingbot=LingBotMapConfig(model_path="fixture.pt")))
    policy = build_high_policy(configured)
    assert policy.lingbot_ground_axes == (2, 1)
    assert policy.lingbot_height_axis == 0


@pytest.mark.parametrize("settings,field", [
    ({"instruction_mode": "replce"}, "instruction_mode"),
    ({"prompt_style": "mrr_inst"}, "prompt_style"),
    ({"prompt_style": "mrr_subgoal", "prompt_target_mode": "all"}, "prompt_target_mode"),
    ({"prompt_style": "mrr_instruction", "prompt_target_mode": "full"}, "prompt_target_mode for mrr_instruction"),
])
def test_navigation_prompt_config_checks_style_and_target(settings, field):
    with pytest.raises(ValueError, match=field):
        HighPolicyConfig.from_mapping({"provider": "codex_agent", **settings})


@pytest.mark.parametrize("persistent", [True, False])
def test_lingbot_telemetry_and_patch_geometry_follow_executed_branch(tmp_path, monkeypatch, persistent):
    from enactive.runtime.inference.navigation.high_policy.mrr.lingbot_map import LingBotMapBackend

    checkpoint = tmp_path / "map.pt"
    torch.save({"model": {
        "aggregator.patch_embed.patch_embed.proj.weight": torch.zeros(2, 3, 4, 4),
        "aggregator.patch_embed.pos_embed": torch.zeros(1, 5, 2),
    }}, checkpoint)
    model = Mock()
    model.parameters.side_effect = lambda: iter((torch.ones(1),))
    model.to.return_value = model
    model.eval.return_value = model
    model.forward.return_value = {}
    model.inference_streaming.return_value = {}
    constructor = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "lingbot_map.models.gct_stream", SimpleNamespace(GCTStream=constructor))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = LingBotMapConfig(model_path=str(checkpoint), persistent_kv=persistent, image_size=8, global_max_frames=1)
    backend = LingBotMapBackend(config)
    frames = [np.full((8, 8, 3), fill_value, dtype=np.uint8) for fill_value in (0, 255)]
    output = backend.reconstruct(frames, debug_dir=tmp_path)
    mode = "persistent_kv_online" if persistent else "episode_buffer_reconstruction"
    assert model.forward.called is persistent
    assert model.inference_streaming.called is (not persistent)
    assert constructor.call_args.kwargs["patch_size"] == backend.patch_size == 4
    assert output.debug["processed_frames"] == (2 if persistent else 1)
    assert output.debug["map_scope"] == output.debug["stream"]["mode"] == mode
    summary = json.loads((tmp_path / "lingbot_map/summary.json").read_text())
    assert summary["map_scope"] == mode
    assert output.rgb_frames.shape == (1, 8, 8, 3)

    with pytest.raises(ValueError, match="disagrees with checkpoint patch size"):
        LingBotMapBackend(replace(config, patch_size=2))._load_model()
    with pytest.raises(ValueError, match="disagrees with the checkpoint patch grid"):
        LingBotMapBackend(replace(config, image_size=12))._load_model()
    assert constructor.call_count == 1


@pytest.mark.parametrize("mode,backend", [("real_rgb", "real_rgb"), ("virtual_camera", "cpu_project")])
def test_mrr_render_debug_reports_the_evidence_source(tmp_path, mode, backend):
    from enactive.runtime.inference.navigation.high_policy.mrr.grid import FREE, CandidatePoint, LocalGridMap

    config = HighPolicyConfig(mode="mrr", mrr=MRRConfig(
        require_lingbot=False,
        mllm_provider="heuristic",
        path_evidence_mode=mode,
        render_min_valid_ratio=0.0,
        render_prune_backend="lowres",
    ))
    policy = build_high_policy(config)
    local = LocalGridMap(np.full((5, 5), FREE, dtype=np.uint8), (0.0, 0.0), 1.0)
    rendered, images = policy._render_frontier_paths(
        debug_dir=tmp_path,
        local=local,
        agent_xy=(0.0, 0.0),
        candidates=[CandidatePoint("candidate", (1.0, 1.0), 1.0)],
        paths={"candidate": [(0.0, 0.0), (1.0, 1.0)]},
        world_points=np.zeros((1, 2, 2, 3), dtype=np.float32),
        rgb_frames=np.full((1, 2, 2, 3), 255, dtype=np.uint8),
        confidence=None,
        camera_extrinsic_w2c=None,
        hfov_deg=60.0,
        max_depth_m=8.0,
        ground_axes=(0, 2),
        height_axis=1,
    )
    assert len(images) == len(rendered[0].images) > 1
    metadata = json.loads((tmp_path / "rendered_paths/render_meta.json").read_text())
    assert metadata["backend"] == backend
    assert "strict_renderer" not in metadata


@pytest.mark.parametrize("evidence_mode", ["real_rgb", "virtual_camera"])
def test_mrr_depth_only_uses_real_rgb_without_a_point_cloud(tmp_path, evidence_mode):
    planner = build_high_policy(HighPolicyConfig.from_mapping({
        "provider": "mrr",
        "mrr": {
            "require_lingbot": False, "lingbot": {"enabled": False},
            "mllm_provider": "heuristic", "path_evidence_mode": evidence_mode,
        },
    }))
    frame = np.full((64, 128, 3), 96, dtype=np.uint8)
    decision = planner.plan(HighPolicyInput(
        episode_id="episode", scene_id="scene", step_id=0, instruction="Find the door.",
        rgb=frame, state_xyzyaw=np.zeros(4), depth=np.full(frame.shape[:2], 4.5, dtype=np.float32),
        recent_rgbs=[frame], rollout_metrics={"debug_dir": str(tmp_path)},
    ))

    assert decision.debug["candidate_source"] == "habitat_depth"
    if evidence_mode == "virtual_camera":
        assert not decision.enabled
        assert decision.debug["reason"] == "no_renderable_frontier_candidates"
        return
    assert decision.enabled and decision.local_waypoint_xyyaw is not None, decision.debug
    assert decision.debug["mllm_provider"] == "heuristic"
    render_meta = json.loads((tmp_path / "high_policy/step_00000/rendered_paths/render_meta.json").read_text())
    assert render_meta["backend"] == "real_rgb"


@pytest.mark.parametrize("mode,expected", [
    ("identity", (2., 3.)), ("identity_flip_y", (2., -3.)),
    ("swap_xy", (3., 2.)), ("swap_xy_negate_y", (3., -2.)),
])
def test_mrr_coordinate_modes_use_one_name_per_transform(mode, expected):
    from enactive.runtime.inference.navigation.high_policy.mrr.policy import _lingbot_path_to_enactive_local
    assert _lingbot_path_to_enactive_local([(3, 5)], (1, 2), mode=mode) == [expected]


@pytest.mark.parametrize("alias", ["old", "legacy", "old_dxdy", "flipped", "swap", "grid", "grid_flip_y"])
def test_mrr_rejects_retired_coordinate_mode_aliases(alias):
    from enactive.runtime.inference.navigation.high_policy.mrr.policy import _lingbot_path_to_enactive_local
    with pytest.raises(ValueError, match="lingbot_to_enactive_mode"):
        _lingbot_path_to_enactive_local([(3, 5)], (1, 2), mode=alias)


@pytest.mark.parametrize("recover", [False, True])
def test_codex_navigation_retries_current_transport_errors(monkeypatch, recover):
    from unittest.mock import Mock

    from enactive.runtime.inference.common.openai_responses import ResponsesTransientError
    from enactive.runtime.inference.navigation.high_policy.config import CodexAgentConfig, CodexClientConfig
    from enactive.runtime.inference.navigation.high_policy.codex_agent import policy

    monkeypatch.setattr(policy, "resolve_endpoint_model_key", lambda *_: ("endpoint", "model", "key"))
    response = {"id": "recovered"}
    transient = ResponsesTransientError("connection interrupted")
    send = Mock(side_effect=[transient, transient, response if recover else transient])
    monkeypatch.setattr(policy, "post_responses_tools", send)
    planner = policy.CodexAgentHighPolicy(
        CodexAgentConfig(max_retries=2, retry_backoff_s=0), client_config=CodexClientConfig(),
    )
    if recover:
        assert planner._next_response(input_items=[], tools=[], previous_response_id=None) == response
    else:
        with pytest.raises(ResponsesTransientError, match="connection interrupted"):
            planner._next_response(input_items=[], tools=[], previous_response_id=None)
    assert send.call_count == 3


@pytest.mark.parametrize("with_terminal", [True, False], ids=["mixed-terminal", "multiple-recalls"])
def test_codex_navigation_continues_recall_with_complete_tool_results(monkeypatch, tmp_path, with_terminal):
    from enactive.runtime.inference.navigation.high_policy.codex_agent import policy

    def call(call_id, name, arguments):
        return {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(arguments)}

    first_recall = call("recall-first", "recall_keyframes", {"keyframe_ids": ["front_000000"]})
    if with_terminal:
        pending_calls = [call("premature", "navigate_enactive", {"instruction": "Turn toward the window."}), first_recall]
        expected_keyframes = ["front_000000"]
    else:
        second_recall = call("recall-second", "recall_keyframes", {
            "keyframe_ids": ["front_000001", "front_000000", "front_000002", "unknown"],
        })
        pending_calls = [first_recall, second_recall]
        expected_keyframes = ["front_000000", "front_000001"]

    send = Mock(side_effect=[
        {"id": "first-plan", "output": [call("initial", "navigate_enactive", {"instruction": "Look ahead."})]},
        {"id": "needs-recall", "output": pending_calls},
        {"id": "after-recall", "output": [call("final", "navigate_enactive", {"instruction": "Continue to the door."})]},
    ])
    monkeypatch.setattr(policy, "resolve_endpoint_model_key", lambda *_: ("fixture", "fixture", "unused"))
    monkeypatch.setattr(policy, "post_responses_tools", send)
    planner = build_high_policy(HighPolicyConfig.from_mapping({
        "provider": "codex_agent",
        "codex_agent": {"strict": True, "max_images": 2},
    }))
    frames = [np.full((4, 4, 3), shade, dtype=np.uint8) for shade in (0, 127, 255)]
    observation = HighPolicyInput(
        episode_id="episode",
        scene_id="scene",
        step_id=0,
        instruction="Find the door.",
        rgb=frames[0],
        state_xyzyaw=np.zeros(4),
        recent_rgbs=frames[:1],
        recent_frame_indices=[0],
        rollout_metrics={"debug_dir": str(tmp_path)},
    )
    planner.plan(observation)
    decision = planner.plan(replace(
        observation, step_id=2, rgb=frames[-1], recent_rgbs=frames[1:], recent_frame_indices=[1, 2],
    ))

    assert send.call_count == 3
    continuation = send.call_args.kwargs
    assert continuation["previous_response_id"] == "needs-recall"
    results = {
        item["call_id"]: json.loads(item["output"])
        for item in continuation["input_items"] if item.get("type") == "function_call_output"
    }
    assert set(results) == {item["call_id"] for item in pending_calls}
    assert results["recall-first"]["recalled_ids"] == ["front_000000"]
    if with_terminal:
        assert results["premature"]["status"] == "deferred"
    else:
        assert results["recall-second"]["recalled_ids"] == ["front_000001", "front_000000"]
        assert results["recall-second"]["omitted_ids"] == ["front_000002"]
        assert results["recall-second"]["missing_ids"] == ["unknown"]
    visual_content = continuation["input_items"][-1]["content"]
    assert [
        item["text"].split(":")[0].removeprefix("Recalled keyframe ")
        for item in visual_content if item.get("text", "").startswith("Recalled keyframe ")
    ] == expected_keyframes
    assert sum(item["type"] == "input_image" for item in visual_content) == len(expected_keyframes)
    assert decision.enabled and decision.route_hint == "Continue to the door."


@pytest.mark.parametrize("reset_provider", [False, True], ids=["new-instance", "reset"])
def test_codex_navigation_uses_new_keyframe_pixels_when_episode_id_is_reused(tmp_path, reset_provider):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"tool_calls": [{
        "name": "navigate_enactive", "arguments": {"instruction": "Look ahead."},
    }]}))
    config = HighPolicyConfig.from_mapping({
        "provider": "codex_agent",
        "codex_agent": {"strict": True, "response_path": str(replay)},
    })
    planner = build_high_policy(config)
    keyframes = tmp_path / "high_policy/codex_agent/episode/step_00000/visible_keyframes.json"
    saved_frames = []
    for shade in (48, 180):
        frame = np.full((4, 4, 3), shade, dtype=np.uint8)
        decision = planner.plan(HighPolicyInput(
            episode_id="episode", scene_id="scene", step_id=0, instruction="Find the door.",
            rgb=frame, state_xyzyaw=np.zeros(4), recent_rgbs=[frame], recent_frame_indices=[0],
            rollout_metrics={"debug_dir": str(tmp_path)},
        ))
        assert decision.enabled
        [visible] = json.loads(keyframes.read_text())
        assert visible["id"] == "front_000000"
        saved_frames.append(visible["path"])
        if reset_provider:
            planner.reset()
        else:
            planner = build_high_policy(config)

    for path, shade in zip(saved_frames, (48, 180), strict=True):
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (shade, shade, shade)
