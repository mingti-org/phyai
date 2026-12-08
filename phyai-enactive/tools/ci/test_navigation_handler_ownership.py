from __future__ import annotations

import asyncio
import importlib
import logging
from types import SimpleNamespace

import pytest
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from fastapi import HTTPException

from enactive.data.dagger.schema import DaggerConfig
from enactive.runtime.inference.navigation.high_policy import HighPolicyConfig
from enactive.runtime.inference.navigation.session_runtime import SessionRuntimeRegistry


def test_import_does_not_resolve_checkpoint_or_load_model(monkeypatch):
    from enactive.runtime.inference.navigation import handler

    def forbidden(*args, **kwargs):
        raise AssertionError("import attempted runtime construction")

    with monkeypatch.context() as patch:
        patch.setattr(handler.NavigationServerConfig, "from_env", forbidden)
        patch.setattr("enactive.modeling.models.common.registry.load_enactive_model", forbidden)
        module = importlib.reload(handler)
        assert callable(module.NavigationPolicyHandler)
        assert not hasattr(module, "app")
        assert not hasattr(module, "model")
    importlib.reload(handler)


class Request:
    def __init__(self, payload):
        self.payload = payload
        self.state = SimpleNamespace()

    async def json(self):
        return self.payload


def test_navigation_act_returns_motion_then_low_policy_replan(monkeypatch, tmp_path):
    from dataclasses import replace
    from pathlib import Path

    import numpy as np
    import torch
    from fastapi.testclient import TestClient

    from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.runtime.inference.navigation import handler as module
    from enactive.runtime.inference.navigation.high_policy import HighPolicyOutput
    from enactive.runtime.protocol import canonical_continuous_client_capabilities
    from tools.ci.test_understander_model import _processor, _vlm_config

    checkpoint = tmp_path / "checkpoint"
    processor = _processor()
    config_data = build_understander_backend("paligemma").build_action_flow_config_dict(
        vlm_config=_vlm_config(len(processor.tokenizer)), vlm_path=".", torch_dtype=torch.float32,
        device="cpu", action_dim=4, action_horizon=16, generator_hidden_size=16,
        generator_intermediate_size=32, generator_attention_layout="full",
        state_input_mode="gen", vlm_attn_implementation="sdpa",
    )
    config_data["vlm_config"].pop("processor_path", None)
    config_data["prompt_path"] = "scripts/configs/prompts/openpi_pi05_instruction.py"
    config_data["visual_memory"] = {
        "type": "native",
        "history": {"num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}},
    }
    begin_policy_export(checkpoint)
    processor.save_pretrained(checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        LayerwiseModel(ActionFlowConfig(**config_data)).save_pretrained(checkpoint)
    action_min = [0.28, -0.03, -0.03, -0.03]
    action_max = [0.32, 0.03, 0.03, 0.03]
    write_policy_export_contract(
        checkpoint, artifact_stage="initialization", action_horizon=16,
        runtime={"online_policy_contract": "navigation", "understander_image_resolution": [8, 8]},
        metadata_payload={"drone": {"statistics": {
            "state": {"drone": {"min": [-1.0] * 4, "max": [1.0] * 4}},
            "action": {"delta_pose": {"min": action_min, "max": action_max, "q01": action_min, "q99": action_max}},
        }}},
    )
    finalize_policy_checkpoint(checkpoint, purpose="load")

    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "off")
    planner = SimpleNamespace(
        reset=lambda: None,
        plan=lambda observation: HighPolicyOutput(enabled=True, segment_id=1, route_hint="Follow the hall."),
    )
    monkeypatch.setattr(module, "build_high_policy", lambda config: planner)
    config = replace(
        module.NavigationServerConfig.from_env(tmp_path),
        high_policy=HighPolicyConfig(mode="codex_agent", scheduler="segment"),
        debug_dir=tmp_path / "debug", record_requests_dir="", context_mix="none=1.0", num_inference_steps=2,
        save_server_debug=True, explain_mode="on",
        action_noise_mode="stable", runtime_path=None, compute_precision="fp32", compile_mode="none",
    )
    handler = module.NavigationPolicyHandler(config)
    observation = {
        "assignment_id": "test", "env_id": "hall", "episode_id": "one",
        "request_id": "motion", "request_sequence": 0, "step_id": 0,
        "instruction": "Find the door.", "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
        "rgb": np.full((8, 8, 3), 80, dtype=np.uint8).tolist(),
        "client_capabilities": canonical_continuous_client_capabilities(chunk_execute_horizon=2),
        "stop_endpoint_threshold_m": 0.05,
    }
    with TestClient(handler.app) as client:
        reply = client.post("/act", json={"observation": observation})
        assert reply.status_code == 200, reply.text
        motion = reply.json()
        assert "error" not in motion, motion
        assert motion["stop"] is False
        assert motion["high_policy_segment_action_call"] == 1
        chunk = np.asarray(motion["continuous_action"])
        assert chunk.shape == (16, 4) and np.isfinite(chunk).all()
        assert motion["chunk_execute_horizon"] == 2
        explain_dir = Path(motion["explain_dir"])
        assert (explain_dir / "replay_inputs.pt").is_file()
        assert (explain_dir / "metadata.json").is_file()
        assert len(list(config.debug_dir.rglob("infer_*.txt"))) == 1
        assert client.post("/act", json={"observation": observation}).json() == motion

        observed_endpoint = {
            **observation, "request_id": "endpoint", "request_sequence": 1, "step_id": 1,
            "state_xyzyaw": [0.3, 0.0, 0.0, 0.0], "stop_endpoint_threshold_m": 1.0,
        }
        invalid_reset = {
            **observation, "request_id": "invalid-reset", "reset": True,
            "client_capabilities": {**observation["client_capabilities"], "chunk_execute_horizon": 2.5},
        }
        invalid_reply = client.post("/act", json={"observation": invalid_reset})
        assert invalid_reply.status_code == 422, invalid_reply.text
        assert "client_capabilities.chunk_execute_horizon" in invalid_reply.json()["detail"]
        reply = client.post("/act", json={"observation": observed_endpoint})
        assert reply.status_code == 200, reply.text
        replan = reply.json()
        assert "error" not in replan, replan
        assert replan["replan_required"] is True and replan["stop"] is False
        assert replan.get("continuous_action") is None
        assert replan["control_event"]["type"] == "high_policy_replan"
        assert replan["segment_outcome"]["reason"] == "low_policy_stop"
        assert replan["segment_outcome"]["action_calls"] == 1


def _handler(tmp_path):
    from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler

    handler = NavigationPolicyHandler.__new__(NavigationPolicyHandler)
    handler.config = SimpleNamespace(
        hist_key_action_horizon=4,
        hist_token_horizon=16,
        understander_sampling_config={"mode": "latest"},
        debug_dir=tmp_path,
        high_policy=HighPolicyConfig(),
        save_server_debug=False,
        policy_memory_mode="episode",
    )
    handler.normalizer = None
    handler.task_normalizers = None
    handler.device = "cpu"
    handler.num_understander_images = 2
    handler.num_history_frames = 4
    handler.collector_config = DaggerConfig(output_dir=tmp_path / "dagger")
    handler.expected_dagger_config_sha256 = None
    handler.logger = logging.getLogger(__name__)
    handler._runtime_metadata = lambda: {"online_policy_contract": "navigation"}
    handler.session_registry = SessionRuntimeRegistry(
        handler._new_navigation_session,
        session_capacity=2,
        failure_factory=handler._session_failure,
        nonfatal_exception=lambda exc: isinstance(exc, HTTPException) and exc.status_code < 500,
    )
    return handler


def test_real_session_factory_isolates_history_and_request_retries(tmp_path):
    async def exercise():
        handler = _handler(tmp_path)
        seen = {}

        async def infer(runtime, request):
            seen[runtime.identity[-1]] = runtime
            runtime.episode_state.act_call_index += 1
            runtime.episode_state.last_summary = runtime.identity[-1]
            return {"calls": runtime.episode_state.act_call_index}

        handler._act_impl = infer

        def request(episode):
            return Request(
                {
                    "observation": {
                        "assignment_id": "run",
                        "env_id": episode,
                        "episode_id": episode,
                        "request_id": episode + "-0",
                        "request_sequence": 0,
                    }
                }
            )

        assert (await handler.act(request("one")))["calls"] == 1
        assert (await handler.act(request("one")))["calls"] == 1
        assert (await handler.act(request("two")))["calls"] == 1
        one, two = seen["one"], seen["two"]
        assert one.episode_state.history is not two.episode_state.history
        assert one.simulator is not two.simulator
        assert one.collector is not two.collector
        assert one.collector.config.output_dir != two.collector.config.output_dir
        assert one.episode_state.last_summary == "one"
        assert two.episode_state.last_summary == "two"
        one.episode_state.reset()
        assert one.episode_state.last_summary == ""
        assert two.episode_state.last_summary == "two"
        await handler.session_registry.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("missing", ["assignment_id", "env_id", "episode_id", "request_id", "request_sequence"])
def test_act_rejects_missing_canonical_identity_before_session_creation(tmp_path, missing):
    handler = _handler(tmp_path)
    payload = {"assignment_id": "run", "env_id": "env", "episode_id": "ep", "request_id": "req", "request_sequence": 0}
    payload.pop(missing)
    payload["task_id"] = "not-an-episode-alias"
    with pytest.raises(HTTPException) as error:
        asyncio.run(handler.act(Request({"observation": payload})))
    assert error.value.status_code == 422
    assert asyncio.run(handler.session_registry.metrics())["active_sessions"] == 0


def test_shutdown_closes_both_resources_and_reports_both_failures(tmp_path):
    handler = _handler(tmp_path)
    closed = []

    class Resource:
        def __init__(self, name):
            self.name = name

        async def close(self):
            closed.append(self.name)
            raise ValueError(self.name)

    handler.session_registry = Resource("registry")
    handler.artifact_writer = Resource("artifacts")
    with pytest.raises(RuntimeError, match="registry.*artifacts"):
        asyncio.run(handler.close_policy_runtime())
    assert closed == ["registry", "artifacts"]


def test_navigation_service_exposes_only_identity_scoped_lifecycle():
    from enactive.runtime.inference.service import create_policy_app

    app = create_policy_app(status=lambda: {}, act=lambda request: {}, episode_end=lambda request: {})
    paths = {route.path for route in app.routes}
    assert "/act" in paths and "/episode_end" in paths
    assert "/reset" not in paths


@pytest.fixture
def navigation_planner_session(tmp_path):
    import numpy as np

    from enactive.runtime.inference.navigation.act_stages import run_high_policy_stage
    from enactive.runtime.inference.service import create_policy_app

    handler = _handler(tmp_path)
    handler.config.high_policy = HighPolicyConfig.from_mapping({
        "provider": "codex_agent", "min_recent_frames": 1, "codex_agent": {"strict": True},
    })
    handler.config.visual_memory_config = {}
    handler.config.trajectory_representation = "step_delta"
    handler.config.hist_token_horizon = 16
    handler.high_policy_history_profiles = {}
    handler.session_registry = SessionRuntimeRegistry(
        handler._new_navigation_session, session_capacity=1, failure_factory=handler._session_failure,
        nonfatal_exception=lambda exc: isinstance(exc, HTTPException) and exc.status_code < 500,
    )
    runtimes = {}

    async def act_through_planner(runtime, request):
        async with runtime.episode_state.lock:
            payload = await request.json()
            obs = runtime.simulator.parse_request(payload)
            await handler._maybe_reset_episode(runtime, obs, tmp_path)
            runtimes[obs.scene_id] = runtime
            runtime.episode_state.history.understander_raw_frames.append(obs.rgb)
            runtime.episode_state.history.understander_state_buf.append(obs.state_xyzyaw)
            stage = await run_high_policy_stage(dict(
                self=handler, runtime=runtime, sim_obs=obs, obs=obs.raw, req_data=payload,
                act_call_index=0, current_global=None, current_state=obs.state_xyzyaw, current_step_id_int=0,
                current_view_rgbs={"front": obs.rgb}, debug_base_dir=tmp_path,
                gt_path_error_delta_m=None, gt_path_error_m=None, gt_progress_index=0, high_policy_output=None,
                high_policy_schedule_debug={}, history_scheduler_debug={}, instruction=obs.instruction, move_dist=0,
                planner_selected_history_indices=[0], raw_rgb_np=obs.rgb, replan_ack_token="",
                request_action_execute_horizon=1, segment_outcome_payload={}, selected_understander_sampling={},
                should_run_high_policy=True, step_id_for_stop=0,
            ))
            output = stage["high_policy_output"]
            return {"route_hint": output.route_hint if output is not None else ""}

    def reset(assignment, shade, request_id="reset"):
        return {"observation": {
            "assignment_id": assignment, "env_id": "env", "episode_id": "episode", "scene_id": assignment,
            "request_id": request_id, "request_sequence": 0, "reset": True, "step_id": 0,
            "instruction": "Find the door.", "state_xyzyaw": [0.0] * 4,
            "rgb": np.full((4, 4, 3), shade, dtype=np.uint8).tolist(),
        }}

    handler._act_impl = act_through_planner
    app = create_policy_app(status=handler.session_registry.metrics, act=handler.act, episode_end=handler.episode_end)
    return handler, app, reset, runtimes


def test_navigation_end_drains_cancelled_threaded_planner_before_reset(
    tmp_path, monkeypatch, navigation_planner_session,
):
    import json
    import threading

    import httpx
    from PIL import Image

    from enactive.runtime.inference.navigation.high_policy.codex_agent.policy import CodexAgentHighPolicy

    async def exercise():
        handler, app, reset, runtimes = navigation_planner_session
        entered, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def respond(planner, **_kwargs):
            scene = planner._scene_id
            if scene == "old":
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return {"tool_calls": [
                {"name": "write_notebook", "arguments": {"current_location": scene}},
                {"name": "navigate_enactive", "arguments": {"instruction": scene}},
            ]}

        monkeypatch.setattr(CodexAgentHighPolicy, "_next_response", respond)
        root = tmp_path / "high_policy/codex_agent/episode"
        manifest = root / "step_00000/visible_keyframes.json"
        terminal = {"assignment_id": "old", "env_id": "env", "episode_id": "episode", "event_id": "end"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            act = asyncio.create_task(client.post("/act", json=reset("old", 48)))
            await asyncio.wait_for(entered.wait(), 5)
            [old_keyframe] = json.loads(manifest.read_text())
            act.cancel()
            await asyncio.sleep(0)
            act.cancel()
            end = asyncio.create_task(client.post("/episode_end", json=terminal))
            try:
                done, _ = await asyncio.wait((end,), timeout=0.05)
                assert not done and not act.done()
                queued_reset = asyncio.create_task(client.post("/act", json=reset("old", 96, "queued-reset")))
                assert (await client.post("/act", json=reset("new", 180))).status_code == 409
                await asyncio.sleep(0)
            finally:
                release.set()

            with pytest.raises(asyncio.CancelledError):
                await act
            receipt = await asyncio.wait_for(end, 5)
            assert receipt.json()["status"] == "success"
            assert (await asyncio.wait_for(queued_reset, 5)).status_code == 409
            assert (await client.post("/episode_end", json=terminal)).json() == receipt.json()
            planner = runtimes["old"].high_policy_state
            assert runtimes["old"].closed
            assert not planner._keyframes and not planner.notebook.current_location and planner._active_segment is None
            assert (await client.post("/act", json=reset("old", 96, "late-reset"))).status_code == 409
            replacement = await client.post("/act", json=reset("new", 180))
            assert replacement.json()["route_hint"] == "new"
            assert json.loads((root / "notebook.json").read_text())["current_location"] == "new"
            [new_keyframe] = json.loads(manifest.read_text())
            assert old_keyframe["path"] != new_keyframe["path"]
            for keyframe, shade in ((old_keyframe, 48), (new_keyframe, 180)):
                with Image.open(keyframe["path"]) as image:
                    assert image.getpixel((0, 0)) == (shade, shade, shade)
        await handler.session_registry.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel_source", ["act", "end"])
def test_navigation_cancellation_interrupts_provider_backoff(monkeypatch, navigation_planner_session, cancel_source):
    from io import BytesIO
    from urllib.error import HTTPError

    import httpx

    from enactive.runtime.inference.common import openai_responses as transport
    from enactive.runtime.inference.navigation.high_policy.codex_agent import policy

    async def exercise():
        handler, app, reset, runtimes = navigation_planner_session
        handler.config.high_policy = HighPolicyConfig.from_mapping({
            "provider": "codex_agent", "min_recent_frames": 1, "strict": False,
        })
        loop = asyncio.get_running_loop()
        backoff = asyncio.Event()
        transport_calls = []

        def urlopen(request, *, timeout):
            transport_calls.append(request)
            if len(transport_calls) == 1:
                raise HTTPError(request.full_url, 429, "slow down", {"Retry-After": "2"}, BytesIO(b"fixture"))
            return BytesIO(b'{"tool_calls":[{"name":"navigate_enactive","arguments":{"instruction":"go"}}]}')

        def retry_responses(request, **kwargs):
            return transport.retry_responses(
                request, **kwargs, on_retry=lambda *_: loop.call_soon_threadsafe(backoff.set),
            )

        monkeypatch.setattr(policy, "resolve_endpoint_model_key", lambda *_: ("https://fixture.test", "model", "key"))
        monkeypatch.setattr(policy, "retry_responses", retry_responses)
        monkeypatch.setattr(transport.urllib.request, "urlopen", urlopen)
        terminal = {"assignment_id": "old", "env_id": "env", "episode_id": "episode", "event_id": "end"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            act = asyncio.create_task(client.post("/act", json=reset("old", 48)))
            try:
                await asyncio.wait_for(backoff.wait(), 5)
                if cancel_source == "act":
                    act.cancel()
                    done, _ = await asyncio.wait((act,), timeout=1)
                    assert act in done, "Cancelling /act did not interrupt provider backoff"
                    with pytest.raises(asyncio.CancelledError):
                        await act
                end = asyncio.create_task(client.post("/episode_end", json=terminal))
                done, _ = await asyncio.wait((end,), timeout=1)
                assert end in done, "End did not interrupt provider backoff"
                receipt = await end
                assert receipt.json()["status"] == "success"
                if cancel_source == "end":
                    assert (await act).status_code == 409
                assert len(transport_calls) == 1
                assert runtimes["old"].closed
                assert (await client.post("/episode_end", json=terminal)).json() == receipt.json()
                assert (await client.post("/act", json=reset("new", 180))).json()["route_hint"] == "go"
            finally:
                await asyncio.gather(act, return_exceptions=True)
                await handler.session_registry.close()

    asyncio.run(exercise())


def test_act_rejects_identity_outside_observation(tmp_path):
    handler = _handler(tmp_path)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            handler.act(
                Request(
                    {
                        "assignment_id": "run",
                        "env_id": "env",
                        "episode_id": "episode",
                        "request_id": "request",
                        "request_sequence": 0,
                        "observation": {},
                    }
                )
            )
        )
    assert error.value.status_code == 422


@pytest.mark.parametrize("task_stats,representation,action_dim,inject_pose,deploy", [
    (False, "step_delta", 4, False, None), (True, "step_delta", 4, False, None),
    (True, "chunk_anchor", 4, False, None), (True, "step_delta", 7, False, None),
    (True, "step_delta", 4, True, None),
    (False, "step_delta", 4, False, "overrides"), (False, "step_delta", 4, False, "yaml-and-overrides"),
])
def test_explicit_constructor_builds_service_with_config_only_collector(
    monkeypatch, tmp_path, task_stats, representation, action_dim, inject_pose, deploy,
):
    import json
    import struct
    from dataclasses import replace
    from pathlib import Path
    import torch
    from enactive.runtime.inference.navigation import handler as module

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    prompt_path = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/cot_current4view_only.py"
    ActionFlowConfig(**{
        "model_type": "layerwise", "generator_core": "action_flow", "prompt_path": str(prompt_path),
        "visual_memory": {"type": "native", "history": {
            "num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"},
        }},
    }).save_pretrained(checkpoint)
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    header += b" " * (-len(header) % 8)
    (checkpoint / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)
    (checkpoint / "vla_metadata.json").write_text("{}")
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "off")
    monkeypatch.delenv("ENACTIVE_SIM_INFERENCE_RUNTIME", raising=False)
    monkeypatch.delenv("ENACTIVE_SIM_COMPUTE_PRECISION", raising=False)
    monkeypatch.delenv("ENACTIVE_SIM_COMPILE_MODE", raising=False)
    expected_precision, expected_compile_mode = "fp32", "none"
    if deploy is not None:
        expected_precision = "bf16"
        expected_compile_mode = "default" if deploy == "overrides" else "none"
        monkeypatch.setenv("ENACTIVE_SIM_COMPUTE_PRECISION", expected_precision)
        monkeypatch.setenv("ENACTIVE_SIM_COMPILE_MODE", expected_compile_mode)
    if deploy == "yaml-and-overrides":
        runtime_path = tmp_path / "inference.yaml"
        runtime_path.write_text("inference:\n  compute_precision: fp32\n  compile_mode: default\n", encoding="utf-8")
        monkeypatch.setenv("ENACTIVE_SIM_INFERENCE_RUNTIME", str(runtime_path))
    normalization_path = None
    if task_stats:
        from enactive.core.common.navigation_normalization import NavigationNormalization
        from tools.ci.test_task_navigation_normalization import pair
        normalization_path = tmp_path / "task-stats.json"
        normalization_path.write_text(json.dumps(NavigationNormalization((("vln", pair()),)).to_dict()))
    config = replace(
        module.NavigationServerConfig.from_env(Path.cwd()), context_mix="none=1.0", debug_dir=tmp_path / "debug",
        normalization_path=str(normalization_path) if normalization_path is not None else None,
        trajectory_representation=representation, action_dim=action_dim,
    )

    class Model(torch.nn.Module):
        config = SimpleNamespace(inject_rel_pose_generator=inject_pose)
        inference_settings = None

        def to(self, device):
            return self
        def eval(self):
            return self

        def configure_inference_runtime(self, *, compile_mode, training):
            self.inference_settings = (compile_mode, training)

    model = Model()
    monkeypatch.setattr(module, "load_enactive_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(module.AutoProcessor, "from_pretrained", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(module, "MetadataNormalizer", lambda *args, **kwargs: SimpleNamespace(
        action_norm_mode="minmax", reduce_action_horizon_stats=False,
        action_q01=torch.zeros(4), action_q99=torch.ones(4)))
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)

    def no_collector_before_request(*args, **kwargs):
        raise AssertionError("collector was constructed before a session request")
    monkeypatch.setattr(module, "DaggerCollector", no_collector_before_request)
    if task_stats and (representation != "step_delta" or action_dim != 4 or inject_pose):
        with pytest.raises(ValueError, match="Task navigation normalization"):
            module.NavigationPolicyHandler(config)
        return
    handler = module.NavigationPolicyHandler(config)
    assert bool(handler.task_normalizers) is task_stats
    assert handler.config is config
    assert handler.model is model
    assert handler.inference_runtime.precision.compute_precision == expected_precision
    assert handler.dtype == {"bf16": torch.bfloat16, "fp32": torch.float32}[expected_precision]
    assert model.inference_settings == (expected_compile_mode, False)
    assert handler.collector_config.output_dir == config.debug_dir / "_dagger"
    assert "/reset" not in {route.path for route in handler.app.routes}
    asyncio.run(handler.close_policy_runtime())


@pytest.mark.parametrize("field,value", [
    ("stop_endpoint_threshold_m", "0.2"), ("stop_endpoint_threshold_m", None),
    ("motion_yaw_tolerance_deg", None), ("motion_yaw_tolerance_deg", True),
])
def test_malformed_motion_contract_fails_before_episode_reset(tmp_path, field, value):
    import numpy as np
    from enactive.runtime.inference.navigation.stop_gate import StopGateConfig
    from enactive.runtime.simulator.canonical import CanonicalAdapter
    from enactive.runtime.simulator.continuous import canonical_continuous_client_capabilities

    async def exercise():
        handler = _handler(tmp_path)
        handler.stop_gate_config = StopGateConfig()
        recorded = []
        handler.request_recorder = SimpleNamespace(record=lambda *a, **kw: recorded.append(kw))
        state = SimpleNamespace(lock=asyncio.Lock(), last_summary="existing episode")
        runtime = SimpleNamespace(episode_state=state, simulator=CanonicalAdapter(debug_dir_fallback=tmp_path))

        async def forbidden_reset(*args):
            raise AssertionError("malformed request reset an episode")

        handler._maybe_reset_episode = forbidden_reset
        request = Request({"observation": {
            "rgb": np.zeros((2, 2, 3), dtype=np.uint8), "state_xyzyaw": [0., 0., 0., 0.],
            "client_capabilities": canonical_continuous_client_capabilities(), field: value, "reset": True,
        }})
        with pytest.raises(HTTPException) as error:
            await handler._act_impl(runtime, request)
        assert error.value.status_code == 422
        assert field in str(error.value.detail)
        assert state.last_summary == "existing episode"
        assert len(recorded) == 1
        await handler.session_registry.close()

    asyncio.run(exercise())
