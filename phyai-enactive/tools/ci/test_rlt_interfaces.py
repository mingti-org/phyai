"""Contracts around imported RLT operators, policy horizons and operator cancellation."""

from __future__ import annotations
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.core.checkpoint.schema import validate_checkpoint_manifest
from tools.openpi.convert_openpi_pi05_to_policy import build_policy_pi05_config
from enactive.modeling.models.layerwise.action_flow.runtime import pi05_policy_input_metadata
from enactive.modeling.ops.arithmetic_spec import PIXEL_NORM_TENSOR_RESCALE_EAGER
from enactive.modeling.ops.attention_spec import VISION_ATTENTION_INPUT_DTYPE_EAGER
from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment
from enactive.runtime.simulator.continuous import resolve_client_chunk_execute_horizon


def test_absolute_import_configuration_is_consistent_before_weights_are_allocated():
    config = build_policy_pi05_config()
    assert config.operator("vision_attention") == VISION_ATTENTION_INPUT_DTYPE_EAGER
    assert config.to_dict()["vlm_config"]["attn_implementation"] == {"text_config": "eager"}
    config.use_absolute_trajectory = True
    config.dit_config["generator_cfg"]["use_absolute_trajectory"] = True
    manifest = {
        "schema": "checkpoint_manifest",
        "version": 1,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "runtime": {
            "artifact_stage": "converted_policy",
            "online_policy_contract": "manipulation",
            "action_horizon": 50,
            "valid_action_dim": 14,
            "trajectory_representation": "absolute_target",
        },
    }
    validate_checkpoint_manifest(manifest, config_payload=config.to_dict())
    assert config.dit_config["generator_cfg"]["action_horizon"] == 50


def test_actor_policy_horizon_does_not_change_reference_horizon():
    model = SimpleNamespace(
        config=SimpleNamespace(operator=lambda _name: PIXEL_NORM_TENSOR_RESCALE_EAGER),
        _pi05_policy_action_dim=32,
        _pi05_policy_action_horizon=50,
        action_prefix_training_max_delay_steps=0,
        _pi05_policy_normalizer=SimpleNamespace(action_dim=14),
        rlt_actor=SimpleNamespace(chunk_size=25),
    )
    metadata = pi05_policy_input_metadata(model)
    assert metadata["model_action_horizon"] == 50
    assert metadata["policy_action_horizon"] == 25
    assert metadata["supports_rtc"] is False
    assert (
        resolve_client_chunk_execute_horizon(
            {}, action_horizon=25, default_execute_horizon=metadata["default_execute_horizon"]
        )
        == 25
    )
    assert resolve_client_chunk_execute_horizon({}, action_horizon=50) == 25
    with pytest.raises(ValueError):
        resolve_client_chunk_execute_horizon({}, action_horizon=25, default_execute_horizon=50)


def test_stop_does_not_wait_for_start_bringup():
    environment = CobotRLEnvironment({"mode": "mock", "instruction": "move the test object"})
    entered, release = threading.Event(), threading.Event()

    class Client:
        timeout = 0.1

        def __init__(self):
            self.holds = 0

        def status(self):
            return {
                "episode_id": 0,
                "episode_active": False,
                "starting_worker": False,
                "stopping_worker": False,
                "motion_state": "held",
            }

        def start_episode(self):
            entered.set()
            release.wait(timeout=2)

        def request(self, path, body):
            assert path == "/v1/hold"
            self.holds += 1
            return {"held": True}

        def release(self):
            pass

    client = Client()
    environment.client = client
    try:
        environment.control({"action": "start", "episode_id": 0, "request_id": "start"})
        assert entered.wait(timeout=1)
        before = time.monotonic()
        environment.control({"action": "stop", "episode_id": 0, "request_id": "stop"})
        assert time.monotonic() - before < 0.5
        assert client.holds == 1
        release.set()
        environment._start_thread.join(timeout=1)
        assert client.holds == 2
    finally:
        release.set()
        environment.close()


def test_master_frame_is_explicit_and_is_not_a_relative_state_delta():
    from enactive.core.common.joint_action import JointPositionActionContract

    with pytest.raises(ValueError, match="absolute"):
        JointPositionActionContract(14, "chunk_anchor", (True,) * 14, reference_frame="master")
    contract = JointPositionActionContract(14, "absolute_target", (False,) * 14, reference_frame="master")
    assert contract.action_metadata()["reference_frame"] == "master"
    values = np.ones((2, 14), dtype=np.float32)
    np.testing.assert_array_equal(contract.to_absolute(values, np.zeros(14)), values)


@pytest.mark.parametrize("state", [np.zeros(9, dtype=np.float32), None])
def test_absolute_joint_action8_does_not_require_state8(state):
    from types import SimpleNamespace
    from enactive.core.common.joint_action import JointPositionActionContract
    from enactive.modeling.models.layerwise.action_flow.runtime import decode_pi05_policy_actions

    contract = JointPositionActionContract(8, "absolute_target", (False,) * 8)
    values = np.arange(80, dtype=np.float32).reshape(10, 8)
    for method in (contract.to_model_space, contract.to_absolute):
        np.testing.assert_array_equal(method(values, state), values)
        with pytest.raises(ValueError, match="shape"):
            method(np.zeros((10, 9)), state)
        with pytest.raises(ValueError, match="finite"):
            method(np.full((10, 8), np.nan), state)
    model = SimpleNamespace(
        _pi05_joint_position_action_contract=contract,
        _pi05_policy_normalizer=SimpleNamespace(denormalize_actions=lambda value: value),
    )
    np.testing.assert_array_equal(
        decode_pi05_policy_actions(model, {"action_pred_full": values[None]}, proprio_state=state), values
    )


def test_chunk_anchor_joint_action_still_requires_matching_state_width():
    from enactive.core.common.joint_action import JointPositionActionContract

    contract = JointPositionActionContract(8, "chunk_anchor", (True,) * 7 + (False,))
    values = np.arange(80, dtype=np.float32).reshape(10, 8)
    for method in (contract.to_model_space, contract.to_absolute):
        with pytest.raises(ValueError, match="state/action dimensions"):
            method(values, np.zeros(9, dtype=np.float32))
    state = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(contract.to_absolute(contract.to_model_space(values, state), state), values)


def test_native_stage1_identity_tracks_declared_assets_and_weights(tmp_path):
    import json
    from safetensors.torch import save_file
    from enactive.training.rl.common.rlt_assets import feature_identity

    policy_config = build_policy_pi05_config().to_dict()
    policy_config["prompt_path"] = "prompt.py"
    (tmp_path / "config.json").write_text(json.dumps(policy_config))
    (tmp_path / "prompt.py").write_text("MESSAGE_FORMAT = 'raw_text'\n")
    (tmp_path / "vla_metadata.json").write_text("{}")
    (tmp_path / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_manifest",
                "version": 1,
                "model_family": "layerwise",
                "metadata_file": "vla_metadata.json",
                "runtime": {"artifact_stage": "initialization"},
            }
        )
    )
    weights = tmp_path / "model.safetensors"
    save_file({"generator.weight": torch.ones(2)}, str(weights))
    first = feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16")
    assert "normalization.json" not in first["files"]
    assert "policy_tokenizer.model" not in first["files"]
    save_file({"generator.weight": torch.zeros(2)}, str(weights))
    assert feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16") != first
    # A report does not alter model execution; declared inference assets do.
    (tmp_path / "conversion_report.json").write_text("{}")
    assert (
        "conversion_report.json"
        not in feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16")["files"]
    )
    (tmp_path / "tokenizer_config.json").write_text('{"padding_side": "left"}')
    assert (
        "tokenizer_config.json"
        in feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16")["files"]
    )
    prompt = tmp_path / "prompt.py"
    prompt.write_text("MESSAGE = 'one'\n")
    policy_config["prompt_path"] = str(prompt)
    (tmp_path / "config.json").write_text(json.dumps(policy_config))
    with_prompt = feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16")
    prompt.write_text("MESSAGE = 'two'\n")
    assert feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16") != with_prompt
    weights.unlink()
    with pytest.raises(ValueError, match="requires model.safetensors"):
        feature_identity(tmp_path, compute_precision="bf16", parameter_precision="bf16")
