"""Action-contract regressions: calibration, anchor time, receipts and deployment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.runtime.simulator.agx_cobot.calibration import AgxCobotMasterCalibration, rlt_action_encoding


def calibration(tmp_path):
    report = tmp_path / "calibration.json"
    # Include reversed direction and nonzero offsets. Gripper fits MUST be ignored.
    report.write_text(
        json.dumps({"joint_mapping": [{"index": i, "scale": -1.2 if i % 2 else 0.8, "offset": 0.3} for i in range(14)]})
    )
    return report


def actor_config(tmp_path):
    return {
        "z_dim": 8,
        "proprio_dim": 14,
        "action_dim": 14,
        "chunk_size": 3,
        "hidden_dim": 16,
        "action_encoding": rlt_action_encoding(
            {"version": "chunk_anchor_v1", "joint_delta_scale": [0.2] * 12, "gripper_range": [0.0, 0.1]},
            calibration_path=calibration(tmp_path),
        ),
    }


def test_nonidentity_calibration_roundtrip_fixed_anchor_and_absolute_grippers(tmp_path):
    actor = RLTActor(**actor_config(tmp_path))
    proprio = torch.full((1, 14), 1.2)
    normalized = torch.full((1, 3, 14), 0.5)
    normalized[0, :, [6, 13]] = -0.4
    source = actor.encoding.decode(normalized, proprio)
    robot = actor.encoding.to_robot(source)
    arm = actor.encoding.delta_mask
    torch.testing.assert_close(robot[..., arm], torch.full((1, 3, 12), 1.3))
    torch.testing.assert_close(robot[..., ~arm], torch.full((1, 3, 2), 0.03))
    torch.testing.assert_close(actor.encoding.encode(source, proprio), normalized, atol=1e-6, rtol=0)
    # Match the actual gateway mapping; no master-puppet subtraction or double calibration.
    gateway = AgxCobotMasterCalibration.from_json(calibration(tmp_path))
    np.testing.assert_allclose(
        gateway.puppet_targets(source[0, 0].numpy(), proprio[0].numpy()), robot[0, 0].numpy(), atol=1e-6
    )
    shifted = proprio + 0.04
    different_anchor = actor.encoding.encode(source, shifted)
    torch.testing.assert_close(different_anchor[..., arm], normalized[..., arm] - 0.2, atol=1e-6, rtol=0)
    torch.testing.assert_close(different_anchor[..., ~arm], normalized[..., ~arm], atol=1e-6, rtol=0)


@pytest.mark.parametrize("generic_input", [False, True])
def test_exported_policy_runtime_decodes_actor_output_through_same_contract(tmp_path, monkeypatch, generic_input):
    from enactive.modeling.models.layerwise.action_flow.runtime import infer_action_flow_policy

    actor = RLTActor(**actor_config(tmp_path))
    state = torch.ones(1, 14)
    features = {
        "z_rl": torch.zeros(1, 8),
        "proprio": state,
        "ref_chunk": actor.encoding.decode(torch.zeros(1, 3, 14), state),
    }
    model = SimpleNamespace(rlt_actor=actor, get_action=lambda **_: {"z_rl": features["z_rl"]},
                            config=SimpleNamespace(policy_input={} if generic_input else None),
                            _default_policy_num_inference_steps=2, _default_policy_model_action_dim=14,
                            decode_policy_actions=lambda *args, **kwargs: features["ref_chunk"][0].numpy())
    monkeypatch.setattr("enactive.modeling.models.layerwise.action_flow.runtime.pi05_policy_inference_kwargs", lambda _: {})
    output = infer_action_flow_policy(model, {"action_input": {"physical_state": state}})
    torch.testing.assert_close(output["physical_action_chunk"], actor.physical_actions(features)[0])
    restored = RLTActor(**actor_config(tmp_path))
    restored.load_state_dict(actor.state_dict())
    torch.testing.assert_close(restored.physical_actions(features), actor.physical_actions(features), rtol=0, atol=0)


def test_hf_bf16_load_keeps_actor_weights_and_calibration_in_fp32(tmp_path):
    from transformers import PretrainedConfig, PreTrainedModel

    class TinyPolicy(PreTrainedModel):
        config_class = PretrainedConfig
        _keep_in_fp32_modules_strict = ["rlt_actor"]

        def __init__(self, config):
            super().__init__(config)
            self.backbone = torch.nn.Linear(2, 2)
            self.rlt_actor = RLTActor(**config.actor)
            self.post_init()

    config = PretrainedConfig(actor=actor_config(tmp_path))
    model = TinyPolicy(config)
    path = tmp_path / "exported"
    model.save_pretrained(path)
    restored = TinyPolicy.from_pretrained(path, torch_dtype=torch.bfloat16)
    assert restored.backbone.weight.dtype == torch.bfloat16
    for name, expected in model.rlt_actor.state_dict().items():
        actual = restored.rlt_actor.state_dict()[name]
        assert actual.dtype == expected.dtype, name
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_stochastic_actor_is_bounded_without_any_warmup_or_gate(tmp_path):
    config = actor_config(tmp_path)
    config["action_std"] = [100.0] * 14
    actor = RLTActor(**config)
    obs = {"z_rl": torch.zeros(1, 8), "proprio": torch.ones(1, 14)}
    obs["ref_chunk"] = actor.encoding.decode(torch.full((1, 3, 14), 1.5), obs["proprio"])
    assert actor.reference(obs).abs().gt(1).all()  # The teacher is not silently clipped.
    assert actor(obs, deterministic=False).abs().le(1).all()


def test_current_recipe_represents_wide_reference_and_keeps_execution_limits(tmp_path, monkeypatch):
    """A wide teacher fits actor coordinates; the gateway still limits execution."""
    from pathlib import Path
    import yaml
    from enactive.runtime.simulator.agx_cobot.client import (
        load_agx_cobot_config,
        validate_agx_cobot_action_response,
    )
    from enactive.runtime.simulator.continuous import (
        CONTINUOUS_SCHEMA_VERSION,
        JOINT_ACTION_FORMAT,
        JOINT_EXECUTION_SEMANTICS,
    )
    from enactive.training.rl.backends.agx_cobot import AgxCobotBackend

    repo = Path(__file__).resolve().parents[2]
    recipe = yaml.safe_load((repo / "scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml").read_text())
    monkeypatch.setattr(
        "enactive.core.checkpoint.policy_loader.validate_loadable_policy_checkpoint",
        lambda _: {"runtime": {"trajectory_representation": "absolute_target"}},
    )
    monkeypatch.setattr(
        "enactive.core.checkpoint.metadata.load_joint_position_action_contract",
        lambda *args: SimpleNamespace(reference_frame="master", representation="absolute_target"),
    )
    recipe["env"]["agx_cobot"]["calibration"] = str(calibration(tmp_path))
    summary = AgxCobotBackend().validate_config(recipe, common={"algorithm": "rlt_ac", "action_dim": 14})
    numeric = summary["action_encoding"]
    actor = RLTActor(z_dim=8, proprio_dim=14, action_dim=14, chunk_size=25, hidden_dim=16, action_encoding=numeric)
    anchor = torch.zeros(1, 14)
    anchor[:, 8] = 0.5
    robot_target = anchor[:, None].repeat(1, 25, 1)
    robot_target[:, :, 8] += 0.779208
    robot_target[:, :, [6, 13]] = 0.1
    source_target = (robot_target - actor.encoding.source_to_robot_offset) / actor.encoding.source_to_robot_scale
    reference = actor.encoding.encode(source_target, anchor)
    assert reference.abs().max() <= 1 + 1e-6
    torch.testing.assert_close(
        actor.encoding.to_robot(actor.encoding.decode(reference, anchor)), robot_target, atol=1e-6, rtol=0
    )
    # Increasing the actor scale must leave absolute gripper opening unchanged.
    for sign, opening in ((-1.0, 0.0), (1.0, 0.1)):
        bound = torch.full((1, 25, 14), sign)
        decoded = actor.encoding.decode_robot(bound, anchor)
        torch.testing.assert_close(decoded[:, :, [6, 13]], torch.full((1, 25, 2), opening))
        torch.testing.assert_close(
            (decoded - anchor[:, None])[:, :, actor.encoding.delta_mask], torch.full((1, 25, 12), 0.8 * sign)
        )
    profile = load_agx_cobot_config(repo / "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml")
    response = {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_reference_frame": "robot",
        "action_unit": {},
        "valid_action_dim": 14,
        "action_horizon": 25,
        "chunk_execute_horizon": 25,
        "continuous_action": robot_target[0].numpy().tolist(),
    }
    executed = validate_agx_cobot_action_response(
        response,
        current_state=anchor[0].numpy(),
        config=profile,
        expected_execute_horizon=25,
    )
    assert executed[-1, 8] < robot_target[0, -1, 8]
    assert np.max(np.abs(executed[:, 8] - anchor[0, 8].item())) <= 0.650001
    steps = np.diff(np.vstack([anchor.numpy(), executed]), axis=0)
    assert np.all(np.abs(steps) <= np.asarray(profile.max_step_delta) + 1e-6)
