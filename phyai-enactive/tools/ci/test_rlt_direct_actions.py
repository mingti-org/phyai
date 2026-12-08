"""Relative environment commands remain distinct from anchored joint targets."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_imitation import RLTImitationModel, evaluate_actor
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION


def actor_config():
    return {
        "z_dim": 8, "proprio_dim": 8, "action_dim": 7, "chunk_size": 3, "hidden_dim": 16,
        "action_encoding": {
            "version": "direct_affine_v1", "scale": [0.5] * 7, "center": [0.1] * 7,
            "source_to_robot_scale": [-2.0] * 7, "source_to_robot_offset": [0.2] * 7,
        },
    }


def observation():
    return {"z_rl": torch.ones(2, 8), "proprio": torch.arange(16).float().reshape(2, 8),
            "ref_chunk": torch.full((2, 3, 7), 0.15)}


def test_direct_commands_are_invertible_without_subtracting_proprio():
    actor = RLTActor(**actor_config())
    obs = observation()
    encoded = actor.reference(obs)
    torch.testing.assert_close(encoded, torch.full((2, 3, 7), -0.4))
    torch.testing.assert_close(actor.encoding.decode(encoded, obs["proprio"]), obs["ref_chunk"])
    torch.testing.assert_close(actor.reference({**obs, "proprio": obs["proprio"] + 100}), encoded)
    assert actor.physical_actions(obs).shape == (2, 3, 7)
    # The reference can exceed actor bounds; encoding must not hide it by clipping.
    assert actor.reference({**obs, "ref_chunk": obs["ref_chunk"] + 10}).abs().gt(1).all()


def test_anchor_encoding_still_requires_matching_state_and_action_widths():
    config = actor_config()
    config["action_encoding"].update(version="chunk_anchor_v1", delta_mask=[True] * 7, center=[0.0] * 7)
    with pytest.raises(ValueError, match="matching joint proprio"):
        RLTActor(**config)


@pytest.mark.parametrize("change, message", [
    ({"delta_mask": [True] * 7}, "delta_mask"),
    ({"scale": [0.0] * 7}, "positive"),
    ({"source_to_robot_scale": [0.0] * 7}, "invertible"),
    ({"center": [float("nan")] * 7}, "finite"),
])
def test_direct_command_contract_rejects_ambiguous_or_invalid_coordinates(change, message):
    config = {**actor_config()["action_encoding"], **change}
    with pytest.raises(ValueError, match=message):
        RLTActionEncoding(7, config)


def test_direct_imitation_rejects_joint_weights_and_joint_unit_thresholds():
    actor = RLTActor(**actor_config())
    with pytest.raises(ValueError, match="Unknown imitation loss weight"):
        RLTImitationModel(actor, {'joint': 1.0, 'gripper': 1.0})
    with pytest.raises(ValueError, match="Explicit positive holdout thresholds"):
        evaluate_actor(actor, None, {'max_joint_mae_rad': .1, 'max_joint_error_rad': .2,
                                    'max_gripper_mae_m': .1, 'max_second_diff_ratio': 2.,
                                    'min_reference_response_gain': .25})


def test_direct_imitation_uses_all_dimensions_and_excludes_padding_from_derivatives():
    actor = RLTActor(**actor_config())
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
    obs = observation()
    target = torch.zeros(2, 3, 7)
    target[..., -1] = torch.tensor([.2, .5, .1])
    target[1, 2] = 1234.  # Invalid teacher steps must not enter any loss term.
    obs['ref_chunk'] = actor.encoding.decode(target, obs['proprio'])
    model = RLTImitationModel(actor, {'action': 2., 'velocity': 3., 'acceleration': 4.})
    result = model(obs, torch.tensor([[True, True, True], [True, True, False]]))
    expected = {'action': .59 / (5 * 7), 'velocity': .34 / (3 * 7), 'acceleration': .49 / 7}
    for name, value in expected.items():
        assert float(result[f'imitation_{name}']) == pytest.approx(value)
    assert float(result['loss'].detach()) == pytest.approx(sum(model.weights[name] * value for name, value in expected.items()))
    result['loss'].backward()
    assert actor.actor_mean.bias.grad.abs().sum() > 0


def test_direct_reference_intervention_preserves_invertible_coordinates(monkeypatch):
    actor = RLTActor(**actor_config())
    obs = observation()
    obs['ref_chunk'][1] = -.05
    original = obs['ref_chunk'].clone()
    expected = actor.reference(obs).flip(0)
    observed = {}

    def teacher(inputs, **kwargs):
        observed.update(inputs)
        return actor.reference(inputs)

    monkeypatch.setattr(actor, 'forward', teacher)
    monkeypatch.setattr(torch, 'randperm', lambda *args, **kwargs: torch.tensor([1, 0]))
    loss = RLTImitationModel(actor, {}, reference_intervention_prob=1.)(
        obs, torch.ones(2, 3, dtype=torch.bool))['loss']
    assert loss == 0
    torch.testing.assert_close(actor.reference(observed), expected)
    torch.testing.assert_close(observed['ref_chunk'], original.flip(0))
    assert torch.equal(obs['ref_chunk'], original)
    assert torch.equal(observed['proprio'], obs['proprio'])


def test_direct_holdout_reports_unrepresentable_raw_targets_and_blocks_admission(tmp_path, monkeypatch):
    from enactive.modeling.models.common.rlt_initialization import export_actor_initialization, load_actor_initialization
    from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, write_feature_cache

    actor = RLTActor(**actor_config())
    obs = {name: value[:1] for name, value in observation().items()}
    normalized = torch.full((1, 3, 7), .4)
    normalized[0, 0, 0] = 1.5
    normalized[:, 2] = 999.  # Excluded from representability, too.
    obs['ref_chunk'] = actor.encoding.decode(normalized, obs['proprio'])
    rows = [{'episode_id': 'heldout', 'frame_index': 0,
             'obs': {name: value[0] for name, value in obs.items()},
             'valid_mask': torch.tensor([True, True, False])}]
    write_feature_cache(rows, tmp_path / 'features', actor_config=actor_config(),
                        feature={'version': FEATURE_IDENTITY_VERSION}, reference_horizon=3, source={})
    monkeypatch.setattr(actor, 'forward', lambda inputs, **kwargs: actor.reference(inputs) * .5)
    thresholds = {'max_action_mae': 1., 'max_action_error': 1., 'min_reference_response_gain': .25}
    report = evaluate_actor(actor, RLTFeatureDataset(tmp_path / 'features'), thresholds)
    assert not report['passed'] and not report['checks']['reference_representable']
    assert all(value for name, value in report['checks'].items() if name != 'reference_representable')
    assert report['metrics']['reference_outside_fraction'] == pytest.approx(1 / 14)
    assert report['metrics']['reference_max_abs_normalized'] == pytest.approx(1.5)
    assert not any('_rad' in name or name.endswith('_m') for name in report['metrics'])
    export_actor_initialization(actor, tmp_path / 'component', actor_config=actor_config(), feature={},
                                training_episodes=['train'], validation_episodes=['heldout'], validation=report)
    with pytest.raises(ValueError, match='not passed episode holdout'):
        load_actor_initialization(RLTActor(**actor_config()), tmp_path / 'component')


def test_direct_actor_shared_trainer_improves_heldout_reference_and_exports_validation(tmp_path):
    import yaml
    from enactive.modeling.models.common.rlt_initialization import load_actor_initialization, validate_actor_initialization
    from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, write_feature_cache
    from enactive.training.rl.rlt_initialization import train_actor_initialization

    config = {**actor_config(), 'hidden_dim': 32}
    rows = []
    encoder = RLTActionEncoding(7, config['action_encoding'])
    for episode in range(4):
        for step in range(24):
            phase = step * .25 + episode * .07
            normalized = .4 * torch.sin(phase + torch.arange(3)[:, None] * .12 + torch.arange(7)[None] * .3)
            proprio = torch.linspace(-.2, .2, 8) + phase * .01
            rows.append({'episode_id': str(episode), 'frame_index': step,
                         'obs': {'z_rl': torch.sin(torch.arange(8) * .1 + phase), 'proprio': proprio,
                                 'ref_chunk': encoder.decode(normalized[None], proprio[None])[0]},
                         'valid_mask': torch.tensor([True, True, step % 4 != 0])})
    write_feature_cache(rows, tmp_path / 'features', actor_config=config,
                        feature={'version': FEATURE_IDENTITY_VERSION, 'teacher': 'fixed-synthetic-direct-commands'}, reference_horizon=3, source={})
    dataset = RLTFeatureDataset(tmp_path / 'features', ['3'])
    thresholds = {'max_action_mae': .04, 'max_action_error': .12, 'min_reference_response_gain': .25}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            before = evaluate_actor(RLTActor(**config), dataset, thresholds)
        settings = {'features': str(tmp_path / 'features'), 'output_dir': str(tmp_path / 'fit'),
                    'validation_episodes': ['3'], 'input_normalization': False,
                    'loss_weights': {'velocity': .05, 'acceleration': .01}, 'validation': thresholds,
                    'training': {'max_steps': 200, 'per_device_train_batch_size': 24, 'learning_rate': .003,
                                 'save_steps': 200, 'logging_steps': 200, 'seed': 1234, 'use_cpu': True}}
        path = tmp_path / 'fit.yaml'
        path.write_text(yaml.safe_dump(settings))
        result = train_actor_initialization(path)
        assert result['passed']
        manifest = validate_actor_initialization(result['component'])
        actor = RLTActor(**manifest['actor_config'])
        load_actor_initialization(actor, result['component'])
        after = evaluate_actor(actor, dataset, thresholds)
    finally:
        torch.set_num_threads(previous_threads)
    assert after['metrics']['action_mae_normalized'] < before['metrics']['action_mae_normalized'] * .2
    assert after['metrics']['reference_response_gain'] >= .25
    assert after['metrics']['reference_outside_fraction'] == 0.
    assert json.loads((Path(result['component']) / 'validation.json').read_text()) == after
    assert manifest['training_episodes'] == ['0', '1', '2'] and manifest['validation_episodes'] == ['3']
    assert not any('_rad' in name or name.endswith('_m') for name in after['metrics'])


@pytest.mark.parametrize("outer_autocast", [False, True])
def test_shared_policy_runtime_preserves_direct_commands(outer_autocast):
    from enactive.modeling.models.layerwise.action_flow.runtime import infer_action_flow_policy

    actor = RLTActor(**actor_config())
    obs = {key: value[:1] for key, value in observation().items()}
    model = SimpleNamespace(
        rlt_actor=actor, config=SimpleNamespace(policy_input={}),
        get_action=lambda **_: {"z_rl": obs["z_rl"]},
        _default_policy_num_inference_steps=2, _default_policy_model_action_dim=32,
        decode_policy_actions=lambda *args, **kwargs: obs["ref_chunk"][0].numpy(),
    )
    expected = actor.physical_actions(obs)[0]
    operator_dtypes = []
    handles = [module.register_forward_hook(lambda _m, _args, value: operator_dtypes.append(value.dtype))
               for module in actor.modules() if isinstance(module, torch.nn.Linear)]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=outer_autocast):
        result = infer_action_flow_policy(model, {"action_input": {"physical_state": obs["proprio"]}})
    for handle in handles:
        handle.remove()
    assert operator_dtypes and set(operator_dtypes) == {torch.float32}
    torch.testing.assert_close(result["physical_action_chunk"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("feature_dtype", [torch.float32, torch.bfloat16])
def test_direct_actor_portable_checkpoint_preserves_action_contract(tmp_path, feature_dtype):
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config

    model_config = tiny_rlt_config()
    model_config.dit_config["generator_cfg"]["action_dim"] = 7
    model = LayerwiseModel(model_config).to(dtype=feature_dtype).eval()
    source = tmp_path / "features"
    model.save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"portable tokenizer asset fixture")
    write_policy_export_contract(
        source, artifact_stage="initialization", action_horizon=3,
        runtime={"online_policy_contract": "manipulation", "trajectory_representation": "step_delta",
                 "parameter_precision": "fp32", "parameter_precision_overrides": {}},
        metadata_payload={}, policy_tokenizer_path=tokenizer,
    )
    actor = RLTActor(**actor_config()).eval()
    destination = tmp_path / "policy"
    model.export_rl_policy(output_dir=destination, actor_config=actor_config(),
                          actor_state=actor.state_dict(), feature_checkpoint=source, num_inference_steps=2)
    manifest = finalize_policy_checkpoint(destination, purpose="load")
    assert manifest["runtime"]["trajectory_representation"] == "step_delta"
    expected_precision = "bf16" if feature_dtype == torch.bfloat16 else "fp32"
    assert manifest["runtime"]["parameter_precision"] == expected_precision
    assert manifest["runtime"]["parameter_precision_overrides"] == (
        {"rlt_actor": "fp32"} if feature_dtype == torch.bfloat16 else {}
    )
    restored = LayerwiseModel.from_pretrained(destination, torch_dtype="auto").eval()
    assert next(restored.rlt_actor.parameters()).dtype == torch.float32
    assert restored.rlt_actor.proprio_dim == 8 and restored.rlt_actor.action_dim == 7
    assert restored.config.rlt_actor == actor_config()
    torch.testing.assert_close(restored.rlt_actor.physical_actions(observation()),
                               actor.physical_actions(observation()), rtol=0, atol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("count", [2, 3])
def test_real_rlinf_loss_updates_direct_actor_and_critic_without_joint_units(count):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from enactive.training.rl.policies.rlt import RLTActorCritic
    from tools.ci.test_rlt_session import NativeLoss

    torch.manual_seed(12)
    learner = NativeLoss(RLTActorCritic(actor_config()))
    learner.cfg.actor.model.update(native_actor=actor_config(), action_dim=7, num_action_chunks=3)
    learner.cfg.training = OmegaConf.create({})
    obs = observation()
    valid = (torch.arange(3) < count)[None].expand(2, -1)
    batch = {"curr_obs": obs, "next_obs": deepcopy(obs), "actions": torch.zeros(2, 21),
             "rewards": torch.zeros(2, 3), "dones": torch.ones(2, 1, dtype=torch.bool),
             "terminations": torch.ones(2, 1, dtype=torch.bool),
             "forward_inputs": {"valid_mask": valid, "bootstrap": torch.zeros(2, 1, dtype=torch.bool)}}
    initial = {name: value.detach().clone() for name, value in learner.model.named_parameters()}
    optimizer = torch.optim.Adam(learner.model.parameters(), lr=0.001)
    critic, _ = learner.forward_critic(batch)
    actor, _, metrics = learner.forward_actor(batch)
    assert torch.isfinite(critic) and torch.isfinite(actor)
    assert not any("_rad" in key or "_m_" in key for key in metrics)
    (critic + actor).backward()
    optimizer.step()
    changed = [name for name, value in learner.model.named_parameters() if not torch.equal(value, initial[name])]
    assert any(name.startswith("actor.") for name in changed)
    assert any(name.startswith("q_head.") for name in changed)
