"""Online RLT builds Model-owned networks with independent backend coordinates."""

from copy import deepcopy

import pytest
import torch
import yaml
from omegaconf import OmegaConf

pytest.importorskip("rlinf")

from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm
from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from tools.ci.test_arx_rlt_backend import _PRESET, _REPO, _checkpoint_fixture


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    value = load_rl_config(_PRESET)
    value["model"]["config"] = {"model": {
        "model_type": "layerwise", "generator_core": "action_flow", "rlt": {"embed_dim": 8},
        "rlt_head": {
            "component_type": "rlt_actor_critic", "component_version": 1,
            "actor": {"hidden_dims": [16, 12], "output_activation": "identity", "action_std": 0.003},
            "critic": {"hidden_dims": [9, 7], "num_q_heads": 3,
                       "input_projection": {"z_dim": 4, "proprio_dim": 3, "action_dim": 5}},
        },
    }}
    value["training"].update(output_dir=str(tmp_path / "run"), journal_dir=str(tmp_path / "journal"))
    value["rollout"]["chunk_size"] = 3
    return value


def _worker(recipe):
    plan = RLTAlgorithm().build_config(recipe, config_path=_PRESET, rlinf_root=_REPO / "third_party/RLinf", evaluate=False)
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(plan)
    return worker


def test_model_controls_actual_online_graph_gradients_and_state_reload(recipe, tmp_path):
    from rlinf.models.embodiment.base_policy import ForwardType

    worker = _worker(recipe)
    model = worker.model_provider_func()
    assert len(model.q_head.qs) == 3
    assert [(layer.in_features, layer.out_features) for layer in model.q_head.qs[0].net
            if isinstance(layer, torch.nn.Linear)] == [(12, 9), (9, 7), (7, 1)]
    assert model.actor.output_activation == "identity"
    assert worker.cfg.contract.version == 5
    assert not {"critic_input_projection", "action_std", "output_activation"} & set(worker.cfg.algorithm)
    observations = {"z_rl": torch.randn(2, 8), "proprio": torch.randn(2, 14),
                    "ref_chunk": torch.randn(2, 3, 14), "valid_mask": torch.ones(2, 3, dtype=torch.bool)}
    actions = model(ForwardType.SAC, observations, bc_prediction_source="mean")[0]
    values = model(ForwardType.SAC_Q, observations, actions)
    assert values.shape == (2, 3)
    values.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.q_head.parameters())
    assert model.actor.actor_mean.weight.grad.abs().sum() > 0
    path = tmp_path / "head.pt"
    torch.save(model.state_dict(), path)
    restored = worker.model_provider_func()
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    torch.testing.assert_close(restored(ForwardType.SAC_Q, observations, actions), values, rtol=0, atol=0)


def test_model_projection_changes_without_changing_algorithm_or_backend(recipe, monkeypatch):
    first = _worker(recipe)
    metadata = OmegaConf.to_container(first.cfg.env.train.run_metadata, resolve=True)
    monkeypatch.setattr("enactive.training.rl.launcher._run_metadata", lambda **kwargs: metadata)
    second_recipe = deepcopy(recipe)
    second_recipe["model"]["config"]["model"]["rlt_head"]["critic"]["input_projection"] = None
    second = _worker(second_recipe)
    assert first.cfg.algorithm == second.cfg.algorithm
    assert first.cfg.env == second.cfg.env
    assert first.cfg.contract_digest != second.cfg.contract_digest
    assert first.model_provider_func().critic_input_projection is not None
    assert second.model_provider_func().critic_input_projection is None
    second.cfg.actor.model.head_component.num_q_heads = 4
    with pytest.raises(ValueError, match="component differs"):
        second.model_provider_func()


@pytest.mark.parametrize("field,value", [
    ("action_std", 0.002), ("output_activation", "tanh"), ("critic_input_projection", None),
    ("action_encoding", {"version": "chunk_anchor_v1"}),
])
def test_algorithm_cannot_choose_network_structure(recipe, field, value):
    recipe["algorithm"][field] = value
    with pytest.raises(ValueError, match=rf"algorithm\.{field} is retired"):
        validate_rl_config(recipe)


def test_complete_model_and_frozen_checkpoint_contract_are_required(recipe):
    missing = deepcopy(recipe)
    del missing["model"]["config"]
    with pytest.raises(ValueError, match="complete Model"):
        validate_rl_config(missing)
    recipe["model"]["config"]["model"]["rlt"]["embed_dim"] = 16
    with pytest.raises(ValueError, match="mismatch|checkpoint-owned"):
        validate_rl_config(recipe)


def test_online_job_resolves_model_relative_to_job_and_keeps_backend_coordinates(recipe, tmp_path):
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump(recipe["model"]["config"]))
    recipe["model"]["config"] = "model.yaml"
    job = tmp_path / "run.yaml"
    job.write_text(yaml.safe_dump(recipe))
    resolved = load_rl_config(job)
    summary = validate_rl_config(resolved)
    assert summary["model_config"]["rlt_head"]["actor"]["output_activation"] == "identity"
    assert summary["action_encoding"]["scale"][0] == 0.3
    resolved["env"]["arx"]["action_encoding"]["output_activation"] = "tanh"
    with pytest.raises(ValueError, match="belongs to Model"):
        validate_rl_config(resolved)
