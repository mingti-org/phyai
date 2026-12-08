"""Model-owned RLT head construction, portable artifacts and online parity."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
import yaml

from enactive.modeling.components.catalog import get_component_spec
from enactive.modeling.components.rlt import bind_rlt_actor_critic_inputs, normalize_rlt_actor_critic_model
from enactive.modeling.models.common import component_factory
from enactive.modeling.models.common.component_factory import build_component, normalize_component_model_config
from enactive.modeling.models.common.rlt_actor import RLTActor


ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
MODEL = {"component_type": "rlt_actor_critic", "component_version": 1}
PROJECTION = {"z_dim": 4, "action_dim": 5, "proprio_dim": 2}


def _inputs():
    return {
        "z_dim": 5, "proprio_dim": 3, "action_dim": 2, "chunk_size": 3,
        "action_encoding": {
            "version": "direct_affine_v1", "scale": [0.4, 0.2], "center": [0.0, 0.1],
            "source_to_robot_scale": [-2.0, 3.0], "source_to_robot_offset": [0.5, -0.1],
        },
    }


def _batch():
    generator = torch.Generator().manual_seed(123)
    obs = {
        "z_rl": torch.randn(3, 5, generator=generator), "proprio": torch.randn(3, 3, generator=generator),
        "ref_chunk": torch.randn(3, 4, 2, generator=generator),
        "valid_mask": torch.tensor([[True, True, False], [True, False, False], [True, True, True]]),
    }
    return obs, torch.randn(3, 3, 2, generator=generator)


def test_canonical_yaml_matches_defaults_and_catalog():
    yaml_config = {"model": yaml.safe_load(PRESET.read_text())["model"]["rlt_head"]}
    canonical = normalize_component_model_config(yaml_config)
    assert {"model": canonical} == yaml_config
    assert canonical == normalize_rlt_actor_critic_model({"model": MODEL})
    assert canonical["actor"] == {"hidden_dims": [256] * 3, "output_activation": "identity", "action_std": 0.002}
    assert canonical["critic"] == {
        "hidden_dims": [256] * 3, "num_q_heads": 2, "input_projection": {"z_dim": 128, "action_dim": 128, "proprio_dim": 32},
    }
    catalog = get_component_spec("action_head", MODEL["component_type"])
    assert (catalog.config_scope, catalog.config_key, catalog.config_value) == ("model", "model.rlt_head", MODEL)
    assert catalog.property_dict()["component_version"] == 1
    assert catalog.name in component_factory.registered_component_types()


def test_cold_registry_normalization_does_not_import_network_or_rlinf():
    subprocess.run([sys.executable, "-c", "\n".join((
        "import sys",
        "from enactive.modeling.models.common.component_factory import normalize_component_model_config",
        f"assert normalize_component_model_config({{'model': {MODEL!r}}})['component_type'] == 'rlt_actor_critic'",
        "assert 'enactive.modeling.components.rlt.model' not in sys.modules",
        "assert 'rlinf' not in sys.modules",
    ))], check=True, cwd=ROOT)


def test_registry_uses_selected_schema_without_resolving_constructor(monkeypatch):
    monkeypatch.setattr(component_factory, "_COMPONENT_TYPES", component_factory._COMPONENT_TYPES.copy())
    component_factory.register_component_type("schema_probe", "unavailable:Network", model_config_normalizer=lambda config: config["model"])
    assert normalize_component_model_config({"model": {"component_type": "schema_probe", "value": 7}})["value"] == 7
    component_factory.register_component_type("build_only", "unavailable:Network")
    with pytest.raises(ValueError, match="no configuration schema"):
        normalize_component_model_config({"model": {"component_type": "build_only"}})
    with pytest.raises(ValueError, match="unknown component_type"):
        normalize_component_model_config({"model": {"component_type": "absent_probe"}})
    with pytest.raises(ValueError, match=r"model\.component_type"):
        normalize_component_model_config({"component_type": "schema_probe"})


@pytest.mark.parametrize("section,field,value", [
    ("root", "runtime", {}), ("model", "weights", "file"), ("model", "backend", "robot"),
    ("model", "action_horizon", 3), ("model", "objectives", {}), ("model", "data", {}),
    ("actor", "z_dim", 5), ("actor", "action_encoding", {}), ("critic", "learning_rate", 0.01),
    ("critic", "input_projection", {**PROJECTION, "extra": 1}), ("critic", "input_projection", {"z_dim": 1}),
    ("actor", "hidden_dims", []), ("actor", "hidden_dims", [True]), ("critic", "num_q_heads", 0),
    ("actor", "action_std", float("inf")), ("actor", "action_std", [0.0]), ("actor", "output_activation", "relu"),
])
def test_model_rejects_other_owners_and_invalid_structure(section, field, value):
    config = {"model": {**MODEL, "actor": {}, "critic": {}}}
    if section == "root":
        config[field] = value
    elif section == "model":
        config["model"][field] = value
    else:
        config["model"][section][field] = value
    with pytest.raises(ValueError):
        normalize_component_model_config(config)


@pytest.mark.parametrize("version", [None, True, "1", 1.0, 2])
def test_version_checked_at_schema_and_constructor(version):
    with pytest.raises(ValueError, match="component_version"):
        normalize_rlt_actor_critic_model({"model": {**MODEL, "component_version": version}})
    pytest.importorskip("rlinf")
    with pytest.raises(ValueError, match="component_version"):
        build_component({**MODEL, "component_version": version, "actor_config": _inputs()})


def test_binding_preserves_only_cache_coordinates_without_mutation_or_rng_use():
    model = normalize_rlt_actor_critic_model({"model": {**MODEL, "actor": {"hidden_dims": [13, 7]}}})
    inputs = _inputs()
    cache = {**deepcopy(inputs), "hidden_dim": 11, "action_std": [0.7, 0.3], "input_normalization": True}
    cache["action_encoding"]["output_activation"] = "tanh"
    original = deepcopy(cache)
    rng = torch.get_rng_state()
    bound = bind_rlt_actor_critic_inputs(model, cache)
    assert torch.equal(rng, torch.get_rng_state())
    assert cache == original
    assert bound == bind_rlt_actor_critic_inputs(model, inputs, strict_inputs=True)
    assert bound["actor_config"] == {
        **inputs, "action_encoding": {**inputs["action_encoding"], "output_activation": "identity"},
        "action_std": [0.002, 0.002], "hidden_dims": [13, 7],
    }
    with pytest.raises(ValueError, match="only one"):
        bind_rlt_actor_critic_inputs(model, {**cache, "hidden_dims": [11] * 3})
    with pytest.raises(ValueError, match="only one"):
        RLTActor(**cache, hidden_dims=[11] * 3)


@pytest.mark.parametrize("field,value", [
    ("hidden_dims", [7, 7]), ("action_std", [0.5, 0.5]), ("input_normalization", True),
    ("critic_hidden_dims", [5]), ("action_encoding.output_activation", "tanh"), ("action_encoding.extra", 9),
])
def test_portable_inputs_reject_structural_and_unknown_fields(field, value):
    inputs = _inputs()
    if field.startswith("action_encoding."):
        inputs["action_encoding"][field.split(".")[1]] = value
    else:
        inputs[field] = value
    with pytest.raises(ValueError, match="unknown fields"):
        bind_rlt_actor_critic_inputs(MODEL, inputs, strict_inputs=True)


@pytest.mark.parametrize("changes", [
    {"scale": [0.4]}, {"scale": [0.0, 0.2]}, {"source_to_robot_scale": [0.0, 1.0]}, {"center": [float("nan"), 0.0]},
    {"delta_mask": [False, False]}, {"version": "chunk_anchor_v1"}, {"version": "unknown"},
    {"version": "chunk_anchor_v1", "delta_mask": [True, False], "center": [2.0, 0.0]},
])
def test_binding_validates_the_actual_encoding_before_build(changes):
    inputs = _inputs()
    inputs["action_encoding"].update(changes)
    with pytest.raises(ValueError):
        bind_rlt_actor_critic_inputs(MODEL, inputs)


def test_binding_admits_anchored_coordinates_and_checks_widths_and_std():
    inputs = _inputs()
    inputs["action_encoding"].update(version="chunk_anchor_v1", delta_mask=[True, False])
    with pytest.raises(ValueError, match="matching joint proprio"):
        bind_rlt_actor_critic_inputs(MODEL, inputs)
    inputs["proprio_dim"] = inputs["action_dim"]
    assert bind_rlt_actor_critic_inputs(MODEL, inputs)["actor_config"]["action_encoding"]["delta_mask"] == [True, False]
    for invalid_std in ([0.2], 1e-100):
        with pytest.raises(ValueError, match="action_std"):
            bind_rlt_actor_critic_inputs({**MODEL, "actor": {"action_std": invalid_std}}, inputs)
    with pytest.raises(ValueError, match="chunk_size"):
        bind_rlt_actor_critic_inputs(MODEL, {**inputs, "chunk_size": 0})


@pytest.mark.parametrize("projection", [None, PROJECTION], ids=["native", "projected"])
def test_bound_network_mask_gradient_and_checkpoint_roundtrip(tmp_path, projection):
    pytest.importorskip("rlinf")
    from safetensors.torch import save_file
    from enactive.modeling.components.rlt.model import RLTActorCriticComponent
    from enactive.modeling.models.common.rlt_initialization import digest_payload, file_digest, load_actor_critic_component

    model = normalize_component_model_config({"model": {
        **MODEL, "actor": {"hidden_dims": [13, 7], "action_std": [0.25, 0.125]},
        "critic": {"hidden_dims": [11, 6], "num_q_heads": 3, "input_projection": projection},
    }})
    inputs = _inputs()
    policy = build_component(bind_rlt_actor_critic_inputs(model, inputs, strict_inputs=True))
    assert type(policy) is RLTActorCriticComponent
    assert [layer.out_features for layer in policy.actor.backbone if isinstance(layer, nn.Linear)] == [13, 7]
    assert (policy.actor.actor_mean.in_features, policy.actor.actor_mean.out_features) == (7, 6)
    assert policy.actor.action_std.tolist() == [0.25, 0.125]
    assert policy.actor.output_activation == "identity"
    assert len(policy.q_head.qs) == 3
    for head in policy.q_head.qs:
        linears = [layer for layer in head.net if isinstance(layer, nn.Linear)]
        assert linears[0].in_features == (14 if projection is None else sum(projection.values()))
        assert [layer.out_features for layer in linears] == [11, 6, 1]
        if projection:
            assert (head.z_proj[1].out_features, head.action_proj[0].out_features, head.proprio_proj[1].out_features) == (4, 5, 2)

    obs, actions = _batch()
    actions.requires_grad_()
    predictions = policy.actor(obs)
    scores = policy.q_values(obs, actions)
    assert predictions.shape == (3, 3, 2) and scores.shape == (3, 3)
    (gradient,) = torch.autograd.grad(scores.sum(), actions)
    mask = obs["valid_mask"]
    assert torch.count_nonzero(gradient[~mask]) == 0 and torch.count_nonzero(gradient[mask]) > 0
    assert torch.equal(scores, policy.q_values(obs, actions.masked_fill(~mask[..., None], 123).flatten(1)))

    weights = tmp_path / "model.safetensors"
    save_file({f"policy.{name}": tensor for name, tensor in policy.state_dict().items()}, str(weights))
    manifest = {"schema": "enactive_rlt_actor_critic_component", "version": 1, "model": model,
                "input_contract": inputs, "weights_sha256": file_digest(weights)}
    (tmp_path / "component_manifest.json").write_text(json.dumps({**manifest, "digest": digest_payload(manifest)}))
    restored = load_actor_critic_component(tmp_path)
    assert type(restored) is RLTActorCriticComponent
    assert torch.equal(restored.actor(obs), predictions)
    assert torch.equal(restored.q_values(obs, actions), scores)


@pytest.mark.parametrize("projection", [None, PROJECTION], ids=["native", "projected"])
def test_online_adapter_keeps_legacy_state_and_forward_type_numerics(projection):
    pytest.importorskip("rlinf")
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.modules.q_head import MultiQHead
    from enactive.training.rl.policies.rlt import RLTActorCritic

    inputs = _inputs()
    model = {**MODEL, "actor": {"output_activation": "tanh"}, "critic": {"input_projection": projection}}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(317)
        shared = build_component(bind_rlt_actor_critic_inputs(model, inputs))
        torch.manual_seed(317)
        online = RLTActorCritic(inputs, critic_input_projection=projection)
        if projection is None:
            torch.manual_seed(317)
            legacy_actor = RLTActor(**inputs, hidden_dim=256)
            legacy_critic = MultiQHead(hidden_size=8, action_feature_dim=6, hidden_dims=[256] * 3, num_q_heads=2)
            legacy_state = {f"actor.{name}": tensor for name, tensor in legacy_actor.state_dict().items()}
            legacy_state.update({f"q_head.{name}": tensor for name, tensor in legacy_critic.state_dict().items()})
            assert online.state_dict().keys() == legacy_state.keys()
            assert all(torch.equal(tensor, online.state_dict()[name]) for name, tensor in legacy_state.items())
    assert online.state_dict().keys() == shared.state_dict().keys()
    assert all(torch.equal(tensor, online.state_dict()[name]) for name, tensor in shared.state_dict().items())
    assert shared.critic_mask_execution is True and online.critic_mask_execution is False
    obs, actions = _batch()
    requested = {key: value for key, value in obs.items() if key != "valid_mask"}
    expected = shared.q_values(requested, actions)
    if projection is None:
        assert torch.equal(expected, legacy_critic(torch.cat((obs["z_rl"], obs["proprio"]), dim=1), actions.flatten(1)))
        assert torch.equal(shared.actor(obs), legacy_actor(obs))
    else:
        heads = [head.net(torch.cat((head.z_proj(obs["z_rl"]), head.proprio_proj(obs["proprio"]),
                                     head.action_proj(actions.flatten(1))), dim=1)) for head in online.q_head.qs]
        assert torch.equal(expected, torch.cat(heads, dim=1))
    assert torch.equal(online(ForwardType.SAC_Q, obs, actions), expected)
    action, log_probs, aux = online(ForwardType.SAC, obs, bc_prediction_source="mean")
    assert torch.equal(action, shared.actor(obs).flatten(1)) and torch.count_nonzero(log_probs) == 0 and aux is None
    online.critic_mask_execution = True
    assert torch.equal(online(ForwardType.SAC_Q, obs, actions.flatten(1)), shared.q_values(obs, actions))
