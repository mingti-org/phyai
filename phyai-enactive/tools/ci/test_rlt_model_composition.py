"""RLT Model composition and compatibility with feature checkpoints carrying a head declaration."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from transformers import HfArgumentParser
import yaml

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.config.composition import (
    compose_model_config, explain_model_config, model_source_composition_errors, selected_components,
)
from enactive.modeling.components.catalog import get_component_spec
from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.cli_config import load_cli_args_from_yaml, model_yaml_fields
from tools.ci.rlt_test_support import tiny_rlt_config


PRESET = Path(__file__).resolve().parents[2] / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
HEAD = {"component_type": "rlt_actor_critic", "component_version": 1}


def _policy(**changes):
    return {"model": {"model_type": "layerwise", "generator_core": "action_flow", "rlt": {}, "rlt_head": HEAD, **changes}}


def test_stage2_preset_declares_backbone_representation_and_registered_head():
    config = yaml.safe_load(PRESET.read_text())
    original = deepcopy(config)
    policy = normalize_rlt_policy_model(config)
    assert config == original
    assert policy == normalize_rlt_policy_model({"model": policy})
    assert policy["model_type"] == "layerwise" and policy["generator_core"] == "action_flow"
    assert {key: value for key, value in policy.items() if key not in ("rlt", "rlt_head")} == {
        key: value for key, value in original["model"].items() if key not in ("rlt", "rlt_head")
    }
    assert policy["rlt"]["embed_dim"] == 2048 and "input_dim" not in policy["rlt"]
    assert normalize_rlt_policy_model(_policy())["rlt"]["embed_dim"] == policy["rlt"]["embed_dim"]
    assert policy["rlt_head"]["critic"]["num_q_heads"] == 2
    alternative = normalize_rlt_policy_model({"model": {**policy, "rlt_head": {**HEAD, "critic": {"num_q_heads": 4}}}})
    assert alternative.pop("rlt_head")["critic"]["num_q_heads"] == 4
    assert alternative == {key: value for key, value in policy.items() if key != "rlt_head"}
    explanation = explain_model_config(config)
    assert explanation["components"]["action_head"] == ["continuous", "rlt_actor_critic"]
    assert "rlt_features" in explanation["capabilities"]
    with pytest.raises(ValueError, match="component_type belongs to component assets"):
        explain_model_config({"model": HEAD})


def test_compose_adds_only_deferred_slot_and_keeps_custom_head():
    spec = get_component_spec("action_head", "rlt_actor_critic")
    assert (spec.config_key, spec.config_value) == ("model.rlt_head", HEAD)
    assert "rlt_head" in model_yaml_fields("layerwise", "action_flow")
    assert "rlt_head" not in model_yaml_fields("layerwise", "video_action_flow")
    feature = _policy()
    del feature["model"]["rlt_head"]
    assert model_source_composition_errors(feature) == ()
    select_head = {"action_head": "rlt_actor_critic"}
    composed = compose_model_config(feature, selections=select_head)
    assert composed == _policy()
    composed["model"]["rlt_head"]["actor"] = {"hidden_dims": [17]}
    assert compose_model_config(composed, selections=select_head) == composed
    assert selected_components(feature)["action_head"] == ["continuous"]
    del feature["model"]["rlt"]
    with pytest.raises(ValueError, match="rlt_features"):
        compose_model_config(feature, selections=select_head)


@pytest.mark.parametrize("config,reason", [
    ({"model": HEAD}, "component_type"), (_policy()["model"], "Model YAML"),
    ({**_policy(), "runtime": {}}, "unknown fields"), (_policy(rlt=None), "model.rlt"),
    (_policy(rlt_head=None), "model.rlt_head"), (_policy(rlt_head={"component_type": "action_flow"}), "rlt_head"),
    (_policy(rlt_head={**HEAD, "component_version": 2}), "component_version"),
    (_policy(rlt_head={**HEAD, "critic": {"learning_rate": 1}}), "learning_rate"),
    (_policy(rlt={"input_dim": 8}), "input_dim"), (_policy(rlt={"rlt_head": HEAD}), "rlt_head"),
    (_policy(generator_core="video_action_flow"), "rlt_head"), (_policy(action_dim=0), "action_dim"),
    (_policy(unknown_backbone_option=7), "unknown_backbone_option"), (_policy(action_horizon=5), "action_horizon"),
    (_policy(rlt_actor={"hidden_dim": 8}), "rlt_actor"), (_policy(num_latent_tokens=2), "num_latent_tokens"),
    ({"model": {"model_type": "understander", "rlt": {}, "rlt_head": HEAD}}, "rlt_head"),
])
def test_full_source_schema_rejects_nonpolicies_wrong_owners_and_unusable_heads(config, reason):
    with pytest.raises(ValueError, match=reason):
        normalize_rlt_policy_model(config)


def test_checkpoint_codec_checks_hf_overrides_before_construction(tmp_path):
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig

    for codec in (VideoActionFlowConfig, EnactiveTinyConfig):
        with pytest.raises(ValueError, match="rlt_head"):
            codec(rlt_head=HEAD)
    with pytest.raises(ValueError, match="requires model.rlt"):
        ActionFlowConfig(rlt_head=HEAD)
    base = ActionFlowConfig().to_dict()
    with pytest.raises(ValueError, match="requires model.rlt"):
        ActionFlowConfig.from_dict(base, rlt_head=HEAD)
    small = tiny_rlt_config()
    small.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="component_version"):
        ActionFlowConfig.from_pretrained(tmp_path, rlt_head={**HEAD, "component_version": False})
    with pytest.raises(ValueError, match="attached rlt_actor"):
        ActionFlowConfig.from_dict(small.to_dict(), rlt_head=HEAD, rlt_actor={"hidden_dim": 9})
    selected = ActionFlowConfig.from_pretrained(tmp_path, rlt_head=HEAD)
    assert selected.rlt_head["actor"]["output_activation"] == "identity"
    with pytest.raises(ValueError, match="requires model.rlt"):
        ActionFlowConfig.from_dict(selected.to_dict(), rlt=None)


def test_stage1_yaml_override_persists_without_building_head_or_changing_features(tmp_path, monkeypatch):
    from enactive.modeling.models.common import component_factory

    original_resolve = component_factory._resolve_target

    def reject_head_network(target):
        assert target != "enactive.modeling.components.rlt.model:RLTActorCriticComponent"
        return original_resolve(target)

    monkeypatch.setattr(component_factory, "_resolve_target", reject_head_network)
    small = tiny_rlt_config()
    representation = deepcopy(small.rlt)
    small.rlt = None
    base = LayerwiseModel(small).float().eval()
    base.save_pretrained(tmp_path / "old")
    assert "rlt_head" not in json.loads((tmp_path / "old/config.json").read_text())
    feature = LayerwiseModel.from_pretrained(tmp_path / "old").eval()
    assert feature.config.rlt_head is None
    declaration = _policy(rlt=representation, rlt_head={**HEAD, "actor": {"hidden_dims": [13, 9]}})
    path = tmp_path / "stage1.yaml"
    path.write_text(yaml.safe_dump(declaration))
    args, = HfArgumentParser(ModelArguments).parse_args_into_dataclasses(load_cli_args_from_yaml(str(path)))
    assert json.loads(args.rlt_head) == declaration["model"]["rlt_head"]
    feature.apply_training_overrides(args)
    head = normalize_rlt_policy_model(declaration)["rlt_head"]
    assert feature.config.rlt_head == head and feature.stream_capabilities.rlt_features
    assert feature.rlt_actor is None and feature.rlt_module.z_dim == 8
    assert not any(name.startswith(("rlt_head.", "rlt_actor.", "q_head.")) for name in feature.state_dict())
    previous = tuple((name, id(parameter)) for name, parameter in feature.named_parameters())
    feature.apply_training_overrides(ModelArguments())
    assert feature.config.rlt_head == head
    assert tuple((name, id(parameter)) for name, parameter in feature.named_parameters()) == previous
    feature.save_pretrained(tmp_path / "stage1")
    saved = json.loads((tmp_path / "stage1/config.json").read_text())
    assert saved["rlt_head"] == head and saved.get("rlt_actor") is None
    assert "input_dim" in saved["rlt"] and "rlt_head" not in saved["rlt"]
    restored = LayerwiseModel.from_pretrained(tmp_path / "stage1").eval()
    assert restored.config.rlt_head == head and restored.rlt_actor is None
    assert restored.state_dict().keys() == feature.state_dict().keys()
    hidden = torch.randn(2, 4, 8)
    mask = torch.ones(2, 4, dtype=torch.bool)
    assert torch.equal(restored.rlt_module.encode_flat(hidden, mask), feature.rlt_module.encode_flat(hidden, mask))


def test_actor_export_replaces_declaration_with_actual_inference_actor(tmp_path):
    config = tiny_rlt_config()
    config.set_rlt_head({**HEAD, "actor": {"hidden_dims": [13, 9], "output_activation": "identity"}})
    feature = LayerwiseModel(config).float().eval()
    source, exported = tmp_path / "stage1", tmp_path / "policy"
    feature.save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"local test tokenizer")
    normalization = {name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("state", "actions")}
    write_policy_export_contract(
        source, artifact_stage="initialization", action_horizon=3, runtime={"online_policy_contract": "manipulation"},
        metadata_payload={"fixture": True}, normalization_payload=normalization, policy_tokenizer_path=tokenizer,
    )
    actor_config = {
        "z_dim": 8, "proprio_dim": 2, "action_dim": 2, "chunk_size": 2, "hidden_dims": [7],
        "action_encoding": {"version": "direct_affine_v1", "scale": [1.0, 1.0], "center": [0.0, 0.0],
                            "source_to_robot_scale": [1.0, 1.0], "source_to_robot_offset": [0.0, 0.0]},
    }
    actual = RLTActor(**actor_config).eval()
    feature.export_rl_policy(output_dir=exported, actor_config=actor_config, actor_state=actual.state_dict(),
                             feature_checkpoint=source, num_inference_steps=2)
    assert feature.config.rlt_head["actor"]["hidden_dims"] == [13, 9] and feature.rlt_actor is None
    assert json.loads((source / "config.json").read_text())["rlt_head"] == feature.config.rlt_head
    saved = json.loads((exported / "config.json").read_text())
    assert saved["rlt_actor"] == actor_config and "rlt_head" not in saved
    policy = LayerwiseModel.from_pretrained(exported).eval()
    assert policy.config.rlt_head is None and policy.rlt_actor.output_activation == "tanh"
    obs = {"z_rl": torch.randn(3, 8), "proprio": torch.randn(3, 2), "ref_chunk": torch.randn(3, 3, 2)}
    assert torch.equal(policy.rlt_actor(obs), actual(obs))
