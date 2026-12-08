"""Full random initialization must not inherit trained vision/language/action tensors."""
from copy import deepcopy
import json
import shutil

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import PreTrainedModel

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.layerwise.components import generator_core_spec
from tools.ci.pi05_e2e import checkpoint_digest
from tools.ci.pi05_e2e_initialization import build_random_model, export_random_initializer, parameter_identity
from tools.ci.test_understander_model import _processor, _vlm_config


@pytest.fixture
def reference(tmp_path):
    root = tmp_path / "reference"
    processor = _processor()
    processor.save_pretrained(root)
    payload = {
        "model_type": "layerwise", "generator_core": "action_flow", "understander_backend": "paligemma",
        "has_understander_weights": True, "dtype": "bfloat16", "action_horizon": 2,
        "prompt_path": "scripts/configs/prompts/openpi_pi05_instruction.py",
        "visual_memory": {"type": "native"},
        "operators": {
            **generator_core_spec("action_flow").operators.default_selections(),
            "gelu": {"numerics": "tanh", "backend": "torch_gelu"},
        },
        "vlm_config": {"model_path": "forbidden-pretrained-model", "dtype": "bfloat16",
                       "vl_config": _vlm_config(len(processor.tokenizer)).to_dict(),
                       "processor_path": ".", "attn_implementation": "eager",
                       "vision_attention_contract_version": 1},
        "dit_config": {"generator_cfg": {"action_horizon": 2, "action_dim": 4, "max_state_dim": 4,
                                        "generator_hidden_size": 8, "generator_intermediate_size": 16,
                                        "adarms_layout": "split_per_norm", "state_input_mode": "und"}},
    }
    (root / "config.json").write_text(json.dumps(payload))
    # The source has no model tensor files at all: export must only need its
    # architecture and input contract, even if it came from a trained policy.
    write_policy_export_contract(root, artifact_stage="initialization", action_horizon=2,
                                 runtime={"online_policy_contract": "manipulation"},
                                 normalization_payload={
                                     "state": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
                                     "actions": {"q01": [-0.8, -0.7, -0.6, -0.5],
                                                 "q99": [0.9, 0.8, 0.7, 0.6]},
                                 })
    return root, payload


def test_full_random_model_is_seeded_without_pretrained_loading(reference, monkeypatch):
    root, payload = reference

    def forbidden_load(*args, **kwargs):
        raise AssertionError("Random initialization tried loading pretrained model tensors")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", forbidden_load)
    original = deepcopy(payload)
    first = build_random_model(payload, processor_path=root, seed=7)
    second = build_random_model(payload, processor_path=root, seed=7)
    different = build_random_model(payload, processor_path=root, seed=8)
    assert payload == original
    assert parameter_identity(first) == parameter_identity(second)
    assert parameter_identity(first)["sha256"] != parameter_identity(different)["sha256"]
    weights = dict(first.named_parameters())
    changed = dict(different.named_parameters())
    for name in (
        "understander.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
        "understander.model.language_model.embed_tokens.weight",
        "generator.flow_model.generator_model.layers.0.self_attn.q_proj.weight",
        "generator.flow_model.action_out_proj.weight",
    ):
        assert not torch.equal(weights[name], changed[name]), name
    flow = first.generator.flow_model
    assert torch.count_nonzero(flow.adarms_input_proj[0].weight) == 0
    assert torch.count_nonzero(flow.adarms_post_proj[0].weight) == 0
    assert torch.count_nonzero(flow.adarms_final_proj.weight) == 0
    norm = first.understander.model.vision_tower.vision_model.post_layernorm
    assert torch.equal(norm.weight, torch.ones_like(norm.weight))


def test_random_export_is_portable_and_identity_does_not_depend_on_output_path(reference, tmp_path):
    source, _ = reference
    first, second = tmp_path / "first", tmp_path / "second"
    save_file({"trained_weight": torch.tensor([123.0])}, source / "model.safetensors")
    left = export_random_initializer(source, first, seed=7)
    alternate_source = tmp_path / "different-source-directory"
    shutil.copytree(source, alternate_source)
    save_file({"trained_weight": torch.tensor([-456.0])}, alternate_source / "model.safetensors")
    right = export_random_initializer(alternate_source, second, seed=7)
    assert left == right
    assert left["pretrained_parameters_loaded"] == 0
    assert left["parameters"]["components"].keys() == {"understander", "generator"}
    assert checkpoint_digest(first) == checkpoint_digest(second)
    restored = load_enactive_model(str(first), torch_dtype=torch.float32)
    assert parameter_identity(restored) == left["parameters"]
    saved_names = set()
    expected_state = restored.state_dict()
    for shard in first.glob("model*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as archive:
            saved_names.update(archive.keys())
            for name in archive.keys():
                torch.testing.assert_close(archive.get_tensor(name), expected_state[name], atol=0, rtol=0)
    assert saved_names == set(expected_state)
    assert "understander.lm_head.weight" in saved_names
    with pytest.raises(FileExistsError):
        export_random_initializer(source, first, seed=7)


def test_exported_state_already_matches_training_normalization_before_any_update(reference, tmp_path):
    source, _ = reference
    output = tmp_path / "initialized"
    provenance = export_random_initializer(source, output, seed=7)
    model = load_enactive_model(str(output), torch_dtype=torch.float32)
    normalization = json.loads((output / "normalization.json").read_text())
    assert set(normalization) == {"state", "action"}
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    flow = model.generator.flow_model
    torch.testing.assert_close(flow.action_min, torch.tensor([-0.8, -0.7, -0.6, -0.5]), atol=0, rtol=0)
    torch.testing.assert_close(flow.action_max, torch.tensor([0.9, 0.8, 0.7, 0.6]), atol=0, rtol=0)
    # This is the exact public hook called by train_builder before Trainer runs.
    # A zero-LR control must start with the same complete state as its initializer,
    # including all persistent buffers and the duplicated tied embedding key.
    model.set_action_normalization(normalization)
    assert model.state_dict().keys() == expected.keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], atol=0, rtol=0,
                                   msg=lambda msg, name=name: f"{name}: {msg}")
    assert parameter_identity(model) == provenance["parameters"]
