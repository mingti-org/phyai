"""RLT publication preserves actual parameter and persistent-buffer storage."""

from copy import deepcopy
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
from enactive.core.checkpoint.loading import restore_checkpoint_buffer_storage
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_rlt_native import encoding, observation


def test_storage_metadata_adds_exact_buffer_exceptions_without_changing_component_defaults():
    parameters = {
        "understander.weight": torch.ones(1),
        "generator.weight": torch.ones(1, dtype=torch.bfloat16),
    }
    buffers = {
        "generator.scale": torch.tensor([1.00321]),
        "generator.offset": torch.ones(1, dtype=torch.bfloat16),
        "understander.scale": torch.ones(1, dtype=torch.float16),
        "generator.precise_quantile": torch.tensor([1.00321], dtype=torch.float64),
        "generator.counter": torch.tensor([3]),
    }
    assert build_parameter_storage_metadata(parameters.items()) == {
        "parameter_precision": "fp32",
        "parameter_precision_overrides": {"generator": "bf16"},
    }
    assert build_parameter_storage_metadata(parameters.items(), named_buffers=buffers.items()) == {
        "parameter_precision": "fp32",
        "parameter_precision_overrides": {
            "generator": "bf16",
            "generator.scale": "fp32",
            "understander.scale": "fp16",
        },
    }


@pytest.mark.parametrize("feature_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("load_kwargs", [{}, {"torch_dtype": "auto"}])
def test_rlt_export_auto_load_preserves_parameters_and_persistent_buffer_exceptions(
    tmp_path,
    monkeypatch,
    feature_dtype,
    load_kwargs,
):
    # Exercise the registered real Layerwise/RLT model and shared public loader,
    # with model-owned buffers whose precision is independent of its parameters.
    initialize = LayerwiseModel.__init__

    def initialize_with_buffers(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.generator.register_buffer("precision_scale", torch.zeros(2))
        # The artifact, not this constructor default, owns saved buffer dtype.
        self.generator.register_buffer("precise_quantile", torch.zeros(2))
        self.generator.register_buffer("iteration", torch.zeros(1, dtype=torch.int64))
        self.generator.register_buffer("ephemeral_cache", torch.zeros(2), persistent=False)

    monkeypatch.setattr(LayerwiseModel, "__init__", initialize_with_buffers)
    torch.manual_seed(81)
    model = LayerwiseModel(tiny_rlt_config()).to(dtype=feature_dtype).eval()
    model.rlt_module.float()
    model.generator.precision_scale = torch.tensor([1.00321, -0.1234567])
    model.generator.precise_quantile = torch.tensor([1.000000000123, -0.123456789123], dtype=torch.float64)
    model.generator.iteration.fill_(7)
    model.generator.ephemeral_cache = torch.ones(2, dtype=torch.float16)
    source = tmp_path / "features"
    model.save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"fixture tokenizer asset")
    write_policy_export_contract(
        source,
        artifact_stage="initialization",
        action_horizon=3,
        runtime={
            "online_policy_contract": "manipulation",
            "parameter_precision": "bf16" if feature_dtype == torch.bfloat16 else "fp32",
            "parameter_precision_overrides": {"generator.precision_scale": "fp32"},
        },
        policy_tokenizer_path=tokenizer,
    )
    actor_config = dict(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=2, hidden_dim=16, action_encoding=encoding())
    actor = RLTActor(**actor_config).eval()
    actor.action_std = torch.tensor([0.002000000000123, 0.003000000000123], dtype=torch.float64)
    next(actor.parameters()).requires_grad_(False)
    actor_state = actor.state_dict(keep_vars=True)
    original_actor_state = {name: value.detach().clone() for name, value in actor_state.items()}
    original_actor_grad_flags = {name: value.requires_grad for name, value in actor_state.items()}
    original_actor_config = deepcopy(actor_config)
    original_config = model.config
    original_config_payload = deepcopy(model.config.to_dict())
    original_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    original_cache = model.generator.ephemeral_cache.clone()
    destination = tmp_path / "policy"
    model.export_rl_policy(
        output_dir=destination,
        actor_config=actor_config,
        actor_state=actor_state,
        feature_checkpoint=source,
        num_inference_steps=2,
    )

    assert model.config is original_config
    assert model.config.to_dict() == original_config_payload
    assert model.rlt_actor is None
    assert actor_config == original_actor_config
    assert {
        name: value.requires_grad for name, value in actor.state_dict(keep_vars=True).items()
    } == original_actor_grad_flags
    assert {name: value.requires_grad for name, value in actor_state.items()} == original_actor_grad_flags
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, original_actor_state[name], rtol=0, atol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[name], rtol=0, atol=0)
    torch.testing.assert_close(model.generator.ephemeral_cache, original_cache, rtol=0, atol=0)
    manifest = finalize_policy_checkpoint(destination, purpose="load")
    overrides = manifest["runtime"]["parameter_precision_overrides"]
    if feature_dtype == torch.bfloat16:
        assert overrides["generator.precision_scale"] == "fp32"
        assert overrides["rlt_module"] == overrides["rlt_actor"] == "fp32"
    else:
        assert overrides == {}
    assert not any("ephemeral_cache" in name or "precise_quantile" in name for name in overrides)
    with safe_open(str(destination / "model.safetensors"), framework="pt") as saved:
        assert "generator.ephemeral_cache" not in saved.keys()
        assert saved.get_tensor("generator.precise_quantile").dtype == torch.float64
        torch.testing.assert_close(saved.get_tensor("rlt_actor.action_std"), actor.action_std, rtol=0, atol=0)
        for name, value in original_state.items():
            torch.testing.assert_close(saved.get_tensor(name), value, rtol=0, atol=0)
    restored = load_enactive_model(str(destination), **load_kwargs).eval()
    assert torch.count_nonzero(restored.generator.ephemeral_cache) == 0
    for name, value in original_state.items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0, msg=name)
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(restored.rlt_actor.state_dict()[name], value, rtol=0, atol=0)
    obs = observation(chunk=3)
    torch.testing.assert_close(restored.rlt_actor.physical_actions(obs), actor.physical_actions(obs), rtol=0, atol=0)


@pytest.mark.parametrize("sharded", [False, True])
def test_buffer_restore_uses_saved_values_and_preserves_nonpersistent_cache(tmp_path, sharded):
    model = torch.nn.Module()
    model.register_buffer("precise", torch.ones(2, dtype=torch.bfloat16))
    model.register_buffer("scale", torch.ones(2, dtype=torch.bfloat16))
    model.register_buffer("cache", torch.tensor([17.0], dtype=torch.bfloat16), persistent=False)
    precise = torch.tensor([1.000000000123, 1.00321], dtype=torch.float64)
    scale = torch.tensor([1.00321, -0.1234567])
    if sharded:
        names = {"precise": "model-00001-of-00002.safetensors", "scale": "model-00002-of-00002.safetensors"}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
        save_file({"precise": precise}, str(tmp_path / names["precise"]))
        save_file({"scale": scale}, str(tmp_path / names["scale"]))
    else:
        save_file({"precise": precise, "scale": scale}, str(tmp_path / "model.safetensors"))
    original_cache = model.cache
    restore_checkpoint_buffer_storage(model, tmp_path)
    torch.testing.assert_close(model.precise, precise, rtol=0, atol=0)
    torch.testing.assert_close(model.scale, scale, rtol=0, atol=0)
    assert model.cache is original_cache and model.cache.item() == 17.0


def test_action_flow_shared_loader_retains_core_missing_allowlist_and_rejects_unexpected(tmp_path, monkeypatch):
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore

    model = LayerwiseModel(tiny_rlt_config()).eval()
    model.save_pretrained(tmp_path)
    weights_path = tmp_path / "model.safetensors"
    # Detach the read-only mmap before rewriting the same safetensors path.
    state = {name: value.clone() for name, value in load_file(str(weights_path)).items()}
    missing = "generator.flow_model.action_in_proj.bias"
    del state[missing]
    save_file(state, str(weights_path), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="action_in_proj.bias"):
        load_enactive_model(str(tmp_path), torch_dtype="auto")
    monkeypatch.setattr(
        ActionFlowCore, "checkpoint_missing_key_allowlist", (r"generator\.flow_model\.action_in_proj\.bias",)
    )
    restored, info = load_enactive_model(str(tmp_path), torch_dtype="auto", output_loading_info=True)
    assert missing in info["missing_keys"]
    for name, value in state.items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0, msg=name)
    state["unknown_parameter"] = torch.ones(1)
    save_file(state, str(weights_path), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="unknown_parameter"):
        load_enactive_model(str(tmp_path), torch_dtype="auto")
