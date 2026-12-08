"""Portable mixed storage survives the public inference loader without rounding."""

import os

import pytest
import torch

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.core.common.dtype import materialize_model_parameter_precision
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.conditioned.init_export import export_conditioned_init
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_conditioned_generator_component_checkpoint import (
    _conditioned_scratch_structure,
    _write_conditioned_scratch_vlm,
)


@pytest.mark.parametrize("legacy_mixed", [False, True], ids=["uniform-bf16", "sharded-mixed-without-manifest"])
@pytest.mark.parametrize("load_kwargs", [{}, {"dtype": "auto"}], ids=["default", "auto"])
def test_public_loader_preserves_saved_parameter_and_buffer_values(tmp_path, legacy_mixed, load_kwargs):
    model = LayerwiseModel(tiny_rlt_config()).eval()
    materialize_model_parameter_precision(model, "bf16")
    flow = model.generator.flow_model
    flow.traj_min = flow.traj_min.double().fill_(1.000000000123)
    if legacy_mixed:
        model.rlt_module.float()
        with torch.no_grad():
            model.rlt_module.encoder.rl_token_embed.add_(0.000123)
        model.save_pretrained(tmp_path, max_shard_size="10KB")
        assert (tmp_path / "model.safetensors.index.json").is_file()
    else:
        model.save_pretrained(tmp_path)
        write_policy_export_contract(tmp_path, artifact_stage="initialization", action_horizon=3,
                                     runtime={"parameter_precision": "bf16"})
        finalize_policy_checkpoint(tmp_path, purpose="load")

    restored = load_enactive_model(str(tmp_path), **load_kwargs).eval()
    expected_state = model.state_dict()
    restored_state = restored.state_dict()
    assert restored_state.keys() == expected_state.keys()
    for name, tensor in expected_state.items():
        torch.testing.assert_close(restored_state[name], tensor, rtol=0, atol=0, msg=name)
    hidden = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        torch.testing.assert_close(restored.rlt_module.encode_flat(hidden), model.rlt_module.encode_flat(hidden),
                                   rtol=0, atol=0)


@pytest.fixture(params=[("bf16", "fp32"), ("fp32", "bf16")])
def mixed_checkpoint(tmp_path, request):
    base, bridge = request.param
    _write_conditioned_scratch_vlm(tmp_path / "vlm")
    export_conditioned_init(
        vlm_path=str(tmp_path / "vlm"), output_dir=str(tmp_path / "init"),
        understander_backend="paligemma", conditioned_action_core="joint_attention_dit",
        conditioned_condition_projector="mlp",
        dit_config=_conditioned_scratch_structure(action_core="joint_attention_dit", projector="mlp"),
        action_dim=3, action_horizon=4, torch_dtype=torch.float32, device="cpu",
    )
    model = ConditionedModel.from_pretrained(tmp_path / "init")
    materialize_model_parameter_precision(model, base, {"bridge": bridge})
    with torch.no_grad():
        for parameter in model.bridge.parameters():
            parameter.fill_(1.00321)
    checkpoint = tmp_path / "mixed"
    model.save_pretrained(checkpoint)
    write_policy_export_contract(
        checkpoint, artifact_stage="initialization", action_horizon=4,
        runtime={"parameter_precision": base, "parameter_precision_overrides": {"bridge": bridge}},
    )
    finalize_policy_checkpoint(checkpoint, purpose="load")
    return checkpoint, model


@pytest.mark.parametrize("load_kwargs,explicit_dtype", [
    ({}, None),
    ({"torch_dtype": "auto"}, None),
    ({"dtype": "auto"}, None),
    ({"torch_dtype": torch.float16}, torch.float16),
    ({"dtype": torch.float32}, torch.float32),
    ({"dtype": "float16"}, torch.float16),
    ({"torch_dtype": "float32"}, torch.float32),
])
def test_inference_preserves_storage_overrides_unless_dtype_is_explicit(mixed_checkpoint, load_kwargs, explicit_dtype):
    checkpoint, original = mixed_checkpoint
    gpu = os.environ.get("ENACTIVE_RUN_PRECISION_GPU") == "1"
    device_kwargs = {}
    if gpu:
        assert torch.cuda.is_available(), "Requested GPU precision validation requires CUDA"
        device_kwargs["device_map"] = {"": "cuda:0"}
    restored = load_enactive_model(str(checkpoint), **load_kwargs, **device_kwargs)
    if gpu:
        assert all(parameter.is_cuda for parameter in restored.parameters())
    # Check every parameter and persistent buffer. Regenerated caches such as RoPE inv_freq
    # belong to the model's compute contract, not checkpoint parameter storage.
    expected_state = original.state_dict()
    actual_state = restored.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for name, actual in actual_state.items():
        expected = expected_state[name]
        if explicit_dtype is not None and expected.is_floating_point():
            expected = expected.to(explicit_dtype)
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=0, atol=0,
            msg=lambda message, name=name: f"{name}: {message}",
        )
