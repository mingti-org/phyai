"""Matched diagnostics use the normal model without input-rewriting hooks."""

import hashlib
import json

import pytest
import torch

from enactive.training.rl.policies import sft_matched
from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy, load_matched_stage1_model
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
    RMS_NORM_FP32_EAGER,
    ROTARY_FP32_COMPILE,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
)
from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


@pytest.mark.parametrize(
    "saved_activation,saved_glu,override,glu_override",
    [
        (GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER, None, None),
        (GELU_TANH_TORCH, GLU_PRODUCT_COMPILE, None, None),
        (GELU_FLAX_TANH_EAGER, GLU_PRODUCT_COMPILE, GELU_ERF_TORCH, None),
        (GELU_TANH_TORCH, GLU_PRODUCT_EAGER, None, GLU_PRODUCT_COMPILE),
        (GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER, GELU_ERF_TORCH, GLU_PRODUCT_COMPILE),
    ],
)
def test_matched_load_preserves_precision_and_explicit_math(tmp_path, saved_activation, saved_glu, override, glu_override):
    source = tiny_joint_model(mixed=False)
    source.config.apply_operators_override({"gelu": saved_activation, "glu": saved_glu})
    source._configure_pi_model_numerics()
    checkpoint = tmp_path / "checkpoint"
    source.save_pretrained(checkpoint)
    config_bytes = (checkpoint / "config.json").read_bytes()

    reference = tiny_joint_model(mixed=True)
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    initial = reference_dir / "rlt-initial.pt"
    torch.save(reference.rlt_module.state_dict(), initial)
    receipt = {
        "passed": True,
        "seed": 0,
        "rlt_state_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "enactive_expected_forward_state": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in reference.named_parameters(remove_duplicate=False)
        },
    }
    (reference_dir / "native-initial.json").write_text(json.dumps(receipt))
    structural = (
        {}
        if glu_override != GLU_PRODUCT_COMPILE
        else {
            "vision_qkv_layout": "packed",
            "training_attention_execution": "joint",
            "flow_matching_loss_reduction": "dense_mean",
        }
    )
    operator_overrides = {}
    if override is not None:
        operator_overrides["gelu"] = override
    if glu_override is not None:
        operator_overrides["glu"] = glu_override
    if structural:
        operator_overrides.update(
            {
                "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
                "text_embedding_scaling": TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
                "rotary_embedding": ROTARY_FP32_COMPILE,
                "gated_residual": GATED_RESIDUAL_COMPILE,
                "rms_norm": RMS_NORM_FP32_EAGER,
                "prefix_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
            }
        )
    restored = load_matched_stage1_model(
        checkpoint,
        reference_dir=reference_dir,
        rlt_config=source.config.rlt,
        operators=operators_to_dicts(operator_overrides) if operator_overrides else None,
        **structural,
    )
    for name, value in structural.items():
        assert getattr(restored.config, name) == value
    for name, value in operator_overrides.items():
        assert restored.config.operator(name) == value
    assert not any(module._forward_pre_hooks for module in restored.modules())
    assert restored.config.operator("gelu") == (override or saved_activation)
    assert restored.config.operator("glu") == (glu_override or saved_glu)
    assert (checkpoint / "config.json").read_bytes() == config_bytes
    reference_parameters = dict(reference.named_parameters())
    source_parameters = dict(source.named_parameters())
    for name, parameter in restored.named_parameters():
        # A storage declaration must not introduce native BF16->FP32 loading
        # history into FP32 tensors; that remains a separate explicit patch.
        expected = source_parameters[name].to(dtype=reference_parameters[name].dtype)
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0, msg=name)
    activation = restored.understander.model.language_model.layers[0].mlp.act_fn
    x = torch.tensor([-1.25, 0.125, 1.25])
    if (override or saved_activation) == GELU_ERF_TORCH:
        torch.testing.assert_close(activation(x), torch.nn.functional.gelu(x, approximate="none"), rtol=0, atol=0)
    output = restored(**joint_batch())
    output["loss"].backward()
    assert torch.isfinite(output["loss"])
    assert any(p.grad is not None and p.grad.count_nonzero() for p in restored.rlt_module.parameters())
    assert all(p.grad is None or (p.grad.dtype == p.dtype and p.grad.isfinite().all()) for p in restored.parameters())


@pytest.mark.parametrize("trace_mode", ["disabled", "explicit", "environment"])
def test_matched_trace_is_optional_and_preserves_training(tmp_path, monkeypatch, trace_mode):
    pytest.importorskip("rlinf")
    pytest.importorskip("ray")
    from rlinf.models.embodiment.base_policy import ForwardType

    monkeypatch.delenv("ENACTIVE_MATCHED_TRACE_PATH", raising=False)
    monkeypatch.delenv("ENACTIVE_MATCHED_FLOW_SEED", raising=False)
    model = tiny_joint_model(mixed=True)
    # Match the native worker's process RNG, including actual noise/time draws.
    model.generator.flow_model.config.flow_randomness = "process_rng"
    batch = joint_batch()
    for key in ("noise", "time", "compute_lm_loss"):
        batch.pop(key)
    rng_before = torch.get_rng_state()
    expected = model(**batch, compute_lm_loss=False)
    expected["loss"].backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    rng_after = torch.get_rng_state()
    model.zero_grad(set_to_none=True)

    trace_path = tmp_path / "trace.jsonl"
    policy = EnactiveSFTPolicy(model, trace_path=trace_path if trace_mode == "explicit" else None)
    # Exercise the policy's training/diagnostic boundary with an already adapted
    # real model batch; the input adapter has its own ManiSkill contract tests.
    monkeypatch.setattr(policy, "prepare_batch", lambda data: data)
    if trace_mode == "environment":
        monkeypatch.setenv("ENACTIVE_MATCHED_TRACE_PATH", str(trace_path))
    elif trace_mode == "disabled":

        def unexpected_digest(_value):
            pytest.fail("Disabled diagnostics must not copy/hash the training batch")

        monkeypatch.setattr(sft_matched, "_probe_digest", unexpected_digest)

    torch.set_rng_state(rng_before)
    actual = policy(forward_type=ForwardType.SFT, data=batch)
    actual["loss"].backward()
    for key, source in (("loss", "loss"), ("vla_loss", "loss_action"), ("rlt_loss", "loss_representation")):
        torch.testing.assert_close(actual[key], expected[source], rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
        else:
            assert parameter.grad is None
    assert torch.equal(torch.get_rng_state(), rng_after)
    if trace_mode == "disabled":
        assert not trace_path.exists()
    else:
        record = json.loads(trace_path.read_text())
        pixels = batch["pixel_values"].contiguous()
        assert record["event"] == "prepared_inputs"
        assert (
            record["payload"]["pixel_values"]["sha256"]
            == hashlib.sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest()
        )
