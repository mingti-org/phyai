"""Grouped FSDP admits registered packed attention owners by exact class."""

from __future__ import annotations

import pytest

from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key
from enactive.modeling.components.vlm.vision_attention import PackedQKVSiglipAttention
from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention
from enactive.modeling.ops.arithmetic_spec import VISION_SCALING_SCALAR_MULTIPLY_EAGER
from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_EAGER,
)
from enactive.training.rl.policies.sft_fsdp import configure_grouped_wrapping
from tools.ci.test_matched_stage1_fsdp_contract import _PreparedPolicy, _template


def _model(selection, projection: str = "packed"):
    model = _template()
    model.config.vlm_config["attn_implementation"] = {"text_config": "eager"}
    model.config.operators.update({
        "vision_attention": selection.to_dict(),
        "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER.to_dict(),
    })
    execution_key = vision_attention_execution_key(selection)
    model.config.vlm_config["attn_implementation"] = {
        "text_config": "eager",
        "vision_config": execution_key,
    }
    model.config.vision_qkv_layout = projection
    vision = model.understander.model.vision_tower.vision_model
    vision.config._attn_implementation = execution_key
    model._configure_pi_model_numerics()
    return model, vision.encoder.layers[0].self_attn


@pytest.mark.parametrize(
    "selection,owner",
    [
        (VISION_ATTENTION_INPUT_DTYPE_EAGER, PackedSiglipAttention),
        (VISION_ATTENTION_PACKED_QKV, PackedQKVSiglipAttention),
    ],
)
def test_registered_packed_owner_keeps_parameters(selection, owner):
    model, attention = _model(selection)
    identities = {name: id(value) for name, value in model.named_parameters()}
    policy = _PreparedPolicy(model, fsdp_wrap_strategy="grouped_preserve_clip")
    assert type(attention) is owner
    assert attention._fsdp_wrap_name == "matched_precision_leaf"
    assert any(row["class"] == "SiglipEncoderLayer" for row in policy._matched_fsdp_wrap_receipt["coalesced_modules"])
    assert identities == {name: id(value) for name, value in model.named_parameters()}


@pytest.mark.parametrize(
    "selection",
    [VISION_ATTENTION_INPUT_DTYPE_EAGER, VISION_ATTENTION_PACKED_QKV],
)
@pytest.mark.parametrize("replace_forward", [False, True])
def test_unregistered_packed_subclass_rejected_before_group_mutation(selection, replace_forward):
    model, attention = _model(selection)
    policy = _PreparedPolicy(model, fsdp_wrap_strategy="precision_leaf")
    methods = {}
    if replace_forward:
        # Such a subclass changes gradient participation without adding a leaf.
        # Broad isinstance admission cannot establish the forward contract.
        def forward(self, hidden_states, *args, **kwargs):
            return hidden_states, None

        methods["forward"] = forward
    attention.__class__ = type("UnregisteredAttention", (type(attention),), methods)
    before = {name: getattr(module, "_fsdp_wrap_name", None) for name, module in policy.named_modules()}
    identities = {name: id(value) for name, value in policy.named_parameters()}
    with pytest.raises(ValueError, match="admitted packed SigLIP"):
        configure_grouped_wrapping(policy)
    assert before == {name: getattr(module, "_fsdp_wrap_name", None) for name, module in policy.named_modules()}
    assert identities == {name: id(value) for name, value in policy.named_parameters()}
    assert not hasattr(policy, "_matched_fsdp_wrap_receipt")


def test_ordinary_separate_attention_retains_unmerged_vision_owner():
    model, attention = _model(VISION_ATTENTION_PROVIDER_EAGER, projection="separate")
    policy = _PreparedPolicy(model, fsdp_wrap_strategy="grouped_preserve_clip")
    receipt = policy._matched_fsdp_wrap_receipt
    assert not isinstance(attention, PackedSiglipAttention)
    assert any(row["reason"] == "packed vision attention required" for row in receipt["unchanged_modules"])
    assert not any(row["class"] == "SiglipEncoderLayer" for row in receipt["coalesced_modules"])
    assert not hasattr(attention, "_fsdp_wrap_name")
    assert all(
        child._fsdp_wrap_name == "matched_precision_leaf"
        for child in (attention.q_proj, attention.k_proj, attention.v_proj, attention.out_proj)
    )
