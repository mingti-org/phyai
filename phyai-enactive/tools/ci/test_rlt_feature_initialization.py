"""Fresh frozen parameter values stay separate from storage and execution."""

from __future__ import annotations

from copy import deepcopy
import random

import numpy as np
import pytest
import torch

from enactive.training.rl.common.feature_initialization import (
    initialize_frozen_feature_values,
    normalize_feature_initialization,
)


def contract(paths=None):
    return {"version": 1, "parameter_value_precision_overrides": paths or {"branch": "bf16"}}


def model():
    value = torch.nn.Module()
    value.branch = torch.nn.Linear(3, 2)
    value.other = torch.nn.Linear(3, 2)
    value.register_buffer("scale", torch.tensor([1.0007]))
    value.register_buffer("counter", torch.tensor(3))
    with torch.no_grad():
        for parameter in value.parameters():
            parameter.copy_(torch.linspace(0.00123, 1.0007, parameter.numel()).reshape(parameter.shape))
    return value.eval().requires_grad_(False)


def identities(value):
    return {
        name: (id(tensor), tensor.dtype, tensor.untyped_storage().data_ptr(), tensor.data_ptr(), tensor.storage_offset())
        for name, tensor in (*value.named_parameters(remove_duplicate=False), *value.named_buffers(remove_duplicate=False))
    }


def test_one_time_rounding_keeps_parameter_storage_buffers_and_rng():
    value = model()
    before = deepcopy(value.state_dict())
    identity = identities(value)
    python_rng, numpy_rng, cpu_rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    cuda_initialized = torch.cuda.is_initialized()
    receipt = initialize_frozen_feature_values(value, contract(), fresh=True)
    assert receipt["status"] == "applied" and receipt["application_count"] == 1
    assert receipt["parameter_count"] == 2
    for name, tensor in value.state_dict().items():
        expected = before[name].bfloat16().to(before[name].dtype) if name.startswith("branch.") else before[name]
        assert torch.equal(tensor, expected), name
    assert not torch.equal(value.branch.weight, before["branch.weight"])
    assert identities(value) == identity
    assert random.getstate() == python_rng
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_rng[0] and np.array_equal(current_numpy[1], numpy_rng[1])
    assert current_numpy[2:] == numpy_rng[2:]
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.cuda.is_initialized() == cuda_initialized
    with pytest.raises(RuntimeError, match="already attempted"):
        initialize_frozen_feature_values(value, contract(), fresh=True)


def test_exact_tensor_override_takes_precedence_without_intermediate_rounding():
    value = model()
    bias = value.branch.bias.clone()
    receipt = initialize_frozen_feature_values(value, contract({"branch": "bf16", "branch.bias": "fp32"}), fresh=True)
    assert torch.equal(value.branch.bias, bias)
    assert receipt["parameters"][1]["value_precision"] == "torch.float32"


@pytest.mark.parametrize("paths", [{"missing": "bf16"}, {"counter": "bf16"}, {"scale": "bf16"}])
def test_bad_paths_fail_before_any_value_changes(paths):
    value = model()
    before = deepcopy(value.state_dict())
    with pytest.raises(ValueError, match="missing|non-floating|buffers"):
        initialize_frozen_feature_values(value, contract({"branch": "bf16", **paths}), fresh=True)
    assert all(torch.equal(tensor, before[name]) for name, tensor in value.state_dict().items())


def test_module_cannot_hide_nonfloating_parameters_or_buffer_only_selection():
    value = model()
    value.branch.integer = torch.nn.Parameter(torch.tensor(3), requires_grad=False)
    with pytest.raises(ValueError, match="non-floating"):
        initialize_frozen_feature_values(value, contract(), fresh=True)
    value = model()
    value.stats = torch.nn.Module().eval()
    value.stats.register_buffer("only", torch.zeros(2))
    with pytest.raises(ValueError, match="select no parameters"):
        initialize_frozen_feature_values(value, contract({"stats": "bf16"}), fresh=True)


@pytest.mark.parametrize("shared_storage", [False, True])
def test_tied_alias_conflicts_are_rejected_before_mutation(shared_storage):
    value = model()
    value.other.weight = (
        torch.nn.Parameter(value.branch.weight.detach(), requires_grad=False) if shared_storage else value.branch.weight
    )
    original, identity = value.branch.weight.clone(), identities(value)
    with pytest.raises(ValueError, match="Tied|Shared-storage"):
        initialize_frozen_feature_values(value, contract({"branch.weight": "bf16"}), fresh=True)
    assert torch.equal(value.branch.weight, original) and identities(value) == identity


@pytest.mark.parametrize("shared_storage", [False, True])
def test_consistent_tied_aliases_keep_the_existing_alias_graph(shared_storage):
    value = model()
    value.other.weight = (
        torch.nn.Parameter(value.branch.weight.detach(), requires_grad=False) if shared_storage else value.branch.weight
    )
    original, identity = value.branch.weight.clone(), identities(value)
    initialize_frozen_feature_values(
        value, contract({"branch.weight": "bf16", "other.weight": "bfloat16"}), fresh=True
    )
    assert torch.equal(value.branch.weight, original.bfloat16().float())
    assert torch.equal(value.other.weight, value.branch.weight)
    assert identities(value) == identity


def test_parameter_alias_to_buffer_is_not_allowed_to_change_buffers():
    value = model()
    value.register_buffer("alias", value.branch.weight.detach())
    with pytest.raises(ValueError, match="immutable buffer"):
        initialize_frozen_feature_values(value, contract(), fresh=True)


@pytest.mark.parametrize("damage", ["resume", "training", "trainable", "gradient"])
def test_initialization_is_limited_to_fresh_frozen_models(damage):
    value = model()
    if damage == "training":
        value.train()
    elif damage == "trainable":
        value.branch.weight.requires_grad_(True)
    elif damage == "gradient":
        value.branch.weight.grad = torch.zeros_like(value.branch.weight)
    with pytest.raises(ValueError, match="fresh|frozen"):
        initialize_frozen_feature_values(value, contract(), fresh=damage != "resume")


@pytest.mark.parametrize(
    "value", [
        {"version": True, "parameter_value_precision_overrides": {"branch": "bf16"}},
        {"version": 2, "parameter_value_precision_overrides": {"branch": "bf16"}},
        {"version": 1, "parameter_value_precision_overrides": {}},
        {"version": 1, "parameter_value_precision_overrides": {"branch": "fp8"}},
        {"version": 1, "parameter_value_precision_overrides": {"module.branch": "bf16"}},
    ],
)
def test_bad_initialization_contract_is_rejected(value):
    with pytest.raises(ValueError):
        normalize_feature_initialization(value)


def test_normalization_is_canonical_and_omission_preserves_legacy_behavior():
    assert normalize_feature_initialization(contract({"branch": "bfloat16"})) == contract()
    value = model()
    assert initialize_frozen_feature_values(value, None, fresh=False) is None
    assert "_frozen_feature_value_initialization" not in vars(value)


def test_conversion_overflow_is_rejected_before_mutation():
    value = model()
    with torch.no_grad():
        value.branch.weight.fill_(1e20)
    original = value.branch.weight.clone()
    with pytest.raises(ValueError, match="Non-finite"):
        initialize_frozen_feature_values(value, contract({"branch": "fp16"}), fresh=True)
    assert torch.equal(value.branch.weight, original)
