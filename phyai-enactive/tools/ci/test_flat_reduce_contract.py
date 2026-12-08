"""Real Gloo tests with manual reference packing and nonzero Adam updates."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tools.ci.flat_reduce_contract import ReferenceLayoutReducer
from tools.ci.flat_clip_contract import FlatClipContract


def _fixture():
    # Candidate owner 0 is b+a; reference groups are a.T+c+missing, b, d, idle.
    flat = torch.nn.Parameter(torch.arange(8, dtype=torch.float32) / 10)
    flat._fqns = ["b", "a"]
    flat._numels = [2, 6]
    flat._shapes = [torch.Size([2]), torch.Size([2, 3])]
    parameters = [
        flat,
        torch.nn.Parameter(torch.tensor([0.2, 0.3])),
        torch.nn.Parameter(torch.tensor([0.5, 0.25], dtype=torch.bfloat16)),
        torch.nn.Parameter(torch.tensor([0.7])),
        torch.nn.Parameter(torch.tensor([0.8])),
        torch.nn.Parameter(torch.tensor([0.9])),
    ]
    names = ["_flat_param", "c", "d", "missing", "idle", "extra"]
    model = SimpleNamespace(named_parameters=lambda: iter(zip(names, parameters)))
    contract = {
        "version": 1,
        "groups": [
            {
                "dtype": "torch.float32",
                "numel": 9,
                "pieces": [
                    {"name": "a", "shape": [2, 3], "permute": [1, 0]},
                    {"name": "c", "shape": [2]},
                    {"name": "missing", "shape": [1]},
                ],
            },
            {"dtype": "torch.float32", "numel": 2, "pieces": [{"name": "b", "shape": [2]}]},
            {"dtype": "torch.bfloat16", "numel": 2, "pieces": [{"name": "d", "shape": [2]}]},
            {"dtype": "torch.float32", "numel": 1, "pieces": [{"name": "idle", "shape": [1]}]},
        ],
        "inactive_extras": ["extra"],
    }
    return model, contract, parameters


def _gradients(parameters, rank, step):
    parameters[0].grad = (torch.arange(8, dtype=torch.float32) - 3 + rank) / (step + 7)
    parameters[1].grad = torch.tensor([0.5 + rank, -0.25]) / (step + 1)
    parameters[2].grad = torch.tensor([rank + 0.25, -0.5], dtype=torch.bfloat16) / (step + 1)


def _ready(reducer, parameters):
    for parameter in parameters:
        if parameter.grad is not None:
            ReferenceLayoutReducer.comm_hook(reducer, parameter.grad)


def _positive(rank):
    model, contract, parameters = _fixture()
    expected = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    reducer = ReferenceLayoutReducer(model, contract, dist.group.WORLD)
    optimizer = torch.optim.AdamW(parameters, lr=0.03, foreach=False)
    reference_optimizer = torch.optim.AdamW(expected, lr=0.03, foreach=False)
    initial = [p.clone() for p in parameters]
    old_grad = None
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        _gradients(parameters, rank, step)
        _gradients(expected, rank, step)
        assert parameters[0].grad is not old_grad
        old_grad = parameters[0].grad
        reducer.begin_update(step)
        before = [p.grad.clone() if p.grad is not None else None for p in parameters]
        _ready(reducer, parameters)
        # Hook must only observe, with no mutation or reduction.
        for parameter, gradient in zip(parameters, before, strict=True):
            if gradient is not None:
                assert torch.equal(parameter.grad, gradient)
        receipt = reducer.reduce_(step)
        assert receipt["active_groups"] == 3
        assert receipt["peak_packed_bytes"] == 9 * 4
        assert receipt["predivide"] == 2 and receipt["postdivide"] == 1
        # Independent handwritten reference: never call helper to pack or average.
        first = torch.cat([expected[0].grad[2:].view(2, 3).T.flatten(), expected[1].grad, torch.zeros(1)])
        second = expected[0].grad[:2].clone()
        third = expected[2].grad.clone()
        for packed in [first, second, third]:
            packed.div_(2)
            dist.all_reduce(packed)
        expected[0].grad = torch.cat([second, first[:6].view(3, 2).T.flatten()])
        expected[1].grad = first[6:8].clone()
        expected[2].grad = third
        for actual, reference in zip(parameters, expected, strict=True):
            if reference.grad is None:
                assert actual.grad is None
            else:
                assert actual.grad.dtype == reference.grad.dtype
                assert torch.equal(actual.grad, reference.grad)
        optimizer.step()
        reference_optimizer.step()
        for actual, reference in zip(parameters, expected, strict=True):
            assert torch.equal(actual, reference)
            if reference not in reference_optimizer.state:
                assert actual not in optimizer.state
                continue
            for key, value in reference_optimizer.state[reference].items():
                assert torch.equal(optimizer.state[actual][key], value)
    assert not torch.equal(parameters[0], initial[0])
    for index in range(3, 6):
        assert torch.equal(parameters[index], initial[index])


def _negative(rank, mode):
    model, contract, parameters = _fixture()
    if mode in {"communication", "local_missing", "local_mask"}:
        contract["version"] = 2
        for index, group in enumerate(contract["groups"]):
            group["communication"] = "mean" if index == 0 else "local"
        if mode == "communication" and rank == 1:
            contract["groups"][1]["communication"] = "mean"
    if mode == "layout" and rank == 1:
        contract["groups"][0]["pieces"][0]["permute"] = [0, 1]
    reducer = ReferenceLayoutReducer(model, contract, dist.group.WORLD)
    _gradients(parameters, rank, 0)
    if mode == "orphan_ready" and rank == 1:
        reducer.mark_ready(parameters[0].grad)
    reducer.begin_update(0)
    if mode == "mask" and rank == 1:
        parameters[3].grad = torch.ones_like(parameters[3])
    if mode == "extra" and rank == 1:
        parameters[5].grad = torch.ones_like(parameters[5])
    if mode == "noncontiguous" and rank == 1:
        parameters[0].grad = torch.arange(16, dtype=torch.float32)[::2]
    if mode == "local_mask" and rank == 1:
        parameters[2].grad = None
    for index, parameter in enumerate(parameters):
        missing = rank == 1 and ((mode == "missing" and index == 0) or (mode == "local_missing" and index == 2))
        if parameter.grad is not None and not missing:
            reducer.mark_ready(parameter.grad)
    if rank == 1:
        if mode == "duplicate":
            reducer.mark_ready(parameters[0].grad)
        elif mode == "replaced":
            parameters[0].grad = parameters[0].grad.clone()
        elif mode == "double_begin":
            reducer.begin_update(1)
    if mode == "repeat":
        reducer.reduce_(0)
    before = [p.grad.clone() if p.grad is not None else None for p in parameters]
    generation = (1 if mode == "generation" else True) if rank == 1 else 0
    if mode not in {"generation", "bool_generation"}:
        generation = 0
    with pytest.raises(RuntimeError, match="admission failed"):
        reducer.reduce_(generation)
    # Global rejection before any numeric mutation, including the valid rank.
    for parameter, gradient in zip(parameters, before, strict=True):
        if gradient is None:
            assert parameter.grad is None
        else:
            assert torch.equal(parameter.grad, gradient)
    reducer.begin_update(2)
    with pytest.raises(RuntimeError, match="admission failed"):
        reducer.reduce_(2)


def _local_positive(rank, all_local):
    model, contract, parameters = _fixture()
    clip = FlatClipContract(model, contract)
    contract["version"] = 2
    for index, group in enumerate(contract["groups"]):
        group["communication"] = "mean" if index == 0 and not all_local else "local"
    reducer = ReferenceLayoutReducer(model, contract, dist.group.WORLD)
    expected = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=0.03, foreach=False)
    reference_optimizer = torch.optim.AdamW(expected, lr=0.03, foreach=False)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        _gradients(parameters, rank, step)
        _gradients(expected, rank, step)
        reducer.begin_update(step)
        _ready(reducer, parameters)
        local_b = parameters[0].grad[:2].clone()
        local_d = parameters[2].grad.clone()
        d_storage = parameters[2].grad
        receipt = reducer.reduce_(step)
        assert receipt["active_mean_groups"] == (0 if all_local else 1)
        assert receipt["active_local_groups"] == (3 if all_local else 2)
        assert receipt["peak_packed_bytes"] == (0 if all_local else 9 * 4)
        assert parameters[2].grad is d_storage
        assert torch.equal(parameters[0].grad[:2], local_b)
        assert torch.equal(parameters[2].grad, local_d)
        # Independent reference: average only the first captured group and
        # include both rank-local groups in this rank's full clip norm.
        packs = [
            torch.cat([expected[0].grad[2:].view(2, 3).T.flatten(), expected[1].grad, torch.zeros(1)]),
            expected[0].grad[:2].clone(),
            expected[2].grad.clone(),
        ]
        if not all_local:
            packs[0].div_(2)
            dist.all_reduce(packs[0])
        expected_norm = torch.nn.utils.clip_grad_norm_([SimpleNamespace(grad=value) for value in packs], 0.7)
        actual_norm = clip.clip_(0.7)
        assert torch.equal(actual_norm, expected_norm)
        expected[0].grad = torch.cat([packs[1], packs[0][:6].view(3, 2).T.flatten()])
        expected[1].grad = packs[0][6:8].clone()
        expected[2].grad = packs[2]
        norms = [None, None]
        dist.all_gather_object(norms, actual_norm.item())
        assert norms[0] != norms[1]
        for actual, reference in zip(parameters, expected, strict=True):
            if reference.grad is None:
                assert actual.grad is None
            else:
                assert torch.equal(actual.grad, reference.grad)
        optimizer.step()
        reference_optimizer.step()
        for actual, reference in zip(parameters, expected, strict=True):
            assert torch.equal(actual, reference)
            if reference not in reference_optimizer.state:
                assert actual not in optimizer.state
                continue
            for key, value in reference_optimizer.state[reference].items():
                assert torch.equal(optimizer.state[actual][key], value)
    weights = [None, None]
    dist.all_gather_object(weights, parameters[0].detach().tolist())
    assert weights[0] != weights[1]  # Rank-local updates are intentional.


def _worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        _positive(rank)
        _local_positive(rank, all_local=False)
        _local_positive(rank, all_local=True)
        for mode in [
            "layout",
            "mask",
            "extra",
            "noncontiguous",
            "duplicate",
            "missing",
            "replaced",
            "double_begin",
            "repeat",
            "generation",
            "bool_generation",
            "orphan_ready",
            "communication",
            "local_missing",
            "local_mask",
        ]:
            _negative(rank, mode)
    finally:
        dist.destroy_process_group()


def test_real_two_rank_packing_adam_and_collective_admission(tmp_path):
    mp.spawn(_worker, args=(f"file://{tmp_path}/gloo",), nprocs=2, join=True)


def test_overlapping_distinct_parameters_rejected_before_process_group():
    model, contract, parameters = _fixture()
    parameters[1] = torch.nn.Parameter(parameters[0].detach()[:2])
    # Alias detection is a constructor-local error, before DefaultState is needed.
    with pytest.raises(ValueError, match="alias overlapping"):
        ReferenceLayoutReducer(model, deepcopy(contract), None)


def test_same_parameter_alias_rejected_but_flat_slices_are_supported():
    parameter = torch.nn.Parameter(torch.ones(2))
    model = SimpleNamespace(named_parameters=lambda: iter([("a", parameter), ("b", parameter)]))
    contract = {
        "version": 1,
        "groups": [
            {"dtype": "torch.float32", "numel": 4, "pieces": [{"name": "a", "shape": [2]}, {"name": "b", "shape": [2]}]}
        ],
    }
    with pytest.raises(ValueError, match="alias overlapping"):
        ReferenceLayoutReducer(model, contract, None)


@pytest.mark.parametrize(
    "defect",
    [
        "v1_local",
        "v1_communication",
        "unknown_group",
        "unknown_top",
        "unknown_piece",
        "missing_communication",
        "invalid_communication",
        "empty",
        "missing_piece",
        "missing_group",
        "mixed_dtype",
        "size",
        "bool_version",
    ],
)
def test_invalid_local_contract_rejected_before_process_group(defect):
    model, contract, _ = _fixture()
    contract["version"] = 2
    for group in contract["groups"]:
        group["communication"] = "local"
    if defect.startswith("v1"):
        contract["version"] = 1
        for group in contract["groups"]:
            group.pop("communication")
        contract["groups"][0]["local" if defect == "v1_local" else "communication"] = "local"
    elif defect == "unknown_group":
        contract["groups"][0]["local"] = True
    elif defect == "unknown_top":
        contract["local"] = True
    elif defect == "unknown_piece":
        contract["groups"][0]["pieces"][0]["local"] = True
    elif defect == "missing_communication":
        contract["groups"][0].pop("communication")
    elif defect == "invalid_communication":
        contract["groups"][0]["communication"] = "sum"
    elif defect == "empty":
        contract["groups"] = []
    elif defect == "missing_piece":
        contract["groups"][0]["pieces"].pop()
    elif defect == "missing_group":
        contract["groups"].pop()
    elif defect == "mixed_dtype":
        piece = contract["groups"][2]["pieces"].pop()
        contract["groups"][0]["pieces"].append(piece)
        contract["groups"][0]["numel"] += 2
        contract["groups"].pop(2)
    elif defect == "size":
        contract["groups"][0]["numel"] += 1
    elif defect == "bool_version":
        contract["version"] = True
    with pytest.raises(ValueError):
        ReferenceLayoutReducer(model, contract, None)
