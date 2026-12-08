"""Explicit tree arithmetic and admission with four real Gloo processes."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tools.ci.flat_reduce_contract import (
    ReferenceLayoutReducer,
    communication_modes,
    reduction_trees,
    sum_reduction_tree,
    validate_reduction_tree,
)
from tools.ci.test_flat_reduce_contract import _fixture, _ready

TREE = [0, [1, [2, 3]]]
OTHER = [[[0, 1], 2], 3]


def _bits_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def _right(values):
    a, b, c, d = [g / 2 for g in values]
    return (a + (b + (c + d))) / 2


def _operands(dtype=torch.float32):
    # Finite cancellation, smallest subnormal, signed zero and normal boundaries.
    if dtype == torch.float32:
        tiny = torch.tensor([1], dtype=torch.int32).view(torch.float32).item()
        return torch.tensor(
            [
                [1e20, tiny, -tiny, -0.0, 2.0, -2.0],
                [-1e20, tiny, tiny, -0.0, 3.0, -3.0],
                [3.0, tiny, -tiny, -0.0, 4.0, -4.0],
                [4.0, tiny, tiny, -0.0, 5.0, -5.0],
            ],
            dtype=dtype,
        )
    return torch.tensor([[1e4, -0.0], [-1e4, -0.0], [1.0, -0.0], [2.0, -0.0]], dtype=dtype)


def _tree_positive(rank):
    model, contract, parameters = _fixture()
    contract["version"] = 3
    for i, group in enumerate(contract["groups"]):
        group["communication"] = "local" if i == 1 else "mean"
        if i in (0, 2):
            group["reduction_tree"] = deepcopy(TREE)
    reducer = ReferenceLayoutReducer(model, contract, dist.group.WORLD)
    expected = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=0.03, weight_decay=0.1, foreach=False)
    reference = torch.optim.AdamW(expected, lr=0.03, weight_decay=0.1, foreach=False)
    fp32, bf16 = _operands(), _operands(torch.bfloat16)
    assert not torch.equal(_right(fp32), (((fp32[0] / 2 + fp32[1] / 2) + fp32[2] / 2) + fp32[3] / 2) / 2)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        parameters[0].grad = torch.cat([torch.tensor([rank + 0.25, -rank - 0.5]), fp32[rank]])
        parameters[1].grad = torch.tensor([rank + 0.5, -0.25]) if step == 0 else None
        parameters[2].grad = bf16[rank].clone()
        before = [p.grad for p in parameters]
        expected[0].grad = torch.cat([parameters[0].grad[:2].clone(), _right(fp32)])
        expected[1].grad = _right([torch.tensor([r + 0.5, -0.25]) for r in range(4)]) if step == 0 else None
        expected[2].grad = _right(bf16)
        reducer.begin_update(step)
        _ready(reducer, parameters)
        receipt = reducer.reduce_(step)
        assert receipt["reduction_trees"] == [TREE, None, TREE, None]
        assert receipt["process_group_ranks"] == [0, 1, 2, 3]
        assert receipt["predivide"] == receipt["postdivide"] == 2
        assert receipt["active_local_groups"] == 1 and receipt["active_mean_groups"] == 2
        for p, e, old in zip(parameters, expected, before, strict=True):
            assert p.grad is old
            if e.grad is None:
                assert p.grad is None
            else:
                _bits_equal(p.grad, e.grad)
        optimizer.step()
        reference.step()
        for p, e in zip(parameters, expected, strict=True):
            _bits_equal(p, e)
            if e in reference.state:
                assert set(optimizer.state[p]) == set(reference.state[e])
                for key in reference.state[e]:
                    _bits_equal(optimizer.state[p][key], reference.state[e][key])
            else:
                assert p not in optimizer.state


def _default_compatibility(rank):
    # v1, v2 and unconfigured v3 use exactly the same default collective path.
    results = []
    for version in (1, 2, 3):
        p = torch.nn.Parameter(torch.ones(6))
        model = SimpleNamespace(named_parameters=lambda p=p: iter([("p", p)]))
        group = {"dtype": "torch.float32", "numel": 6, "pieces": [{"name": "p", "shape": [6]}]}
        if version >= 2:
            group["communication"] = "mean"
        reducer = ReferenceLayoutReducer(model, {"version": version, "groups": [group]}, dist.group.WORLD)
        p.grad = _operands()[rank].clone()
        reducer.begin_update(0)
        reducer.mark_ready(p.grad)
        receipt = reducer.reduce_(0)
        if version < 3:
            assert "reduction_trees" not in receipt and "process_group_ranks" not in receipt
        results.append(p.grad.clone())
    _bits_equal(results[0], results[1])
    _bits_equal(results[0], results[2])


def _collective_rejection(rank):
    for difference in ("tree", "optional", "mask"):
        model, contract, parameters = _fixture()
        contract["version"] = 3
        for g in contract["groups"]:
            g["communication"] = "mean"
        contract["groups"][0]["reduction_tree"] = deepcopy(TREE)
        if rank == 1:
            if difference == "tree":
                contract["groups"][0]["reduction_tree"] = deepcopy(OTHER)
            elif difference == "optional":
                contract["groups"][0].pop("reduction_tree")
        reducer = ReferenceLayoutReducer(model, contract, dist.group.WORLD)
        parameters[0].grad = torch.ones_like(parameters[0])
        if difference == "mask" and rank == 1:
            parameters[1].grad = torch.ones_like(parameters[1])
        reducer.begin_update(0)
        _ready(reducer, parameters)
        before = [None if p.grad is None else p.grad.clone() for p in parameters]
        with pytest.raises(RuntimeError, match="admission failed"):
            reducer.reduce_(0)
        for p, b in zip(parameters, before, strict=True):
            if b is None:
                assert p.grad is None
            else:
                _bits_equal(p.grad, b)
    model, contract, _ = _fixture()
    contract["version"] = 3
    for g in contract["groups"]:
        g["communication"] = "mean"
    contract["groups"][0]["reduction_tree"] = [0, 1]
    with pytest.raises(ValueError, match="each process-group rank"):
        ReferenceLayoutReducer(model, contract, dist.group.WORLD)


def _worker(rank, init):
    torch.set_num_threads(1)
    torch.set_flush_denormal(False)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=init, timeout=timedelta(seconds=45))
    try:
        _tree_positive(rank)
        _default_compatibility(rank)
        _collective_rejection(rank)
        # Non-default group maps local leaf 0/1 to global rank 1/3 explicitly.
        subgroup = dist.new_group([1, 3], backend="gloo")
        if rank in (1, 3):
            p = torch.nn.Parameter(torch.ones(1))
            model = SimpleNamespace(named_parameters=lambda p=p: iter([("p", p)]))
            c = {
                "version": 3,
                "groups": [
                    {
                        "dtype": "torch.float32",
                        "numel": 1,
                        "pieces": [{"name": "p", "shape": [1]}],
                        "communication": "mean",
                        "reduction_tree": [0, 1],
                    }
                ],
            }
            reducer = ReferenceLayoutReducer(model, c, subgroup)
            p.grad = torch.tensor([float(rank)])
            reducer.begin_update(0)
            reducer.mark_ready(p.grad)
            receipt = reducer.reduce_(0)
            assert receipt["process_group_ranks"] == [1, 3]
            _bits_equal(p.grad, torch.tensor([2.0]))
            dist.destroy_process_group(subgroup)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_real_four_rank_tree_arithmetic_default_compatibility_and_admission(tmp_path):
    mp.spawn(_worker, args=(f"file://{tmp_path}/gloo",), nprocs=4, join=True)


@pytest.mark.parametrize(
    "tree",
    [
        None,
        True,
        False,
        1.0,
        "0",
        [],
        [0],
        [0, 1, 2],
        [0, [1, [2, 2]]],
        [0, [1, [2, 4]]],
        [-1, [0, 1]],
        [False, [1, [2, 3]]],
        (0, 1),
    ],
)
def test_invalid_tree_structure(tree):
    with pytest.raises(ValueError):
        validate_reduction_tree(tree, 4)


@pytest.mark.parametrize(
    "version,mode,tree", [(1, None, [0, 1]), (2, "mean", [0, 1]), (3, "local", [0, 1]), (3, "mean", None)]
)
def test_schema_rejects_tree_on_old_or_local_contract(version, mode, tree):
    _, contract, _ = _fixture()
    contract["version"] = version
    if mode is not None:
        for g in contract["groups"]:
            g["communication"] = mode
    contract["groups"][0]["reduction_tree"] = tree
    with pytest.raises(ValueError):
        communication_modes(contract)


def test_tree_snapshot_and_operand_dtype_rejection():
    _, contract, _ = _fixture()
    contract["version"] = 3
    for g in contract["groups"]:
        g["communication"] = "mean"
    contract["groups"][0]["reduction_tree"] = deepcopy(TREE)
    snapshot = reduction_trees(contract, 4)
    contract["groups"][0]["reduction_tree"][0] = 3
    assert snapshot[0] == TREE
    with pytest.raises(ValueError, match="identical storage dtype"):
        sum_reduction_tree([torch.ones(1), torch.ones(1, dtype=torch.float64)], [0, 1])
    with pytest.raises(ValueError, match="floating-point"):
        sum_reduction_tree([torch.ones(1, dtype=torch.int32)], 0)
