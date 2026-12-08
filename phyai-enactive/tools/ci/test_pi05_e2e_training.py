"""The E2E result gate must reject missing work and false resume parity."""

from argparse import Namespace
from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from tools.ci.pi05_e2e_training import (
    _fixed_batch_losses,
    _observer,
    _parameter_witnesses,
    _tensor_digest,
    _witness_indices,
    compare_runs,
)


def _runs(tmp_path):
    args = Namespace(
        reference=tmp_path / "full",
        interrupted=tmp_path / "prefix",
        resumed=tmp_path / "resumed",
        output=tmp_path / "report.json",
        steps=4,
        split_step=2,
        atol=0.0,
        rtol=0.0,
    )
    rows = [
        {
            "step": step,
            "loss": 1.0 / step,
            "grad_norm": 0.25,
            "batch_sha256": str(step),
            "samples": [{"episode_index": 0, "frame_index": step}],
        }
        for step in range(1, 5)
    ]
    for root, selected in ((args.reference, rows), (args.interrupted, rows[:2]), (args.resumed, rows[2:])):
        root.mkdir()
        (root / "training-trace-rank0.json").write_text(json.dumps(selected))
        (root / "training-end-rank0.json").write_text(
            json.dumps(
                {
                    "global_step": selected[-1]["step"],
                    "changed_tensors": 1,
                    "optimizer_sha256": "optimizer",
                    "scheduler_sha256": "scheduler",
                    "rng_sha256": "rng",
                }
            )
        )
        save_file({"weight": torch.tensor([1.0, 2.0])}, root / "model.safetensors")
    return args


def test_compare_proves_fixed_order_budget_and_final_weights(tmp_path):
    args = _runs(tmp_path)
    report = compare_runs(args)
    assert report["passed"]
    assert report["portable_weights"] == {"tensors": 1, "max_abs_difference": 0.0, "atol": 0.0, "rtol": 0.0}
    assert report["losses"]["training-trace-rank0"] == [1.0, 0.5, 1.0 / 3, 0.25]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("step", 1, "continue at the next update"),
        ("batch_sha256", "different", "Data order"),
        ("samples", [{"episode_index": 1, "frame_index": 3}], "Data order"),
        ("loss", 1.25, "loss differs"),
        ("grad_norm", float("nan"), "grad_norm differs"),
    ],
)
def test_compare_rejects_wrong_resume_trajectory(tmp_path, field, value, message):
    args = _runs(tmp_path)
    path = args.resumed / "training-trace-rank0.json"
    rows = json.loads(path.read_text())
    rows[0][field] = value
    path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError, match=message):
        compare_runs(args)
    assert not args.output.exists()


def test_compare_tolerance_is_explicit_and_does_not_cover_changed_data(tmp_path):
    args = _runs(tmp_path)
    save_file({"weight": torch.tensor([1.00001, 2.0])}, args.resumed / "model.safetensors")
    with pytest.raises(AssertionError, match="weight"):
        compare_runs(args)
    args.atol = 2e-5
    assert compare_runs(args)["portable_weights"]["max_abs_difference"] > 0
    path = args.resumed / "training-trace-rank0.json"
    rows = json.loads(path.read_text())
    rows[0]["batch_sha256"] = "different"
    path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError, match="Data order"):
        compare_runs(args)


def test_matching_export_cannot_hide_wrong_native_optimizer_state(tmp_path):
    args = _runs(tmp_path)
    path = args.resumed / "training-end-rank0.json"
    end = json.loads(path.read_text())
    end["optimizer_sha256"] = "reset-adam-moments"
    path.write_text(json.dumps(end))
    with pytest.raises(AssertionError, match="optimizer_sha256"):
        compare_runs(args)


def test_trace_observation_does_not_change_rng_inputs_or_parameters(tmp_path):
    torch.manual_seed(42)
    model = torch.nn.Linear(2, 2)
    inputs = {
        "pixels": torch.arange(12, dtype=torch.bfloat16).reshape(1, 3, 2, 2),
        "sample_meta": [{"episode_index": 0, "frame_index": 9}],
    }
    before = _parameter_witnesses(model)
    digest = _tensor_digest(inputs)
    rng = torch.get_rng_state().clone()
    observer = _observer(tmp_path, rank=0, stop_after=2)
    observer.on_backward_end(
        None, SimpleNamespace(global_step=0), None, trainer=None, model=model, inputs=inputs, loss=torch.tensor(0.5)
    )
    observer.on_update_end(
        None, SimpleNamespace(global_step=1), None, trainer=None, model=model, grad_norm=torch.tensor(0.1)
    )
    torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
    assert before == _parameter_witnesses(model)
    assert digest == _tensor_digest(inputs)
    captured = torch.load(tmp_path / "probe-batch-rank0.pt", weights_only=True)
    assert _tensor_digest(captured, include_scalars=True) == _tensor_digest(inputs, include_scalars=True)
    (row,) = json.loads((tmp_path / "training-trace-rank0.json").read_text())
    assert row["samples"] == [{"episode_index": 0, "frame_index": 9}]
    inputs["pixels"][0, 0, 0, 0] = 1
    assert _tensor_digest(inputs) != digest


@pytest.mark.parametrize("joint_stage1", [False, True])
def test_zero_lr_control_requires_unchanged_weights_and_executed_optimizer(tmp_path, monkeypatch, joint_stage1):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1)
    observer = _observer(tmp_path, rank=0, stop_after=None, zero_learning_rate_control=True, joint_stage1=joint_stage1)
    observer.initial = _parameter_witnesses(model)
    state = SimpleNamespace(global_step=1)
    with pytest.raises(AssertionError, match="materialize optimizer state"):
        observer.on_train_end(None, state, None, model=model, optimizer=optimizer, lr_scheduler=scheduler)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    observer.on_train_end(None, state, None, model=model, optimizer=optimizer, lr_scheduler=scheduler)
    result = json.loads((tmp_path / "training-end-rank0.json").read_text())
    assert result["changed_tensors"] == 0
    assert result["zero_learning_rate_control"] is True
    if joint_stage1:
        assert (tmp_path / "training-trace-rank0.json").is_file()
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(AssertionError, match="control changed"):
        observer.on_train_end(None, state, None, model=model, optimizer=optimizer, lr_scheduler=scheduler)


def test_fixed_input_probe_reuses_training_loss_and_distinguishes_zero_lr_from_learning(tmp_path):
    # Exercise the probe against a real stochastic differentiable objective.
    # Production construction remains build_enactive_trainer; this isolates
    # the replay contract without replacing the real GPU acceptance.
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    batch = {
        "x": torch.tensor([[1.0, 2.0]]),
        "target": torch.tensor([[1.0]]),
        "sample_meta": [{"episode_index": 1272, "frame_index": 0, "state": np.array([1.0, 2.0])}],
    }
    path = tmp_path / "batch.pt"
    torch.save(batch, path)
    calls = []

    def compute_loss(actual, inputs, return_outputs=False):
        calls.append(actual.training)
        prediction = actual(inputs["x"]) + torch.rand(()) * 0.01
        loss = (prediction - inputs["target"]).square().mean()
        return (loss, {"loss_rel_valid": loss, "loss_rel_pad": loss * 0}) if return_outputs else loss

    trainer = SimpleNamespace(
        model=model,
        _prepare_inputs=lambda inputs: inputs,
        compute_loss_context_manager=nullcontext,
        compute_loss=compute_loss,
    )
    before = _fixed_batch_losses(trainer, [path], seed=42)
    control = _fixed_batch_losses(trainer, [path], seed=42)
    assert before == control
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    compute_loss(model, batch).backward()
    optimizer.step()
    after = _fixed_batch_losses(trainer, [path], seed=42)
    assert all(calls)
    assert before[0]["batch_sha256"] == after[0]["batch_sha256"]
    assert after[0]["loss"] < before[0]["loss"]
    assert before[0]["samples"] == [{"episode_index": 1272, "frame_index": 0}]
    json.dumps(before, allow_nan=False)


def test_frozen_rank_uses_global_learning_evidence(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1)
    observer = _observer(tmp_path, rank=0, stop_after=None)
    observer.initial = _parameter_witnesses(model)
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def other_rank_updates(evidence, op):
        assert evidence.tolist() == [0, 0]
        evidence.add_(torch.tensor([2, 2]))

    monkeypatch.setattr(torch.distributed, "all_reduce", other_rank_updates)
    observer.on_train_end(
        None, SimpleNamespace(global_step=2), None, model=model, optimizer=optimizer, lr_scheduler=scheduler
    )
    assert json.loads((tmp_path / "training-end-rank0.json").read_text())["changed_tensors"] == 0
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda evidence, op: None)
    with pytest.raises(AssertionError, match="did not change"):
        observer.on_train_end(
            None, SimpleNamespace(global_step=2), None, model=model, optimizer=optimizer, lr_scheduler=scheduler
        )


@pytest.mark.parametrize("numel", [1, 2, 31, 32, 33, 2**24, 2**24 + 1, 524_288_000, 3_000_000_000])
def test_parameter_witness_indices_cover_large_tensor_endpoints_without_rounding(numel):
    # A real token embedding has hundreds of millions of elements. FP32
    # linspace rounds its last index up to numel, causing a CUDA device assert.
    indices = _witness_indices(numel, device="cpu")
    assert indices.dtype == torch.int64
    assert len(indices) == min(32, numel)
    assert indices[0].item() == 0
    assert indices[-1].item() == numel - 1
    assert len(indices.unique()) == len(indices)
    assert torch.all((indices >= 0) & (indices < numel))
