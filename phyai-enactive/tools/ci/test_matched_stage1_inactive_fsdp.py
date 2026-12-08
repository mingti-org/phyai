"""Explicit zero-gradient ownership, using the real tiny SFT/FSDP/Adam owners.

CPU defaults to one Gloo rank; torchrun exercises multiple CPU ranks. An
allocated CUDA probe must explicitly set ENACTIVE_INACTIVE_FSDP_DEVICE=cuda.
These checks do not establish full-model, four-rank training equivalence.
"""

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from enactive.training.rl.policies.sft_fsdp import normalize_fsdp_wrap_strategy
from tools.ci.test_matched_stage1_fsdp_contract import (
    _PreparedPolicy,
    _assert_exact,
    _batch,
    _decoder_owners,
    _logical_snapshot,
    _manager,
    _optimizer,
    _template,
    _wrap,
)


OLD = "decoder_grouped_preserve_clip"
NEW = "decoder_grouped_include_unused"
PARTS = ("self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")


def _bytes_equal(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    assert torch.equal(
        left.contiguous().reshape(-1).view(torch.uint8), right.contiguous().reshape(-1).view(torch.uint8)
    )


def test_include_unused_changes_only_ownership_and_persisted_identity():
    template = _template()
    old = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy=OLD)
    model = deepcopy(template)
    parameters = {
        name: (id(value), value.detach().clone()) for name, value in model.named_parameters(remove_duplicate=False)
    }
    rng = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    new = _PreparedPolicy(model, fsdp_wrap_strategy=NEW)
    _assert_exact((torch.get_rng_state(), np.random.get_state(), random.getstate()), rng)
    for name, value in model.named_parameters(remove_duplicate=False):
        identity, initial = parameters[name]
        assert id(value) == identity
        _bytes_equal(value.detach(), initial)
    assert normalize_fsdp_wrap_strategy(NEW) == NEW
    assert new._matched_logical_flat_groups == old._matched_logical_flat_groups
    assert list(new.state_dict()) == list(old.state_dict())
    for name, value in new.state_dict().items():
        _bytes_equal(value, old.state_dict()[name])
    old_contract = deepcopy(old._matched_fsdp_wrap_receipt)
    new_contract = deepcopy(new._matched_fsdp_wrap_receipt)
    assert old_contract.pop("strategy") == OLD
    assert new_contract.pop("strategy") == NEW
    differing = [
        (left, right)
        for left, right in zip(old_contract["decoder_owners"], new_contract["decoder_owners"], strict=True)
        if left != right
    ]
    assert len(differing) == 1
    left, right = differing[0]
    assert left["side"] == right["side"] == "prefix"
    assert left["preserved_last_prefix_outputs"] is True
    assert right["preserved_last_prefix_outputs"] is False
    right["preserved_last_prefix_outputs"] = True
    assert new_contract == old_contract
    for (name, previous), (other, current) in zip(old.model.named_modules(), model.named_modules(), strict=True):
        assert name == other and type(previous) is type(current)
        assert previous.forward.__func__ is current.forward.__func__
    assert model.understander.lm_head.weight is model.understander.model.language_model.embed_tokens.weight


def test_include_unused_resume_rejects_previous_grouping_before_restore(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    template = _template()
    policies = [_PreparedPolicy(deepcopy(template), fsdp_wrap_strategy=strategy) for strategy in (OLD, NEW)]
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create({"enactive_sft": {"checkpoint_format": "local_shard"}})
    worker._world_size = 4
    loaded = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda _self, path: loaded.append(path))
    contracts = []
    for policy in policies:
        worker.model = SimpleNamespace(module=policy)
        contracts.append(worker._fsdp_wrap_contract())
    sidecar = tmp_path / "enactive-fsdp-wrap.json"
    for index, policy in enumerate(policies):
        worker.model = SimpleNamespace(module=policy)
        sidecar.write_text(json.dumps(contracts[1 - index]))
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(tmp_path))
        assert loaded == []
        sidecar.write_text(json.dumps(contracts[index]))
        worker.load_checkpoint(str(tmp_path))
        assert loaded == [str(tmp_path)]
        loaded.clear()
    altered = deepcopy(contracts[1])
    for row in altered["decoder_owners"]:
        if row["side"] == "prefix":
            row["preserved_last_prefix_outputs"] = True
    sidecar.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="same FSDP wrap contract"):
        worker.load_checkpoint(str(tmp_path))
    assert loaded == []


@pytest.mark.parametrize("weight_decay", [0.0, 0.5])
def test_actual_fsdp_zero_gradient_Adam_and_nonzero_decay(tmp_path, weight_decay):
    """Two real backward microbatches and three real optimizer updates per rank."""
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    import enactive.training.rl.policies.sft_fsdp as owner
    from tools.ci.flat_clip_contract import FlatClipStrategy, canonical_name

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    requested = os.environ.get("ENACTIVE_INACTIVE_FSDP_DEVICE", "cpu")
    assert requested in {"cpu", "cuda"}
    device = torch.device(requested, local_rank) if requested == "cuda" else torch.device("cpu")
    if requested == "cuda":
        assert torch.cuda.is_available(), "Allocated CUDA is required; never silently fall back to CPU"
        torch.cuda.set_device(device)
    os.environ.setdefault("LOCAL_RANK", "0")
    rendezvous = "env://" if world > 1 else f"file://{tmp_path / 'rendezvous'}"
    dist.init_process_group(
        "nccl" if requested == "cuda" else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    report = {
        "passed": False,
        "device": str(device),
        "rank": rank,
        "world_size": world,
        "strategy": NEW,
        "steps": [],
        "full_training_raw_alignment_proven": False,
        "source_sha256": {
            str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (owner.__file__, __file__)
        },
    }
    try:
        template = _template()
        models = [
            _wrap(_PreparedPolicy(deepcopy(template).to(device), fsdp_wrap_strategy=strategy), device)
            for strategy in (OLD, NEW)
        ]
        optimizers = [_optimizer(model) for model in models]
        # Large, exactly representable decay exposes semantics that a tiny
        # coefficient can hide through BF16 rounding. The optimizer is unchanged.
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group.update(lr=0.25, weight_decay=weight_decay)
        managers = [
            _manager(model, optimizer, device, grouped=True)
            for model, optimizer in zip(models, optimizers, strict=True)
        ]
        # As in formal parity, both arms clip in one explicit flat layout.
        # This tiny-model layout is captured from actual FSDP metadata, not
        # represented as the full-model native execution's layout.
        layout = {"version": 1, "groups": [], "inactive_extras": []}
        for name, flat in models[1].named_parameters():
            layout["groups"].append(
                {
                    "dtype": str(flat.dtype),
                    "numel": flat.numel(),
                    "pieces": [
                        {"name": canonical_name(name + "." + fqn), "shape": list(shape)}
                        for fqn, shape in zip(flat._fqns, flat._shapes, strict=True)
                    ],
                }
            )
        for manager in managers:
            manager._strategy = FlatClipStrategy(manager._strategy, manager.model, layout)
        initial = [_logical_snapshot(model, optimizer) for model, optimizer in zip(models, optimizers, strict=True)]
        _assert_exact(initial[0], initial[1])
        layers = _decoder_owners(models[1])["prefix"]
        last = layers[-1]
        assert isinstance(last, FSDP)
        assert set(last._handle.flat_param._fqns) == {
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            *PARTS,
        }
        assert last._handle.flat_param.dtype == torch.bfloat16
        names = [f"model.understander.model.language_model.layers.{len(layers) - 1}.{part}" for part in PARTS]
        report.update(
            inactive_parameters=names,
            actual_optimizer_fused=[o.defaults["fused"] for o in optimizers],
            lr=0.25,
            weight_decay=weight_decay,
            accumulation=2,
            clip_layout_scope="shared actual tiny FSDP layout; not the full native model",
            actual_flat_fqns=list(last._handle.flat_param._fqns),
        )
        if requested == "cuda":
            prop = torch.cuda.get_device_properties(device)
            report["gpu"] = {"name": prop.name, "uuid": str(prop.uuid)}
        for step in range(3):
            losses = [[], []]
            for micro in range(2):
                batch = _batch(step, micro, rank, device)
                for index, model in enumerate(models):
                    output = model(**batch)
                    losses[index].append(
                        {key: output[key].detach().clone() for key in ("loss", "loss_action", "loss_representation")}
                    )
                    with model.no_sync() if micro == 0 else nullcontext():
                        (output["loss"] / 2).backward()
            same_trajectory = weight_decay == 0 or step == 0
            if same_trajectory:
                _assert_exact(losses[0], losses[1], f"step{step}.loss")
            before = [_logical_snapshot(model, optimizer) for model, optimizer in zip(models, optimizers, strict=True)]
            assert any(
                row["gradient"] is not None and torch.count_nonzero(row["gradient"])
                for name, row in before[1].items()
                if name not in names
            )
            for name in before[0]:
                if name not in names and same_trajectory:
                    _assert_exact(before[0][name], before[1][name], f"step{step}.{name}")
                elif name in names:
                    assert before[0][name]["gradient"] is None
                    _bytes_equal(before[1][name]["gradient"], torch.zeros_like(before[1][name]["parameter"]))
            norms = [FSDPModelManager.optimizer_step(manager)[0] for manager in managers]
            assert all(np.isfinite(norm) and norm > 0.03125 for norm in norms)
            if same_trajectory:
                assert norms[0] == norms[1]
            after = [_logical_snapshot(model, optimizer) for model, optimizer in zip(models, optimizers, strict=True)]
            for name in after[0]:
                if name not in names:
                    if same_trajectory:
                        _assert_exact(after[0][name], after[1][name], f"step{step}.Adam.{name}")
                    continue
                old, new = after[0][name], after[1][name]
                _bytes_equal(old["parameter"], initial[0][name]["parameter"])
                assert old["optimizer"]["step"].item() == 0
                assert new["optimizer"]["step"].item() == step + 1
                for field in ("exp_avg", "exp_avg_sq"):
                    _bytes_equal(new["optimizer"][field], torch.zeros_like(new["optimizer"][field]))
                _bytes_equal(new["gradient"], torch.zeros_like(new["gradient"]))
                _bytes_equal(new["parameter"], before[1][name]["parameter"] * (1 - 0.25 * weight_decay))
                assert torch.equal(new["parameter"], before[1][name]["parameter"]) == (weight_decay == 0)
            report["steps"].append(
                {
                    "completed_updates": step + 1,
                    "cross_strategy_trajectory_compared": same_trajectory,
                    "loss_and_active_states_exact": True if same_trajectory else None,
                    "inactive_zero_gradients": 4,
                    "inactive_Adam_step": step + 1,
                    "decay_update_exact": True,
                    "norms": [float(norm) for norm in norms],
                }
            )
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
        report["passed"] = True
    finally:
        dist.destroy_process_group()
        report["process_group_destroyed"] = not dist.is_initialized()
        destination = Path(os.environ.get("ENACTIVE_INACTIVE_FSDP_REPORT_DIR", str(tmp_path)))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"rank-{rank}-decay-{weight_decay}.json").write_text(json.dumps(report, indent=2) + "\n")
