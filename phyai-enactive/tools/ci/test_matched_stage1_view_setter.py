"""Actual matched-worker tensor-view assignment, complete updates and resume."""

from copy import deepcopy
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, _flat_param

from enactive.training.rl.policies.sft_fsdp import (
    install_guarded_direct_tensor_views,
    normalize_fsdp_tensor_view_setter,
    validate_fsdp_tensor_view_setter_config,
)
from tools.ci import test_matched_stage1_fsdp_contract as contract


@pytest.fixture
def cpu_group(tmp_path):
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            rank=0,
            world_size=1,
            timeout=timedelta(minutes=2),
        )
    try:
        yield
    finally:
        if owned and dist.is_initialized():
            dist.destroy_process_group()


def _small_wrapped(linear_type=nn.Linear, *, use_orig_params=False):
    model = nn.Sequential(linear_type(4, 4), nn.Linear(4, 4))
    model.fsdp_wrap_strategy = "flow_grouped_preserve_clip"
    return FSDP(
        model,
        device_id=torch.device("cpu"),
        use_orig_params=use_orig_params,
        sharding_strategy=ShardingStrategy.NO_SHARD,
    )


def test_checked_default_and_configuration_rejections():
    from omegaconf import OmegaConf

    assert normalize_fsdp_tensor_view_setter(None) == "checked"
    with pytest.raises(ValueError, match="fsdp_tensor_view_setter"):
        normalize_fsdp_tensor_view_setter("unsafe")
    # Checked leaves the old configuration space unchanged.
    validate_fsdp_tensor_view_setter_config({}, wrap_strategy="precision_leaf", setter="checked")
    valid = OmegaConf.create(
        {"fsdp_config": {"strategy": "fsdp", "sharding_strategy": "no_shard", "use_orig_params": False}}
    )
    validate_fsdp_tensor_view_setter_config(valid, wrap_strategy="flow_grouped_preserve_clip", setter="guarded_direct")
    with pytest.raises(ValueError, match="explicit matched grouped"):
        validate_fsdp_tensor_view_setter_config(valid, wrap_strategy="precision_leaf", setter="guarded_direct")
    for field, value in (
        ("use_orig_params", True),
        ("cpu_offload", True),
        ("amp_autocast", {"enabled": True}),
        ("mixed_precision", {"param_dtype": "bf16"}),
    ):
        invalid = deepcopy(valid)
        invalid.fsdp_config[field] = value
        with pytest.raises(ValueError, match="requires FSDP1"):
            validate_fsdp_tensor_view_setter_config(
                invalid, wrap_strategy="flow_grouped_preserve_clip", setter="guarded_direct"
            )


@pytest.mark.parametrize("kind", ["setter", "deleter", "getter", "descriptor", "global_hook", "prior_install"])
def test_rejects_nonordinary_assignment_before_mutating_handles(cpu_group, monkeypatch, kind):
    class Custom(nn.Linear):
        pass

    model = _small_wrapped(Custom)
    if kind == "setter":
        monkeypatch.setattr(Custom, "__setattr__", lambda self, name, value: nn.Module.__setattr__(self, name, value))
    elif kind == "deleter":
        monkeypatch.setattr(Custom, "__delattr__", lambda self, name: nn.Module.__delattr__(self, name))
    elif kind == "getter":
        monkeypatch.setattr(Custom, "__getattr__", lambda self, name: nn.Module.__getattr__(self, name))
    elif kind == "descriptor":
        # A class attribute equal to None is still occupied and must be rejected.
        monkeypatch.setattr(Custom, "weight", None, raising=False)
    elif kind == "prior_install":
        model._handle._setattr_tensor = lambda *_args: None
    hook = (
        nn.modules.module.register_module_parameter_registration_hook(lambda *_args: None)
        if kind == "global_hook"
        else None
    )
    original = model._handle._setattr_tensor
    try:
        with pytest.raises(
            ValueError, match="custom attribute|descriptor/attribute|registration hooks|original checked"
        ):
            install_guarded_direct_tensor_views(model)
        assert model._handle._setattr_tensor is original
        assert model._handle._setattr_param is _flat_param._safe_setattr_tensor_or_param
    finally:
        if hook is not None:
            hook.remove()


def test_actual_orig_params_rejected_and_parameter_lifecycle_preserved(cpu_group):
    unsupported = _small_wrapped(use_orig_params=True)
    with pytest.raises(ValueError, match="use_orig_params=False"):
        install_guarded_direct_tensor_views(unsupported)
    wrapped = _small_wrapped()
    original_state = {key: value.clone() for key, value in wrapped.state_dict().items()}
    environment = os.environ.get("FSDP_USE_UNSAFE_SETATTR")
    calls = []
    hook = wrapped.module[0].register_forward_hook(lambda *_args: calls.append(True))
    receipt = install_guarded_direct_tensor_views(wrapped)
    assert receipt["selected_handles"] == 1
    assert wrapped._handle._setattr_param is _flat_param._safe_setattr_tensor_or_param
    wrapped(torch.ones(2, 4)).sum().backward()
    assert calls == [True]
    hook.remove()
    contract._assert_exact(wrapped.state_dict(), original_state, "state_dict_after_views")
    with FSDP.summon_full_params(wrapped):
        assert isinstance(wrapped.module[0].weight, nn.Parameter)
    wrapped.load_state_dict(original_state)
    contract._assert_exact(wrapped.state_dict(), original_state, "restored_state_dict")
    assert os.environ.get("FSDP_USE_UNSAFE_SETATTR") == environment
    with pytest.raises(ValueError, match="prior install"):
        install_guarded_direct_tensor_views(wrapped)


def test_actual_worker_records_setter_and_rejects_cross_choice_resume(cpu_group, tmp_path, monkeypatch):
    from tools.ci import pi05_maniskill_stage1 as stage1

    workers = []
    template = contract._template()
    for choice in ("checked", "guarded_direct"):
        model = contract._wrap(
            contract._PreparedPolicy(deepcopy(template), fsdp_wrap_strategy="flow_grouped_preserve_clip"),
            torch.device("cpu"),
        )
        worker = contract._install_reduction_through_worker(model, tmp_path / choice, tensor_view_setter=choice)
        workers.append(worker)
        assert model._handle._setattr_param is _flat_param._safe_setattr_tensor_or_param
        assert model._handle._setattr_tensor is (
            _flat_param._unsafe_setattr_tensor
            if choice == "guarded_direct"
            else _flat_param._safe_setattr_tensor_or_param
        )
    checked, direct = [worker._fsdp_wrap_contract() for worker in workers]
    assert "tensor_view_setter" not in checked, "Default checkpoint sidecar must stay unchanged"
    assert direct.pop("tensor_view_setter")["strategy"] == "guarded_direct"
    assert checked == direct
    checkpoint = tmp_path / "resume"
    checkpoint.mkdir()
    path = checkpoint / "enactive-fsdp-wrap.json"
    called = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda *_args: called.append(True))
    for index, worker in enumerate(workers):
        path.write_text(json.dumps(workers[1 - index]._fsdp_wrap_contract()))
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(checkpoint))
        path.write_text(json.dumps(worker._fsdp_wrap_contract()))
        worker.load_checkpoint(str(checkpoint))
    assert len(called) == 2


def _complete_setter_case(device, world_size, rank, output, monkeypatch):
    original = contract._install_reduction_through_worker
    workers = []

    def install(wrapped, directory):
        choice = "checked" if directory.name == "worker-baseline" else "guarded_direct"
        worker = original(wrapped, directory, tensor_view_setter=choice)
        workers.append(worker)
        return worker

    monkeypatch.setattr(contract, "_install_reduction_through_worker", install)
    factory = partial(contract._PreparedPolicy, fsdp_wrap_strategy="flow_grouped_preserve_clip")
    template, state, report = contract._run_case(
        device,
        world_size,
        rank,
        baseline_factory=factory,
        grouped_factory=factory,
        output_root=output,
        reduction_strategy="logical_groups",
    )
    assert report["fsdp_owners"]["baseline"] == report["fsdp_owners"]["grouped"]
    assert len(report["steps"]) == 4
    report["setter_comparison"] = {"baseline": "checked", "candidate": "guarded_direct"}
    report["worker_contracts"] = [worker._fsdp_wrap_contract() for worker in workers]
    if device.type == "cpu":
        report["portable"] = contract._portable_roundtrip(template, state, output / "portable")
    else:
        assert report["native_manager_local_shard_optimizer_scheduler_rng_resume_exact"]
    (output / f"setter-rank-{rank}-{device.type}.json").write_text(json.dumps(report, indent=2) + "\n")


def test_same_flow_complete_four_updates_and_portable(cpu_group, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    output = Path(os.environ.get("ENACTIVE_SETTER_TEST_REPORT_DIR", tmp_path)) / "cpu"
    _complete_setter_case(torch.device("cpu"), 1, 0, output, monkeypatch)


fsdp_process_group = contract.fsdp_process_group


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit CUDA FSDP admission required",
)
def test_same_flow_cuda_four_updates_and_native_resume(fsdp_process_group, tmp_path, monkeypatch):
    world_size, rank, _local_rank, device = fsdp_process_group
    output = Path(os.environ.get("ENACTIVE_SETTER_TEST_REPORT_DIR", tmp_path)) / "cuda"
    _complete_setter_case(device, world_size, rank, output, monkeypatch)
