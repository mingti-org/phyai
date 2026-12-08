"""Admission, actual worker boundaries and opt-in checkpoint compatibility."""

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp import ShardingStrategy

from tools.ci import fsdp_reference_reduction as install


class _Owner(torch.nn.Module):
    def __init__(self, process_group, parameter=None):
        super().__init__()
        self.process_group = process_group
        self.sharding_strategy = ShardingStrategy.NO_SHARD
        self._use_orig_params = False
        self.cpu_offload = SimpleNamespace(offload_params=False)
        self.mixed_precision = SimpleNamespace(param_dtype=None, reduce_dtype=None)
        self._comm_hook = None
        self._gradient_predivide_factor = 2
        self._gradient_postdivide_factor = 1
        self._handle = None
        if parameter is not None:
            self.register_parameter("weight", parameter)
            self._handle = SimpleNamespace(flat_param=parameter, uses_sharded_strategy=False)

    def register_comm_hook(self, state, hook):
        self.installed = (state, hook)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "shard",
        "orig",
        "offload",
        "param_cast",
        "reduce_cast",
        "group",
        "hook",
        "handle",
        "factor",
        "coverage",
        "scaler",
    ],
)
@pytest.mark.parametrize("version", [1, 2, 3])
def test_installer_checks_every_owner_before_registering(monkeypatch, invalid, version):
    from tools.ci import flat_reduce_contract

    monkeypatch.setattr(install, "FSDP", _Owner)
    monkeypatch.setattr(
        flat_reduce_contract.default_hooks,
        "DefaultState",
        lambda pg: SimpleNamespace(
            world_size=2, gradient_predivide_factor=2, gradient_postdivide_factor=1, process_group=pg
        ),
    )
    monkeypatch.setattr(flat_reduce_contract.dist, "get_process_group_ranks", lambda pg: [0, 1])
    root = _Owner(object())
    root.leaf = _Owner(root.process_group, torch.nn.Parameter(torch.ones(2)))
    leaf = root.leaf
    if invalid == "shard":
        leaf.sharding_strategy = ShardingStrategy.FULL_SHARD
    elif invalid == "orig":
        leaf._use_orig_params = True
    elif invalid == "offload":
        leaf.cpu_offload.offload_params = True
    elif invalid == "param_cast":
        leaf.mixed_precision.param_dtype = torch.bfloat16
    elif invalid == "reduce_cast":
        leaf.mixed_precision.reduce_dtype = torch.float32
    elif invalid == "group":
        leaf.process_group = object()
    elif invalid == "hook":
        leaf._comm_hook = lambda: None
    elif invalid == "handle":
        leaf._handle.uses_sharded_strategy = True
    elif invalid == "factor":
        leaf._gradient_postdivide_factor = 2
    elif invalid == "coverage":
        leaf._handle = None
    contract = {
        "version": version,
        "groups": [{"dtype": "torch.float32", "numel": 2, "pieces": [{"name": "leaf.weight", "shape": [2]}]}],
    }
    if version >= 2:
        contract["groups"][0]["communication"] = "local" if version == 2 else "mean"
    if version == 3:
        contract["groups"][0]["reduction_tree"] = [0, 1]
    arguments = dict(contract_sha256="a" * 64, grad_scaler=SimpleNamespace(is_enabled=lambda: invalid == "scaler"))
    if invalid is not None:
        with pytest.raises(ValueError):
            install.install_reference_layout_reduction(root, contract, **arguments)
        assert not hasattr(root, "installed")
    else:
        reducer, receipt = install.install_reference_layout_reduction(root, contract, **arguments)
        assert root.installed == (reducer, reducer.comm_hook)
        assert receipt["strategy"] == "reference_layout_deferred"
        assert receipt["world_size"] == 2 and receipt["predivide"] == 2
        assert receipt["layout_version"] == version
        assert receipt.get("communication") == ({1: None, 2: ["local"], 3: ["mean"]}[version])
        if version == 3:
            assert receipt["reduction_trees"] == [[0, 1]]
            assert receipt["process_group_ranks"] == [0, 1]


@pytest.mark.parametrize(("enabled", "version"), [(False, 1), (True, 1), (True, 2), (True, 3)])
def test_actual_worker_step_boundary_and_resume(tmp_path, monkeypatch, enabled, version):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    events = []
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.optimizer_steps = 7
    worker._world_size = 2
    settings = {}
    worker.model = SimpleNamespace(module=SimpleNamespace())
    if enabled:
        settings["reduction_layout_contract"] = "/unused/layout.json"
        worker._reference_reducer = SimpleNamespace(
            begin_update=lambda generation: events.append(("begin", generation)),
            reduce_=lambda generation: events.append(("reduce", generation)),
        )
        worker._matched_reduction_contract = {
            "strategy": "reference_layout_deferred",
            "layout_version": version,
            "contract_sha256": "a" * 64,
            "layout_sha256": "b" * 64,
            "world_size": 2,
            "predivide": 2,
            "postdivide": 1,
        }
        if version >= 2:
            worker._matched_reduction_contract["communication"] = ["mean", "local"]
            settings["checkpoint_format"] = "local_shard"
        if version == 3:
            worker._matched_reduction_contract.update(reduction_trees=[[0, 1], None], process_group_ranks=[0, 1])
    worker.cfg = OmegaConf.create({"enactive_sft": settings})

    def parent_train(self):
        events.append(("backward", self.optimizer_steps))
        return self.optimizer_step()

    def parent_step(self):
        events.append(("parent_optimizer", self.optimizer_steps))
        self.optimizer_steps += 1
        return "original result"

    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "run_training", parent_train)
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "optimizer_step", parent_step)
    assert worker.run_training() == "original result"
    assert events == ([("begin", 7)] if enabled else []) + [("backward", 7)] + ([("reduce", 7)] if enabled else []) + [
        ("parent_optimizer", 7)
    ]
    assert worker.optimizer_steps == 8
    contract = worker._fsdp_wrap_contract()
    assert ("gradient_reduction" in contract) == enabled
    loaded = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda self, path: loaded.append(path))
    sidecar = tmp_path / "enactive-fsdp-wrap.json"
    if enabled:
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(tmp_path))
        changes = [
            ("contract_sha256", "c" * 64),
            ("world_size", 8),
            ("predivide", 4),
            ("strategy", "logical_groups"),
            ("layout_version", 3 - version),
        ]
        if version >= 2:
            changes.append(("communication", ["mean", "mean"]))
        if version == 3:
            changes.extend([("reduction_trees", [[1, 0], None]), ("process_group_ranks", [1, 3])])
        for key, value in changes:
            changed = json.loads(json.dumps(contract))
            changed["gradient_reduction"][key] = value
            sidecar.write_text(json.dumps(changed))
            with pytest.raises(ValueError, match="same FSDP wrap contract"):
                worker.load_checkpoint(str(tmp_path))
        assert loaded == []
        sidecar.write_text(json.dumps(contract))
    # Missing sidecar remains valid for the unconfigured legacy worker.
    worker.load_checkpoint(str(tmp_path))
    assert loaded == [str(tmp_path)]


@pytest.mark.parametrize("mode", ["reference", "changed_file", "logical_conflict", "local", "local_dcp"])
def test_worker_initialization_binds_file_before_install(tmp_path, monkeypatch, mode):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    layout = tmp_path / "layout.json"
    payload = {
        "version": 2 if mode.startswith("local") else 1,
        "groups": [{"dtype": "torch.float32", "numel": 2, "pieces": [{"name": "weight", "shape": [2]}]}],
    }
    if payload["version"] == 2:
        payload["groups"][0]["communication"] = "local"
    layout.write_text(json.dumps(payload))
    digest = stage1.file_sha256(layout)
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {
            "actor": {},
            "enactive_sft": {
                "reduction_layout_contract": str(layout),
                "reduction_layout_contract_sha256": digest,
                "fsdp_reduction_strategy": "logical_groups" if mode == "logical_conflict" else "flat",
                "checkpoint_format": "local_shard" if mode == "local" else "dcp",
                "output": str(tmp_path),
                "compute": {},
            },
        }
    )
    worker._rank = 0
    worker._world_size = 2
    worker._strategy = SimpleNamespace()
    worker.model = SimpleNamespace(module=SimpleNamespace())
    worker.grad_scaler = object()
    calls = []
    reducer = object()
    receipt = {"strategy": "reference_layout_deferred", "contract_sha256": digest}
    if payload["version"] == 2:
        receipt["communication"] = ["local"]

    def install_probe(model, contract, **kwargs):
        assert model is worker.model and kwargs["grad_scaler"] is worker.grad_scaler
        assert kwargs["contract_sha256"] == digest and contract == payload
        calls.append("install")
        return reducer, receipt

    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "init_worker", lambda self: None)
    monkeypatch.setattr(stage1, "configure_compute", lambda cfg: {})
    monkeypatch.setattr(stage1, "observe_first_forward", lambda *args, **kwargs: None)
    monkeypatch.setattr(install, "install_reference_layout_reduction", install_probe)
    if mode == "changed_file":
        layout.write_text('{"version":2,"groups":[]}')
    if mode in {"reference", "local"}:
        worker.init_worker()
        assert calls == ["install"] and worker._reference_reducer is reducer
        actual = json.loads((tmp_path / "fsdp-wrap-rank-0.json").read_text())
        assert actual["gradient_reduction"] == receipt
    else:
        with pytest.raises(ValueError, match="changed after preparation|mutually exclusive|local_shard"):
            worker.init_worker()
        assert calls == []


def _prepare_fixture(tmp_path, monkeypatch):
    import rlinf
    import rlinf.config
    from omegaconf import OmegaConf
    from tools.ci import pi05_e2e, pi05_maniskill_stage1 as stage1

    config = tmp_path / "original.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "cluster": {"num_nodes": 1, "component_placement": {"actor,env,rollout": "all"}},
                "actor": {
                    "model": {
                        "model_type": "openpi_rlinf",
                        "precision": None,
                        "openpi": {
                            "config_name": "pi05_rlt_maniskill_joint",
                            "rlt_alpha": 1.0,
                            "rlt_image_only": False,
                            "rlt_use_mask": True,
                        },
                    },
                    "fsdp_config": {
                        "amp_autocast": {"enabled": False},
                        "strategy": "fsdp",
                        "sharding_strategy": "no_shard",
                        "use_orig_params": False,
                    },
                    "micro_batch_size": 1,
                    "global_batch_size": 256,
                },
                "runner": {"max_steps": 3, "save_interval": -1, "logger": {}},
            }
        ),
        config,
    )
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "native-initial.json").write_text(
        json.dumps({"passed": True, "config_sha256": stage1.file_sha256(config)})
    )
    monkeypatch.setattr(stage1.subprocess, "check_output", lambda cmd, **_: stage1.PIN if "rev-parse" in cmd else "")
    monkeypatch.setattr(stage1, "verify_pretrained_provenance", lambda *_: {"verified": True})
    monkeypatch.setattr(pi05_e2e, "checkpoint_digest", lambda *_: "fixture")
    monkeypatch.setattr(rlinf.config, "validate_cfg", lambda cfg: cfg)
    return Namespace(
        upstream_root=Path(rlinf.__file__).resolve().parents[1],
        config=config,
        checkpoint=tmp_path,
        reference_dir=reference,
        provenance=tmp_path / "provenance.json",
        provenance_sha256="fixture",
        output=tmp_path / "result",
        float32_matmul_precision="high",
        max_steps=3,
        micro_batch_size=1,
        global_batch_size=None,
        actor_seed=None,
        trace_path=None,
        fp32_patch_path=None,
        operators=None,
        fsdp_wrap_strategy="decoder_grouped_preserve_clip",
        no_save=True,
        dry_run=True,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "default",
        "reference",
        "local",
        "conflict",
        "invalid_layout",
        "ignored_local",
        "missing_communication",
        "local_dcp",
        "local_dcp_save",
    ],
)
def test_actual_prepare_opt_in_and_mutual_exclusion(tmp_path, monkeypatch, mode):
    pytest.importorskip("rlinf")
    from tools.ci import pi05_maniskill_stage1 as stage1

    args = _prepare_fixture(tmp_path, monkeypatch)
    if mode != "default":
        args.reduction_layout_contract = tmp_path / "layout.json"
        layout = {
            "version": 2 if mode in {"local", "local_dcp", "local_dcp_save", "missing_communication"} else 1,
            "groups": [{"dtype": "torch.float32", "numel": 2, "pieces": [{"name": "weight", "shape": [2]}]}],
        }
        if mode in {"local", "local_dcp", "local_dcp_save"}:
            layout["groups"][0]["communication"] = "local"
            if mode == "local":
                args.checkpoint_format = "local_shard"
            if mode == "local_dcp_save":
                args.no_save = False
        elif mode == "invalid_layout":
            layout["groups"] = []
        elif mode == "ignored_local":
            layout["groups"][0]["local"] = True
        args.reduction_layout_contract.write_text(json.dumps(layout))
    if mode == "conflict":
        args.fsdp_reduction_strategy = "logical_groups"
    if mode in {"conflict", "invalid_layout", "ignored_local", "missing_communication", "local_dcp", "local_dcp_save"}:
        with pytest.raises(ValueError, match="mutually exclusive|nonempty|Unknown|communication|local_shard"):
            stage1.prepare(args)
        assert not args.output.exists()
    else:
        cfg, receipt = stage1.prepare(args)
        assert ("reduction_layout_contract" in cfg.enactive_sft) == (mode in {"reference", "local"})
        assert ("reference_reduction_candidate" in receipt) == (mode in {"reference", "local"})
        if mode in {"reference", "local"}:
            assert cfg.enactive_sft.reduction_layout_contract_sha256 == stage1.file_sha256(
                args.reduction_layout_contract
            )
            assert not receipt["reference_reduction_candidate"]["full_model_validation_passed"]
            assert receipt["reference_reduction_candidate"].get("communication") == (
                ["local"] if mode == "local" else None
            )


@pytest.mark.parametrize("operation", ["contract", "save", "load"])
def test_local_communication_rejects_dcp_before_checkpoint_io(tmp_path, monkeypatch, operation):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {"enactive_sft": {"reduction_layout_contract": "/unused/layout.json", "checkpoint_format": "dcp"}}
    )
    worker.model = SimpleNamespace(module=SimpleNamespace())
    worker._matched_reduction_contract = {"layout_version": 2, "communication": ["mean", "local"]}
    calls = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "save_checkpoint", lambda *args: calls.append("save"))
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda *args: calls.append("load"))
    with pytest.raises(ValueError, match="local_shard"):
        if operation == "contract":
            worker._fsdp_wrap_contract()
        elif operation == "save":
            worker.save_checkpoint(str(tmp_path))
        else:
            worker.load_checkpoint(str(tmp_path))
    assert calls == [] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect", [None, "old_version", "local_tree", "missing_rank", "bool_leaf"])
def test_actual_prepare_tree_receipt_and_rejection(tmp_path, monkeypatch, defect):
    pytest.importorskip("rlinf")
    from tools.ci import pi05_maniskill_stage1 as stage1

    args = _prepare_fixture(tmp_path, monkeypatch)
    args.reduction_layout_contract = tmp_path / "tree.json"
    group = {
        "dtype": "torch.float32",
        "numel": 2,
        "communication": "mean",
        "pieces": [{"name": "weight", "shape": [2]}],
        "reduction_tree": [0, [1, [2, 3]]],
    }
    payload = {"version": 3, "groups": [group]}
    if defect == "old_version":
        payload["version"] = 2
    elif defect == "local_tree":
        group["communication"] = "local"
        args.checkpoint_format = "local_shard"
    elif defect == "missing_rank":
        group["reduction_tree"] = [0, [2, 3]]
    elif defect == "bool_leaf":
        group["reduction_tree"] = [False, [1, [2, 3]]]
    args.reduction_layout_contract.write_text(json.dumps(payload))
    if defect is not None:
        with pytest.raises(ValueError):
            stage1.prepare(args)
        assert not args.output.exists()
    else:
        cfg, receipt = stage1.prepare(args)
        reduction = receipt["reference_reduction_candidate"]
        assert reduction["layout_version"] == 3
        assert reduction["communication"] == ["mean"]
        assert reduction["reduction_trees"] == [[0, [1, [2, 3]]]]
        assert reduction["contract_sha256"] == stage1.file_sha256(args.reduction_layout_contract)
        assert cfg.enactive_sft.reduction_layout_contract_sha256 == reduction["contract_sha256"]
        assert reduction["full_model_validation_passed"] is False
