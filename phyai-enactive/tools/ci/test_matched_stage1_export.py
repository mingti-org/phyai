"""Matched native saves become exact portable Enactive feature checkpoints."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
pytest.importorskip("ray")
pytest.importorskip("torchdata")

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.core.common.dtype import materialize_model_parameter_precision
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy
from enactive.modeling.ops.arithmetic_spec import (
    GELU_ERF_TORCH,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
)
from tools.ci import pi05_maniskill_stage1 as stage1
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


@pytest.fixture
def saved_joint(tmp_path, monkeypatch):
    initialize = LayerwiseModel.__init__

    def initialize_with_buffers(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.generator.register_buffer("precise_quantile", torch.zeros(2))
        self.generator.register_buffer("precision_scale", torch.zeros(2))
        self.generator.register_buffer("ephemeral_cache", torch.zeros(2), persistent=False)

    monkeypatch.setattr(LayerwiseModel, "__init__", initialize_with_buffers)
    model = tiny_joint_model(mixed=True)
    model.config.apply_operators_override({"gelu": GELU_ERF_TORCH})
    model._configure_pi_model_numerics()
    model.generator.precise_quantile = torch.tensor([1.000000000123, -0.123456789123], dtype=torch.float64)
    model.generator.precision_scale = torch.tensor([1.00321, -0.1234567])
    source = tmp_path / "initial"
    model.save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"fixture tokenizer resource")
    normalization = {name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("state", "actions")}
    storage = build_parameter_storage_metadata(
        model.named_parameters(remove_duplicate=False),
        named_buffers=((name, value) for name, value in model.named_buffers() if name in model.state_dict()),
    )
    write_policy_export_contract(
        source,
        artifact_stage="initialization",
        action_horizon=3,
        runtime={"online_policy_contract": "manipulation", **storage},
        normalization_payload=normalization,
        policy_tokenizer_path=tokenizer,
    )
    # Exercise the actual matched loader's runtime dtype materialization.
    # A scratch model's .to(dtype) does not write torch.dtype into the config
    # and missed the original older-Transformers serialization failure.
    materialize_model_parameter_precision(
        model, storage["parameter_precision"], storage["parameter_precision_overrides"]
    )
    before = {name: value.clone() for name, value in model.state_dict().items()}
    state_spec = {name: (tuple(value.shape), value.dtype) for name, value in before.items()}
    parameters = tuple(name for name, _ in model.named_parameters(remove_duplicate=False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model(**joint_batch())["loss"].backward()
    optimizer.step()
    assert any(
        not torch.equal(value, before[name])
        for name, value in model.state_dict().items()
        if name.startswith("rlt_module.")
    )
    assert any(
        not torch.equal(value, before[name])
        for name, value in model.state_dict().items()
        if name.startswith("generator.")
    )
    native = tmp_path / "actor"
    (native / "model_state_dict").mkdir(parents=True)
    torch.save(
        {"model." + name: value for name, value in model.state_dict().items()},
        native / "model_state_dict/full_weights.pt",
    )
    torch.save(optimizer.state_dict(), native / "optimizer.pt")
    return model, dict(
        source=source,
        save_path=native,
        state_spec=state_spec,
        parameter_names=parameters,
        step=7,
        action_dim=2,
        num_inference_steps=5,
    )


def test_trained_joint_export_public_load_preserves_weights_precision_and_contract(saved_joint):
    model, arguments = saved_joint
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    config_before = deepcopy(model.config.to_dict())
    dtype_before = model.config.dtype
    nested_before = deepcopy((model.config.vlm_config, model.config.dit_config))
    source_bytes = {path.name: path.read_bytes() for path in arguments["source"].iterdir() if path.is_file()}
    optimizer_bytes = (arguments["save_path"] / "optimizer.pt").read_bytes()
    rng = torch.get_rng_state()
    receipt = stage1.export_stage1_policy(model, **arguments)
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.config.to_dict() == config_before
    assert model.config.dtype is dtype_before
    assert (model.config.vlm_config, model.config.dit_config) == nested_before
    assert source_bytes == {path.name: path.read_bytes() for path in arguments["source"].iterdir() if path.is_file()}
    assert (arguments["save_path"] / "optimizer.pt").read_bytes() == optimizer_bytes
    output = Path(receipt["policy"])
    manifest = finalize_policy_checkpoint(output, expected_global_step=7, purpose="load")
    assert manifest["runtime"]["artifact_stage"] == "converted_policy"
    assert manifest["runtime"]["valid_action_dim"] == 2
    assert manifest["runtime"]["num_inference_steps"] == 5
    exported_config = json.loads((Path(receipt["policy"]) / "config.json").read_text())
    assert exported_config["dit_config"]["generator_cfg"]["num_inference_timesteps"] == 5
    assert receipt["portable_exact_resume"] is False and receipt["task_learning_proven"] is False
    assert not (output / "optimizer.pt").exists()
    for filename in ("normalization.json", "policy_tokenizer.model"):
        assert (output / filename).read_bytes() == (arguments["source"] / filename).read_bytes()
    restored = load_enactive_model(str(output), torch_dtype="auto").eval()
    assert restored.generator.config.generator_cfg.num_inference_timesteps == 5
    assert restored.config.rlt == model.config.rlt
    assert restored.config.operator("gelu") == GELU_ERF_TORCH
    assert restored.state_dict().keys() == expected.keys()
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
        torch.testing.assert_close(model.state_dict()[name], expected[name], rtol=0, atol=0, msg=name)
    model.eval()
    batch = joint_batch()
    reference, actual = model(**batch), restored(**batch)
    for key in ("loss", "loss_action", "loss_representation"):
        torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0, msg=key)
    with pytest.raises(FileExistsError, match="already exists"):
        stage1.export_stage1_policy(model, **arguments)


def make_export_contract(root, source, *, horizon=3, action_dim=2):
    root.mkdir()
    for name in ("normalization.json", "vla_metadata.json", "policy_tokenizer.model"):
        (root / name).write_bytes((source / name).read_bytes())
    normalization = json.loads((root / "normalization.json").read_text())
    for entry in normalization.values():
        entry["normalization_arithmetic"] = "float32_input_float64_stats"
    (root / "normalization.json").write_text(json.dumps(normalization))
    payload = {
        "schema": "enactive.policy-export-contract.v1",
        "runtime": {
            "online_policy_contract": "manipulation",
            "trajectory_representation": "absolute_target",
            "valid_action_dim": action_dim,
            "action_horizon": horizon,
            "num_inference_steps": 5,
        },
        "config": {
            "use_absolute_trajectory": True,
            "normalization_arithmetic": "float64",
            "pixel_normalization_implementation": "fp32_divide",
            "image_batch_size": 16,
        },
        "files_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir()},
    }
    (root / "contract.json").write_text(json.dumps(payload))
    return root


def test_export_inference_contract_preserves_training_state_and_uses_only_selected_sidecars(saved_joint, tmp_path):
    model, arguments = saved_joint
    root = make_export_contract(tmp_path / "contract", arguments["source"])
    _, identity = stage1.load_policy_export_contract(root)
    before = deepcopy(model.config.to_dict())
    weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    native_before = (arguments["save_path"] / "model_state_dict/full_weights.pt").read_bytes()
    optimizer_before = (arguments["save_path"] / "optimizer.pt").read_bytes()
    rng = torch.get_rng_state()
    receipt = stage1.export_stage1_policy(
        model, **arguments, policy_contract_source=root, policy_contract_sha256=identity["sha256"]
    )
    assert model.config.to_dict() == before
    assert torch.equal(rng, torch.get_rng_state())
    assert (arguments["save_path"] / "model_state_dict/full_weights.pt").read_bytes() == native_before
    assert (arguments["save_path"] / "optimizer.pt").read_bytes() == optimizer_before
    output = Path(receipt["policy"])
    restored = load_enactive_model(str(output), torch_dtype="auto")
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)
    assert receipt["inference_contract_source"] == identity
    assert restored.config.use_absolute_trajectory is True
    assert restored.generator.config.generator_cfg.num_inference_timesteps == 5
    assert restored.config.operator("pixel_normalization") == PIXEL_NORM_FP32_DIVIDE_EAGER
    assert restored.config.visual_memory["image_batch_size"] == 16
    manifest = finalize_policy_checkpoint(output, expected_global_step=7, purpose="load")
    assert manifest["runtime"]["trajectory_representation"] == "absolute_target"
    for name in ("normalization.json", "vla_metadata.json", "policy_tokenizer.model"):
        assert (
            (output / name).read_bytes() == (root / name).read_bytes()
            if name.endswith(".model")
            else json.loads((output / name).read_text()) == json.loads((root / name).read_text())
        )


@pytest.mark.parametrize("damage", ["sidecar", "contract", "weights", "operator", "steps"])
def test_inference_contract_rejects_drift_weights_or_training_changes(saved_joint, tmp_path, damage):
    model, arguments = saved_joint
    root = make_export_contract(tmp_path / "contract", arguments["source"])
    _, identity = stage1.load_policy_export_contract(root)
    if damage == "sidecar":
        (root / "normalization.json").write_text("{}")
    elif damage == "contract":
        (root / "contract.json").write_text((root / "contract.json").read_text() + "\n")
    elif damage == "weights":
        (root / "model.safetensors").write_bytes(b"not allowed")
    else:
        payload = json.loads((root / "contract.json").read_text())
        if damage == "operator":
            payload["config"]["rms_norm_implementation"] = "shared_fp32"
        else:
            payload["runtime"]["num_inference_steps"] = 10
        (root / "contract.json").write_text(json.dumps(payload))
        identity["sha256"] = hashlib.sha256((root / "contract.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        stage1.export_stage1_policy(
            model, **arguments, policy_contract_source=root, policy_contract_sha256=identity["sha256"]
        )
    assert not (arguments["save_path"] / "policy").exists()


@pytest.mark.parametrize("damage", ["prefix", "missing", "shape", "dtype"])
def test_export_rejects_incomplete_or_changed_native_state_before_publication(saved_joint, damage):
    model, arguments = saved_joint
    path = arguments["save_path"] / "model_state_dict/full_weights.pt"
    state = torch.load(path, weights_only=True)
    name = next(iter(state))
    if damage == "prefix":
        state[name.removeprefix("model.")] = state.pop(name)
    elif damage == "missing":
        del state[name]
    elif damage == "shape":
        state[name] = state[name].flatten()[:1]
    else:
        state[name] = state[name].double()
    torch.save(state, path)
    with pytest.raises(ValueError, match="wrapper|keys|shape/dtype"):
        stage1.export_stage1_policy(model, **arguments)
    assert not (arguments["save_path"] / "policy").exists()
    assert not (arguments["save_path"] / "policy-export.json").exists()


@pytest.mark.parametrize("rank,failed", [(0, False), (0, True), (1, False), (1, True)])
def test_worker_keeps_native_save_and_propagates_export_status(tmp_path, monkeypatch, rank, failed):
    calls = []

    def native_save(self, path, step):
        calls.append(("native", rank, step))

    def export(model, **kwargs):
        assert calls == [("native", 0, 7)]
        calls.append(("export", 0, kwargs["step"]))
        if failed:
            raise ValueError("publication failure")

    def broadcast(error, src):
        calls.append(("broadcast", rank, src))
        if rank == 1 and failed:
            error[0] = "ValueError: publication failure"

    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "save_checkpoint", native_save)
    monkeypatch.setattr(stage1, "export_stage1_policy", export)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker._rank = rank
    worker.model = SimpleNamespace(module=torch.nn.Module())
    worker._export_model, worker._export_state_spec, worker._export_parameter_names = object(), {}, ()
    worker.cfg = SimpleNamespace(
        enactive_sft=OmegaConf.create({"checkpoint": str(tmp_path)}),
        actor=SimpleNamespace(model=SimpleNamespace(action_dim=2, num_steps=5)),
    )
    if failed:
        with pytest.raises(RuntimeError, match="publication failure"):
            worker.save_checkpoint(str(tmp_path), 7)
    else:
        worker.save_checkpoint(str(tmp_path), 7)
    assert calls[0] == ("native", rank, 7)
    assert calls[-1] == ("broadcast", rank, 0)
    assert sum(event[0] == "export" for event in calls) == (rank == 0)
    if rank == 0:
        assert json.loads((tmp_path / "enactive-fsdp-wrap.json").read_text()) == {
            "strategy": "precision_leaf",
            "checkpoint_format": "dcp",
        }


def _distributed_export_failure(rank, rendezvous, fail_sidecar):
    torch.distributed.init_process_group(
        "gloo", init_method=Path(rendezvous).as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        # The native method owns its own checkpoint collectives. Exercise the
        # newly added collective after that boundary with a real process group.
        def native_save(self, path, step):
            if rank == 0:
                Path(path).mkdir()
                if fail_sidecar:
                    (Path(path) / "enactive-fsdp-wrap.json").mkdir()
            torch.distributed.barrier()

        def failed_export(*args, **kwargs):
            raise OSError("fixture publication failure")

        stage1.FSDPVlaSftWorker.save_checkpoint = native_save
        stage1.export_stage1_policy = failed_export
        worker = object.__new__(stage1.EnactiveVlaSftWorker)
        worker._rank = rank
        worker.model = SimpleNamespace(module=torch.nn.Module())
        worker._export_model, worker._export_state_spec, worker._export_parameter_names = object(), {}, ()
        worker.cfg = SimpleNamespace(
            enactive_sft=OmegaConf.create({"checkpoint": rendezvous}),
            actor=SimpleNamespace(model=SimpleNamespace(action_dim=2, num_steps=5)),
        )
        try:
            worker.save_checkpoint(str(Path(rendezvous).parent / "actor"), 7)
        except RuntimeError as error:
            assert ("IsADirectoryError" if fail_sidecar else "fixture publication failure") in str(error)
        else:
            raise AssertionError("Every rank must observe publication failure")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("fail_sidecar", [False, True], ids=["policy-export", "wrap-sidecar"])
def test_export_failure_reaches_both_real_worker_processes(tmp_path, fail_sidecar):
    torch.multiprocessing.spawn(
        _distributed_export_failure, args=(str(tmp_path / "rendezvous"), fail_sidecar), nprocs=2, join=True
    )


def test_native_fsdp_wrapped_model_exports_exact_portable_state(saved_joint, tmp_path):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    model, arguments = saved_joint
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    runtime_config = deepcopy(model.config.__dict__)
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "fsdp-init").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=45)
    )
    try:
        policy = EnactiveSFTPolicy(model, action_dim=2)
        auto_wrap = get_fsdp_wrap_policy(policy, {}, is_lora=False, model_type="openpi_rlinf")
        wrapped = FSDP(
            policy,
            auto_wrap_policy=auto_wrap,
            device_id=torch.device("cpu"),
            sharding_strategy=ShardingStrategy.NO_SHARD,
            use_orig_params=False,
        )
        assert sum(isinstance(module, FSDP) for module in wrapped.modules()) > 1
        torch.save(wrapped.state_dict(), arguments["save_path"] / "model_state_dict/full_weights.pt")
        # Save the same original model object retained by the real worker. Its
        # child modules now contain native FSDP wrappers and flattened storage.
        receipt = stage1.export_stage1_policy(model, **arguments)
        assert model.config.__dict__ == runtime_config
        restored = load_enactive_model(receipt["policy"], torch_dtype="auto")
        for name, value in restored.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)
    finally:
        torch.distributed.destroy_process_group()
