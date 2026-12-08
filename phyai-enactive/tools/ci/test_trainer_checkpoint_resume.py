"""Component and policy training share exact ordinary-Trainer resume hooks."""

import gc
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from transformers import PreTrainedModel, Trainer, TrainingArguments

from enactive.core.checkpoint.training_model_state import TRAINING_MODEL_STATE_FILENAME
from enactive.modeling.models.conditioned.component_schema import (
    build_conditioned_generator_component_manifest,
)
from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
from enactive.modeling.models.conditioned.training_checkpoint import append_conditioned_generator_checkpoint_callbacks
from enactive.training.sft.args import EnactiveTrainingArguments
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.runtime_config import TrainerRuntimeConfig


class TinyComponent(PreTrainedModel):
    config_class = ConditionedGeneratorConfig

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor([0.1, -0.2]))
        self.frozen = torch.nn.Parameter(torch.tensor([0.3]), requires_grad=False)
        self.register_buffer("running", torch.tensor([0.01234567]))
        self.register_buffer("counter", torch.tensor(3, dtype=torch.int64))

    def forward(self, labels=None):
        return {"loss": (self.weight - 0.12345 + self.frozen[0] + self.running[0]).square().sum()}


def _trainer(path, parameter_precision="bf16", *, save_only_model=False, export_precision=None, optimizer_precision="fp32"):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[parameter_precision]
    model = TinyComponent(ConditionedGeneratorConfig(
        trajectory_representation="step_delta", action_horizon=4,
        generator_cfg={"action_horizon": 4}, dtype=dtype,
    )).to(dtype)
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(path), use_cpu=True, report_to=[], learning_rate=0.00321,
            save_only_model=save_only_model,
        ),
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision="fp32" if optimizer_precision == "fp32" else parameter_precision,
            parameter_precision=parameter_precision, optimizer_precision=optimizer_precision,
            export_precision=export_precision,
        ),
    )
    append_conditioned_generator_checkpoint_callbacks(
        trainer, build_conditioned_generator_component_manifest(
            trajectory_representation="step_delta", action_horizon=4,
        ),
    )
    trainer.create_optimizer_and_scheduler(num_training_steps=3)
    return trainer


def _step(trainer):
    trainer.optimizer.zero_grad()
    trainer.model()["loss"].backward()
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    trainer.state.global_step += 1


@pytest.mark.parametrize("parameter_precision", ["bf16", "fp16", "fp32"])
def test_component_checkpoint_restores_exact_weights_and_next_adam_update(tmp_path, parameter_precision):
    original = _trainer(tmp_path / "original", parameter_precision)
    _step(original)
    expected_dtype = original.model.config.dtype
    original._save_checkpoint(original.model, trial=None)
    original.callback_handler.on_save(original.args, original.state, original.control)
    checkpoint = tmp_path / "original/checkpoint-1"
    assert (checkpoint / "component_manifest.json").is_file()
    assert not (checkpoint / "checkpoint_manifest.json").exists()
    assert (checkpoint / TRAINING_MODEL_STATE_FILENAME).exists() == (parameter_precision != "fp32")
    portable = load_file(str(checkpoint / "model.safetensors"))
    assert all(portable[name].dtype == expected_dtype for name, _ in original.model.named_parameters())
    for name, value in original.model.named_buffers():
        torch.testing.assert_close(portable[name], value, rtol=0, atol=0)
    assert json.loads((checkpoint / "config.json").read_text())["dtype"] == str(expected_dtype).removeprefix("torch.")
    assert original.model.config.dtype == expected_dtype
    if parameter_precision != "fp32":
        assert not torch.equal(portable["weight"].float(), original.model.weight)

    resumed = _trainer(tmp_path / "resumed", parameter_precision)
    resumed._load_from_checkpoint(checkpoint)
    resumed._load_optimizer_and_scheduler(checkpoint)
    torch.testing.assert_close(resumed.model.weight, original.model.weight, rtol=0, atol=0)
    _step(original)
    _step(resumed)
    for left, right in zip(original.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(original.optimizer.state.values(), resumed.optimizer.state.values()):
        for name in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
    original.save_model(tmp_path / "portable")
    assert not (tmp_path / "portable" / TRAINING_MODEL_STATE_FILENAME).exists()


def test_ddp_cpu_resume_loads_the_optimizer_with_an_indexed_accelerate_device(tmp_path, monkeypatch):
    original = _trainer(tmp_path / "original", "fp32")
    _step(original)
    torch.save(original.optimizer.state_dict(), tmp_path / "optimizer.pt")
    torch.save(original.lr_scheduler.state_dict(), tmp_path / "scheduler.pt")

    resumed = _trainer(tmp_path / "resumed", "fp32")
    resumed.model.load_state_dict(original.model.state_dict())
    resumed.args = EnactiveTrainingArguments(output_dir=str(tmp_path / "resumed"), use_cpu=True, report_to=[])
    monkeypatch.setattr(EnactiveTrainingArguments, "_setup_devices", property(lambda _: torch.device("cpu:0")))
    monkeypatch.setattr(EnactiveTrainingArguments, "world_size", property(lambda _: 2))

    resumed._load_optimizer_and_scheduler(tmp_path)
    assert resumed.lr_scheduler.state_dict() == original.lr_scheduler.state_dict()
    _step(original)
    _step(resumed)
    torch.testing.assert_close(resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0,
    )


@pytest.mark.parametrize("parameter_precision", ["fp32", "bf16"])
def test_fsdp_dcp_restores_fresh_adam_moments_and_exact_next_update(
    tmp_path, monkeypatch, parameter_precision,
):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    original = _trainer(tmp_path / "original", parameter_precision)
    _step(original)
    _step(original)
    assert any(state["exp_avg"].count_nonzero() for state in original.optimizer.state.values())
    checkpoint = tmp_path / "checkpoint-2"
    dcp.save(
        {"optimizer": get_optimizer_state_dict(
            original.model, original.optimizer,
            options=StateDictOptions(full_state_dict=False, cpu_offload=True),
        )},
        checkpoint_id=checkpoint / "optimizer_0",
    )
    torch.save(original.lr_scheduler.state_dict(), checkpoint / "scheduler.pt")

    resumed = _trainer(tmp_path / "resumed", parameter_precision)
    resumed.model.load_state_dict(original.model.state_dict())
    assert not resumed.optimizer.state
    # The CUDA suite covers actual FSDP shards. Here only backend dispatch is
    # patched: real DCP restores a newly constructed Adam with no state template.
    monkeypatch.setattr(resumed, "_is_fsdp_runtime", lambda: True)
    resumed._load_optimizer_and_scheduler(checkpoint)
    torch.testing.assert_close(
        resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0,
    )
    assert resumed.lr_scheduler.state_dict() == original.lr_scheduler.state_dict()
    assert all(state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
               for state in resumed.optimizer.state.values())

    _step(original)
    _step(resumed)
    torch.testing.assert_close(resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0,
    )


class _SparseAdamModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.active = torch.nn.Linear(4, 4, bias=False)
        self.inactive = torch.nn.Linear(4, 4, bias=False)

    def forward(self, inputs, *, use_inactive):
        output = self.active(inputs)
        if use_inactive:
            output = output + self.inactive(inputs)
        return output.square().mean()


def _sparse_sharded_optimizer_resume(rank, checkpoint):
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy, StateDictType

    def build():
        options = {
            "device_id": torch.device("cpu"),
            "sharding_strategy": ShardingStrategy.SHARD_GRAD_OP,
            "use_orig_params": True,
        }
        component = _SparseAdamModel()
        component.active = FSDP(component.active, **options)
        component.inactive = FSDP(component.inactive, **options)
        model = FSDP(component, **options)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
        return model, optimizer, scheduler

    def step(model, optimizer, scheduler, *, use_inactive):
        optimizer.zero_grad()
        model(torch.arange(8, dtype=torch.float32).view(2, 4), use_inactive=use_inactive).backward()
        optimizer.step()
        scheduler.step()

    torch.manual_seed(17)
    original, optimizer, scheduler = build()
    step(original, optimizer, scheduler, use_inactive=False)
    with FSDP.state_dict_type(original, StateDictType.SHARDED_STATE_DICT):
        saved_optimizer = FSDP.optim_state_dict(original, optimizer)
        assert "exp_avg" in saved_optimizer["state"]["active.weight"]
        assert not saved_optimizer["state"].get("inactive.weight")
        dcp.save({"optimizer": saved_optimizer}, checkpoint_id=checkpoint / "optimizer_0")
        saved_model = original.state_dict()
    if rank == 0:
        torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
    dist.barrier()

    resumed, fresh_optimizer, fresh_scheduler = build()
    with FSDP.state_dict_type(resumed, StateDictType.SHARDED_STATE_DICT):
        resumed.load_state_dict(saved_model)
    trainer = object.__new__(VLACoTrainer)
    trainer.is_fsdp_enabled = True
    trainer.accelerator = SimpleNamespace(distributed_type="FSDP")
    trainer.model = resumed
    trainer.optimizer = fresh_optimizer
    trainer.lr_scheduler = fresh_scheduler
    assert not fresh_optimizer.state

    trainer._load_optimizer_and_scheduler(checkpoint)
    torch.testing.assert_close(fresh_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
    assert fresh_scheduler.state_dict() == scheduler.state_dict()

    step(original, optimizer, scheduler, use_inactive=True)
    step(resumed, fresh_optimizer, fresh_scheduler, use_inactive=True)
    for actual, expected in zip(resumed.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(fresh_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)

    del saved_optimizer["state"]["active.weight"]["exp_avg_sq"]
    incomplete = checkpoint.with_name("incomplete")
    dcp.save({"optimizer": saved_optimizer}, checkpoint_id=incomplete / "optimizer_0")
    with pytest.raises(dcp.CheckpointException, match=r"optimizer\.state\.active\.weight\.exp_avg_sq"):
        trainer._load_optimizer_and_scheduler(incomplete)


def _sparse_sharded_optimizer_worker(rank, root):
    import torch.distributed as dist

    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _sparse_sharded_optimizer_resume(rank, root / "checkpoint-1")
    finally:
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires CPU distributed support")
def test_fsdp_resume_preserves_unmaterialized_adam_state(tmp_path):
    torch.multiprocessing.spawn(_sparse_sharded_optimizer_worker, args=(str(tmp_path),), nprocs=2)


def test_component_rejects_missing_training_state_before_loading_portable_weights(tmp_path):
    trainer = _trainer(tmp_path)
    _step(trainer)
    trainer._save_checkpoint(trainer.model, trial=None)
    trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)
    checkpoint = tmp_path / "checkpoint-1"
    (checkpoint / TRAINING_MODEL_STATE_FILENAME).unlink()
    with torch.no_grad():
        trainer.model.weight.add_(1)
    before = trainer.model.weight.clone()
    with pytest.raises(ValueError, match="Exact training resume requires"):
        trainer._load_from_checkpoint(checkpoint)
    torch.testing.assert_close(trainer.model.weight, before, rtol=0, atol=0)


def test_component_rejects_resume_precision_change_before_loading_weights(tmp_path):
    original = _trainer(tmp_path / "original")
    _step(original)
    original._save_checkpoint(original.model, trial=None)
    original.callback_handler.on_save(original.args, original.state, original.control)
    resumed = _trainer(tmp_path / "resumed", "fp32")
    before = resumed.model.weight.clone()
    with pytest.raises(ValueError, match="parameter precision mismatch"):
        resumed._load_from_checkpoint(tmp_path / "original/checkpoint-1")
    torch.testing.assert_close(resumed.model.weight, before, rtol=0, atol=0)


@pytest.mark.parametrize("latest", [False, True])
@pytest.mark.parametrize("change,match", [
    ("missing_manifest", "exactly one policy or component manifest"),
    ("missing_axes", "missing precision fields"),
    ("training_compute_precision", "compute precision mismatch"),
    ("training_parameter_precision", "parameter precision mismatch"),
    ("optimizer_precision", "FP32 compute requires FP32 optimizer parameters"),
])
def test_deepspeed_rejects_resume_contract_before_hf_can_mutate_model(
    tmp_path, monkeypatch, latest, change, match,
):
    trainer = _trainer(tmp_path)
    _step(trainer)
    trainer._save_checkpoint(trainer.model, trial=None)
    trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)
    checkpoint = tmp_path / "checkpoint-1"
    manifest = checkpoint / "component_manifest.json"
    if change == "missing_manifest":
        manifest.unlink()
    else:
        payload = json.loads(manifest.read_text())
        if change == "missing_axes":
            payload["runtime"].pop("optimizer_precision")
        else:
            payload["runtime"][change] = "fp32" if change == "training_parameter_precision" else "bf16"
        manifest.write_text(json.dumps(payload))
    before = trainer.model.weight.detach().clone()
    entered = []

    def upstream_train(self, **kwargs):
        entered.append(kwargs)
        with torch.no_grad():
            self.model.weight.add_(1)

    monkeypatch.setattr(trainer, "_is_deepspeed_runtime", lambda: True)
    monkeypatch.setattr(Trainer, "train", upstream_train)
    with pytest.raises(ValueError, match=match):
        trainer.train(resume_from_checkpoint=True if latest else checkpoint)
    assert not entered
    torch.testing.assert_close(trainer.model.weight, before, rtol=0, atol=0)


def test_deepspeed_latest_resume_requires_a_checkpoint_before_entering_hf(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    entered = []
    monkeypatch.setattr(trainer, "_is_deepspeed_runtime", lambda: True)
    monkeypatch.setattr(Trainer, "train", lambda self, **kwargs: entered.append(kwargs))
    with pytest.raises(ValueError, match="No valid checkpoint found"):
        trainer.train(resume_from_checkpoint=True)
    assert not entered


def test_weights_only_periodic_save_does_not_publish_training_state(tmp_path):
    trainer = _trainer(tmp_path, save_only_model=True)
    _step(trainer)
    trainer._save_checkpoint(trainer.model, trial=None)
    assert not (tmp_path / "checkpoint-1" / TRAINING_MODEL_STATE_FILENAME).exists()


@pytest.mark.parametrize("backend", ["fsdp", "deepspeed"])
def test_gathered_full_state_exports_parameter_dtype_without_mutating_resume_state(
    tmp_path, monkeypatch, backend,
):
    trainer = _trainer(tmp_path / "run")
    _step(trainer)
    gathered = trainer.model.state_dict()
    original = {name: value.clone() for name, value in gathered.items()}
    if backend == "fsdp":
        trainer.is_fsdp_enabled = True
        monkeypatch.setattr(
            trainer.accelerator.state, "fsdp_plugin",
            SimpleNamespace(state_dict_type="FULL_STATE_DICT"), raising=False,
        )
    else:
        trainer.is_deepspeed_enabled = True
        trainer.deepspeed = trainer.model
    monkeypatch.setattr(trainer.accelerator, "get_state_dict", lambda model: gathered)
    checkpoint = tmp_path / "portable"
    native = checkpoint / "optimizer_0" / "state.bin"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native optimizer resume state")

    # Exercise Trainer.save_model's real backend dispatch and the shared _save hook.
    trainer.save_model(checkpoint)

    portable = load_file(str(checkpoint / "model.safetensors"))
    assert all(portable[name].dtype == torch.bfloat16 for name, _ in trainer.model.named_parameters())
    assert json.loads((checkpoint / "config.json").read_text())["dtype"] == "bfloat16"
    assert not (checkpoint / TRAINING_MODEL_STATE_FILENAME).exists()
    assert native.read_bytes() == b"native optimizer resume state"
    for name, value in gathered.items():
        assert value.dtype == original[name].dtype
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_deepspeed_empty_portable_placeholder_reaches_native_writer(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path / "run")
    trainer.is_deepspeed_enabled = True
    trainer.deepspeed = trainer.model
    saved = []
    trainer.model_wrapped = SimpleNamespace(save_checkpoint=lambda path: saved.append(path))

    def no_gather(model):
        raise ValueError("ZeRO full-weight gathering disabled")

    monkeypatch.setattr(trainer.accelerator, "get_state_dict", no_gather)
    checkpoint = tmp_path / "native"
    trainer.save_model(checkpoint)
    assert saved == [checkpoint]
    assert not (checkpoint / "model.safetensors").exists()
    assert not (checkpoint / TRAINING_MODEL_STATE_FILENAME).exists()
    assert json.loads((checkpoint / "config.json").read_text())["dtype"] == "bfloat16"


def test_component_uses_shared_training_loop_with_accumulation(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.train_dataset = [{"labels": torch.tensor([0.0])} for _ in range(5)]
    trainer.args.max_steps = 3
    trainer.args.per_device_train_batch_size = 1
    trainer.args.gradient_accumulation_steps = 2
    trainer.args.save_strategy = "no"
    trainer.args.logging_strategy = "no"
    trainer.args.disable_tqdm = True
    before = trainer.model.weight.detach().clone()
    frozen = trainer.model.frozen.detach().clone()

    result = trainer.train()

    assert result.global_step == 3
    assert torch.isfinite(torch.tensor(result.training_loss))
    assert not torch.equal(trainer.model.weight, before)
    assert trainer.model.weight.dtype == torch.float32
    torch.testing.assert_close(trainer.model.frozen, frozen, rtol=0, atol=0)


def test_failed_component_overwrite_revokes_commit_and_resets_save_scope(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    _step(trainer)
    trainer._save_checkpoint(trainer.model, trial=None)
    trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)
    manifest = tmp_path / "checkpoint-1/component_manifest.json"
    assert manifest.is_file()

    def fail_save(self, model, trial):
        raise OSError("interrupted checkpoint write")

    monkeypatch.setattr(Trainer, "_save_checkpoint", fail_save)
    with pytest.raises(OSError, match="interrupted checkpoint write"):
        trainer._save_checkpoint(trainer.model, trial=None)

    assert not manifest.exists()
    assert not trainer._saving_resume_checkpoint


@pytest.mark.parametrize("parameter,optimizer,export,resumed_export", [
    ("fp32", "fp32", "bf16", "fp32"),
    ("fp32", "fp32", "fp32", "fp16"),
    ("bf16", "fp32", "fp16", "bf16"),
    ("bf16", "bf16", "fp16", "fp32"),
    ("fp16", "fp16", "bf16", "fp32"),
])
def test_export_changes_preserve_complete_model_and_exact_next_update(
    tmp_path, parameter, optimizer, export, resumed_export,
):
    original = _trainer(tmp_path / "original", parameter, optimizer_precision=optimizer, export_precision=export)
    with torch.no_grad():
        # Frozen parameters and persistent buffers are also exact resume state.
        original.model.frozen.add_(0.000137)
        original.model.running.add_(0.000017)
        original.model.counter.add_(9)
    _step(original)
    expected = {name: value.clone() for name, value in original.model.state_dict().items()}
    original._save_checkpoint(original.model, trial=None)
    original.callback_handler.on_save(original.args, original.state, original.control)
    checkpoint = tmp_path / "original/checkpoint-1"
    manifest = json.loads((checkpoint / "component_manifest.json").read_text())["runtime"]
    assert manifest["parameter_precision"] == export
    assert manifest["parameter_precision_overrides"] == {}
    assert manifest["training_parameter_precision"] == parameter
    assert manifest["optimizer_precision"] == optimizer
    assert (checkpoint / TRAINING_MODEL_STATE_FILENAME).exists() == (export != optimizer)
    portable = load_file(str(checkpoint / "model.safetensors"))
    exported_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[export]
    assert all(portable[name].dtype == exported_dtype for name, _ in original.model.named_parameters())
    assert json.loads((checkpoint / "config.json").read_text())["dtype"] == str(exported_dtype).removeprefix("torch.")
    torch.testing.assert_close(original.model.state_dict(), expected, rtol=0, atol=0)

    resumed = _trainer(tmp_path / "resumed", parameter, optimizer_precision=optimizer, export_precision=resumed_export)
    resumed._load_from_checkpoint(checkpoint)
    resumed._load_optimizer_and_scheduler(checkpoint)
    torch.testing.assert_close(resumed.model.state_dict(), expected, rtol=0, atol=0)
    _step(original)
    _step(resumed)
    torch.testing.assert_close(resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("buffer_precision", ["bf16", "fp16"])
def test_fp32_export_promotes_only_low_float_buffers_and_requires_exact_training_state(tmp_path, buffer_precision):
    original = _trainer(tmp_path / "original", "fp32", export_precision="fp32")
    low_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[buffer_precision]
    original.model.running = original.model.running.to(low_dtype)
    original.model.register_buffer("precise", torch.tensor([0.123456789], dtype=torch.float64))
    _step(original)
    expected = {name: value.clone() for name, value in original.model.state_dict().items()}
    original._save_checkpoint(original.model, trial=None)
    original.callback_handler.on_save(original.args, original.state, original.control)
    checkpoint = tmp_path / "original/checkpoint-1"
    portable = load_file(str(checkpoint / "model.safetensors"))
    assert portable["running"].dtype == torch.float32
    assert portable["precise"].dtype == torch.float64
    assert portable["counter"].dtype == torch.int64
    assert original.model.running.dtype == low_dtype
    runtime = json.loads((checkpoint / "component_manifest.json").read_text())["runtime"]
    assert runtime["training_model_state_required"] is True
    assert (checkpoint / TRAINING_MODEL_STATE_FILENAME).is_file()

    resumed = _trainer(tmp_path / "resumed", "fp32", export_precision="bf16")
    resumed.model.running = resumed.model.running.to(low_dtype)
    resumed.model.register_buffer("precise", torch.zeros(1, dtype=torch.float64))
    resumed._load_from_checkpoint(checkpoint)
    resumed._load_optimizer_and_scheduler(checkpoint)
    torch.testing.assert_close(resumed.model.state_dict(), expected, rtol=0, atol=0)
    _step(original)
    _step(resumed)
    torch.testing.assert_close(resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0)
    (checkpoint / TRAINING_MODEL_STATE_FILENAME).unlink()
    with pytest.raises(ValueError, match="Exact training resume requires"):
        resumed._load_from_checkpoint(checkpoint)


@pytest.mark.parametrize("backend", ["fsdp", "deepspeed"])
@pytest.mark.parametrize("snapshot_present", [False, True])
def test_native_resume_rejects_ordinary_snapshot_requirement_before_hf_restore(
    tmp_path, monkeypatch, backend, snapshot_present,
):
    original = _trainer(tmp_path / "original")
    _step(original)
    original._save_checkpoint(original.model, trial=None)
    original.callback_handler.on_save(original.args, original.state, original.control)
    checkpoint = tmp_path / "original/checkpoint-1"
    if not snapshot_present:
        (checkpoint / TRAINING_MODEL_STATE_FILENAME).unlink()
    resumed = _trainer(tmp_path / "resumed")
    before = {name: value.clone() for name, value in resumed.model.state_dict().items()}
    entered = []
    monkeypatch.setattr(resumed, f"_is_{backend}_runtime", lambda: True)
    monkeypatch.setattr(Trainer, "_load_from_checkpoint", lambda self, *args, **kwargs: entered.append(True))
    with pytest.raises(ValueError, match="Ordinary training model state cannot be mixed"):
        resumed._load_from_checkpoint(checkpoint)
    assert not entered
    torch.testing.assert_close(resumed.model.state_dict(), before, rtol=0, atol=0)
