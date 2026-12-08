"""Opt-in actual CUDA Trainer save/resume contracts, isolated by process."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest


# backend, compute, live parameters, component overrides, ranks
SCENARIOS = {
    "fp32": ("plain", "fp32", "fp32", {}, 1),
    "bf16_amp": ("plain", "bf16", "fp32", {}, 1),
    "bf16_master": ("plain", "bf16", "bf16", {}, 1),
    "component_override": ("plain", "bf16", "fp32", {"generator": "bf16"}, 1),
    "ddp": ("ddp", "bf16", "bf16", {}, 2),
    **{
        f"{backend}_{compute}_{parameters}": (backend, compute, parameters, {}, 2)
        for backend in ("zero2", "fsdp1", "fsdp2")
        for compute, parameters in (
            ("fp32", "fp32"),
            ("bf16", "fp32"),
            ("bf16", "bf16"),
            ("fp16", "fp32"),
            ("fp16", "fp16"),
        )
    },
    "zero3_overflow": ("zero3", "fp16", "fp32", {}, 2),
    **{
        f"{backend}_bf16_reduce_bf16": (backend, "bf16", "bf16", {}, 2)
        for backend in ("zero2", "fsdp1", "fsdp2")
    },
    **{
        f"{backend}_bf16_optimizer": (backend, "bf16", "bf16", {}, 2)
        for backend in ("zero2", "zero3", "fsdp1", "fsdp2")
    },
    **{
        f"{backend}_bf16_export": (backend, "bf16", "fp32", {}, 1 if backend == "plain" else 2)
        for backend in ("plain", "zero2", "fsdp1", "fsdp2")
    },
}


def _precision_axes(scenario: str) -> tuple[str, str | None, str | None]:
    optimizer = "bf16" if scenario.endswith("_bf16_optimizer") else "fp32"
    reduction = "bf16" if scenario.endswith("_reduce_bf16") else "fp32" if optimizer == "bf16" else None
    export = "bf16" if scenario.endswith("_bf16_export") else None
    return optimizer, reduction, export


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_cuda_precision_train_resume(tmp_path: Path, scenario: str) -> None:
    if os.environ.get("ENACTIVE_RUN_PRECISION_GPU") != "1":
        pytest.skip("Set ENACTIVE_RUN_PRECISION_GPU=1 to run real CUDA Trainer contracts")
    import torch

    backend, _, _, _, ranks = SCENARIOS[scenario]
    if torch.cuda.device_count() < ranks:
        pytest.fail(f"{scenario} requires {ranks} visible CUDA devices")
    if backend.startswith("zero") and importlib.util.find_spec("deepspeed") is None:
        pytest.fail("DeepSpeed is required by the enabled GPU precision suite")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ACCELERATE_", "FSDP_"))
           and key not in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONFAULTHANDLER="1",
               WANDB_DISABLED="true", TRITON_CACHE_DIR=str(tmp_path / "triton"))
    selected = env.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(torch.cuda.device_count()))))
    env["CUDA_VISIBLE_DEVICES"] = ",".join(selected.split(",")[:ranks])
    if backend.startswith("fsdp"):
        env["FSDP_VERSION"] = backend[-1]
        env["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
    command = [sys.executable]
    if ranks > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={ranks}"]
    command += [str(Path(__file__).resolve()), str(tmp_path), scenario]
    _, _, export = _precision_axes(scenario)
    phases = ("original", "resumed", "export_control") if export else ("original", "resumed")
    for phase in phases:
        log = tmp_path / f"{phase}.log"
        with log.open("w") as stream:
            process = subprocess.Popen(
                command + [phase], env=env, stdout=stream, stderr=subprocess.STDOUT,
                cwd=Path(__file__).resolve().parents[2], start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                pytest.fail(f"{scenario}/{phase} timed out:\n{log.read_text()[-24000:]}")
        assert returncode == 0, log.read_text()[-24000:]
    for rank in range(ranks):
        report = json.loads((tmp_path / f"verified-rank-{rank}.json").read_text())
        assert report["next_steps_exact"] == [3, 4]
        if export:
            for label in ("resume-boundary", "step-3", "step-4"):
                actual = torch.load(tmp_path / f"{label}-rank-{rank}.pt", weights_only=False)
                control = torch.load(tmp_path / "export_control" / f"{label}-rank-{rank}.pt", weights_only=False)
                assert actual.pop("scaler") == control.pop("scaler")
                torch.testing.assert_close(actual, control, rtol=0, atol=0)


def _worker(root: Path, scenario: str, phase: str) -> None:
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    from transformers import PreTrainedModel, TrainerCallback, TrainingArguments
    from safetensors.torch import load_file

    from enactive.core.checkpoint.training_model_state import TRAINING_MODEL_STATE_FILENAME
    from enactive.modeling.models.conditioned.component_schema import build_conditioned_generator_component_manifest
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
    from enactive.modeling.models.conditioned.training_checkpoint import append_conditioned_generator_checkpoint_callbacks
    from enactive.core.common.dtype import materialize_model_parameter_precision
    from enactive.training.sft.precision import configure_training_precision
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer

    backend, compute, parameters, overrides, world_size = SCENARIOS[scenario]
    optimizer_precision, requested_reduction, export_precision = _precision_axes(scenario)
    reduction_precision = requested_reduction or optimizer_precision
    if phase == "export_control":
        root = root / "export_control"
        root.mkdir(parents=True, exist_ok=True)
        export_precision = None
        phase = "original"
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.set_num_threads(1)
    torch.manual_seed(273)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    check_analytic_gradient = backend in {"zero2", "fsdp1", "fsdp2"} and compute == parameters == "fp32"
    reductions = []
    reference_all_reduce = dist.all_reduce
    if backend.startswith("fsdp") or backend == "zero3":
        reduce_scatter = dist.reduce_scatter_tensor

        def observe_reduce_scatter(output, input, *args, **kwargs):
            reductions.append(str(input.dtype))
            assert input.dtype == dtype[reduction_precision], (input.dtype, reduction_precision)
            return reduce_scatter(output, input, *args, **kwargs)

        dist.reduce_scatter_tensor = observe_reduce_scatter
    elif backend == "zero2":
        def observe_reduction(original):
            def observed(tensor, *args, **kwargs):
                # Scalar norm/overflow and initialization collectives do not
                # carry the training gradient payload whose dtype we assert.
                if tensor.is_floating_point() and tensor.numel() > 1 and model.observed:
                    reductions.append(str(tensor.dtype))
                    assert tensor.dtype == dtype[reduction_precision], (tensor.dtype, reduction_precision)
                return original(tensor, *args, **kwargs)
            return observed

        dist.all_reduce = observe_reduction(dist.all_reduce)
        dist.reduce = observe_reduction(dist.reduce)

    def cpu(value):
        if isinstance(value, torch.Tensor):
            if hasattr(value, "to_local"):
                value = value.to_local()
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cpu(item) for item in value]
        return value

    class TinyModel(PreTrainedModel):
        config_class = ConditionedGeneratorConfig

        def __init__(self):
            if backend == "ddp":
                from enactive.modeling.models.tiny.config import EnactiveTinyConfig

                config = EnactiveTinyConfig(action_dim=2, action_horizon=4, dtype=dtype[parameters])
            else:
                config = ConditionedGeneratorConfig(
                    trajectory_representation="step_delta", action_horizon=4,
                    generator_cfg={"action_horizon": 4}, dtype=dtype[parameters],
                )
            super().__init__(config)
            self.understander = torch.nn.Linear(4, 4, bias=False)
            self.generator = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.understander.weight.copy_(torch.arange(16).reshape(4, 4) / 32)
                self.generator.weight.copy_(torch.arange(8).reshape(2, 4) / 16)
            self.overflow_next = False
            self.observed = []
            self.first_features = []

        def forward(self, features):
            features = features.to(self.understander.weight.dtype)
            if check_analytic_gradient and len(self.first_features) < 2:
                self.first_features.append(features.detach().cpu().double())
            hidden = self.understander(features)
            outputs = self.generator(hidden)
            assert hidden.dtype == outputs.dtype == dtype[compute], (hidden.dtype, outputs.dtype, compute)
            loss = (outputs.float() - 0.17).square().mean()
            self.observed.append(float(loss.detach()))
            if self.overflow_next:
                loss = loss * float("inf")
                self.overflow_next = False
            return {"loss": loss}

    class Observe(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            # Distillation teachers run outside the distributed student wrapper.
            # In DeepSpeed, Accelerator.native_amp is false even for AMP training.
            with torch.no_grad(), trainer.compute_loss_context_manager():
                teacher_output = torch.nn.functional.linear(
                    torch.ones(1, 4, device=trainer.accelerator.device, dtype=dtype[parameters]),
                    torch.ones(2, 4, device=trainer.accelerator.device, dtype=dtype[parameters]),
                )
            assert teacher_output.dtype == dtype[compute], (teacher_output.dtype, compute)
            self.gradient_checked = False
            if not check_analytic_gradient or phase != "original":
                return
            optimizer = trainer.model_wrapped.optimizer.optimizer if backend == "zero2" else getattr(
                trainer.optimizer, "optimizer", trainer.optimizer,
            )

            def check_gradient(optimizer, args, kwargs):
                if self.gradient_checked:
                    return
                # All three backends partition optimizer/master gradients.
                # Observe Adam's real unscaled gradient before its first update.
                squared = torch.zeros((), device=trainer.accelerator.device, dtype=torch.float64)
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        gradient = parameter.grad
                        if gradient is not None:
                            local = gradient.to_local() if hasattr(gradient, "to_local") else gradient
                            squared += local.detach().double().square().sum()
                reference_all_reduce(squared)
                actual = squared.sqrt()

                # Independent derivative of mean((X U.T G.T - 0.17)^2),
                # evaluated in FP64 from the exact initial weights and batches.
                assert len(model.first_features) == 2
                features = torch.cat(model.first_features)
                understander = torch.arange(16, dtype=torch.float64).reshape(4, 4) / 32
                generator = torch.arange(8, dtype=torch.float64).reshape(2, 4) / 16
                hidden = features @ understander.T
                prediction = hidden @ generator.T
                output_gradient = 2 * (prediction - 0.17) / prediction.numel()
                reference = torch.cat((
                    ((output_gradient @ generator).T @ features).flatten(),
                    (output_gradient.T @ hidden).flatten(),
                )).to(actual.device)
                reference_all_reduce(reference)
                reference /= world_size
                expected = torch.linalg.vector_norm(reference)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
                (root / f"analytic-gradient-rank-{rank}.json").write_text(json.dumps({
                    "actual_norm": actual.item(), "expected_norm": expected.item(),
                    "gradient_accumulation_steps": 2, "world_size": world_size,
                }, indent=2) + "\n")
                self.gradient_checked = True

            self.gradient_hook = optimizer.register_step_pre_hook(check_gradient)

        def on_train_end(self, args, state, control, **kwargs):
            if check_analytic_gradient and phase == "original":
                assert self.gradient_checked, "Analytical gradient check never observed an optimizer update"

        def on_step_begin(self, args, state, control, **kwargs):
            model.overflow_next = scenario == "zero3_overflow" and state.global_step == 1 and rank == 0
            if state.global_step == 2:
                self.compare_state("resume-boundary", include_losses=False)

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if not backend.startswith("zero"):
                gradients = [parameter.grad for parameter in trainer.model.parameters()
                             if parameter.grad is not None]
                assert gradients and all(gradient.dtype == dtype[optimizer_precision] for gradient in gradients)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step < 3:
                return
            self.compare_state(f"step-{state.global_step}", include_losses=True)

        def compare_state(self, label, *, include_losses):
            optimizer = trainer.optimizer
            if backend.startswith("zero"):
                optimizer = trainer.model_wrapped.optimizer
                master = getattr(optimizer, "fp32_partitioned_groups_flat", None)
                if master is None:
                    master = optimizer.single_partition_of_fp32_groups
                optimizer = optimizer.optimizer
            else:
                master = dict(trainer.model.named_parameters())
                optimizer = getattr(optimizer, "optimizer", optimizer)
            moments = list(optimizer.state.values())
            assert moments and all(item["exp_avg"].dtype == item["exp_avg_sq"].dtype
                                   == dtype[optimizer_precision] for item in moments)
            master_values = master.values() if isinstance(master, dict) else master
            assert all(value.dtype == dtype[optimizer_precision] for value in master_values)
            scaler = trainer.accelerator.scaler
            if backend.startswith("zero"):
                scaler = getattr(trainer.model_wrapped.optimizer, "loss_scaler", scaler)
            snapshot = cpu({
                "master": master, "optimizer": moments,
                "scheduler": trainer.lr_scheduler.state_dict(),
                "scaler": (scaler.state_dict() if hasattr(scaler, "state_dict") else vars(scaler))
                if scaler is not None else None,
                "losses": model.observed[-2:] if include_losses else [],
            })
            path = root / f"{label}-rank-{rank}.pt"
            if phase == "original":
                torch.save(snapshot, path)
            else:
                torch.save(snapshot, root / f"resumed-{label}-rank-{rank}.pt")
                expected = torch.load(path, weights_only=False)
                assert snapshot.pop("scaler") == expected.pop("scaler")
                torch.testing.assert_close(snapshot, expected, rtol=0, atol=0)

    backend_args = {}
    if backend.startswith("fsdp"):
        backend_args.update(fsdp="full_shard", fsdp_config={
            "use_orig_params": True, "cpu_ram_efficient_loading": False,
            "sync_module_states": True,
        })
    if backend.startswith("zero"):
        backend_args["deepspeed"] = {
            "zero_optimization": {
                "stage": int(backend[-1]), "overlap_comm": False,
                "reduce_bucket_size": 64, "allgather_bucket_size": 64,
                "stage3_gather_16bit_weights_on_model_save": True,
            },
            "train_micro_batch_size_per_gpu": "auto", "train_batch_size": "auto",
            "gradient_accumulation_steps": "auto", "gradient_clipping": "auto",
            "bf16": {"enabled": "auto"},
            "fp16": {"enabled": "auto", "initial_scale_power": 16},
            "zero_allow_untested_optimizer": True,
        }
        if scenario == "zero3_overflow":
            backend_args["deepspeed"]["fp16"].update(
                initial_scale_power=3, loss_scale_window=1, hysteresis=1,
            )
    args = TrainingArguments(
        output_dir=str(root / phase), per_device_train_batch_size=1,
        gradient_accumulation_steps=2, max_steps=4, save_steps=2,
        learning_rate=0.000123, lr_scheduler_type="constant", weight_decay=0,
        max_grad_norm=0.0 if check_analytic_gradient else 0.3, tf32=False,
        report_to=[], disable_tqdm=True, logging_strategy="no",
        dataloader_pin_memory=False, optim="adamw_torch", ddp_find_unused_parameters=False,
        **backend_args,
    )
    configure_training_precision(
        args, compute, parameters, optimizer_precision,
        parameter_precision_overrides=overrides, requested_reduction=requested_reduction,
        requested_export=export_precision,
    )
    model = TinyModel()
    materialize_model_parameter_precision(model, parameters, overrides)
    dataset = [{"features": torch.tensor([0.125, 0.25, 0.375, 0.5]) + index / 128}
               for index in range(16 * world_size)]
    trainer = VLACoTrainer(
        model=model, args=args, train_dataset=dataset, callbacks=[Observe()],
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision=compute, parameter_precision=parameters, optimizer_precision=optimizer_precision,
            reduction_precision=requested_reduction, export_precision=export_precision,
            parameter_precision_overrides=overrides, train_diagnostics_grad_coverage_steps=0,
            checkpoint_export_safetensors=backend.startswith("fsdp"),
        ),
    )
    compute_loss = trainer.compute_loss

    def observe_loss(*args, **kwargs):
        result = compute_loss(*args, **kwargs)
        loss = result[0] if isinstance(result, tuple) else result
        assert loss.dtype == torch.float32, ("Trainer changed FP32 loss dtype", loss.dtype)
        if torch.isfinite(loss):
            assert float(loss.detach()) == model.observed[-1], "Trainer rounded the model's FP32 loss"
        return result

    trainer.compute_loss = observe_loss
    if backend.startswith("fsdp"):
        # Production policy training registers the replica consistency gate
        # even for sharded models; root FSDP1/FSDP2 wrappers must be recognized.
        from enactive.core.checkpoint.training_callbacks import DDPCheckpointConsistencyCallback

        trainer.add_callback(DDPCheckpointConsistencyCallback())
    if backend == "ddp":
        # Use the diagnostic policy identity to exercise the full policy
        # publication/consistency callbacks with the same numerical fixture.
        from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
        from enactive.core.checkpoint.training_callbacks import (
            DDPCheckpointConsistencyCallback, VLACheckpointMetadataCallback,
            append_checkpoint_artifact_finalizer,
        )

        payload = build_vla_checkpoint_metadata(
            metadata_payload={}, reduce_action_horizon_stats=False,
            canonical_history_target_path_length_m=None,
            data_args=SimpleNamespace(action_horizon=4, valid_action_dim=2),
            runtime_args=trainer.trainer_runtime_config, model_family="tiny",
        )
        trainer.add_callback(DDPCheckpointConsistencyCallback())
        trainer.add_callback(VLACheckpointMetadataCallback(
            metadata_payload=payload["metadata"], manifest_payload=payload["manifest"], model=model,
        ))
        append_checkpoint_artifact_finalizer(trainer)
    else:
        append_conditioned_generator_checkpoint_callbacks(
            trainer, build_conditioned_generator_component_manifest(
                trajectory_representation="step_delta", action_horizon=4,
            ),
        )
    checkpoint = root / "original" / "checkpoint-2"
    trainer.train(resume_from_checkpoint=str(checkpoint) if phase == "resumed" else None)
    if rank == 0:
        manifest_name = "checkpoint_manifest.json" if backend == "ddp" else "component_manifest.json"
        saved_runtime = json.loads((checkpoint / manifest_name).read_text())["runtime"]
        for name, expected in {
            "training_compute_precision": compute,
            "training_parameter_precision": parameters,
            "training_parameter_precision_overrides": overrides,
            "optimizer_precision": optimizer_precision,
            "reduction_precision": reduction_precision,
            "parameter_precision": export_precision or parameters,
            "parameter_precision_overrides": {} if export_precision else overrides,
        }.items():
            assert saved_runtime[name] == expected, (name, saved_runtime[name], expected)
        portable = load_file(str(checkpoint / "model.safetensors"))
        for name, tensor in portable.items():
            expected = export_precision or overrides.get(name.split(".", 1)[0], parameters)
            assert tensor.dtype == dtype[expected], (name, tensor.dtype, expected)
        ordinary_master = backend in {"plain", "ddp"} and optimizer_precision == "fp32" and (
            parameters != "fp32" or bool(overrides) or export_precision not in (None, "fp32")
        )
        assert saved_runtime["training_model_state_required"] is ordinary_master
        assert (checkpoint / TRAINING_MODEL_STATE_FILENAME).is_file() == ordinary_master
        if ordinary_master:
            master = load_file(str(checkpoint / TRAINING_MODEL_STATE_FILENAME))
            assert all(tensor.dtype == torch.float32 for tensor in master.values())
            assert any(not torch.equal(master[name], tensor.float())
                       for name, tensor in portable.items() if tensor.dtype != torch.float32), (
                "Fixture must exercise master updates below portable parameter resolution"
            )
    if backend == "zero3":
        assert trainer.model_wrapped.skipped_steps == (1 if scenario == "zero3_overflow" else 0)
    if backend.startswith("fsdp") or backend.startswith("zero"):
        assert reductions, f"{backend} never executed a gradient reduction"
    if phase == "resumed":
        (root / f"verified-rank-{rank}.json").write_text(json.dumps({
            "scenario": scenario, "rank": rank, "next_steps_exact": [3, 4],
            "compute": compute, "parameters": parameters, "portable_parameters": export_precision or parameters,
            "overrides": overrides, "optimizer": optimizer_precision, "world_size": world_size,
            "requested_reduction": requested_reduction, "requested_export": export_precision,
            "reduction_dtypes": sorted(set(reductions)),
            "artifact": "policy" if backend == "ddp" else "component",
        }, indent=2) + "\n")
    print(f"precision worker {scenario}/{phase} rank={rank}: assertions passed", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    print(f"precision worker {scenario}/{phase} rank={rank}: process group shutdown complete", flush=True)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
