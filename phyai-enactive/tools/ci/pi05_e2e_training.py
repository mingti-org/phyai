"""Run and compare real policy training through the production train lifecycle.

The parent runner launches continuous training, an interrupted prefix, and
resume, with an optional zero-learning-rate control. Checkpoint loss probes run
afterward in a separate process. Training callbacks observe only; model, data,
optimization, loss, and save/resume use the existing Enactive entry points.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

# Set before importing Torch/CUDA, including when imported as a module.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sample_identities(inputs: Mapping) -> list[dict[str, Any]]:
    return [
        {key: sample[key] for key in ("episode_index", "frame_index", "task_index") if key in sample}
        for sample in inputs.get("sample_meta", [])
    ]


def _tensor_digest(value: Any, *, include_scalars: bool = False) -> str:
    """Hash actual model inputs, including dtype/shape and stochastic seeds."""
    import torch

    digest = hashlib.sha256()

    def visit(item: Any, name: str) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, Mapping):
            for key in sorted(item, key=str):
                visit(item[key], f"{name}/{key}")
        elif isinstance(item, (tuple, list)):
            for index, child in enumerate(item):
                visit(child, f"{name}/{index}")
        elif include_scalars:
            import numpy as np

            if isinstance(item, np.ndarray):
                digest.update(json.dumps([name, str(item.dtype), list(item.shape)]).encode())
                digest.update(item.tobytes())
            else:
                digest.update(json.dumps([name, item], allow_nan=False).encode())

    visit(value, "inputs")
    return digest.hexdigest()


def _witness_indices(numel: int, *, device: Any):
    """Sample both endpoints exactly, including tensors beyond FP32 integer precision."""
    import torch

    count = min(32, numel)
    return torch.arange(count, device=device, dtype=torch.int64) * (numel - 1) // max(count - 1, 1)


def _parameter_witnesses(model: Any) -> dict[str, Any]:
    """Observe every trainable tensor without copying a multi-GB model."""
    import torch

    witnesses = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.numel() == 0:
            continue
        flat = parameter.detach().reshape(-1)
        indices = _witness_indices(flat.numel(), device=flat.device)
        sample = flat[indices]
        if not torch.isfinite(sample).all():
            raise AssertionError(f"Nonfinite trainable parameter witness: {name}")
        witnesses[name] = {
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "sha256": _tensor_digest(sample),
        }
    return witnesses


def _joint_component(name: str) -> str | None:
    name = name.replace("_fsdp_wrapped_module.", "").removeprefix("module.")
    for prefix in ("rlt_module.encoder", "rlt_module.decoder", "generator"):
        if name.startswith(prefix + "."):
            return prefix
    if name.startswith("understander."):
        return "vision" if any(part in name for part in ("vision_tower", "vision_model")) else "language"
    return None


JOINT_COMPONENTS = ("vision", "language", "generator", "rlt_module.encoder", "rlt_module.decoder")


def accumulation_steps(batch_size: int, world_size: int, global_batch_size: int | None) -> int:
    denominator = batch_size * world_size
    if denominator <= 0 or (
        global_batch_size is not None and (global_batch_size <= 0 or global_batch_size % denominator)
    ):
        raise ValueError("Global batch must be a positive multiple of microbatch times world size")
    return 1 if global_batch_size is None else global_batch_size // denominator


def _observer(
    output: Path,
    *,
    rank: int,
    stop_after: int | None,
    zero_learning_rate_control: bool = False,
    gradient_accumulation_steps: int = 1,
    joint_stage1: bool = False,
):
    import torch
    from transformers import TrainerCallback

    class TrainingTrace(TrainerCallback):
        def __init__(self) -> None:
            self.rows: list[dict[str, Any]] = []
            self.pending: list[dict[str, Any]] = []
            self.initial: dict[str, Any] = {}

        def on_train_begin(self, args, state, control, *, model, **kwargs):
            if sum(parameter.numel() for parameter in model.parameters()) < 1_000_000_000:
                # With FSDP this checks the rank-local share; this canary is at
                # most two ranks, never a tiny replacement for the real policy.
                raise AssertionError("The pi05 E2E canary requires the real billion-parameter policy")
            if not any(parameter.is_cuda for parameter in model.parameters()):
                raise AssertionError("The pi05 E2E canary must train on CUDA")
            self.initial = _parameter_witnesses(model)
            if joint_stage1:
                frozen = [
                    name
                    for name, parameter in model.named_parameters()
                    if _joint_component(name) is not None and not parameter.requires_grad
                ]
                if frozen:
                    raise AssertionError(f"Joint Stage1 unexpectedly freezes intended parameters: {frozen[:10]}")
            _write_json(
                output / f"training-start-rank{rank}.json",
                {
                    "global_step": state.global_step,
                    "seed": args.seed,
                    "max_steps": args.max_steps,
                    "world_size": args.world_size,
                    "device": str(args.device),
                    "gpu": torch.cuda.get_device_name(args.device),
                    "witnesses": self.initial,
                },
            )

        def on_backward_end(self, args, state, control, *, trainer, model, inputs, loss):
            value = float(loss.detach().item())
            if not math.isfinite(value):
                raise AssertionError(f"Nonfinite loss at step {state.global_step + 1}: {value}")
            if not self.rows and not self.pending:
                from torch.utils._pytree import tree_map

                # Serialize an actual collated batch, including its per-sample
                # stochastic keys. Loss probes run later in a separate process;
                # observation never executes another training forward.
                batch = tree_map(
                    lambda value: value.detach().cpu() if isinstance(value, torch.Tensor) else value, inputs
                )
                torch.save(batch, output / f"probe-batch-rank{rank}.pt")
            row = {
                "step": state.global_step + 1,
                "loss": value,
                "batch_sha256": _tensor_digest(inputs),
                "samples": _sample_identities(inputs),
            }
            if joint_stage1:
                row["objectives"] = {
                    name: float(trainer.current_metrics[name]) for name in ("action_loss", "loss_representation")
                }
                if not all(math.isfinite(value) and value >= 0 for value in row["objectives"].values()):
                    raise AssertionError("Joint Stage1 requires finite actual action and representation losses")
            self.pending.append(row)

        def on_update_end(self, args, state, control, *, trainer, model, grad_norm):
            expected = int(getattr(trainer, "current_gradient_accumulation_steps", gradient_accumulation_steps))
            if (
                not 0 < expected <= gradient_accumulation_steps
                or len(self.pending) != expected
                or any(row["step"] != state.global_step for row in self.pending)
            ):
                raise AssertionError("Each E2E update must contain its declared observed microbatches")
            norm = float(grad_norm)
            if not math.isfinite(norm) or norm <= 0:
                raise AssertionError(f"Invalid gradient norm at step {state.global_step}: {norm}")
            if gradient_accumulation_steps == 1 and not joint_stage1:
                row = self.pending[0]
            else:
                row = {
                    "step": state.global_step,
                    "loss": sum(item["loss"] for item in self.pending),
                    "loss_definition": "sum of Trainer-returned microbatch losses",
                    "microbatches": self.pending,
                    "samples": [sample for item in self.pending for sample in item["samples"]],
                }
            row["grad_norm"] = norm
            self.rows.append(row)
            self.pending = []
            if joint_stage1:
                with (output / f"training-trace-rank{rank}.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            else:
                _write_json(output / f"training-trace-rank{rank}.json", self.rows)

        def on_step_end(self, args, state, control, **kwargs):
            if stop_after is not None and state.global_step == stop_after:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_train_end(self, args, state, control, *, model, optimizer, lr_scheduler, **kwargs):
            import random
            import numpy as np

            final = _parameter_witnesses(model)
            changed = [name for name in final if final[name] != self.initial.get(name)]
            optimizer_state = optimizer.state_dict()
            evidence = torch.tensor(
                [len(changed), len(optimizer_state["state"])], device=next(model.parameters()).device, dtype=torch.int64
            )
            if torch.distributed.is_initialized():
                # With a frozen backbone, an FSDP rank can legitimately own no
                # trainable slice. Learning and optimizer state are global facts.
                torch.distributed.all_reduce(evidence, op=torch.distributed.ReduceOp.SUM)
            global_changed, optimizer_entries = evidence.tolist()
            joint_changes = None
            if joint_stage1:
                counts = torch.tensor(
                    [sum(_joint_component(name) == component for name in changed) for component in JOINT_COMPONENTS],
                    device=evidence.device,
                )
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
                joint_changes = dict(zip(JOINT_COMPONENTS, counts.tolist(), strict=True))
                if not zero_learning_rate_control and not all(joint_changes.values()):
                    raise AssertionError(f"Joint Stage1 lacks actual updates in an intended component: {joint_changes}")
            if zero_learning_rate_control and global_changed:
                raise AssertionError("Zero-learning-rate control changed trainable parameter witnesses")
            if not zero_learning_rate_control and not global_changed:
                raise AssertionError("Real training did not change any trainable parameter witness")
            if not optimizer_entries:
                raise AssertionError("Training did not materialize optimizer state")
            if joint_stage1:
                if self.pending:
                    raise AssertionError("Training ended with an uncommitted accumulation window")
                _write_json(output / f"training-trace-rank{rank}.json", self.rows)
            _write_json(
                output / f"training-end-rank{rank}.json",
                {
                    "global_step": state.global_step,
                    "changed_tensors": len(changed),
                    "witnesses": final,
                    "joint_component_changed_witnesses_global": joint_changes,
                    "zero_learning_rate_control": zero_learning_rate_control,
                    "optimizer_sha256": _tensor_digest(optimizer_state, include_scalars=True),
                    "scheduler_sha256": _tensor_digest(lr_scheduler.state_dict(), include_scalars=True),
                    "rng_sha256": _tensor_digest(
                        {
                            "python": random.getstate(),
                            "numpy": np.random.get_state(),
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state(),
                        },
                        include_scalars=True,
                    ),
                },
            )

    return TrainingTrace()


def _training_setup(args: argparse.Namespace):
    """Resolve the same production configuration for training and loss probes."""
    import torch
    import yaml
    from accelerate import PartialState
    from transformers import HfArgumentParser
    from transformers.trainer_utils import enable_full_determinism

    from enactive.training.sft.args import (
        CoTrainDataArguments,
        EnactiveTrainingArguments,
        ModelArguments,
        TrainingRuntimeArguments,
    )
    from enactive.training.sft.batch_contract import resolve_training_batch_size
    from enactive.training.sft.cli_config import expand_yaml_config_args
    from enactive.training.sft.deepspeed_config import configure_inline_deepspeed
    from enactive.training.sft.precision import configure_training_precision
    from enactive.training.sft.train_builder import TrainingContext

    if not torch.cuda.is_available():
        raise RuntimeError("A Slurm or CI allocated CUDA device is required; CPU is not a fallback")
    data = yaml.safe_load(args.data_config.read_text())
    if type(data.get("shuffle")) is not bool:
        raise ValueError("The E2E data config must explicitly select seeded shuffle or sequential order")
    distributed = PartialState()
    accumulation = accumulation_steps(
        args.batch_size, distributed.num_processes, getattr(args, "global_batch_size", None)
    )
    runtime = yaml.safe_load(args.runtime_config.read_text())
    runtime.setdefault("training", {})["dataloader_prefetch_factor"] = None
    args.output.mkdir(parents=True, exist_ok=True)
    effective_runtime = args.output / "e2e-runtime.yaml"
    if distributed.is_main_process:
        effective_runtime.write_text(yaml.safe_dump(runtime, sort_keys=False))
    distributed.wait_for_everyone()
    argv = [
        "--model-config-path",
        str(args.model_config),
        "--train-runtime-config-path",
        str(effective_runtime),
        "--vla-dataset-config-path",
        str(args.data_config),
        "--output-dir",
        str(args.output),
        "--max-steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--data-seed",
        str(args.seed),
        "--per-device-train-batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(accumulation),
        "--dataloader-num-workers",
        "0",
        "--dataloader-persistent-workers",
        "false",
        "--logging-steps",
        "1",
        "--save-strategy",
        "steps",
        "--save-steps",
        str(args.save_step),
        "--save-total-limit",
        "1",
        "--full-determinism",
        "true",
        "--tf32",
        "false",
        "--report-to",
        "none",
    ]
    if args.accelerate_config:
        argv += ["--accelerate-config-path", str(args.accelerate_config)]
    if getattr(args, "init", None):
        argv += ["--init", str(args.init)]
    if args.resume_from_checkpoint:
        argv += ["--resume-from-checkpoint", str(args.resume_from_checkpoint)]
    if args.zero_learning_rate_control:
        argv += ["--learning-rate", "0"]
    parser = HfArgumentParser(
        (ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments)
    )
    model_args, data_args, runtime_args, training_args = parser.parse_args_into_dataclasses(
        args=expand_yaml_config_args(argv)
    )
    runtime_args.expected_global_batch_size = args.batch_size * distributed.num_processes * accumulation
    resolve_training_batch_size(
        training_args,
        expected_global_batch_size=runtime_args.expected_global_batch_size,
        world_size=distributed.num_processes,
    )
    deepspeed = configure_inline_deepspeed(training_args, runtime_args.accelerate_config_path)
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
        runtime_args.optimizer_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        requested_reduction=runtime_args.reduction_precision,
        requested_export=runtime_args.export_precision,
    )
    for key in (
        "compute_precision",
        "parameter_precision",
        "optimizer_precision",
        "reduction_precision",
        "export_precision",
    ):
        setattr(runtime_args, key, getattr(precision, key))
    if distributed.is_main_process:
        _write_json(
            args.output / "training-contract.json",
            {
                "model": asdict(model_args),
                "data": asdict(data_args),
                "runtime": asdict(runtime_args),
                "training": training_args.to_dict(),
                "world_size": distributed.num_processes,
            },
        )
    enable_full_determinism(args.seed)
    ctx = TrainingContext(
        torch_dtype=precision.parameter_dtype,
        compute_dtype=precision.compute_dtype,
        compute_precision=precision.compute_precision,
        world_size=distributed.num_processes,
        rank=distributed.process_index,
        is_main_process=distributed.is_main_process,
        optimizer_precision=precision.optimizer_precision,
        optimizer_dtype=precision.optimizer_dtype,
    )
    return model_args, data_args, runtime_args, training_args, ctx, deepspeed, precision


def run_training(args: argparse.Namespace) -> None:
    from enactive.training.sft.train_builder import run_enactive_training

    model_args, data_args, runtime_args, training_args, ctx, deepspeed, precision = _training_setup(args)
    run_enactive_training(
        model_args,
        data_args,
        runtime_args,
        training_args,
        ctx,
        deepspeed_contract=deepspeed,
        precision=precision,
        callbacks=[
            _observer(
                args.output,
                rank=ctx.rank,
                stop_after=args.stop_after_step,
                zero_learning_rate_control=args.zero_learning_rate_control,
                gradient_accumulation_steps=training_args.gradient_accumulation_steps,
                joint_stage1=getattr(args, "joint_stage1", False),
            )
        ],
    )


def _fixed_batch_losses(trainer: Any, batches: list[Path], *, seed: int) -> list[dict[str, Any]]:
    """Replay saved canonical inputs through the shared training loss contract."""
    import torch
    from transformers.trainer_utils import enable_full_determinism

    trainer.model.train()
    rows = []
    for index, path in enumerate(batches):
        # These are local batches produced by this harness, never downloaded
        # pickle files. Preserve their complete metadata and tensor dtypes.
        batch = torch.load(path, map_location="cpu", weights_only=False)
        digest = _tensor_digest(batch, include_scalars=True)
        enable_full_determinism(seed + index)
        inputs = trainer._prepare_inputs(batch)
        with torch.no_grad(), trainer.compute_loss_context_manager():
            loss_tensor, outputs = trainer.compute_loss(trainer.model, inputs, return_outputs=True)
            loss = float(loss_tensor.item())
            valid_action_loss = float(outputs["loss_rel_valid"].item())
            padded_action_loss = float(outputs["loss_rel_pad"].item())
        if not all(math.isfinite(value) for value in (loss, valid_action_loss, padded_action_loss)):
            raise AssertionError(f"Nonfinite fixed-input loss for {path}: {loss}")
        rows.append(
            {
                "batch_sha256": digest,
                "loss": loss,
                "valid_action_loss": valid_action_loss,
                "padded_action_loss": padded_action_loss,
                "samples": _sample_identities(batch),
            }
        )
    return rows


def probe_checkpoints(args: argparse.Namespace) -> dict[str, Any]:
    """Compare checkpoint losses without adding forwards to a training process."""
    import copy
    import gc
    import torch
    from transformers.trainer_utils import enable_full_determinism

    from enactive.training.sft.train_builder import build_enactive_trainer

    model_args, data_args, runtime_args, training_args, ctx, _, _ = _training_setup(args)
    if ctx.world_size != 1:
        raise ValueError("Loss probes run in one independent process after distributed training completes")
    report = {"seed": args.seed, "checkpoints": []}
    for checkpoint in args.checkpoints:
        enable_full_determinism(args.seed)
        model_config, data_config, runtime_config, train_config = copy.deepcopy(
            (model_args, data_args, runtime_args, training_args),
        )
        train_config.init = str(checkpoint)
        trainer, post_save = build_enactive_trainer(model_config, data_config, runtime_config, train_config, ctx)
        trainer.model.to(training_args.device)
        rows = _fixed_batch_losses(trainer, args.batches, seed=args.seed)
        report["checkpoints"].append(
            {
                "checkpoint": str(checkpoint),
                "batches": rows,
                "mean_loss": sum(row["loss"] for row in rows) / len(rows),
                "mean_valid_action_loss": sum(row["valid_action_loss"] for row in rows) / len(rows),
            }
        )
        _write_json(args.output / "loss-probe.json", report)
        del trainer, post_save
        gc.collect()
        torch.cuda.empty_cache()
    return report


def _compare_weights(
    reference: Path,
    resumed: Path,
    *,
    atol: float,
    rtol: float,
    prepared_norm_stats: dict | None = None,
    added_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compare every source tensor; extra namespaces require explicit admission."""
    import torch
    from safetensors import safe_open

    def archives(root: Path, stack: ExitStack) -> dict[str, Any]:
        result = {}
        for path in sorted(root.glob("model*.safetensors")):
            archive = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for key in archive.keys():
                if key in result:
                    raise AssertionError(f"Duplicate checkpoint tensor: {key}")
                result[key] = archive
        if not result:
            raise AssertionError(f"No portable model weights found: {root}")
        return result

    # Fresh training can replace precisely these registered range buffers when
    # using new data statistics with auxiliary absolute loss disabled. Compare
    # them to the normalization owner's exact output, never ignore buffers.
    prepared = {}
    if prepared_norm_stats is not None:
        from enactive.modeling.models.common.flow_matching_loss import load_flow_matching_norm_tensors

        tensors = load_flow_matching_norm_tensors(prepared_norm_stats, require_trajectory=False)
        prepared = {f"generator.flow_model.{name}": tensors[name] for name in ("action_min", "action_max")}
    maximum = 0.0
    with ExitStack() as stack:
        left, right = archives(reference, stack), archives(resumed, stack)
        added = sorted(right.keys() - left.keys())
        if left.keys() - right.keys() or any(not name.startswith(added_prefixes) for name in added):
            raise AssertionError("Continuous and resumed checkpoint tensor keys differ")
        for name in added:
            if not torch.isfinite(right[name].get_tensor(name)).all():
                raise AssertionError(f"Nonfinite additional checkpoint tensor: {name}")
        if prepared.keys() - left.keys():
            raise AssertionError("Prepared normalization buffers are absent from the checkpoint")
        for name, archive in left.items():
            actual, expected = right[name].get_tensor(name), archive.get_tensor(name)
            if name in prepared:
                expected = prepared[name].to(dtype=expected.dtype)
            torch.testing.assert_close(
                actual, expected, atol=atol, rtol=rtol, msg=lambda msg, name=name: f"{name}: {msg}"
            )
            if actual.is_floating_point():
                if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
                    raise AssertionError(f"Nonfinite checkpoint tensor: {name}")
                maximum = max(maximum, float((actual.float() - expected.float()).abs().max()))
    result = {"tensors": len(left), "max_abs_difference": maximum, "atol": atol, "rtol": rtol}
    if added:
        result["additional_finite_tensors"] = added
    if prepared:
        result["prepared_normalization_buffers"] = sorted(prepared)
    return result


def compare_runs(args: argparse.Namespace) -> dict[str, Any]:
    expected_steps = list(range(1, args.steps + 1))
    ranks = sorted(args.reference.glob("training-trace-rank*.json"))
    if not ranks:
        raise AssertionError("No completed training traces found")
    losses: dict[str, list[float]] = {}
    for path in ranks:
        reference = json.loads(path.read_text())
        prefix = json.loads((args.interrupted / path.name).read_text())
        resumed = json.loads((args.resumed / path.name).read_text())
        if [row["step"] for row in reference] != expected_steps:
            raise AssertionError("Continuous training did not execute the exact fixed step budget")
        if [row["step"] for row in prefix] != expected_steps[: args.split_step]:
            raise AssertionError("Interrupted training did not stop at the checkpoint boundary")
        if [row["step"] for row in resumed] != expected_steps[args.split_step :]:
            raise AssertionError("Fresh-process resume did not continue at the next update")
        for left, right in zip(reference, prefix + resumed, strict=True):
            if left["batch_sha256"] != right["batch_sha256"] or left["samples"] != right["samples"]:
                raise AssertionError(f"Data order, stochastic input or tensor content changed at step {left['step']}")
            for key in ("loss", "grad_norm"):
                if not math.isfinite(left[key]) or not math.isclose(
                    left[key], right[key], abs_tol=args.atol, rel_tol=args.rtol
                ):
                    raise AssertionError(f"{key} differs at step {left['step']}: {left[key]} != {right[key]}")
        losses[path.stem] = [row["loss"] for row in reference]
        end_name = path.name.replace("training-trace-", "training-end-")
        ends = [json.loads((root / end_name).read_text()) for root in (args.reference, args.resumed)]
        for end in ends:
            if end["global_step"] != args.steps or end["changed_tensors"] <= 0:
                raise AssertionError("Training ended before the fixed budget or did not update real weights")
        for key in ("optimizer_sha256", "scheduler_sha256", "rng_sha256"):
            if ends[0][key] != ends[1][key]:
                raise AssertionError(f"Exact resume {key} differs between final native training states")
    for root in (args.interrupted, args.resumed):
        if {path.name for path in root.glob("training-trace-rank*.json")} != {path.name for path in ranks}:
            raise AssertionError("Training world size changed between matched processes")
    report = {
        "passed": True,
        "steps": args.steps,
        "split_step": args.split_step,
        "world_size": len(ranks),
        "losses": losses,
        "native_optimizer_scheduler_rng": "exact per-rank match",
        "portable_weights": _compare_weights(args.reference, args.resumed, atol=args.atol, rtol=args.rtol),
    }
    _write_json(args.output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "probe"):
        command = commands.add_parser(name)
        for field in ("model-config", "runtime-config", "data-config", "output"):
            command.add_argument(f"--{field}", type=Path, required=True)
        command.add_argument("--steps", type=int, default=4)
        command.add_argument("--batch-size", type=int, default=1, help="Samples per GPU per microbatch")
        command.add_argument(
            "--global-batch-size", type=int, help="Optional target batch across ranks and accumulation"
        )
        command.add_argument("--save-step", type=int, default=2)
        command.add_argument("--seed", type=int, default=20261021)
        command.set_defaults(
            stop_after_step=None, resume_from_checkpoint=None, accelerate_config=None, zero_learning_rate_control=False
        )
        if name == "run":
            command.add_argument("--joint-stage1", action="store_true", help="Require real joint VLA and RLT updates")
            command.add_argument("--stop-after-step", type=int)
            sources = command.add_mutually_exclusive_group(required=True)
            sources.add_argument("--resume-from-checkpoint", type=Path)
            sources.add_argument("--init", type=Path)
            command.add_argument("--accelerate-config", type=Path)
            command.add_argument(
                "--zero-learning-rate-control",
                action="store_true",
                help="Execute real backward/update steps at LR=0 and require unchanged parameters",
            )
        else:
            command.add_argument("--checkpoints", type=Path, nargs="+", required=True)
            command.add_argument("--batches", type=Path, nargs="+", required=True)
    compare = commands.add_parser("compare")
    for name in ("reference", "interrupted", "resumed", "output"):
        compare.add_argument(f"--{name}", type=Path, required=True)
    compare.add_argument("--steps", type=int, default=4)
    compare.add_argument("--split-step", type=int, default=2)
    compare.add_argument("--atol", type=float, default=0.0)
    compare.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if args.command in {"run", "probe"} and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "run":
        if args.save_step <= 0 or (args.stop_after_step is not None and not 0 < args.stop_after_step < args.steps):
            parser.error("Checkpoint steps must be positive and the interruption must precede completion")
        run_training(args)
    elif args.command == "compare":
        if not 0 < args.split_step < args.steps or not all(math.isfinite(v) and v >= 0 for v in (args.atol, args.rtol)):
            parser.error("Invalid split boundary or comparison tolerance")
        print(json.dumps(compare_runs(args), indent=2))
    else:
        print(json.dumps(probe_checkpoints(args), indent=2))


if __name__ == "__main__":
    main()
