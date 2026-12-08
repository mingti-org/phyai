#!/usr/bin/env python3
"""Run Enactive pi0.5 lockstep updates through the production VLACoTrainer."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from tools.openpi.lockstep_io import (
    acknowledgement_path,
    append_jsonl,
    atomic_json,
    fixture_directory,
    load_fixture_manifest,
    load_fixture_slice,
    wait_for_path,
)
from tools.openpi.run_enactive_pi05_ddp_parity import PARAMETER_NAMES

if TYPE_CHECKING:
    import torch

    from enactive.training.sft.vla_trainer import VLACoTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--exchange-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--expected-world-size", type=int, default=4)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument(
        "--image-batch-size",
        type=int,
        default=64,
        help="SigLIP image chunk per rank; overrides stale checkpoint visual-memory values.",
    )
    parser.add_argument(
        "--gradient-checkpointing-understander",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--gradient-checkpointing-generator",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 100))
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--peak-learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=10_000)
    parser.add_argument("--peer-timeout-seconds", type=float, default=1800.0)
    parser.add_argument(
        "--expected-operators",
        type=json.loads,
        required=True,
        help='Full JSON mapping of operator names to {"numerics", "backend"} pairs to assert.',
    )
    return parser.parse_args()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _canonical_parameter_name(name: str) -> str:
    return name.replace("._fsdp_wrapped_module", "").removeprefix("_fsdp_wrapped_module.")


def _canonical_parameters(model) -> tuple[dict[str, str], dict[str, Any]]:
    raw_parameters = dict(model.named_parameters())
    canonical_to_raw: dict[str, str] = {}
    for raw_name in raw_parameters:
        canonical = _canonical_parameter_name(raw_name)
        if canonical in canonical_to_raw:
            raise ValueError(f"Duplicate canonical FSDP parameter name: {canonical}")
        canonical_to_raw[canonical] = raw_name
    missing = sorted(set(PARAMETER_NAMES) - set(canonical_to_raw))
    if missing:
        raise KeyError(f"FSDP model is missing mapped parameters: {missing}")
    return canonical_to_raw, raw_parameters


def _snapshot(
    *,
    canonical_to_raw: dict[str, str],
    raw_parameters: dict[str, Any],
    ema,
    include_gradients: bool,
) -> dict[str, dict[str, np.ndarray]]:
    parameters: dict[str, np.ndarray] = {}
    gradients: dict[str, np.ndarray] = {}
    ema_values: dict[str, np.ndarray] = {}
    for canonical in PARAMETER_NAMES:
        raw = canonical_to_raw[canonical]
        parameter = raw_parameters[raw]
        parameters[canonical] = parameter.detach().cpu().float().reshape(-1).numpy().copy()
        if include_gradients:
            if parameter.grad is None:
                if parameter.numel() != 0:
                    raise RuntimeError(f"Mapped parameter has no FSDP gradient: {canonical}")
                gradients[canonical] = np.empty((0,), dtype=np.float32)
            else:
                gradients[canonical] = parameter.grad.detach().cpu().float().reshape(-1).numpy().copy()
        shadow = ema.shadow.get(raw)
        ema_values[canonical] = (
            shadow.detach().cpu().float().reshape(-1).numpy().copy()
            if shadow is not None
            else np.empty((0,), dtype=np.float32)
        )
    return {"parameters": parameters, "gradients": gradients, "ema": ema_values}


def _gather_snapshot(snapshot, *, rank: int, world_size: int, dist):
    gathered = [None for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(snapshot, gathered, dst=0)
    return gathered


def _reconstruct(
    gathered: list[dict[str, dict[str, np.ndarray]]],
    *,
    section: str,
    name: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    flat = np.concatenate([np.asarray(payload[section][name], dtype=np.float32).reshape(-1) for payload in gathered])
    expected = math.prod(shape)
    if int(flat.size) != int(expected):
        raise ValueError(f"Cannot reconstruct FSDP shard for {name}/{section}: actual={flat.size}, expected={expected}")
    return flat.reshape(shape)


def _broadcast_fixture_validation(
    *,
    fixture_path: Path,
    update_step: int,
    rank: int,
    dist,
) -> dict[str, Any]:
    payload: list[Any] = [None, None]
    if rank == 0:
        try:
            payload[0] = load_fixture_manifest(fixture_path, update_step=update_step, verify_hashes=True)
        except Exception as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise ValueError(str(payload[1]))
    if not isinstance(payload[0], dict):
        raise ValueError(f"Rank 0 did not publish fixture metadata for step {update_step}")
    return payload[0]


class LockstepFixtureDataset:
    def __init__(
        self,
        *,
        exchange_dir: Path,
        num_steps: int,
        global_batch_size: int,
        peer_timeout_seconds: float,
    ) -> None:
        self.exchange_dir = exchange_dir
        self.num_steps = int(num_steps)
        self.global_batch_size = int(global_batch_size)
        self.peer_timeout_seconds = float(peer_timeout_seconds)

    def __iter__(self):
        import torch
        import torch.distributed as dist
        from transformers import BatchFeature

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_batch = self.global_batch_size // world_size
        start = rank * local_batch
        stop = start + local_batch
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        for update_step in range(1, self.num_steps + 1):
            fixture_path = fixture_directory(self.exchange_dir, update_step)
            wait_for_path(
                fixture_path / "manifest.json",
                timeout_seconds=self.peer_timeout_seconds,
                peer_failure_path=self.exchange_dir / "official_failure.json",
            )
            manifest = _broadcast_fixture_validation(
                fixture_path=fixture_path,
                update_step=update_step,
                rank=rank,
                dist=dist,
            )
            if int(manifest["global_batch_size"]) != self.global_batch_size:
                raise ValueError(
                    f"Fixture global batch mismatch: expected={self.global_batch_size}, "
                    f"actual={manifest['global_batch_size']}"
                )
            host = load_fixture_slice(fixture_path, start=start, stop=stop)

            def tensor(value: np.ndarray, dtype):
                return torch.from_numpy(value).to(device=device, dtype=dtype, non_blocking=False)

            yield {
                "input_ids": tensor(host["input_ids"], torch.long),
                "attention_mask": tensor(host["attention_mask"], torch.bool),
                "position_ids": tensor(host["position_ids"], torch.long),
                "pixel_values": tensor(host["pixel_values"], torch.float32),
                "action_input": BatchFeature(
                    {
                        "state": tensor(host["state"], torch.float32),
                        "action": tensor(host["actions"], torch.float32),
                        "action_mask": tensor(host["action_mask"], torch.bool),
                    }
                ),
                "noise": tensor(host["noise"], torch.float32),
                "time": tensor(host["time"], torch.float32),
            }


def _iterable_dataset(base, payload: LockstepFixtureDataset):
    class Dataset(base):
        def __iter__(self):
            return iter(payload)

    return Dataset()


class LockstepObserver(TrainerCallback):
    """Record source parity evidence without changing the production update."""

    def __init__(
        self,
        trainer: VLACoTrainer,
        *,
        milestones: list[int],
        global_shapes: dict[str, tuple[int, ...]],
        output_dir: Path,
        exchange_dir: Path,
    ) -> None:
        self.trainer = trainer
        self.milestones = frozenset(milestones)
        self.global_shapes = global_shapes
        self.output_dir = output_dir
        self.exchange_dir = exchange_dir
        self.pending: dict[str, Any] = {}

    def on_step_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        import torch

        trainer = self.trainer
        core = trainer.accelerator.unwrap_model(trainer.model_wrapped)
        canonical_to_raw, raw_parameters = _canonical_parameters(core)
        ema = trainer._parameter_ema
        if ema is None:
            raise RuntimeError("Production Trainer did not initialize parameter EMA")
        update_step = int(state.global_step) + 1
        selected = update_step in self.milestones
        before_local = (
            _snapshot(
                canonical_to_raw=canonical_to_raw,
                raw_parameters=raw_parameters,
                ema=ema,
                include_gradients=False,
            )
            if selected
            else None
        )
        if trainer.accelerator.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.accelerator.device)
        self.pending = {
            "update_step": update_step,
            "selected": selected,
            "canonical_to_raw": canonical_to_raw,
            "raw_parameters": raw_parameters,
            "ema": ema,
            "before_local": before_local,
            "update_started_at": time.monotonic(),
        }

    def on_backward_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        *,
        trainer: VLACoTrainer,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        loss: torch.Tensor,
    ) -> None:
        pending = self.pending
        pending["gradient_local"] = (
            _snapshot(
                canonical_to_raw=pending["canonical_to_raw"],
                raw_parameters=pending["raw_parameters"],
                ema=pending["ema"],
                include_gradients=True,
            )
            if pending["selected"]
            else None
        )
        loss_global = trainer.accelerator.reduce(loss.detach().double(), reduction="mean")
        pending["loss"] = float(loss_global.item())
        pending["learning_rate"] = float(trainer.optimizer.param_groups[0]["lr"])
        pending["training_step_completed_at"] = time.monotonic()
        pending["training_step_seconds"] = pending["training_step_completed_at"] - pending["update_started_at"]

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        self.pending["optimizer_completed_at"] = time.monotonic()

    def on_update_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        *,
        trainer: VLACoTrainer,
        model: torch.nn.Module,
        grad_norm: torch.Tensor | float,
    ) -> None:
        import torch
        import torch.distributed as dist

        ema_completed_at = time.monotonic()
        pending = self.pending
        update_step = int(pending["update_step"])
        if int(state.global_step) != update_step:
            raise RuntimeError(f"Trainer step mismatch: expected={update_step}, actual={state.global_step}")
        rank = trainer.accelerator.process_index
        world_size = trainer.accelerator.num_processes
        after_local = (
            _snapshot(
                canonical_to_raw=pending["canonical_to_raw"],
                raw_parameters=pending["raw_parameters"],
                ema=pending["ema"],
                include_gradients=False,
            )
            if pending["selected"]
            else None
        )
        trainer.accelerator.wait_for_everyone()
        if pending["selected"]:
            before_gathered = _gather_snapshot(pending["before_local"], rank=rank, world_size=world_size, dist=dist)
            gradient_gathered = _gather_snapshot(pending["gradient_local"], rank=rank, world_size=world_size, dist=dist)
            after_gathered = _gather_snapshot(after_local, rank=rank, world_size=world_size, dist=dist)
            if rank == 0:
                arrays: dict[str, np.ndarray] = {
                    "contract": np.asarray("enactive.openpi.pi05.enactive-fsdp-lockstep-step.v1"),
                    "update_step": np.asarray(update_step, dtype=np.int64),
                    "loss": np.asarray(pending["loss"], dtype=np.float64),
                    "grad_norm": np.asarray(float(grad_norm), dtype=np.float64),
                    "learning_rate": np.asarray(pending["learning_rate"], dtype=np.float64),
                }
                for index, name in enumerate(PARAMETER_NAMES):
                    shape = self.global_shapes[name]
                    before = _reconstruct(before_gathered, section="parameters", name=name, shape=shape)
                    gradient = _reconstruct(gradient_gathered, section="gradients", name=name, shape=shape)
                    after = _reconstruct(after_gathered, section="parameters", name=name, shape=shape)
                    ema_value = _reconstruct(after_gathered, section="ema", name=name, shape=shape)
                    arrays[f"param_before_{index}"] = before
                    arrays[f"param_after_{index}"] = after
                    arrays[f"grad_{index}"] = gradient
                    arrays[f"optimizer_update_{index}"] = after - before
                    arrays[f"ema_{index}"] = ema_value
                np.savez_compressed(self.output_dir / f"step-{update_step:06d}.npz", **arrays)

        if rank == 0:
            cuda = trainer.accelerator.device.type == "cuda"
            record = {
                "update_step": update_step,
                "loss": pending["loss"],
                "grad_norm": float(grad_norm),
                "learning_rate": pending["learning_rate"],
                "training_step_seconds": pending["training_step_seconds"],
                "optimizer_scheduler_seconds": pending["optimizer_completed_at"]
                - pending["training_step_completed_at"],
                "ema_seconds": ema_completed_at - pending["optimizer_completed_at"],
                "update_seconds": ema_completed_at - pending["update_started_at"],
                "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(trainer.accelerator.device))
                if cuda
                else 0,
                "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(trainer.accelerator.device))
                if cuda
                else 0,
            }
            append_jsonl(self.output_dir / "metrics.jsonl", record)
            atomic_json(acknowledgement_path(self.exchange_dir, update_step), record)
        trainer.accelerator.wait_for_everyone()
        self.pending = {}


def main() -> None:
    args = parse_args()
    if args.num_steps < 1:
        raise ValueError("num_steps must be positive")
    milestones = sorted(set(int(value) for value in args.milestones))
    if not milestones or milestones[0] < 1 or milestones[-1] > args.num_steps:
        raise ValueError(f"milestones must be within [1, {args.num_steps}]: {milestones}")

    import torch.distributed as dist
    from torch.utils.data import DataLoader, IterableDataset

    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
    from enactive.training.sft.precision import (
        activate_training_precision,
        configure_training_precision,
        load_training_precision_from_runtime,
    )
    from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer

    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    runtime_config = Path(args.runtime_config).expanduser().resolve()
    runtime_payload = yaml.safe_load(runtime_config.read_text(encoding="utf-8")) or {}
    runtime = runtime_payload.get("runtime") or {}
    if not isinstance(runtime, dict):
        raise ValueError(f"runtime section must be a mapping: {runtime_config}")
    requested_precision = load_training_precision_from_runtime(runtime_config)
    activate_training_precision(requested_precision)
    exchange_dir = Path(args.exchange_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != int(args.expected_world_size):
        raise ValueError(f"Expected FSDP world_size={args.expected_world_size}, got {world_size}")
    if args.global_batch_size % world_size:
        raise ValueError("global_batch_size must be divisible by FSDP world size")
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        exchange_dir.mkdir(parents=True, exist_ok=True)

    failure_path = exchange_dir / "enactive_failure.json"
    try:
        model = LayerwiseModel.from_pretrained(
            str(checkpoint),
            torch_dtype=requested_precision.parameter_dtype,
        )
        actual_operators = operators_to_dicts(normalize_operators(model.config.operators))
        expected_operators = operators_to_dicts(normalize_operators(args.expected_operators))
        if actual_operators != expected_operators:
            raise ValueError(
                "Checkpoint operators differ from the lockstep contract: "
                f"expected={expected_operators!r}, actual={actual_operators!r}"
            )
        if args.image_batch_size < 1:
            raise ValueError("image_batch_size must be positive")
        if args.image_batch_size > 0:
            visual_memory = dict(model.config.visual_memory)
            visual_memory["image_batch_size"] = int(args.image_batch_size)
            model.set_visual_memory_config(visual_memory)
        model.gradient_checkpointing_enable(
            {"use_reentrant": False},
            understander=bool(args.gradient_checkpointing_understander),
            generator=bool(args.gradient_checkpointing_generator),
        )
        model.train()
        global_shapes = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}

        payload = LockstepFixtureDataset(
            exchange_dir=exchange_dir,
            num_steps=args.num_steps,
            global_batch_size=args.global_batch_size,
            peer_timeout_seconds=args.peer_timeout_seconds,
        )
        dataset = _iterable_dataset(IterableDataset, payload)
        dataloader = DataLoader(dataset, batch_size=None, num_workers=0)

        training_args = TrainingArguments(
            output_dir=str(output_dir / "trainer-state"),
            per_device_train_batch_size=args.global_batch_size // world_size,
            gradient_accumulation_steps=1,
            learning_rate=float(args.peak_learning_rate),
            weight_decay=1e-10,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            max_grad_norm=1.0,
            max_steps=int(args.num_steps),
            warmup_steps=int(args.warmup_steps),
            lr_scheduler_type="warmup_stable_decay",
            lr_scheduler_kwargs={
                "num_decay_steps": 0,
                "min_lr_ratio": 1.0 / (int(args.warmup_steps) + 1),
                "warmup_type": "linear",
            },
            gradient_checkpointing=False,
            save_strategy="no",
            logging_strategy="no",
            report_to=[],
            remove_unused_columns=False,
            seed=42,
            disable_tqdm=True,
        )
        effective_precision = configure_training_precision(
            training_args,
            requested_precision.compute_precision,
            requested_precision.parameter_precision,
            requested_precision.optimizer_precision,
            parameter_precision_overrides=runtime.get("parameter_precision_overrides"),
            requested_reduction=requested_precision.reduction_precision,
            requested_export=requested_precision.export_precision,
        )
        trainer = VLACoTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            train_dataloader=dataloader,
            trainer_runtime_config=TrainerRuntimeConfig(
                # The fixture contains pixels after official augmentation.
                image_training_augmentation="none",
                parameter_ema_decay=float(args.ema_decay),
                optimizer_contract="adamw_all_parameters",
                compute_precision=effective_precision.compute_precision,
                parameter_precision=effective_precision.parameter_precision,
                optimizer_precision=effective_precision.optimizer_precision,
                reduction_precision=effective_precision.reduction_precision,
                export_precision=effective_precision.export_precision,
                parameter_precision_overrides=runtime.get("parameter_precision_overrides"),
            ),
            loss_runtime_config=LossRuntimeConfig(action_loss_weight=1.0, reweight_action_loss=True),
            model_forward_kwargs={
                "run_generator": True,
                "generator_prompt_only": False,
                "infer_generate": False,
                "compute_lm_loss": False,
                "bridge_diversity_loss_weight": 0.0,
                "bridge_branch_consistency_loss_weight": 0.0,
            },
        )
        trainer.add_callback(
            LockstepObserver(
                trainer,
                milestones=milestones,
                global_shapes=global_shapes,
                output_dir=output_dir,
                exchange_dir=exchange_dir,
            )
        )
        trainer.train()

        if rank == 0:
            metadata = {
                "contract": "enactive.openpi.pi05.enactive-fsdp-lockstep.v1",
                "execution": "enactive.training.sft.vla_trainer.VLACoTrainer",
                "checkpoint": str(checkpoint),
                "runtime_config": str(runtime_config),
                "xnav_git_head": _git("rev-parse", "HEAD"),
                "xnav_git_status": _git("status", "--short"),
                "num_steps": args.num_steps,
                "milestones": milestones,
                "world_size": world_size,
                "global_batch_size": args.global_batch_size,
                "local_batch_size": args.global_batch_size // world_size,
                "parameter_precision": effective_precision.parameter_precision,
                "optimizer_precision": effective_precision.optimizer_precision,
                "compute_precision": effective_precision.compute_precision,
                "reduction_precision": effective_precision.reduction_precision,
                "export_precision": effective_precision.export_precision,
                "parameter_precision_overrides": trainer.trainer_runtime_config.parameter_precision_overrides,
                "autocast_dtype": str(effective_precision.compute_dtype).removeprefix("torch."),
                "gradient_checkpointing_understander": bool(args.gradient_checkpointing_understander),
                "gradient_checkpointing_generator": bool(args.gradient_checkpointing_generator),
                "operators": actual_operators,
                "training_attention_execution": model.generator.flow_model.config.training_attention_execution,
                "image_batch_size": int(args.image_batch_size),
                "ema_decay": args.ema_decay,
                "parameters": [
                    {"index": index, "name": name, "shape": list(global_shapes[name])}
                    for index, name in enumerate(PARAMETER_NAMES)
                ],
            }
            atomic_json(output_dir / "complete.json", metadata)
            atomic_json(exchange_dir / "enactive_complete.json", metadata)
            print(f"enactive_fsdp_trainer_lockstep_complete={output_dir}")
    except Exception as exc:
        if rank == 0:
            atomic_json(failure_path, {"type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
