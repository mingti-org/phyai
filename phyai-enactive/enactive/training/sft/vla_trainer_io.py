"""Checkpoint I/O, resume validation, and step-diagnostics mixin for VLACoTrainer."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Protocol

import torch
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from enactive.core.checkpoint.publication import raise_checkpoint_publication_error
from enactive.core.checkpoint.saving import save_pretrained_safetensors
from enactive.core.checkpoint.schema import training_model_state_required
from enactive.core.checkpoint.training_lifecycle import (
    validate_training_checkpoint_precision,
)
from enactive.core.checkpoint.training_model_state import (
    TRAINING_MODEL_STATE_FILENAME,
    restore_training_model_state,
    validate_training_model_state,
)
from enactive.core.common.json_utils import atomic_write_path
from enactive.training.sft.deepspeed_precision import configure_deepspeed_engine_precision
from enactive.training.sft.precision import (
    cast_parameter_state_dict,
    validate_model_parameter_precision,
)

logger = logging.getLogger(__name__)

_save_pretrained_safetensors = save_pretrained_safetensors


def _fsdp1_optimizer_load_planner():
    from torch.distributed.checkpoint import DefaultLoadPlanner

    class SparseOptimizerLoadPlanner(DefaultLoadPlanner):
        """Keep unmaterialized optimizer state empty in the sharded load template."""

        def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
            if metadata is not None and metadata.planner_data is not None:
                saved_names = {
                    path[2] for path in metadata.planner_data.values()
                    if len(path) > 3 and path[:2] == ("optimizer", "state")
                }
                template = state_dict["optimizer"]["state"]
                unknown_names = saved_names - template.keys()
                if unknown_names:
                    raise ValueError(f"Unexpected FSDP optimizer state for parameters: {sorted(unknown_names)}")
                for name in template.keys() - saved_names:
                    template[name] = {}
            super().set_up_planner(state_dict, metadata, is_coordinator)

    return SparseOptimizerLoadPlanner()


class GradientRouter(Protocol):
    """Injected policy for an optional component-specific backward pass."""

    def backward(
        self,
        *,
        accelerator: Any,
        total_loss: torch.Tensor,
        component_loss: torch.Tensor,
        component_weight: float,
        gradient_accumulation_steps: int,
    ) -> None: ...



class _VLATrainerIOMixin:
    def _save_portable_safetensors(self, output_dir: Path) -> None:
        """Gather one full FSDP state dict and publish it from global rank zero."""

        started = time.perf_counter()
        self.accelerator.wait_for_everyone()
        state_dict = self.accelerator.get_state_dict(self.model)
        save_error: Exception | None = None
        if self.is_world_process_zero():
            try:
                core = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
                runtime = self._checkpoint_precision_runtime()
                parameter_dtype = cast_parameter_state_dict(
                    core,
                    state_dict,
                    parameter_precision=runtime["parameter_precision"],
                    parameter_precision_overrides=runtime["parameter_precision_overrides"],
                )
                _save_pretrained_safetensors(
                    core,
                    state_dict,
                    output_dir,
                    max_shard_size=self.trainer_runtime_config.checkpoint_export_max_shard_size,
                    parameter_dtype=parameter_dtype,
                )
            except Exception as exc:  # Propagate failure to every rank below.
                logger.exception("Portable safetensors export failed for %s", output_dir)
                save_error = exc
        failed = torch.tensor(
            [1 if save_error is not None else 0],
            dtype=torch.int32,
            device=self.accelerator.device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(failed, src=0)
        del state_dict
        if int(failed.item()):
            if save_error is not None:
                raise RuntimeError(f"Portable safetensors export failed: {output_dir}") from save_error
            raise RuntimeError(f"Portable safetensors export failed on global rank zero: {output_dir}")
        self._broadcast_portable_config(output_dir)
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            logger.info(
                "Portable safetensors export completed for %s in %.1f seconds",
                output_dir,
                time.perf_counter() - started,
            )

    def _broadcast_portable_config(self, output_dir: Path) -> None:
        """Make the rank-zero save_pretrained config identical on every node."""

        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return
        config_path = output_dir / "config.json"
        primary_writer = self.is_world_process_zero()
        payload: list[bytes | None] = [None]
        error: OSError | None = None
        if primary_writer:
            try:
                payload[0] = config_path.read_bytes()
            except OSError as exc:
                error = exc
        torch.distributed.broadcast_object_list(
            payload,
            src=0,
            device=self.accelerator.device,
        )
        config_bytes = payload[0]
        if isinstance(config_bytes, bytes) and self.is_local_process_zero() and not primary_writer:
            try:
                with atomic_write_path(config_path) as temporary:
                    temporary.write_bytes(config_bytes)
            except OSError as exc:
                error = exc
        raise_checkpoint_publication_error(error, operation="Portable checkpoint config publication")
        if not isinstance(config_bytes, bytes):
            raise RuntimeError("Portable checkpoint config broadcast returned invalid data")

    def _save_parameter_ema_checkpoint(self, trial) -> None:
        if self.trainer_runtime_config.parameter_ema_decay is None:
            return
        self.accelerator.wait_for_everyone()
        if self._parameter_ema is None:
            raise RuntimeError("parameter EMA state is missing")
        run_dir = Path(self._get_output_dir(trial=trial))
        checkpoint_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        self._parameter_ema.save_shard(checkpoint_dir)
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            self._parameter_ema.save_metadata(checkpoint_dir, state_sidecars_present=True)
        self.accelerator.wait_for_everyone()

    def _load_optimizer_and_scheduler(self, checkpoint):
        if self._is_fsdp_runtime() and checkpoint is not None and (Path(checkpoint) / "optimizer_0").is_dir():
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_optimizer_state_dict,
                set_optimizer_state_dict,
            )
            from torch.distributed.fsdp import FullyShardedDataParallel

            # DCP fills an existing template. A fresh Adam state_dict is empty
            # and uses numeric IDs, so loading into it silently loses moments.
            # PyTorch initializes the template and maps states by parameter FQN.
            optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
            options = StateDictOptions(full_state_dict=False, cpu_offload=True)
            state = {"optimizer": get_optimizer_state_dict(self.model, optimizer, options=options)}
            planner = _fsdp1_optimizer_load_planner() if isinstance(self.model, FullyShardedDataParallel) else None
            dcp.load(state, checkpoint_id=Path(checkpoint) / "optimizer_0", planner=planner)
            set_optimizer_state_dict(self.model, optimizer, state["optimizer"], options=options)
            self.lr_scheduler.load_state_dict(
                torch.load(Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True)
            )
            return
        result = super()._load_optimizer_and_scheduler(checkpoint)
        if self._is_deepspeed_runtime():
            configure_deepspeed_engine_precision(
                self.model_wrapped,
                restored=checkpoint is not None,
                accelerator=self.accelerator,
            )
            if checkpoint is not None and self.accelerator.scaler is not None:
                if not (Path(checkpoint) / "scaler.pt").is_file():
                    raise ValueError("FP16 checkpoint is missing scaler.pt")
        return result

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        runtime = validate_training_checkpoint_precision(
            resume_from_checkpoint,
            compute_precision=self._resolved_training_precision.compute_precision,
            parameter_precision=self._resolved_training_precision.parameter_precision,
            optimizer_precision=self._resolved_training_precision.optimizer_precision,
            reduction_precision=self._resolved_training_precision.reduction_precision,
            parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
        )
        self._validate_checkpoint_shape_invariant_contract(
            resume_from_checkpoint,
            model=model,
        )
        checkpoint = Path(resume_from_checkpoint)
        core = self._unwrap_model(model if model is not None else self.model)
        needs_training_state = training_model_state_required(runtime)
        if needs_training_state and (self._is_fsdp_runtime() or self._is_deepspeed_runtime()):
            raise ValueError("Ordinary training model state cannot be mixed with DeepSpeed/FSDP state")
        if not needs_training_state and (checkpoint / TRAINING_MODEL_STATE_FILENAME).exists():
            raise ValueError("Unexpected training model state for the declared precision contract")
        if needs_training_state:
            trainer_state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
            global_step = int(trainer_state["global_step"])
            validate_training_model_state(
                checkpoint,
                runtime=runtime,
                global_step=global_step,
                model=core,
            )
        result = super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        if needs_training_state:
            restore_training_model_state(
                core,
                checkpoint,
                runtime=runtime,
                global_step=global_step,
            )
        if self.trainer_runtime_config.parameter_ema_decay is not None:
            if self._parameter_ema is None:
                raise RuntimeError("parameter EMA state is missing")
            checkpoint = Path(resume_from_checkpoint)
            try:
                expected_step = int(checkpoint.name.rsplit("-", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Cannot resolve EMA step from checkpoint name: {checkpoint}") from exc
            self._parameter_ema.load(checkpoint, expected_step=expected_step)
            self._parameter_ema_last_step = expected_step
        return result

    def _validate_checkpoint_shape_invariant_contract(self, checkpoint_path, *, model=None) -> None:
        """Reject a resume whose model-owned shape-invariant contract differs."""

        config_path = Path(checkpoint_path) / "config.json"
        if not config_path.is_file():
            return
        try:
            checkpoint_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot validate checkpoint model contract at {config_path}") from exc
        if not isinstance(checkpoint_config, dict):
            raise ValueError(f"Checkpoint config must be a JSON object: {config_path}")
        current_model = model or self.model
        contract_hook = getattr(current_model, "shape_invariant_checkpoint_contract", None)
        if not callable(contract_hook):
            current_model = getattr(current_model, "module", current_model)
            contract_hook = getattr(current_model, "shape_invariant_checkpoint_contract", None)
        if not callable(contract_hook):
            return
        checkpoint_contract = contract_hook(checkpoint_config)
        current_contract = contract_hook()
        if checkpoint_contract != current_contract:
            raise ValueError(
                "Checkpoint/current shape-invariant model contract mismatch: "
                f"checkpoint={checkpoint_contract!r}, current={current_contract!r}"
            )

    def _maybe_update_parameter_ema(self) -> None:
        if self._parameter_ema is None:
            return
        global_step = int(getattr(self.state, "global_step", 0))
        if global_step <= self._parameter_ema_last_step:
            return
        if global_step != self._parameter_ema_last_step + 1:
            raise RuntimeError(
                "parameter EMA must update exactly once per optimizer step: "
                f"last={self._parameter_ema_last_step}, current={global_step}"
            )
        self._parameter_ema.update(self._unwrap_model(self.model), step=global_step)
        self._parameter_ema_last_step = global_step

    def save_final_policy_model(self, output_dir: str | None = None) -> None:
        is_fsdp = (
            self._is_fsdp_runtime()
            if callable(getattr(self, "_is_fsdp_runtime", None))
            else bool(getattr(self, "is_fsdp_enabled", False))
        )
        is_deepspeed = (
            self._is_deepspeed_runtime()
            if callable(getattr(self, "_is_deepspeed_runtime", None))
            else bool(getattr(self, "is_deepspeed_enabled", False))
        )
        if self.trainer_runtime_config.parameter_ema_decay is None:
            if is_fsdp or is_deepspeed:
                self._save_portable_safetensors(Path(output_dir or self.args.output_dir))
            else:
                if not self._optimizer_parameters_promoted:
                    validate_model_parameter_precision(
                        self._unwrap_model(self.model),
                        parameter_precision=self.trainer_runtime_config.parameter_precision,
                        parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
                    )
                self.save_model(output_dir)
            return
        self.accelerator.wait_for_everyone()
        if self._parameter_ema is None:
            raise RuntimeError("parameter EMA state is missing")
        expected_step = int(getattr(self.state, "global_step", 0))
        if self._parameter_ema.step != expected_step:
            raise RuntimeError(
                f"final parameter EMA step mismatch: ema={self._parameter_ema.step}, trainer={expected_step}"
            )
        self._parameter_ema.copy_to(self._unwrap_model(self.model))
        self.accelerator.wait_for_everyone()
        if is_fsdp or is_deepspeed:
            root = Path(output_dir or self.args.output_dir)
            self._save_portable_safetensors(root)
        else:
            if not self._optimizer_parameters_promoted:
                validate_model_parameter_precision(
                    self._unwrap_model(self.model),
                    parameter_precision=self.trainer_runtime_config.parameter_precision,
                    parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
                )
            super().save_model(output_dir)
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            root = Path(output_dir or self.args.output_dir)
            self._parameter_ema.save_metadata(
                root,
                applied_to_final_policy=True,
                state_sidecars_present=False,
            )

    def _runtime_diagnostics(self, model, global_step: int) -> dict:
        core = self._unwrap_model(model)
        diagnostics_fn = getattr(core, "get_runtime_diagnostics", None)
        if diagnostics_fn is None:
            return {}
        try:
            return dict(diagnostics_fn(global_step=int(global_step)) or {})
        except Exception as exc:
            if self.is_world_process_zero() and not self._runtime_diagnostics_warned:
                logger.warning(f"[RUNTIME_DIAGNOSTICS] skipped model diagnostics: {exc}")
                self._runtime_diagnostics_warned = True
            return {}


    def _extract_named_losses(self, outputs):
        """Extract optional named losses for logs and routed backward.

        Returns (loss_action, loss_lm, loss_discrete_action,
        loss_discrete_action_weighted, has_discrete_action_loss).
        """
        zero = torch.zeros((), device=self.accelerator.device)
        loss_action = self._optional_scalar_loss(outputs, "loss_action")
        loss_lm = self._optional_scalar_loss(outputs, "loss_lm")
        loss_discrete_action = self._optional_scalar_loss(outputs, "loss_discrete_action")
        has_discrete_action_loss = loss_discrete_action is not None
        loss_discrete_action_weighted = self._optional_scalar_loss(
            outputs,
            "loss_discrete_action_weighted",
        )
        self._loss_vel_smooth = self._output_value(outputs, "loss_vel_smooth")
        self._loss_endpoint = self._output_value(outputs, "loss_endpoint")
        self._loss_heading = self._output_value(outputs, "loss_heading")
        self._loss_yaw_range = self._output_value(outputs, "loss_yaw_range")
        return (
            loss_action if loss_action is not None else zero,
            loss_lm if loss_lm is not None else zero,
            loss_discrete_action if loss_discrete_action is not None else zero,
            loss_discrete_action_weighted if loss_discrete_action_weighted is not None else zero,
            has_discrete_action_loss,
        )

    def _collect_step_diagnostics(
        self,
        model,
        batch,
        output,
        *,
        total_loss,
        loss_action,
        loss_lm,
        loss_discrete_action,
        loss_discrete_action_weighted,
        has_discrete_action_loss,
        action_loss_weight,
    ) -> dict:
        """收集训练诊断指标（grad norm / loss breakdown 等）。"""
        return self._training_diagnostics.collect(
            model=model,
            batch=batch,
            output=output,
            losses={
                "total_loss": total_loss,
                "action_loss": loss_action,
                "action_loss_weighted": loss_action * action_loss_weight,
                "lm_loss": loss_lm,
                "lm_loss_weighted": (loss_lm * float(self.loss_runtime_config.language_loss_weight)),
                "discrete_action_loss": loss_discrete_action if has_discrete_action_loss else None,
                "discrete_action_loss_weighted": loss_discrete_action_weighted,
                "objective_action_weight": action_loss_weight,
            },
            global_step=int(self.state.global_step),
            sync_gradients=bool(getattr(self.accelerator, "sync_gradients", True)),
            is_world_process_zero=bool(self.is_world_process_zero()),
            max_grad_norm=float(getattr(self.args, "max_grad_norm", 0.0) or 0.0),
        )

    def _store_step_metrics(
        self,
        model,
        *,
        outputs,
        total_loss,
        diagnostic_metrics,
    ) -> None:
        """Record scalar losses and explicitly declared model metrics."""
        self.current_metrics = {"total_loss": total_loss.detach()}
        names = {
            "loss_action": "action_loss",
            "loss_lm": "lm_loss",
            "loss_discrete_action": "discrete_action_loss",
        }
        items = outputs.items() if hasattr(outputs, "items") else ()
        for key, value in items:
            if not key.startswith(("loss_", "metric_")) or not isinstance(value, torch.Tensor):
                continue
            if value.numel() != 1:
                continue
            name = key.removeprefix("metric_") if key.startswith("metric_") else names.get(key, key)
            self.current_metrics[name] = value.detach()
        self.current_metrics.update(self._runtime_diagnostics(model, int(self.state.global_step)))
        if getattr(self, "_loss_vel_smooth", None) is not None:
            self.current_metrics["vel_smooth_loss"] = self._loss_vel_smooth.detach()
        if getattr(self, "_loss_endpoint", None) is not None:
            self.current_metrics["endpoint_loss"] = self._loss_endpoint.detach()
        if getattr(self, "_loss_heading", None) is not None:
            self.current_metrics["heading_loss"] = self._loss_heading.detach()
        if getattr(self, "_loss_yaw_range", None) is not None:
            self.current_metrics["yaw_range_loss"] = self._loss_yaw_range.detach()
        self.current_metrics.update(diagnostic_metrics)

    def _profile_step_enabled(self) -> bool:
        self._enactive_profile_call_idx += 1
        return (
            bool(getattr(self, "_enactive_profile_enabled", False))
            and self._enactive_profile_call_idx % self._enactive_profile_interval == 0
        )

    @staticmethod
    def _profile_grid_tokens(value) -> int | None:
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            return None
        if value.ndim < 2:
            return int(value.numel())
        return int(value.detach().to(dtype=torch.int64).prod(dim=-1).sum().item())

    def _write_step_profile(self, elapsed: float, inputs: dict[str, Any]) -> None:
        """Write one generic, model-independent training-step timing record."""
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        record: dict[str, Any] = {
            "timestamp": time.time(),
            "pid": os.getpid(),
            "rank": rank,
            "local_rank": local_rank,
            "global_step": int(getattr(self.state, "global_step", 0)),
            "call_index": self._enactive_profile_call_idx,
            "training_step_s": float(elapsed),
        }
        for value in inputs.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                record["batch"] = int(value.shape[0])
                break
        input_ids = inputs.get("input_ids")
        if isinstance(input_ids, torch.Tensor) and input_ids.ndim > 0:
            record["seq_len"] = int(input_ids.shape[-1])
        attention_mask = inputs.get("attention_mask")
        if isinstance(attention_mask, torch.Tensor):
            record["tokens"] = int(attention_mask.detach().sum().item())
        for key in (
            "image_grid_thw",
            "video_grid_thw",
            "visual_memory_video_grid_thw",
        ):
            grid_tokens = self._profile_grid_tokens(inputs.get(key))
            if grid_tokens is not None:
                record[f"{key}_tokens"] = grid_tokens

        path = self._enactive_profile_dir / f"rank_{rank:04d}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _record_step_outputs(self, model, inputs, outputs, total_loss: torch.Tensor) -> None:
        if self._uses_episode_adapter() and "sequence_valid_count" in outputs:
            totals = torch.stack(
                [
                    outputs[key].detach().double()
                    for key in ("sequence_loss_sum", "sequence_fm_sum", "sequence_kd_sum", "sequence_valid_count")
                ]
            )
            totals = self.accelerator.reduce(totals, reduction="sum")
            previous = getattr(self, "_episode_log_totals", None)
            self._episode_log_totals = totals if previous is None else previous + totals
        (
            loss_action,
            loss_lm,
            loss_discrete_action,
            loss_discrete_action_weighted,
            has_discrete_action_loss,
        ) = self._extract_named_losses(outputs)
        diagnostic_metrics = self._collect_step_diagnostics(
            model,
            inputs,
            outputs,
            total_loss=total_loss,
            loss_action=loss_action,
            loss_lm=loss_lm,
            loss_discrete_action=loss_discrete_action,
            loss_discrete_action_weighted=loss_discrete_action_weighted,
            has_discrete_action_loss=has_discrete_action_loss,
            action_loss_weight=float(self.loss_runtime_config.action_loss_weight),
        )
        self._store_step_metrics(
            model,
            outputs=outputs,
            total_loss=total_loss,
            diagnostic_metrics=diagnostic_metrics,
        )

    def _forward_adapter_step(self, model, step_inputs: dict[str, Any]):
        with self.compute_loss_context_manager():
            self._training_diagnostics.prepare_layer_hooks(model)
            self._training_diagnostics.begin_forward_capture(global_step=int(self.state.global_step))
            outputs = model(**step_inputs)
            total_loss = self._resolve_total_loss(outputs, step_inputs)
        return total_loss, outputs

