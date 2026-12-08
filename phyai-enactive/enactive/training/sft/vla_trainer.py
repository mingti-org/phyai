"""Unified trainer for every Enactive model family."""

import inspect
import json
import logging
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, Protocol

import numpy as np
import torch
from accelerate.utils import DistributedType
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, Trainer
from transformers.trainer_pt_utils import find_batch_size
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from enactive.core.checkpoint.metadata import build_training_precision_metadata
from enactive.core.checkpoint.training_model_state import (
    TRAINING_MODEL_STATE_FILENAME,
    save_training_model_state,
)
from enactive.core.checkpoint.publication import write_checkpoint_json
from enactive.core.checkpoint.schema import training_model_state_required
from enactive.core.checkpoint.training_lifecycle import (
    prepare_training_checkpoint_save,
    validate_training_checkpoint_precision,
)
from enactive.core.common.json_utils import atomic_write_text, to_jsonable
from enactive.core.common.model_serialization import skip_deepspeed_unwrap_for_plain_model
from enactive.core.config.precision import validate_deepspeed_precision
from enactive.core.config.optimizer import validate_optimizer_state_precision
from enactive.modeling.models.common.training_features import knowledge_insulation_enabled
from enactive.modeling.models.common.lm_statistics import LM_STATISTIC_KEYS
from enactive.training.sft.diagnostics import TrainingDiagnostics, understander_image_metadata
from enactive.training.sft.collator_deferred import prepare_deferred_collation
from enactive.training.sft.evaluation_loss import LMEvaluationAccumulator
from enactive.training.sft.optimizer_contract import create_contract_optimizer
from enactive.training.sft.parameter_ema import ParameterEMA
from enactive.core.common.dtype import resolve_parameter_dtype
from enactive.training.sft.precision import (
    cast_parameter_state_dict,
    resolve_training_precision,
    prepare_optimizer_parameter_precision,
    validate_accelerator_precision,
    validate_model_parameter_precision,
)
from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
from enactive.core.checkpoint.saving import (
    save_pretrained_safetensors,
)
from enactive.training.sft.vla_trainer_io import _VLATrainerIOMixin

logger = logging.getLogger(__name__)


_save_pretrained_safetensors = save_pretrained_safetensors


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



class VLACoTrainer(_VLATrainerIOMixin, Trainer):
    """Concrete Enactive trainer with optional component-loss gradient routing."""

    def __init__(
        self,
        *args,
        trainer_runtime_config: TrainerRuntimeConfig | None = None,
        loss_runtime_config: LossRuntimeConfig | None = None,
        model_forward_kwargs: dict[str, Any] | None = None,
        forward_step_key: str | None = None,
        filter_forward_inputs: bool = False,
        train_dataloader: DataLoader | None = None,
        eval_dataloader: DataLoader | None = None,
        gradient_router: GradientRouter | None = None,
        training_step_adapter=None,
        **kwargs,
    ):
        self.trainer_runtime_config = trainer_runtime_config or TrainerRuntimeConfig()
        self._cuda_graph_training_step = None
        self._cuda_graph_admission_group = None
        self._saving_resume_checkpoint = False
        self._last_observed_step = 0
        self.loss_runtime_config = loss_runtime_config or LossRuntimeConfig()
        self.model_forward_kwargs = dict(model_forward_kwargs or {})
        if "lm_valid_token_count_cpu" in self.model_forward_kwargs:
            raise ValueError("lm_valid_token_count_cpu is owned by each batch, not model_forward_kwargs")
        self.forward_step_key = forward_step_key
        self.filter_forward_inputs = bool(filter_forward_inputs)
        self._explicit_train_dataloader = train_dataloader
        self._explicit_eval_dataloader = eval_dataloader
        self._prepared_explicit_eval_dataloader = None
        self.gradient_router = gradient_router
        self.training_step_adapter = training_step_adapter
        if training_step_adapter is not None:
            if not callable(training_step_adapter) or not self._uses_episode_adapter():
                raise TypeError("training_step_adapter must declare the episode sequence contract")
            if gradient_router is not None:
                raise ValueError("Sequence training and gradient routing cannot be combined")
        self._flops_parameter_count = None
        self._optimizer_parameters_promoted = False
        self._resolved_training_precision = None
        training_args = kwargs.get("args")
        if training_args is None and len(args) > 1:
            training_args = args[1]
        model = kwargs.get("model")
        if model is None and args:
            model = args[0]
        ki_requires_unused_detection = bool(
            training_args is not None
            and model is not None
            and knowledge_insulation_enabled(getattr(model, "config", None))
        )
        if ki_requires_unused_detection:
            # An action-only microbatch intentionally leaves understander
            # parameters outside the backward graph. DDP must mark those
            # parameters ready instead of waiting for gradients that KI forbids.
            training_args.ddp_find_unused_parameters = True
        if self._uses_episode_adapter() and training_args is not None:
            # Fragment backward connects all trainable parameters, including
            # initial memory after a detach; dynamic unused detection conflicts.
            training_args.ddp_find_unused_parameters = False
            ki_requires_unused_detection = False
        unwrap_context = (
            nullcontext()
            if bool(getattr(training_args, "deepspeed", None))
            else skip_deepspeed_unwrap_for_plain_model()
        )
        with unwrap_context:
            super().__init__(*args, **kwargs)

        backend = getattr(self.model, "understander_backend", None)
        self._cpu_input_names = frozenset(getattr(backend, "cpu_input_names", ())) | frozenset(
            getattr(self.model, "cpu_input_names", ())
        )

        # Trainer still owns averaging the action loss over the actual GA window.
        # Enactive consumes num_items_in_batch only for the LM global-token mean.
        self.model_accepts_loss_kwargs = False
        self._computing_prediction_loss = False
        self._evaluation_lm_accumulator = None
        if self.args.use_legacy_prediction_loop:
            raise ValueError("Enactive evaluation requires use_legacy_prediction_loop=False")

        if ki_requires_unused_detection and self.is_world_process_zero():
            logger.info("Knowledge insulation enabled DDP unused-parameter detection")

        if self._uses_episode_adapter() and self.use_apex:
            raise ValueError("Episode sequence training does not support Apex")
        validate_model_parameter_precision(
            self.model,
            parameter_precision=self.trainer_runtime_config.parameter_precision,
            parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
        )
        precision = resolve_training_precision(
            self.trainer_runtime_config.compute_precision,
            self.trainer_runtime_config.parameter_precision,
            self.trainer_runtime_config.optimizer_precision,
            parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
            requested_reduction=self.trainer_runtime_config.reduction_precision,
            requested_export=self.trainer_runtime_config.export_precision,
        )
        self._resolved_training_precision = precision
        validate_model_compute_precision = getattr(self.model, "validate_compute_precision", None)
        if callable(validate_model_compute_precision):
            validate_model_compute_precision(precision.compute_precision)
        is_deepspeed = self._is_deepspeed_runtime()
        if is_deepspeed:
            validate_deepspeed_precision(
                precision.compute_precision,
                precision.parameter_precision,
                precision.optimizer_precision,
                self.trainer_runtime_config.parameter_precision_overrides,
                reduction_precision=precision.reduction_precision,
            )
        if not is_deepspeed:
            self._optimizer_parameters_promoted = prepare_optimizer_parameter_precision(
                self.model,
                parameter_precision=precision.parameter_precision,
                optimizer_precision=precision.optimizer_precision,
                parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
            )
            if self._optimizer_parameters_promoted and self.is_world_process_zero():
                logger.info(
                    "Optimizer/master parameters promoted to %s; portable exports remain %s",
                    precision.optimizer_precision,
                    precision.export_precision or precision.parameter_precision,
                )
        validate_accelerator_precision(self.accelerator, precision)

        parameter_precision = self.trainer_runtime_config.parameter_precision
        if self._is_fsdp_runtime():
            from enactive.training.sft.fsdp_precision import configure_fsdp_precision

            configure_fsdp_precision(
                self.accelerator.state.fsdp_plugin,
                compute_precision=precision.compute_precision,
                parameter_precision=parameter_precision,
                optimizer_precision=precision.optimizer_precision,
                reduction_precision=precision.reduction_precision,
                parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
            )
            if self.is_world_process_zero():
                policy = self.accelerator.state.fsdp_plugin.mixed_precision_policy
                logger.info(
                    "FSDP precision: compute=%s forward_parameters=%s reduce=%s",
                    precision.compute_precision.upper(),
                    policy.param_dtype,
                    policy.reduce_dtype,
                )
        elif not is_deepspeed and precision.reduction_precision != precision.optimizer_precision:
            raise ValueError(
                "Enactive's ordinary/DDP Trainer requires reduction_precision to match optimizer_precision; "
                "independent gradient reduction is supported by FSDP and compatible DeepSpeed paths"
            )
        if self.is_world_process_zero():
            logger.info(
                "Training precision: compute=%s load=%s optimizer=%s reduce=%s export=%s",
                precision.compute_precision,
                precision.parameter_precision,
                precision.optimizer_precision,
                precision.reduction_precision,
                precision.export_precision or "preserve parameter precision",
            )

        declared_inputs = getattr(self.model, "forward_input_names", None)
        self._forward_input_names = (
            set(declared_inputs)
            if declared_inputs is not None
            else {
                name
                for name, parameter in inspect.signature(self.model.forward).parameters.items()
                if name != "self"
                and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
        )
        if declared_inputs is not None and self.args.label_names is None:
            # Trainer cannot discover labels through a delegating **inputs
            # forward. Use the same declared contract as batch filtering so
            # validation still enters compute_loss and applies runtime weights.
            self.label_names = sorted(name for name in declared_inputs if "label" in name)
        declared_labels = getattr(self.model, "training_label_names", None)
        if declared_labels is not None and self.args.label_names is None:
            self.label_names = list(declared_labels)

        self.training_args = self.args
        self.current_metrics: dict[str, Any] = {}
        self._last_forward_context: tuple[dict[str, Any], Any, torch.Tensor] | None = None

        if self.gradient_router is not None and not self.loss_runtime_config.reweight_action_loss:
            raise ValueError("gradient_router requires reweight_action_loss=True")
        if self._is_deepspeed_runtime() and self.gradient_router is not None:
            raise ValueError(
                "Enactive's DeepSpeed integration does not implement per-loss gradient routing; "
                "the requested understander action-gradient policy cannot be applied. "
                "Use a supported training backend, or explicitly set "
                "understander_action_grad_last_n_layers=-1 to train without gradient routing."
            )

        self._enactive_profile_enabled = os.environ.get("ENACTIVE_PROFILE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._enactive_profile_interval = max(1, int(os.environ.get("ENACTIVE_PROFILE_INTERVAL", "10")))
        profile_root = Path(self.args.output_dir) / "training_diagnostics"
        self._enactive_profile_dir = Path(
            os.environ.get("ENACTIVE_PROFILE_DIR", str(profile_root / "step_profile"))
        )
        self._enactive_profile_call_idx = 0
        self._enactive_data_wait_profile_enabled = self._env_enabled("ENACTIVE_PROFILE_DATA_WAIT", "0")
        self._enactive_data_wait_profile_interval = max(
            1,
            int(os.environ.get("ENACTIVE_PROFILE_DATA_WAIT_INTERVAL", "1")),
        )
        self._enactive_data_wait_profile_dir = Path(
            os.environ.get("ENACTIVE_PROFILE_DATA_WAIT_DIR", str(profile_root / "data_wait"))
        )
        self._enactive_data_wait_call_idx = 0
        self._runtime_diagnostics_warned = False
        self._training_diagnostics = TrainingDiagnostics(self.trainer_runtime_config, self.training_args)
        self._parameter_ema: ParameterEMA | None = None
        self._parameter_ema_last_step = 0
        self._parameter_ema_decay = self.trainer_runtime_config.parameter_ema_decay
        if self._parameter_ema_decay is not None:
            if self._is_deepspeed_runtime():
                raise ValueError("device-sharded parameter EMA does not support DeepSpeed")
            if self._is_fsdp_runtime():
                if self.is_world_process_zero():
                    logger.info("Parameter EMA initialization deferred until FSDP has sharded original parameters")
            else:
                self._initialize_parameter_ema(fsdp_local_shards=False)
        if self._enactive_profile_enabled:
            self._enactive_profile_dir.mkdir(parents=True, exist_ok=True)
            if self.is_world_process_zero():
                logger.info(
                    "✓ ENACTIVE_PROFILE enabled: recording rank-local training_step timing every %d "
                    "micro-batches to %s",
                    self._enactive_profile_interval,
                    self._enactive_profile_dir,
                )
        if self._enactive_data_wait_profile_enabled:
            self._enactive_data_wait_profile_dir.mkdir(parents=True, exist_ok=True)
            if self.is_world_process_zero():
                logger.info(
                    "✓ ENACTIVE_PROFILE_DATA_WAIT enabled: writing rank-local timings every %d batches to %s",
                    self._enactive_data_wait_profile_interval,
                    self._enactive_data_wait_profile_dir,
                )
        if self._training_diagnostics.enabled and self.is_world_process_zero():
            logger.info(
                "✓ Enactive training diagnostics enabled: interval=%d, norm_interval=%d, output=%s",
                self._training_diagnostics.interval,
                self._training_diagnostics.norm_interval,
                self._training_diagnostics.output_dir,
            )

    @staticmethod
    def _unwrap_model(model: Any) -> Any:
        return getattr(model, "module", model)

    def _is_deepspeed_runtime(self) -> bool:
        distributed_type = str(getattr(self.accelerator, "distributed_type", "")).upper()
        return bool(getattr(self, "is_deepspeed_enabled", False)) or distributed_type.endswith("DEEPSPEED")

    def _is_fsdp_runtime(self) -> bool:
        distributed_type = str(getattr(self.accelerator, "distributed_type", "")).upper()
        return bool(getattr(self, "is_fsdp_enabled", False)) or distributed_type.endswith("FSDP")

    def _checkpoint_precision_runtime(self) -> dict[str, Any]:
        return build_training_precision_metadata(self.trainer_runtime_config)

    def _save(self, output_dir: str | Path | None = None, state_dict: dict | None = None) -> Any:
        """Persist portable full weights; native sharded resume bypasses this hook."""
        core = self._unwrap_model(self.model)
        config = getattr(core, "config", None)
        original_dtype = getattr(config, "dtype", None) if config is not None else None
        if state_dict is None:
            state_dict = self.model.state_dict()
        training_state = state_dict
        state_dict = dict(training_state)
        runtime = self._checkpoint_precision_runtime()
        # Trainer passes gathered FSDP/ZeRO weights here too. Only ZeRO's
        # explicit empty dummy save lacks full parameters; its native writer
        # runs separately after Trainer removes that placeholder.
        if state_dict or not self._is_deepspeed_runtime():
            cast_parameter_state_dict(
                core,
                state_dict,
                parameter_precision=runtime["parameter_precision"],
                parameter_precision_overrides=runtime["parameter_precision_overrides"],
            )
        root = Path(output_dir or self.args.output_dir)
        try:
            result = super()._save(output_dir, state_dict=state_dict)
            config_path = root / "config.json"
            if config is not None and config_path.is_file():
                payload = json.loads(config_path.read_text(encoding="utf-8"))
                payload["dtype"] = str(
                    resolve_parameter_dtype(
                        runtime["parameter_precision"],
                    )
                ).removeprefix("torch.")
                write_checkpoint_json(config_path, payload, sort_keys=True)
            if self._saving_resume_checkpoint and not (self._is_fsdp_runtime() or self._is_deepspeed_runtime()):
                if any(state_dict[name].dtype != value.dtype for name, value in training_state.items()):
                    save_training_model_state(core, root, runtime=runtime, global_step=self.state.global_step)
                else:
                    (root / TRAINING_MODEL_STATE_FILENAME).unlink(missing_ok=True)
            return result
        finally:
            if config is not None:
                config.dtype = original_dtype

    def _initialize_parameter_ema(self, *, fsdp_local_shards: bool) -> None:
        if self._parameter_ema is not None or self._parameter_ema_decay is None:
            return
        self._parameter_ema = ParameterEMA(
            self._unwrap_model(self.model),
            decay=float(self._parameter_ema_decay),
            rank=int(self.accelerator.process_index),
            world_size=int(self.accelerator.num_processes),
            fsdp_local_shards=fsdp_local_shards,
        )
        if self.is_world_process_zero():
            shard_numel = self._parameter_ema.shard_numel_by_rank
            logger.info(
                "Parameter EMA enabled on model devices: decay=%s accumulator_dtype=float32 "
                "layout=%s world_size=%d shard_numel_min=%d shard_numel_max=%d",
                self._parameter_ema_decay,
                "fsdp_local_shard" if fsdp_local_shards else "whole_parameter_owner",
                self._parameter_ema.world_size,
                min(shard_numel),
                max(shard_numel),
            )

    def _ensure_parameter_ema_after_optimizer(self) -> None:
        if self._parameter_ema_decay is None or self._parameter_ema is not None:
            return
        if not self._is_fsdp_runtime():
            self._initialize_parameter_ema(fsdp_local_shards=False)
            return
        self._initialize_parameter_ema(fsdp_local_shards=True)

    def create_optimizer(self):
        precision = getattr(self, "_resolved_training_precision", None)
        is_deepspeed = self._is_deepspeed_runtime()
        if precision is not None:
            validate_optimizer_state_precision(
                self.trainer_runtime_config.optimizer_contract,
                self.args.optim,
                precision.optimizer_precision,
            )
        if precision is not None and not is_deepspeed:
            mismatched = sorted(
                {
                    str(parameter.dtype)
                    for parameter in self.model.parameters()
                    if parameter.requires_grad and parameter.dtype != precision.optimizer_dtype
                }
            )
            if mismatched:
                raise RuntimeError(
                    "Trainable optimizer-facing parameters do not match runtime.optimizer_precision: "
                    f"expected={precision.optimizer_dtype}, observed={mismatched}"
                )
        if self.optimizer is None:
            self.optimizer = create_contract_optimizer(
                self.trainer_runtime_config.optimizer_contract,
                model=self.model,
                args=self.args,
            )
        if self.optimizer is None:
            self.optimizer = super().create_optimizer()
        self._ensure_parameter_ema_after_optimizer()
        return self.optimizer

    @staticmethod
    def _env_enabled(name: str, default: str = "1") -> bool:
        value = os.environ.get(name, default).strip().lower()
        return value not in ("0", "false", "no", "off")

    def _wrap_model(self, model, training=True, dataloader=None):
        enable_static_graph = (
            training
            and bool(getattr(self.trainer_runtime_config, "enable_ddp_static_graph", False))
            and self._env_enabled("ENACTIVE_DDP_STATIC_GRAPH", "1")
        )
        enable_gradient_as_bucket_view = training and bool(
            getattr(
                self.trainer_runtime_config,
                "enable_ddp_gradient_as_bucket_view",
                False,
            )
        )
        wrapped = super()._wrap_model(model, training=training, dataloader=dataloader)

        # ``Trainer._wrap_model`` creates/replaces Accelerate's DDP kwargs
        # handler.  Apply runtime flags after that call so they are not lost;
        # in particular, gradient_as_bucket_view is independent of static_graph
        # and must also work when gradient accumulation disables static graphs.
        ddp_handler = getattr(getattr(self, "accelerator", None), "ddp_handler", None)
        if enable_static_graph and ddp_handler is not None and hasattr(ddp_handler, "static_graph"):
            ddp_handler.static_graph = True
        if (
            enable_gradient_as_bucket_view
            and ddp_handler is not None
            and hasattr(ddp_handler, "gradient_as_bucket_view")
        ):
            ddp_handler.gradient_as_bucket_view = True
        if not enable_static_graph:
            if enable_gradient_as_bucket_view and self.is_world_process_zero():
                logger.info("✓ DDP gradient_as_bucket_view enabled")
            return wrapped

        static_graph_enabled = False
        ddp_handler = getattr(getattr(self, "accelerator", None), "ddp_handler", None)
        if ddp_handler is not None and hasattr(ddp_handler, "static_graph"):
            ddp_handler.static_graph = True
            static_graph_enabled = True

        if hasattr(wrapped, "_set_static_graph") and not bool(getattr(wrapped, "static_graph", False)):
            wrapped._set_static_graph()
            static_graph_enabled = True

        if static_graph_enabled and self.is_world_process_zero():
            logger.info("✓ DDP static_graph enabled for shared/checkpointed Enactive graph")
        if enable_gradient_as_bucket_view and self.is_world_process_zero():
            logger.info("✓ DDP gradient_as_bucket_view enabled")

        return wrapped

    def _uses_episode_adapter(self):
        return bool(getattr(getattr(self, "training_step_adapter", None), "is_episode_sequence", False))

    def _align_episode_batch(self, inputs):
        """Align collective calls, not valid counts, across variable-length ranks."""
        payload = dict(inputs)
        local_t = len(payload["sequence_steps"])
        max_t = torch.tensor(local_t, device=self.accelerator.device, dtype=torch.long)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(max_t, op=torch.distributed.ReduceOp.MAX)
        extra = int(max_t.item()) - local_t
        if extra:
            for name in ("sequence_steps", "teacher_sequence_steps"):
                if name in payload:
                    payload[name] = list(payload[name]) + [payload[name][-1]] * extra
            for name in ("step_mask", "action_loss_mask"):
                payload[name] = torch.nn.functional.pad(payload[name], (0, extra), value=False)
            for name in ("sequence_noise", "sequence_time"):
                value = payload.get(name)
                if isinstance(value, torch.Tensor):
                    payload[name] = torch.cat(
                        (
                            value,
                            value[:, -1:].expand(
                                -1,
                                extra,
                                *value.shape[2:],
                            ),
                        ),
                        dim=1,
                    )
                elif isinstance(value, (list, tuple)):
                    payload[name] = list(value) + [value[-1]] * extra
        return payload

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """Fetch one GA window and count its LM targets across data-parallel ranks."""
        started = time.perf_counter() if self._enactive_data_wait_profile_enabled else None
        batch_samples, num_items_in_batch = super().get_batch_samples(
            epoch_iterator,
            num_batches,
            device,
        )
        if self._enactive_data_wait_profile_enabled:
            elapsed = time.perf_counter() - started
            self._enactive_data_wait_call_idx += 1
        if (
            self._enactive_data_wait_profile_enabled
            and self._enactive_data_wait_call_idx % self._enactive_data_wait_profile_interval == 0
        ):
            rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            record = {
                "timestamp": time.time(),
                "pid": os.getpid(),
                "rank": rank,
                "local_rank": local_rank,
                "global_step": int(getattr(self.state, "global_step", 0)),
                "call_index": self._enactive_data_wait_call_idx,
                "requested_batches": int(num_batches),
                "returned_batches": len(batch_samples),
                "get_batch_samples_s": elapsed,
            }
            path = self._enactive_data_wait_profile_dir / f"rank_{rank:04d}.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

        if batch_samples and self._uses_episode_adapter():
            local_count = sum(int(batch["step_mask"].sum()) for batch in batch_samples)
            count = self.accelerator.reduce(
                torch.tensor(local_count, device=device, dtype=torch.long),
                reduction="sum",
            )
            if count.item() <= 0:
                raise ValueError("empty episode update cannot perform optimizer.step")
            aligned = []
            for batch in batch_samples:
                batch = self._align_episode_batch(batch)
                batch["sequence_global_valid_count"] = int(count.item())
                aligned.append(batch)
            return aligned, None
        if not batch_samples or not self._language_loss_enabled():
            return batch_samples, num_items_in_batch
        # Deferred processors must produce labels before the GA-wide token
        # denominator is known. Keep these prepared microbatches for their
        # forward passes; image processing never runs twice or returns to CPU.
        batch_samples = [
            prepare_deferred_collation(batch, collator=getattr(self, "data_collator", None), device=device)
            for batch in batch_samples
        ]
        # Cache a host scalar for each exact count; the model independently
        # reports its final count. Existing CPU label batches remain on CPU.
        for batch in batch_samples:
            batch["lm_valid_token_count_cpu"] = int(self._count_lm_valid_tokens(batch).item())
        local_count = torch.tensor(
            sum(batch["lm_valid_token_count_cpu"] for batch in batch_samples),
            device=device,
            dtype=torch.long,
        )
        num_items_in_batch = self.accelerator.reduce(local_count, reduction="sum")
        return batch_samples, num_items_in_batch

    def _language_loss_enabled(self) -> bool:
        loss_config = getattr(self, "loss_runtime_config", None)
        if loss_config is None or float(loss_config.language_loss_weight) == 0.0:
            return False
        return bool(getattr(self, "model_forward_kwargs", {}).get("compute_lm_loss", False))

    def _count_lm_valid_tokens(self, batch: dict[str, Any]) -> torch.Tensor:
        counter = getattr(self.model, "count_lm_valid_tokens", None)
        if not callable(counter):
            raise TypeError(f"{type(self.model).__name__} must implement count_lm_valid_tokens()")
        count = counter(self._model_inputs(batch, apply_model_runtime=False))
        if not isinstance(count, torch.Tensor) or count.numel() != 1:
            raise TypeError("model.count_lm_valid_tokens() must return one scalar tensor")
        return count.detach().to(dtype=torch.long)

    def _validate_ddp_checkpoint_before_save(self, model) -> None:
        callback_handler = getattr(self, "callback_handler", None)
        callbacks = getattr(callback_handler, "callbacks", []) if callback_handler is not None else []
        for callback in callbacks:
            validate = getattr(callback, "validate_model_consistency", None)
            if callable(validate):
                validate(self.args, self.state, model)

    def _save_checkpoint(self, model, trial):
        self._close_cuda_graph_training_step()
        run_dir = Path(self._get_output_dir(trial=trial))
        checkpoint_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        if self.args.should_save:
            prepare_training_checkpoint_save(checkpoint_dir)
        self._validate_ddp_checkpoint_before_save(model)
        self._save_parameter_ema_checkpoint(trial)
        self._saving_resume_checkpoint = not self.args.save_only_model
        try:
            result = super()._save_checkpoint(model, trial)
        finally:
            self._saving_resume_checkpoint = False
        if self.trainer_runtime_config.checkpoint_export_safetensors:
            self._save_portable_safetensors(checkpoint_dir)
        return result

    def _maybe_release_cuda_cache_before_log(self) -> bool:
        """Release free PyTorch blocks before Trainer starts NCCL logging.

        This runs after ``training_step`` and the optimizer step, when activation
        references have gone out of scope. It is intentionally limited to
        log/save/eval boundaries instead of synchronizing every training step.
        """
        if not bool(getattr(self.trainer_runtime_config, "empty_cuda_cache_before_log", False)):
            return False
        if not torch.cuda.is_available():
            return False
        control = getattr(self, "control", None)
        if control is None or not any(
            bool(getattr(control, name, False)) for name in ("should_log", "should_save", "should_evaluate")
        ):
            return False
        torch.cuda.empty_cache()
        return True

    def _notify_training_observers(self, event: str, **kwargs: Any) -> None:
        """Notify optional read-only callbacks without delegating training control."""
        for callback in self.callback_handler.callbacks:
            observer = getattr(callback, event, None)
            if callable(observer):
                observer(self.args, self.state, self.control, trainer=self, **kwargs)

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, *args, **kwargs):
        self._maybe_update_parameter_ema()
        step = int(self.state.global_step)
        if step > self._last_observed_step:
            self._notify_training_observers("on_update_end", model=model, grad_norm=grad_norm)
            self._last_observed_step = step
        self._maybe_release_cuda_cache_before_log()
        return super()._maybe_log_save_evaluate(tr_loss, grad_norm, model, *args, **kwargs)

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        """
        Override log to inject custom metrics into the logs (and thus the progress bar).
        """
        if hasattr(self, "current_metrics") and self.current_metrics:
            # Convert tensors to floats only when logging to avoid sync overhead in training loop
            metrics = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in self.current_metrics.items()}
            logs.update(metrics)

        episode_totals = getattr(self, "_episode_log_totals", None)
        if episode_totals is not None and not any(key.startswith("eval_") for key in logs):
            denominator = episode_totals[3].clamp_min(1)
            for name, value in zip(("total_loss", "action_loss", "loss_distillation"), episode_totals[:3]):
                logs[name] = float((value / denominator).item())
            if "loss" in logs:
                logs["loss"] = logs["total_loss"]
            logs["valid_timesteps"] = int(episode_totals[3].item())
            self._episode_log_totals = None

        self._training_diagnostics.record_trainer_metrics(
            logs=logs,
            global_step=int(self.state.global_step),
            max_grad_norm=float(self.args.max_grad_norm or 0.0),
            is_world_process_zero=bool(self.is_world_process_zero()),
        )

        super().log(logs, *args, **kwargs)

    def floating_point_ops(self, inputs):
        # Cache only HF's invariant parameter count, not its batch-dependent
        # token estimate. Model-specific estimators retain their own contract.
        estimator = getattr(self.model, "floating_point_ops", None)
        if getattr(estimator, "__func__", None) is not PreTrainedModel.floating_point_ops:
            return super().floating_point_ops(inputs)
        if self._flops_parameter_count is None:
            self._flops_parameter_count = self.model.num_parameters(exclude_embeddings=True)
        return 6 * self.model.estimate_tokens(inputs) * self._flops_parameter_count

    def train(self, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None):
        if resume_from_checkpoint and self._is_deepspeed_runtime():
            # HF restores the ZeRO engine before its optimizer-loading hook.
            # Admit its checkpoint before entering that native restore path.
            if resume_from_checkpoint is True:
                from transformers.trainer_utils import get_last_checkpoint

                resume_from_checkpoint = get_last_checkpoint(self.args.output_dir)
                if resume_from_checkpoint is None:
                    raise ValueError(f"No valid checkpoint found in output directory ({self.args.output_dir})")
            checkpoint_runtime = validate_training_checkpoint_precision(
                resume_from_checkpoint,
                compute_precision=self._resolved_training_precision.compute_precision,
                parameter_precision=self._resolved_training_precision.parameter_precision,
                optimizer_precision=self._resolved_training_precision.optimizer_precision,
                reduction_precision=self._resolved_training_precision.reduction_precision,
                parameter_precision_overrides=self.trainer_runtime_config.parameter_precision_overrides,
            )
            if training_model_state_required(checkpoint_runtime):
                raise ValueError("Ordinary training model state cannot be mixed with DeepSpeed state")
            self._validate_checkpoint_shape_invariant_contract(resume_from_checkpoint)
        # Count invariant FLOPs parameters afresh after model initialization/resume.
        self._flops_parameter_count = None
        self._last_observed_step = 0
        try:
            return super().train(
                resume_from_checkpoint=resume_from_checkpoint,
                trial=trial,
                ignore_keys_for_eval=ignore_keys_for_eval,
            )
        finally:
            try:
                self._close_cuda_graph_training_step()
            finally:
                group = getattr(self, "_cuda_graph_admission_group", None)
                if group is not None:
                    self._cuda_graph_admission_group = None
                    torch.distributed.destroy_process_group(group)

    def evaluate(self, *args, **kwargs):
        self._close_cuda_graph_training_step()
        return super().evaluate(*args, **kwargs)

    def _close_cuda_graph_training_step(self):
        execution = self._cuda_graph_training_step
        if execution is not None:
            self._cuda_graph_training_step = None
            execution.close()

    def _use_cuda_graph_training_step(self, inputs, *, profile_enabled: bool) -> bool:
        """Agree on eager dispatch before any rank enters graph-specific collectives."""
        if self.trainer_runtime_config.cuda_graph_prefix_length is None:
            return False
        batch_size = find_batch_size(inputs)
        eager = (
            profile_enabled
            or self.accelerator.gradient_state.end_of_dataloader
            or self._training_diagnostics.needs_layer_forward(int(self.state.global_step))
            or (batch_size is not None and batch_size < self._train_batch_size)
        )
        if torch.distributed.is_initialized():
            if self._cuda_graph_admission_group is None:
                self._cuda_graph_admission_group = torch.distributed.new_group(backend="gloo")
            vote = torch.tensor(int(eager), dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MAX, group=self._cuda_graph_admission_group,
            )
            eager = bool(vote.item())
        if eager:
            self._close_cuda_graph_training_step()
        return not eager

    def _run_cuda_graph_training_step(self, model, inputs, num_items_in_batch):
        if (
            self._uses_episode_adapter()
            or self.gradient_router is not None
            or int(self.args.gradient_accumulation_steps) != 1
            or num_items_in_batch is not None
        ):
            raise ValueError("CUDA Graph training requires a single action-loss microstep")
        if self._cuda_graph_training_step is None:
            from enactive.training.sft.cuda_graph import CudaGraphTrainingStep

            self._cuda_graph_training_step = CudaGraphTrainingStep(
                self, model, self.trainer_runtime_config.cuda_graph_prefix_length,
                admission_group=self._cuda_graph_admission_group,
            )
        return self._cuda_graph_training_step.run(self, inputs)

    def _prepare_inputs(self, inputs):
        if self._uses_episode_adapter() and "sequence_steps" in inputs:
            # Transfer only the current timestep, keeping full episodes on CPU.
            return dict(inputs)
        inputs = prepare_deferred_collation(inputs, collator=getattr(self, "data_collator", None), device=self.args.device)
        model = getattr(self, "model", None)
        prepare_cpu = getattr(model, "prepare_cpu_training_inputs", None)
        if (
            getattr(model, "training", False)
            and callable(prepare_cpu)
            # An explicit forward override remains authoritative, including None.
            and "position_ids" not in self.model_forward_kwargs
        ):
            additions = prepare_cpu(self._model_inputs(inputs, apply_model_runtime=False))
            if additions:
                inputs = {**inputs, **additions}
        # Retain explicitly model/backend-owned CPU inputs. All other
        # inputs still use Trainer's recursive transfer and precision policy.
        cpu_layout = {
            key: value
            for key, value in inputs.items()
            if key in self._cpu_input_names and isinstance(value, torch.Tensor) and value.device.type == "cpu"
        }
        prepared = super()._prepare_inputs({key: value for key, value in inputs.items() if key not in cpu_layout})
        prepared.update(cpu_layout)
        return prepared

    def _prepare_input(self, data):
        # Keep native recursion and precision conversion. Only CPU -> CUDA
        # leaves change host scheduling; copies and consumers share the stream.
        if isinstance(data, torch.Tensor) and data.device.type == "cpu" and self.args.device.type == "cuda":
            kwargs = {"device": self.args.device, "non_blocking": True}
            if self.is_deepspeed_enabled and (torch.is_floating_point(data) or torch.is_complex(data)):
                kwargs["dtype"] = self.accelerator.state.deepspeed_plugin.hf_ds_config.dtype()
            return data.to(**kwargs)
        return super()._prepare_input(data)

    def get_train_dataloader(self) -> DataLoader:
        if self._explicit_train_dataloader is not None:
            return self._explicit_train_dataloader
        return super().get_train_dataloader()

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        if self._explicit_eval_dataloader is not None and (eval_dataset is None or eval_dataset is self.eval_dataset):
            # Validation needs native rank sharding and end-of-dataloader state
            # so gather_for_metrics can remove padded duplicates exactly once.
            if self._prepared_explicit_eval_dataloader is None:
                self._prepared_explicit_eval_dataloader = self.accelerator.prepare_data_loader(
                    self._explicit_eval_dataloader,
                )
            return self._prepared_explicit_eval_dataloader
        return super().get_eval_dataloader(eval_dataset)

    def _model_inputs(
        self,
        inputs: dict[str, Any],
        *,
        apply_model_runtime: bool = True,
        apply_forward_filter: bool = True,
    ) -> dict[str, Any]:
        if apply_forward_filter and self.filter_forward_inputs:
            payload = {key: value for key, value in inputs.items() if key in self._forward_input_names}
        else:
            payload = dict(inputs)
        payload.update(self.model_forward_kwargs)
        payload.pop("understander_image_metadata", None)
        payload.pop("lm_valid_token_count_cpu", None)
        if self.forward_step_key is not None:
            payload[self.forward_step_key] = int(getattr(self.state, "global_step", 0))
        model_input_runtime = getattr(self.model, "adapt_model_inputs", None)
        if apply_model_runtime and callable(model_input_runtime):
            payload = model_input_runtime(
                payload,
                training=bool(self.model.training),
                image_training_augmentation=self.trainer_runtime_config.image_training_augmentation,
            )
            if not isinstance(payload, dict):
                raise TypeError("model.adapt_model_inputs() must return a batch dict")
        return payload

    @staticmethod
    def _output_value(outputs, key: str):
        return outputs.get(key) if hasattr(outputs, "get") else getattr(outputs, key, None)

    def _scalar_loss(self, value, *, name: str) -> torch.Tensor:
        if value is None:
            raise ValueError(f"model.forward did not return required {name!r}")
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, device=self.accelerator.device, dtype=torch.float32)
        return value if value.ndim == 0 else value.mean()

    def _resolve_total_loss(
        self,
        outputs,
        inputs,
        *,
        num_items_in_batch=None,
        for_prediction: bool = False,
    ) -> torch.Tensor:
        total_loss = self._scalar_loss(self._output_value(outputs, "loss"), name="loss")
        representation_loss = self._optional_scalar_loss(outputs, "loss_representation")
        representation_weight = float(self.loss_runtime_config.representation_loss_weight)
        if representation_loss is not None:
            total_loss = total_loss + (representation_weight - 1.0) * representation_loss
        elif representation_weight > 0:
            raise ValueError("Representation objective requires model.forward loss_representation")
        language_loss = self._optional_scalar_loss(outputs, "loss_lm")
        if language_loss is None:
            if for_prediction and self._evaluation_lm_accumulator is not None and self._language_loss_enabled():
                raise ValueError("LM evaluation was enabled but model.forward returned no loss_lm")
            if num_items_in_batch is not None:
                raise ValueError("LM token count was provided but model.forward returned no loss_lm")
            if not self.loss_runtime_config.reweight_action_loss:
                return total_loss
            action_loss = self._scalar_loss(
                self._output_value(outputs, "loss_action"),
                name="loss_action",
            )
            weight = float(self.loss_runtime_config.action_loss_weight)
            return total_loss + (weight - 1.0) * action_loss

        language_loss_sum = self._optional_scalar_loss(outputs, "loss_lm_sum")
        language_token_count = self._output_value(outputs, "lm_valid_token_count")
        if language_loss_sum is None or language_token_count is None:
            raise ValueError("LM training requires model.forward to return loss_lm_sum and lm_valid_token_count")
        if num_items_in_batch is None and not for_prediction:
            raise ValueError("LM training requires the global valid-token count for the GA window")

        total_loss = total_loss - language_loss
        if not self.loss_runtime_config.reweight_action_loss:
            language_weight = 1.0
        else:
            action_loss = self._scalar_loss(
                self._output_value(outputs, "loss_action"),
                name="loss_action",
            )
            weight = float(self.loss_runtime_config.action_loss_weight)
            total_loss = total_loss + (weight - 1.0) * action_loss
            language_weight = float(self.loss_runtime_config.language_loss_weight)

        local_count = torch.as_tensor(language_token_count, device=language_loss_sum.device)
        expected_local_count = inputs.get("lm_valid_token_count_cpu")
        if expected_local_count is None:
            expected_local_count = int(self._count_lm_valid_tokens(inputs).item())
        forward_count = int(local_count.item())
        if forward_count != expected_local_count:
            raise RuntimeError(
                "LM valid-token count changed between Trainer pre-count and model forward: "
                f"pre_count={expected_local_count}, forward_count={forward_count}"
            )
        if for_prediction:
            if self._evaluation_lm_accumulator is not None:
                self._evaluation_lm_accumulator.update(
                    outputs,
                    non_lm_loss=total_loss,
                    token_count=local_count,
                    batch_size=find_batch_size(inputs),
                )
            # Direct prediction_step still returns its batch loss; the evaluation
            # loop replaces the dataset metric with the exact global token mean.
            language_mean = language_loss_sum / local_count.to(
                dtype=language_loss_sum.dtype,
            ).clamp_min(1.0)
            return total_loss + language_weight * language_mean

        global_count = torch.as_tensor(
            num_items_in_batch,
            device=language_loss_sum.device,
            dtype=language_loss_sum.dtype,
        )
        accumulation_window = int(
            getattr(
                self,
                "current_gradient_accumulation_steps",
                getattr(self.args, "gradient_accumulation_steps", 1),
            )
        )
        world_size = int(getattr(self.accelerator, "num_processes", 1))
        scaled_language_loss = language_loss_sum * float(world_size * accumulation_window) / global_count.clamp_min(1.0)
        return total_loss + language_weight * scaled_language_loss

    def evaluation_loop(
        self,
        dataloader,
        description,
        prediction_loss_only=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        episode_previous = getattr(self, "_episode_eval_totals", None)
        if self._uses_episode_adapter():
            self._episode_eval_totals = torch.zeros(4, device=self.accelerator.device, dtype=torch.float64)
        accumulator = LMEvaluationAccumulator(self.accelerator)
        previous = self._evaluation_lm_accumulator
        self._evaluation_lm_accumulator = accumulator
        try:
            output = super().evaluation_loop(
                dataloader,
                description,
                prediction_loss_only,
                ignore_keys,
                metric_key_prefix,
            )
            language_weight = (
                float(self.loss_runtime_config.language_loss_weight)
                if self.loss_runtime_config.reweight_action_loss
                else 1.0
            )
            output.metrics.update(accumulator.metrics(prefix=metric_key_prefix, language_weight=language_weight))
            if self._uses_episode_adapter():
                # gather_for_metrics already returned deduplicated global rows.
                totals = self._episode_eval_totals
                den = totals[3].clamp_min(1)
                for name, value in zip(("loss", "fm_loss", "kd_loss"), totals[:3]):
                    output.metrics[f"{metric_key_prefix}_{name}"] = float((value / den).item())
            return output
        finally:
            self._episode_eval_totals = episode_previous
            self._evaluation_lm_accumulator = previous

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Keep validation loss separate from training's global GA denominator."""
        if self._uses_episode_adapter() and "sequence_steps" in inputs:
            model.eval()
            payload = self._align_episode_batch(inputs)
            payload.update(self.model_forward_kwargs)
            payload.pop("sequence_global_valid_count", None)
            outputs = self.training_step_adapter.evaluate(
                model=model,
                inputs=payload,
                prepare_step=self._prepare_inputs,
                forward_step=lambda step: self._forward_adapter_step(model, step),
                teacher_forward=self._episode_teacher_forward,
            )
            if getattr(self, "_episode_eval_totals", None) is not None:
                rows = self.accelerator.gather_for_metrics(outputs["sequence_episode_statistics"])
                self._episode_eval_totals += rows.double().sum(dim=0)
            return outputs["loss"].detach(), None, None
        previous = self._computing_prediction_loss
        self._computing_prediction_loss = True
        try:
            # Trainer decides whether labels exist before _prepare_inputs.
            inputs = prepare_deferred_collation(inputs, collator=getattr(self, "data_collator", None), device=self.args.device)
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        finally:
            self._computing_prediction_loss = previous

    @contextmanager
    def compute_loss_context_manager(self) -> Iterator[None]:
        """Apply runtime compute precision to wrapped models and independent teachers."""
        with super().compute_loss_context_manager(), self._resolved_training_precision.autocast(self.accelerator):
            yield

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        if not isinstance(inputs, dict):
            raise TypeError(f"VLACoTrainer expects a batch dict, got {type(inputs).__name__}")
        model_inputs = self._model_inputs(inputs)
        if (
            self._computing_prediction_loss
            and self._evaluation_lm_accumulator is not None
            and self._language_loss_enabled()
        ):
            model_inputs["return_lm_statistics"] = True
        if not self._computing_prediction_loss:
            self._training_diagnostics.prepare_layer_hooks(model)
            self._training_diagnostics.begin_forward_capture(global_step=int(self.state.global_step))
        outputs = model(**model_inputs)
        if self._computing_prediction_loss:
            loss = self._resolve_total_loss(outputs, inputs, for_prediction=True)
            if return_outputs:
                outputs = {key: value for key, value in outputs.items() if key not in LM_STATISTIC_KEYS}
            return (loss, outputs) if return_outputs else loss
        loss = self._resolve_total_loss(
            outputs,
            inputs,
            num_items_in_batch=num_items_in_batch,
        )
        self._last_forward_context = (inputs, outputs, loss)
        self._training_diagnostics.prepare_grad_coverage_hooks(model)
        return (loss, outputs) if return_outputs else loss

    def _optional_scalar_loss(self, outputs, key: str) -> torch.Tensor | None:
        value = self._output_value(outputs, key)
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, device=self.accelerator.device, dtype=torch.float32)
        return value if value.ndim == 0 else value.mean()

    def _episode_teacher_forward(self, teacher, inputs, *, noise, time):
        teacher.eval()
        inputs = prepare_deferred_collation(
            inputs, collator=getattr(self, "data_collator", None), device=self.accelerator.device
        )
        declared_inputs = getattr(teacher, "forward_input_names", None)
        inputs = {key: value for key, value in inputs.items() if declared_inputs is None or key in declared_inputs}
        inputs.pop("understander_image_metadata", None)
        inputs.pop("lm_valid_token_count_cpu", None)
        adapt_inputs = getattr(teacher, "adapt_model_inputs", None)
        if callable(adapt_inputs):
            inputs = adapt_inputs(
                inputs,
                training=False,
                image_training_augmentation=self.trainer_runtime_config.image_training_augmentation,
            )
        device = self.accelerator.device
        if next(teacher.parameters()).device != device:
            teacher.to(device)
        # Generate layout before transfer, so newly created position tensors
        # follow the same device policy as the original teacher inputs.
        prepare_cpu = getattr(teacher, "prepare_cpu_training_inputs", None)
        if callable(prepare_cpu) and "position_ids" not in inputs:
            inputs = {**inputs, **prepare_cpu(inputs)}
        # Keep backend-owned CPU fields while independently preparing teacher layout.
        cpu_names = frozenset(getattr(teacher, "cpu_input_names", ()))
        prepared = self._prepare_input({k: v for k, v in inputs.items() if k not in cpu_names})
        prepared.update({k: v for k, v in inputs.items() if k in cpu_names})
        prepared.update(noise=noise, time=time, return_pred_velocity=True, compute_lm_loss=False, run_generator=True)
        with torch.no_grad(), self.compute_loss_context_manager():
            return teacher(**prepared)

    def _training_step_with_adapter(self, model, inputs, *, num_items_in_batch=None):
        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)
        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            if self._uses_episode_adapter() and "sequence_global_valid_count" not in inputs:
                if int(getattr(self, "current_gradient_accumulation_steps", 1)) != 1:
                    raise ValueError("episode GA requires update counts from get_batch_samples")
                inputs = self._align_episode_batch(inputs)
                count = self.accelerator.reduce(
                    inputs["step_mask"].sum().to(self.accelerator.device),
                    reduction="sum",
                )
                inputs["sequence_global_valid_count"] = int(count.item())
            prepared_inputs = self._prepare_inputs(inputs)
            adapter_inputs = self._model_inputs(
                prepared_inputs,
                apply_forward_filter=False,
            )
            self._training_diagnostics.prepare_grad_coverage_hooks(model)
            reported_fragment_losses: list[torch.Tensor] = []

            def forward_step(step_inputs: dict[str, Any]):
                return self._forward_adapter_step(model, step_inputs)

            def backward_fragment(loss: torch.Tensor, *, final_fragment: bool):
                # DDP/ZeRO average rank gradients. This path already uses one
                # global update denominator; cancel Accelerator's GA divisor.
                scaled = loss * int(self.accelerator.num_processes)
                if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                    self.accelerator.deepspeed_engine_wrapped.backward(
                        scaled,
                        scale_wrt_gas=False,
                        sync_gradients=bool(self.accelerator.sync_gradients and final_fragment),
                    )
                else:
                    self.accelerator.backward(scaled * int(self.accelerator.gradient_accumulation_steps))
                reported_loss = loss.detach() * int(self.accelerator.num_processes)
                reported_fragment_losses.append(reported_loss)
                return reported_loss

            adapter_kwargs = {}
            if self._uses_episode_adapter():
                adapter_kwargs = {
                    "prepare_step": self._prepare_inputs,
                    "teacher_forward": self._episode_teacher_forward,
                }
            outputs = self.training_step_adapter(
                **adapter_kwargs,
                model=model,
                inputs=adapter_inputs,
                forward_step=forward_step,
                backward_fragment=backward_fragment,
            )
            if not hasattr(outputs, "get"):
                raise TypeError("training_step_adapter must return mapping-like model outputs")
            if not reported_fragment_losses:
                raise RuntimeError("training_step_adapter did not execute backward")
            total_loss = outputs["loss"]
            result = torch.stack(reported_fragment_losses).sum()
        return result, prepared_inputs, outputs, total_loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Run the standard loss path or an injected component-gradient policy."""
        profile_enabled = self._profile_step_enabled()
        if profile_enabled and torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter() if profile_enabled else None
        context_inputs = inputs
        use_routed_backward = bool(self.loss_runtime_config.reweight_action_loss and self.gradient_router is not None)
        try:
            if self._use_cuda_graph_training_step(inputs, profile_enabled=profile_enabled):
                context_inputs, outputs, result = self._run_cuda_graph_training_step(model, inputs, num_items_in_batch)
                self._record_step_outputs(model, context_inputs, outputs, result)
            elif self._uses_episode_adapter():
                result, context_inputs, outputs, total_loss = self._training_step_with_adapter(
                    model,
                    inputs,
                    num_items_in_batch=num_items_in_batch,
                )
                self._record_step_outputs(model, context_inputs, outputs, total_loss)
            elif use_routed_backward:
                model.train()
                prepared_inputs = self._prepare_inputs(inputs)
                with self.compute_loss_context_manager():
                    total_loss, outputs = self.compute_loss(
                        model,
                        prepared_inputs,
                        return_outputs=True,
                        num_items_in_batch=num_items_in_batch,
                    )
                loss_action = self._scalar_loss(
                    self._output_value(outputs, "loss_action"),
                    name="loss_action",
                )
                grad_accum_steps = int(
                    getattr(
                        self,
                        "current_gradient_accumulation_steps",
                        getattr(self.args, "gradient_accumulation_steps", 1),
                    )
                )
                self.gradient_router.backward(
                    accelerator=self.accelerator,
                    total_loss=total_loss,
                    component_loss=loss_action,
                    component_weight=float(self.loss_runtime_config.action_loss_weight),
                    gradient_accumulation_steps=grad_accum_steps,
                )
                result = total_loss.detach()
                context_inputs = prepared_inputs
            else:
                result = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
                context = self._last_forward_context
                if context is not None:
                    context_inputs, _, _ = context

            if not self._uses_episode_adapter():
                context = self._last_forward_context
                if context is not None:
                    _, outputs, total_loss = context
                    self._record_step_outputs(model, context_inputs, outputs, total_loss)
                    self._last_forward_context = None
        except Exception as exc:
            logger.error("Enactive forward/backward error: %s", exc)
            self._dump_forward_error_batch(
                inputs,
                self._model_inputs(inputs, apply_model_runtime=False),
                exc,
            )
            raise

        self._notify_training_observers(
            "on_backward_end",
            model=model,
            inputs=context_inputs,
            loss=result,
        )
        # Optional fragmentation workaround. Disabled by default because
        # empty_cache() forces CUDA synchronization.
        if bool(self.trainer_runtime_config.periodic_cuda_empty_cache) and self.state.global_step % 50 == 0:
            torch.cuda.empty_cache()

        if started is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            self.current_metrics["diag/profile/training_step_s"] = elapsed
            self._write_step_profile(elapsed, context_inputs)
        return result

    def _dump_forward_error_batch(self, batch, model_inputs, exc: Exception) -> None:
        """Best-effort rank-local dump for rare OOM/shape failures."""
        if os.environ.get("ENACTIVE_DUMP_FORWARD_ERROR_BATCH", "1").strip().lower() in ("0", "false", "no", "off"):
            return

        def _tensor_summary(value):
            if not isinstance(value, torch.Tensor):
                return None
            result = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
            if value.numel() and (
                value.is_floating_point()
                or value.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.bool)
            ):
                detached = value.detach()
                if detached.device.type != "cpu":
                    detached = detached.cpu()
                if detached.numel() <= 4096:
                    result["values"] = detached.reshape(-1).tolist()
                if detached.is_floating_point():
                    flat = detached.float().reshape(-1)
                    result.update(
                        min=float(flat.min().item()),
                        max=float(flat.max().item()),
                        mean=float(flat.mean().item()),
                    )
            return result

        def _jsonable(value, max_items: int = 128):
            if isinstance(value, torch.Tensor):
                detached = value.detach()
                if detached.device.type != "cpu":
                    detached = detached.cpu()
                flat = detached.reshape(-1)
                values = flat[:max_items].tolist()
                return {"shape": list(detached.shape), "dtype": str(detached.dtype), "values": values}
            if isinstance(value, np.ndarray) and value.size > max_items:
                return {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "values": to_jsonable(value.flat[:max_items], max_items=max_items),
                }
            if isinstance(value, dict):
                return {str(k): _jsonable(v, max_items=max_items) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_jsonable(v, max_items=max_items) for v in list(value)[:max_items]]
            return to_jsonable(value, max_items=max_items)

        try:
            rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            step = int(getattr(self.state, "global_step", 0))
            out_root = Path(str(getattr(self.args, "output_dir", "output"))) / "training_diagnostics" / "forward_errors"
            dump_dir = out_root / f"step_{step:08d}_rank_{rank}_local_{local_rank}_{int(time.time())}"
            dump_dir.mkdir(parents=True, exist_ok=True)

            summary = {
                "error": repr(exc),
                "rank": rank,
                "local_rank": local_rank,
                "global_step": step,
                "pid": os.getpid(),
                "model_inputs": {},
                "batch": {},
            }
            for key, value in model_inputs.items():
                tensor_info = _tensor_summary(value)
                if tensor_info is not None:
                    summary["model_inputs"][key] = tensor_info
            for key in (
                "input_ids",
                "attention_mask",
                "labels",
                "und_ar_mask",
                "gen_block_threshold",
                "context_sub_mode",
                "context_has_future_tokens",
                "context_future_token_count",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
                "visual_memory_pixel_values_videos",
                "visual_memory_video_grid_thw",
                "understander_images",
            ):
                value = batch.get(key)
                tensor_info = _tensor_summary(value)
                if tensor_info is not None:
                    summary["batch"][key] = tensor_info
            if "understander_images" not in summary["batch"]:
                image_metadata = understander_image_metadata(batch)
                if image_metadata:
                    summary["batch"]["understander_images"] = image_metadata
            attention_mask = model_inputs.get("attention_mask")
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim >= 2:
                lengths = attention_mask.detach().sum(dim=-1)
                if lengths.device.type != "cpu":
                    lengths = lengths.cpu()
                summary["per_sample_attention_lengths"] = lengths.tolist()

            with (dump_dir / "batch_summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            sample_meta = _jsonable(batch.get("sample_meta") or [])
            atomic_write_text(
                dump_dir / "sample_meta.json",
                json.dumps(sample_meta, ensure_ascii=False, indent=2),
            )
            logger.error("Wrote forward-error batch dump to %s", dump_dir)
        except Exception as dump_exc:
            logger.error("Failed to dump forward-error batch: %s", dump_exc)
