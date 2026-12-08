from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from enactive.core.common import dtype as _storage_dtype
from enactive.core.config.precision import (
    normalize_parameter_precision_overrides,
    normalize_parameter_dtype,
    resolve_precision_contract,
    validate_deepspeed_precision,
)


def validate_model_parameter_precision(
    model: Any,
    *,
    parameter_precision: str,
    parameter_precision_overrides: Any = None,
) -> torch.dtype | None:
    base_precision = normalize_parameter_dtype(
        parameter_precision,
        field="runtime.parameter_precision",
    )
    assert base_precision is not None
    overrides = normalize_parameter_precision_overrides(parameter_precision_overrides)
    mismatched = {
        name: str(parameter.dtype)
        for name, parameter in model.named_parameters()
        if parameter.is_floating_point()
        and parameter.dtype
        != _storage_dtype.parameter_dtype_for_name(
            name,
            parameter_precision=base_precision,
            parameter_precision_overrides=overrides,
        )
    }
    if mismatched:
        examples = dict(list(mismatched.items())[:8])
        raise RuntimeError(
            "Model parameter dtype differs from runtime.parameter_precision before training: "
            f"base={_storage_dtype.resolve_parameter_dtype(base_precision)}, overrides={overrides}, "
            f"mismatched={len(mismatched)}, examples={examples}"
        )
    return None if overrides else _storage_dtype.resolve_parameter_dtype(base_precision)


def prepare_optimizer_parameter_precision(
    model: Any,
    *,
    parameter_precision: str,
    optimizer_precision: str | None,
    parameter_precision_overrides: Any = None,
) -> bool:
    """Materialize optimizer-facing parameters without changing export dtype.

    Standard AdamW stores floating optimizer state in the dtype of its
    parameter. When a runtime requests FP32 optimizer/master state for a
    BF16/FP16 model, promote every floating parameter before DDP/FSDP wrapping.
    FSDP then casts parameters to its configured forward dtype while retaining
    the FP32 originals for the optimizer. Portable checkpoint exporters cast
    gathered state back to ``parameter_precision``.
    """

    overrides = normalize_parameter_precision_overrides(parameter_precision_overrides)
    _, normalized_parameter, normalized_optimizer, _, _ = resolve_precision_contract(
        parameter_precision,
        parameter_precision,
        optimizer_precision,
        parameter_precision_overrides=overrides,
    )
    declared_precisions = (normalized_parameter, *overrides.values())
    if normalized_optimizer != "fp32":
        return False
    promoted = any(precision != "fp32" for precision in declared_precisions)
    if promoted:
        # ``Module.to`` preserves tied parameter aliases, which is important
        # for language-model input/output embeddings before FSDP flattening.
        model.to(dtype=torch.float32)
    return promoted


def cast_parameter_state_dict(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    *,
    parameter_precision: str,
    parameter_precision_overrides: Any = None,
) -> torch.dtype | None:
    """Cast a copied model state to the canonical checkpoint parameter dtype."""

    target_dtype = _storage_dtype.resolve_parameter_dtype(parameter_precision)
    overrides = _storage_dtype.validate_parameter_precision_overrides(model, parameter_precision_overrides)
    try:
        named_parameters = model.named_parameters(remove_duplicate=False)
    except TypeError:
        named_parameters = model.named_parameters()
    parameter_names = {
        _storage_dtype.canonical_parameter_name(name)
        for name, parameter in named_parameters
        if parameter.is_floating_point()
    }
    state_names_by_canonical: dict[str, str] = {}
    for state_name in state_dict:
        state_names_by_canonical.setdefault(_storage_dtype.canonical_parameter_name(state_name), state_name)
    missing = sorted(name for name in parameter_names if name not in state_names_by_canonical)
    if missing:
        raise RuntimeError(
            "Canonical checkpoint state is missing model parameters required for dtype validation: "
            f"count={len(missing)}, examples={missing[:8]}"
        )
    for name in parameter_names:
        state_name = state_names_by_canonical[name]
        value = state_dict[state_name]
        named_dtype = _storage_dtype.parameter_dtype_for_name(
            name,
            parameter_precision=parameter_precision,
            parameter_precision_overrides=overrides,
        )
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != named_dtype:
            state_dict[state_name] = value.to(dtype=named_dtype)
    if target_dtype == torch.float32 or overrides:
        # FP32 execution also consumes buffers directly. Promote low-precision
        # buffers, retaining FP64 and integer state. A module's parameter
        # override does not lower buffers; that requires an exact buffer path.
        for name, value in state_dict.items():
            canonical_name = _storage_dtype.canonical_parameter_name(name)
            if (
                canonical_name in parameter_names
                or not isinstance(value, torch.Tensor)
                or not value.is_floating_point()
            ):
                continue
            if canonical_name in overrides:
                dtype = _storage_dtype.parameter_dtype_for_name(
                    canonical_name,
                    parameter_precision=parameter_precision,
                    parameter_precision_overrides=overrides,
                )
                state_dict[name] = value.to(dtype=dtype)
            elif target_dtype == torch.float32 and value.dtype in {torch.bfloat16, torch.float16}:
                state_dict[name] = value.to(dtype=torch.float32)
    return None if parameter_precision_overrides else target_dtype


@dataclass(frozen=True)
class TrainingPrecision:
    compute_precision: str
    parameter_precision: str
    accelerator_mixed_precision: str
    compute_dtype: torch.dtype
    parameter_dtype: torch.dtype
    optimizer_precision: str = "fp32"
    optimizer_dtype: torch.dtype = torch.float32
    reduction_precision: str = "fp32"
    export_precision: str | None = None

    def autocast(self, accelerator: Any):
        """Apply compute precision to wrapped models and independent teachers."""
        native = self.compute_precision == self.parameter_precision == self.optimizer_precision
        if self.compute_precision in {"bf16", "fp16"} and not native:
            return torch.autocast(accelerator.device.type, dtype=self.compute_dtype)
        return accelerator.autocast()

    @property
    def uses_bf16_training_args(self) -> bool:
        return self.accelerator_mixed_precision == "bf16"

    @property
    def uses_fp16_training_args(self) -> bool:
        return self.accelerator_mixed_precision == "fp16"


def resolve_training_precision(
    requested_compute: str | None,
    requested_parameters: str | None = None,
    requested_optimizer: str | None = None,
    *,
    parameter_precision_overrides: Any = None,
    requested_reduction: str | None = None,
    requested_export: str | None = None,
    legacy_bf16: bool = False,
    legacy_fp16: bool = False,
) -> TrainingPrecision:
    if legacy_bf16 and legacy_fp16:
        raise ValueError("bf16 and fp16 cannot both be enabled")
    if legacy_bf16 or legacy_fp16:
        raise ValueError(
            "runtime.compute_precision is the precision source of truth; remove legacy training.bf16/training.fp16"
        )

    compute_precision, parameter_precision, optimizer_precision, reduction_precision, export_precision = (
        resolve_precision_contract(
            requested_compute,
            requested_parameters,
            requested_optimizer,
            parameter_precision_overrides=normalize_parameter_precision_overrides(parameter_precision_overrides),
            requested_reduction=requested_reduction,
            requested_export=requested_export,
        )
    )
    parameter_dtype = _storage_dtype.resolve_parameter_dtype(parameter_precision)
    optimizer_dtype = _storage_dtype.resolve_parameter_dtype(optimizer_precision)
    compute_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        # FP8 recipes use BF16 as the non-GEMM activation boundary.
        "fp8": torch.bfloat16,
    }[compute_precision]
    compute_mixed_precision = {
        "fp32": "no",
        "bf16": "bf16",
        "fp16": "fp16",
        "fp8": "fp8",
    }[compute_precision]
    # Native low-precision optimizer updates remain available when explicitly
    # selected. Otherwise expose the autocast mode so promoted FP32 optimizer
    # parameters still execute at the requested compute precision.
    native_low_precision = (
        compute_precision in {"bf16", "fp16"}
        and parameter_precision == compute_precision
        and optimizer_precision == parameter_precision
    )
    accelerator_mixed_precision = "no" if native_low_precision else compute_mixed_precision
    return TrainingPrecision(
        compute_precision=compute_precision,
        parameter_precision=parameter_precision,
        accelerator_mixed_precision=accelerator_mixed_precision,
        compute_dtype=compute_dtype,
        parameter_dtype=parameter_dtype,
        optimizer_precision=optimizer_precision,
        optimizer_dtype=optimizer_dtype,
        reduction_precision=reduction_precision,
        export_precision=export_precision,
    )


def activate_training_precision(precision: TrainingPrecision) -> None:
    if precision.compute_precision == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise ValueError("runtime.compute_precision=bf16 requires a BF16-capable CUDA device")
    if precision.compute_precision == "fp8":
        from accelerate.utils.imports import is_fp8_available

        if not torch.cuda.is_available():
            raise ValueError("runtime.compute_precision=fp8 requires CUDA")
        if not is_fp8_available():
            raise ImportError(
                "runtime.compute_precision=fp8 requires one Accelerate FP8 backend: "
                "torchao>=0.6.1, transformer-engine, or msamp"
            )

    os.environ["ACCELERATE_MIXED_PRECISION"] = precision.accelerator_mixed_precision


def configure_training_precision(
    training_args: Any,
    requested_compute: str | None,
    requested_parameters: str | None = None,
    requested_optimizer: str | None = None,
    *,
    parameter_precision_overrides: Any = None,
    requested_reduction: str | None = None,
    requested_export: str | None = None,
) -> TrainingPrecision:
    precision = resolve_training_precision(
        requested_compute,
        requested_parameters,
        requested_optimizer,
        parameter_precision_overrides=parameter_precision_overrides,
        requested_reduction=requested_reduction,
        requested_export=requested_export,
        legacy_bf16=bool(getattr(training_args, "bf16", False)),
        legacy_fp16=bool(getattr(training_args, "fp16", False)),
    )
    activate_training_precision(precision)
    training_args.bf16 = precision.uses_bf16_training_args
    training_args.fp16 = precision.uses_fp16_training_args
    plugin = getattr(training_args, "deepspeed_plugin", None)
    if plugin is not None:
        # TrainingArguments creates this plugin while parsing, before runtime
        # precision is available. Synchronize its concrete values, not just the
        # environment: Accelerate's set_mixed_precision only fills 'auto'.
        config = plugin.deepspeed_config
        validate_deepspeed_precision(
            precision.compute_precision,
            precision.parameter_precision,
            precision.optimizer_precision,
            normalize_parameter_precision_overrides(parameter_precision_overrides),
            reduction_precision=precision.reduction_precision,
            zero_stage=config.get("zero_optimization", {}).get("stage", 0),
        )
        autocast = precision.compute_precision in {"bf16", "fp16"} and precision.parameter_precision == "fp32"
        # DeepSpeed's native low-precision parameters need its own mode even
        # when a native low-precision optimizer makes torch autocast unnecessary.
        native_mode = "no" if autocast or precision.compute_precision == "fp32" else precision.compute_precision
        training_args.bf16 = native_mode == "bf16"
        training_args.fp16 = native_mode == "fp16"
        os.environ["ACCELERATE_MIXED_PRECISION"] = native_mode
        config.setdefault("bf16", {})["enabled"] = training_args.bf16
        config.setdefault("fp16", {})["enabled"] = training_args.fp16
        config["bf16"]["bf16_master_weights_and_grads"] = precision.optimizer_precision == "bf16"
        config["bf16"]["bf16_optimizer_states"] = precision.optimizer_precision == "bf16"
        config["fp16"]["fp16_master_weights_and_grads"] = False
        config["communication_data_type"] = precision.reduction_precision
        if autocast:
            config["fp16"]["auto_cast"] = False
            config["torch_autocast"] = {
                "enabled": True,
                "dtype": str(precision.compute_dtype).removeprefix("torch."),
                # The default Linear/Conv list downcasts gradient collectives.
                # Empty preserves FP32 communication while operator autocast
                # still follows PyTorch's compute policy.
                "lower_precision_safe_modules": [],
            }
            config["communication_data_type"] = "fp32"
            config.setdefault("data_types", {})["grad_accum_dtype"] = "fp32"
        elif "torch_autocast" in config:
            config["torch_autocast"]["enabled"] = False
        hf_config = getattr(training_args, "hf_deepspeed_config", None)
        if hf_config is not None:
            # Explicit --deepspeed also caches dtype and mismatches at parse
            # time. Reprocess precision without discarding other mismatches.
            hf_config.mismatches[:] = [
                message
                for message in hf_config.mismatches
                if not message.startswith(("- ds bf16.enabled=", "- ds fp16.enabled="))
            ]
            hf_config.trainer_config_process(training_args)
            training_args.deepspeed = config
        plugin.set_deepspeed_weakref()
        precision = replace(precision, accelerator_mixed_precision=native_mode)
    return precision


def validate_accelerator_precision(accelerator: Any, precision: TrainingPrecision) -> None:
    actual_mixed_precision = str(accelerator.mixed_precision).strip().lower()
    expected_mixed_precision = precision.accelerator_mixed_precision
    # DeepSpeed exposes the effective mode through its config rather than the
    # generic mixed-precision flag. This branch still fails when the requested
    # compute mode was not materialized in that config.
    if str(getattr(accelerator, "distributed_type", "")).upper().endswith("DEEPSPEED"):
        plugin = getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None)
        config = getattr(plugin, "deepspeed_config", {}) if plugin is not None else {}
        validate_deepspeed_precision(
            precision.compute_precision,
            precision.parameter_precision,
            precision.optimizer_precision,
            reduction_precision=precision.reduction_precision,
            zero_stage=config.get("zero_optimization", {}).get("stage", 0),
        )
        if isinstance(config, Mapping):
            if config.get("communication_data_type") != precision.reduction_precision:
                raise RuntimeError("DeepSpeed gradient reduction precision does not match runtime.reduction_precision")
            native_bf16_optimizer = precision.optimizer_precision == "bf16"
            if any(
                bool(config.get("bf16", {}).get(key, False)) != native_bf16_optimizer
                for key in ("bf16_master_weights_and_grads", "bf16_optimizer_states")
            ):
                raise RuntimeError("DeepSpeed optimizer/master precision does not match runtime.optimizer_precision")
            autocast = config.get("torch_autocast", {})
            if autocast.get("enabled", False):
                if (
                    precision.compute_precision not in {"bf16", "fp16"}
                    or precision.parameter_precision != "fp32"
                    or autocast.get("dtype")
                    not in (
                        precision.compute_precision,
                        str(precision.compute_dtype).removeprefix("torch."),
                        precision.compute_dtype,
                    )
                    or autocast.get("lower_precision_safe_modules") != []
                    or config.get("communication_data_type") != "fp32"
                    or config.get("data_types", {}).get("grad_accum_dtype") != "fp32"
                    or config.get("bf16", {}).get("enabled", False)
                    or config.get("fp16", {}).get("enabled", False)
                ):
                    raise RuntimeError(
                        "DeepSpeed torch_autocast precision does not match the runtime FP32 parameter/gradient contract"
                    )
                return
            if precision.compute_precision in {"bf16", "fp16"} and precision.parameter_precision == "fp32":
                raise RuntimeError("DeepSpeed low-precision compute with FP32 parameters requires torch_autocast")
            expected_mixed_precision = "no" if precision.compute_precision == "fp32" else precision.compute_precision
            actual_mixed_precision = "no"
            if bool(config.get("bf16", {}).get("enabled", False)):
                actual_mixed_precision = "bf16"
            elif bool(config.get("fp16", {}).get("enabled", False)):
                actual_mixed_precision = "fp16"
    if actual_mixed_precision != expected_mixed_precision:
        raise RuntimeError(
            "Accelerator precision does not match runtime.compute_precision: "
            f"runtime={precision.compute_precision}, "
            f"expected={expected_mixed_precision}, "
            f"accelerator={actual_mixed_precision}"
        )


def load_training_precision_from_runtime(path: str | Path) -> TrainingPrecision:
    runtime_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(runtime_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Runtime config must contain a mapping: {runtime_path}")
    runtime = payload.get("runtime") or {}
    training = payload.get("training") or {}
    if not isinstance(runtime, dict) or not isinstance(training, dict):
        raise ValueError(f"Runtime and training sections must be mappings: {runtime_path}")
    if {"bf16", "fp16"}.intersection(training):
        raise ValueError("runtime.compute_precision is the source of truth; remove training.bf16/training.fp16")
    return resolve_training_precision(
        runtime.get("compute_precision"),
        runtime.get("parameter_precision"),
        runtime.get("optimizer_precision"),
        parameter_precision_overrides=runtime.get("parameter_precision_overrides"),
        requested_reduction=runtime.get("reduction_precision"),
        requested_export=runtime.get("export_precision"),
    )


__all__ = [
    "TrainingPrecision",
    "activate_training_precision",
    "cast_parameter_state_dict",
    "configure_training_precision",
    "load_training_precision_from_runtime",
    "prepare_optimizer_parameter_precision",
    "resolve_training_precision",
    "validate_accelerator_precision",
    "validate_model_parameter_precision",
]
