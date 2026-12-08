from __future__ import annotations


from enactive.core.common.precision_names import (  # noqa: F401
    _PRECISION_ALIASES,
    normalize_parameter_dtype,
    normalize_parameter_precision_overrides,
    normalize_precision,
)


def normalize_optimizer_precision(
    value: str | None,
    *,
    parameter_precision: str,
) -> str:
    """Resolve the optimizer/master dtype independently from model exports.

    ``fp32`` is the stable default for low-precision training.  A caller may
    explicitly request the model dtype (for example ``bf16``) to retain the
    historical native-low-precision update path. Other mixed pairs are rejected
    until an optimizer implementation with a real independent master tensor is
    available; silently treating them as the model dtype would hide a contract
    violation.
    """

    parameter = normalize_parameter_dtype(
        parameter_precision,
        field="runtime.parameter_precision",
    )
    if parameter is None:
        raise ValueError("runtime.parameter_precision must be configured before optimizer precision")
    if value is None:
        return "fp32"
    optimizer = normalize_parameter_dtype(
        value,
        field="runtime.optimizer_precision",
    )
    assert optimizer is not None
    if optimizer not in {parameter, "fp32"}:
        raise ValueError(
            "runtime.optimizer_precision must match runtime.parameter_precision or be fp32; "
            f"got optimizer={optimizer!r}, parameter={parameter!r}"
        )
    return optimizer


def resolve_precision_contract(
    requested_compute: str | None = None,
    requested_parameters: str | None = None,
    requested_optimizer: str | None = None,
    *,
    parameter_precision_overrides: dict[str, str] | None = None,
    requested_reduction: str | None = None,
    requested_export: str | None = None,
) -> tuple[str, str, str, str, str | None]:
    """Resolve training defaults once; overrides must already be normalized."""

    compute = normalize_precision(requested_compute) if requested_compute is not None else "fp32"
    parameter = normalize_parameter_dtype(
        requested_parameters
        if requested_parameters is not None
        else (compute if compute in {"bf16", "fp16"} else "fp32"),
        field="runtime.parameter_precision",
    )
    assert parameter is not None
    optimizer = normalize_optimizer_precision(requested_optimizer, parameter_precision=parameter)
    if compute == "fp32" and optimizer != "fp32":
        raise ValueError(
            "FP32 compute requires FP32 optimizer parameters; "
            "disabling autocast leaves native low-precision parameters unchanged"
        )
    if optimizer != "fp32" and any(
        precision != optimizer for precision in (parameter_precision_overrides or {}).values()
    ):
        raise ValueError("runtime.optimizer_precision must be fp32 or match every declared parameter precision")
    reduction = normalize_parameter_dtype(
        optimizer if requested_reduction is None else requested_reduction,
        field="runtime.reduction_precision",
    )
    export = normalize_parameter_dtype(requested_export, field="runtime.export_precision")
    assert reduction is not None
    return compute, parameter, optimizer, reduction, export


def validate_fsdp_precision(
    compute_precision: str,
    parameter_precision: str,
    optimizer_precision: str,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> None:
    """Reject contracts FSDP/Accelerate cannot preserve during wrapping."""

    if parameter_precision_overrides:
        raise ValueError(
            "FSDP does not support runtime.parameter_precision_overrides; use a uniform parameter_precision"
        )
    if optimizer_precision != "fp32" and compute_precision != optimizer_precision:
        raise ValueError(
            "FSDP requires FP32 optimizer precision when compute and parameter precision differ; "
            f"compute={compute_precision}, parameters={parameter_precision}, optimizer={optimizer_precision}"
        )


def validate_deepspeed_precision(
    compute_precision: str,
    parameter_precision: str,
    optimizer_precision: str,
    parameter_precision_overrides: dict[str, str] | None = None,
    *,
    reduction_precision: str | None = None,
    zero_stage: int | None = None,
) -> None:
    """Reject combinations the native/AMP ZeRO paths cannot preserve."""

    if optimizer_precision != "fp32" and (compute_precision, parameter_precision, optimizer_precision) != (
        "bf16",
        "bf16",
        "bf16",
    ):
        raise ValueError(
            "Enactive's DeepSpeed integration supports FP32 optimizer/master precision or "
            "native BF16 compute, parameters, and optimizer; other optimizer contracts are unsupported"
        )
    if optimizer_precision == "bf16" and zero_stage is not None and zero_stage not in (1, 2, 3):
        raise ValueError("DeepSpeed native BF16 optimizer/master precision requires ZeRO stage 1, 2, or 3")
    if any(value != parameter_precision for value in (parameter_precision_overrides or {}).values()):
        raise ValueError("DeepSpeed requires uniform runtime.parameter_precision; component overrides are unsupported")
    if (compute_precision, parameter_precision) not in {
        ("fp32", "fp32"),
        ("bf16", "bf16"),
        ("fp16", "fp16"),
        ("bf16", "fp32"),
        ("fp16", "fp32"),
    }:
        raise ValueError(
            "Enactive's DeepSpeed integration does not support this compute/parameter precision combination: "
            f"compute={compute_precision}, parameters={parameter_precision}"
        )
    reduction = optimizer_precision if reduction_precision is None else reduction_precision
    if parameter_precision == "fp32" and compute_precision in {"bf16", "fp16"} and reduction != "fp32":
        raise ValueError(
            "Enactive's DeepSpeed AMP path with FP32 parameters requires reduction_precision=fp32; "
            "the backend's per-module autocast communication cannot represent a uniform lower precision"
        )


__all__ = [
    "normalize_optimizer_precision",
    "normalize_parameter_dtype",
    "normalize_parameter_precision_overrides",
    "normalize_precision",
    "resolve_precision_contract",
    "validate_deepspeed_precision",
    "validate_fsdp_precision",
]
