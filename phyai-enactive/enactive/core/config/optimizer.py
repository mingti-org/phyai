from __future__ import annotations


OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT = "transformers_default"
OPTIMIZER_CONTRACT_ADAMW_ALL_PARAMETERS = "adamw_all_parameters"

_OPTIMIZER_CONTRACTS = {
    OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT,
    OPTIMIZER_CONTRACT_ADAMW_ALL_PARAMETERS,
}


def normalize_optimizer_contract(value: str | None) -> str:
    normalized = OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT if value is None else str(value).strip().lower()
    if normalized not in _OPTIMIZER_CONTRACTS:
        valid = ", ".join(sorted(_OPTIMIZER_CONTRACTS))
        raise ValueError(f"optimizer_contract must be one of {valid}; got {value!r}")
    return normalized


def validate_optimizer_state_precision(
    contract: str | None,
    optimizer_name: str | None,
    optimizer_precision: str,
) -> None:
    """Reject known algorithm state policies that cannot match the runtime."""
    name = str(getattr(optimizer_name, "value", optimizer_name)).strip().lower()
    if (normalize_optimizer_contract(contract) == OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT
            and name == "adafactor" and optimizer_precision != "fp32"):
        raise ValueError(
            "training.optim=adafactor requires runtime.optimizer_precision=fp32: "
            "AdaFactor accumulates its statistics and updates in FP32 even with BF16/FP16 parameters"
        )


__all__ = [
    "OPTIMIZER_CONTRACT_ADAMW_ALL_PARAMETERS",
    "OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT",
    "normalize_optimizer_contract",
    "validate_optimizer_state_precision",
]
