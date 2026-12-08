from __future__ import annotations

from typing import Any

import torch

from enactive.core.config.optimizer import (
    OPTIMIZER_CONTRACT_ADAMW_ALL_PARAMETERS,
    OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT,
    normalize_optimizer_contract,
)


def create_contract_optimizer(
    contract: str,
    *,
    model: torch.nn.Module,
    args: Any,
) -> torch.optim.Optimizer | None:
    """Create an optimizer for a non-default runtime contract."""

    contract = normalize_optimizer_contract(contract)
    if contract == OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT:
        return None
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(
        parameters,
        lr=float(args.learning_rate),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        eps=float(args.adam_epsilon),
        weight_decay=float(args.weight_decay),
    )


__all__ = [
    "OPTIMIZER_CONTRACT_ADAMW_ALL_PARAMETERS",
    "OPTIMIZER_CONTRACT_TRANSFORMERS_DEFAULT",
    "create_contract_optimizer",
    "normalize_optimizer_contract",
]
