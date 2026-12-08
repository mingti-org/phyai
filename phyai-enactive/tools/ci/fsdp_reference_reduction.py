"""Explicit CI-only installation of deferred reference-layout communication."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch.amp import GradScaler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

from tools.ci.flat_reduce_contract import ReferenceLayoutReducer


def validate_reduction_checkpoint_format(communication: Sequence[str], checkpoint_format: str) -> None:
    """Keep divergent active state in the existing per-rank checkpoint owner."""
    if "local" in communication and checkpoint_format != "local_shard":
        raise ValueError(
            "Local gradient communication requires checkpoint_format=local_shard; "
            "DCP replica deduplication cannot preserve divergent rank state"
        )


def install_reference_layout_reduction(
    model: FSDP,
    contract: dict[str, Any],
    *,
    contract_sha256: str,
    grad_scaler: GradScaler,
) -> tuple[ReferenceLayoutReducer, dict[str, Any]]:
    """Admit every real FSDP owner before replacing the default communication.

    The caller must start each generation before backward, then call reduce_
    after the synchronized backward returns. In particular, a diagnostic at
    optimizer_step entry now sees LOCAL gradients, not postcommunication ones.
    """
    if not isinstance(model, FSDP):
        raise TypeError("Reference reduction requires the actual FSDP root")
    if grad_scaler.is_enabled():
        raise ValueError("Reference reduction does not admit an enabled GradScaler")
    owners = [owner for owner in model.modules() if isinstance(owner, FSDP)]
    flats = set()
    for owner in owners:
        if owner.sharding_strategy != ShardingStrategy.NO_SHARD or owner._use_orig_params:
            raise ValueError("Reference reduction requires NO_SHARD/use_orig_params=False")
        if (
            owner.cpu_offload.offload_params
            or owner.mixed_precision.param_dtype is not None
            or owner.mixed_precision.reduce_dtype is not None
        ):
            raise ValueError("Reference reduction rejects offload and precision casts")
        if owner.process_group is not model.process_group:
            raise ValueError("Reference reduction requires a shared process group")
        if owner._comm_hook is not None:
            raise ValueError("Reference reduction cannot replace an existing communication hook")
        if owner._handle is not None:
            if owner._handle.uses_sharded_strategy:
                raise ValueError("Reference reduction cannot use sharded handles")
            flats.add(id(owner._handle.flat_param))
    reducer = ReferenceLayoutReducer(model, contract, model.process_group)
    if flats != {id(p) for p in reducer.parameters}:
        raise ValueError("Reference reduction requires complete actual FSDP owner coverage")
    for owner in owners:
        if (
            owner._gradient_predivide_factor != reducer.default.gradient_predivide_factor
            or owner._gradient_postdivide_factor != reducer.default.gradient_postdivide_factor
        ):
            raise ValueError("Reference reduction factors differ from actual FSDP averaging")
    model.register_comm_hook(reducer, ReferenceLayoutReducer.comm_hook)
    receipt = {
        "strategy": "reference_layout_deferred",
        "layout_version": reducer.layout_version,
        "contract_sha256": contract_sha256,
        "layout_sha256": reducer.layout_sha256,
        "world_size": reducer.default.world_size,
        "predivide": reducer.default.gradient_predivide_factor,
        "postdivide": reducer.default.gradient_postdivide_factor,
    }
    if reducer.layout_version >= 2:
        receipt["communication"] = list(reducer.communication)
    if reducer.layout_version == 3:
        receipt["reduction_trees"] = list(reducer.reduction_trees)
        receipt["process_group_ranks"] = list(reducer.process_group_ranks)
    return reducer, receipt
