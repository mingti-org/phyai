"""Optional NO_SHARD reduction at the original precision-leaf tensor boundaries."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed.algorithms._comm_hooks import default_hooks
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy


FSDP_REDUCTION_STRATEGIES = ("flat", "logical_groups")


def normalize_fsdp_reduction_strategy(value: str | None) -> str:
    value = "flat" if value is None else str(value)
    if value not in FSDP_REDUCTION_STRATEGIES:
        raise ValueError(f"fsdp_reduction_strategy must be one of {FSDP_REDUCTION_STRATEGIES}; got {value!r}")
    return value


def validate_fsdp_reduction_config(
    actor_config: Any,
    *,
    wrap_strategy: str,
    reduction_strategy: str,
) -> None:
    from enactive.training.rl.policies.sft_fsdp import GROUPED_FSDP_WRAP_STRATEGIES, validate_grouped_fsdp_config

    mode = normalize_fsdp_reduction_strategy(reduction_strategy)
    if mode == "flat":
        return
    if wrap_strategy not in GROUPED_FSDP_WRAP_STRATEGIES:
        raise ValueError("logical_groups reduction requires an explicit grouped wrap strategy")
    validate_grouped_fsdp_config(actor_config)
    if actor_config.get("enable_offload", False):
        raise ValueError("logical_groups reduction does not support actor offload")


@dataclass(frozen=True)
class _GroupSlice:
    index: int
    owner: str
    start: int
    end: int


@dataclass(frozen=True)
class _FlatEntry:
    flat: torch.Tensor
    groups: tuple[_GroupSlice, ...]


class LogicalCommunicationState:
    def __init__(self, entries: Any, process_group: Any) -> None:
        self.entries = tuple(entries)
        self.default = default_hooks.DefaultState(process_group)


@torch.no_grad()
def _logical_allreduce(state: LogicalCommunicationState, gradient: torch.Tensor) -> None:
    matches = [entry for entry in state.entries if entry.flat.grad is gradient]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one current flat.grad owner, found {len(matches)}")
    entry = matches[0]
    if (
        gradient.dtype != entry.flat.dtype
        or gradient.shape != entry.flat.shape
        or gradient.ndim != 1
        or not gradient.is_contiguous()
    ):
        raise RuntimeError("Logical communication requires unchanged contiguous storage-dtype gradients")
    for part in entry.groups:
        # New allocation preserves baseline tensor length and alignment, while
        # fetching the current grad on every call (zero_grad may replace it).
        buffer = gradient[part.start : part.end].clone(memory_format=torch.contiguous_format)
        default_hooks.allreduce_hook(state.default, buffer)
        gradient[part.start : part.end].copy_(buffer)


def install_logical_group_reduction(model: FSDP) -> dict[str, Any]:
    """Install once, before first forward, on an admitted grouped FSDP root."""
    from enactive.training.rl.policies.sft_fsdp import GROUPED_FSDP_WRAP_STRATEGIES, _resolve_groups

    if not isinstance(model, FSDP):
        raise TypeError("Expected the actual FSDP root")
    if getattr(model.module, "fsdp_wrap_strategy", None) not in GROUPED_FSDP_WRAP_STRATEGIES:
        raise ValueError("logical_groups reduction requires an explicit grouped wrap strategy")
    plan = getattr(model.module, "_matched_logical_flat_groups", None)
    if plan is None:
        raise ValueError("Original logical flat plan is required")
    resolved = _resolve_groups(model)
    if len(resolved) != len(plan):
        raise RuntimeError("Logical group coverage differs")
    by_id = {}
    for index, (group, parts) in enumerate(zip(plan, resolved, strict=True)):
        if len(parts) != 1:
            raise ValueError("Logical reduction requires every original group in one contiguous flat slice")
        flat, start, end = parts[0]
        if end - start != sum(group.numels) or str(flat.dtype) != group.dtype:
            raise RuntimeError("Logical group length/dtype mismatch")
        item = by_id.setdefault(id(flat), [flat, []])
        item[1].append(_GroupSlice(index, group.owner, start, end))
    entries = []
    for flat, groups in by_id.values():
        intervals = sorted((part.start, part.end) for part in groups)
        cursor = 0
        for start, end in intervals:
            if start != cursor or end <= start:
                raise ValueError("Logical groups overlap or leave a flat gap")
            cursor = end
        if cursor != flat.numel():
            raise ValueError("Logical group coverage must include the complete flat owner")
        entries.append(_FlatEntry(flat, tuple(groups)))
    state = LogicalCommunicationState(entries, model.process_group)
    owners = [module for module in model.modules() if isinstance(module, FSDP)]
    owner_flats = set()
    for owner in owners:
        if owner.sharding_strategy != ShardingStrategy.NO_SHARD or owner._use_orig_params:
            raise ValueError("Logical reduction supports only NO_SHARD/use_orig_params=False")
        if (
            owner.cpu_offload.offload_params
            or owner.mixed_precision.reduce_dtype is not None
            or owner.mixed_precision.param_dtype is not None
        ):
            raise ValueError("Offload or changed reduction dtype is unsupported")
        if owner.process_group is not model.process_group:
            raise ValueError("All owners must use the same process group")
        if owner._comm_hook is not None:
            raise ValueError("An existing communication hook must not be replaced")
        if owner._handle is not None:
            flat = owner._handle.flat_param
            owner_flats.add(id(flat))
            if owner._handle.uses_sharded_strategy:
                raise ValueError("Sharded flat gradients are unsupported")
        if (
            owner._gradient_predivide_factor != state.default.gradient_predivide_factor
            or owner._gradient_postdivide_factor != state.default.gradient_postdivide_factor
        ):
            raise ValueError("Actual FSDP averaging factors differ from default hook")
    if owner_flats != set(by_id):
        raise RuntimeError("FSDP owner coverage differs from the immutable plan")
    model.register_comm_hook(state, _logical_allreduce)
    return {
        "strategy": "logical_groups",
        "layout_version": 1,
        "logical_group_sha256": model.module._matched_fsdp_wrap_receipt["logical_group_sha256"],
        "world_size": state.default.world_size,
    }
