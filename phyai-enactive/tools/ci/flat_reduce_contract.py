"""Opt-in CI reference packing for deferred, unsharded gradient averaging.

This module does not install a hook or change a training default. The caller
must admit NO_SHARD/use_orig_params=False, no offload or precision casts, and
exclusive communication-hook ownership before registering ``comm_hook``.
Call begin_update before backward and reduce_ after the final synchronized
backward returns, before unscale/clipping/optimizer. Keeping the synchronized
FSDP lifecycle makes its backward-stream wait complete before reduce_.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.algorithms._comm_hooks import default_hooks

from tools.ci.flat_clip_contract import FlatClipContract


def communication_modes(contract: dict[str, Any]) -> tuple[str, ...]:
    """Validate communication semantics independently of model materialization.

    Version 1 always averages active groups. Version 2 requires an explicit
    ``communication`` value on every group: ``mean`` or ``local``. A local
    group remains active optimizer storage; it is never an inactive extra.
    Version 3 additionally permits a binary reduction_tree on mean groups.
    """
    if (
        not isinstance(contract, dict)
        or type(contract.get("version")) is not int
        or contract["version"] not in (1, 2, 3)
    ):
        raise ValueError("Reference reduction requires layout version 1, 2 or 3")
    if contract.keys() - {"version", "groups", "inactive_extras"}:
        raise ValueError("Unknown reference reduction contract fields")
    groups = contract.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Reference reduction requires nonempty layout groups")
    modes = []
    names = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Reference reduction groups must be objects")
        allowed = {"owner", "dtype", "numel", "pieces", "communication"}
        if contract["version"] == 3:
            allowed.add("reduction_tree")
        if group.keys() - allowed:
            raise ValueError("Unknown reference reduction group fields")
        if (
            not isinstance(group.get("dtype"), str)
            or type(group.get("numel")) is not int
            or group["numel"] <= 0
            or ("owner" in group and not isinstance(group["owner"], str))
        ):
            raise ValueError("Invalid reference reduction group dtype, size or owner")
        pieces = group.get("pieces")
        if not isinstance(pieces, list) or not pieces:
            raise ValueError("Reference reduction groups require nonempty pieces")
        size = 0
        for piece in pieces:
            if (
                not isinstance(piece, dict)
                or piece.keys() - {"name", "shape", "permute"}
                or not isinstance(piece.get("name"), str)
                or not piece["name"]
            ):
                raise ValueError("Invalid reference reduction piece fields or name")
            if piece["name"] in names:
                raise ValueError("Repeated reference reduction parameter")
            names.add(piece["name"])
            shape = piece.get("shape")
            if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError("Invalid reference reduction piece shape")
            permutation = piece.get("permute", list(range(len(shape))))
            if (
                not isinstance(permutation, list)
                or any(type(n) is not int for n in permutation)
                or sorted(permutation) != list(range(len(shape)))
            ):
                raise ValueError("Invalid reference reduction piece permutation")
            size += math.prod(shape)
        if size != group["numel"]:
            raise ValueError("Reference reduction group size mismatch")
        if contract["version"] == 1:
            if "communication" in group:
                raise ValueError("Explicit group communication requires layout version 2")
            modes.append("mean")
        else:
            mode = group.get("communication")
            if not isinstance(mode, str) or mode not in ("mean", "local"):
                raise ValueError("Every version 2/3 group requires communication mean or local")
            modes.append(mode)
        if "reduction_tree" in group:
            if modes[-1] != "mean":
                raise ValueError("A reduction_tree requires communication mean")
            validate_reduction_tree(group["reduction_tree"])
    excluded = contract.get("inactive_extras", [])
    if (
        not isinstance(excluded, list)
        or any(not isinstance(n, str) or not n for n in excluded)
        or len(set(excluded)) != len(excluded)
        or names.intersection(excluded)
    ):
        raise ValueError("Invalid reference reduction inactive extras")
    return tuple(modes)


def validate_reduction_tree(tree: Any, world_size: int | None = None) -> None:
    """Require a binary tree whose leaves are each process-group rank once.

    Leaves index the process group's all_gather order, not global ranks. The
    installer and runtime receipts bind that index-to-global-rank mapping.
    """
    leaves = []

    def visit(node: Any) -> None:
        if type(node) is int:
            leaves.append(node)
        elif isinstance(node, list) and len(node) == 2:
            visit(node[0])
            visit(node[1])
        else:
            raise ValueError("A reduction_tree requires integer leaves and binary lists")

    visit(tree)
    size = len(leaves) if world_size is None else world_size
    if type(size) is not int or size < 1 or sorted(leaves) != list(range(size)):
        raise ValueError("A reduction_tree must contain each process-group rank exactly once")


def reduction_trees(contract: dict[str, Any], world_size: int | None = None) -> tuple[Any, ...]:
    """Validate and snapshot the optional tree for each layout group."""
    communication_modes(contract)
    trees = []
    for group in contract["groups"]:
        tree = group.get("reduction_tree")
        if "reduction_tree" in group:
            validate_reduction_tree(tree, world_size)
        trees.append(json.loads(json.dumps(tree)))
    return tuple(trees)


@torch.no_grad()
def sum_reduction_tree(gradients: Sequence[torch.Tensor], tree: Any) -> torch.Tensor:
    """Add gathered, already predivided operands in the exact storage-dtype tree.

    Each binary node is one eager torch.add, without promotion or reassociation.
    Input tensors are read only. Scaling belongs to tree_allreduce_hook.
    """
    validate_reduction_tree(tree, len(gradients))
    first = gradients[0]
    if not first.is_floating_point() or first.layout != torch.strided:
        raise ValueError("Tree reduction requires floating-point strided storage")
    if any(
        (g.dtype, g.device, g.shape, g.layout) != (first.dtype, first.device, first.shape, first.layout)
        for g in gradients
    ):
        raise ValueError("Tree operands must have identical storage dtype, device and shape")

    def add(node: Any) -> torch.Tensor:
        if type(node) is int:
            return gradients[node]
        return torch.add(add(node[0]), add(node[1]))

    return add(tree).clone() if type(tree) is int else add(tree)


def tree_allreduce_hook(state: default_hooks.DefaultState, grad: torch.Tensor, tree: Any) -> None:
    """Predivide, gather real rank operands, sum the tree, postdivide, copy back."""
    validate_reduction_tree(tree, state.world_size)
    if state.gradient_predivide_factor > 1:
        grad.div_(state.gradient_predivide_factor)
    gathered = [torch.empty_like(grad) for _ in range(state.world_size)]
    dist.all_gather(gathered, grad, group=state.process_group)
    reduced = sum_reduction_tree(gathered, tree)
    if state.gradient_postdivide_factor > 1:
        reduced.div_(state.gradient_postdivide_factor)
    grad.copy_(reduced)


class ReferenceLayoutReducer:
    """Apply each flat group's communication without activating None grads.

    Readiness follows actual current flat.grad identity, not cached gradient
    storage from a previous update. All ranks collectively admit the entire
    layout, active mask and generation before any floating-point reduction.
    Any rejected generation poisons this instance: reconstruct it after the
    caller has recovered, rather than reusing possibly partial gradients.
    """

    def __init__(
        self, model: torch.nn.Module, contract: dict[str, Any], process_group: dist.ProcessGroup | None
    ) -> None:
        self.communication = communication_modes(contract)
        self.layout_version = contract["version"]
        # Clipping owns tensor coverage and scalar layout, independently of
        # communication. Its existing version 1 contract remains unchanged.
        self.layout = FlatClipContract(model, {**contract, "version": 1})
        self.process_group = process_group
        self.layout_sha256 = hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.parameters = tuple({id(v.parameter): v.parameter for v in self.layout.views.values()}.values())
        logical_intervals = {}
        for view in self.layout.views.values():
            previous = logical_intervals.setdefault(id(view.parameter), [])
            if any(view.start < end and start < view.end for start, end in previous):
                raise ValueError("Canonical views alias overlapping parameter slices")
            previous.append((view.start, view.end))
        intervals = []
        for parameter in self.parameters:
            if parameter.layout != torch.strided or not parameter.is_contiguous():
                raise ValueError("Reference reduction requires contiguous parameter storage")
            start = parameter.data_ptr()
            end = start + parameter.numel() * parameter.element_size()
            if any(
                device == parameter.device and start < old_end and old_start < end
                for device, old_start, old_end in intervals
            ):
                raise ValueError("Distinct reference parameters alias overlapping storage")
            intervals.append((parameter.device, start, end))
        self._specs = [(p.shape, p.dtype, p.device) for p in self.parameters]
        self.default = default_hooks.DefaultState(process_group)
        self.reduction_trees = reduction_trees(contract, self.default.world_size)
        self.process_group_ranks = (
            dist.get_process_group_ranks(self.default.process_group) if self.layout_version == 3 else None
        )
        self._generation = None
        self._last_generation = -1
        self._ready = {}
        self._errors = []
        self._phase = "idle"

    def begin_update(self, generation: int) -> None:
        """Start a monotonically numbered update; defer errors to admission."""
        if (
            self._errors
            or self._phase not in {"idle", "complete"}
            or type(generation) is not int
            or generation <= self._last_generation
        ):
            self._errors.append("Invalid begin_update phase or generation")
            return
        self._generation = generation
        self._ready.clear()
        self._errors.clear()
        self._phase = "collecting"

    @staticmethod
    def comm_hook(state: ReferenceLayoutReducer, gradient: torch.Tensor) -> None:
        """FSDP NO_SHARD callback: record ownership only; never reduce here."""
        state.mark_ready(gradient)

    def mark_ready(self, gradient: torch.Tensor) -> None:
        if self._phase != "collecting":
            self._errors.append("Gradient readiness outside an active update")
            return
        matches = [p for p in self.parameters if p.grad is gradient]
        if len(matches) != 1:
            self._errors.append("Readiness does not identify one current flat.grad")
            return
        parameter = matches[0]
        key = id(parameter)
        if key in self._ready:
            self._errors.append("Duplicate gradient readiness")
        self._ready[key] = gradient

    def _admission(self, generation: int) -> dict[str, Any]:
        errors = list(self._errors)
        if self._phase != "collecting" or type(generation) is not int or generation != self._generation:
            errors.append("Reduction phase or generation mismatch")
        for parameter, spec in zip(self.parameters, self._specs, strict=True):
            if (parameter.shape, parameter.dtype, parameter.device) != spec:
                errors.append("Parameter storage specification changed after construction")
            gradient = parameter.grad
            ready = self._ready.get(id(parameter))
            if gradient is None:
                if ready is not None:
                    errors.append("Ready gradient disappeared")
                continue
            if ready is not gradient:
                errors.append("Active gradient missing readiness or replaced after readiness")
            if (
                gradient.dtype != parameter.dtype
                or gradient.device != parameter.device
                or gradient.shape != parameter.shape
                or gradient.layout != torch.strided
                or not gradient.is_contiguous()
            ):
                errors.append("Gradient is not contiguous, unsharded storage dtype")
        if any(v.parameter.grad is not None for v in self.layout.excluded):
            errors.append("An excluded parameter acquired a gradient")
        admission = {
            "errors": errors,
            "generation": generation,
            "layout_sha256": self.layout_sha256,
            "mask": [v.parameter.grad is not None for v in self.layout.views.values()],
            "names": list(self.layout.views),
            "predivide": self.default.gradient_predivide_factor,
            "postdivide": self.default.gradient_postdivide_factor,
        }
        if self.layout_version == 3:
            admission.update(reduction_trees=self.reduction_trees, process_group_ranks=self.process_group_ranks)
        return admission

    @torch.no_grad()
    def reduce_(self, generation: int) -> dict[str, Any]:
        """Validate collectively, then communicate in captured group order."""
        local = self._admission(generation)
        gathered = [None] * self.default.world_size
        try:
            dist.all_gather_object(gathered, local, group=self.process_group)
            errors = [(rank, item["errors"]) for rank, item in enumerate(gathered) if item["errors"]]
            descriptors = [{k: v for k, v in item.items() if k != "errors"} for item in gathered]
            if errors or any(item != descriptors[0] for item in descriptors[1:]):
                raise RuntimeError(
                    f"Reference reduction admission failed: {errors}; "
                    "all ranks require identical layout, masks and generation"
                )
            active = 0
            active_local = 0
            peak_bytes = 0
            for pieces, communication, tree in zip(
                self.layout.groups, self.communication, self.reduction_trees, strict=True
            ):
                if not any(view.parameter.grad is not None for view, _ in pieces):
                    continue
                active += 1
                if communication == "local":
                    # Preserve the actual gradient and its storage identity.
                    # Readiness, masks and layout were admitted on all ranks;
                    # this group still participates in clipping and Adam.
                    active_local += 1
                    continue
                size = sum(view.end - view.start for view, _ in pieces)
                packed = pieces[0][0].parameter.new_empty(size)
                offset = 0
                for view, permutation in pieces:
                    count = view.end - view.start
                    shape = tuple(view.shape[index] for index in permutation)
                    target = packed[offset : offset + count].view(shape)
                    gradient = view.gradient()
                    if gradient is None:
                        target.zero_()
                    else:
                        target.copy_(gradient.permute(permutation))
                    offset += count
                if tree is None:
                    default_hooks.allreduce_hook(self.default, packed)
                else:
                    tree_allreduce_hook(self.default, packed, tree)
                offset = 0
                for view, permutation in pieces:
                    count = view.end - view.start
                    gradient = view.gradient()
                    if gradient is not None:
                        shape = tuple(view.shape[index] for index in permutation)
                        inverse = tuple(permutation.index(index) for index in range(len(permutation)))
                        gradient.copy_(packed[offset : offset + count].view(shape).permute(inverse))
                    offset += count
                peak_bytes = max(peak_bytes, packed.numel() * packed.element_size())
                del packed, target
            ready_parameters = len(self._ready)
            self._phase = "complete"
            self._last_generation = generation
            self._ready.clear()
            receipt = {
                "generation": generation,
                "layout_sha256": self.layout_sha256,
                "world_size": self.default.world_size,
                "active_groups": active,
                "ready_parameters": ready_parameters,
                "groups": len(self.layout.groups),
                "peak_packed_bytes": peak_bytes,
                "predivide": self.default.gradient_predivide_factor,
                "postdivide": self.default.gradient_postdivide_factor,
            }
            if self.layout_version >= 2:
                receipt.update(
                    communication=list(self.communication),
                    active_mean_groups=active - active_local,
                    active_local_groups=active_local,
                )
            if self.layout_version == 3:
                receipt.update(
                    reduction_trees=list(self.reduction_trees), process_group_ranks=list(self.process_group_ranks)
                )
            return receipt
        except BaseException:
            self._phase = "failed"
            self._ready.clear()
            raise
