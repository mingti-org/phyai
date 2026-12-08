"""Optional matched SFT wrapping with the original logical clipping groups.

This is an execution policy, not a parameter or reduction precision policy.
The default leaf wrapping remains owned by :mod:`sft_matched`.  The grouped
options combine homogeneous modules at their existing forward boundaries. An
explicit decoder option includes unused outputs in an active flat parameter,
materializing zero gradients and applying Adam state/weight decay to them.
NO_SHARD is required: changing reduce-scatter partitions would
require a separate distributed numerical contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


DECODER_FSDP_WRAP_STRATEGIES = (
    "decoder_grouped_preserve_clip",
    "decoder_grouped_include_unused",
    "flow_grouped_preserve_clip",
)
GROUPED_FSDP_WRAP_STRATEGIES = ("grouped_preserve_clip", *DECODER_FSDP_WRAP_STRATEGIES)
FSDP_WRAP_STRATEGIES = ("precision_leaf", *GROUPED_FSDP_WRAP_STRATEGIES)
FSDP_TENSOR_VIEW_SETTERS = ("checked", "guarded_direct")
_MARKER = "matched_precision_leaf"


def normalize_fsdp_wrap_strategy(value: str | None) -> str:
    value = "precision_leaf" if value is None else str(value)
    if value not in FSDP_WRAP_STRATEGIES:
        raise ValueError(f"fsdp_wrap_strategy must be one of {FSDP_WRAP_STRATEGIES}; got {value!r}")
    return value


def normalize_fsdp_tensor_view_setter(value: str | None) -> str:
    value = "checked" if value is None else str(value)
    if value not in FSDP_TENSOR_VIEW_SETTERS:
        raise ValueError(f"fsdp_tensor_view_setter must be one of {FSDP_TENSOR_VIEW_SETTERS}; got {value!r}")
    return value


def validate_fsdp_tensor_view_setter_config(
    actor_config: Any,
    *,
    wrap_strategy: str,
    setter: str,
) -> None:
    if normalize_fsdp_tensor_view_setter(setter) == "checked":
        return
    if wrap_strategy not in GROUPED_FSDP_WRAP_STRATEGIES:
        raise ValueError("guarded_direct tensor views require an explicit matched grouped wrap strategy")
    validate_grouped_fsdp_config(actor_config)
    if actor_config.get("enable_offload", False):
        raise ValueError("guarded_direct tensor views do not support actor offload")


def _validate_tensor_view_slot(module: nn.Module, name: str) -> None:
    cls = type(module)
    if (
        cls.__setattr__ is not nn.Module.__setattr__
        or cls.__delattr__ is not nn.Module.__delattr__
        or cls.__getattribute__ is not nn.Module.__getattribute__
        or cls.__getattr__ is not nn.Module.__getattr__
    ):
        raise ValueError(f"guarded_direct cannot bypass custom attribute semantics: {cls.__name__}.{name}")
    missing = object()
    if inspect.getattr_static(cls, name, missing) is not missing:
        raise ValueError(f"guarded_direct rejects a class-level parameter descriptor/attribute: {cls.__name__}.{name}")
    if name in module._modules or name in module._buffers:
        raise ValueError(f"guarded_direct parameter slot collides with a registered module/buffer: {name}")


def install_guarded_direct_tensor_views(model: FSDP) -> dict[str, Any]:
    """Select upstream's tensor-only fast setter on validated local FSDP handles.

    Install once after wrapping and before execution. Parameter assignment stays
    on upstream's checked setter for state-dict/summon/checkpoint operations.
    No class, environment, hook, tensor view or precision policy is replaced.
    Unsupported PyTorch handle layouts fail before any handle is changed.
    """
    from torch.distributed.fsdp import _flat_param

    if not isinstance(model, FSDP):
        raise TypeError("guarded_direct requires the actual FSDP root")
    if getattr(model.module, "fsdp_wrap_strategy", None) not in GROUPED_FSDP_WRAP_STRATEGIES:
        raise ValueError("guarded_direct tensor views require an explicit matched grouped wrap strategy")
    safe = getattr(_flat_param, "_safe_setattr_tensor_or_param", None)
    direct = getattr(_flat_param, "_unsafe_setattr_tensor", None)
    if not callable(safe) or not callable(direct):
        raise RuntimeError("Installed PyTorch does not expose the supported FSDP tensor setters")
    if nn.modules.module._global_parameter_registration_hooks:
        raise ValueError("guarded_direct does not support active global parameter-registration hooks")
    selected, slots, aliases = [], 0, 0
    for owner in model.modules():
        if not isinstance(owner, FSDP) or owner._handle is None:
            continue
        handle = owner._handle
        if (
            handle._use_orig_params
            or handle.uses_sharded_strategy
            or handle._offload_params
            or handle._uses_param_mixed_precision
        ):
            raise ValueError(
                "guarded_direct requires NO_SHARD/use_orig_params=False, no offload, "
                "and original parameter storage dtype"
            )
        if getattr(handle, "_setattr_tensor", None) is not safe or getattr(handle, "_setattr_param", None) is not safe:
            raise ValueError(
                "guarded_direct requires original checked tensor and Parameter setters; "
                "do not combine with a prior install or global unsafe-setattr override"
            )
        for info in handle.flat_param._param_infos:
            _validate_tensor_view_slot(info.module, info.param_name)
            slots += 1
        for info in handle.flat_param._shared_param_infos:
            _validate_tensor_view_slot(info.module, info.param_name)
            aliases += 1
        selected.append(handle)
    if not selected:
        raise ValueError("guarded_direct requires at least one materialized FSDP handle")
    # Validate every owner before changing any: no partial installation on error.
    for handle in selected:
        handle._setattr_tensor = direct
    return {
        "strategy": "guarded_direct",
        "version": 1,
        "selected_handles": len(selected),
        "parameter_slots": slots,
        "shared_slots": aliases,
        "parameter_setter": "checked",
    }


@dataclass(frozen=True)
class LogicalFlatGroup:
    """One original FSDP flat parameter, before coalescing its forward owner."""

    owner: str
    names: tuple[str, ...]
    numels: tuple[int, ...]
    dtype: str
    requires_grad: bool


def _baseline_groups(policy: nn.Module) -> tuple[LogicalFlatGroup, ...]:
    owners = [("", policy)] + [
        (name, module)
        for name, module in policy.named_modules()
        if name and getattr(module, "_fsdp_wrap_name", None) == _MARKER
    ]
    groups, seen = [], set()
    for owner_name, owner in owners:
        parameters = []

        def visit(module, prefix, parameters=parameters):
            for name, parameter in module.named_parameters(recurse=False):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    parameters.append((".".join(filter(None, (prefix, name))), parameter))
            for name, child in module.named_children():
                if getattr(child, "_fsdp_wrap_name", None) != _MARKER:
                    visit(child, ".".join(filter(None, (prefix, name))))

        visit(owner, owner_name)
        if not parameters:
            continue
        dtypes = {str(p.dtype) for _, p in parameters}
        trainable = {p.requires_grad for _, p in parameters}
        if len(dtypes) != 1 or len(trainable) != 1:
            raise ValueError(f"Original matched FSDP owner is not homogeneous: {owner_name}")
        groups.append(
            LogicalFlatGroup(
                owner_name,
                tuple(n for n, _ in parameters),
                tuple(p.numel() for _, p in parameters),
                dtypes.pop(),
                trainable.pop(),
            )
        )
    if seen != {id(p) for p in policy.parameters()}:
        raise RuntimeError("Original matched FSDP logical plan omitted parameters")
    return tuple(groups)


def configure_grouped_wrapping(policy: nn.Module) -> dict[str, Any]:
    """Record the leaf contract, then coalesce only supported real call owners.

    Keep the packed vision attention as its own owner: the input dtype query
    uses that boundary, and removing it would change activation precision.
    The Gemma decoder itself is deliberately not wrapped; joint execution calls
    its projection children directly.
    """
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer
    from enactive.modeling.components.representation_tokens import RLTSelfAttentionLayer
    from enactive.modeling.components.vlm.language_arithmetic import CompiledGLUGemmaMLP
    from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention
    from enactive.modeling.components.vlm.vision_attention import admitted_packed_attention_types

    groups = _baseline_groups(policy)
    admitted_attention_types = admitted_packed_attention_types()
    selected, unchanged = [], []
    occurrences = {}
    for _, parameter in policy.named_parameters(remove_duplicate=False):
        occurrences[id(parameter)] = occurrences.get(id(parameter), 0) + 1
    supported = {SiglipEncoderLayer, CompiledGLUGemmaMLP, RLTSelfAttentionLayer}
    for name, module in policy.named_modules():
        if type(module) not in supported:
            continue
        parameters = list(module.parameters())
        if any(occurrences[id(parameter)] > 1 for parameter in parameters):
            unchanged.append({"name": name, "reason": "shared parameter remains in its existing owner"})
            continue
        if len({p.dtype for p in parameters}) != 1 or len({p.requires_grad for p in parameters}) != 1:
            raise ValueError(f"Grouped forward owner must have homogeneous dtype and requires_grad: {name}")
        if any("forward" in child.__dict__ for child in module.modules()):
            raise ValueError(f"Grouped wrapping cannot validate a custom forward: {name}")
        if type(module) is SiglipEncoderLayer and type(module.self_attn) not in admitted_attention_types:
            if isinstance(module.self_attn, PackedSiglipAttention):
                raise ValueError("Grouped vision wrapping requires an admitted packed SigLIP parent owner")
            unchanged.append({"name": name, "reason": "packed vision attention required"})
            continue
        if type(module) is CompiledGLUGemmaMLP:
            allowed_paths = {"", "gate_proj", "up_proj", "down_proj", "act_fn"}
            parameter_owners = {"gate_proj", "up_proj", "down_proj"}
        elif type(module) is SiglipEncoderLayer:
            allowed_paths = {
                "",
                "layer_norm1",
                "layer_norm2",
                "self_attn",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "mlp",
                "mlp.activation_fn",
                "mlp.fc1",
                "mlp.fc2",
            }
            parameter_owners = {
                "layer_norm1",
                "layer_norm2",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "mlp.fc1",
                "mlp.fc2",
            }
        else:
            allowed_paths = {
                "",
                "self_norm",
                "self_attn",
                "self_attn.out_proj",
                "mlp_norm",
                "mlp",
                "mlp.0",
                "mlp.1",
                "mlp.2",
                "mlp.2.proj",
                "mlp.3",
            }
            parameter_owners = {
                "self_norm",
                "self_attn",
                "self_attn.out_proj",
                "mlp_norm",
                "mlp.0",
                "mlp.2.proj",
                "mlp.3",
            }
        if set(dict(module.named_modules())) - allowed_paths:
            raise ValueError(f"Grouped forward owner contains a subtree outside its forward contract: {name}")
        # Aliases must remain in the existing outer owner; never reintroduce
        # independent flattening of an endpoint of a tied parameter.
        local_ids = [id(p) for _, p in module.named_parameters(remove_duplicate=False)]
        if len(local_ids) != len(set(local_ids)):
            raise ValueError(f"Grouped wrapping does not accept a shared parameter inside {name}")
        # These exact forward classes use every ordinary Linear/LayerNorm/MHA
        # parameter whenever called. Reject extra registered or custom leaf
        # parameters: silently merging an unused leaf would turn None into a
        # zero gradient and incorrectly activate Adam weight decay.
        for child_name, child in module.named_modules():
            direct = {key for key, value in child._parameters.items() if value is not None}
            if not direct:
                continue
            if child_name not in parameter_owners:
                raise ValueError(f"Grouped forward owner has parameters in an inactive subtree: {name}.{child_name}")
            if type(child) in {nn.Linear, nn.LayerNorm, nn.modules.linear.NonDynamicallyQuantizableLinear}:
                allowed = {"weight", "bias"}
            elif type(child) is nn.MultiheadAttention:
                allowed = {
                    "in_proj_weight",
                    "in_proj_bias",
                    "q_proj_weight",
                    "k_proj_weight",
                    "v_proj_weight",
                    "bias_k",
                    "bias_v",
                }
            else:
                raise ValueError(f"Grouped forward owner contains a custom parameter leaf: {name}")
            if direct - allowed:
                raise ValueError(f"Grouped forward owner contains parameters outside its forward contract: {name}")
        selected.append((name, module))
    if not selected:
        raise ValueError("grouped_preserve_clip found no supported homogeneous forward owners")
    for name, module in selected:
        for child in module.modules():
            if hasattr(child, "_fsdp_wrap_name"):
                del child._fsdp_wrap_name
        module._fsdp_wrap_name = _MARKER
        if type(module) is SiglipEncoderLayer:
            module.self_attn._fsdp_wrap_name = _MARKER
    policy._matched_logical_flat_groups = groups
    payload = [
        dict(owner=g.owner, names=g.names, numels=g.numels, dtype=g.dtype, requires_grad=g.requires_grad)
        for g in groups
    ]
    receipt = {
        "strategy": "grouped_preserve_clip",
        "baseline_groups": len(groups),
        "coalesced_modules": [{"name": name, "class": type(module).__name__} for name, module in selected],
        "unchanged_modules": unchanged,
        "logical_group_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "clip_precision": "original dtype and original logical flat groups",
        "sharding_strategy": "no_shard",
        "use_orig_params": False,
    }
    policy._matched_fsdp_wrap_receipt = receipt
    return receipt


def _clean_name(name: str) -> str:
    return ".".join(part for part in name.split(".") if part != "_fsdp_wrapped_module")


def _resolve_groups(model: FSDP):
    if not isinstance(model, FSDP):
        raise TypeError("Grouped clipping requires the actual FSDP root")
    groups = getattr(model.module, "_matched_logical_flat_groups", None)
    if groups is None:
        raise ValueError("Grouped clipping requires the pre-wrap logical group contract")
    slices = {}
    for owner_name, owner in model.named_modules():
        if not isinstance(owner, FSDP) or owner._handle is None:
            continue
        handle, flat = owner._handle, owner._handle.flat_param
        if handle.uses_sharded_strategy or owner._use_orig_params:
            raise ValueError("grouped_preserve_clip requires NO_SHARD and use_orig_params=False")
        if getattr(owner, "mixed_precision", None) is not None:
            precision = owner.mixed_precision
            if precision.param_dtype is not None or precision.reduce_dtype is not None:
                raise ValueError(
                    "grouped_preserve_clip preserves storage-dtype gradients; mixed FSDP dtypes are unsupported"
                )
        offset = 0
        for fqn, numel in zip(flat._fqns, flat._numels, strict=True):
            name = ".".join(filter(None, (_clean_name(owner_name), _clean_name(fqn))))
            if name in slices:
                raise RuntimeError(f"A logical parameter has multiple FSDP owners: {name}")
            slices[name] = (flat, offset, offset + numel)
            offset += numel
        if offset != flat.numel():
            raise ValueError("Grouped clipping does not support flat parameter padding")
    if set(slices) != {name for group in groups for name in group.names}:
        raise RuntimeError("Actual FSDP parameter coverage differs from the baseline group contract")
    resolved = []
    for group in groups:
        parts = [slices[name] for name in group.names]
        if any(
            str(p.dtype) != group.dtype or p.requires_grad != group.requires_grad or end - start != numel
            for (p, start, end), numel in zip(parts, group.numels, strict=True)
        ):
            raise RuntimeError(f"Actual FSDP shape/dtype differs from the baseline: {group.owner}")
        # Most baseline groups are contiguous subranges of a new flat owner.
        # Coalesce adjacent ranges without changing any scalar or accumulation.
        merged = []
        for flat, start, end in parts:
            if merged and merged[-1][0] is flat and merged[-1][2] == start:
                merged[-1] = (flat, merged[-1][1], end)
            else:
                merged.append((flat, start, end))
        resolved.append(tuple(merged))
    return tuple(resolved)


@torch.no_grad()
def clip_grad_norm_preserving_groups_(model: FSDP, max_norm: float, norm_type: float = 2.0) -> torch.Tensor:
    """Run PyTorch's original clip implementation on baseline-shaped gradients.

    No FP32/FP64 cast is introduced. Group order, dtype grouping, foreach norm,
    final norm and coefficient arithmetic are all selected by the same PyTorch
    function as the default NO_SHARD strategy. Contiguous views clip the real
    gradient directly; rare concatenated groups are copied back exactly once.
    """
    resolved = getattr(model, "_matched_resolved_clip_groups", None)
    if resolved is None:
        resolved = _resolve_groups(model)
        model._matched_resolved_clip_groups = resolved
    proxies, copies = [], []
    for parts in resolved:
        present = [flat.grad is not None for flat, _, _ in parts]
        if not any(present):
            continue
        if not all(present):
            raise RuntimeError("A baseline logical group has inconsistent gradient presence")
        gradients = [flat.grad[start:end] for flat, start, end in parts]
        if any(gradient.dtype != flat.dtype for gradient, (flat, _, _) in zip(gradients, parts, strict=True)):
            raise RuntimeError("Grouped clipping requires original storage-dtype gradients")
        gradient = gradients[0] if len(gradients) == 1 else torch.cat(gradients)
        proxies.append(SimpleNamespace(grad=gradient))
        if len(gradients) > 1:
            copies.append((gradient, gradients))
    total_norm = torch.nn.utils.clip_grad_norm_(proxies, max_norm, norm_type)
    for combined, destinations in copies:
        offset = 0
        for destination in destinations:
            destination.copy_(combined[offset : offset + destination.numel()])
            offset += destination.numel()
    return total_norm


class GroupedClipStrategy:
    """Delegate the native strategy, replacing only its explicit clip callback."""

    def __init__(self, strategy):
        self._delegate = strategy

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def clip_grad_norm_(self, model: nn.Module, norm_type: float = 2.0) -> float:
        return (
            clip_grad_norm_preserving_groups_(
                model,
                float(self._delegate.cfg.optim.clip_grad),
                norm_type,
            )
            .cpu()
            .item()
        )


class NativeCheckpointStrategy:
    """Select an existing upstream checkpoint format without a new serializer."""

    def __init__(self, strategy, *, checkpoint_format):
        if checkpoint_format not in {"dcp", "local_shard"}:
            raise ValueError("checkpoint_format must be dcp or local_shard")
        self._delegate = strategy
        self.checkpoint_format = checkpoint_format

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def save_checkpoint(self, *args: Any, **kwargs: Any) -> Any:
        return self._delegate.save_checkpoint(*args, checkpoint_format=self.checkpoint_format, **kwargs)

    def load_checkpoint(self, *args: Any, **kwargs: Any) -> Any:
        return self._delegate.load_checkpoint(*args, checkpoint_format=self.checkpoint_format, **kwargs)


def validate_grouped_fsdp_config(actor_config: Any) -> None:
    """Reject unsupported training geometry before allocating model parameters."""
    config = actor_config.fsdp_config
    mixed = config.get("mixed_precision", {}) or {}
    if (
        config.get("sharding_strategy", "full_shard") != "no_shard"
        or config.get("use_orig_params", False)
        or str(config.get("strategy", "fsdp2")).lower() != "fsdp"
        or config.get("cpu_offload", False)
        or config.get("amp_autocast", {}).get("enabled", False)
        or mixed.get("param_dtype") is not None
        or mixed.get("reduce_dtype") is not None
    ):
        raise ValueError(
            "grouped_preserve_clip requires FSDP1 NO_SHARD, use_orig_params=False, "
            "no CPU offload/AMP, and original parameter/reduction dtypes"
        )
    if config.get("wrap_policy") or config.get("disable", False):
        raise ValueError("grouped_preserve_clip owns the matched automatic wrap policy")
    if actor_config.get("optim", {}).get("lr_multipliers"):
        raise ValueError("grouped_preserve_clip does not support parameter-name learning-rate groups")


def configure_decoder_grouped_wrapping(policy: nn.Module) -> dict[str, Any]:
    """Owner-only extension using the installed decoder call boundary.

    Preserve every norm owner. The default also preserves the final prefix's
    unused output/MLP owners; ``decoder_grouped_include_unused`` puts those
    parameters in the layer's active flat, giving them real zero gradients.
    No projection, normalization or attention forward method is replaced.
    """
    from transformers.models.gemma.modeling_gemma import GemmaAttention, GemmaDecoderLayer
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import ParameterFreeRMSNorm
    from enactive.modeling.components.vlm.language_arithmetic import CompiledGLUGemmaMLP
    from enactive.modeling.components.vlm.layer_call import _call_boundary_class
    from enactive.modeling.components.vlm.paligemma import PaliGemmaDecoderAdapter
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

    flow = policy.model.generator.flow_model
    decoder = flow._decoder()
    if type(decoder) is not PaliGemmaDecoderAdapter or not decoder.supports_fsdp_layer_forward:
        raise ValueError("Decoder grouping requires the existing PaliGemma layer call boundary")
    if not flow._joint_training_attention() or not flow._use_split_adarms():
        raise ValueError("Decoder grouping requires joint training with split_per_norm AdaRMS")
    flow._validate_joint_attention()
    sides = (("prefix", decoder.layers(flow._ensure_bound())), ("suffix", decoder.layers(flow.generator_model)))
    allowed = {
        "",
        "self_attn",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.act_fn",
        "input_layernorm",
        "post_attention_layernorm",
    }
    occurrences = {}
    for _, parameter in policy.named_parameters(remove_duplicate=False):
        occurrences[id(parameter)] = occurrences.get(id(parameter), 0) + 1
    selected = []
    for side, layers in sides:
        for index, layer in enumerate(layers):
            if type(layer) is not _call_boundary_class(GemmaDecoderLayer):
                raise ValueError("Decoder grouping requires the installed ordinary Gemma layer boundary")
            modules = dict(layer.named_modules())
            if set(modules) != allowed or any("forward" in child.__dict__ for child in modules.values()):
                raise ValueError("Decoder grouping rejects custom forwards or extra decoder subtrees")
            if type(layer.self_attn) is not GemmaAttention or type(layer.mlp) is not CompiledGLUGemmaMLP:
                raise ValueError("Decoder grouping requires ordinary Gemma attention and compiled GLU")
            expected_norm = GemmaRMSNorm if side == "prefix" else ParameterFreeRMSNorm
            if (
                type(layer.input_layernorm) is not expected_norm
                or type(layer.post_attention_layernorm) is not expected_norm
            ):
                raise ValueError("Decoder grouping requires the existing norm layout")
            projection_paths = {
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            }
            for name, child in modules.items():
                params = {key for key, value in child._parameters.items() if value is not None}
                if name in projection_paths:
                    if type(child) is not nn.Linear or params - {"weight", "bias"}:
                        raise ValueError("Decoder grouping requires ordinary projection parameter owners")
                elif name in {"input_layernorm", "post_attention_layernorm"}:
                    if params - {"weight"}:
                        raise ValueError("Decoder grouping rejects extra norm parameters")
                elif params:
                    raise ValueError("Decoder grouping rejects parameters outside its forward contract")
            keep_last_outputs = (
                side == "prefix"
                and index == len(layers) - 1
                and policy.fsdp_wrap_strategy != "decoder_grouped_include_unused"
            )
            promoted = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
            if not keep_last_outputs:
                promoted.extend((layer.self_attn.o_proj, layer.mlp))
            parameters = [parameter for module in promoted for parameter in module.parameters()]
            if len({p.dtype for p in parameters}) != 1 or len({p.requires_grad for p in parameters}) != 1:
                raise ValueError("Decoder grouping requires homogeneous projections and MLP")
            if any(occurrences[id(p)] != 1 for p in parameters):
                raise ValueError("Decoder grouping rejects shared projection parameters")
            # Unused norms remain separate even in same-dtype configurations.
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                if list(norm.parameters()) and getattr(norm, "_fsdp_wrap_name", None) != _MARKER:
                    raise ValueError("Decoder grouping requires existing norm parameter ownership")
            selected.append((side, index, layer, promoted, keep_last_outputs))
    for _, _, layer, promoted, _ in selected:
        for module in promoted:
            for child in module.modules():
                if hasattr(child, "_fsdp_wrap_name"):
                    del child._fsdp_wrap_name
        layer._fsdp_wrap_name = _MARKER
    receipt = dict(policy._matched_fsdp_wrap_receipt)
    strategy = (
        "decoder_grouped_include_unused"
        if policy.fsdp_wrap_strategy == "decoder_grouped_include_unused"
        else "decoder_grouped_preserve_clip"
    )
    receipt.update(
        strategy=strategy,
        decoder_owners=[
            {"side": side, "index": index, "preserved_last_prefix_outputs": kept}
            for side, index, _, _, kept in selected
        ],
    )
    # The existing SigLIP parent grouping has already validated every subtree,
    # parameter, dtype and shared alias. Its actual forward enters attention.
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer
    from enactive.modeling.components.vlm.vision_attention import admitted_packed_attention_types

    vision_layers = []
    for name, module in policy.named_modules():
        if type(module) is not SiglipEncoderLayer:
            continue
        if (
            getattr(module, "_fsdp_wrap_name", None) != _MARKER
            or type(module.self_attn) not in admitted_packed_attention_types()
            or getattr(module.self_attn, "_fsdp_wrap_name", None) != _MARKER
        ):
            raise ValueError("Decoder vision grouping requires an admitted packed SigLIP parent owner")
        if type(module.self_attn.q_proj) is not nn.Linear:
            raise ValueError("Decoder vision grouping requires ordinary live-weight Q projection")
        vision_layers.append((name, module))
    if not vision_layers:
        raise ValueError("Decoder vision grouping requires admitted SigLIP encoder layers")
    for _, module in vision_layers:
        del module.self_attn._fsdp_wrap_name
        module.self_attn._enactive_qkv_parent_precision_owner = True
    receipt.update(
        vision_attention_owner="encoder_layer",
        vision_attention_owner_version=1,
        vision_attention_owner_layers=[name for name, _ in vision_layers],
    )
    policy._matched_fsdp_wrap_receipt = receipt
    return receipt


def configure_flow_grouped_wrapping(policy: nn.Module) -> dict:
    """Keep homogeneous time/AdaRMS projections in the existing FP32 flow owner.

    The flow's real forward already materializes its functional action
    projections. Reuse that boundary without changing any model arithmetic.
    Retain the original logical groups for clipping and communication.
    """
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator

    if policy.fsdp_wrap_strategy != "flow_grouped_preserve_clip":
        raise ValueError("Flow grouping requires its explicit FSDP wrap strategy")
    flow = policy.model.generator.flow_model
    if (
        type(flow) is not LayerwiseFlowMatchingGenerator
        or "forward" in flow.__dict__
        or not flow._joint_training_attention()
        or not flow._use_split_adarms()
    ):
        raise ValueError("Flow grouping requires the ordinary joint split-AdaRMS forward")
    if getattr(flow, "_fsdp_wrap_name", None) != _MARKER:
        raise ValueError("Flow grouping requires the existing functional projection owner")
    selected = [("action_time_mlp_in", flow.action_time_mlp_in), ("action_time_mlp_out", flow.action_time_mlp_out)]
    layer_count = len(flow._decoder().layers(flow.generator_model))
    for prefix in ("adarms_input_proj", "adarms_post_proj"):
        projections = getattr(flow, prefix)
        if type(projections) is not nn.ModuleList or len(projections) != layer_count:
            raise ValueError(f"Flow grouping requires exactly one {prefix} projection per decoder layer")
        selected.extend((f"{prefix}.{index}", module) for index, module in enumerate(projections))
    selected.append(("adarms_final_proj", flow.adarms_final_proj))
    occurrences = {}
    for _, parameter in policy.named_parameters(remove_duplicate=False):
        occurrences[id(parameter)] = occurrences.get(id(parameter), 0) + 1
    for name, module in selected:
        if type(module) is not nn.Linear or getattr(module, "_fsdp_wrap_name", None) != _MARKER:
            raise ValueError(f"Flow grouping requires an ordinary independently owned projection: {name}")
        if (
            module._modules
            or set(module._parameters) != {"weight", "bias"}
            or "forward" in module.__dict__
            or any(not isinstance(parameter, nn.Parameter) for parameter in module._parameters.values())
        ):
            raise ValueError(f"Flow grouping rejects custom projection parameters or forwards: {name}")
        if any(
            parameter.dtype != torch.float32 or not parameter.requires_grad or occurrences[id(parameter)] != 1
            for parameter in module.parameters()
        ):
            raise ValueError(f"Flow grouping requires unique trainable FP32 projections: {name}")
    for module in (flow.action_in_proj, flow.action_out_proj):
        if any(parameter.dtype != torch.float32 or not parameter.requires_grad for parameter in module.parameters()):
            raise ValueError("Existing flow storage must remain uniformly trainable FP32")
    if getattr(flow.state_proj, "_fsdp_wrap_name", None) != _MARKER:
        raise ValueError("Flow grouping preserves independent state projection ownership")
    original = [group for group in policy._matched_logical_flat_groups if group.owner == "model.generator.flow_model"]
    expected = tuple(
        f"model.generator.flow_model.{name}.{key}"
        for name in ("action_in_proj", "action_out_proj")
        for key in ("weight", "bias")
    )
    if len(original) != 1 or original[0].names != expected:
        raise ValueError("Flow grouping requires the original action projection logical group")
    # This original group must remain contiguous for logical communication.
    # Reorder registrations only; module paths, Parameter objects and forwards
    # are unchanged. This new layout is explicit in the exact-resume receipt.
    order_before = list(flow._modules)
    reordered = {}
    for name, module in flow._modules.items():
        if name == "action_out_proj":
            continue
        reordered[name] = module
        if name == "action_in_proj":
            reordered["action_out_proj"] = flow.action_out_proj
    flow._modules.clear()
    flow._modules.update(reordered)
    for _, module in selected:
        del module._fsdp_wrap_name
    receipt = dict(policy._matched_fsdp_wrap_receipt)
    receipt.update(
        strategy="flow_grouped_preserve_clip",
        flow_projection_owner={
            "version": 1,
            "owner": "model.generator.flow_model",
            "promoted": [name for name, _ in selected],
            "preserved_independent": ["state_proj"],
            "registration_order_before": order_before,
            "registration_order_after": list(flow._modules),
            "original_action_flat_contiguous": True,
        },
    )
    policy._matched_fsdp_wrap_receipt = receipt
    return receipt
