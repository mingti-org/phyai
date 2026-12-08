"""Matched ManiSkill Stage-1 SFT adapter for the existing RLinf worker."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


from enactive.core.common.artifacts import file_sha256 as _sha256
from enactive.training.sft.runtime_config import normalize_image_training_augmentation


def _probe_digest(value):
    if isinstance(value, torch.Tensor):
        data = value.detach().to(device="cpu").contiguous()
        return {
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "sha256": hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "mean": float(data.float().mean()) if data.numel() else 0.0,
            "std": float(data.float().std()) if data.numel() > 1 else 0.0,
        }
    if isinstance(value, dict):
        return {str(key): _probe_digest(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (tuple, list)):
        return [_probe_digest(item) for item in value]
    return None


def _probe_trace(event, payload, path=None):
    path = path or os.environ.get("ENACTIVE_MATCHED_TRACE_PATH")
    if not path:
        return
    # Digesting tensors copies them to CPU; keep that work behind the opt-in.
    record = {"event": event, "payload": _probe_digest(payload)}
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _apply_precision(model, inventory):
    from enactive.core.common.dtype import materialize_model_parameter_precision

    parameters = dict(model.named_parameters(remove_duplicate=False))
    state = model.state_dict()
    overrides = {}
    for name, expected in inventory.items():
        tensor = state.get(name)
        if tensor is None or list(tensor.shape) != expected["shape"]:
            raise ValueError(f"Matched parameter shape/key differs: {name}")
        dtype = expected["dtype"].removeprefix("torch.")
        if dtype not in {"float32", "bfloat16"}:
            raise ValueError(f"Unsupported matched dtype: {dtype}")
        if name in parameters:
            overrides[name] = dtype
    materialize_model_parameter_precision(model, "fp32", overrides)
    if any(parameters[n].dtype != getattr(torch, d) for n, d in overrides.items()):
        raise RuntimeError("Matched parameter precision was not materialized")
    return overrides


def load_matched_stage1_model(
    checkpoint: str | Path,
    *,
    reference_dir: str | Path,
    rlt_config: Any,
    trace_path: str | Path | None = None,
    fp32_patch_path: str | Path | None = None,
    operators: Mapping[str, Any] | None = None,
    training_attention_execution: str | None = None,
    vision_qkv_layout: str | None = None,
    flow_matching_loss_reduction: str | None = None,
) -> nn.Module:
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.models.layerwise.action_flow.representation import configure_representation_structure

    root = Path(reference_dir)
    receipt = json.loads((root / "native-initial.json").read_text())
    if receipt.get("passed") is not True or receipt.get("seed") != 0:
        raise ValueError("Matched seed-zero initialization receipt is required")
    rlt_path = root / "rlt-initial.pt"
    if _sha256(rlt_path) != receipt["rlt_state_sha256"]:
        raise ValueError("RLT initialization digest differs")
    config = LayerwiseModel.config_class.from_pretrained(checkpoint)
    config.apply_operators_override(operators)
    if vision_qkv_layout is not None:
        config.apply_vision_qkv_layout_override(vision_qkv_layout)
    if training_attention_execution is not None:
        config.apply_training_attention_override(training_attention_execution)
    config.apply_flow_matching_loss_reduction_override(flow_matching_loss_reduction)
    model = LayerwiseModel.from_pretrained(checkpoint, config=config, torch_dtype=torch.float32)
    configure_representation_structure(model, rlt_config)
    if fp32_patch_path:
        from safetensors.torch import load_file

        patch = load_file(str(fp32_patch_path), device="cpu")
        incompatible = model.load_state_dict(patch, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Native FP32 parity patch has unexpected keys: {incompatible.unexpected_keys[:8]}")
    model.rlt_module.load_state_dict(torch.load(rlt_path, map_location="cpu", weights_only=True), strict=True)
    overrides = _apply_precision(model, receipt["enactive_expected_forward_state"])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in overrides)
    model.configure_representation_training(enabled=True)
    model.train()
    model._matched_parameter_precision = overrides
    model._matched_reference_receipt_sha256 = _sha256(root / "native-initial.json")

    if trace_path or os.environ.get("ENACTIVE_MATCHED_TRACE_PATH"):
        capture_root = os.environ.get("ENACTIVE_MATCHED_RLT_INPUT_DIR")
        capture_index = [0]

        def trace_rlt_input(_module, args):
            hidden = args[0]
            if capture_root:
                root = Path(capture_root)
                root.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "forward": capture_index[0],
                        "hidden": hidden.detach().cpu(),
                        "mask": args[1].detach().cpu() if len(args) > 1 else None,
                    },
                    root / f"rlt-input-{capture_index[0]:02d}.pt",
                )
                capture_index[0] += 1
            _probe_trace(
                "rlt_input",
                {
                    "hidden": hidden,
                    "hidden_bf16": hidden.to(torch.bfloat16),
                    "mask": args[1] if len(args) > 1 else None,
                },
                trace_path,
            )

        model.rlt_module.register_forward_pre_hook(trace_rlt_input)
    model._matched_trace_path = trace_path
    return model


def _matched_fsdp_mapping_output(_module, _inputs, output):
    """Expose existing tensors to FSDP's dict traversal without copying them."""
    if not isinstance(output, Mapping):
        raise TypeError("Matched flow output must be a mapping")
    return dict(output)


def _retain_shared_parameters_in_root_owner(model):
    """Keep tied parameters in the SFT root that actually enters forward.

    Independently flattening two aliases breaks their identity. The joint
    model also calls decoder children directly, so an intermediate VLM owner
    is not a safe substitute for the outer policy's FSDP forward boundary.
    """
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    shared = [names for names in aliases.values() if len(names) > 1]
    if not shared:
        return
    for names in shared:
        for name in names:
            parts = name.split(".")[:-1]
            # Remove all owners on the alias path; sibling precision leaves
            # keep their existing wrappers. Root FSDP materializes the aliases
            # together before either endpoint can access the weight.
            for length in range(len(parts) + 1):
                module = model.get_submodule(".".join(parts[:length]))
                if getattr(module, "_fsdp_wrap_name", None) == "matched_precision_leaf":
                    del module._fsdp_wrap_name
    root_parameters = {}

    def collect(module):
        for parameter in module.parameters(recurse=False):
            root_parameters[id(parameter)] = parameter
        for child in module.children():
            if getattr(child, "_fsdp_wrap_name", None) != "matched_precision_leaf":
                collect(child)

    collect(model)
    # FSDP use_orig_params=False requires one dtype/gradient policy per flat
    # owner. Reject unsupported shared layouts without altering their ties.
    if len({parameter.dtype for parameter in root_parameters.values()}) != 1:
        raise ValueError("Matched shared parameters require one storage dtype in the outer FSDP owner")
    if len({parameter.requires_grad for parameter in root_parameters.values()}) != 1:
        raise ValueError("Matched shared parameters require one requires_grad policy in the outer FSDP owner")


class EnactiveSFTPolicy(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        action_dim: int = 8,
        trace_path: str | Path | None = None,
        fsdp_wrap_strategy: str = "precision_leaf",
        image_training_augmentation: str | None = None,
    ) -> None:
        super().__init__()
        from enactive.training.rl.policies.sft_fsdp import (
            DECODER_FSDP_WRAP_STRATEGIES,
            GROUPED_FSDP_WRAP_STRATEGIES,
            normalize_fsdp_wrap_strategy,
        )

        self.fsdp_wrap_strategy = normalize_fsdp_wrap_strategy(fsdp_wrap_strategy)
        self.model = model
        self.action_dim = int(action_dim)
        self.image_training_augmentation = normalize_image_training_augmentation(image_training_augmentation)
        self.trace_path = trace_path or getattr(model, "_matched_trace_path", None)
        # Optional native RNG tape for a strict microbatch replay. This is
        # diagnostic-only and stays disabled for ordinary training.
        self._matched_tape_root = os.environ.get("ENACTIVE_MATCHED_TAPE_DIR")
        self._matched_forward_count = 0
        self._no_split_modules = []
        self._no_split_names = ["matched_precision_leaf"]
        for module in model.modules():
            if list(module.parameters(recurse=False)):
                module._fsdp_wrap_name = "matched_precision_leaf"
        # Packed QKV and torch MultiheadAttention read child projection weights
        # functionally; one FSDP owner must materialize them together.
        from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention

        for module in model.modules():
            if isinstance(module, (PackedSiglipAttention, nn.MultiheadAttention)):
                for child in module.modules():
                    if child is not module and hasattr(child, "_fsdp_wrap_name"):
                        del child._fsdp_wrap_name
                module._fsdp_wrap_name = "matched_precision_leaf"
        # Action boundary projections use an explicit functional FP32 linear,
        # so their child __call__ is intentionally not entered. Materialize
        # them in the flow owner's real forward instead, preserving that
        # arithmetic and all other selective-precision leaf owners.
        from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator

        for module in model.modules():
            if isinstance(module, LayerwiseFlowMatchingGenerator):
                projections = (module.action_in_proj, module.action_out_proj)
                if all(projection is not None for projection in projections):
                    for projection in projections:
                        if hasattr(projection, "_fsdp_wrap_name"):
                            del projection._fsdp_wrap_name
                    module._fsdp_wrap_name = "matched_precision_leaf"
                    # FSDP does not visit UserDict/BatchFeature outputs when
                    # registering its backward hooks. The SFT consumers use
                    # mapping operations, so expose the same tensors as dict.
                    if not any(hook is _matched_fsdp_mapping_output for hook in module._forward_hooks.values()):
                        module.register_forward_hook(_matched_fsdp_mapping_output)
        _retain_shared_parameters_in_root_owner(model)
        if self.fsdp_wrap_strategy in GROUPED_FSDP_WRAP_STRATEGIES:
            from enactive.training.rl.policies.sft_fsdp import configure_grouped_wrapping

            configure_grouped_wrapping(self)
            if self.fsdp_wrap_strategy in DECODER_FSDP_WRAP_STRATEGIES:
                from enactive.training.rl.policies.sft_fsdp import configure_decoder_grouped_wrapping

                configure_decoder_grouped_wrapping(self)
            if self.fsdp_wrap_strategy == "flow_grouped_preserve_clip":
                from enactive.training.rl.policies.sft_fsdp import configure_flow_grouped_wrapping

                configure_flow_grouped_wrapping(self)

    def prepare_batch(self, data: Any) -> dict[str, Any]:
        from enactive.modeling.models.layerwise.action_flow.runtime import build_pi05_normalized_batch

        observation, actions = data
        device = next(self.model.parameters()).device

        # Preserve image precision while transferring the observation. Native
        # model-side resize/augmentation must run on the same device as forward,
        # not in a CPU data worker before the transfer.
        def move(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=device, non_blocking=True)
            if isinstance(value, np.ndarray):
                if not value.flags.writeable or any(stride < 0 for stride in value.strides):
                    value = value.copy()
                return torch.as_tensor(value, device=device)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        values = move(observation if isinstance(observation, dict) else vars(observation))
        if os.environ.get("ENACTIVE_MATCHED_NATIVE_PREPROCESS") == "1":
            # The RLinf Pi0 SFT path applies this model-side conversion after
            # the dataset fixture. Keep it opt-in for parity probes so normal
            # Enactive input ownership is unchanged.
            from rlinf.models.embodiment.openpi_rlinf.modules.model import (
                Observation,
                preprocess_observation,
            )

            observation = Observation(**values) if "images" in values else Observation.from_observation_like(values)
            observation = preprocess_observation(observation, train=True)
            values = vars(observation)
        inputs = build_pi05_normalized_batch(
            self.model,
            images=values["images"],
            image_masks=values["image_masks"],
            state=values["state"],
            tokenized_prompt=values["tokenized_prompt"],
            tokenized_prompt_mask=values["tokenized_prompt_mask"],
            actions=actions.to(device=device, non_blocking=True),
            valid_action_dim=self.action_dim,
        )
        return self.model.adapt_model_inputs(
            inputs,
            training=self.training,
            image_training_augmentation=self.image_training_augmentation,
        )

    def forward(
        self,
        *,
        forward_type: Any,
        data: Any,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> Any:
        from rlinf.models.embodiment.base_policy import ForwardType

        if forward_type != ForwardType.SFT:
            raise ValueError("Matched SFT adapter accepts only ForwardType.SFT")
        # The matched control normally follows each worker's native RNG stream.
        # A seed override is available only for deterministic native/Enactive
        # tensor-parity probes; it is intentionally opt-in and does not alter
        # ordinary training runs.
        probe_seed = os.environ.get("ENACTIVE_MATCHED_FLOW_SEED")
        prepared = self.prepare_batch(data)
        _probe_trace("prepared_inputs", prepared, self.trace_path)
        tape_noise = tape_time = None
        if self._matched_tape_root:
            step, index = divmod(self._matched_forward_count, 8)
            tape_path = Path(self._matched_tape_root) / f"step-{step}" / "tape.pt"
            if not tape_path.is_file():
                raise FileNotFoundError(f"Matched native flow tape is missing: {tape_path}")
            tape = torch.load(tape_path, map_location="cpu", weights_only=True)
            tape_noise = tape["noise"][index : index + 1].to(device=next(self.model.parameters()).device)
            tape_time = tape["time"][index : index + 1].to(device=next(self.model.parameters()).device)
        elif probe_seed is not None:
            # Reset after input adaptation so the probe controls the same flow
            # noise/time draws as the native Pi0 SFT method. Both generators
            # matter here: torch.randn for flow noise follows the CUDA
            # generator when the model is on GPU, while Beta.sample uses the
            # CPU generator.
            seed = int(probe_seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        result = self.model(
            **prepared,
            noise=tape_noise if tape_noise is not None else noise,
            time=tape_time if tape_time is not None else time,
            compute_lm_loss=False,
        )
        self._matched_forward_count += 1
        return {"loss": result["loss"], "vla_loss": result["loss_action"], "rlt_loss": result["loss_representation"]}
