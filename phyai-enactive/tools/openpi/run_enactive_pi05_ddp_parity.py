#!/usr/bin/env python3
"""Run one Enactive pi0.5 DDP step from an official JAX fixture."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np


PARAMETER_NAMES = (
    "generator.flow_model.action_in_proj.weight",
    "generator.flow_model.action_out_proj.weight",
    "generator.flow_model.action_time_mlp_in.weight",
    "generator.flow_model.generator_model.layers.0.self_attn.q_proj.weight",
    "understander.model.language_model.layers.0.self_attn.q_proj.weight",
)


def _adamw_first_step_update(
    torch,
    parameter,
    gradient,
    *,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
):
    """Return AdamW's mathematical update before FP32 parameter writeback."""
    first_moment = gradient * (1.0 - beta1)
    second_moment = gradient.square() * (1.0 - beta2)
    denominator = second_moment.sqrt() / ((1.0 - beta2) ** 0.5) + epsilon
    adam_update = -(learning_rate / (1.0 - beta1)) * first_moment / denominator
    return adam_update - learning_rate * weight_decay * parameter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    return parser.parse_args()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _configure_torch(torch) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def _install_vision_diagnostic_hooks(model, *, rank: int) -> tuple[dict[str, Any], list]:
    captures: dict[str, Any] = {}
    if rank != 0:
        return captures, []

    core_model = getattr(model.understander, "model", model.understander)
    vision_model = core_model.vision_tower.vision_model
    handles = []

    def capture(name: str):
        def hook(_module, _inputs, output):
            if name not in captures:
                value = output.last_hidden_state if hasattr(output, "last_hidden_state") else output
                if isinstance(value, tuple):
                    value = value[0]
                captures[name] = value[0].detach().cpu().float()

        return hook

    def capture_input(name: str):
        def hook(_module, inputs):
            if name not in captures:
                captures[name] = inputs[0][0].detach().cpu().float()

        return hook

    handles.append(vision_model.embeddings.register_forward_hook(capture("vision_embeddings_0")))
    for layer_index, layer in enumerate(vision_model.encoder.layers):
        handles.append(layer.register_forward_hook(capture(f"vision_layer_{layer_index:02d}_0")))
        if layer_index == 0:
            handles.append(
                layer.self_attn.register_forward_hook(capture("vision_layer_00_attention_0"))
            )
            handles.append(
                layer.layer_norm2.register_forward_pre_hook(
                    capture_input("vision_layer_00_post_attention_0")
                )
            )
            handles.append(layer.mlp.register_forward_hook(capture("vision_layer_00_mlp_0")))
    handles.append(vision_model.post_layernorm.register_forward_hook(capture("vision_post_norm_0")))
    handles.append(core_model.multi_modal_projector.register_forward_hook(capture("vision_projected_0")))
    return captures, handles


def main() -> None:
    args = parse_args()
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import BatchFeature

    from enactive.modeling.models.common.diagnostics import capture_tensor_diagnostics
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.config import require_operator_selection
    from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA
    from enactive.modeling.models.layerwise.action_flow.runtime import flatten_openpi_pi05_images

    if not torch.cuda.is_available():
        raise RuntimeError("The Enactive parity runner requires CUDA")
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    _configure_torch(torch)

    fixture_path = Path(args.input).expanduser().resolve()
    with np.load(fixture_path, allow_pickle=False) as data:
        contract = str(data["contract"].item())
        if contract != "enactive.openpi.pi05.official-jax-fixture.v2":
            raise ValueError(f"Unsupported fixture contract: {contract}")
        global_batch = int(data["input_ids"].shape[0])
        if global_batch % world_size:
            raise ValueError(f"Global batch {global_batch} is not divisible by world size {world_size}")
        local_batch = global_batch // world_size
        if local_batch % args.micro_batch_size:
            raise ValueError(
                f"Local batch {local_batch} is not divisible by micro batch {args.micro_batch_size}"
            )
        start = rank * local_batch
        stop = start + local_batch

        def tensor(name: str, dtype) -> torch.Tensor:
            return torch.from_numpy(np.asarray(data[name][start:stop])).to(device=device, dtype=dtype)

        local = {
            "input_ids": tensor("input_ids", torch.long),
            "attention_mask": tensor("attention_mask", torch.bool),
            "position_ids": tensor("position_ids", torch.long),
            "pixel_values": tensor("pixel_values", torch.float32),
            "state": tensor("state", torch.float32),
            "actions": tensor("actions", torch.float32),
            "action_mask": tensor("action_mask", torch.bool),
            "noise": tensor("noise", torch.float32),
            "time": tensor("time", torch.float32),
        }

    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    model = LayerwiseModel.from_pretrained(str(checkpoint), torch_dtype=torch.float32)
    require_operator_selection(model.config, "mot_attention", expected=ATTENTION_QK_SOFTMAX_FP32_EAGER, default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
    vision_diagnostics, vision_hook_handles = _install_vision_diagnostic_hooks(model, rank=rank)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model = model.to(device=device, dtype=torch.float32).train()
    non_fp32 = sorted(
        (name, str(parameter.dtype))
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.dtype != torch.float32
    )
    if non_fp32:
        raise TypeError(f"Trainable Enactive parameters must be FP32 for official JAX parity: {non_fp32[:5]}")

    ddp = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
        static_graph=False,
    )
    learning_rate = 5e-5 / 10001
    beta1 = 0.9
    beta2 = 0.95
    epsilon = 1e-8
    weight_decay = 1e-10
    optimizer = torch.optim.AdamW(
        [parameter for parameter in ddp.parameters() if parameter.requires_grad],
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=epsilon,
        weight_decay=weight_decay,
    )
    named = dict(model.named_parameters())
    missing = [name for name in PARAMETER_NAMES if name not in named]
    if missing:
        raise KeyError(f"Enactive checkpoint is missing mapped parameters: {missing}")
    before = {
        name: named[name].detach().cpu().float().clone()
        for name in PARAMETER_NAMES
    }

    optimizer.zero_grad(set_to_none=True)
    micro_batch = int(args.micro_batch_size)
    accumulation = local_batch // micro_batch
    local_loss = torch.zeros((), dtype=torch.float64, device=device)
    with capture_tensor_diagnostics(enabled=rank == 0) as model_diagnostics:
        for micro_index, offset in enumerate(range(0, local_batch, micro_batch)):
            micro_stop = offset + micro_batch
            action_input = BatchFeature(
                {
                    "state": local["state"][offset:micro_stop],
                    "action": local["actions"][offset:micro_stop],
                    "action_mask": local["action_mask"][offset:micro_stop],
                }
            )
            batch = {
                "input_ids": local["input_ids"][offset:micro_stop],
                "attention_mask": local["attention_mask"][offset:micro_stop],
                "position_ids": local["position_ids"][offset:micro_stop],
                "pixel_values": local["pixel_values"][offset:micro_stop],
                "action_input": action_input,
                "noise": local["noise"][offset:micro_stop],
                "time": local["time"][offset:micro_stop],
            }
            batch["pixel_values"] = flatten_openpi_pi05_images(batch["pixel_values"])
            sync_context = ddp.no_sync() if micro_index + 1 < accumulation else contextlib.nullcontext()
            with sync_context:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = ddp(
                        **batch,
                        compute_lm_loss=False,
                    )
                    micro_loss = outputs["loss"]
                local_loss += micro_loss.detach().to(dtype=torch.float64) / accumulation
                (micro_loss / accumulation).backward()

    dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
    loss = local_loss / world_size
    grads = {}
    for name in PARAMETER_NAMES:
        if named[name].grad is None:
            raise RuntimeError(f"Mapped Enactive parameter has no gradient: {name}")
        grads[name] = named[name].grad.detach().cpu().float().clone()
    grad_norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), max_norm=1.0)
    adamw_updates = {
        name: _adamw_first_step_update(
            torch,
            before[name],
            named[name].grad.detach().cpu().float(),
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            weight_decay=weight_decay,
        )
        for name in PARAMETER_NAMES
    }

    optimizer.step()
    after = {
        name: named[name].detach().cpu().float().clone()
        for name in PARAMETER_NAMES
    }
    ema = {
        name: before[name] * float(args.ema_decay) + after[name] * (1.0 - float(args.ema_decay))
        for name in PARAMETER_NAMES
    }

    if rank == 0:
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "contract": np.asarray("enactive.openpi.pi05.enactive-ddp-output.v2"),
            "loss": np.asarray(float(loss.item()), dtype=np.float64),
            "grad_norm": np.asarray(float(grad_norm.item()), dtype=np.float64),
            "ema_decay": np.asarray(float(args.ema_decay), dtype=np.float64),
        }
        diagnostics = model_diagnostics.values
        if not diagnostics:
            raise RuntimeError("Enactive parity diagnostics were not captured")
        for name, value in diagnostics.items():
            arrays[f"diagnostic_{name}"] = value.detach().cpu().float().numpy()
        for name, value in vision_diagnostics.items():
            arrays[f"diagnostic_{name}"] = value.numpy()
        parameter_metadata = []
        for index, name in enumerate(PARAMETER_NAMES):
            old = before[name].numpy()
            new = after[name].numpy()
            arrays[f"param_before_{index}"] = old
            arrays[f"param_after_{index}"] = new
            arrays[f"grad_{index}"] = grads[name].numpy()
            arrays[f"adamw_update_{index}"] = adamw_updates[name].numpy()
            arrays[f"param_delta_{index}"] = new - old
            arrays[f"ema_{index}"] = ema[name].numpy()
            parameter_metadata.append({"index": index, "name": name, "shape": list(old.shape)})
        output_path = output_dir / "enactive_ddp_step.npz"
        np.savez_compressed(output_path, **arrays)
        metadata = {
            "contract": "enactive.openpi.pi05.enactive-ddp-metadata.v2",
            "xnav_git_head": _git("rev-parse", "HEAD"),
            "xnav_git_status": _git("status", "--short"),
            "checkpoint": str(checkpoint),
            "fixture": str(fixture_path),
            "output": str(output_path),
            "world_size": world_size,
            "global_batch_size": global_batch,
            "local_batch_size": local_batch,
            "micro_batch_size": micro_batch,
            "gradient_accumulation_steps": accumulation,
            "parameter_precision": "fp32",
            "autocast_dtype": "bfloat16",
            "parameters": parameter_metadata,
        }
        (output_dir / "enactive_ddp_step.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(f"enactive_loss={float(loss.item()):.12g}")
        print(f"enactive_grad_norm={float(grad_norm.item()):.12g}")
        print(f"output={output_path}")

    for handle in vision_hook_handles:
        handle.remove()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
