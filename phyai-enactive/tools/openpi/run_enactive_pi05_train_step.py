#!/usr/bin/env python3
"""Run one fixed Enactive pi0.5 training forward/backward/AdamW step."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ENACTIVE_PARAMETERS = (
    "generator.flow_model.action_in_proj.weight",
    "generator.flow_model.action_out_proj.weight",
    "generator.flow_model.action_time_mlp_in.weight",
    "generator.flow_model.generator_model.layers.0.self_attn.q_proj.weight",
    "understander.model.language_model.layers.0.self_attn.q_proj.weight",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--optimizer-step", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import BatchFeature

    from enactive.modeling.models.layerwise.action_flow.runtime import augment_openpi_pi05_images
    from enactive.modeling.models.layerwise.model import LayerwiseModel

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device(args.device)
    with np.load(args.input, allow_pickle=False) as data:
        if str(data["contract"].item()) != "enactive.openpi.pi05.training-input.v1":
            raise ValueError("Unsupported training fixture")
        batch = {
            "input_ids": torch.from_numpy(data["input_ids"].astype(np.int64)).to(device),
            "attention_mask": torch.from_numpy(data["attention_mask"].astype(np.bool_)).to(device),
            "position_ids": torch.from_numpy(data["position_ids"].astype(np.int64)).to(device),
            "pixel_values": torch.from_numpy(data["pixel_values"].astype(np.float32)).to(device),
            "action_input": BatchFeature(
                {
                    "state": torch.from_numpy(data["state"].astype(np.float32)).to(device),
                    "action": torch.from_numpy(data["actions"].astype(np.float32)).to(device),
                    "action_mask": torch.from_numpy(data["action_mask"].astype(np.bool_)).to(device),
                }
            ),
            "noise": torch.from_numpy(data["noise"].astype(np.float32)).to(device),
            "time": torch.from_numpy(data["time"].astype(np.float32)).to(device),
        }
        augmentation_seed = int(data["augmentation_seed"].item())

    model = LayerwiseModel.from_pretrained(args.enactive_checkpoint, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=5e-5 / 10001,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )
    torch.manual_seed(augmentation_seed)
    batch["pixel_values"] = augment_openpi_pi05_images(batch["pixel_values"])
    outputs = model(
        **batch,
        compute_lm_loss=False,
    )
    loss = outputs["loss"]
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    named = dict(model.named_parameters())
    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.training-output.v1"),
        "loss": np.asarray(float(loss.detach().cpu()), dtype=np.float64),
        "grad_norm": np.asarray(float(grad_norm.detach().cpu()), dtype=np.float64),
    }
    for index, name in enumerate(ENACTIVE_PARAMETERS):
        parameter = named[name]
        arrays[f"grad_{index}"] = parameter.grad.detach().cpu().float().numpy()
    if args.optimizer_step:
        before = {name: named[name].detach().cpu().float().clone() for name in ENACTIVE_PARAMETERS}
        optimizer.step()
        for index, name in enumerate(ENACTIVE_PARAMETERS):
            arrays[f"update_{index}"] = named[name].detach().cpu().float().numpy() - before[name].numpy()
    np.savez_compressed(Path(args.output).expanduser().resolve(), **arrays)
    print(f"loss={float(loss.detach()):.12g}")
    print(f"grad_norm={float(grad_norm):.12g}")


if __name__ == "__main__":
    main()
