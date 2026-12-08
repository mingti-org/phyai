#!/usr/bin/env python3
"""Run one fixed OpenPI pi0.5 training forward/backward/AdamW step."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


OPENPI_PARAMETERS = (
    "action_in_proj.weight",
    "action_out_proj.weight",
    "time_mlp_in.weight",
    "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
)


@dataclass(frozen=True)
class Pi05RuntimeConfig:
    dtype: str = "float32"
    action_horizon: int = 10
    action_dim: int = 32
    pi05: bool = True
    discrete_state_input: bool = False
    max_token_len: int = 200
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    pytorch_compile_mode: str | None = None


@dataclass
class PreparedObservation:
    images: dict
    image_masks: dict
    state: object
    tokenized_prompt: object
    tokenized_prompt_mask: object
    token_ar_mask: object = None
    token_loss_mask: object = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--optimizer-step", action="store_true")
    return parser.parse_args()


def _checkpoint(path: str) -> Path:
    value = Path(path).expanduser().resolve()
    return value / "model.safetensors" if value.is_dir() else value


def main() -> None:
    args = parse_args()
    import torch
    from safetensors.torch import load_model

    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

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
        pixels = torch.from_numpy(data["pixel_values"].astype(np.float32))
        tokenized_prompt = torch.from_numpy(data["input_ids"][:, -200:].astype(np.int64))
        tokenized_prompt_mask = torch.from_numpy(data["attention_mask"][:, -200:].astype(np.bool_))
        observation = PreparedObservation(
            images={
                "base_0_rgb": pixels[:, 0],
                "left_wrist_0_rgb": pixels[:, 1],
                "right_wrist_0_rgb": pixels[:, 2],
            },
            image_masks={
                "base_0_rgb": torch.ones(pixels.shape[0], dtype=torch.bool),
                "left_wrist_0_rgb": torch.ones(pixels.shape[0], dtype=torch.bool),
                "right_wrist_0_rgb": torch.zeros(pixels.shape[0], dtype=torch.bool),
            },
            state=torch.from_numpy(data["state"].astype(np.float32)),
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
        )
        actions = torch.from_numpy(data["actions"].astype(np.float32))
        noise = torch.from_numpy(data["noise"].astype(np.float32))
        flow_time = torch.from_numpy(data["time"].astype(np.float32))
        augmentation_seed = int(data["augmentation_seed"].item())

    model = PI0Pytorch(Pi05RuntimeConfig())
    missing, unexpected = load_model(model, str(_checkpoint(args.openpi_checkpoint)), strict=False)
    expected_missing = {
        frozenset(),
        frozenset({"paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"}),
    }
    if frozenset(missing) not in expected_missing or unexpected:
        raise RuntimeError(f"OpenPI checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.paligemma_with_expert.paligemma.tie_weights()
    model.gradient_checkpointing_enable()
    model = model.to(device).train()
    torch.set_float32_matmul_precision("highest")
    observation = PreparedObservation(
        images={key: value.to(device) for key, value in observation.images.items()},
        image_masks={key: value.to(device) for key, value in observation.image_masks.items()},
        state=observation.state.to(device),
        tokenized_prompt=observation.tokenized_prompt.to(device),
        tokenized_prompt_mask=observation.tokenized_prompt_mask.to(device),
    )
    actions = actions.to(device)
    noise = noise.to(device)
    flow_time = flow_time.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5 / 10001,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )
    torch.manual_seed(augmentation_seed)
    loss_terms = model(observation, actions, noise=noise, time=flow_time)
    loss = loss_terms.mean()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    named = dict(model.named_parameters())
    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.training-output.v1"),
        "loss": np.asarray(float(loss.detach().cpu()), dtype=np.float64),
        "loss_terms": loss_terms.detach().cpu().float().numpy(),
        "grad_norm": np.asarray(float(grad_norm.detach().cpu()), dtype=np.float64),
    }
    for index, name in enumerate(OPENPI_PARAMETERS):
        parameter = named[name]
        arrays[f"grad_{index}"] = parameter.grad.detach().cpu().float().numpy()
    if args.optimizer_step:
        before = {name: named[name].detach().cpu().float().clone() for name in OPENPI_PARAMETERS}
        optimizer.step()
        for index, name in enumerate(OPENPI_PARAMETERS):
            arrays[f"update_{index}"] = named[name].detach().cpu().float().numpy() - before[name].numpy()
    np.savez_compressed(Path(args.output).expanduser().resolve(), **arrays)
    print(f"loss={float(loss):.12g}")
    print(f"grad_norm={float(grad_norm):.12g}")


if __name__ == "__main__":
    main()
