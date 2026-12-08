#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


@dataclass(frozen=True)
class Pi05RuntimeConfig:
    dtype: str
    action_horizon: int
    action_dim: int = 32
    pi05: bool = True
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


def _resolve_checkpoint_file(path: str | Path) -> Path:
    checkpoint = Path(path).expanduser()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint.resolve()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source_config(checkpoint: Path) -> dict:
    config_path = checkpoint.parent / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}


def _load_observation(model_input: Path):
    import torch

    with np.load(model_input, allow_pickle=False) as data:
        contract = str(data["contract"].item())
        if contract != "enactive.openpi.pi05.model-input.v1":
            raise ValueError(f"Unsupported model input contract: {contract}")
        observation = PreparedObservation(
            images={key: torch.from_numpy(data[key].astype(np.float32)) for key in IMAGE_KEYS},
            image_masks={
                key: torch.from_numpy(data[f"image_mask_{key}"].astype(np.bool_))
                for key in IMAGE_KEYS
            },
            state=torch.from_numpy(data["state"].astype(np.float32)),
            tokenized_prompt=torch.from_numpy(data["tokenized_prompt"].astype(np.int64)),
            tokenized_prompt_mask=torch.from_numpy(data["tokenized_prompt_mask"].astype(np.bool_)),
        )
        noise = torch.from_numpy(data["noise"].astype(np.float32))
    return observation, noise


def _move_observation(observation: PreparedObservation, device) -> PreparedObservation:
    return PreparedObservation(
        images={key: value.to(device) for key, value in observation.images.items()},
        image_masks={key: value.to(device) for key, value in observation.image_masks.items()},
        state=observation.state.to(device),
        tokenized_prompt=observation.tokenized_prompt.to(device),
        tokenized_prompt_mask=observation.tokenized_prompt_mask.to(device),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reference OpenPI Pi0.5 model in its own Python environment.")
    parser.add_argument("--openpi-checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--trace-output", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32", choices=("float32",))
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    return parser.parse_args()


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

    checkpoint = _resolve_checkpoint_file(args.openpi_checkpoint)
    model_input = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    report_json = Path(args.report_json).expanduser().resolve()
    source_config = _load_source_config(checkpoint)
    action_horizon = int(args.action_horizon or source_config.get("action_horizon") or 50)
    config = Pi05RuntimeConfig(
        dtype=args.dtype,
        action_horizon=action_horizon,
    )

    observation, noise = _load_observation(model_input)
    if tuple(noise.shape) != (1, action_horizon, config.action_dim):
        raise ValueError(
            f"noise must have shape {(1, action_horizon, config.action_dim)}, got {tuple(noise.shape)}"
        )
    model = PI0Pytorch(config)
    missing, unexpected = load_model(model, str(checkpoint), strict=False)
    expected_missing = {
        frozenset(),
        frozenset({"paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"}),
    }
    if frozenset(missing) not in expected_missing or unexpected:
        raise RuntimeError(f"OpenPI checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.paligemma_with_expert.paligemma.tie_weights()
    # PI0Pytorch.__init__ selects "high" for training throughput. Restore the
    # strict parity policy after construction so both isolated runners use the
    # same kernels and do not compare TF32/Flash implementation drift.
    torch.set_float32_matmul_precision("highest")

    device = torch.device(args.device)
    model = model.to(device).eval()
    observation = _move_observation(observation, device)
    with torch.no_grad():
        actions = model.sample_actions(
            device,
            observation,
            noise=noise.to(device),
            num_steps=args.num_inference_steps,
        )

        if args.trace_output:
            images, image_masks, language_tokens, language_masks, _ = model._preprocess_observation(  # noqa: SLF001
                observation,
                train=False,
            )
            prefix_embeds, prefix_pad_mask, _ = model.embed_prefix(
                images,
                image_masks,
                language_tokens,
                language_masks,
            )
            prefix_position_ids = torch.cumsum(prefix_pad_mask, dim=1) - 1
            trace_output = Path(args.trace_output).expanduser().resolve()
            trace_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                trace_output,
                prefix_embeds=prefix_embeds.detach().cpu().float().numpy(),
                prefix_pad_mask=prefix_pad_mask.detach().cpu().numpy(),
                prefix_position_ids=prefix_position_ids.detach().cpu().numpy(),
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        contract=np.asarray("enactive.openpi.pi05.action-output.v1"),
        actions=actions.detach().cpu().float().numpy(),
    )
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(
            {
                "implementation": "openpi-reference",
                "checkpoint": str(checkpoint),
                "model_input": str(model_input),
                "model_input_sha256": _file_sha256(model_input),
                "output": str(output),
                "device": str(device),
                "dtype": args.dtype,
                "action_horizon": action_horizon,
                "action_dim": config.action_dim,
                "num_inference_steps": args.num_inference_steps,
                "torch_version": torch.__version__,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "trace_output": str(Path(args.trace_output).expanduser().resolve()) if args.trace_output else None,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved_openpi_output={output}")


if __name__ == "__main__":
    main()
