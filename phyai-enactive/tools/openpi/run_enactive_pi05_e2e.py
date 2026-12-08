#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import BatchFeature

from enactive.modeling.models.layerwise.model import LayerwiseModel


IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_seq_len(model: LayerwiseModel) -> int:
    config = model.understander.config
    text_config = config.text_config
    configured = getattr(text_config, "num_image_tokens", None)
    if configured is not None:
        return int(configured)
    vision_config = config.vision_config
    return int(vision_config.image_size // vision_config.patch_size) ** 2


def _build_inputs(model: LayerwiseModel, prepared_input: Path, device: torch.device) -> dict:
    with np.load(prepared_input, allow_pickle=False) as prepared:
        contract = str(prepared["contract"].item())
        if contract != "enactive.openpi.pi05.model-input.v1":
            raise ValueError(f"Unsupported prepared input contract: {contract}")

        tokens = torch.from_numpy(prepared["tokenized_prompt"].astype(np.int64))
        token_mask = torch.from_numpy(prepared["tokenized_prompt_mask"].astype(np.bool_))
        state = torch.from_numpy(prepared["state"].astype(np.float32))
        noise = torch.from_numpy(prepared["noise"].astype(np.float32))
        images = [torch.from_numpy(prepared[key].astype(np.float32)) for key in IMAGE_KEYS]
        image_masks = torch.stack(
            [torch.from_numpy(prepared[f"image_mask_{key}"].astype(np.bool_)) for key in IMAGE_KEYS],
            dim=1,
        )

    if tokens.shape[0] != 1:
        raise ValueError(f"Pi0.5 parity currently requires batch size 1, got {tokens.shape[0]}")
    image_seq_len = _image_seq_len(model)
    image_token_id = int(model.understander.config.image_token_id)
    image_tokens = torch.full(
        (tokens.shape[0], len(IMAGE_KEYS) * image_seq_len),
        image_token_id,
        dtype=torch.long,
    )
    image_attention = image_masks.repeat_interleave(image_seq_len, dim=1)
    input_ids = torch.cat([image_tokens, tokens], dim=1)
    attention_mask = torch.cat([image_attention, token_mask], dim=1)
    position_ids = torch.cumsum(attention_mask.to(dtype=torch.long), dim=1) - 1
    pixel_values = torch.cat(images, dim=0)

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "position_ids": position_ids.to(device),
        "pixel_values": pixel_values.to(device),
        "action_input": BatchFeature({"state": state.to(device)}),
        "initial_noise": noise.to(device),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LayerwiseModel on a prepared Pi0.5 input in the Enactive environment.")
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--trace-output", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    model_input = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    report_json = Path(args.report_json).expanduser().resolve()
    device = torch.device(args.device)

    model = LayerwiseModel.from_pretrained(checkpoint, torch_dtype=torch.float32).to(device).eval()
    inputs = _build_inputs(model, model_input, device)
    with torch.no_grad():
        result = model.get_action(
            **inputs,
            num_inference_steps=args.num_inference_steps,
            action_dim=int(model.generator.flow_model.config.action_dim),
        )
        if args.trace_output:
            condition = model.build_understander_condition(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                position_ids=inputs["position_ids"],
                pixel_values=inputs["pixel_values"],
            )["understander_condition"]
            trace_output = Path(args.trace_output).expanduser().resolve()
            trace_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                trace_output,
                prefix_embeds=condition["inputs_embeds"].detach().cpu().float().numpy(),
                prefix_pad_mask=condition["und_pad_mask"].detach().cpu().numpy(),
                prefix_position_ids=condition["position_ids"].detach().cpu().numpy(),
            )
    actions = result["action_pred_full"].detach().cpu().float().numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        contract=np.asarray("enactive.openpi.pi05.action-output.v1"),
        actions=actions,
    )
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(
            {
                "implementation": "layerwise-action-flow",
                "checkpoint": str(checkpoint),
                "model_input": str(model_input),
                "model_input_sha256": _file_sha256(model_input),
                "output": str(output),
                "device": str(device),
                "dtype": "float32",
                "action_horizon": int(model.generator.flow_model.config.action_horizon),
                "action_dim": int(model.generator.flow_model.config.action_dim),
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
    print(f"saved_enactive_output={output}")


if __name__ == "__main__":
    main()
