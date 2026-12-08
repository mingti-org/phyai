#!/usr/bin/env python3
"""Probe Enactive's Gemma towers from official post-embedding tensors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--official-output", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import BatchFeature

    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.config import require_operator_selection
    from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA

    device = torch.device(args.device)
    model = LayerwiseModel.from_pretrained(
        str(Path(args.enactive_checkpoint).expanduser().resolve()),
        torch_dtype=torch.float32,
    )
    require_operator_selection(model.config, "mot_attention", expected=ATTENTION_QK_SOFTMAX_FP32_EAGER, default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
    model.to(device=device, dtype=torch.float32).train()
    flow_model = model.generator.flow_model

    with np.load(Path(args.official_output).expanduser().resolve(), allow_pickle=False) as official:
        prefix_tokens = np.asarray(official["diagnostic_prefix_tokens_0"])
        suffix_tokens = np.asarray(official["diagnostic_suffix_tokens_0"])
        adarms_cond = np.asarray(official["diagnostic_adarms_cond_0"])
        expected_suffix = np.asarray(official["diagnostic_suffix_out_0"], dtype=np.float32)
        expected_velocity = np.asarray(official["diagnostic_pred_velocity_0"], dtype=np.float32)

    with np.load(Path(args.fixture).expanduser().resolve(), allow_pickle=False) as fixture:
        und_pad_mask = np.asarray(fixture["attention_mask"][0], dtype=np.bool_)
        position_ids = np.asarray(fixture["position_ids"][0], dtype=np.int64)

    def tensor(value, dtype):
        return torch.from_numpy(value).unsqueeze(0).to(device=device, dtype=dtype)

    und_context = BatchFeature(
        {
            "inputs_embeds": tensor(prefix_tokens, torch.bfloat16),
            "und_pad_mask": tensor(und_pad_mask, torch.bool),
            "position_ids": tensor(position_ids, torch.long),
        }
    )
    gen_tokens = tensor(suffix_tokens, torch.bfloat16)
    gen_input_mask = torch.ones(gen_tokens.shape[:2], dtype=torch.bool, device=device)
    gen_position_ids = flow_model._build_gen_position_ids(und_context, gen_tokens.shape[1])
    adarms = tensor(adarms_cond, torch.float32).squeeze(1)

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        suffix_output = flow_model._run_prefix_suffix(
            und_context=und_context,
            gen_tokens=gen_tokens,
            gen_input_mask=gen_input_mask,
            gen_position_ids=gen_position_ids,
            adarms_cond=adarms,
        )
        predicted_velocity = flow_model._project_action_output(suffix_output)

    actual_suffix = suffix_output[0].float().cpu().numpy()
    actual_velocity = predicted_velocity[0].float().cpu().numpy()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        contract=np.asarray("enactive.openpi.pi05.gemma-forward-probe.v1"),
        expected_suffix=expected_suffix,
        actual_suffix=actual_suffix,
        expected_velocity=expected_velocity,
        actual_velocity=actual_velocity,
    )
    for name, expected, actual in (
        ("suffix", expected_suffix, actual_suffix),
        ("velocity", expected_velocity, actual_velocity),
    ):
        difference = actual.astype(np.float64) - expected.astype(np.float64)
        relative_l2 = np.linalg.norm(difference.reshape(-1)) / np.linalg.norm(expected.reshape(-1))
        print(
            f"{name}: max_abs={np.abs(difference).max():.12g} "
            f"rmse={np.sqrt(np.mean(difference**2)):.12g} relative_l2={relative_l2:.12g}"
        )
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
