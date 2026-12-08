#!/usr/bin/env python3
"""Capture per-layer Pi0.5 Gemma tensors from one controlled Enactive forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--official-output", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mot-attention",
        type=json.loads,
        required=True,
        help='MoT attention as {"numerics": ..., "backend": ...}',
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.28)
    parser.add_argument("--minimum-free-gib", type=float, default=40.0)
    return parser.parse_args()


def _host_float32(value) -> np.ndarray:
    return value.detach().to(device="cpu", dtype=value.new_zeros(()).float().dtype).numpy()


def _metrics(expected: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    expected64 = expected.astype(np.float64, copy=False)
    difference = actual.astype(np.float64, copy=False) - expected64
    expected_norm = float(np.linalg.norm(expected64.reshape(-1)))
    return {
        "max_abs": float(np.max(np.abs(difference), initial=0.0)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "relative_l2": float(np.linalg.norm(difference.reshape(-1)) / max(expected_norm, 1e-30)),
    }


def main() -> None:
    args = parse_args()

    import torch
    from transformers import BatchFeature

    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import make_attn_mask
    from enactive.modeling.models.layerwise.model import LayerwiseModel

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("The layer probe requires a CUDA device")
    torch.cuda.set_device(device)
    if not 0.0 < args.cuda_memory_fraction < 1.0:
        raise ValueError("--cuda-memory-fraction must be between zero and one")
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device=device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_gib = free_bytes / (1024**3)
    if free_gib < args.minimum_free_gib:
        raise RuntimeError(
            f"Refusing to start with only {free_gib:.2f} GiB free on {device}; "
            f"minimum is {args.minimum_free_gib:.2f} GiB"
        )

    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    config = ActionFlowConfig.from_pretrained(checkpoint)
    selected_operators = config.apply_operators_override({"mot_attention": args.mot_attention})
    model = LayerwiseModel.from_pretrained(
        checkpoint,
        config=config,
        torch_dtype=torch.float32,
    )
    model.to(device=device, dtype=torch.float32).eval()
    flow_model = model.generator.flow_model
    flow_model.gradient_checkpointing = False

    with np.load(Path(args.official_output).expanduser().resolve(), allow_pickle=False) as official:
        prefix_tokens = np.asarray(official["diagnostic_prefix_tokens_0"])
        suffix_tokens = np.asarray(official["diagnostic_suffix_tokens_0"])
        adarms_cond = np.asarray(official["diagnostic_adarms_cond_0"])
        expected_prefix = np.asarray(official["diagnostic_prefix_out_0"], dtype=np.float32)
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
    und_tokens = und_context["inputs_embeds"]
    und_len = int(und_tokens.shape[1])

    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.gemma-layer-probe.v1"),
        "execution": np.asarray("prefix_suffix"),
        "operators": np.asarray(json.dumps(selected_operators, sort_keys=True)),
        "und_len": np.asarray(prefix_tokens.shape[0], dtype=np.int64),
        "gen_len": np.asarray(suffix_tokens.shape[0], dtype=np.int64),
        "head_dim": np.asarray(256, dtype=np.int64),
        "initial_und": prefix_tokens.astype(np.float32, copy=False),
        "initial_gen": suffix_tokens.astype(np.float32, copy=False),
    }
    attention_calls = 0
    layer_calls: list[int] = []
    original_prefix_attention = flow_model._prefix_attention
    original_suffix_attention = flow_model._suffix_attention
    prefix_records: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    prefix_index = 0

    def captured_prefix_attention(layer, query, key, value, attention_mask):
        nonlocal prefix_index
        prefix_records[prefix_index] = (query, key, value, attention_mask)
        prefix_index += 1
        return original_prefix_attention(layer, query, key, value, attention_mask)

    def captured_suffix_attention(layer, query, key, value, attention_mask):
        nonlocal attention_calls
        index = attention_calls
        attention_calls += 1
        prefix_query, _prefix_key, _prefix_value, prefix_mask = prefix_records.pop(index)
        all_query = torch.cat((prefix_query, query), dim=2).permute(0, 2, 1, 3)
        arrays[f"layer_{index:02d}_query"] = _host_float32(all_query[0])
        arrays[f"layer_{index:02d}_key"] = _host_float32(key.transpose(1, 2)[0])
        arrays[f"layer_{index:02d}_value"] = _host_float32(value.transpose(1, 2)[0])
        if index == 0:
            batch_size = int(query.shape[0])
            prefix_mask = prefix_mask[:, 0] if prefix_mask is not None and prefix_mask.ndim == 4 else prefix_mask
            suffix_mask = attention_mask
            if suffix_mask is not None and suffix_mask.ndim == 4:
                suffix_mask = suffix_mask[:, 0]
            if prefix_mask is None:
                prefix_mask = und_context["und_pad_mask"][:, :, None] & und_context["und_pad_mask"][:, None, :]
            if suffix_mask is None:
                suffix_mask = torch.cat(
                    [
                        und_context["und_pad_mask"][:, None, :].expand(-1, gen_tokens.shape[1], -1),
                        gen_input_mask[:, None, :].expand(-1, gen_tokens.shape[1], -1),
                    ],
                    dim=-1,
                )
            full_mask = torch.cat(
                [
                    torch.cat(
                        [
                            prefix_mask,
                            torch.zeros(
                                batch_size, und_len, gen_tokens.shape[1], dtype=torch.bool, device=query.device
                            ),
                        ],
                        dim=-1,
                    ),
                    suffix_mask,
                ],
                dim=1,
            )
            arrays["attention_mask"] = full_mask[0].detach().cpu().numpy().astype(np.bool_)
            query_scale = getattr(getattr(layer, "self_attn", None), "scaling", None)
            groups = flow_model._decoder().num_key_value_groups(layer)
            if query_scale is None:
                query_scale = query.shape[-1] ** -0.5
            if torch.is_tensor(query_scale):
                query_scale = query_scale.item()
            if torch.is_tensor(groups):
                groups = groups.item()
            arrays["query_scale"] = np.asarray(query_scale, dtype=np.float64)
            arrays["num_key_value_groups"] = np.asarray(groups, dtype=np.int64)
        return original_suffix_attention(layer, query, key, value, attention_mask)

    flow_model._prefix_attention = captured_prefix_attention
    flow_model._suffix_attention = captured_suffix_attention
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prefix_mask = und_context["und_pad_mask"][:, :, None] & und_context["und_pad_mask"][:, None, :]
            gen_ar = torch.zeros_like(gen_input_mask)
            gen_ar[:, 0] = 1
            suffix_mask = torch.cat(
                [
                    und_context["und_pad_mask"][:, None, :].expand(-1, gen_tokens.shape[1], -1),
                    make_attn_mask(gen_input_mask, gen_ar),
                ],
                dim=-1,
            )
            full_mask = torch.cat(
                [
                    torch.cat(
                        [prefix_mask, torch.zeros(1, und_len, gen_tokens.shape[1], dtype=torch.bool, device=device)],
                        dim=-1,
                    ),
                    suffix_mask,
                ],
                dim=1,
            )
            und_hidden = und_tokens
            gen_hidden = gen_tokens
            und_layers = list(flow_model._decoder().layers(flow_model._ensure_bound()))
            gen_layers = list(flow_model._decoder().layers(flow_model.generator_model))
            und_positions = flow_model._decoder().rotary_embeddings(
                flow_model._ensure_bound(), und_tokens, und_context["position_ids"]
            )
            gen_positions = flow_model._decoder().rotary_embeddings(
                flow_model.generator_model, gen_tokens, gen_position_ids
            )
            for index, (und_layer, gen_layer) in enumerate(zip(und_layers, gen_layers, strict=True)):
                und_hidden, gen_hidden = flow_model._run_prefix_suffix_layer(
                    und_layer,
                    gen_layer,
                    und_hidden,
                    gen_hidden,
                    index,
                    None,
                    adarms_cond=adarms,
                    und_position_embeddings=und_positions,
                    gen_position_embeddings=gen_positions,
                    full_mask=full_mask,
                    und_len=und_len,
                    ds_mask=None,
                )
                layer_calls.append(index)
                arrays[f"layer_{index:02d}_und_out"] = _host_float32(und_hidden[0])
                arrays[f"layer_{index:02d}_gen_out"] = _host_float32(gen_hidden[0])
            suffix_output = (
                flow_model._split_gen_final_norm(gen_hidden, adarms)
                if flow_model._use_split_adarms()
                else flow_model._decoder().final_norm(flow_model.generator_model, gen_hidden)
            )
            predicted_velocity = flow_model._project_action_output(suffix_output)
    finally:
        flow_model._prefix_attention = original_prefix_attention
        flow_model._suffix_attention = original_suffix_attention

    if attention_calls != 18 or layer_calls != list(range(18)):
        raise AssertionError(f"Expected exactly 18 ordered layers, got attention={attention_calls}, body={layer_calls}")

    actual_prefix = arrays["layer_17_und_out"]
    actual_suffix = _host_float32(suffix_output[0])
    actual_velocity = _host_float32(predicted_velocity[0])
    arrays["final_prefix_pre_norm"] = actual_prefix
    arrays["final_suffix"] = actual_suffix
    arrays["final_velocity"] = actual_velocity
    arrays["expected_prefix"] = expected_prefix
    arrays["expected_suffix"] = expected_suffix
    arrays["expected_velocity"] = expected_velocity

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    report = {
        "contract": "enactive.openpi.pi05.gemma-layer-probe-report.v1",
        "execution": "prefix_suffix",
        "operators": selected_operators,
        "device": str(device),
        "cuda_memory_fraction": args.cuda_memory_fraction,
        "free_gib_before_load": free_gib,
        "total_gib": total_bytes / (1024**3),
        "suffix_vs_official": _metrics(expected_suffix, actual_suffix),
        "velocity_vs_official": _metrics(expected_velocity, actual_velocity),
        "output": str(output_path),
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
