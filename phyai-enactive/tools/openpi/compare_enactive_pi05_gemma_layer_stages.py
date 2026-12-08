#!/usr/bin/env python3
"""Compare local layerwise action-flow Pi0.5 block stages with unrolled official Flax blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--enactive-input", required=True)
    parser.add_argument("--official-output", required=True)
    parser.add_argument("--official-layers", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.28)
    return parser.parse_args()


def _host(value) -> np.ndarray:
    return value.detach().float().cpu().numpy()


def _metrics(expected: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    expected64 = expected.astype(np.float64, copy=False)
    actual64 = actual.astype(np.float64, copy=False)
    difference = actual64 - expected64
    norm = float(np.linalg.norm(expected64.reshape(-1)))
    return {
        "max_abs": float(np.max(np.abs(difference), initial=0.0)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "relative_l2": float(np.linalg.norm(difference.reshape(-1)) / max(norm, 1e-30)),
    }


def main() -> None:
    args = parse_args()

    import torch
    from transformers import BatchFeature

    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.attention_spec import (
        ATTENTION_QK_SOFTMAX_FP32_EAGER,
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )

    operator_cases = (
        ("flash_attention_2", ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2),
        ("qk_softmax_fp32_torch_eager", ATTENTION_QK_SOFTMAX_FP32_EAGER),
        ("sdpa", ATTENTION_SCALED_DOT_PRODUCT_SDPA),
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device=device)
    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    config = ActionFlowConfig.from_pretrained(checkpoint)
    config.apply_operators_override({"mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER})
    model = LayerwiseModel.from_pretrained(checkpoint, config=config, torch_dtype=torch.float32)
    model.to(device=device, dtype=torch.float32).eval()
    flow_model = model.generator.flow_model
    flow_model.gradient_checkpointing = False
    decoder = flow_model._decoder()
    und_model = flow_model._ensure_bound()

    with np.load(Path(args.enactive_input).expanduser().resolve(), allow_pickle=False) as source:
        prefix = np.asarray(source["initial_und"], dtype=np.float32)
        suffix = np.asarray(source["initial_gen"], dtype=np.float32)
        full_mask_np = np.asarray(source["attention_mask"], dtype=np.bool_)
        und_len = int(source["und_len"])
    with np.load(Path(args.official_output).expanduser().resolve(), allow_pickle=False) as official:
        adarms_np = np.asarray(official["diagnostic_adarms_cond_0"], dtype=np.float32)
    fixture_path = Path(args.official_output).expanduser().resolve().with_name("official_jax_fixture.npz")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        und_mask_np = np.asarray(fixture["attention_mask"][0], dtype=np.bool_)
        position_ids_np = np.asarray(fixture["position_ids"][0], dtype=np.int64)

    def tensor(value, dtype):
        return torch.from_numpy(value).unsqueeze(0).to(device=device, dtype=dtype)

    und_tokens = tensor(prefix, torch.bfloat16)
    gen_tokens = tensor(suffix, torch.bfloat16)
    und_context = BatchFeature(
        {
            "inputs_embeds": und_tokens,
            "und_pad_mask": tensor(und_mask_np, torch.bool),
            "position_ids": tensor(position_ids_np, torch.long),
        }
    )
    gen_position_ids = flow_model._build_gen_position_ids(und_context, gen_tokens.shape[1])
    und_positions = decoder.rotary_embeddings(und_model, und_tokens, und_context["position_ids"])
    gen_positions = decoder.rotary_embeddings(flow_model.generator_model, gen_tokens, gen_position_ids)
    full_mask = tensor(full_mask_np, torch.bool)
    adarms = tensor(adarms_np, torch.float32).squeeze(1)
    und_layers = list(decoder.layers(und_model))
    gen_layers = list(decoder.layers(flow_model.generator_model))
    valid_und = np.any(full_mask_np[:und_len], axis=-1)

    report = {
        "contract": "enactive.openpi.pi05.local-gemma-stage-comparison.v1",
        "official_reference": "Flax blocks unrolled from official parameters",
        "layers": [],
    }
    with np.load(Path(args.official_layers).expanduser().resolve(), allow_pickle=False) as official_layers:
        for index, (und_layer, gen_layer) in enumerate(zip(und_layers, gen_layers, strict=True)):
            if index == 0:
                und_input_np = prefix
                gen_input_np = suffix
            else:
                und_input_np = np.asarray(official_layers[f"layer_{index - 1:02d}_block_und"])
                gen_input_np = np.asarray(official_layers[f"layer_{index - 1:02d}_block_gen"])
            und_input = tensor(und_input_np, torch.bfloat16)
            gen_input = tensor(gen_input_np, torch.bfloat16)
            layer_report = {"index": index, "implementations": {}}

            for implementation, selection in operator_cases:
                flow_model.config.operators["mot_attention"] = selection.to_dict()
                captured = {}
                split_adarms_inputs = []
                split_adarms_outputs = []
                original_attention_output = decoder.attention_output
                original_raw_attention_output = decoder.raw_attention_output
                original_post_attention_norm = decoder.post_attention_norm
                original_mlp = decoder.mlp
                original_raw_mlp = decoder.raw_mlp
                original_split_adarms = flow_model._apply_split_adarms

                def captured_attention_output(
                    layer,
                    hidden,
                    _original=original_attention_output,
                    _captured=captured,
                ):
                    result = _original(layer, hidden)
                    _captured["attn_und"] = _host(result[0])
                    return result

                def captured_raw_attention_output(
                    layer,
                    hidden,
                    _original=original_raw_attention_output,
                    _captured=captured,
                ):
                    result = _original(layer, hidden)
                    _captured["attn_gen"] = _host(result[0])
                    return result

                def captured_post_attention_norm(
                    layer,
                    hidden,
                    _original=original_post_attention_norm,
                    _captured=captured,
                ):
                    _captured["post_attn_und"] = _host(hidden[0])
                    return _original(layer, hidden)

                def captured_mlp(
                    layer,
                    hidden,
                    _original=original_mlp,
                    _captured=captured,
                ):
                    _captured["pre_ffn_und"] = _host(hidden[0])
                    result = _original(layer, hidden)
                    _captured["mlp_und"] = _host(result[0])
                    return result

                def captured_raw_mlp(
                    layer,
                    hidden,
                    _original=original_raw_mlp,
                    _captured=captured,
                ):
                    _captured["pre_ffn_gen"] = _host(hidden[0])
                    result = _original(layer, hidden)
                    _captured["mlp_gen"] = _host(result[0])
                    return result

                def captured_split_adarms(
                    hidden,
                    modulation,
                    *,
                    eps,
                    _inputs=split_adarms_inputs,
                    _outputs=split_adarms_outputs,
                    _original=original_split_adarms,
                ):
                    _inputs.append(_host(hidden[0]))
                    result = _original(hidden, modulation, eps=eps)
                    _outputs.append(_host(result[0][0]))
                    return result

                decoder.attention_output = captured_attention_output
                decoder.raw_attention_output = captured_raw_attention_output
                decoder.post_attention_norm = captured_post_attention_norm
                decoder.mlp = captured_mlp
                decoder.raw_mlp = captured_raw_mlp
                flow_model._apply_split_adarms = captured_split_adarms
                try:
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        block_und, block_gen = flow_model._run_prefix_suffix_layer(
                            und_layer,
                            gen_layer,
                            und_input,
                            gen_input,
                            index,
                            None,
                            adarms_cond=adarms,
                            und_position_embeddings=und_positions,
                            gen_position_embeddings=gen_positions,
                            full_mask=full_mask,
                            und_len=und_len,
                            ds_mask=None,
                        )
                finally:
                    decoder.attention_output = original_attention_output
                    decoder.raw_attention_output = original_raw_attention_output
                    decoder.post_attention_norm = original_post_attention_norm
                    decoder.mlp = original_mlp
                    decoder.raw_mlp = original_raw_mlp
                    flow_model._apply_split_adarms = original_split_adarms

                if len(split_adarms_inputs) != 2 or len(split_adarms_outputs) != 2:
                    raise AssertionError(
                        "Expected two action-expert AdaRMS calls, got "
                        f"inputs={len(split_adarms_inputs)}, outputs={len(split_adarms_outputs)}"
                    )
                captured["post_attn_gen"] = split_adarms_inputs[1]
                captured["pre_ffn_gen"] = split_adarms_outputs[1]
                actual = {
                    **captured,
                    "block_und": _host(block_und[0]),
                    "block_gen": _host(block_gen[0]),
                }
                stage_metrics = {}
                for name, value in actual.items():
                    expected = np.asarray(official_layers[f"layer_{index:02d}_{name}"])
                    stage_metrics[name] = _metrics(expected, value)
                    if name.endswith("_und"):
                        stage_metrics[f"{name}_valid_queries"] = _metrics(expected[valid_und], value[valid_und])
                        stage_metrics[f"{name}_all_masked_queries"] = _metrics(expected[~valid_und], value[~valid_und])
                layer_report["implementations"][implementation] = stage_metrics
            report["layers"].append(layer_report)

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
