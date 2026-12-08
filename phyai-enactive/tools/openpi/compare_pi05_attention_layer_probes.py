#!/usr/bin/env python3
"""Compare PyTorch Pi0.5 attention implementations with official JAX layer outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qk-softmax-input", required=True)
    parser.add_argument("--sdpa-input", required=True)
    parser.add_argument("--official-jax", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.08)
    return parser.parse_args()


def _metrics(expected: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    expected64 = expected.astype(np.float64, copy=False)
    actual64 = actual.astype(np.float64, copy=False)
    difference = actual64 - expected64
    expected_flat = expected64.reshape(-1)
    actual_flat = actual64.reshape(-1)
    expected_norm = float(np.linalg.norm(expected_flat))
    actual_norm = float(np.linalg.norm(actual_flat))
    return {
        "max_abs": float(np.max(np.abs(difference), initial=0.0)),
        "mean_abs": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "relative_l2": float(np.linalg.norm(difference.reshape(-1)) / max(expected_norm, 1e-30)),
        "cosine": float(np.dot(expected_flat, actual_flat) / max(expected_norm * actual_norm, 1e-30)),
    }


def main() -> None:
    args = parse_args()

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from enactive.modeling.models.common.attention import sdpa_attention_with_bool_mask
    from enactive.modeling.models.common.mot_attention import mot_attention_bhsd
    from enactive.modeling.ops.attention_spec import (
        ATTENTION_QK_SOFTMAX_FP32_EAGER,
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device=device)
    qk_softmax_path = Path(args.qk_softmax_input).expanduser().resolve()
    sdpa_path = Path(args.sdpa_input).expanduser().resolve()
    jax_path = Path(args.official_jax).expanduser().resolve()

    with np.load(jax_path, allow_pickle=False) as official:
        jax_output = np.asarray(official["output"])
        jax_query_grad = np.asarray(official["query_grad"])
        jax_key_grad = np.asarray(official["key_grad"])
        jax_value_grad = np.asarray(official["value_grad"])
        cotangent = np.asarray(official["cotangent"])

    report: dict = {
        "contract": "enactive.openpi.pi05.attention-layer-comparison.v1",
        "reference_trajectory": None,
        "layers": [],
    }
    with np.load(qk_softmax_path, allow_pickle=False) as qk_softmax, np.load(
        sdpa_path, allow_pickle=False
    ) as sdpa:
        report["reference_trajectory"] = "qk_softmax_fp32_torch_eager"
        mask_np = np.asarray(qk_softmax["attention_mask"], dtype=np.bool_)
        scale = float(qk_softmax["query_scale"])
        groups = int(qk_softmax["num_key_value_groups"])
        und_len = int(qk_softmax["und_len"])
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(device=device)
        cot = torch.from_numpy(cotangent).unsqueeze(0).to(device=device, dtype=torch.float32)
        valid_queries = np.any(mask_np, axis=-1)
        prefix_valid = valid_queries[:und_len]

        def manual_attention(query, key, value, *, variant: str):
            batch, query_heads, query_length, head_dim = query.shape
            key_value_heads = key.shape[1]
            if variant == "late_scale_fp32":
                scaled_query = query
            else:
                scaled_query = query * scale
            grouped_query = scaled_query.reshape(
                batch, key_value_heads, groups, query_length, head_dim
            ).permute(0, 3, 1, 2, 4)
            sequenced_key = key.permute(0, 2, 1, 3)
            if variant == "bf16_qk":
                logits = torch.einsum("btkgh,bskh->bkgts", grouped_query, sequenced_key)
                logits = logits.float()
            else:
                with torch.autocast(device_type="cuda", enabled=False):
                    logits = torch.einsum(
                        "btkgh,bskh->bkgts", grouped_query.float(), sequenced_key.float()
                    )
                if variant == "late_scale_fp32":
                    logits = logits * scale
            logits = logits.masked_fill(~mask[:, None, None, :, :], -2.3819763e38)
            if variant == "bf16_softmax":
                probabilities = torch.softmax(logits.bfloat16(), dim=-1).bfloat16()
            else:
                probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32).bfloat16()
            sequenced_value = value.permute(0, 2, 1, 3)
            if variant == "fp32_pv":
                encoded = torch.einsum(
                    "bkgts,bskh->btkgh", probabilities.float(), sequenced_value.float()
                ).bfloat16()
            else:
                encoded = torch.einsum("bkgts,bskh->btkgh", probabilities, sequenced_value)
            return encoded.reshape(batch, query_length, query_heads, head_dim).contiguous()

        for index in range(18):
            q_np = np.asarray(qk_softmax[f"layer_{index:02d}_query"])
            k_np = np.asarray(qk_softmax[f"layer_{index:02d}_key"])
            v_np = np.asarray(qk_softmax[f"layer_{index:02d}_value"])
            operator_results = {}
            for implementation, selection in (
                ("flash_attention_2", ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2),
                ("qk_softmax_fp32_torch_eager", ATTENTION_QK_SOFTMAX_FP32_EAGER),
                ("sdpa", ATTENTION_SCALED_DOT_PRODUCT_SDPA),
            ):
                query = torch.from_numpy(q_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                    device=device, dtype=torch.bfloat16
                ).requires_grad_(True)
                key = torch.from_numpy(k_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                    device=device, dtype=torch.bfloat16
                ).requires_grad_(True)
                value = torch.from_numpy(v_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                    device=device, dtype=torch.bfloat16
                ).requires_grad_(True)
                output = mot_attention_bhsd(
                    query,
                    key,
                    value,
                    mask,
                    num_key_value_groups=groups,
                    query_scale=scale,
                    mot_attention=selection,
                )
                scalar = torch.sum(output.float() * cot)
                grads = torch.autograd.grad(scalar, (query, key, value))
                output_np = output[0].float().detach().cpu().numpy()
                grad_np = [
                    grad[0].permute(1, 0, 2).float().detach().cpu().numpy() for grad in grads
                ]
                operator_results[implementation] = {
                    "output": output_np,
                    "query_grad": grad_np[0],
                    "key_grad": grad_np[1],
                    "value_grad": grad_np[2],
                }

            qk_softmax_result = operator_results["qk_softmax_fp32_torch_eager"]
            sdpa_result = operator_results["sdpa"]
            flash_attention_2_result = operator_results["flash_attention_2"]
            layer = {
                "index": index,
                "operator_vs_official_jax": {},
                "flash_attention_2_fallback_vs_sdpa_same_input": {},
                "sdpa_vs_qk_softmax_same_input": {},
                "trajectory_input_drift_sdpa_vs_qk_softmax": {},
                "hidden_output_drift_sdpa_vs_qk_softmax": {},
            }
            for implementation, current in operator_results.items():
                layer["operator_vs_official_jax"][implementation] = {
                    "output_all": _metrics(jax_output[index], current["output"]),
                    "output_prefix": _metrics(
                        jax_output[index, :und_len], current["output"][:und_len]
                    ),
                    "output_suffix": _metrics(
                        jax_output[index, und_len:], current["output"][und_len:]
                    ),
                    "output_valid_queries": _metrics(
                        jax_output[index, valid_queries], current["output"][valid_queries]
                    ),
                    "output_all_masked_queries": _metrics(
                        jax_output[index, ~valid_queries], current["output"][~valid_queries]
                    ),
                    "query_grad": _metrics(jax_query_grad[index], current["query_grad"]),
                    "key_grad": _metrics(jax_key_grad[index], current["key_grad"]),
                    "value_grad": _metrics(jax_value_grad[index], current["value_grad"]),
                }
            for name in ("output", "query_grad", "key_grad", "value_grad"):
                layer["sdpa_vs_qk_softmax_same_input"][name] = _metrics(
                    qk_softmax_result[name], sdpa_result[name]
                )
            layer["sdpa_vs_qk_softmax_same_input"]["output_valid_queries"] = _metrics(
                qk_softmax_result["output"][valid_queries], sdpa_result["output"][valid_queries]
            )
            layer["sdpa_vs_qk_softmax_same_input"]["output_all_masked_queries"] = _metrics(
                qk_softmax_result["output"][~valid_queries], sdpa_result["output"][~valid_queries]
            )
            for name in ("output", "query_grad", "key_grad", "value_grad"):
                layer["flash_attention_2_fallback_vs_sdpa_same_input"][name] = _metrics(
                    sdpa_result[name], flash_attention_2_result[name]
                )
            for name in ("query", "key", "value"):
                layer["trajectory_input_drift_sdpa_vs_qk_softmax"][name] = _metrics(
                    np.asarray(qk_softmax[f"layer_{index:02d}_{name}"]),
                    np.asarray(sdpa[f"layer_{index:02d}_{name}"]),
                )
            for stream in ("und", "gen"):
                layer["hidden_output_drift_sdpa_vs_qk_softmax"][stream] = _metrics(
                    np.asarray(qk_softmax[f"layer_{index:02d}_{stream}_out"]),
                    np.asarray(sdpa[f"layer_{index:02d}_{stream}_out"]),
                )
            qk_softmax_und = np.asarray(qk_softmax[f"layer_{index:02d}_und_out"])
            sdpa_und = np.asarray(sdpa[f"layer_{index:02d}_und_out"])
            layer["hidden_output_drift_sdpa_vs_qk_softmax"]["und_valid_queries"] = _metrics(
                qk_softmax_und[prefix_valid], sdpa_und[prefix_valid]
            )
            layer["hidden_output_drift_sdpa_vs_qk_softmax"]["und_all_masked_queries"] = _metrics(
                qk_softmax_und[~prefix_valid], sdpa_und[~prefix_valid]
            )

            query = torch.from_numpy(q_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                device=device, dtype=torch.bfloat16
            )
            key = torch.from_numpy(k_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                device=device, dtype=torch.bfloat16
            )
            value = torch.from_numpy(v_np).unsqueeze(0).permute(0, 2, 1, 3).to(
                device=device, dtype=torch.bfloat16
            )
            ablation_outputs = {
                name: manual_attention(query, key, value, variant=name)[0].float().cpu().numpy()
                for name in ("late_scale_fp32", "bf16_qk", "bf16_softmax", "fp32_pv")
            }
            unavailable_backends = {}
            for backend_name, backend in (
                ("sdpa_math", SDPBackend.MATH),
                ("sdpa_flash", SDPBackend.FLASH_ATTENTION),
                ("sdpa_efficient", SDPBackend.EFFICIENT_ATTENTION),
                ("sdpa_cudnn", SDPBackend.CUDNN_ATTENTION),
            ):
                try:
                    with sdpa_kernel(backend):
                        ablation_outputs[backend_name] = (
                            sdpa_attention_with_bool_mask(
                                query,
                                key,
                                value,
                                mask,
                                num_key_value_groups=groups,
                                query_scale=scale,
                            )[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                except RuntimeError as error:
                    unavailable_backends[backend_name] = str(error)
            layer["forward_ablation_vs_qk_softmax"] = {}
            for name, current in ablation_outputs.items():
                layer["forward_ablation_vs_qk_softmax"][name] = {
                    "all": _metrics(qk_softmax_result["output"], current),
                    "valid_queries": _metrics(
                        qk_softmax_result["output"][valid_queries], current[valid_queries]
                    ),
                    "all_masked_queries": _metrics(
                        qk_softmax_result["output"][~valid_queries], current[~valid_queries]
                    ),
                    "suffix": _metrics(
                        qk_softmax_result["output"][und_len:], current[und_len:]
                    ),
                }
            layer["unavailable_sdpa_backends"] = unavailable_backends
            report["layers"].append(layer)

        for implementation, source in (("qk_softmax_fp32_torch_eager", qk_softmax), ("sdpa", sdpa)):
            report[f"{implementation}_final_vs_official"] = {
                "suffix": _metrics(
                    np.asarray(source["expected_suffix"]), np.asarray(source["final_suffix"])
                ),
                "velocity": _metrics(
                    np.asarray(source["expected_velocity"]), np.asarray(source["final_velocity"])
                ),
            }

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
