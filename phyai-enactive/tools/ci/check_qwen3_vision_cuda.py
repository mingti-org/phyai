"""Bounded FA2/temporal equivalence on an explicitly selected available device."""
import argparse
import gc
import json
from pathlib import Path

import torch

from tools.ci.test_qwen3_vision_layout import make_pair, run_backward


def compare(actual, expected):
    # Forward and masks must be identical. FA2's nondeterministic backward can
    # round BF16 atomics differently: bound each tensor by two BF16 epsilons of
    # its reference peak (no fixed absolute tolerance hiding tiny gradients).
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    assert len(actual[2]) == len(expected[2])
    for a, b in zip(actual[2], expected[2], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert actual[1].keys() == expected[1].keys()
    differences = []
    checked = 0
    for name, ref in expected[1].items():
        value = actual[1][name]
        if ref is None:
            assert value is None, name
            continue
        assert value is not None and torch.isfinite(value).all(), name
        delta = float((value.float() - ref.float()).abs().max())
        peak = float(ref.float().abs().max())
        limit = 2 * torch.finfo(ref.dtype).eps * peak
        assert delta <= limit, f"{name}: max_abs_error={delta}, reference_peak={peak}, limit={limit}"
        checked += 1
        if delta:
            differences.append(dict(name=name, max_abs_error=delta, reference_peak=peak, limit=limit))
    return dict(forward_exact=True, masks_exact=True, mask_count=len(actual[2]), gradients_checked=checked,
                gradient_tolerance="2 * dtype epsilon * each reference tensor's max absolute value",
                differing_gradients=sorted(differences, key=lambda x: x["max_abs_error"], reverse=True)[:8])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rank = torch.cuda.current_device()
    torch.set_num_threads(4)
    records = []
    # Match M3 vision width, head dimension, patch embedding and merge width;
    # four layers include its every-fourth-layer temporal replacement. This
    # checks real CUDA kernels without loading another full training model.
    dimensions = dict(hidden_size=1024, out_hidden_size=2048, intermediate_size=4096,
                      num_heads=16, patch_size=16, temporal_patch_size=2, num_position_embeddings=2304)
    for name, rows, temporal, zero_bias in (
        ("native_four_views", [[1, 14, 14]] * 4, False, True),
        ("temporal_h16_and_single", [[16, 14, 14], [1, 14, 14]], True, True),
        ("temporal_mixed_grids_bias", [[3, 14, 14], [2, 14, 28]], True, False),
    ):
        reference, optimized, host = make_pair(torch.bfloat16, "flash_attention_2", device,
                                               vision_dimensions=dimensions)
        if zero_bias:
            from dataclasses import replace
            host.temporal_config = replace(host.temporal_config, cross_frame_bias_start=0.0)
        grid = torch.tensor(rows, dtype=torch.long, device=device)
        pixels = torch.randn(sum(t*h*w for t,h,w in rows), 1536, device=device, dtype=torch.bfloat16)
        expected = run_backward(reference, host, grid, pixels, temporal=temporal, reference=True)
        actual = run_backward(optimized, host, grid, pixels, temporal=temporal)
        record = dict(case=name, grid=rows, **compare(actual, expected))
        if temporal:
            assert any(g is not None and bool(g.count_nonzero()) for k,g in actual[1].items() if "temporal_attn" in k)
        assert bool(actual[1]["pos_embed.weight"].count_nonzero())
        records.append(record)
        print(f"[vision-equivalence] rank={rank} {name} passed", flush=True)
        del reference, optimized, expected, actual, pixels
        gc.collect()
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(rank=rank, passed=True, cases=records, cuda_device=torch.cuda.get_device_name(rank),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(rank),
                  limit="bounded four-layer fixture at M3 vision width; not exhaustive full-training equivalence")
    (args.output / f"vision-equivalence-rank{rank}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
