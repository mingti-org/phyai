"""Bounded CUDA equivalence on an explicitly selected available device."""
import argparse
import json
from pathlib import Path
import time

import torch

from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from tools.ci.test_pi_deepstack_indices import boolean_update, flow_deepstack_pair
from tools.ci.test_visual_placeholder_check import (
    temporal_placeholder_pair,
    test_count_only_matches_native_mask_scatter_and_gradients,
)


def wide_deepstack_pair(device):
    """Keep M3's hidden width while bounding sequence length and all allocations."""
    rng = torch.Generator().manual_seed(83)
    source = torch.randn(4, 1024, 2048, generator=rng, dtype=torch.bfloat16).to(device)
    mask = torch.zeros(4, 1024, dtype=torch.bool, device=device)
    mask[:, 1::4] = True
    indices = mask.flatten().nonzero(as_tuple=False).flatten()
    features = torch.randn(indices.numel(), 2048, generator=rng, dtype=torch.bfloat16).to(device)
    upstream = torch.randn(source.shape, generator=rng, dtype=torch.bfloat16).to(device)
    results = []
    for legacy in (True, False):
        hidden, visual = source.clone().requires_grad_(), features.clone().requires_grad_()
        output = (boolean_update(hidden, mask, visual) if legacy else
                  LayerwiseFlowMatchingGenerator._apply_und_deepstack(None, hidden, indices, visual))
        output.backward(upstream)
        results.append((output.detach(), hidden.grad, visual.grad))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    return {"shape": list(source.shape), "visual_rows": indices.numel(),
            "outputs_hidden_and_visual_gradients_exact": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.perf_counter()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    placeholders = []
    for token_id in (90, 91):
        for case in ("mixed", "empty", "all"):
            test_count_only_matches_native_mask_scatter_and_gradients(torch.bfloat16, token_id, case, device=device)
            placeholders.append({"token_id": token_id, "case": case, "exact": True})
    result = {
        "passed": False, "device": torch.cuda.get_device_name(device),
        "placeholder_masks_scatter_gradients": placeholders,
        "temporal_vision_text": temporal_placeholder_pair(device=device, dtype=torch.bfloat16),
        "wide_deepstack": wide_deepstack_pair(device),
        "action_flow": [flow_deepstack_pair(device=device, dtype=torch.bfloat16, mode="prefix_suffix"),
               flow_deepstack_pair(device=device, dtype=torch.bfloat16, mode="cache", insulate=True)],
        "tolerance": "Every compared output, mask, gradient and Adam update requires rtol=0, atol=0.",
        "limits": "Synthetic bounded inputs, small real temporal Qwen/action-flow layers and M3-width row updates; "
                  "not exhaustive full-model floating-point equivalence. Separate process from training; no profiler.",
    }
    result.update(passed=True, elapsed_seconds=time.perf_counter() - started,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[visual-index-equivalence] passed=True exact=True seconds={result['elapsed_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
