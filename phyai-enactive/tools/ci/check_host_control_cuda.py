"""Bounded host-control equivalence for an explicit dataset fixture and CUDA device."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from tools.ci.test_lm_cpu_precount import lm_count_pair
from tools.ci.test_lm_evaluation_statistics import _pi_model
from tools.ci.test_qwen3_cpu_positions import context_position_pair, layout_case, rope_owner


def rope_pair(owner, batch, device):
    names = ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw")
    cpu = {name: batch.get(name) for name in names}
    old = {name: value.to(device) if name in {"input_ids", "attention_mask"} and value is not None
           else value for name, value in cpu.items()}
    expected = owner.get_rope_index(**old)
    actual = owner.get_rope_index(**cpu)
    for new, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(new.to(device), reference, rtol=0, atol=0)
    return {"position_ids_exact": True, "rope_delta_exact": True,
            "full_sequence_shape": list(batch["input_ids"].shape)}


def seed_pair(flow, batch, device):
    seeds = {name: batch[name] for name in ("flow_noise_seeds", "flow_time_seeds")}
    cpu_rng, cuda_rng, numpy_rng = torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()
    outputs = []
    for location in (device, torch.device("cpu")):
        noise = flow.sample_noise(seeds["flow_noise_seeds"].to(location),
                                  shape=torch.Size(batch["action_shape"]), device=device)
        time = flow.sample_time(seeds["flow_time_seeds"].to(location),
                                batch_size=len(seeds["flow_time_seeds"]), device=device, dtype=torch.float32)
        outputs.append((noise, time))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    current_numpy = np.random.get_state()
    assert numpy_rng[0] == current_numpy[0] and np.array_equal(numpy_rng[1], current_numpy[1])
    assert numpy_rng[2:] == current_numpy[2:]
    return {"noise_exact": True, "time_exact": True, "global_rng_unchanged": True,
            "noise_shape": list(outputs[0][0].shape)}


def real_control_pairs(payload, device):
    owner = rope_owner()
    for name in ("image_token_id", "video_token_id", "vision_start_token_id"):
        setattr(owner.config, name, payload[name])
    owner.config.vision_config.spatial_merge_size = payload["spatial_merge_size"]
    count_model = _pi_model()
    count_model.understander.config = owner.config
    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(flow)
    flow.config = SimpleNamespace(noise_beta_alpha=1.5, noise_beta_beta=1.0)
    reports = []
    for batch in payload["microbatches"]:
        inputs = {name: batch[name] for name in ("input_ids", "attention_mask", "labels")}
        cpu_labels = count_model._shift_lm_labels_for_und(**inputs)
        gpu_labels = count_model._shift_lm_labels_for_und(**{name: value.to(device) for name, value in inputs.items()})
        torch.testing.assert_close(cpu_labels.to(device), gpu_labels, rtol=0, atol=0)
        count = int((gpu_labels != -100).sum().item())
        assert count == batch["expected_lm_valid_token_count"]
        reports.append({"rope": rope_pair(owner, batch, device), "seeds": seed_pair(flow, batch, device),
                        "lm_shifted_labels_exact": True, "valid_lm_tokens": count})
    assert len(reports) == 8 and sum(len(b["flow_noise_seeds"]) for b in payload["microbatches"]) == 32
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rank = torch.cuda.current_device()
    torch.set_num_threads(4)
    payload = torch.load(args.output / "real-cpu-controls.pt", map_location="cpu", weights_only=True)
    result = {"rank": rank, "passed": False,
              "real_microbatches": real_control_pairs(payload, device),
              "layout_edges": {case: rope_pair(rope_owner(), layout_case(case), device)
                               for case in ("text", "four_views", "image_video")},
              "temporal_vision_text": context_position_pair(device=device, dtype=torch.bfloat16),
              "lm": [lm_count_pair(device=device, dtype=dtype, valid_tokens=count)
                     for dtype in (torch.float32, torch.bfloat16) for count in (0, 3)],
              "tolerance": "All compared tensors require exact equality: rtol=0, atol=0.",
              "limits": "32 fixed rows, 8 episodes; small real temporal Qwen stack and bounded action-flow LM path, not full M3 equivalence."}
    result["passed"] = True
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"host-control-equivalence-rank{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[host-control-equivalence] rank={rank} passed=True exact=True", flush=True)


if __name__ == "__main__":
    main()
