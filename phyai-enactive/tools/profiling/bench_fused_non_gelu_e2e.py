"""8xH800 end-to-end paired benchmark for fused Triton GLU, GemmaRMSNorm, and RoPE."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from enactive.core.config.accelerate_materialization import model_fsdp_wrap_classes
from enactive.core.config.visual_memory import visual_memory_config_from_model
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.model_wiring import load_enactive_checkpoint_model
from enactive.training.sft.precision import prepare_optimizer_parameter_precision
from tools.profiling.frozen_b8_fixture import FIXTURE, load_frozen_model


sys.path.insert(0, str(FIXTURE))
from load_fixture import load_batch


ARMS = {
    "baseline": {},
    "fused_glu": {
        "glu": {"numerics": "activation_product", "backend": "triton_fused"},
    },
    "fused_rms": {
        "rms_norm": {"numerics": "provider_default", "backend": "triton_fused"},
    },
    "fused_rotary": {
        "rotary_embedding": {"numerics": "provider_default", "backend": "triton_fused"},
    },
    "fused_all": {
        "glu": {"numerics": "activation_product", "backend": "triton_fused"},
        "rms_norm": {"numerics": "provider_default", "backend": "triton_fused"},
        "rotary_embedding": {"numerics": "provider_default", "backend": "triton_fused"},
    },
}


def run_trial(arm_name: str, batch_per_rank: int, recompute: bool, strategy: str, steps: int = 10, warmup: int = 2):
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    np.random.seed(42)

    spec = load_frozen_model(FIXTURE)
    ops = dict(spec.get("operators", {}))
    ops.update(ARMS[arm_name])
    spec["operators"] = ops

    options = ModelArguments(**spec)
    model = load_enactive_checkpoint_model(
        str(FIXTURE / "converted-base"),
        model_type="layerwise",
        torch_dtype=torch.bfloat16,
        model_args=options,
        action_horizon=50,
    )
    model.apply_training_overrides(options)
    model.set_visual_memory_config(visual_memory_config_from_model(spec))
    if recompute:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.train()
    resolved = operators_to_dicts(normalize_operators(model.config.operators))
    prepare_optimizer_parameter_precision(model, parameter_precision="bf16", optimizer_precision="fp32")
    classes = set(model_fsdp_wrap_classes(spec))
    types = {type(m) for m in model.modules() if type(m).__name__ in classes}
    wrapped = FSDP(
        model,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        sharding_strategy=ShardingStrategy[strategy],
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=types),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
            cast_root_forward_inputs=False,
        ),
    )
    optimizer = torch.optim.AdamW(
        wrapped.parameters(), lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, fused=True
    )
    batch = load_batch(rank, batch_per_rank, device=device)

    step_rows = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()
        if step == warmup:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            loss = wrapped(**batch)["loss"]
        loss.backward()
        grad_norm = wrapped.clip_grad_norm_(1.0)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_tensor = torch.tensor([elapsed_ms], device=device, dtype=torch.float64)
        dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
        step_rows.append(
            {
                "step": step,
                "max_rank_ms": float(elapsed_tensor.item()),
                "loss": float(loss.item()),
                "grad_norm": float(grad_norm.item()),
            }
        )

    peak_alloc = torch.tensor([torch.cuda.max_memory_allocated()], device=device, dtype=torch.float64)
    peak_res = torch.tensor([torch.cuda.max_memory_reserved()], device=device, dtype=torch.float64)
    dist.all_reduce(peak_alloc, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak_res, op=dist.ReduceOp.MAX)

    # Collect dispatch telemetry on rank 0
    glu_routes = {}
    rms_routes = {}
    for m in model.modules():
        if hasattr(m, "_enactive_glu_execution"):
            k = (m._enactive_glu_execution.get("forward"), m._enactive_glu_execution.get("backward"), m._enactive_glu_execution.get("fallback_reason"))
            glu_routes[str(k)] = glu_routes.get(str(k), 0) + 1
        if hasattr(m, "_enactive_rms_norm_execution"):
            k = (m._enactive_rms_norm_execution.get("forward"), m._enactive_rms_norm_execution.get("backward"), m._enactive_rms_norm_execution.get("fallback_reason"))
            rms_routes[str(k)] = rms_routes.get(str(k), 0) + 1

    steady_ms = [r["max_rank_ms"] for r in step_rows[warmup:]]
    med_ms = float(np.median(steady_ms))
    samples_per_sec = (batch_per_rank * world) / (med_ms / 1000.0)
    result = {
        "arm": arm_name,
        "batch_per_rank": batch_per_rank,
        "recompute": recompute,
        "strategy": strategy,
        "median_step_ms": round(med_ms, 2),
        "samples_per_sec": round(samples_per_sec, 2),
        "peak_alloc_GiB": round(float(peak_alloc.item()) / (1024**3), 2),
        "peak_reserved_GiB": round(float(peak_res.item()) / (1024**3), 2),
        "loss_step0": step_rows[0]["loss"],
        "loss_step4": step_rows[min(4, len(step_rows) - 1)]["loss"],
        "grad_norm_step0": step_rows[0]["grad_norm"],
        "glu_routes": glu_routes,
        "rms_routes": rms_routes,
        "resolved_operators": resolved,
        "steps": step_rows,
    }
    del wrapped, model, optimizer, batch
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    return result


def main():
    out_path = Path(sys.argv[1])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()

    plan = [
        ("b8_off_grad_baseline_0", "baseline", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_fused_glu", "fused_glu", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_fused_rms", "fused_rms", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_fused_rotary", "fused_rotary", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_fused_all_0", "fused_all", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_fused_all_1", "fused_all", 8, False, "SHARD_GRAD_OP"),
        ("b8_off_grad_baseline_1", "baseline", 8, False, "SHARD_GRAD_OP"),
        ("b64_on_full_baseline_0", "baseline", 64, True, "FULL_SHARD"),
        ("b64_on_full_fused_all_0", "fused_all", 64, True, "FULL_SHARD"),
        ("b64_on_full_fused_all_1", "fused_all", 64, True, "FULL_SHARD"),
        ("b64_on_full_baseline_1", "baseline", 64, True, "FULL_SHARD"),
    ]
    records = {}
    for label, arm, bsz, rec, strat in plan:
        if rank == 0:
            print(f"=== Running {label} ===", flush=True)
        res = run_trial(arm, bsz, rec, strat, steps=10, warmup=2)
        if rank == 0:
            records[label] = res
            print(
                f"  -> {res['samples_per_sec']:.2f} samples/s ({res['median_step_ms']:.2f} ms), "
                f"alloc={res['peak_alloc_GiB']:.2f} GiB, loss0={res['loss_step0']:.6f}, loss4={res['loss_step4']:.6f}",
                flush=True,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(records, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
