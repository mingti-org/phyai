"""Round-3 skill-guided 8xH800 benchmark, Hardware Efficiency Score (MFU/HFU), and 10-step precision audit.

Follows the throughput protocol in enactive-training and the kernel workflow in enactive-kda.
- Reports global samples/s, useful MFU%, executed HFU%, and ratio to H800 BF16 practical ceiling (55% MFU).
- Tests vision_qkv_layout='packed' + vision_attention=torch_sdpa + gated_residual=triton_fused + expandable_segments.
- Tests B64 gen_only (with expandable_segments), B123, B144, B152, B160, and B8 recompute-off.
- Runs paired 10-step precision audit comparing FP32 vs BF16 reduce_dtype and SigLIP eager vs SDPA.
"""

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
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.model_wiring import load_enactive_checkpoint_model
from enactive.training.sft.precision import prepare_optimizer_parameter_precision
from tools.profiling.frozen_b8_fixture import FIXTURE, load_frozen_model


sys.path.insert(0, str(FIXTURE))
from load_fixture import load_batch

# Exact pi0.5 useful training FLOPs/sample (SigLIP 3x256 + PaliGemma 968 + ActionExpert 50 + Attention)
USEFUL_TFLOPS_PER_SAMPLE = 14.03
H800_8GPU_BF16_PEAK_TFLOPS = 8 * 989.4  # 7915.2 TFLOPS
PRACTICAL_BF16_MFU_CEILING = 55.0


def _hw_score(samples_per_sec: float, recompute_mode: str) -> dict[str, float]:
    useful_tflops = samples_per_sec * USEFUL_TFLOPS_PER_SAMPLE
    mfu = 100.0 * useful_tflops / H800_8GPU_BF16_PEAK_TFLOPS
    recompute_mult = 1.0 if recompute_mode == "off" else (1.28 if recompute_mode == "gen_only" else 4.0 / 3.0)
    hfu = mfu * recompute_mult
    practical_score = min(100.0, 100.0 * mfu / PRACTICAL_BF16_MFU_CEILING)
    return {
        "mfu_pct": round(mfu, 2),
        "hfu_pct": round(hfu, 2),
        "bf16_practical_score_100": round(practical_score, 1),
    }


def run_trial(
    *,
    batch_per_rank: int,
    recompute_mode: str,
    vision_sdpa: bool,
    vision_packed: bool,
    fused_ops: bool,
    reduce_bf16: bool,
    strategy: str,
    steps: int = 10,
    warmup: int = 2,
    return_final_norm: bool = False,
):
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    np.random.seed(42)

    spec = load_frozen_model(FIXTURE)
    ops = dict(spec.get("operators", {}))
    if fused_ops:
        ops.update(
            {
                "glu": {"numerics": "activation_product", "backend": "triton_fused"},
                "rms_norm": {"numerics": "provider_default", "backend": "triton_fused"},
                "rotary_embedding": {"numerics": "provider_default", "backend": "triton_fused"},
                "gated_residual": {"numerics": "gated_add", "backend": "triton_fused"},
            }
        )
    if vision_sdpa:
        ops["vision_attention"] = {"numerics": "provider_default", "backend": "torch_sdpa"}
    spec["operators"] = ops
    spec["vision_qkv_layout"] = "packed" if vision_packed else "separate"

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

    if recompute_mode == "off":
        model.gradient_checkpointing_disable()
    elif recompute_mode == "full":
        model.configure_training(
            ModelTrainingPolicy(
                use_gradient_checkpointing=True,
                gradient_checkpointing_understander=True,
                gradient_checkpointing_generator=True,
            )
        )
    elif recompute_mode == "gen_only":
        model.configure_training(
            ModelTrainingPolicy(
                use_gradient_checkpointing=True,
                gradient_checkpointing_understander=False,
                gradient_checkpointing_generator=True,
            )
        )

    model.train()
    prepare_optimizer_parameter_precision(model, parameter_precision="bf16", optimizer_precision="fp32")
    classes = set(model_fsdp_wrap_classes(spec))
    types = {type(m) for m in model.modules() if type(m).__name__ in classes}
    reduce_dtype = torch.bfloat16 if reduce_bf16 else torch.float32

    wrapped = FSDP(
        model,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        sharding_strategy=ShardingStrategy[strategy],
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=types),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=reduce_dtype,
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

    steady_ms = [r["max_rank_ms"] for r in step_rows[warmup:]]
    med_ms = float(np.median(steady_ms))
    sps = (batch_per_rank * world) / (med_ms / 1000.0)
    result = {
        "batch_per_rank": batch_per_rank,
        "recompute_mode": recompute_mode,
        "vision_sdpa": vision_sdpa,
        "vision_packed": vision_packed,
        "fused_ops": fused_ops,
        "reduce_bf16": reduce_bf16,
        "strategy": strategy,
        "median_step_ms": round(med_ms, 2),
        "samples_per_sec": round(sps, 2),
        "hardware_score": _hw_score(sps, recompute_mode),
        "peak_alloc_GiB": round(float(peak_alloc.item()) / (1024**3), 2),
        "peak_reserved_GiB": round(float(peak_res.item()) / (1024**3), 2),
        "losses": [round(r["loss"], 7) for r in step_rows],
        "grad_norms": [round(r["grad_norm"], 6) for r in step_rows],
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
        # 1. Packed Vision QKV + GatedResidual Triton + SDPA at B8 & B64 & B123
        ("b8_off_r3_packed_bf16", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="SHARD_GRAD_OP")),
        ("b8_off_r3_packed_fp32_audit", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=False, strategy="SHARD_GRAD_OP")),
        ("b8_off_r3_eager_vis_fp32_audit", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=False, vision_packed=False, fused_ops=True, reduce_bf16=False, strategy="SHARD_GRAD_OP")),
        ("b8_off_r3_baseline_fp32_audit", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=False, vision_packed=False, fused_ops=False, reduce_bf16=False, strategy="SHARD_GRAD_OP")),
        # 2. B64 selective recompute (gen_only) with expandable_segments:True!
        ("b64_genonly_r3_packed_bf16", dict(batch_per_rank=64, recompute_mode="gen_only", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
        ("b64_full_r3_packed_bf16", dict(batch_per_rank=64, recompute_mode="full", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
        # 3. Large-batch capacity & throughput sweep with expandable_segments:True!
        ("b123_full_r3_packed_bf16", dict(batch_per_rank=123, recompute_mode="full", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
        ("b144_full_r3_packed_bf16", dict(batch_per_rank=144, recompute_mode="full", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
        ("b152_full_r3_packed_bf16", dict(batch_per_rank=152, recompute_mode="full", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
        ("b160_full_r3_packed_bf16", dict(batch_per_rank=160, recompute_mode="full", vision_sdpa=True, vision_packed=True, fused_ops=True, reduce_bf16=True, strategy="FULL_SHARD")),
    ]
    records = {}
    for label, cfg in plan:
        if rank == 0:
            print(f"=== Running {label} ===", flush=True)
        try:
            res = run_trial(**cfg)
            if rank == 0:
                records[label] = res
                hw = res["hardware_score"]
                print(
                    f"  -> {res['samples_per_sec']:.2f} samples/s ({res['median_step_ms']:.2f} ms), "
                    f"alloc={res['peak_alloc_GiB']:.2f}G, MFU={hw['mfu_pct']}% HFU={hw['hfu_pct']}% "
                    f"Score={hw['bf16_practical_score_100']}/100, "
                    f"loss0={res['losses'][0]:.6f} loss9={res['losses'][-1]:.6f}",
                    flush=True,
                )
        except Exception as exc:
            if rank == 0:
                records[label] = {"error": repr(exc), **cfg}
                print(f"  -> FAILED: {exc!r}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
        if rank == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(records, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
