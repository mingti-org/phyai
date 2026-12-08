"""8xH800 paired benchmark for Round-2 optimizations:
1) B64 selective recompute (understander=False, generator=True)
2) Residual + GemmaRMSNorm fusion (via operators.rms_norm=provider_default/triton_fused)
3) SigLIP Vision SDPA (via operators.vision_attention=provider_default/torch_sdpa)
4) BF16 reduce_dtype (FSDP1) and FSDP2 (fully_shard + MixedPrecisionPolicy)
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
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.model_wiring import load_enactive_checkpoint_model
from enactive.training.sft.precision import prepare_optimizer_parameter_precision
from tools.profiling.frozen_b8_fixture import FIXTURE, load_frozen_model


sys.path.insert(0, str(FIXTURE))
from load_fixture import load_batch


def _wrap_fsdp2(model, wrap_types, reduce_dtype, reshard_after_forward: bool):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype)
    # Bottom-up fully_shard on matching transformer blocks, then root
    for module in model.modules():
        if type(module) in wrap_types:
            fully_shard(module, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    fully_shard(model, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    return model


def run_trial(
    *,
    batch_per_rank: int,
    recompute_mode: str,  # "off" | "full" | "gen_only"
    vision_sdpa: bool,
    reduce_bf16: bool,
    fsdp_mode: str,  # "fsdp1_full" | "fsdp1_grad" | "fsdp2_full" | "fsdp2_grad"
    steps: int = 10,
    warmup: int = 2,
):
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    np.random.seed(42)

    spec = load_frozen_model(FIXTURE)
    ops = dict(spec.get("operators", {}))
    ops.update(
        {
            "glu": {"numerics": "activation_product", "backend": "triton_fused"},
            "rms_norm": {"numerics": "provider_default", "backend": "triton_fused"},
            "rotary_embedding": {"numerics": "provider_default", "backend": "triton_fused"},
        }
    )
    if vision_sdpa:
        ops["vision_attention"] = {"numerics": "provider_default", "backend": "torch_sdpa"}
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

    # Apply activation checkpointing through Enactive's official ModelTrainingPolicy owner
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
    else:
        raise ValueError(recompute_mode)

    model.train()
    resolved = operators_to_dicts(normalize_operators(model.config.operators))
    prepare_optimizer_parameter_precision(model, parameter_precision="bf16", optimizer_precision="fp32")

    classes = set(model_fsdp_wrap_classes(spec))
    types = {type(m) for m in model.modules() if type(m).__name__ in classes}
    reduce_dtype = torch.bfloat16 if reduce_bf16 else torch.float32

    if fsdp_mode.startswith("fsdp1_"):
        strategy = ShardingStrategy.SHARD_GRAD_OP if fsdp_mode == "fsdp1_grad" else ShardingStrategy.FULL_SHARD
        wrapped = FSDP(
            model,
            device_id=device,
            use_orig_params=True,
            sync_module_states=True,
            sharding_strategy=strategy,
            auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=types),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=reduce_dtype,
                buffer_dtype=torch.bfloat16,
                cast_root_forward_inputs=False,
            ),
        )
    else:
        reshard = fsdp_mode == "fsdp2_full"
        wrapped = _wrap_fsdp2(model.to(device), types, reduce_dtype, reshard_after_forward=reshard)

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
        if fsdp_mode.startswith("fsdp1_"):
            grad_norm = wrapped.clip_grad_norm_(1.0)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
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

    rms_routes = {}
    for m in model.modules():
        if hasattr(m, "_enactive_rms_norm_execution"):
            k = (
                m._enactive_rms_norm_execution.get("forward"),
                m._enactive_rms_norm_execution.get("backward"),
                m._enactive_rms_norm_execution.get("fallback_reason"),
            )
            rms_routes[str(k)] = rms_routes.get(str(k), 0) + 1

    steady_ms = [r["max_rank_ms"] for r in step_rows[warmup:]]
    med_ms = float(np.median(steady_ms))
    samples_per_sec = (batch_per_rank * world) / (med_ms / 1000.0)
    result = {
        "batch_per_rank": batch_per_rank,
        "recompute_mode": recompute_mode,
        "vision_sdpa": vision_sdpa,
        "reduce_bf16": reduce_bf16,
        "fsdp_mode": fsdp_mode,
        "median_step_ms": round(med_ms, 2),
        "samples_per_sec": round(samples_per_sec, 2),
        "peak_alloc_GiB": round(float(peak_alloc.item()) / (1024**3), 2),
        "peak_reserved_GiB": round(float(peak_res.item()) / (1024**3), 2),
        "loss_step0": step_rows[0]["loss"],
        "loss_step4": step_rows[min(4, len(step_rows) - 1)]["loss"],
        "grad_norm_step0": step_rows[0]["grad_norm"],
        "rms_routes": rms_routes,
        "vision_attn_impl": model.understander.model.vision_tower.vision_model.config._attn_implementation,
        "resolved_operators": resolved,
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
        # B8 recompute-off ablation of axes 2, 3, 4
        ("b8_off_r2_add_rms", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=False, reduce_bf16=False, fsdp_mode="fsdp1_grad")),
        ("b8_off_r2_vis_sdpa", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, reduce_bf16=False, fsdp_mode="fsdp1_grad")),
        ("b8_off_r2_bf16_red", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_grad")),
        ("b8_off_r2_fsdp2_grad", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp2_grad")),
        # B64 ablation of axes 1, 2, 3, 4
        ("b64_full_r2_add_rms", dict(batch_per_rank=64, recompute_mode="full", vision_sdpa=False, reduce_bf16=False, fsdp_mode="fsdp1_full")),
        ("b64_full_r2_vis_sdpa", dict(batch_per_rank=64, recompute_mode="full", vision_sdpa=True, reduce_bf16=False, fsdp_mode="fsdp1_full")),
        ("b64_full_r2_bf16_red", dict(batch_per_rank=64, recompute_mode="full", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_full")),
        ("b64_genonly_r2_bf16", dict(batch_per_rank=64, recompute_mode="gen_only", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_full")),
        ("b64_genonly_r2_fsdp2", dict(batch_per_rank=64, recompute_mode="gen_only", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp2_full")),
        # Larger batches unlocked by fused ops (B123 & B160)
        ("b123_full_r2_bf16", dict(batch_per_rank=123, recompute_mode="full", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_full")),
        ("b123_full_r2_fsdp2", dict(batch_per_rank=123, recompute_mode="full", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp2_full")),
        ("b160_full_r2_bf16", dict(batch_per_rank=160, recompute_mode="full", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_full")),
        # Repeat best B8 & B64 for stability
        ("b8_off_r2_bf16_red_rep", dict(batch_per_rank=8, recompute_mode="off", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_grad")),
        ("b64_genonly_r2_bf16_rep", dict(batch_per_rank=64, recompute_mode="gen_only", vision_sdpa=True, reduce_bf16=True, fsdp_mode="fsdp1_full")),
    ]
    records = {}
    for label, cfg in plan:
        if rank == 0:
            print(f"=== Running {label} ===", flush=True)
        try:
            res = run_trial(**cfg)
            if rank == 0:
                records[label] = res
                print(
                    f"  -> {res['samples_per_sec']:.2f} samples/s ({res['median_step_ms']:.2f} ms), "
                    f"alloc={res['peak_alloc_GiB']:.2f} GiB, vis={res['vision_attn_impl']}, "
                    f"loss0={res['loss_step0']:.6f}, loss4={res['loss_step4']:.6f}, rms={res['rms_routes']}",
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
