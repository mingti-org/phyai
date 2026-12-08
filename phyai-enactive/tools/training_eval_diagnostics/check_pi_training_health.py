"""
Pi checkpoint 健康检查（generator 权重统计 / adaRMS gate / generator norm / 梯度流）。
运行: cd <repo> && CUDA_VISIBLE_DEVICES=0 uv run python tools/training_eval_diagnostics/check_pi_training_health.py --checkpoint <ckpt>
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.simplefilter("ignore", UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

def parse_args():
    p = argparse.ArgumentParser(description="Pi model training health check")
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a specific checkpoint dir. If not given, uses latest checkpoint in --run_dir.",
    )
    p.add_argument(
        "--run_dir",
        default=None,
        help="Training output directory (used to find latest checkpoint if --checkpoint is not given).",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--output_dir",
        default=os.path.join(os.path.dirname(__file__), "output", "test_pi_training_health"),
        help="Directory for saving results JSON.",
    )
    p.add_argument(
        "--run_grad_check",
        action="store_true",
        default=False,
        help="Run a dummy forward+backward pass to check gradient flow (slower).",
    )
    args = p.parse_args()
    if not args.checkpoint and not args.run_dir:
        p.error("either --checkpoint or --run_dir is required")
    return args


def find_latest_checkpoint(run_dir: str) -> str | None:
    """Find the latest checkpoint-NNNNN directory in run_dir."""
    run_path = Path(run_dir)
    if not run_path.exists():
        return None
    ckpts = sorted(
        [d for d in run_path.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
        key=lambda d: int(d.name.split("-")[-1]),
    )
    if not ckpts:
        return None
    return str(ckpts[-1])


def load_pi_model(checkpoint_path: str, device: str):
    from enactive.modeling.models.common.registry import load_enactive_model

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"[load] Loading model from: {checkpoint_path}")
    model = load_enactive_model(checkpoint_path, torch_dtype=dtype)
    model.to(device)
    model.eval()
    print(f"[load] Model type: {type(model).__name__}")
    return model, dtype


def analyze_generator_layers(model) -> list[dict]:
    """Analyze weight statistics of each generator transformer layer."""
    flow_model = model.generator.flow_model
    generator = flow_model.generator_model
    if generator is None:
        print("[generator] generator model not found.")
        return []

    layers_info = []
    for idx, layer in enumerate(generator.layers):
        layer_stats = {"layer_idx": idx}
        total_params = 0
        total_abs_sum = 0.0
        max_abs = 0.0
        all_weights = []

        for name, param in layer.named_parameters():
            w = param.detach().float().cpu()
            total_params += w.numel()
            total_abs_sum += w.abs().sum().item()
            max_abs = max(max_abs, w.abs().max().item())
            all_weights.append(w.flatten())

        if all_weights:
            cat = torch.cat(all_weights)
            layer_stats["num_params"] = total_params
            layer_stats["mean"] = float(cat.mean().item())
            layer_stats["std"] = float(cat.std().item())
            layer_stats["abs_mean"] = float(total_abs_sum / total_params)
            layer_stats["max_abs"] = float(max_abs)
        layers_info.append(layer_stats)
    return layers_info


def analyze_adarms_gates(model) -> list[dict]:
    """Analyze adaRMS projection layers. Key metric: gate magnitude.

    Each adarms_proj[i] outputs 6*H values: (scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn).
    With zeros init, all start at 0. As training progresses, gates grow to allow generator contribution.
    """
    flow_model = model.generator.flow_model
    adarms = flow_model.adarms_proj
    if adarms is None:
        print("[adaRMS] adarms_proj not found.")
        return []

    gen_h = flow_model.generator_hidden_size
    if gen_h is None:
        # Fallback: infer from first projection weight shape
        gen_h = adarms[0].weight.shape[0] // 6

    gates_info = []
    for idx, proj in enumerate(adarms):
        w = proj.weight.detach().float().cpu()
        b = proj.bias.detach().float().cpu()

        # Split bias into 6 chunks to analyze gate values at zero input
        # At initialization (zero input), output = bias
        chunks = b.chunk(6)
        names = ["scale_attn", "shift_attn", "gate_attn", "scale_ffn", "shift_ffn", "gate_ffn"]

        layer_info = {"layer_idx": idx}
        for name, chunk in zip(names, chunks):
            layer_info[f"{name}_bias_mean"] = float(chunk.mean().item())
            layer_info[f"{name}_bias_std"] = float(chunk.std().item())
            layer_info[f"{name}_bias_abs_mean"] = float(chunk.abs().mean().item())
            layer_info[f"{name}_bias_max_abs"] = float(chunk.abs().max().item())

        # Weight norms (indicates how responsive the gate is to time conditioning)
        w_chunks = w.chunk(6, dim=0)
        for name, wc in zip(names, w_chunks):
            layer_info[f"{name}_weight_norm"] = float(wc.norm().item())
            layer_info[f"{name}_weight_abs_mean"] = float(wc.abs().mean().item())

        # Overall weight statistics
        layer_info["total_weight_norm"] = float(w.norm().item())
        layer_info["total_bias_norm"] = float(b.norm().item())

        gates_info.append(layer_info)
    return gates_info


def analyze_projections(model) -> dict:
    """Analyze generator projection layers: state_proj, action_in_proj, action_out_proj, time MLPs."""
    flow_model = model.generator.flow_model
    proj_info = {}

    proj_names = ["state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"]
    for name in proj_names:
        proj = getattr(flow_model, name, None)
        if proj is None:
            proj_info[name] = {"status": "not_found"}
            continue
        w = proj.weight.detach().float().cpu()
        b = proj.bias.detach().float().cpu() if proj.bias is not None else None
        info = {
            "shape": list(w.shape),
            "weight_norm": float(w.norm().item()),
            "weight_mean": float(w.mean().item()),
            "weight_std": float(w.std().item()),
            "weight_abs_mean": float(w.abs().mean().item()),
            "weight_max_abs": float(w.abs().max().item()),
        }
        if b is not None:
            info["bias_norm"] = float(b.norm().item())
            info["bias_abs_mean"] = float(b.abs().mean().item())
        proj_info[name] = info

    return proj_info


def analyze_gradient_flow(model, device, dtype) -> dict:
    """Run a dummy forward+backward pass and check gradient magnitudes."""
    flow_model = model.generator.flow_model

    # Need to temporarily enable gradients
    model.train()

    # Build minimal dummy inputs
    batch_size = 1
    action_horizon = flow_model.config.action_horizon
    action_dim = flow_model.config.action_dim
    max_state_dim = flow_model.config.max_state_dim

    # Create a minimal und context (dummy)
    # We need input_ids to go through the context builder
    from transformers import AutoProcessor
    processor_path = getattr(model.config, "_name_or_path", None)
    if not processor_path and isinstance(getattr(model.config, "vlm_config", None), dict):
        processor_path = model.config.vlm_config.get("processor_path")
    if not processor_path:
        raise ValueError("Cannot infer processor path from checkpoint config; pass a checkpoint with vlm_config.processor_path.")
    processor = AutoProcessor.from_pretrained(
        processor_path,
        fix_mistral_regex=True,
    )
    tokenizer = processor.tokenizer

    dummy_text = "Navigate forward."
    messages = [{"role": "user", "content": [{"type": "text", "text": dummy_text}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)

    from transformers import BatchFeature

    und_context = model.understander_runtime.build_context(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
    )

    condition = BatchFeature({
        "pi_und_context": und_context,
        "nav_embeddings": und_context,
    })

    action_input = BatchFeature({
        "embodiment_id": torch.zeros(batch_size, dtype=torch.long, device=device),
        "state": torch.randn(batch_size, 1, max_state_dim, dtype=dtype, device=device),
        "action": torch.randn(batch_size, action_horizon, action_dim, dtype=dtype, device=device),
        "action_mask": torch.ones(batch_size, action_horizon, action_dim, dtype=dtype, device=device),
    })

    # Forward
    outputs = model.generator(
        condition=condition,
        images=None,
        action_input=action_input,
    )
    loss = outputs["loss"]
    loss.backward()

    # Collect gradient statistics
    grad_info = {}
    # generator layers
    generator = flow_model.generator_model
    if generator is not None:
        for idx, layer in enumerate(generator.layers):
            grads = []
            for name, param in layer.named_parameters():
                if param.grad is not None:
                    grads.append(param.grad.detach().float().cpu().abs().mean().item())
            if grads:
                grad_info[f"generator_layer_{idx}"] = {
                    "mean_abs_grad": float(np.mean(grads)),
                    "max_abs_grad": float(np.max(grads)),
                    "min_abs_grad": float(np.min(grads)),
                }

    # Projections
    for name in ["state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"]:
        proj = getattr(flow_model, name, None)
        if proj is not None and proj.weight.grad is not None:
            grad_info[name] = {
                "mean_abs_grad": float(proj.weight.grad.detach().float().cpu().abs().mean().item()),
            }

    # adaRMS projections
    if flow_model.adarms_proj is not None:
        for idx, proj in enumerate(flow_model.adarms_proj):
            if proj.weight.grad is not None:
                grad_info[f"adarms_proj_{idx}"] = {
                    "mean_abs_grad": float(proj.weight.grad.detach().float().cpu().abs().mean().item()),
                }

    model.zero_grad()
    model.eval()

    return grad_info


def print_summary(generator_info, gates_info, proj_info, grad_info, checkpoint_path):
    """Print a clear summary table to stdout."""
    print("\n" + "=" * 80)
    print(f"Pi Training Health Check: {checkpoint_path}")
    print("=" * 80)

    # generator layers summary
    print("\n--- generator Layer Weight Statistics ---")
    print(f"{'Layer':>6} {'Mean':>10} {'Std':>10} {'AbsMean':>10} {'MaxAbs':>10}")
    print("-" * 50)
    for info in generator_info:
        print(f"{info['layer_idx']:>6d} {info.get('mean', 0):>10.6f} {info.get('std', 0):>10.6f} "
              f"{info.get('abs_mean', 0):>10.6f} {info.get('max_abs', 0):>10.4f}")

    # adaRMS gates summary (key metric)
    print("\n--- adaRMS Gate Analysis (KEY METRIC) ---")
    print("  Gate should start near 0 (zeros init) and grow during training.")
    print("  Larger gate_abs_mean = generator contributes more vs identity mapping.\n")
    print(f"{'Layer':>6} {'gate_attn':>12} {'gate_ffn':>12} {'gate_attn_w':>14} {'gate_ffn_w':>14}")
    print(f"{'':>6} {'(bias abs)':>12} {'(bias abs)':>12} {'(weight norm)':>14} {'(weight norm)':>14}")
    print("-" * 64)
    gate_attn_vals = []
    gate_ffn_vals = []
    for info in gates_info:
        ga = info.get("gate_attn_bias_abs_mean", 0)
        gf = info.get("gate_ffn_bias_abs_mean", 0)
        gaw = info.get("gate_attn_weight_norm", 0)
        gfw = info.get("gate_ffn_weight_norm", 0)
        gate_attn_vals.append(ga)
        gate_ffn_vals.append(gf)
        print(f"{info['layer_idx']:>6d} {ga:>12.6f} {gf:>12.6f} {gaw:>14.4f} {gfw:>14.4f}")

    if gate_attn_vals:
        mean_gate_attn = np.mean(gate_attn_vals)
        mean_gate_ffn = np.mean(gate_ffn_vals)
        print(f"\n  Average gate_attn_bias_abs_mean: {mean_gate_attn:.6f}")
        print(f"  Average gate_ffn_bias_abs_mean:  {mean_gate_ffn:.6f}")
        if mean_gate_attn < 1e-5 and mean_gate_ffn < 1e-5:
            print("  --> Gates are near zero: generator is barely contributing (early training or stuck).")
        elif mean_gate_attn < 0.01:
            print("  --> Gates are small but nonzero: generator is starting to contribute.")
        else:
            print("  --> Gates are significant: generator layers are actively contributing.")

    # Projection summary
    print("\n--- Generator Projection Norms ---")
    print(f"{'Name':>25} {'Shape':>20} {'WeightNorm':>12} {'WeightStd':>12}")
    print("-" * 72)
    for name, info in proj_info.items():
        if info.get("status") == "not_found":
            print(f"{name:>25} {'NOT FOUND':>20}")
            continue
        shape_str = str(info["shape"])
        print(f"{name:>25} {shape_str:>20} {info['weight_norm']:>12.4f} {info['weight_std']:>12.6f}")

    # Gradient flow
    if grad_info:
        print("\n--- Gradient Flow (dummy forward+backward) ---")
        # Sort by mean_abs_grad
        sorted_items = sorted(grad_info.items(), key=lambda x: x[1].get("mean_abs_grad", 0), reverse=True)
        print(f"{'Component':>25} {'MeanAbsGrad':>14}")
        print("-" * 42)
        for name, info in sorted_items[:20]:
            print(f"{name:>25} {info['mean_abs_grad']:>14.2e}")
        if len(sorted_items) > 20:
            print(f"  ... and {len(sorted_items) - 20} more components")

        # Check for vanishing gradients
        min_grad_name, min_grad_info = sorted_items[-1]
        max_grad_name, max_grad_info = sorted_items[0]
        ratio = max_grad_info["mean_abs_grad"] / max(min_grad_info["mean_abs_grad"], 1e-20)
        if ratio > 1e6:
            print(f"\n  WARNING: Gradient ratio (max/min) = {ratio:.1e} -- possible vanishing gradient issue.")
            print(f"    Largest:  {max_grad_name} = {max_grad_info['mean_abs_grad']:.2e}")
            print(f"    Smallest: {min_grad_name} = {min_grad_info['mean_abs_grad']:.2e}")

    print("\n" + "=" * 80)


def main():
    args = parse_args()

    # Resolve checkpoint path
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(args.run_dir)
        if checkpoint_path is None:
            print(f"[ERROR] No checkpoints found in {args.run_dir}")
            print("  Either provide --checkpoint or ensure the run directory has checkpoint-NNNNN subdirs.")
            sys.exit(1)
        print(f"[info] Using latest checkpoint: {checkpoint_path}")
    else:
        if not Path(checkpoint_path).exists():
            print(f"[ERROR] Checkpoint path does not exist: {checkpoint_path}")
            sys.exit(1)

    # Load model
    model, dtype = load_pi_model(checkpoint_path, args.device)

    # Check that this is indeed a pi model
    if getattr(model.config, "generator_core", None) != "action_flow":
        print(f"[WARNING] Expected action_flow core, got {getattr(model.config, 'generator_core', None)}. Results may not be meaningful.")

    # Run analyses
    print("\n[1/4] Analyzing generator layers...")
    generator_info = analyze_generator_layers(model)

    print("[2/4] Analyzing adaRMS gates...")
    gates_info = analyze_adarms_gates(model)

    print("[3/4] Analyzing projection layers...")
    proj_info = analyze_projections(model)

    grad_info = {}
    if args.run_grad_check:
        print("[4/4] Running gradient flow check (dummy forward+backward)...")
        try:
            grad_info = analyze_gradient_flow(model, args.device, dtype)
        except Exception as e:
            print(f"  [WARNING] Gradient check failed: {e}")
            grad_info = {"error": str(e)}
    else:
        print("[4/4] Gradient flow check skipped (use --run_grad_check to enable).")

    # Print summary
    print_summary(generator_info, gates_info, proj_info, grad_info, checkpoint_path)

    # Save results
    ckpt_name = Path(checkpoint_path).name
    run_name = Path(checkpoint_path).parent.name
    tag = f"{run_name}_{ckpt_name}"
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"pi_health_{tag}.json")

    results = {
        "checkpoint": checkpoint_path,
        "run_dir": str(Path(checkpoint_path).parent),
        "generator_layers": generator_info,
        "adarms_gates": gates_info,
        "projections": proj_info,
        "gradient_flow": grad_info,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
