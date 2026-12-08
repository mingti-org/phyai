"""Reproducible inference benchmark and legacy training-profile analyzer.

The inference path deliberately has three independent phases: warmup, optional
profiler trace, and timed iterations.  Inputs are loaded from a collated CPU
``.pt`` artifact so a benchmark never silently replaces a real batch with a
synthetic one.  ``torch.load(weights_only=False)`` is intentional: this tool
only consumes local, user-created benchmark artifacts (which may contain a
``BatchFeature``).
"""

import argparse as _argparse
import glob as _glob
import hashlib as _hashlib
import inspect as _inspect
import json as _json
import os
import re as _re
import subprocess as _subprocess
import time
from collections import defaultdict as _defaultdict
from pathlib import Path as _Path

import numpy as np
import torch
from transformers import BatchFeature
from torch.profiler import ProfilerActivity, profile, record_function, schedule, tensorboard_trace_handler

from enactive.modeling.models.common.registry import load_enactive_model
from enactive.runtime.inference.common.precision import load_inference_runtime

REPO_ROOT = _Path(__file__).resolve().parents[2]
MODEL_PATH = os.environ.get("ENACTIVE_PROFILE_MODEL_PATH", "")
DEVICE = "cuda"
DTYPE = torch.bfloat16


def _move_tree(value, device):
    """Move tensors in dict/list/BatchFeature while preserving container types."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, BatchFeature):
        return BatchFeature(data={key: _move_tree(item, device) for key, item in value.items()})
    if isinstance(value, dict):
        return {key: _move_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device) for item in value)
    return value


def _shape_dtype_tree(value, prefix=""):
    result = {}
    if isinstance(value, torch.Tensor):
        result[prefix or "<tensor>"] = {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    elif isinstance(value, (dict, BatchFeature)):
        for key, item in value.items():
            result.update(_shape_dtype_tree(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result.update(_shape_dtype_tree(item, f"{prefix}[{index}]"))
    return result


def _first_batch_size(value):
    if isinstance(value, torch.Tensor) and value.ndim:
        return int(value.shape[0])
    if isinstance(value, (dict, BatchFeature)):
        for item in value.values():
            found = _first_batch_size(item)
            if found is not None:
                return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_batch_size(item)
            if found is not None:
                return found
    return None


def _find_action_input(value):
    if isinstance(value, (dict, BatchFeature)):
        for key in ("action_input", "action_inputs"):
            if key in value and isinstance(value[key], (dict, BatchFeature)):
                return value[key]
        for item in value.values():
            found = _find_action_input(item)
            if found is not None:
                return found
    return None


def _prepare_inputs(model, batch):
    if not isinstance(batch, (dict, BatchFeature)):
        raise TypeError(f"collated batch must be a mapping, got {type(batch).__name__}")
    # Some collators wrap their model payload under ``inputs``.  Keep this
    # generic and only unwrap when the wrapper is the sole mapping entry.
    if set(batch) == {"inputs"} and isinstance(batch["inputs"], (dict, BatchFeature)):
        batch = batch["inputs"]
    declared = getattr(model, "forward_input_names", None)
    if declared:
        batch = {key: value for key, value in batch.items() if key in declared}
    adapter = getattr(model, "adapt_model_inputs", None)
    if callable(adapter):
        batch = adapter(batch, training=False)
        if not isinstance(batch, dict):
            raise TypeError("model.adapt_model_inputs() must return a mapping")
    # ``torch.save`` of a collated BatchFeature is commonly reloaded as a
    # plain nested dict.  Restore the model-owned structured action contract
    # before calling ``get_action``; flattening this boundary would fail only
    # after the expensive model load.
    if isinstance(batch.get("action_input"), dict) and not isinstance(batch["action_input"], BatchFeature):
        batch["action_input"] = BatchFeature(batch["action_input"])
    return batch


def _make_fixed_noise(model_inputs, device, model):
    action_input = _find_action_input(model_inputs)
    action = action_input.get("action") if action_input is not None else None
    if isinstance(action, torch.Tensor) and action.ndim >= 3:
        shape = tuple(action.shape)
        dtype = action.dtype if action.is_floating_point() else DTYPE
    else:
        config = getattr(model, "config", None)
        shape = (
            _first_batch_size(model_inputs) or 1,
            int(getattr(config, "action_horizon", 1)),
            int(getattr(config, "action_dim", 4)),
        )
        dtype = getattr(model, "dtype", DTYPE)
    return torch.randn(shape, device=device, dtype=dtype, generator=torch.Generator(device=device).manual_seed(0))


def _invoke(model, model_inputs, *, steps, initial_noise, compute_dtype, signature=None):
    payload = dict(model_inputs)
    signature = signature or _inspect.signature(model.get_action)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values())
    for key, value in (("num_inference_steps", steps), ("initial_noise", initial_noise)):
        if accepts_kwargs or key in signature.parameters:
            payload[key] = value
    with torch.no_grad(), torch.autocast(
        device_type=initial_noise.device.type,
        dtype=compute_dtype,
        enabled=compute_dtype != torch.float32,
    ):
        return model.get_action(**payload)


def _git_revision():
    try:
        return _subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def _save_cpu_output(output, path):
    if isinstance(output, torch.Tensor):
        return output.detach().float().cpu()
    if isinstance(output, (dict, BatchFeature)):
        return {key: _save_cpu_output(value, path) for key, value in output.items()}
    if isinstance(output, (list, tuple)):
        return type(output)(_save_cpu_output(value, path) for value in output)
    return output


def _summarize_output(value, prefix=""):
    """Small JSON-safe numeric summary for quick eager/compiled comparisons."""
    if isinstance(value, torch.Tensor):
        flat = value.float().reshape(-1)
        return {
            prefix or "<tensor>": {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "mean": float(flat.mean()) if flat.numel() else 0.0,
                "abs_max": float(flat.abs().max()) if flat.numel() else 0.0,
            }
        }
    result = {}
    if isinstance(value, (dict, BatchFeature)):
        for key, item in value.items():
            result.update(_summarize_output(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result.update(_summarize_output(item, f"{prefix}[{index}]"))
    return result


def benchmark(argv=None):
    parser = _argparse.ArgumentParser(description="Benchmark Enactive inference with a real collated batch")
    parser.add_argument("--checkpoint", default=MODEL_PATH, help="checkpoint directory (or ENACTIVE_PROFILE_MODEL_PATH)")
    parser.add_argument("--batch", required=True, help="local collated CPU .pt batch artifact")
    parser.add_argument("--output", required=True, help="directory for JSON/outputs/trace artifacts")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--inference-steps", type=int, default=5)
    parser.add_argument(
        "--inference-runtime",
        help="the same inference runtime YAML used by the policy server",
    )
    parser.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"), default=None)
    parser.add_argument("--compile-mode", choices=("none", "default", "reduce-overhead"), default=None)
    parser.add_argument("--profile", action="store_true", help="write a separate PyTorch profiler trace")
    args = parser.parse_args(argv)
    if not args.checkpoint:
        parser.error("--checkpoint or ENACTIVE_PROFILE_MODEL_PATH is required")
    if not torch.cuda.is_available():
        raise RuntimeError("inference benchmark requires CUDA; submit it through Slurm on a GPU node")
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("--warmup must be >= 0 and --iterations must be > 0")
    if args.inference_steps <= 0:
        parser.error("--inference-steps must be > 0")

    runtime = load_inference_runtime(
        args.inference_runtime, compute_precision=args.compute_precision, compile_mode=args.compile_mode,
    )
    runtime.precision.validate_device(torch.device(DEVICE))
    compute_dtype = runtime.precision.compute_dtype
    output_dir = _Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    batch_cpu = torch.load(args.batch, map_location="cpu", weights_only=False)
    model = load_enactive_model(
        args.checkpoint,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )
    runtime.precision.validate_model(model)
    model.to(device=DEVICE).eval()
    parameter_dtypes = _defaultdict(int)
    for parameter in model.parameters():
        parameter_dtypes[str(parameter.dtype)] += parameter.numel()
    model_inputs_cpu = _prepare_inputs(model, batch_cpu)
    shape_dtype = _shape_dtype_tree(model_inputs_cpu)
    model_inputs = _move_tree(model_inputs_cpu, DEVICE)
    fixed_noise = _make_fixed_noise(model_inputs, DEVICE, model)
    get_action_signature = _inspect.signature(model.get_action)
    fixed_noise_supported = (
        "initial_noise" in get_action_signature.parameters
        or any(parameter.kind == parameter.VAR_KEYWORD for parameter in get_action_signature.parameters.values())
    )
    configure_runtime = getattr(model, "configure_inference_runtime", None)
    if callable(configure_runtime):
        configure_runtime(compile_mode=runtime.compile_mode, training=False)
    elif runtime.compile_mode != "none":
        raise AttributeError("model does not expose configure_inference_runtime(compile_mode=...)")

    def run_one():
        return _invoke(
            model, model_inputs, steps=args.inference_steps,
            initial_noise=fixed_noise, compute_dtype=compute_dtype, signature=get_action_signature,
        )

    # Record lazy compilation/first use separately, even when warmup=0.
    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    run_one()
    torch.cuda.synchronize()
    cold_call_ms = (time.perf_counter() - cold_start) * 1000.0
    for _ in range(max(0, args.warmup - 1)):
        run_one()
    torch.cuda.synchronize()

    if args.profile:
        trace_dir = output_dir / "trace"
        trace_dir.mkdir(exist_ok=True)
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=0, active=args.iterations, repeat=1),
            on_trace_ready=tensorboard_trace_handler(str(trace_dir)),
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            for _ in range(args.iterations):
                with record_function("EnactiveInference"):
                    run_one()
                profiler.step()
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    wall_ms, cuda_ms, last_output = [], [], None
    cuda_events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(args.iterations)
    ]
    with torch.no_grad():
        for index in range(args.iterations):
            start_wall = time.perf_counter()
            start_cuda, end_cuda = cuda_events[index]
            start_cuda.record()
            last_output = run_one()
            end_cuda.record()
            end_cuda.synchronize()
            wall_ms.append((time.perf_counter() - start_wall) * 1000.0)
            cuda_ms.append(float(start_cuda.elapsed_time(end_cuda)))

    output_cpu = _save_cpu_output(last_output, output_dir / "output.pt")
    torch.save(output_cpu, output_dir / "output.pt")
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    metadata = {
        "checkpoint": str(_Path(args.checkpoint).expanduser().resolve()),
        "batch": str(_Path(args.batch).expanduser().resolve()),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "inference_steps": args.inference_steps,
        "compile_mode": runtime.compile_mode,
        "compute_precision": runtime.precision.compute_precision,
        "parameter_numel_by_dtype": dict(parameter_dtypes),
        "inference_runtime": str(_Path(args.inference_runtime).resolve()) if args.inference_runtime else None,
        "cold_call_ms": cold_call_ms,
        "effective_warmup_calls": max(1, args.warmup),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "hostname": os.uname().nodename,
        "timing_scope": "GPU-resident model.get_action; excludes preprocessing, H2D, HTTP, action decoding",
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): _hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                _Path(__file__),
                REPO_ROOT / "enactive/modeling/models/layerwise/action_flow/flow_matching_generator.py",
            )
        },
        "fixed_noise": {"enabled": fixed_noise_supported, "shape": list(fixed_noise.shape), "dtype": str(fixed_noise.dtype), "seed": 0},
        "input_shapes_dtypes": shape_dtype,
        "git_revision": _git_revision(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_ms": {"p50": float(np.percentile(wall_ms, 50)), "p95": float(np.percentile(wall_ms, 95)), "mean": float(np.mean(wall_ms))},
        "cuda_ms": {"p50": float(np.percentile(cuda_ms, 50)), "p95": float(np.percentile(cuda_ms, 95)), "mean": float(np.mean(cuda_ms))},
        "wall_samples_ms": wall_ms,
        "cuda_samples_ms": cuda_ms,
        "peak_memory_gb": peak_mem,
        "peak_reserved_memory_gb": peak_reserved,
        "output_artifact": str(output_dir / "output.pt"),
        "output_summary": _summarize_output(output_cpu),
    }
    with (output_dir / "benchmark.json").open("w", encoding="utf-8") as stream:
        _json.dump(metadata, stream, indent=2, ensure_ascii=False)
    print(_json.dumps(metadata, indent=2, ensure_ascii=False))
    return metadata

# ═══════════════════════════════════════════════════════════════════════════════
# 训练 Profiling 分析模式
# 用法: python scripts/prefill_enactive_speed.py <output_dir> [--log <log_file>]
#
# 示例:
#   python scripts/prefill_enactive_speed.py output/<training-run>
#   python scripts/prefill_enactive_speed.py output/... --log run.log
#
# 如何保存日志:
#   ./scripts/entrypoints/train/train_enactive.sh 2>&1 | tee output/.../run.log
# ═══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────── 解析器 ────────────────────────────────────

def _parse_trainer_state(output_dir: _Path) -> list:
    """从 checkpoint-*/trainer_state.json 读取每步指标。"""
    files = sorted(_glob.glob(str(output_dir / "checkpoint-*" / "trainer_state.json")))
    if not files:
        return [], 0.0
    with open(files[-1]) as f:
        state = _json.load(f)
    runtime = 0.0
    for entry in reversed(state.get("log_history", [])):
        if "train_runtime" in entry:
            runtime = entry["train_runtime"]
            break
    return state.get("log_history", []), runtime


def _parse_profile_log(log_file: str) -> list:
    """解析 stdout 日志中的 [Profile Step X] 行。"""
    steps = []
    pat = _re.compile(
        r"\[Profile Step (\d+)\].*?Time: ([\d.]+)s.*?TPS: ([\d.]+) samples/s.*?"
        r"Mem Alloc: ([\d.]+)GB.*?Mem Rsrv: ([\d.]+)GB.*?Peak Mem: ([\d.]+)GB"
    )
    try:
        with open(log_file) as f:
            for line in f:
                m = pat.search(line)
                if m:
                    steps.append({
                        "step": int(m.group(1)),
                        "compute_time": float(m.group(2)),
                        "tps": float(m.group(3)),
                        "mem_alloc_gb": float(m.group(4)),
                        "mem_rsrv_gb": float(m.group(5)),
                        "peak_mem_gb": float(m.group(6)),
                    })
    except FileNotFoundError:
        pass
    return steps


def _parse_pytorch_trace(output_dir: _Path) -> dict:
    """解析 profiling_trace/*.pt.trace.json，提取各阶段耗时。"""
    trace_files = list((output_dir / "profiling_trace").glob("*.pt.trace.json"))
    if not trace_files:
        return {}
    with open(sorted(trace_files)[0]) as f:
        data = _json.load(f)
    result = _defaultdict(list)
    for e in data.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        name = e.get("name", "")
        dur_s = e.get("dur", 0) / 1e6
        if cat == "user_annotation":
            result[name].append(dur_s)
        if "DataLoader" in name:
            result["DataLoader.__next__"].append(dur_s)
    return dict(result)


# ─────────────────────────────── 打印工具 ──────────────────────────────────

def _sec(v): return f"{v:.2f}s"
def _pct(v): return f"{v:.1f}%"
def _bar(v, total, width=28):
    n = int(v / total * width) if total > 0 else 0
    return "█" * n + "░" * (width - n)

def _section(title):
    print()
    print("┌" + "─" * 68 + "┐")
    print(f"│  {title:<66}│")
    print("└" + "─" * 68 + "┘")


# ─────────────────────────────── 分析函数 ──────────────────────────────────

def _analyze_compute(trace, total_steps):
    _section("① Compute 分解  （来自 PyTorch Profiler Trace）")

    profiler_steps = [v for k, v in trace.items() if k.startswith("ProfilerStep#")]
    n_prof = sum(len(v) for v in profiler_steps)
    total_t = sum(sum(v) for v in profiler_steps)

    if n_prof == 0:
        print("  [!] 未找到 ProfilerStep 事件，trace 为空。")
        return {}

    step_t = total_t / n_prof
    print(f"\n  profiler 采样: {n_prof} 步 / 总 {total_steps} 步  |  采样窗口均步时: {_sec(step_t)}")

    phases = {
        "Data_Prep":                  "数据预处理 (device_to)",
        "VLA_Forward":                "VLA 前向 (VLM+DiT)",
        "VLA_Backward":               "VLA 反向传播",
        "Optimizer.step#AdamW.step":  "AdamW optimizer.step",
        "DataLoader.__next__":        "DataLoader 取数 (窗口内)",
    }
    nccl_total = sum(sum(v) for k, v in trace.items() if k.startswith("nccl:")) / n_prof

    print(f"\n  {'阶段':<38} {'均值':>7}  {'占比':>6}  {'分布'}")
    print(f"  {'─'*38} {'─'*7}  {'─'*6}  {'─'*28}")

    summary = {}
    for key, label in phases.items():
        if key in trace:
            vals = trace[key]
            avg = sum(vals) / len(vals)
            summary[key] = avg
            print(f"  {label:<38} {_sec(avg):>7}  {_pct(avg/step_t*100):>6}  {_bar(avg, step_t)}")
    if nccl_total > 0:
        print(f"  {'NCCL 通信 (均摊)':<38} {_sec(nccl_total):>7}  {_pct(nccl_total/step_t*100):>6}  {_bar(nccl_total, step_t)}")
        summary["nccl"] = nccl_total

    # 序列长度方差检测
    for key, label in [("VLA_Forward", "前向"), ("VLA_Backward", "反向")]:
        if key in trace and len(trace[key]) > 1:
            vals = trace[key]
            ratio = max(vals) / min(vals)
            flag = "🔴" if ratio > 1.8 else ("🟡" if ratio > 1.3 else "🟢")
            print(f"\n  {flag} {label}耗时最大/最小 = {ratio:.1f}x  "
                  f"({_sec(min(vals))} ~ {_sec(max(vals))})")
            if ratio > 1.5:
                print("     → 批次序列长度差异显著，是吞吐波动的主要原因")

    return summary


def _analyze_dataloader(log_steps, total_runtime_s, total_steps, batch_size, world_size):
    _section("② 数据加载瓶颈分析")

    eff_bs = batch_size * world_size
    avg_total = total_runtime_s / total_steps if total_steps > 0 else 0

    if not log_steps:
        print(f"\n  均步时（估算）: {_sec(avg_total)}  （{total_steps} steps / {_sec(total_runtime_s)}）")
        print("\n  ⚠️  未提供日志文件，无法分解计算 vs 数据加载时间。")
        print("     下次运行时保存日志: ./scripts/entrypoints/train/train_enactive.sh 2>&1 | tee run.log")
        print("     然后: python scripts/prefill_enactive_speed.py <dir> --log run.log")
        return

    compute_ts = [s["compute_time"] for s in log_steps]
    avg_comp = sum(compute_ts) / len(compute_ts)
    data_gap = avg_total - avg_comp
    data_pct = data_gap / avg_total * 100 if avg_total > 0 else 0
    tps_vals = [s["tps"] for s in log_steps]

    print(f"\n  有效 batch size: {eff_bs}  ({batch_size}/GPU × {world_size} GPUs)")
    print()
    rows = [
        ("平均总步时 (含数据加载)",    avg_total,  ""),
        ("  ├─ 计算步时 (PerfMonitor)", avg_comp,  _bar(avg_comp, avg_total)),
        ("  └─ 数据加载空洞 (差值) ←", data_gap,  _bar(data_gap, avg_total) + " ← 瓶颈"),
    ]
    for label, val, bar in rows:
        print(f"  {label:<35} {_sec(val):>8}  {_pct(val/avg_total*100) if avg_total>0 else '':>6}  {bar}")

    print(f"\n  计算步时范围: {_sec(min(compute_ts))} ~ {_sec(max(compute_ts))}")
    print(f"  吞吐量范围:   {min(tps_vals):.1f} ~ {max(tps_vals):.1f} samples/s")
    print(f"  理论吞吐上限: {eff_bs / avg_comp:.1f} samples/s  （纯计算，无数据等待）")

    flag = "🔴" if data_pct > 40 else ("🟡" if data_pct > 20 else "🟢")
    msg = {
        "🔴": f"数据加载是主瓶颈！GPU 有 {_pct(data_pct)} 时间在等 CPU 准备数据。",
        "🟡": f"数据加载有一定开销（{_pct(data_pct)}），有优化空间。",
        "🟢": f"数据加载占比正常（{_pct(data_pct)}）。",
    }[flag]
    print(f"\n  {flag} {msg}")


def _analyze_memory(log_steps):
    _section("③ 序列长度不均匀性  （Mem Reserved 作代理指标）")

    if not log_steps:
        print("  ⚠️  需要 --log 文件才能分析（Mem Rsrv 数据在 stdout 日志里）。")
        return

    mem = [s["mem_rsrv_gb"] for s in log_steps]
    avg_m = sum(mem) / len(mem)
    ratio = max(mem) / min(mem) if min(mem) > 0 else 1.0

    print(f"\n  Mem Reserved:  min={min(mem):.1f} GB  avg={avg_m:.1f} GB  max={max(mem):.1f} GB")
    print(f"  最大/最小比:   {ratio:.1f}x")

    # 分桶直方图
    n_buckets = 10
    lo, hi = min(mem), max(mem)
    span = (hi - lo) or 1.0
    counts = [0] * n_buckets
    for v in mem:
        idx = min(int((v - lo) / span * n_buckets), n_buckets - 1)
        counts[idx] += 1
    max_cnt = max(counts) or 1

    print(f"\n  Mem Rsrv 分布 ({len(mem)} steps):")
    for i in range(n_buckets):
        lo_b = lo + i * span / n_buckets
        hi_b = lo + (i + 1) * span / n_buckets
        bar = "█" * int(counts[i] / max_cnt * 24)
        print(f"    {lo_b:5.0f}~{hi_b:.0f}GB │{bar:<24} {counts[i]}")

    flag = "🔴" if ratio > 2.5 else ("🟡" if ratio > 1.5 else "🟢")
    print(f"\n  {flag} 显存波动 {ratio:.1f}x —— ", end="")
    if ratio > 2.5:
        print("批次序列长度严重不均，导致 VLM attention 计算量差异巨大，\n"
              "       且长序列 batch 的 CPU 预处理耗时更长，造成 GPU 等待放大。")
    elif ratio > 1.5:
        print("序列长度有一定不均匀，建议开启 bucket sampling。")
    else:
        print("序列长度较均匀，不是主要瓶颈。")


def _analyze_loss(trainer_steps):
    _section("④ Loss / Grad Norm 分析")

    if not trainer_steps:
        print("  ⚠️  未找到 trainer_state.json。")
        return

    def stats(key):
        vals = [s.get(key, 0.0) for s in trainer_steps if key in s]
        if not vals:
            return None
        return min(vals), sum(vals)/len(vals), max(vals)

    print(f"\n  步数: {len(trainer_steps)}\n")
    print(f"  {'指标':<22} {'min':>10}  {'avg':>10}  {'max':>10}  {'max/min':>8}")
    print(f"  {'─'*22} {'─'*10}  {'─'*10}  {'─'*10}  {'─'*8}")
    for key, label in [("loss","loss(total)"), ("action_loss","action_loss"),
                        ("lm_loss","lm_loss"), ("grad_norm","grad_norm")]:
        r = stats(key)
        if r is None:
            continue
        mn, avg, mx = r
        ratio = mx / mn if mn > 0 else float("inf")
        flag = " ⚠️" if (key == "grad_norm" and mx > 1000) else ""
        print(f"  {label:<22} {mn:>10.3f}  {avg:>10.3f}  {mx:>10.3f}  {ratio:>7.1f}x{flag}")

    # 异常 grad_norm 步
    gn_stats = stats("grad_norm")
    if gn_stats:
        threshold = gn_stats[1] * 4
        outliers = [(s["step"], s["grad_norm"]) for s in trainer_steps
                    if s.get("grad_norm", 0) > threshold]
        if outliers:
            print(f"\n  ⚠️  grad_norm 异常步（> avg×4 = {threshold:.0f}）:")
            for step, gn in outliers:
                print(f"     Step {step:>4}: {gn:.1f}")

    # Loss ASCII 折线图
    losses = [s.get("loss", 0) for s in trainer_steps]
    if len(losses) >= 4:
        lo, hi = min(losses), max(losses)
        span = (hi - lo) or 1.0
        H = 5
        print(f"\n  Loss 曲线（↑={hi:.1f}  ↓={lo:.1f}）:")
        for row in range(H, 0, -1):
            thresh = lo + span * row / H
            line = "  "
            for v in losses:
                line += "▓" if v >= thresh else "·"
            print(line)
        print("  " + "▔" * len(losses))
        print(f"  step1{'→':>{max(1, len(losses)-8)}}step{len(losses)}"
              f"   {losses[0]:.3f} → {losses[-1]:.3f}")


def _print_recommendations(log_steps, trace, data_pct_hint, mem_ratio_hint):
    _section("⑤ 优化建议（按优先级排序）")

    fwd_ratio = 1.0
    if "VLA_Forward" in trace and len(trace["VLA_Forward"]) > 1:
        fwd = trace["VLA_Forward"]
        fwd_ratio = max(fwd) / min(fwd)

    recs = []

    if data_pct_hint > 30:
        recs.append(("🔴 高优", "增大 dataloader_num_workers",
            f"当前数据加载占总步时约 {data_pct_hint:.0f}%，GPU 大量时间在等 CPU。\n"
            "     dataloader_num_workers 是独立预处理数据的 CPU 子进程数。\n"
            "     每个 worker 在后台并行 tokenize / 图像处理，主进程训练时数据已就绪。\n"
            "     建议: 从 12 → 24（需确认 CPU 核数 ≥ 24，用 nproc 查看）。"))

    if mem_ratio_hint > 2.0 or fwd_ratio > 1.5:
        recs.append(("🔴 高优", "开启序列长度分桶采样 (bucket sampler)",
            "相同 batch 内序列长度差异大时，短序列被大量 padding 填充，\n"
            "     VLM attention 的计算量以 O(seq²) 增长——长序列拖慢整批。\n"
            "     在 Dataset sampler 中按 token 数分桶（如 ±10% 误差），\n"
            "     可将 forward 时间方差降低 50%+，同时减少 padding 浪费。"))

    if mem_ratio_hint > 2.0:
        recs.append(("🟡 中优", "设置 max_token_length 截断超长序列",
            "极长序列 batch（Mem Rsrv 最大值）的计算量是正常 batch 的数倍，\n"
            "     且 DataLoader worker 预处理它时 CPU 耗时也更长，双重放大延迟。\n"
            "     在 collate_fn 中对 input_ids 超过阈值（如 2048 tokens）的样本做截断。"))

    recs.append(("🟡 中优", "检查数据存储 IO 速度",
        "若数据集在 NFS / HDD，IO 会成为 worker 的瓶颈。\n"
        "     运行: iostat -x 1 5 观察磁盘 %util 是否接近 100%。\n"
        "     高频数据集可 rsync 到本地 NVMe SSD（速度差距通常 5~20x）。"))

    recs.append(("🟡 中优", "在 DataLoader 中设置 prefetch_factor",
        "persistent_workers=True（已设置）+ prefetch_factor=4 让每个 worker\n"
        "     提前准备更多 batch 放入队列，进一步减少 GPU 等待的概率。"))

    recs.append(("ℹ️  参考", "dataloader_num_workers 含义说明",
        "该参数指定 DataLoader 启动的后台子进程数量。\n"
        "     = 0: 数据在主进程串行加载（最慢）\n"
        "     = N: 启动 N 个子进程并行预处理，主进程异步取结果\n"
        "     N 越大吞吐越高，但受 CPU 核数、内存带宽限制。\n"
        "     一般取值: min(num_cpus // num_gpus, 16) 是一个合理起点。"))

    print()
    for i, (priority, title, detail) in enumerate(recs, 1):
        print(f"  [{priority}]  {title}")
        print(f"     {detail}")
        print()


# ─────────────────────────────── 主函数 ────────────────────────────────────

def analyze_training_profile():
    parser = _argparse.ArgumentParser(
        description="分析 prefile_train_enactive_cotrain.py 输出的 profiling 目录",
        formatter_class=_argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("output_dir", help="prefill 训练输出目录")
    parser.add_argument("--log", default=None,
                        help="包含 [Profile Step X] 行的 stdout 日志（可选）")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()

    output_dir = _Path(args.output_dir)
    if not output_dir.exists():
        print(f"错误: 目录不存在: {output_dir}")
        return 1

    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║        Enactive 训练 Profiling 分析器                                   ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"  目录: {output_dir}")

    print("\n[1/4] 读取 trainer_state ...")
    trainer_steps, total_runtime_s = _parse_trainer_state(output_dir)
    total_steps = len(trainer_steps)
    print(f"      {total_steps} 步  |  train_runtime = {total_runtime_s:.1f}s")

    print("[2/4] 读取 PyTorch Trace ...")
    trace = _parse_pytorch_trace(output_dir)
    print(f"      阶段: {[k for k in trace if not k.startswith('nccl:') and 'Profiler' not in k]}")

    print("[3/4] 读取步级日志 ...")
    log_steps = []
    log_src = args.log or str(output_dir / "run.log")
    log_steps = _parse_profile_log(log_src)
    if log_steps:
        print(f"      解析到 {len(log_steps)} 步（来自 {log_src}）")
    else:
        print("      未找到日志文件，部分分析将跳过。")
        print(f"      提示: ./scripts/entrypoints/train/train_enactive.sh 2>&1 | tee {output_dir}/run.log")

    print("[4/4] 开始分析 ...\n")

    _analyze_compute(trace, total_steps)

    # 计算 data_pct 和 mem_ratio 供 recommendations 使用
    data_pct = 0.0
    mem_ratio = 1.0
    avg_total = total_runtime_s / total_steps if total_steps > 0 else 0
    if log_steps:
        avg_comp = sum(s["compute_time"] for s in log_steps) / len(log_steps)
        data_pct = (avg_total - avg_comp) / avg_total * 100 if avg_total > 0 else 0
        mem = [s["mem_rsrv_gb"] for s in log_steps]
        mem_ratio = max(mem) / min(mem) if min(mem) > 0 else 1.0

    _analyze_dataloader(log_steps, total_runtime_s, total_steps,
                        args.batch_size, args.world_size)
    _analyze_memory(log_steps)
    _analyze_loss(trainer_steps)
    _print_recommendations(log_steps, trace, data_pct, mem_ratio)

    print("═" * 70)
    print("  分析完成。下次运行时加 2>&1 | tee run.log 可获得完整步级数据。")
    print("═" * 70)
    print()
    return 0


if __name__ == "__main__":
    import sys as _sys
    # 如果第一个参数看起来像目录路径，进入训练分析模式；否则运行推理 benchmark
    if len(_sys.argv) > 1 and not _sys.argv[1].startswith("--"):
        _sys.exit(analyze_training_profile())
    else:
        benchmark()
