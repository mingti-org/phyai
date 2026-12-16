"""Run synthetic, fixed-shape PI0.5 input timing with an explicit Orin opt-in."""

from __future__ import annotations
import argparse, json, time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--enable-orin-int8", action="store_true")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutlass-include", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--build-jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if args.out.exists():
        parser.error("Use a fresh output file; previous results are preserved")
    from phyai_orin_int8.compatibility import require_qualified_source

    require_qualified_source()
    from phyai_orin_int8 import configure

    configure(
        cutlass_include=args.cutlass_include,
        cache_dir=args.cache_dir,
        build_jobs=args.build_jobs,
    )
    import numpy as np
    import torch
    from phyai import Engine, EngineArgs
    from phyai.engine_config import (
        BackendConfig,
        DeviceConfig,
        EngineConfig,
        RuntimeConfig,
    )
    from phyai.models.pi05.main_pi05 import PI05Args
    from phyai.models.pi05.scheduler_ws1_pi05 import PI05Request
    from phyai_orin_int8 import install

    def remap(key):
        if key.startswith("model."):
            key = key[6:]
        return (
            None if key == "paligemma_with_expert.gemma_expert.lm_head.weight" else key
        )

    with torch.inference_mode():
        engine = Engine(
            EngineArgs(
                plugin="pi05",
                plugin_args=PI05Args(
                    checkpoint_dir=args.checkpoint,
                    max_batch_size=1,
                    weight_remap=remap,
                    inputs_image_shape=[[224, 224, 3], [224, 224, 3]],
                ),
                config=EngineConfig(
                    backends=BackendConfig(
                        attn="flashinfer", norm="phyai-kernel", linear="flashinfer"
                    ),
                    device=DeviceConfig(target="cuda", params_dtype=torch.bfloat16),
                    runtime=RuntimeConfig(
                        use_cuda_graph=False,
                        flashinfer_workspace_bytes=512 * 1024 * 1024,
                        force_linear_kernel="flashinfer",
                    ),
                ),
            )
        )
        try:
            g = torch.Generator(device="cuda").manual_seed(20261202)
            images = (
                torch.rand((1, 2, 3, 224, 224), device="cuda", generator=g) * 2 - 1
            ).to(torch.bfloat16)
            noise = torch.randn(
                (1, 10, 32), device="cuda", dtype=torch.bfloat16, generator=g
            )
            requests = []
            for length in [16, 48]:
                ids = torch.zeros((1, 200), device="cuda", dtype=torch.int64)
                ids[:, :length] = 1
                ids[:, 0] = 2
                requests.append(
                    PI05Request(
                        pixel_values=images,
                        input_ids=ids,
                        lang_lens=torch.tensor(
                            [length], device="cuda", dtype=torch.int64
                        ),
                        noise=noise,
                    )
                )
            runtime = install(engine, requests) if args.enable_orin_int8 else None
            if runtime is None:
                # A separate BF16 control uses the same fixed graph shapes.
                s = engine.entry.scheduler
                runner = s.llm_runner
                runner._capture_plan = runner.attn_backend.init_capture_metadata(
                    runner._capture_seed_metadata(runner.n_per_sample)
                )
                for req in requests:
                    engine.step(req)
                s.vision_runner.use_cuda_graph = True
                s.vision_runner.setup()
                s.expert_runner.use_cuda_graph = True
                s.expert_runner.setup()
                from phyai_orin_int8.prefix_graph import install as capture_prefix

                capture_prefix(s, (528, 560))
                s._last_layout_key = None
            result = dict(
                backend="orin_int8" if runtime is not None else "bf16",
                performance_fixture_only=True,
                checkpoint=str(args.checkpoint),
                views=2,
                batch=1,
                action_horizon=10,
                denoising_steps=10,
                metric="synchronized engine.step wall time",
                profiler_attached=False,
                shapes={},
            )
            for m, req in zip([528, 560], requests):
                for _ in range(args.warmup):
                    engine.step(req)
                torch.cuda.synchronize()
                values = []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    begin = time.perf_counter_ns()
                    raw = engine.step(req)
                    torch.cuda.synchronize()
                    values.append((time.perf_counter_ns() - begin) * 1e-6)
                if not torch.isfinite(raw).all():
                    raise RuntimeError("Nonfinite model output")
                result["shapes"][str(m)] = dict(
                    p50_ms=float(np.median(values)),
                    p95_ms=float(np.percentile(values, 95)),
                    raw_ms=values,
                )
            if runtime is not None:
                result["runtime"] = runtime.describe()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result, indent=2))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
