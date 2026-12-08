---
name: enactive-kda
description: Apply the Kernel Design Agents workflow to Enactive CUDA or Triton operator development, numerical validation, profiling and promotion.
---

# Kernel Design Agents for Enactive

Start with the assembled model's executed operator, source location, fallback reason and the representative tensor shapes from a real training step. Record the optimization target, reference implementation, hardware, dtype, strides, masks, rounding points, gradient requirements and reproducible baseline command in the experiment directory. Use `enactive-engineering-principles` for the registry and checkpoint contracts.

1. Locate the expensive region in a warmed training step. Capture an Nsight Systems trace for launches and overlap. For a kernel bottleneck, use the adjacent `ncu-report-skill` and query metrics supported by the target GPU. Record tool versions and counter access. Keep profiler timings separate from clean throughput.
2. Implement one candidate in the owning operator family or in an isolated benchmark. Preserve the reference for paired comparison. Give concurrently compiling ranks independent cache directories when shared-cache races have been observed.
3. Test forward values and input/parameter gradients with representative and adversarial inputs. For a rounding-sensitive BF16 operator compare bit patterns, special values and multiple upstream gradients. For attention cover padding, fully masked queries and all supported mask forms. Exercise documented fallbacks. Set precision criteria before timing and record failures alongside successful cases.
4. Verify dispatch after constructing and reloading the complete model. Measure the full optimizer update at matched inputs, weights, precision, batch, sharding and recomputation. Record the slowest-rank step times, warmup, throughput, **hardware efficiency score** (kernel DRAM/compute SOL% from `ncu-report-skill`, plus end-to-end MFU% / HFU% against target GPU peak), per-rank memory peaks, losses and actual parameter updates. Check reference repeats to interpret variability. Recheck the supported presets that exercise the changed path.
5. Record candidate revision, commands, correctness deltas, benchmark artifacts and the decision to promote, revise or reject. Keep a faster candidate experimental while a required numerical check fails. Promote reusable implementations through the existing operator registry and metadata owners.

Adapted for Enactive from [NVlabs Kernel Design Agents, Agent Flow](https://github.com/NVlabs/kda/blob/acdd79343c5e9d0c7cb96289f26fd3f1051ce785/docs/agent-flow.md). The upstream workflow documentation is by NVlabs and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This adaptation adds Enactive dispatch, distributed measurement and numerical checks.

The companion Nsight Compute skill and helpers are vendored from [MIT HAN Lab, revision c7980a4](https://github.com/mit-han-lab/ncu-report-skill/tree/c7980a43cb88a8734d113b22b57ff66746cf5719) with its MIT license. This revision includes guidance for querying available hardware metrics and its license file.
