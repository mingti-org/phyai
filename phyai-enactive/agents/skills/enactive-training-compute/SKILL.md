---
name: enactive-training-compute
description: Estimate FLOPs, memory traffic, and attainable throughput for a resolved Enactive training recipe. Use for training compute budgets, MFU/HFU accounting, roofline estimates, and the upper bound of a proposed speedup.
---

# Enactive Training Compute

Start from the resolved model, data, runtime, and Accelerate configs, then verify the model's executed dispatch and representative tensor shapes. Record the checkpoint or revision, per-rank microbatch, accumulation, world size, GPU SKU and precision, token lengths, padding, trainable modules, and checkpoint policy. Label assumptions when shapes or dispatch come from configuration alone.

## Count the Work

Break down the step into work such as image encoding, language prefix, action or video generator, backward, recompute, optimizer, and collectives. Keep useful FLOPs, executed FLOPs, device-memory traffic, and interconnect traffic as separate columns.

- For an `M × K` by `K × N` GEMM, count `2 × M × N × K` FLOPs. Count the input and weight gradient GEMMs separately according to which gradients are computed. A frozen projection can still require its input gradient.
- For dense attention, count the QK and PV matmuls using the executed query lengths, key lengths, and query head count. Use the actual KV head count for storage, and account for materialized repeats separately. Distinguish useful attended pairs from executed work when padding or masks change them. Use the length distribution when attention cost depends on products of lengths.
- Include replay of checkpointed regions in executed work. Count intermediate materialization, dtype conversions, and actual FSDP all-gathers and reduce-scatters from the trace when estimating traffic.
- Define the model-work convention before computing MFU. Match the FLOP count and dense peak denominator to the same scope, either per rank or global over a full optimizer update. Use elapsed wall time and report the dtype and peak source. For mixed precision, state the reference peak or show a per-dtype breakdown. Include recompute and any other counted extra model work in HFU. Mark replay or kernel work inferred from config as estimated.

## Bound a Proposed Speedup

For an isolated GPU region, `max(FLOPs / peak compute, bytes / peak bandwidth)` is an optimistic lower bound on device time using a matching hardware specification. Calibrate a practical estimate against achieved rates at the same shapes, dtype, and layout. Account for overlap and dependencies on the step timeline before relating a region to the full step.

If a region contributes fraction `f` of exposed step time and the candidate makes it `s` times as fast, the projected step speedup is `1 / (1 - f + f / s)` when the rest of the timeline stays fixed. Complete elimination saves at most fraction `f` of elapsed time under that assumption. Report the relevant baseline window and what measurement would invalidate the projection.

Write down the result as a calculation with units, observed inputs, assumptions, and the next measurement needed. Use `enactive-training` for measured distributed throughput and `ncu-report-skill` for kernel counters.

The operator-level shape and compute accounting is inspired by the simulation skill cited by PhyAI. The training workflow adds backward, activation recompute, optimizer updates, and FSDP. [PhyAI source note](https://github.com/mingti-org/phyai/blob/698a8e1e5463b7314cdb6aa0f05a6ea0b7e8d064/.claude/skills/model-compute-simulation/cite.md) · [Upstream simulation skill](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/tree/main/skills/model-compute-simulation)
