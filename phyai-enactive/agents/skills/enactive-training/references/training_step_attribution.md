# Training Step Attribution

Use this playbook when a fast inference path or small benchmark suggests a change to the full training step. Start with a warmed optimizer-update window and find the rank whose progress limits the step. Use `perf-nsight-systems` to align the CPU, GPU, and collective timelines. Correlate the idle intervals with launches, data readiness, dependencies, or waits. Attribute overlapping work by its exposed time on the critical path. Measure final throughput separately with profiling disabled.

| Trace evidence | Candidate and matched comparison |
| --- | --- |
| GPU gaps track CPU submission or tensor-to-host synchronization | Measure one change at a time. Remove a verified synchronization or compare graph capture on and off for a stable training region. Count capture, recompiles, and replay separately. Verify replay across distinct batches and optimizer updates with the same masks and RNG behavior. |
| The same computation runs in forward and checkpoint replay | Identify which inputs, parameter version, dtype, and RNG state determine the result. Test passing a differentiable result across the checkpoint boundary while keeping parameter access within its FSDP owner. Measure the cost of retaining it through backward. |
| Projections, KV, or intermediate tensors are copied or materialized | Trace layout, storage, dtype, and stride through the writer, reader, and backward. Compare byte traffic and kernel dispatch for otherwise matched inputs. Check prefix and suffix gradients and masking when attention consumes distinct KV segments. |
| An operator dominates exposed GPU time | Use `ncu-report-skill` on the exact executed operator and representative shapes. Route a training kernel candidate through `enactive-kda` and retain the reference for paired measurement. |

Keep model config choices for attention, masks, precision, and training execution explicit. Treat a different backend or layout selection as a separate comparison. Resolve the recipe after assembly and checkpoint reload when dispatch depends on them.

At a fixed seed and checkpoint, check intermediate tensors at the changed boundary, then check loss, input and parameter gradients, and the post-update weights on multiple representative steps. If a comparison fails, report the first diverging boundary, the executed backend, and the configured numerical criteria. Include peak memory, slowest-rank throughput, and the repeated reference's variability in the decision.

Matched reference inputs and boundary-by-boundary comparison are adapted from PhyAI's model implementation guidance. [PhyAI validation and performance guidance](https://github.com/mingti-org/phyai/blob/698a8e1e5463b7314cdb6aa0f05a6ea0b7e8d064/.claude/skills/phyai-model-implement/SKILL.md#validation-workflow)
