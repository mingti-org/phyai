---
name: enactive-experiment-lessons
description: Use when proposing or reviewing Enactive model structure, training objectives, memory, geometry, canonical actions, DAgger, closed-loop evaluation, ablations, or experiment plans.
---

# Enactive Experiment Lessons

This skill is a decision guardrail for experiments. It records conditional evidence and prevents a small or mismatched result from becoming a model claim.

## Evidence rule

Every numeric or negative claim must record `evidence_date`, run or checkpoint, evaluation protocol, sample size, and a falsifier. If that information is unavailable, label the statement a hypothesis and design the smallest matched experiment that could disprove it. Historical source names describe information-flow ideas only; runtime identity uses current canonical `model_type` values (`layerwise`, `conditioned`, `generator`, `understander`, or diagnostic `tiny`) and explicit capabilities.

## Reliable baseline

The current navigation baseline combines video history, generation state, and canonical action/post-transform statistics. Historical records used a fixed sampling count, smoothing value, and denoising-step count; recover the exact values with their evidence metadata before reuse. Compare new structures on the same data, sample IDs, normalization, checkpoint scope, and inference settings.

## Known failure patterns

- Free-form progress summaries can turn future goals into completed facts. Use structured progress, stop readiness, and remaining-distance fields.
- A high closed-loop rate is untrusted when open-loop yaw/dyaw, length ratio, or strict stop checks collapse.
- An auxiliary head can learn its own metric while degrading the action policy. Require an inference dependency and a zero/mask ablation.
- More state or future tokens do not automatically improve memory; extra tokens often add noise or domain-specific gains.
- Geometry or VGGT features are not a default replacement for visual history. Define token semantics, retain the RGB history comparison, and prove use with zero/mask/shuffle ablations.
- Correction-only DAgger can damage the original policy. Mix corrected data with the base distribution and verify recovery against the teacher trajectory.
- Open-loop loss cannot by itself explain collision, sliding, recovery, or stop/progress failures.

## Minimum experiment

For a new structure, loss, memory, or data transform:

1. Write the hypothesis and falsifier.
2. Resolve the current model/data/runtime configuration and checkpoint contract.
3. Run a matched baseline and candidate on fixed Minti scene0002, Minti scene0003, and Seg-CE R2R100 subsets when applicable.
4. Add Habitat closed-loop only after open-loop contracts pass.
5. Run a targeted zero/mask/shuffle or module-off ablation.
6. Report Endpoint, ADE/FDE, sign mismatch, trajectory length ratio, stop timing, and failure buckets.

## Direction preference

Prefer changes that keep the reliable visual-history generator, make memory structured, and couple future/action information inside the denoising path when that information is required at inference. Avoid standalone auxiliary heads, free-form memory, pure geometry replacement, and single-domain smoke improvements.

Read the focused evidence records for details:

- [model_lessons.md](references/model_lessons.md) for architecture and memory;
- [evaluation_lessons.md](references/evaluation_lessons.md) for matched open/closed-loop evidence;
- [data_lessons.md](references/data_lessons.md) for canonical action and checkpoint metadata.
