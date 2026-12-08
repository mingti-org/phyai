# Enactive Evaluation Rules

## Open-Loop Metrics

`eval_trained_data` measures imitation quality on dataset samples.

Common metrics:

- ADE/FDE: lower is better.
- Endpoint threshold success, e.g. `<20cm`: higher is better.
- sign mismatch: lower is better; indicates turn-direction or lateral-direction disagreement.

Use same sample ids and same inference settings for model comparisons.

## Closed-Loop Metrics

Habitat/policy-server evaluation measures rollout behavior. Open-loop wins do not guarantee closed-loop success.

Common metrics:

- SR: success rate.
- SPL: path efficiency weighted by success.
- OS: oracle success.
- 1m variants use stricter success/oracle thresholds.

## Geometry/VGGT Ablations

To claim geometry is useful:

1. Geometry model beats matched non-geometry baseline.
2. Geometry ablation (`zero`, `mask`, or shuffle) degrades metrics.
3. The comparison uses the same data, canonical stats, checkpoint step range, and eval samples.

If ablation does not degrade results, the model may be ignoring geometry tokens.
