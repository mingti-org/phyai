# Enactive Evaluation Canary

Use this skill to turn a behavior claim into a reproducible comparison. Training loss diagnoses optimization; a fixed canary decides whether policy behavior changed.

## Scope

Use the current public CLI and checkpoint metadata for:

- open-loop `eval data` comparisons;
- policy-server or Habitat closed-loop checks;
- checkpoint loading, normalization, prompt, embodiment, action-tokenizer, and horizon contracts;
- failure taxonomy, paired metrics, snapshots, and videos.

For training health, use `$enactive-training`. For browser playback, follow the [artifact visualization workflow](artifact_visualization.md).

## Decision workflow

1. Define the claim, candidate, baseline, fixed sample or episode manifest, inference settings, and output directory before running either side.
2. Confirm the repository and public interface. Run `uv run python -m cli --help`, then the relevant subcommand help; do not resurrect deleted script paths.
3. Run the train/infer contract check before interpreting behavior:

   ```bash
   uv run python tools/training_eval_diagnostics/check_train_infer_contract.py \
     output/<run>/checkpoint-XXXX \
     --data-config scripts/configs/data/<data-config>.yaml
   ```

   A failed shared contract invalidates the comparison.
4. Load both checkpoints through the production path. Preserve checkpoint-local model config, normalization, prompt, embodiment, action tokenizer, horizon, and precision settings.
5. Run the smallest useful tier: smoke for loading, quick for iteration, decision for a release or research claim. Pair stochastic generators with the same path-independent noise namespace and seed.
6. Report aggregate metrics together with buckets and failure reasons. Include sign mismatch, trajectory length ratio, Endpoint, ADE/FDE, stop timing, collision, stuck, early-stop, late-stop, and detour when available.
7. Compare candidate against baseline and state the evidence, remaining uncertainty, and promotion decision. Keep videos, snapshots, manifests, resolved configs, and logs under the canary output.

## Tiers

| Tier | Open loop | Closed loop | Purpose |
| --- | ---: | ---: | --- |
| smoke | 5–20 fixed samples | 1–3 episodes | Load and output sanity |
| quick | 100–500 fixed samples | 10–30 episodes | Iteration comparison |
| decision | Fixed benchmark buckets | 50–100+ episodes or agreed split | Improvement claim |

A smoke result is not a model conclusion. A single SR/SPL number is not a failure analysis.

## Output contract

Use this layout for new canaries:

```text
outputs/eval/canary/<training_run>/ckptXXXXX/
├── open_loop/
└── closed_loop/
```

Keep the manifest, resolved command/config, checkpoint identity, metrics, and failure histogram with the result. Diagnostic variants use explicit sibling names such as `closed_loop_nohist`; they do not replace the comparable default.

## Verification gates

A positive claim requires a matched baseline, fixed IDs or episodes, identical inference settings, contract checks, and an ablation or diagnostic that tests the changed component. Do not promote a checkpoint because loss fell or because one random sample improved. Prefer a rollback when a gate regresses safety, stop behavior, or the failure distribution even if the mean score rises.

For the full command recipes, fixed buckets, Habitat protocol, interpretability checks, and historical evidence, read [canary_protocol.md](canary_protocol.md).
