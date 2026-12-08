# Monitor Enactive training

Use this skill to establish a durable run, check the train/infer contract, read diagnostics, classify the cause, and choose the next experiment. A healthy loss curve does not prove better policy behavior; hand behavior claims to the canary workflow in [enactive-eval](../enactive-eval/SKILL.md).

## Before a run

1. Read [durable_multinode_launch.md](references/durable_multinode_launch.md) before starting, restarting, or attaching to a long-running or multi-node job.
2. Inspect the current CLI and config with `uv run python -m cli --help` and the relevant `train` help. Preserve the resolved config, output directory, checkpoint contract, and launch environment.
3. When loading or resuming an existing checkpoint, run the contract probe before training; also run it before evaluating a checkpoint:

   ```bash
   uv run python tools/training_eval_diagnostics/check_train_infer_contract.py \
     output/<run>/checkpoint-XXXX \
     --data-config scripts/configs/data/<data-config>.yaml
   ```

   For a fresh run without a checkpoint, validate the resolved CLI/config first. Run the probe and checkpoint-backed collator fingerprint when the first loadable checkpoint is available, before evaluation.
4. For a changed data or prompt path with an available checkpoint, capture a collator fingerprint before training and compare it with the last good run. Enable first-steps gradient coverage for fresh and resumed runs; treat uncovered required parameters as a blocker.

## Live monitoring

Check in this order:

1. Verify tmux/watchdog, launcher, ranks, current step, GPU memory, and output ownership.
2. Read stdout as a small dashboard. Keep full diagnostics on disk in `OUTPUT_DIR/training_diagnostics/metrics_rank0.jsonl` and `spikes/step_*`; do not enable full noisy logging for routine monitoring.
3. Parse the current restart window, using record time as well as `global_step`, then summarize loss decomposition, source mix, data shape, gradient/update metrics, and non-finite values.
4. Archive retained spike artifacts before inspecting them because the source directory is a rolling queue. Link the stable archive index.
5. Classify the evidence as orchestration, data, loss design, optimizer/hyperparameter, resume/checkpoint, code/instrumentation, or a healthy hard batch.
6. Choose one next action: continue, inspect a data sample, fix a contract, change loss design, adjust optimization, or run a matched canary.

## Required diagnostics

Use the existing tools and current options rather than inventing wrappers:

- `tools/training_eval_diagnostics/check_train_infer_contract.py` for checkpoint semantics;
- `tools/training_eval_diagnostics/dump_collator_fingerprint.py` for data and prompt drift;
- `tools/data/archive_training_spike_visualizations.py` for stable spike evidence;
- `tools/data/analyze_training_window16_distribution.py` or `enactive data window16-distribution` for turn, endpoint, horizon, and source balance.

Run `--help` when an option may have changed. Keep analysis under `outputs/training_analysis/<case>/` and preserve the run's original artifacts.

## Diagnosis gates

- A contract, mask, metadata, non-finite, or gradient-coverage failure blocks behavioral interpretation.
- A distribution shift is a data diagnosis until a matched run isolates model or optimizer effects.
- A loss or gradient spike needs its restart window, source episode, batch fingerprint, and neighboring records before it is labeled a bug.
- Auxiliary losses are useful only when their ablations improve the action policy; route that question to the canary skill.

## After a run: Post-Training PDF Report

When a formal training run completes cleanly (`training_complete.json` verified), finish with a comprehensive **总—分—总** PDF training & open-loop evaluation report under `outputs/training_analysis/<case-name>/` following [post_training_pdf_report.md](references/post_training_pdf_report.md):

1. Run `enactive ckpt validate <output_dir>` and `check_train_infer_contract.py` on the final policy.
2. Run both random-sample training-set open-loop evaluation (`enactive eval data ... --samples 64`) and continuous stitched-horizon rollout evaluation (`enactive eval data ... --sample-indices ...` across consecutive `H`-step chunks on high-motion segments).
3. Compile the PDF with a one-sentence executive conclusion upfront, full training/optimization/horizon/dim/hardware/spike/open-loop/stitched-rollout figures (each with a plain-language reading explanation), moving-vs-static joint analysis, original open-loop case plots, and honest risk boundaries + next commands.
4. Visually inspect the compiled PDF pages before handoff.

For detailed cadence, spike triage, multi-node supervision, diagnostics schemas, and historical failure patterns, read [monitoring_protocol.md](references/monitoring_protocol.md).
