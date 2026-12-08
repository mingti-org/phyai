# Detailed Training Monitoring Protocol

## Pre-Flight and First-Checkpoint Checks

Enactive's most expensive historical failures were not loss explosions. They were
silent train/infer contract mismatches (norm-stats reduction, canonical
history window, embodiment_id, prompt, horizon) that no curve ever shows.
Before training, validate the resolved CLI/config. The two tools below require
an existing checkpoint with its processor and metadata: use the load/resume
checkpoint before training, or the first loadable checkpoint from a fresh run
before evaluating it. Enable first-steps gradient coverage in either case.

1. **Train/infer contract probe** (cheap, CPU-only, seconds):

```bash
uv run python tools/training_eval_diagnostics/check_train_infer_contract.py \
    output/<run>/checkpoint-XXXX \
    --data-config scripts/configs/data/<experiment>.yaml
```

It cross-asserts what online inference resolves from the checkpoint against
the training-side ground truth (registry-derived norm-stats reduce flag,
canonical-history numerical parity, horizon triple-consistency, embodiment,
prompt loadability). Resolve any FAIL before continuing training or evaluating
the checkpoint.

2. **Checkpoint-backed collator fingerprint** (CPU-only, no model weights):

```bash
uv run python tools/training_eval_diagnostics/dump_collator_fingerprint.py \
    output/<run>/checkpoint-XXXX --data-config scripts/configs/data/<experiment>.yaml \
    --num-samples 8 \
    --output outputs/training_analysis/collator_fingerprint/<run>.json \
    [--reference outputs/training_analysis/collator_fingerprint/<last_good_run>.json]
```

Fixed samples through the real dataset+collator pipeline, fingerprinting
token layout, label masks, action/state/image stats. Diff against the last
good run's fingerprint: investigate unexplained data/prompt/collator drift
before interpreting a canary. This tool also needs checkpoint assets; it does
not support a config-only fingerprint before a fresh run's first checkpoint.

3. **First-steps gradient coverage** (built into TrainingDiagnostics, default
on when diagnostics are enabled): the first
`train_diagnostics_grad_coverage_steps` (default 3) steps verify every
`requires_grad` parameter received a nonzero gradient at least once, then
print one `[diag/grad-coverage]` line and emit
`diag/grad/uncovered_params`. A nonzero count means DDP/FSDP wiring or
freeze-config silently skipped parameters (the historical adarms_* class of
bug). Treat any nonzero count as a blocker, not a warning.

## Core Rule

Do not read every metric from stdout. Enactive uses two levels:

- **stdout / wandb minimal metrics**: human-facing, few keys only.
- **full diagnostics on disk**: `OUTPUT_DIR/training_diagnostics/metrics_rank0.jsonl` and `spikes/step_*`.

Do not switch `ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE=full` unless the user explicitly wants noisy debug output.

## Monitoring Cadence

For a live run, do these checks in order:

0. For a new run or a data/prompt/config change, follow the applicable checks
   above; defer checkpoint tools until a loadable checkpoint exists.
1. Confirm the run is alive: tmux, watchdog, accelerate parent, rank processes, GPU memory, current step.
2. Read the latest stdout only as a dashboard. Do not infer root cause from one stdout line.
3. Parse `training_diagnostics/metrics_rank0.jsonl` for the current restart window, usually the last 20-100 records.
4. Summarize last/min/max/mean for losses, FM decomposition, data shape, source mix, gradient/update metrics.
5. Before analyzing spike images, archive retained `training_diagnostics/spikes/step_*` dumps into `outputs/training_analysis/training_spike_visualizations/<run-name>/` with `tools/data/archive_training_spike_visualizations.py`. Do this every time the user asks about spike samples, because the source spike directory is a rolling queue.
6. List new spike dumps since the latest restart; group them by source, dataset path, episode, and step. Link the stable archive `index.md`, not only the rolling `training_diagnostics/spikes` path.
7. Decide which root-cause class is most likely and state the evidence.
8. Give the next action: continue, inspect data, change loss design, adjust optimizer/hyperparameters, fix code, or add a targeted diagnostic.

When the metrics file contains repeated `global_step` values from multiple restarts, filter by record `time` as well as step. Do not mix old restart records with the current run.

## Offline Window-16 Distribution Check

When the user asks whether the training data is too monotonic, too straight, turn-poor, left/right biased, or whether h16/`traj_align_length_m` labels are suitable for closed-loop, run the offline window distribution tool before blaming flow matching, optimizer settings, or model capacity.

Preferred CLI:

```bash
uv run python -m cli data window16-distribution scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --output-dir outputs/data/analysis/training_window16_distribution/<case-name> \
  --samples-per-dataset 2048 \
  --workers 8
```

Equivalent low-level tool:

```bash
NO_ALBUMENTATIONS_UPDATE=1 uv run python tools/data/analyze_training_window16_distribution.py \
  --config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --output-dir outputs/data/analysis/training_window16_distribution/<case-name> \
  --samples-per-dataset 2048 \
  --workers 8
```

For a heavier audit, use `--exhaustive --stride 10` instead of random sampling. Do not run a full stride-1 exhaustive scan on a huge mixed config unless the user explicitly wants the cost.

Read these first:

```text
summary.md
08_turn_richness_bars.png
09_turn_sign_balance.png
04_cumulative_16point_quantiles.png
05_endpoint_xy_scatter.png
12_dataset_metric_heatmap.png
source_family_summary.csv
dataset_summary.csv
```

Interpretation rules:

- `path_len_m` q50/q95 should be close to `traj_align_length_m`; otherwise the label window length is not what the config claims.
- `straight_like_frac` above about 45%-50% is a forward-bias risk.
- `first3_turn_gt5_frac` below about 10% means the first executed step has weak turn supervision even if later horizon points turn.
- left/right peak turn imbalance below about 0.5 ratio is a sign-bias risk.
- a high-weight source family that is much straighter than the others can dominate closed-loop behavior.
- high `static_frac` can mean stop/near-goal data, padding, or repeated poses; inspect examples before filtering.

Caveats:

- This tool currently analyzes adapters whose registry execution is `sharded` only.
- It reads physical action labels after stats transforms and before `NormalizeTransform`; it does not decode videos.
- It can prove the label distribution is straight/turn-rich/balanced, but cannot prove image-action alignment or closed-loop success.
- If the offline distribution is healthy but closed-loop still goes straight, prioritize inference execution, history action formatting, checkpoint age, open-loop canaries, and closed-loop canaries.

## First Check: Is Training Alive?

From repo root:

```bash
tmux list-windows -t enactive_train
pgrep -af 'watchdog_train.sh|accelerate launch|train_enactive.py'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits
tmux capture-pane -t enactive_train:ovon_h16_mix_b10_discrete.0 -p -S -80
```

Healthy signs:

- watchdog and accelerate parent are alive;
- 8 rank processes exist for an 8-GPU job;
- GPU memory is nonzero and progress step increases;
- latest log is after the latest restart, not an old `KeyboardInterrupt`.

## What To Watch In Stdout

Only treat these as the live dashboard:

```text
loss
total_loss
action_loss
lm_loss
discrete_action_loss
grad_norm
learning_rate
diag/source_frac/*
diag/data/target_lateral_ratio_p95
diag/data/target_max_abs_dyaw_p95
diag/fm/loss_per_sample_p95
diag/fm/loss_per_sample_max
diag/fm/loss_rel
diag/fm/loss_rel_valid
diag/fm/loss_rel_pad
diag/fm/loss_abs
diag/fm/loss_abs_scaled
diag/fm/abs_loss_scale
diag/fm/abs_loss_effective_scale
diag/fm/abs_loss_warmup_mult
diag/fm/loss_source/*
diag/fm/loss_last_over_first
diag/context_mix/frac/*
diag/context_loss/loss_rel/*
diag/context_loss/loss_abs_scaled/*
diag/source_context_count/*
diag/und_ar_mask/blocked_token_frac
diag/data/trajectory_flags/*
diag/data/sample_identity/episode_interleave_frac
diag/data/sample_identity/max_same_episode_frac
diag/data/sample_identity/max_same_dataset_episode_frac
diag/ddp/*_rank_max
diag/discrete_action/accuracy
diag/discrete_action/balanced_accuracy
diag/discrete_action/majority_baseline_accuracy
diag/discrete_action/accuracy_minus_majority_baseline
diag/discrete_action/worst_class_recall
diag/grad_norm/trainer_global
diag/grad_clip_scale_est/trainer_global
diag/update_ratio_sample/global
diag/update_ratio_sample/generator
diag/update_ratio_sample/understander
diag/update_ratio_sample/bridge
diag/update_ratio_sample/visual_memory
diag/update_ratio_sample/discrete_generator
```

Interpretation:

- `source_frac/* = 1.0`: this log's batch is all that source; do not generalize to the whole mixture.
- `target_lateral_ratio_p95 < 0.05`: mostly straight windows.
- high `target_max_abs_dyaw_p95`: turn-rich batch.
- `loss_rel`: flow-matching main loss. Read checkpoint-local `dit_config.generator_cfg.flow_matching_padding_mode` before interpreting it: `padded_denoise` includes zero-action padding dims, while `valid_only` includes only valid action elements and averages their per-sample means.
- `loss_rel_valid`: FM loss on real action dims. Use this to judge whether the actual control dimensions are learning.
- `loss_rel_pad`: FM loss on padding dims. Under `padded_denoise` it should trend down as the model learns to denoise padding back to zero; under `valid_only` it is structurally zero.
- If `loss_rel` is low but `action_loss` is high, look at the auxiliary absolute-trajectory branch.
- `loss_abs_scaled = loss_abs * abs_loss_effective_scale`: relative-mode auxiliary absolute-trajectory contribution to action loss.
- `abs_loss_scale` is the raw adaptive scale saved in checkpoints; `abs_loss_effective_scale` includes warmup/cap and is the value that actually affects gradients.
- `fm/loss_per_sample_max` far above p95: a few hard/outlier samples.
- one source's `fm/loss_source/*` repeatedly high: source-specific difficulty or data issue.
- `loss_last_over_first > 3` often: far horizon is harder, possible short-horizon bias.
- `lm_loss` continuously rising is more concerning than occasional action-loss spikes.
- high `grad_norm` alone is not enough; check repeated spikes and grad clip/update diagnostics.
- `context_mix/frac/*`: a log point may be mostly `cot_fut`, `fut_only`, `none`, or `cot_only`; do not compare losses across modes as if they were the same task.
- `context_loss/loss_abs_scaled/<mode>` high while `loss_rel/<mode>` is normal: relative aux abs branch is mode-specific.
- `source_context_count/<source>/<mode>`: use this before blaming a source; a source may look hard only under one context mode.
- `und_ar_mask/blocked_token_frac`: confirms CoT/future labels are present but hidden from the generator.
- `ddp/*_rank_max` far above rank mean: rank0 is not representative; inspect rank-local source/context composition.
- `grad_norm/preclip_global` can be zero under DeepSpeed/ZeRO if gradients are partitioned or cleared before the parameter scan. In that case use `diag/grad_norm/trainer_global` and `diag/grad_clip_scale_est/trainer_global`.
- `update_ratio_sample/*` answers "is the model actually moving, and which module is moving?" It is parameter movement between diagnostics snapshots, not a gradient norm and not a count of changed parameters.
- `update_ratio_sample/global` near zero for a long time means training may be numerically alive but weights are barely changing. Check LR, clipping, frozen modules, optimizer groups, and skipped gradients.
- `update_ratio_sample/generator` should usually be much larger than understander/visual-memory ratios in VLA action tuning. If action loss falls but generator update ratio is near zero, suspect optimizer/freeze wiring.
- `update_ratio_sample/understander` and `update_ratio_sample/visual_memory` should usually move more slowly than generator. If they approach generator magnitude, the VLM/visual memory may be receiving too much action-side pressure.
- `discrete_action/accuracy` is not enough under class imbalance. In stdout compare it with `majority_baseline_accuracy`, `balanced_accuracy`, and `worst_class_recall`; use JSONL for per-class recall/precision and confusion keys.
- Sharded trajectory execution uses sample-level `batch_mixing` by default. If `source_frac/*` remains source-pure, verify `batch_mixing.enabled`, `active_datasets`, and `samples_per_dataset` in the data YAML.
- If `sample_identity/max_same_episode_frac` remains high on sharded execution, verify `batch_mixing.episode_interleave.enabled`, `local_batch_size`, `max_samples_per_episode_per_batch`, `buffer_size`, and `identity_fields`. With `local_batch_size=10` and `max_samples_per_episode_per_batch=1`, the target is about `0.1`.
- Use `sample_identity/max_same_dataset_episode_frac` to distinguish true same dataset+episode repetition from same source+episode across multiple generated variants.
- `sample_identity/*` treats sharded `episode_index` and map `trajectory_id` as the episode key; use it for both trajectory executions.

## Parameter Update Ratio: Is The Model Moving?

When the user asks whether the model is "really learning" or whether clipping
is making training ineffective, inspect update ratios before changing LR or
`max_grad_norm`.

Definition:

```text
update_norm = || params_now_sample - params_previous_sample ||_2
param_ref_norm = || params_previous_sample ||_2
update_ratio = update_norm / param_ref_norm
```

This is a sampled parameter-movement metric emitted by
`enactive/training/sft/diagnostics.py`. It is not the number of changed parameters, and
it is not the raw gradient norm. It measures how far a module's weights moved
between diagnostics snapshots after the optimizer and clipping actually took
effect.

Read these keys:

```text
diag/update_ratio_sample/global
diag/update_ratio_sample/generator
diag/update_ratio_sample/understander
diag/update_ratio_sample/bridge
diag/update_ratio_sample/visual_memory
diag/update_ratio_sample/discrete_generator
diag/update_norm_sample/global
```

Practical interpretation for this Enactive VLA setup:

| Pattern | Meaning | Action |
| --- | --- | --- |
| global around `1e-4` to `1e-3`, generator around `1e-3` to `1e-2` | model is moving; generator learns faster than understander | healthy |
| global and all groups below `1e-5` for many diagnostics windows | weights barely move | check LR, clipping, optimizer groups, frozen params, grad coverage |
| generator near zero while understander moves | generator may be frozen or missing optimizer gradients | inspect trainable params and optimizer groups |
| understander/visual memory close to generator ratio | representation layers may be moving too aggressively | inspect LM loss, visual grounding, understander LR/freeze policy |
| update ratio spikes while loss/grad spikes across many sources | dangerous optimizer step possible | lower LR/loss weight, increase GA, or tighten clipping |
| grad_norm high, clip_scale low, but update_ratio stable and loss recovers | clipping is protecting hard batches | watch, do not immediately change data or LR |

Always judge update ratio together with loss, `grad_norm`, and `clip_scale`:

| Loss | grad_norm | clip_scale | update_ratio | Interpretation |
| --- | --- | --- | --- | --- |
| decreasing/flat healthy | moderate | often `0.5-1.0` | stable nonzero | training is moving normally |
| high/spiky | high | low | stable nonzero | hard batches are clipped but still trainable |
| high/stuck | high | very low for long windows | near zero | clipping/optimizer may be preventing useful progress |
| low/stable | low/moderate | near `1.0` | near zero | parameters may be frozen or optimizer not updating sampled groups |
| loss improves but closed-loop does not | normal | normal | stable nonzero | optimization is healthy; bottleneck is behavior/data/model/eval, not parameter movement |

Report update ratios as module movement, for example:

```text
global update ratio: 5.4e-4
generator: 4.6e-3
understander: 5.6e-4
visual_memory: 4.7e-4
discrete_generator: 4.2e-3
Conclusion: model is moving; action/discrete heads move fastest; understander and
visual memory adapt more slowly. No evidence that clipping froze training.
```

## Loss Triage Order

Use this order when loss looks jumpy:

1. Check whether `lm_loss` is drifting upward. A rising LM branch is more serious than isolated action spikes.
2. If `action_loss` is high, split it before blaming data or FM:
   - high `diag/fm/loss_rel`: flow-matching main objective is hard or unstable;
   - low `diag/fm/loss_rel` but high `diag/fm/loss_abs_scaled`: relative auxiliary absolute-trajectory branch is responsible.
3. Interpret `diag/fm/loss_abs` together with `diag/fm/abs_loss_effective_scale`. Raw `loss_abs` can be huge while the actual training contribution, `loss_abs_scaled`, is small.
4. Treat the first 20-50 steps after resume separately. In relative-mode runs, watch `abs_loss_warmup_mult` and `abs_loss_effective_scale`; old checkpoints without saved aux-scale buffers can still show temporary `total_loss` spikes.
5. Split by `context_mix` and `source_context_count` before blaming a source; RXR+`cot_fut` is not equivalent to OVON+`none`.
6. Cluster spike dumps by source, episode, step, context mode, and trajectory flags. Repeated source/episode/mode spikes are actionable; one hard turn-rich batch is usually not enough to call the dataset bad.
7. Check `diag/ddp/*_rank_mean/max/std`, `grad_clip_scale_est`, and `update_ratio_sample/global` before deciding a spike caused a dangerous optimizer update.

For the current OVON/VLN run, the known pattern is: early resume spikes have low `loss_rel` but high `loss_abs_scaled`; once `abs_loss_scale` drops, `action_loss` returns near normal. This points to auxiliary absolute-trajectory scale adaptation, not broken flow matching.

## Attribution-First Analysis

Do not stop at "loss spikes" or "grad_norm is high". A useful monitor report must reduce the curves to one or two likely optimization targets:

- **data/source/window**: bad or unusually hard source, episode, action transform, interpolation, heading, or window geometry;
- **action objective**: FM relative loss, auxiliary absolute trajectory loss, horizon/dim weighting, timestep weighting;
- **optimizer/clipping**: LR, GA, max grad norm, update ratio, resume state, or optimizer state contamination;
- **model branch/capacity**: generator capacity, visual memory, VLM/prompt/label masks, or discrete head;
- **instrumentation/code**: stale restart window, duplicated processes, rank-local skew, missing metadata, bad spike dumps.

Always build an evidence chain:

1. Filter to the current restart window by `time` and `global_step`; do not mix older restarts.
2. Compare `total_loss` top records against normal records, not against one stdout line.
3. Decompose `total_loss` into `action`, `lm`, and `discrete_action`; then decompose action into `loss_rel` and `loss_abs_scaled`.
4. If action is high, check whether `loss_per_sample_max` is far above p95. A max much larger than p95 means one or a few hard samples; p95 and max both high means the whole batch/source is hard.
5. Join source and context: inspect `loss_source/*`, `source_frac/*`, `context_loss/*`, `context_mix/*`, and `source_context_count/*` together. A low source fraction with very high source loss is a stronger data/source signal than a high source fraction with normal loss.
6. Treat `grad_norm` and `clip_scale` as consequence/optimizer health signals unless many unrelated sources spike together. Low `clip_scale` says the update is being protected; it does not by itself identify the cause.
7. Use spike dumps to confirm whether the same source, dataset path, episode, step range, or context mode repeats. Repetition is actionable; isolated hard turns are usually training signal.

Decision rules:

- `loss_rel` high, `loss_abs_scaled` high, and one source dominates `loss_source` despite small `source_frac`: prioritize source/data inspection, spike visualization, and source-specific filtering or hard curriculum.
- `loss_rel` normal but `loss_abs_scaled` dominates action loss: prioritize auxiliary absolute-trajectory loss design, scale checkpointing/warmup/cap, robust cap/Huber, or aux-loss ablation.
- `loss_last_over_first` repeatedly high or one `loss_hXX` dominates: prioritize horizon weighting, horizon length/windowing, or far-horizon action normalization.
- one dim such as `dy`, `dz`, or `dyaw` repeatedly dominates: prioritize dim-specific normalization, coordinate convention, yaw wrapping, or data alignment.
- many sources spike together while `grad_clip_scale` stays near zero and update ratio is abnormal: prioritize optimizer/hyperparameters, not data pruning.
- `lm_loss` trends upward while action improves: prioritize VLM/understander pressure, prompt/label masks, or LR for language-side parameters.
- discrete accuracy is only meaningful if it beats majority baseline and has nonzero balanced accuracy/worst-class recall; otherwise it may be class-imbalance theater.

Report format for serious training questions:

```text
Likely bottleneck: <data/source | action objective | optimizer | model branch | instrumentation>
Evidence: <3-5 concrete metrics, source/context, and spike dump facts>
Not likely: <1-2 tempting but unsupported causes>
Next experiment: <one minimal intervention and expected metric change>
```

Example from the OVON/VLN run: if `VLN-CE-scalevln` is only 10% of the batch but `diag/fm/loss_source/VLN-CE-scalevln` accounts for nearly all `loss_per_sample_max`, while OVON source loss stays low, do not say the whole dataset is bad. The next target is ScaleVLN outlier inspection or source-specific curriculum/filtering, plus checking whether aux absolute loss amplifies the same samples.

## Diagnosis Matrix

Use this matrix before recommending changes:

| Class | Strong signals | Likely next direction |
| --- | --- | --- |
| Healthy hard batch | Isolated spike; `loss_rel`/`loss_abs_scaled` explain it; run recovers; no repeated episode; update ratio reasonable | Keep running; watch if the same source/episode repeats |
| Data issue | Same source/episode repeatedly spikes; impossible trajectory jumps; extreme target velocity/action norm; bad/missing `sample_meta`; one source is consistently worse | Inspect raw episode/image-action alignment; downweight/filter source; fix norm/action transform; add data-specific sampling |
| FM main loss issue | `diag/fm/loss_rel` high across many sources; `loss_per_sample_p95` and max both high; target/pred velocity norms mismatch; t-bin imbalance | Check action normalization, FM parameterization, timestep sampling/reweighting, generator capacity, LR |
| Relative aux loss issue | `action_loss` high while `loss_rel` low; `loss_abs_scaled` dominates; `abs_loss_scale` jumps after resume; raw `loss_abs` huge but scale adapting | Make aux scale checkpoint-resumable, add resume warmup, cap/EMA scale more conservatively, or lower/disable aux branch for ablation |
| Context-mix issue | Spike appears in one of `cot_only/cot_fut/fut_only/none`; `source_context_count` shows a source-mode cluster; und blocked-token ratios differ from expectation | Inspect context mode sampling, prompt labels, future token path, and generator visibility before changing data weights |
| Horizon/dim imbalance | `loss_last_over_first` repeatedly high; one `loss_hXX` or `loss_dim/dy/dz/dyaw` dominates | Adjust horizon length, horizon weighting, yaw/vertical representation, turn-rich/recovery data, or dim-specific normalization |
| Rank-local issue | `diag/ddp/*_rank_max` much larger than mean or std is high; rank0 metrics look healthy but global loss spikes | Enable all-rank spike dumps briefly, compare rank sample_meta/source/context, then inspect sampler balance |
| Optimizer/hparam issue | Many sources spike together; `grad_clip_scale_est` stays near 0; update ratio too high/low; LR transition correlates with spikes | Adjust LR/warmup, GA, max_grad_norm, action loss weight, trainable modules, or clipping policy |
| LM/VLM instability | `lm_loss` trends upward, not just noisy; understander update ratio high; action-side changes hurt language branch | Reduce LR/understander trainability, restore knowledge insulation, separate action/understander gradients, inspect prompt/label masks |
| Code/instrumentation bug | Non-finite values; impossible masks; stale JSONL mixed across restarts; missing fields; duplicated training processes; checkpoint mismatch | Stop and fix code/instrumentation before interpreting curves |

## Optimization Recommendation Rules

- If the run recovers within tens of steps and only early resume records spike, do not immediately change data. First inspect resume-specific state such as `abs_loss_scale`, optimizer state, and skipped data.
- If `loss_abs` is huge but `loss_abs_scaled` is small, do not call it unstable. The scaled contribution is what trains the model.
- If `loss_rel` is normal and `loss_abs_scaled` dominates, recommend loss-design/resume-scale fixes before data pruning.
- If one source is repeatedly high in `diag/fm/loss_source/*`, recommend source-level analysis before global LR changes.
- If `fm/loss_per_sample_max` is much larger than p95, inspect a few outlier samples. If p95 and max are both high, the whole batch/source is hard.
- If `target_velocity_norm_*` is extreme while `pred_velocity_norm_*` is not, suspect data/norm/windowing. If pred norm is extreme, suspect model/optimizer.
- If `grad_norm` is high but `grad_clip_scale_est` and update ratio are safe, report it as a watch item, not an immediate failure.
- If `grad_clip_scale_est` stays very small for many norm intervals, recommend reducing LR/loss weight, increasing GA, or revisiting clipping.
- If update ratio is near zero for long periods while loss does not improve, suspect LR too low, clipping too strong, frozen modules, or bad optimizer grouping.
- If `lm_loss` rises while action improves, recommend checking prompt/label masks and reducing VLM/understander update pressure.
- If context mode metrics are present, always report the dominant context mode and whether the spike is mode-specific.
- If DDP rank metrics are present, always verify rank max/std before treating rank0 JSONL as the whole run.

## Full Metrics On Disk

Default output:

```bash
METRICS=output/<run-name>/training_diagnostics/metrics_rank0.jsonl
tail -n 1 "$METRICS" | jq .
```

Every JSONL record contains:

- `global_step`, `rank`, `time`
- `losses`: full loss scalars
- `metrics`: full diagnostics, including per-horizon, per-dim, t-bin, source counts, velocity norms, data stats, grad/param/update norms

List all available metric keys:

```bash
tail -n 1 "$METRICS" | jq -r '.metrics | keys[]'
```

Inspect common deep-dive fields:

```bash
tail -n 1 "$METRICS" | jq '.metrics | {
  source_frac: with_entries(select(.key | startswith("diag/source_frac/"))),
  source_loss: with_entries(select(.key | startswith("diag/fm/loss_source/"))),
  lateral_p95: ."diag/data/target_lateral_ratio_p95",
  dyaw_p95: ."diag/data/target_max_abs_dyaw_p95",
  fm_p95: ."diag/fm/loss_per_sample_p95",
  fm_max: ."diag/fm/loss_per_sample_max",
  h00: ."diag/fm/loss_h00",
  h15: ."diag/fm/loss_h15",
  last_over_first: ."diag/fm/loss_last_over_first",
  dx: ."diag/fm/loss_dim/dx",
  dy: ."diag/fm/loss_dim/dy",
  dz: ."diag/fm/loss_dim/dz",
  dyaw: ."diag/fm/loss_dim/dyaw",
  loss_rel: ."diag/fm/loss_rel",
  loss_abs: ."diag/fm/loss_abs",
  loss_abs_scaled: ."diag/fm/loss_abs_scaled",
  abs_loss_scale: ."diag/fm/abs_loss_scale",
  abs_loss_effective_scale: ."diag/fm/abs_loss_effective_scale",
  abs_loss_warmup_mult: ."diag/fm/abs_loss_warmup_mult",
  abs_loss_valid_ratio: ."diag/fm/abs_loss_valid_ratio",
  abs_loss_t_ge_min_ratio: ."diag/fm/abs_loss_t_ge_min_ratio",
  generator_total: ."diag/fm/loss_generator_total",
  target_velocity_p95: ."diag/fm/target_velocity_norm_p95",
  pred_velocity_p95: ."diag/fm/pred_velocity_norm_p95",
  grad_clip_scale: ."diag/grad_clip_scale_est",
  update_ratio: ."diag/update_ratio_sample/global"
}'
```

## Spike Dumps

When total loss exceeds the configured threshold or rolling MAD detector, rank0 writes:

```text
OUTPUT_DIR/training_diagnostics/spikes/step_XXXXXXXX_rank_0_YYYYmmdd_HHMMSS/
```

Inspect latest spike:

```bash
latest=$(ls -td output/<run-name>/training_diagnostics/spikes/step_* | head -1)
LATEST_SPIKE="$latest" .venv/bin/python - <<'PY'
import json, os
from pathlib import Path
latest = Path(os.environ["LATEST_SPIKE"])
for name in ["metrics.json", "sample_meta.json", "batch_summary.json"]:
    path = latest / name
    print(f"\n## {path}")
    print(json.dumps(json.loads(path.read_text(errors="ignore")), ensure_ascii=False, indent=2)[:8000])
PY
```

Open `top_trajectories.png` only if visual inspection is needed.

Alert if:

- same source repeatedly spikes;
- same episode/step appears repeatedly in `sample_meta.json`;
- trajectory has impossible jumps or bizarre yaw;
- `target_velocity_norm_*` is extreme;
- `grad_clip_scale_est` stays near 0 for many norm intervals;
- `update_ratio_sample/global` is unusually large or collapses to nearly 0 for long periods.

## Stable Spike Image Archive

Do not leave important spike visualizations only under `training_diagnostics/spikes/step_*`. That directory is a rolling queue controlled by `train_diagnostics_max_spike_dumps`; new dumps evict old ones. When monitoring a live run or when the user asks to inspect spike samples, archive the retained dumps into one stable analysis directory before interpreting or reporting the spike images. If this archive step was not run or refreshed, say so explicitly and run it; do not claim the spike images are organized.

```bash
uv run python tools/data/archive_training_spike_visualizations.py \
  --training-output-dir output/<run-name> \
  --archive-dir outputs/training_analysis/training_spike_visualizations/<run-name> \
  --model-config output/<run-name>/config.json \
  --latest 50 \
  --top-k 10 \
  --force
```

Archive output:

```text
outputs/training_analysis/training_spike_visualizations/<run-name>/index.md
outputs/training_analysis/training_spike_visualizations/<run-name>/manifest.json
outputs/training_analysis/training_spike_visualizations/<run-name>/spikes/step_*/sample_*.png
```

By default this archive is for reasoned spike samples only. Each saved PNG must have an explicit loss-side `spike_reason` and `why=...` explanation in the second title line, plus a reason gen in the filename, such as `AUX_ABS_SPIKE`, `AUX_ABS_DOMINANT`, or `FM_REL_HIGH`. Geometry tags such as `HIGH_LATERAL` or `TURN_GT_30DEG` are useful context, but they are not sufficient by themselves to put a sample in the stable spike archive. `--top-k 10` means "inspect up to 10 local-batch candidates, then keep only reasoned spike samples"; it does not mean the archive should contain 10 images per dump. If a candidate has no loss-side spike reason, it must not remain under `training_spike_visualizations/<run-name>/spikes/`.

Use the archive `index.md` as the user's browsing entry point. It links every retained spike, sample PNG, total loss, FM rel/aux-abs fields, clip scale when available, and source-loss summary. Use `--force` to regenerate existing spike directories. If old archive directories mixed normal comparison images into the spike archive, rerun with `--reset-archive --force`. Use `--watch --interval-seconds 300` only as a monitor-side process, not inside the training process.

Normal or randomly chosen comparison samples are useful, but they belong in a separate `outputs/training_analysis/<case-name>/normal_comparisons/` style directory, or require an explicit `--no-require-sample-reason` run outside the stable spike archive. Do not mix comparison galleries with `training_spike_visualizations/<run-name>/spikes/`.

For important one-off findings, copy or reconstruct the exact sample into a named `outputs/training_analysis/<case-name>/` directory as well, because even the source `spikes/step_*` dump can disappear before a later follow-up.

## Hard Batch Data Traceback

When the user asks which data caused a spike, or when `grad_clip_scale_est/trainer_global` is very small and the batch feels hard, trace the batch back to concrete samples before blaming data or changing hyperparameters.

Important limitation:

- `metrics_rank0.jsonl` is mostly batch/rank aggregation. It can identify the hard step, source mix, context mix, and whether `loss_rel` or `loss_abs_scaled` caused the issue.
- Per-sample identity comes from spike dumps: `spikes/step_*/sample_meta.json` plus `batch_summary.json`.
- If a low-clip hard batch did not produce a spike dump, you usually cannot recover exact samples from JSONL alone. Say that clearly, then lower/enable spike dumping or wait for the next spike/hard batch dump instead of pretending to know the sample.
- `train_diagnostics_max_spike_dumps` is a retention cap. Once the cap is reached, new dumps evict the oldest `spikes/step_*` directory, so long live runs should inspect the current retained window rather than assuming dumping stopped.

Use this command to map the latest spike to sample identities and per-sample losses:

```bash
latest=$(ls -td output/<run-name>/training_diagnostics/spikes/step_* | head -1)
LATEST_SPIKE="$latest" .venv/bin/python - <<'PY'
import json, os
from pathlib import Path

sp = Path(os.environ["LATEST_SPIKE"])
meta = json.loads((sp / "sample_meta.json").read_text(errors="ignore"))
batch = json.loads((sp / "batch_summary.json").read_text(errors="ignore"))
metrics = json.loads((sp / "metrics.json").read_text(errors="ignore"))

losses = metrics.get("losses", {})
print("SPIKE", sp.name)
print("total_loss", losses.get("total_loss"), "action_loss", losses.get("action_loss"),
      "lm_loss", losses.get("lm_loss"), "discrete_action_loss", losses.get("discrete_action_loss"))
print("batch loss_rel", batch.get("loss_rel"), "loss_abs", batch.get("loss_abs"),
      "loss_abs_scaled", batch.get("loss_abs_scaled"),
      "abs_effective_scale", batch.get("abs_loss_effective_scale"),
      "warmup", batch.get("abs_loss_warmup_mult"))

rel = batch.get("fm_loss_per_sample") or []
abs_raw = batch.get("fm_loss_abs_per_sample") or []
abs_scaled = batch.get("fm_loss_abs_scaled_per_sample") or []
ctx = batch.get("context_sub_mode") or []
has_cot = batch.get("context_has_cot") or []
has_future = batch.get("context_has_future_tokens") or []
future_tokens = batch.get("context_future_token_count") or []
lm_label = batch.get("context_lm_label_enabled") or []

rows = []
for i, m in enumerate(meta):
    rows.append({
        "i": i,
        "source": m.get("source"),
        "dataset_path": m.get("dataset_path"),
        "episode_index": m.get("episode_index"),
        "trajectory_id": m.get("trajectory_id"),
        "step_index": m.get("step_index"),
        "frame_idx": m.get("frame_idx"),
        "episode_key": m.get("batch_mixing_episode_key"),
        "ctx": ctx[i] if i < len(ctx) else None,
        "has_cot": has_cot[i] if i < len(has_cot) else None,
        "has_future": has_future[i] if i < len(has_future) else None,
        "future_tokens": future_tokens[i] if i < len(future_tokens) else None,
        "lm_label": lm_label[i] if i < len(lm_label) else None,
        "loss_rel": float(rel[i]) if i < len(rel) else None,
        "loss_abs": float(abs_raw[i]) if i < len(abs_raw) else None,
        "loss_abs_scaled": float(abs_scaled[i]) if i < len(abs_scaled) else None,
    })

def value(row, key):
    val = row.get(key)
    return val if isinstance(val, (int, float)) else float("-inf")

for title, key in [("SORT_BY_abs_scaled", "loss_abs_scaled"), ("SORT_BY_rel", "loss_rel")]:
    print("\n" + title)
    for r in sorted(rows, key=lambda row: value(row, key), reverse=True):
        print(
            f"#{r['i']} rel={r['loss_rel']} abs={r['loss_abs']} abs_scaled={r['loss_abs_scaled']} "
            f"src={r['source']} path={r['dataset_path']} ep={r['episode_index']} "
            f"traj={r['trajectory_id']} step={r['step_index']} frame={r['frame_idx']} "
            f"ctx={r['ctx']} fut={r['future_tokens']} cot={r['has_cot']} lm_label={r['lm_label']}"
        )
PY
```

When the user asks to see the concrete data, or when the same hard source/sample repeats, also render sample input/output plots:

```bash
.venv/bin/python tools/data/visualize_training_spike_samples.py \
  --spike-dir "$latest" \
  --data-config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --model-config output/<run-name>/config.json \
  --top-k 6 \
  --sort-by both
```

To inspect the hardest existing low-clip dump instead of the latest dump:

```bash
.venv/bin/python tools/data/visualize_training_spike_samples.py \
  --training-output-dir output/<run-name> \
  --select-by grad_clip \
  --data-config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --model-config output/<run-name>/config.json \
  --top-k 6 \
  --num-dumps 5 \
  --sort-by both
```

`--top-k` is samples per dump; `--num-dumps` is how many dump directories to render. This only works when the dump's `metrics.json` contains `diag/grad_clip_scale_est` or `diag/grad_clip_scale_est/trainer_global`. For future runs, enable low-clip hard-batch dumps with `train_diagnostics_clip_dump_threshold`, for example `0.1`, and use a small enough `train_diagnostics_norm_interval` if dense capture is needed.

The script writes `<spike-dir>/sample_visualizations/index.md`, `summary.json`, and one PNG per selected sample. Each PNG shows:

- System-2 input frames reconstructed from the raw episode and data config;
- current camera views when present, including `video.front/left/right/rear`;
- raw local physical target trajectory reconstructed from `observation.state`;
- dumped `action_xyzyaw` trajectory from the spike dump when available;
- raw and dumped action channel curves.

Use these plots to decide whether the sample is visually/kinematically plausible before calling it bad data. Important caveats:

- exact sample identity requires a spike dump; JSONL-only hard steps do not contain enough per-sample identity;
- `top_trajectories.json` only stores dumped `action_xyzyaw` for selected top FM samples, so some abs-loss samples may only show the raw physical trajectory;
- the script recomputes System-2 frame indices from the data config because spike dumps do not store every decoded frame.

If the user asks whether a hard batch is a data problem, report:

- the spike directory name and global step;
- top 3 samples by `loss_abs_scaled` and top 3 by `loss_rel`;
- `source`, `dataset_path`, `episode_index` or `trajectory_id`, `step_index`/`frame_idx`, and context fields for each top sample;
- the visualization report path if plots were generated;
- whether the same `source + episode + step` repeats across spike dumps;
- whether the spike is mostly `loss_rel` (FM/data/action-normalization issue) or mostly `loss_abs_scaled` (relative auxiliary absolute-trajectory issue);
- whether there is evidence of bad data, or only a healthy hard batch.

Interpretation rules:

- High `loss_rel` with high per-sample FM p95/max means the main flow-matching objective finds that sample hard. Inspect action normalization, trajectory jumps, yaw, and source-specific data.
- Low `loss_rel` but very high `loss_abs_scaled` means the auxiliary absolute-trajectory branch caused the spike. Do not call the dataset bad until raw trajectory alignment is inspected.
- Repeated same `source + episode_index/trajectory_id + step_index/frame_idx` across spike dumps is actionable data evidence.
- Mixed sources with no repeated episode and recovery within tens of steps is usually a healthy hard batch, even if it clipped strongly.
- For sharded execution, identity is usually `source`, `dataset_path`, `episode_index`, `step_index`, and `batch_mixing_episode_key`.
- For map execution, identity is usually `source` or dataset path plus `trajectory_id`, `frame_idx`/`step_index`, and any raw episode path if present.

## Periodic Interpretability Pack (Loss Can Lie)

Open-loop loss can improve while the model learns shortcuts that kill the
closed loop. When closely monitoring a run, do a small interpretability pack
every useful checkpoint or after a suspicious behavior change. Use the same
fixed data config/prompt/context as the open-loop canary, and put every image
under one checkpoint-local directory:

For external VLA comparisons, use `tools/model_interpretability/README.md` as
the source of truth. OneVLA has token-attention and DiT action/future
self-attention probes. InternVLA-N1 does not share that architecture, so use
its perturbation, semantic-proxy occlusion, pixel-goal/NavDP bridge, and
visual-to-action transfer scripts instead of forcing OneVLA-style token
attention on it.

```bash
CKPT=output/<run-name>/checkpoint-XXXXX
RUN_NAME=$(basename "$(dirname "$CKPT")")
CKPT_TAG=$(basename "$CKPT" | sed 's/checkpoint-/ckpt/')
DATA_CFG=<fixed-open-loop-or-r2r-smoke-data-yaml>
PROMPT=scripts/configs/prompts/cot_10img.py
INT_DIR=outputs/model_analysis/model_interpretability/${RUN_NAME}/${CKPT_TAG}
mkdir -p "$INT_DIR"
```

Do not let these tools write to their default top-level output directories.
Always pass `--output_dir "$INT_DIR/<subdir>"`, so all images for the checkpoint
are collected together:

```text
outputs/model_analysis/model_interpretability/<run-name>/ckptXXXXX/
  text_image_shuffle_occlusion/
  video_vit_causality/
  eval_attention/
  video_vit_attention_heatmaps/
  dit_occlusion_heatmaps/
```

Run the pack from cheapest to most expensive:

1. **text/image shuffle + pixel occlusion** — does the action depend more on
   images, text, or neither? Also run offline perturbation on saved closed-loop
   failure snapshots when available.

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py \
  --checkpoint "$CKPT" \
  --device cuda:0 \
  --source closed_loop \
  --dataset_config "$DATA_CFG" \
  --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --closed_loop_dir outputs/eval/canary/${RUN_NAME}/${CKPT_TAG}/closed_loop \
  --steps auto \
  --max_samples 8 \
  --occlusion_grid 2 \
  --output_dir "$INT_DIR/text_image_shuffle_occlusion"
```

For the same perturbation on fixed dataset samples, use `--source dataset
--sample_ids <fixed-r2r-sample-ids> --max_samples 8` and omit
`--closed_loop_dir/--steps`. This source-aware tool uses `--max_samples`;
older Enactive attention/heatmap tools below still use their existing
`--num_samples` CLI.

Read `report.txt`, `text_image_shuffle_occlusion_summary.json`, and
`*_shuffle_occlusion.png`. If full-image perturbations are large but local
occlusion is small, the model sees global visual context but may not use
fine-grained local evidence for closed-loop correction.

2. **video_vit frame causality** — does changing frames alter the action?

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_video_vit_causality.py \
  --checkpoint "$CKPT" \
  --device cuda:0 \
  --dataset_config "$DATA_CFG" \
  --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --num_samples 2 \
  --num_inference_steps 4 \
  --output_dir "$INT_DIR/video_vit_causality"
```

Read `video_vit_causality_summary.json` and `sample*_video_vit_causality.png`.
Frame occlusion/only-frame probes are causal. Gradient mass says which raw
frames the action loss is locally sensitive to.

3. **DiT/generator attention** — does the generation stream read understanding
image/text/history or mostly self-attend?

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_eval_attention.py \
  --checkpoint "$CKPT" \
  --device cuda:0 \
  --dataset_config "$DATA_CFG" \
  --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --num_samples 2 \
  --layers 0,13,27 \
  --denoise_steps 0,3 \
  --num_inference_steps 4 \
  --save_plots \
  --output_dir "$INT_DIR/eval_attention"
```

Read `eval_attention_analysis.json` and `attn_s*_L*_d*.png`. If the last layer
is mostly self-attention, the action prior may dominate visual/text grounding
in closed loop.

4. **video_vit spatial attention heatmaps** — where does video_vit route
current-frame query patches over the video memory? Use only for
`visual_memory.type=video_vit`.

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_visualize_video_vit_attention.py \
  --checkpoint "$CKPT" \
  --device cuda:0 \
  --dataset_config "$DATA_CFG" \
  --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --num_samples 2 \
  --layers 3,11,23 \
  --num_inference_steps 4 \
  --output_dir "$INT_DIR/video_vit_attention_heatmaps"
```

For the current video_vit config, temporal layers satisfy
`(layer_idx + 1) % temporal_attention_every == 0`; with `every=4`, use
`3,7,11,15,19,23,27`. Do not confuse these with DiT/generator layers
`0,13,27`.

5. **DiT/action pixel-occlusion heatmaps** — which image regions causally
change the final action? This pixel-occlusion view is the
most expensive probe.

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_visualize_generator_attention.py \
  --checkpoint "$CKPT" \
  --device cuda:0 \
  --dataset_config "$DATA_CFG" \
  --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --num_samples 2 \
  --layers 27 \
  --denoise_step 0 \
  --occlusion_grid 4 \
  --num_inference_steps 4 \
  --num_dit_seeds 3 \
  --output_dir "$INT_DIR/dit_occlusion_heatmaps"
```

Read `sample_*/gradient_saliency.png`. Red regions are image patches whose
occlusion changes the action most. Use `--occlusion_grid 4` for routine
smoke; use grid 8 only for a few selected hard samples because it reruns the
full ViT/VLM/DiT pipeline many times.

Interpretation rules:

- Attention heatmaps are routing evidence, not causal proof.
- Occlusion and frame-causality deltas are stronger evidence for whether a
  visual region or frame affects action.
- If image saliency is nonzero but the last DiT/action layer is mostly
  self-attention, the model sees vision but the final action may still be
  dominated by action prior/history/text.
- If visual deltas trend toward zero across checkpoints, suspect shortcut
  learning or history extrapolation even if train loss improves.
- If current-frame occlusion dominates and history-frame impact is tiny,
  expect weak recovery/progress memory in closed loop.
- Read probe trends against the last known-good checkpoint, not one isolated
  sample.

How the AI must inspect the outputs:

1. **Verify artifacts first**. List PNGs and JSON summaries under `INT_DIR`;
   confirm the key images are non-empty before interpreting.

```bash
find "$INT_DIR" -maxdepth 3 -type f \( -name '*.png' -o -name '*.json' \) | sort
```

2. **Open representative images**, not just JSON. At minimum inspect:
   - `dit_occlusion_heatmaps/sample_*/gradient_saliency.png`;
   - `video_vit_attention_heatmaps/*_video_vit_attention.png`;
   - `eval_attention/attn_s*_L27_d*.png`;
   - `video_vit_causality/sample*_video_vit_causality.png`.
   - `text_image_shuffle_occlusion/*_shuffle_occlusion.png`;

3. **Read the numeric summaries**. Use JSON to avoid over-reading colors:

```bash
uv run python - "$INT_DIR" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
for p in sorted(root.glob("**/*summary.json")) + sorted(root.glob("**/eval_attention_analysis.json")):
    print("\\n##", p)
    data = json.loads(p.read_text(errors="ignore"))
    print(str(data)[:4000])
PY
```

4. **For DiT/action occlusion images**, inspect:
   - top row: which frames have red/high regions;
   - whether red regions are on navigation-relevant objects/geometry
     (doorway, corridor opening, obstacle, goal object) or only borders,
     floor texture, wall corners, or image artifacts;
   - bottom trajectory: predicted vs GT shape, turn sign, progress length;
   - bar chart: image vs `hist_action` vs text saliency share;
   - prompt text saliency: whether important instruction words such as
     left/right/door/stop/object are highlighted.

5. **For video_vit attention heatmaps**, inspect:
   - frame mass: current/near-current only vs real history use;
   - spatial hotspots: semantic navigation cues vs low-level edges/corners;
   - layer trend: early/mid/late video_vit layers becoming more or less
     history-aware.

6. **For generator attention heatmaps**, inspect:
   - last-layer self-attention percentage;
   - cross attention split among image/text/history;
   - whether history attention collapses to near zero;
   - whether text dominates while image saliency is weak.

7. **For frame causality**, inspect:
   - whether occluding/keeping one frame changes ADE/FDE meaningfully;
   - whether the most causal frame is the current frame or a history frame;
   - whether causal impact aligns with the frames highlighted by
     `dit_occlusion_heatmaps`.

Use this attribution table when reporting:

| Evidence pattern | Likely model problem | Next action |
| --- | --- | --- |
| Occlusion deltas near zero; image saliency tiny; attention image share tiny | Vision is ignored or not reaching action | Check visual-memory wiring, train/infer prompt image layout, image tokens, VLM freeze/trainability |
| Occlusion deltas nonzero, but red regions are mostly borders/floor/wall texture | Low-level visual shortcut, weak semantic grounding | Add turn/door/goal-object canary buckets; improve data diversity and semantic grounding |
| Current-frame occlusion dominates; history-frame impact tiny | Weak temporal/progress/recovery memory | Add recovery/overshoot data; inspect history action tokens; consider stronger progress memory |
| Image causality nonzero, but layer27 self-attention is very high | Action prior dominates final denoising | Consider late und/visual re-injection, generator loss/architecture changes, stronger turn-sign/progress supervision |
| Text saliency dominates and left/right/stop words are not salient | Instruction grounding issue | Inspect prompt/template, R2R instruction buckets, text-label pressure, summary/CoT visibility |
| History saliency dominates; no-history ablation changes output more than images | History extrapolation shortcut | Add drift/recovery data, history dropout/augmentation, closed-loop off-trajectory states |
| Open-loop trajectory close but closed-loop loops/oscillates | Simulator bridge or online state/progress issue | Inspect closed-loop snapshots, discrete conversion, first-N execution, state/history formatting |
| Turn sign mismatch high despite visual saliency | Action representation/turn-sign supervision issue | Bucket first-step/first3 turn labels, add sign-balanced turn data, inspect yaw normalization/wrapping |
| Stop/near-goal failure with good path geometry | Stop/progress objective or data issue | Add near-goal/stop canary and training data; inspect stop class/threshold and progress state |

Do not overclaim:

- A bright attention hotspot does not prove causal reliance; require occlusion
  or frame-causality deltas.
- A blue occlusion map on one straight sample does not prove the model ignores
  vision; compare turn-rich/near-goal/recovery samples.
- If the image saliency is nonzero, do not say "the model does not see images";
  say whether vision is too weak, too current-frame-only, low-level, or
  overridden by action prior/text/history.
- If all inspected samples are from the same source/instruction, call it a
  smoke finding and request a larger fixed bucket pack before changing the
  model.

After running a pack, report the `INT_DIR`, list the key PNGs, and summarize:

```text
visual dependence: <frame/region deltas>
generator attention: <last-layer self vs image/text/history>
failure hypothesis: <vision ignored | action prior dominates | history overused | prompt/text dominates>
next check: <larger canary bucket | data bucket | model/loss change>
```

## Intervention Discipline

- **Reference envelope, not absolute thresholds**: alert when a curve leaves
  the band of the last known-good run (same data mix), not when it crosses a
  fixed number. Absolute thresholds produce noise whenever the data mix
  changes.
- **No unattributed spikes**: every spike dump gets classified
  (data / numerics / optimizer / healthy-hard-batch) before long training
  continues. Unexplained spikes recur.
- **Resume continuity**: after every watchdog restart, check the first ~10
  post-resume steps sit inside the pre-crash loss band. Restarts are where
  silent state loss happens (optimizer state, sampler position, norm-stat
  cache).
- **One change per run**: a run whose config, data fingerprint, and git sha
  are not recorded next to its output dir cannot be attributed; record them
  before launch and refuse cross-run conclusions without them.

## Reporting Style

Report in this order:

1. **Run status**: tmux, watchdog, checkpoint, wandb run, current step.
2. **Live health**: loss/action/lm/grad trend, not a single point.
3. **Data explanation**: source, turn-richness, straightness, per-sample p95/max.
4. **Spike/root-cause path**: spike directory and sample metadata if relevant.
5. **Recommendation**: keep running, inspect source, reduce noise, or change config.

Avoid saying "loss is high" without saying which source/batch shape caused it.
