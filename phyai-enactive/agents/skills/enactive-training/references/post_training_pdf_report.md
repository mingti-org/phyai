# Post-Training PDF Report Protocol

Generate a comprehensive, beginner-friendly PDF report after a formal Enactive training run finishes (`training_complete.json` present and validated), or whenever the user requests a full training summary. Keep all intermediate scripts, JSON summaries, figures, and the final PDF under `outputs/training_analysis/<case-name>/`.

## Prerequisites (Before Reporting)

1. Verify the final policy artifact and train/infer contract:

   ```bash
   USE_TF=0 .venv/bin/enactive ckpt validate <output_dir>
   USE_TF=0 .venv/bin/python tools/training_eval_diagnostics/check_train_infer_contract.py \
     <output_dir> --data-config <data_yaml>
   ```

2. Collect all raw evidence sources:
   - Training diagnostics: `<output_dir>/training_diagnostics/metrics_rank0.jsonl` and retained spike dumps `<output_dir>/training_diagnostics/spikes/step_*`.
   - Hardware telemetry: live `nvidia-smi` logs/snapshots (GPU utilization, VRAM, power draw) and Slurm accounting (`sacct -j <job_id> --format=JobID,State,Elapsed,TotalCPU,MaxRSS,AveRSS,ReqMem,AllocCPUS -P`).
   - Dataloader profiling: `data_wait` / `step_profile` JSONL from probes or the run.
   - Open-loop evaluation (random samples): run canonical `enactive eval data <output_dir> --metadata-config <data_yaml> --action-chunking sync --samples 64 --seed 42 --output outputs/eval/<eval_name>`.
   - Continuous stitched-horizon open-loop evaluation: select 1–2 high-motion continuous segments (e.g., 20 consecutive horizon-`H` chunks = `20 × H` frames per task/source) and run `enactive eval data <output_dir> --metadata-config <data_yaml> --action-chunking sync --sample-indices <t0 t0+H ...> --no-save-plots --output outputs/eval/<eval_name>_stitched`.

## Required Report Structure (总 — 分 — 总)

Organize the PDF in an executive **Overview → Deep-Dive Sections → Final Conclusion** structure. Every chart must include a **short, plain-language explanation** directly beneath or beside it (what the axes/lines mean, what healthy vs unhealthy looks like, and the takeaway for this run) so readers without deep ML background can read it effortlessly.

### 1. Opening Executive Summary (总 · Page 1)
- **One-sentence verdict banner at the top**: directly answer how well the run went (success/issues, hardware efficiency, convergence, open-loop quality, and readiness for closed-loop).
- **KPI cards**: total steps & wall time, steady-state throughput (samples/s & s/step), initial→final loss, GPU/VRAM/power/RAM utilization, NaN/spike status, and open-loop MAE/RMSE/R².
- **Configuration & data contract table**: model, init checkpoint, dataset mix, action/view contract, prompt recipe, distributed topology & precisions, batch/LR schedule, pipeline optimizations, and `ckpt validate` / contract probe results.
- **Page roadmap**.

### 2. Training Convergence & Loss Decomposition (分)
- **Charts**:
  - Window-averaged `loss` + instant `total_loss` (mark epoch boundaries).
  - Valid action dimensions vs padding dimensions (`diag/fm/loss_rel_valid` vs `diag/fm/loss_rel_pad`).
  - Per-sample distribution (`mean`, `p95`, `max`) overlaid with multi-rank DDP `rank_min..rank_max` band.
  - Flow-Matching timestep bins (`diag/fm/loss_tbin_*`), or task-equivalent objective decomposition.
- **Table & explanation**: key step milestones (early, warmup end, periodic checkpoints, epoch boundaries, final) and plain-language interpretation of whether all objectives and ranks converged evenly.

### 3. Optimization Dynamics: Grad Norm, Clip & Update Ratio (分)
- **Charts**:
  - Global `grad_norm` vs `max_grad_norm` paired with `grad_clip_scale_est` (check for clipping pressure).
  - Learning rate schedule (`cosine` / warmup).
  - Module-wise `update_ratio_sample/{global,generator,understander,...}` (verify action generator moves faster than VLM understander without VLM drift).
  - Module-wise `param_norm/*`.
- **Explanation**: whether gradients stayed finite and bounded, whether clipping froze updates, and whether modules adapted in healthy proportions.

### 4. Horizon & Per-Dimension Breakdown (分)
- **Charts**:
  - Per-horizon FM loss (`h00..h{H-1}`) comparing early/mid/final (check for short-horizon bias).
  - Per-dimension physical action FM loss across all real dimensions (named joints/axes/grippers).
- **Explanation**: which horizons and physical degrees of freedom converged fastest vs slowest, and why.

### 5. Hardware Utilization & Data Pipeline Telemetry (分)
- **Charts**:
  - GPU power draw (W vs TDP) and GPU utilization (%) over elapsed time.
  - Peak/steady GPU VRAM vs device capacity (include batch-size probe comparison if conducted).
  - Step time (`s/step`) over steps, separating steady-state compute from periodic checkpoint-save overhead.
  - Full-node resource utilization summary bar (GPU util, GPU power %, GPU VRAM %, host RAM `MaxRSS / ReqMem`, average active CPU cores `TotalCPU / elapsed / AllocCPUS`, and `data_wait` ms).
- **Table & explanation**: document any dataloader/system bottlenecks found and fixed (e.g., `shuffle_block_frames`, `dataloader_num_workers`, local `TRITON_CACHE_DIR`) and why the chosen batch size balances peak throughput with OOM safety.

### 6. Spike Attribution & Monitored-Variable Audit (分)
- **Charts**:
  - Retained MAD/threshold spike dumps (`training_diagnostics/spikes/step_*`) plotted against baseline loss and an explicit severity threshold.
  - Velocity-norm alignment (`target_velocity_norm_p95` vs `pred_velocity_norm_p95`) or equivalent batch-health curve.
- **Audit table & explanation**: summarize all monitored metric groups in `metrics_rank0.jsonl`, report exact spike count, max spike `total_loss`, accompanying `grad_norm`/`clip_scale`, and episode distribution. Explicitly distinguish benign low-baseline MAD micro-bumps from true destructive spikes or bad data.

### 7. Training-Set Open-Loop Quantitative Analysis (分)
- **Charts**:
  - Per-dimension open-loop absolute error (Mean MAE vs P95).
  - Per-horizon open-loop error growth (`h00..h{H-1}`).
  - Sample-level MAE histogram split by task/source.
  - Pred-vs-GT correlation scatter (`y = x` with `R²`).
- **Tables & moving-vs-static analysis**:
  - Overall and per-task/source MAE, Median MAE, RMSE, Final-step MAE, Max Abs Error.
  - **Mandatory moving-vs-static breakdown**: filter out near-static joints (e.g., `|Δ_GT| < 0.001`) and report relative error, length ratio, direction accuracy, and active-trajectory cosine similarity so static joints neither mask real tracking errors nor mislead readers.

### 8. Original Open-Loop Case Gallery (分)
- Embed **4 original `enactive eval data` case visualizations** (best case per major task/source, median case, and hardest/highest-error case), showing the real multi-camera observations + all predicted vs GT action curves.
- Crop any empty placeholder whitespace cleanly while preserving all camera views, titles, and curves.
- Explicitly explain auto-scaled Y-axes on static joints (e.g., `1e-5` zoom magnifying tiny quantization noise) alongside honest commentary on the hardest case.

### 9. Continuous Stitched-Horizon Open-Loop Rollout (分)
- For each major task/source (1–2 high-motion continuous segments of `K` consecutive `H`-step chunks, e.g., `20 × H16 = 320` frames):
  - Stitch the `K` independent open-loop chunk predictions end-to-end against continuous GT at real physical scale, marking every `H`-step chunk boundary with vertical dotted lines.
  - Plot all active moving joints/grippers plus a **chunk-boundary seam discontinuity** bar chart (`|pred[k,0] - pred[k-1,H-1]|` vs GT natural step `|gt[k,0] - gt[k-1,H-1]|`).
  - Report active-dim MAE, RMSE, Max Error, `R²`, and mean/max extra seam jump.
  - Explain how well the stitched trajectory tracks large physical motions and whether seam discontinuities are small enough for smooth closed-loop execution (or warrant `training-free RTC` / filtering).

### 10. Final Conclusion, Risk Boundaries & Next Steps (总 · Final Page)
- **Multi-dimensional scorecard table** (convergence, optimization health, hardware efficiency, data/spikes, open-loop fidelity, deployment contract).
- **Honest risk boundaries & limitations**: state clearly that training-set open-loop excellence does not guarantee closed-loop success (compounding error, contact dynamics, unseen initial poses), note RTC training status, task-mix imbalance, and overfitting checks.
- **Concrete next commands**: copy-pasteable `enactive online server`, `training-free RTC` eval, or closed-loop benchmark commands.

## Chart Design & PDF Rendering Rules

- **Linear vs log axes**: Choose per chart based on readability. Default to linear axes when steady-state curves, histograms, hardware telemetry, or continuous trajectories are clear; use log scale when values span multiple orders of magnitude and linear scale would hide late-stage convergence. Always state the axis scale in the label/title and explain it briefly for non-experts.
- **CJK + Latin font rendering in Matplotlib**: Set `plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]` (not `font.sans-serif` alone) when generating `PdfPages` on Linux nodes with `DroidSansFallbackFull.ttf`, ensuring crisp Latin/math symbols and zero missing CJK glyphs.
- **Visual verification gate**: Before finishing, visually inspect the generated PDF pages (e.g., via `read_file` on the `.pdf`) to confirm zero overlapping table columns, zero clipped captions or commands, zero tofu glyphs, and clean page margins.
