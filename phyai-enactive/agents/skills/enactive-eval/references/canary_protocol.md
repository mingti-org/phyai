# Detailed Canary Protocol

## Core Rule

Do not conclude from training loss alone. For Enactive navigation models, every serious model/loss/data change needs:

1. fixed open-loop samples;
2. fixed Habitat closed-loop episodes when feasible;
3. same checkpoint-local model config/metadata/normalization/prompt/action tokenizer;
4. same inference settings;
5. a paired comparison against a baseline checkpoint.

Random eval samples are useful for smoke tests but not for claims.

For stochastic action generators, paired comparison also requires common
random numbers. Baseline and candidate must use the same stable action-noise
seed and namespace; checkpoint/model/output paths must never enter the default
noise identity. The default namespace is the path-independent value
`enactive`. Use an explicit namespace only to create an intentional independent
noise stream. To reproduce a historical run made before this rule, explicitly
set the old checkpoint directory basename as the namespace and record it in
the canary note.

## Existing Entrypoints

Prefer current stable CLI or scripts:

```bash
uv run python -m cli eval data <checkpoint> ...
uv run python -m cli online habitat <checkpoint> ...
uv run python -m cli online server <checkpoint> ...
```

Underlying scripts:

```text
scripts/entrypoints/eval/eval_trained_data.py
enactive/runtime/inference/server.py
scripts/entrypoints/eval/policy_server_eval.sh
benchmarks/Habitat-Navigation-Benchmark/scripts/eval/eval_main.py
```

Read these docs when command details matter:

```text
docs/training/evaluation.md
docs/training/habitat_eval.md
docs/closed_loop/simulator.md
```

Do not invent deleted paths such as `scripts/eval_trained_data.py`, `scripts/policy_server.py`, or `scripts/entrypoints/eval/eval_sim.py`.

## Canary Run Contract

- **Walk the production load path**: the canary must load the checkpoint
  exactly as production eval does (FSDP DCP -> `enactive ckpt consolidate` -> HF
  load -> policy server / eval_trained_data). Consolidation and checkpoint-metadata
  bugs must die in the canary, not at release.
- **Contract check before canary**: run
  `tools/training_eval_diagnostics/check_train_infer_contract.py <checkpoint> --data-config <data-yaml>`
  first. A canary executed with a broken train/infer contract measures the
  wrong thing and poisons the comparison history.
  The tool follows the checkpoint's declared `online_policy_contract`;
  manipulation checkpoints use their normalization sidecar and do not inherit
  navigation history, image-size or embodiment defaults. Navigation-only
  checks are marked `SKIP`, while shared contract checks must still pass.
- **Failure taxonomy over single rates**: report the failure histogram
  (stuck / early-stop / late-stop / collision / detour), not only SR/SPL.
  "SR -5%" has no action; "early-stop share doubled" points at the stop gate
  or summary path.

## Canary Tiers

Use the smallest tier that answers the question.

| Tier | Purpose | Open-loop | Closed-loop |
| --- | --- | --- | --- |
| smoke | checkpoint loads, no obvious broken output | 5-20 fixed samples | 1-3 fixed episodes |
| quick | compare candidate checkpoints during training | 100-500 fixed samples across buckets | 10-30 fixed episodes |
| decision | claim model/data/loss improvement | fixed benchmark subsets and bucket report | 50-100+ fixed episodes or agreed benchmark split |

Do not call smoke results a model conclusion.

## Output Directory Convention

All new canary outputs must be grouped by training output directory first, then
by checkpoint:

```text
outputs/eval/canary/
└── <output_dir_name>/
    └── ckptXXXXX/
        ├── open_loop/
        └── closed_loop/
```

`<output_dir_name>` is the basename of the training run directory, for example
`enactive_ovon_h16_mix_b10_discrete_frominit_fixedtraj_20260611` from
`output/enactive_ovon_h16_mix_b10_discrete_frominit_fixedtraj_20260611`.
Use the checkpoint global step from `output/<run>/checkpoint-XXXXX` as
`ckptXXXXX`. Put open-loop `eval data` outputs under `open_loop/` and Habitat /
sim closed-loop outputs under `closed_loop/`. These two directories are the
actual output directories; do not create an extra per-test subdirectory inside
them. If rerunning the same checkpoint/type, archive or remove the previous
directory first, then write the new result directly into `open_loop/` or
`closed_loop/`.
Diagnostic side runs may use explicit sibling directories such as
`closed_loop_nohist` or `closed_loop_first4`, but they must be reported as
ablations and must not replace the comparable default `closed_loop/` result.

Do not create new top-level directories like
`outputs/eval/canary/<run>_ckptXXXXX_...` or `outputs/eval/canary/ckptXXXXX`.
If an archived result already exists at top level, move it into the
`<output_dir_name>/ckptXXXXX/{open_loop,closed_loop}/` layout before reporting,
flattening away any old per-test subdirectory.
If a closed-loop result used the obsolete server-side Habitat `actions` contract
and a corrected client-side canonical h16 first-8 result exists,
do not keep the obsolete result as the comparable canary record.

Example:

```text
outputs/eval/canary/enactive_ovon_h16_mix_b10_discrete_frominit_fixedtraj_20260611/
└── ckpt22000/
    ├── open_loop/
    └── closed_loop/
```

## Fixed Open-Loop Canary

A useful open-loop canary should cover behavior buckets, not only random rows:

- clean straight generator;
- turn-rich / high `max_abs_dyaw`;
- high lateral ratio;
- near-goal / stop-like;
- long corridor or low-turn;
- known hard source/episode outliers;
- Unreal self-collected subset if the change targets Unreal;
- Habitat/OVON/VLN regularizer subset if the change targets generalization.

When a manifest exists, use it. A manifest row should identify samples by stable fields:

```text
source, dataset_path, episode_index or trajectory_id, step_index, bucket, note
```

If there is no manifest yet, use `--sample-indices` only as a temporary fixed set and state that it is not a full behavior-bucket canary.

Example command:

```bash
uv run python -m cli eval data output/<run>/checkpoint-XXXXX \
  --batch \
  --gpus 1 \
  --samples 200 \
  --seed 0 \
  --context-mix none=1.0 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/eval/canary/<output_dir_name>/ckptXXXXX/open_loop
```

For layerwise action-flow / flow-matching generators, always record the inference sampling
contract in the canary note: `--inference-steps`, `--pi-init-mode`, and
`--pi-num-samples`. The theory-consistent FM default is Gaussian initialization
because training uses `x_t = t * noise + (1 - t) * action` and inference starts
near `t=1`. Read checkpoint-local `dit_config.generator_cfg.flow_matching_padding_mode`
before interpreting padding: `padded_denoise` denoises the full padded action vector
before slicing valid dimensions, while `valid_only` masks padded dimensions before
every generator call and reports `diag/fm/loss_rel_pad=0`. However, a single Gaussian sample with few
denoise steps can expose
solver/velocity-field instability as one-sided curl, high `yaw_large`, or a
large endpoint-y bias. If this appears, run diagnostic side canaries without
replacing the comparable default result:

```bash
uv run python -m cli eval data output/<run>/checkpoint-XXXXX \
  --samples 100 \
  --seed 0 \
  --context-mix none=1.0 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --inference-steps 4 \
  --pi-init-mode zero \
  --output outputs/eval/canary/<output_dir_name>/ckptXXXXX/open_loop_zero

uv run python -m cli eval data output/<run>/checkpoint-XXXXX \
  --samples 100 \
  --seed 0 \
  --context-mix none=1.0 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --inference-steps 4 \
  --pi-init-mode gaussian \
  --pi-num-samples 8 \
  --output outputs/eval/canary/<output_dir_name>/ckptXXXXX/open_loop_gaussian_avg8
```

Interpretation: if `zero` or multi-sample Gaussian sharply improves the same
fixed samples, first suspect FM inference stability / low-step ODE sampling,
not global coordinate normalization or plotting. Do not silently change the
default canary contract; report the side run as an ablation and only promote it
after matching closed-loop canaries.

For exact paired debugging:

```bash
uv run python -m cli eval data output/<run>/checkpoint-XXXXX \
  --sample-indices 12 37 84 109 \
  --context-mix none=1.0 \
  --output outputs/eval/canary/<output_dir_name>/ckptXXXXX/open_loop
```

## Open-Loop Metrics To Read

Do not stop at average ADE/FDE. Always inspect:

- ADE / FDE / endpoint within threshold;
- length ratio: shortfall vs overshoot;
- yaw error and turn sign mismatch;
- lateral error / endpoint y;
- per-bucket metrics;
- per-source metrics;
- worst samples with plots;
- predicted vs GT trajectory shape.

Interpretation:

- endpoint good but yaw/sign bad: likely turn policy issue hidden by straight-heavy data;
- length ratio low: under-driving / short-horizon bias;
- length ratio high or stop overshoot: stop/progress issue;
- good random eval but bad turn bucket: dataset/eval is too straight;
- open-loop geometry improves while closed-loop gets worse: online state, stop gate, summary, or simulator bridge issue.

## Habitat Closed-Loop Canary

Closed-loop canary must use fixed episode IDs. Start small, then expand.

Example:

```bash
uv run python -m cli online habitat output/<run>/checkpoint-XXXXX \
  --prompt scripts/configs/prompts/cot_10img.py \
  --out outputs/eval/canary/<output_dir_name>/ckptXXXXX/closed_loop \
  --gpus 0 \
  --target 3 \
  --ids 70,76,89 \
  --habitat-python <enactive-habitat-python> \
  --snapshot-every 1
```

The Habitat client uses the Enactive checkout’s `.venv` with a compatible Habitat-Sim build. Check `import habitat_sim` in that interpreter before the canary.

Use the same IDs, prompt, summary mode, stop mode, history length, success distance, and simulator settings when comparing checkpoints.

For Habitat execution, the Enactive server returns the full horizon16 canonical
chunk plus `chunk_execute_horizon` (default 8). The Habitat client reconstructs
that prefix with `canonical_relative_v1`, converts it to native discrete actions,
and reports actually executed primitives in the next observation. DAgger
single-step uses `chunk_execute_horizon=1`. A comparable current
canary must use the client-side canonical h16 path rather than server-side `actions`.

For FAST/history feedback ablations, set
`ENACTIVE_SIM_DISABLE_PAST_ACTIONS=1`. This keeps the history trajectory in
snapshots but does not inject history action tokens into the model. Use it only
as a diagnostic side run, not as the default comparable canary contract.

When debugging closed-loop motion, always report:

- negotiated response transport and `chunk_execute_horizon` from `client.log`;
- client-resolved native primitive count and cached local action count from `client.log`;
- executed action histogram from client feedback/logs;
- `Truncated legacy discrete action response` count only when auditing an old client;
- `Physical Move` zero fraction, mean move, and max stagnation from `server.log`.

Snapshot/video directory convention: server-side per-step inference snapshots,
episode RGB frames, videos, and trajectory artifacts should be grouped under
`<episode_id>_<instruction>`, for example
`70_Go_through_living_room_through_the_door`. A bare `<instruction>` directory
means the simulator/client did not provide an episode id or the run used an
older server; call that out when comparing runs.
Default canary outputs should not include `_client_observations/` or
`infer_*_frames/`; the PNG snapshot already embeds the relevant understander frames.
Only set `HABITAT_SAVE_CLIENT_OBSERVATIONS=1` for a targeted RGB transport
debug rerun.

## Closed-Loop Metrics To Read

Read `result.json`, videos, and `enactive_server_snapshots/` together.

Core metrics:

- first read `metrics_summary.json` when present;
- `metrics_by_threshold.1m.sr/spl/os/ne`: strict 1m closed-loop metrics;
- `metrics_by_threshold.3m.sr/spl/os/ne`: wider 3m closed-loop metrics;
- the historical 8-shard report keeps uppercase metric names, but uses the
  same Habitat result owner for deduplication, terminal status, and metrics;
- `completed_total` is the metric population; `accepted_teacher_unavailable`
  episodes are reported separately, and `invalid_count > 0` means aggregate
  SPL/NE is `null` rather than a valid zero;
- `result.json.path_length`: executed physical path length per episode;
- `result.json.shortest_path_length`: shortest/geodesic path length used for offline SPL at non-native thresholds;
- `OS - SR`: progress/stop gap;
- `steps`: timeout, wandering, or early stop;
- collision / stuck / sliding if present;
- action sequence: repeated turn, all forward, early `[0]` stop;
- snapshot trajectory: predicted full trajectory vs executed discrete actions.

Failure labels to assign:

| Symptom | Likely class |
| --- | --- |
| high OS but low SR | stop/progress failure |
| low OS and high NE | localization, visual grounding, or action scale failure |
| many collisions or sliding | near-obstacle/recovery OOD |
| repeated turn loop | heading/progress memory failure |
| early `[0]` with large NE | premature stop or summary contamination |
| timeout with no stop | remaining-goal/progress state missing |
| open-loop turn good, closed-loop turn bad | simulator bridge/history/state mismatch |

## Paired Comparison

For any candidate checkpoint, compare against a baseline with the same sample IDs and episode IDs.

Minimum report:

```text
Baseline: <checkpoint>
Candidate: <checkpoint>
Open-loop: <overall delta plus per-bucket deltas>
Closed-loop: <SR/SPL/OS/NE/steps deltas>
Regressions: <episodes or buckets worse>
Likely cause: <action geometry | stop/progress | simulator bridge | data/source | VLM memory>
Decision: <continue training | run larger canary | reject | inspect snapshots | change data/loss>
```

Strong positive evidence:

- open-loop improves or stays neutral on turn/near-goal/recovery buckets;
- closed-loop SR or OS improves on the same fixed episodes;
- no new large regression in stop/progress or collision;
- snapshots show behavior improvement, not only metric noise.

Weak or misleading evidence:

- random open-loop average improves but fixed turn bucket worsens;
- SR improves on 3 easy episodes while OS/SR gap remains large;
- loss is smoother but closed-loop does not improve;
- a helper/auxiliary loss decreases but action endpoint or closed-loop gets worse.

## Interpretability Pack After Canary

When open-loop looks better but closed-loop still fails, or when the user asks
why the model goes straight, turns the wrong way, ignores stop, or loops,
run a small interpretability pack on the same checkpoint and the same fixed
open-loop/R2R data config. Keep all images under the checkpoint's analysis
folder:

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
DATA_CFG=<the fixed open-loop/R2R canary data yaml>
PROMPT=scripts/configs/prompts/cot_10img.py
INT_DIR=outputs/model_analysis/model_interpretability/${RUN_NAME}/${CKPT_TAG}
mkdir -p "$INT_DIR"
```

Required output layout:

```text
outputs/model_analysis/model_interpretability/<run-name>/ckptXXXXX/
  history_instruction_progress/
  text_image_shuffle_occlusion/
  video_vit_causality/
  eval_attention/
  closed_loop_pi_attention/
  video_vit_attention_heatmaps/
  dit_occlusion_heatmaps/
```

Do not write interpretability images inside `outputs/eval/canary/...`; keep
canary metrics/videos and model-interpretability images separate, then link
both in the report/log.

Use `--source dataset` for fixed open-loop/R2R data samples, or
`--source closed_loop` for saved Habitat closed-loop snapshots. For
source-aware perturbation tools, sample count is `--max_samples`; do not add a
second `limit`/`num_samples` argument. Older Enactive attention/heatmap tools below
still use their existing `--num_samples` CLI.

```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --source closed_loop \
  --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
  --context_mix none=1.0 \
  --closed_loop_dir outputs/eval/canary/${RUN_NAME}/${CKPT_TAG}/closed_loop \
  --steps auto --max_samples 8 \
  --occlusion_grid 2 \
  --output_dir "$INT_DIR/text_image_shuffle_occlusion"

# For fixed dataset samples instead, use:
#   --source dataset --sample_ids <fixed-r2r-sample-ids> --max_samples 8
# and omit --closed_loop_dir/--steps.

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_probe_history_instruction_progress.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/${RUN_NAME}/${CKPT_TAG}/closed_loop \
  --steps auto --max_samples 8 \
  --num_inference_steps 4 \
  --output_dir "$INT_DIR/history_instruction_progress/closed_loop"

# To test training/eval dataset samples directly:
# CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_probe_history_instruction_progress.py \
#   --checkpoint "$CKPT" --device cuda:0 \
#   --source dataset \
#   --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
#   --context_mix none=1.0 --max_samples 32 \
#   --num_inference_steps 4 \
#   --output_dir "$INT_DIR/history_instruction_progress/dataset_first32"

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_video_vit_causality.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
  --context_mix none=1.0 --num_samples 2 --num_inference_steps 4 \
  --output_dir "$INT_DIR/video_vit_causality"

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_analyze_eval_attention.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
  --context_mix none=1.0 --num_samples 2 \
  --layers 0,13,27 --denoise_steps 0,3 --num_inference_steps 4 \
  --save_plots --output_dir "$INT_DIR/eval_attention"

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_visualize_video_vit_attention.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
  --context_mix none=1.0 --num_samples 2 \
  --layers 3,11,23 --num_inference_steps 4 \
  --output_dir "$INT_DIR/video_vit_attention_heatmaps"

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_visualize_generator_attention.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/${RUN_NAME}/${CKPT_TAG}/closed_loop \
  --dataset_config "$DATA_CFG" --prompt_path "$PROMPT" \
  --context_mix none=1.0 --num_samples 2 \
  --layers 27 --denoise_step 0 --occlusion_grid 4 \
  --num_inference_steps 4 --num_dit_seeds 3 \
  --output_dir "$INT_DIR/dit_occlusion_heatmaps"

CUDA_VISIBLE_DEVICES=<gpu> uv run python -u tools/model_interpretability/enactive_action_flow_analyze_attention.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/${RUN_NAME}/${CKPT_TAG}/closed_loop \
  --steps auto --num_samples 8 \
  --layers 0,13,27 --save_plots \
  --output_dir "$INT_DIR/closed_loop_pi_attention"
```

Use `enactive_visualize_video_vit_attention.py` only for video_vit checkpoints. For
video_vit with `temporal_attention_every=4`, temporal layers are
`3,7,11,15,19,23,27`; these are not DiT/generator layer numbers.
`enactive_visualize_generator_attention.py` and `enactive_action_flow_analyze_attention.py` support
`--source closed_loop`; they must read real saved understander frames (`frame_dir:
enactive_inputs/...` or episode-level `frames/frame_*.png`) and must never use
`infer_*.png` debug canvases as model input.

How to interpret the pack:

- `video_vit_causality`: causal frame-level evidence. If occluding frames
  barely changes action, the model may not use vision.
- `eval_attention`: DiT/generator routing. If last layer is mostly self,
  the final action may be dominated by action prior even when vision enters
  early layers.
- `video_vit_attention_heatmaps`: spatial/temporal routing inside video_vit,
  useful for checking whether it attends to current, history, doors, corners,
  or mostly low-level edges.
- `dit_occlusion_heatmaps`: strongest visual causality view.
  `sample_*/gradient_saliency.png` is unsigned sensitivity: red means
  occluding that patch changes the action most, not that the model "wants to
  go there". When `--occlusion_grid > 0`, also read
  `sample_*/signed_occlusion.png`: it shows signed occlusion deltas
  `(occluded - baseline)` for endpoint x, endpoint y, final yaw, and path
  length, so it can answer which direction the patch pushes the action.
- `closed_loop_pi_attention`: Pi generator action/generation-token routing. If text
  attention is near zero, suspect instruction path/masking; if text is nonzero
  but text perturbations barely change action, suspect poor instruction-progress
  grounding. If hist_action is low, history/progress is not being used stably.
- `text_image_shuffle_occlusion`: compares Enactive baseline action trajectory
  against gray/noise images, image shuffle, text shuffle, and local pixel
  occlusion. If full-image perturbations move the trajectory but local
  occlusion is weak, the model uses global visual context but may lack
  fine-grained closed-loop correction.
- `history_instruction_progress`: causal probe for the exact questions
  "does Enactive use 10 history frames?", "does manual instruction left/right/stop
  control the 16-horizon action?", "which long-instruction clause wins?", and
  "is STOP caused by text or by short continuous trajectory?". Read
  `history_instruction_progress_probe.csv/json` and
  `samples/*/probe_summary.png`. Do not summarize it as "not completely
  ignoring input"; report the concrete endpoint, path length, bridge discrete
  actions, STOP rate, and left-vs-right consistency.

How the AI must inspect images and attribute failure:

1. Confirm artifacts exist before interpreting:

```bash
find "$INT_DIR" -maxdepth 3 -type f \( -name '*.png' -o -name '*.json' -o -name '*.csv' \) | sort | head -80
```

2. Open representative images, not only aggregate JSON:

```text
$INT_DIR/dit_occlusion_heatmaps/sample_*/gradient_saliency.png
$INT_DIR/dit_occlusion_heatmaps/sample_*/signed_occlusion.png
$INT_DIR/video_vit_attention_heatmaps/*_video_vit_attention.png
$INT_DIR/eval_attention/attn_s*_L27_d*.png
$INT_DIR/closed_loop_pi_attention/attn_layer27_sample*.png
$INT_DIR/video_vit_causality/sample*_video_vit_causality.png
$INT_DIR/text_image_shuffle_occlusion/*_shuffle_occlusion.png
$INT_DIR/history_instruction_progress/*/samples/*/probe_summary.png
```

3. Read numeric summaries next to the images:

```bash
uv run python - <<'PY'
import json, pathlib
root = pathlib.Path("$INT_DIR")
for p in sorted(root.rglob("*.json"))[:40]:
    try:
        obj = json.loads(p.read_text())
    except Exception:
        continue
    print("\n==", p.relative_to(root), "==")
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:20]:
            if isinstance(v, (int, float, str, bool)) or v is None:
                print(k, "=", v)
PY
```

When looking at `dit_occlusion_heatmaps`, answer these questions explicitly:

- Which image regions are red: doors/corners/goal object/path boundary, or
  carpet/wall texture/center floor?
- For the strongest red regions, open `signed_occlusion.png` and report the
  sign of endpoint x, endpoint y, final yaw, and path length. Do not infer
  direction from `gradient_saliency.png` alone.
- Does the predicted trajectory point toward the visually relevant region, or
  does it remain straight/oscillatory despite strong evidence?
- If the signed effect is mixed, tiny, or opposite to the ground-truth turn,
  call it unstable visual-to-action grounding rather than "the model wants the
  red region".
- Do image occlusion bars dominate action change, or do history/text bars
  dominate?
- If text bars dominate, do the important tokens correspond to the actual
  navigation clause, or only generic instruction words?

When looking at `video_vit_attention_heatmaps`, answer:

- Is attention concentrated on the current frame, evenly spread over history,
  or stuck on stale history frames?
- Are hotspots on navigational structure, or on low-level repeated texture?
- Do temporal layers behave differently from non-temporal layers? For
  video_vit `temporal_attention_every=4`, check layers `3,7,11,15,19,23,27`.

When looking at `eval_attention` or `closed_loop_pi_attention`, answer:

- In late DiT/action layers, does action self-attention dominate cross-modal
  attention? If yes, the final action can be prior-driven even when vision was
  visible upstream.
- Does cross-attention to image/text/history change between denoise steps or
  closed-loop snapshots? Stable all-self or all-history patterns are stronger
  evidence than one noisy layer.
- If text attention is nonzero but text perturbations barely change action, the
  model may see instruction tokens without binding them to current progress.
- If hist_action attention is low in closed-loop snapshots, the model is likely
  not using the 10-frame/history context to know which instruction clause it is
  currently executing.

When looking at `video_vit_causality`, answer:

- Which frame occlusion changes ADE/FDE/action most?
- Does the model rely on the current frame enough for closed-loop correction?
- Does the causal result agree with `dit_occlusion_heatmaps`? Disagreement
  means treat the conclusion as tentative.

When looking at `history_instruction_progress`, answer:

- For manual `Turn left now`, `Turn right now`, `Turn around`, and `Stop now`,
  what are the endpoint `(x,y)`, final yaw, path length, first/first-8 bridge
  actions, and STOP proxy? Avoid only reporting aggregate FDE.
- Does `Turn left now` move endpoint y/yaw/turn-balance left relative to
  `Turn right now` on most samples? Count successes and failures.
- Does `Stop now` actually bridge to `[STOP]`, or does it still output a
  moving 16-horizon trajectory? Report path-length distribution.
- Do `history_current_only`, `history_frames_gray`, `history_frames_reverse`,
  and `history_frames_shuffle` materially change the trajectory? If yes,
  history images are causal. If only `history_action_*` changes matter, the
  model may be using FAST/past-action tokens instead of visual history.
- For long instructions, compare `instruction_clause_i`,
  `first_clause_only`, `last_clause_only`, and
  `remove_stop_wait_clause`. If several clauses produce large but inconsistent
  actions, call it progress grounding failure, not text blindness.

Use this attribution table. Do not report only that "the heatmap is weird";
map evidence to an actionable model/data/eval hypothesis.

| Evidence pattern | Likely problem | Next action |
| --- | --- | --- |
| Occluding images barely changes action; late DiT is self-attention heavy | vision ignored / action prior dominates | reduce action-prior shortcut, add harder visual canary, check image token path |
| Heatmap is mostly floor/texture while instruction needs door/turn | low-level visual shortcut | add turn/junction/door supervision, increase visual grounding eval, inspect prompt/context |
| Unsigned heatmap highlights a plausible door/path, but signed map changes yaw/endpoint opposite to GT | visual cue reaches action but has wrong directional semantics | inspect turn-sign labels, local frame convention, yaw wrapping, and sign-balanced turn/recovery data |
| Signed map mainly changes path length but not endpoint side/yaw | visual cue affects speed/progress, not local steering | add near-obstacle/turn correction data and directional visual grounding canaries |
| Current frame weak, stale history strong | history shortcut | ablate FAST/history tokens, check history canonicalization, add recovery states |
| Text bars weak or generic tokens dominate | instruction grounding weak | run R2R-only text ablation, inspect prompt formatting, add instruction-conditioned hard buckets |
| Open-loop turn sign bad and heatmap sees correct side | turn-sign/action supervision weak | inspect label generation and left/right balance, add turn-sign canary and data rebalance |
| Open-loop ok but closed-loop oscillates/stalls | simulator bridge or online state mismatch | inspect executed action queue, first-N waypoint conversion, state/history feedback |
| Stop/near-goal failures with weak goal/progress evidence | stop/progress weak | add near-goal/stop canary, check STOP labels, add progress/remaining-distance supervision |

What conclusions are desired:

- A concrete behavioral label: `straight_bias`, `turn_sign_error`,
  `left_right_oscillation`, `early_stop`, `late_stop`, `collision_recovery_fail`,
  `instruction_ignored`, or `visual_grounding_weak`.
- A concrete attribution class: `data_distribution`, `label_generation`,
  `model_architecture`, `loss_design`, `optimizer_instability`,
  `simulator_bridge`, or `eval_contract`.
- One next experiment that can falsify the attribution, for example
  `disable_history`, `R2R-only open-loop turn bucket`, `first8 vs first1
  execution`, `text-only/image-masked ablation`, `turn-sign data audit`, or
  `near-goal STOP audit`.

Do not overclaim:

- A saliency image is evidence, not proof. Require agreement between at least
  two of: canary behavior, open-loop metric bucket, occlusion/causality image,
  attention routing, and dataset label audit.
- Attention mass alone does not prove causal use. Prefer occlusion/causality
  when deciding whether the model really used an image region.
- A failed 3-episode closed-loop smoke is a debugging signal, not a benchmark
  conclusion.

Report the pack together with canary results:

```text
Canary: <open_loop dir>, <closed_loop dir>
Interpretability: <INT_DIR>
Key images: <dit_occlusion gradient+signed PNGs>, <video_vit heatmap PNGs>, <attention PNGs>
Behavior diagnosis: <behavior label + attribution class + falsifying next experiment>
```

## Interaction With Training Monitor

Use `$enactive-training` first when the run is unstable. Use this protocol when asking whether a checkpoint should be trusted.

Common decisions:

- loss spike from aux objective: run open-loop canary before and after disabling/changing the aux loss;
- grad clipping improved: check whether open-loop hard buckets and closed-loop episodes actually improve;
- new data mix: compare per-source open-loop buckets and fixed Habitat episodes;
- new model memory: require open-loop geometry, summary/stop snapshot inspection, and closed-loop canary.

## Future Tooling Targets

If asked to implement tools, prefer these stable utilities:

- `tools/eval/build_open_loop_canary_manifest.py`: create fixed sample manifests with buckets;
- `tools/eval/run_open_loop_canary.py`: run `eval data` over a manifest and write bucket metrics;
- `tools/eval/build_habitat_canary_episodes.py`: maintain fixed Habitat episode sets;
- `tools/eval/compare_canary_runs.py`: compare two canary output dirs and write `report.md`.

Until those exist, use the existing CLI/scripts directly and keep the IDs fixed by hand.
