# Enactive Workflows

## SFT and RLT Stage 1

1. Resolve and inspect configs:

```bash
uv run python -m cli config inspect --model default --data default --runtime default
```

2. Preview command:

```bash
uv run python -m cli train --runtime default --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
```

3. Start training:

```bash
uv run python -m cli train --runtime default --init "$INIT_CHECKPOINT" --gpu-profile safe --print-cmd
```

Use `scripts/entrypoints/train/watchdog_train.sh` only when the user explicitly wants auto-resume. Do not silently start watchdog for short tests.

Stage 1 uses feature-only `pi05-rlt` (or `pi05-rlt-eager`) with `model.rlt`, matching demonstration Data and an SFT Runtime for action and reconstruction. Stage 1 presets omit `model.rlt_head`. Use `--init` for a compatible initial policy or `--resume` for training state. The example reads recorded ARX H50 `chunk_anchor` targets from `ENACTIVE_ARX_DATASET`; it does not connect to an ARX. The two-process Accelerate topology is optional. A Runtime YAML can also be passed with `--config`.

```bash
data=scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml
enactive train pi05-rlt "$data" --runtime scripts/configs/runtime/vla__representation_action.yaml \
  --init "$INIT_CHECKPOINT" --accelerate ddp-g2
```

## RLT Stage 2

For offline Actor-Critic, set `STAGE1` to the trained feature checkpoint and `ANNOTATIONS` to the reviewed intervals. Prepare with matching Data (action axes, units, frame and reference horizon); the checkpoint selects the extractor, so do not pass `--model`. For fit, pass the matching complete Stage 2 Model (`pi05-rlt-actor-critic` or `pi05-rlt-actor-critic-eager`) declaring `model.rlt_head`. Fit admits the frozen backbone and `model.rlt` against the Stage 1 checkpoint, then trains only `rlt_head`. `--init` does not initialize head weights. No online job, executor, gateway or simulator is needed. [Model, Runtime and compatibility](../../../../docs/training/rlt.md#offline-stage2-actor-critic)

```bash
DATA=scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml
CACHE=outputs/rlt/offline-actor-critic/features
RUN=outputs/rlt/offline-actor-critic/fit
enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic
enactive train prepare --runtime rlt-offline-actor-critic --init "$STAGE1" --data "$DATA" --annotations "$ANNOTATIONS" --output "$CACHE"
enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$STAGE1" --features "$CACHE" --output "$RUN"
```

The Actor fits demonstrated actions by behavior cloning; the preset's two Q heads regress to Monte Carlo return labels with MSE. The v2 manifest records the full Stage 2 `model`, `trainable_component: rlt_head`, `input_contract` and `training_data_identity`. Only the head weights (Actor and full Critic including Q projections) are saved under `$RUN/model`. Reload it as a component or pass it to online episode `training.component_init_dir`; it is not a serving policy or a held-out `training.actor_init_dir`. Version 1 artifacts retain standalone loading only.

Online episode RLT uses the same complete Stage 2 Model (`model.config: pi05-rlt-actor-critic`) with `algorithm.name: rlt_ac`, `env.backend: arx` and `ENACTIVE_RLT_FEATURE_CHECKPOINT`. To warm-start Actor and Critic from the offline fit, copy `scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml`, set `training.component_init_dir` to `$(realpath "$RUN/model")` (mutually exclusive with `training.actor_init_dir`) and choose a new `training.output_dir`. Online optimizer, replay and counters start fresh; exact snapshot resume (`training.resume_dir`) inherits the originating `component_initialization` digest and gives snapshot weights precedence. Live ARX motion still requires a held-out `training.actor_init_dir` or explicit `training.vla_warmup`. Native batched ManiSkill does not support `training.component_init_dir`. For another supported backend, verify its action conversion, coordinate frame, site calibration and required capabilities. PPO and GRPO use the same commands with their own navigation jobs. [Offline-to-online handoff](../../../../docs/training/rlt.md#episode-component-initialization)

```bash
export ENACTIVE_RLT_FEATURE_CHECKPOINT="$(realpath "$STAGE1")"
job="$RUN/arx-mock-online.yaml"
cp scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml "$job"
# Edit $job: set training.component_init_dir to $(realpath "$RUN/model") and a new training.output_dir.
enactive train validate "$job"
enactive train plan "$job"
enactive train --config "$job"
```

For the legacy actor-only workflow, use an observe-mode job to generate reference features and a separate imitation job to fit the actor. Evaluate the component reported by the fit on the held-out episodes. [Job schema and examples](../../../../docs/training/rlt.md#offline-actor-initialization)

```bash
enactive train prepare --config "$OBSERVE_JOB" --data "$DATA" --output "$CACHE"
enactive train --config "$ACTOR_JOB"
enactive train evaluate-actor "$COMPONENT" --features "$CACHE" --output outputs/rlt/holdout.json
```

## Eval Trained Data

```bash
uv run python -m cli eval data output/<run>/checkpoint-XXXX \
  --batch \
  --gpus 8 \
  --samples 200 \
  --batch-size 4 \
  --workers 8 \
  --context-mix none=1.0 \
  --output outputs/eval/<name>
```

Use matched sample ids for paired comparisons.

## Habitat / Policy Server

Prefer the CLI wrapper when available. Otherwise use:

```bash
bash scripts/entrypoints/eval/policy_server_eval.sh
```

The wrapper starts the canonical entrypoint `enactive.runtime.inference.server` and the Habitat client from the pinned benchmark checkout. `navigation/handler.py` is a task handler, not a second service host.

## Docs

```bash
uv run --only-group docs python docs/serve.py serve --port 8000
uv run --only-group docs python docs/serve.py build --strict
```

Static HTML is written to `outputs/docs/site/`.
