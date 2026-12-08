# Enactive Configuration Rules

## Configuration owners

- Model: `scripts/configs/models/*.yaml`
- Data: `scripts/configs/data/*.yaml`
- Training runtime: `scripts/configs/runtime/*.yaml`
- Distributed topology: `scripts/configs/runtime/accelerate/*.yaml`
- Inference compute: 自定义 `--inference-runtime <path>`
- High Policy: `scripts/configs/high_policy/*.yaml`
- Robot hardware: `scripts/configs/robots/*.yaml`
- Prompt recipes: `scripts/configs/prompts/*.py`
- Simulator profiles: `scripts/configs/simulators/*.yaml`
- DAgger stages: `scripts/configs/dagger/*.yaml`
- Online RL jobs: `scripts/configs/rl/*.yaml`

`train` dispatches by contents. For SFT or RLT Stage 1, pass positional Model (feature-only `pi05-rlt` or `pi05-rlt-eager` for RLT Stage 1) and Data with an ordinary `--runtime`. For offline Stage 2, `--runtime rlt-offline-actor-critic` selects `scripts/configs/runtime/rlt__offline_actor_critic.yaml` (`runtime.recipe: offline_actor_critic`). Prepare features without a Model; on fit pass the matching complete Stage 2 Model: `--model pi05-rlt-actor-critic` or `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml` (or the eager pair `pi05-rlt-actor-critic-eager`). In both offline steps `--init` selects the frozen Stage 1 feature policy, not initial head weights. Use `--config JOB` for an online job (`algorithm.name`, `model.model_path`, `model.config`, rollout, environment, replay; optionally `training.component_init_dir` for offline Actor+Critic warm start) or a legacy actor-only job (feature cache, fit settings, held-out episodes). `--config YAML` also accepts a Runtime file. [Training examples](workflows.md#rlt-stage-2)

CLI preset aliases live in `cli/presets/*.yaml`. The resolved YAML and the command help are the authority for the current interface; this reference only records ownership rules.

Resolve a `--config` YAML path, like a Model or Runtime file path, relative to `--repo` (default project root) or use an absolute path. Resolve an online job's `runtime:` reference relative to the job YAML's directory. Only ordinary SFT supplies default Model, Data and Runtime selections when no configuration is given.

## Naming

The complete naming grammar is in `docs/configuration/index.md#config-naming-contract`.

- Use lowercase ASCII `snake_case` in files and lowercase `kebab-case` in CLI preset names.
- Name Model YAMLs and canonical CLI entries for the registered model structure. Use `aliases` in `cli/presets/models.yaml` for policy imports, comparisons and common variants. `pi0-fast` selects `understander-paligemma-native-und`, and `qwen3-vl-native` selects the native-vision Qwen3-VL action model. Select the weights with `--init` or `--resume`. [Model alias table](../../../../docs/configuration/index.md#model-preset-aliases)
- When renaming a Model alias, replace its registry key and update repository callers, tests and documentation in the same change.
- For action-flow models, put `_vision_packed_qkv` immediately after the state slot when `model.vision_qkv_layout` is `packed`. Omit it for the default `separate` layout.
- Layerwise filenames may end in selected `<operator>_<numerics>` markers, sorted by operator name. Include only non-default numerics that distinguish the configuration and match the explicit YAML selection. For example, `gelu_tanh` means `operators.gelu.numerics=tanh`, and `mot_attention_qk_softmax_fp32` means `operators.mot_attention.numerics=qk_softmax_fp32`. Read the full operator selections, including each backend, from `model.operators` in the YAML. Repository action-flow YAMLs explicitly declare `operators.gelu` and `operators.glu`.
- Public Model YAMLs require `model_type` and describe a complete policy. Canonical names encode registered structure, not an external brand, training phase, horizon, GPU count or run identity. `pi05-rlt` aliases feature-only `layerwise-paligemma-action-native-und-rlt-gelu-tanh`; `pi05-rlt-actor-critic` aliases `layerwise-paligemma-action-native-und-rlt-actor-critic-gelu-tanh` (with matching eager pair `pi05-rlt-eager` / `pi05-rlt-actor-critic-eager`). `model.rlt_head.component_type` selects an internal implementation, not a standalone component preset.
- Data names end in `__hN`, and `N` must equal the data-owned `action_horizon`.
- Runtime names encode the training recipe, not horizon, GPU count, batch size or a run identifier. For offline RLT, name the recipe `offline_actor_critic`, not a combination of the Actor objective and Critic target.
- Accelerate names encode backend/topology and GPU count; they do not own training hyperparameters.
- Inference, High Policy, robot, prompt, DAgger, and RL names follow the owner-specific grammar in the configuration docs.
- `scripts/configs/` contains only the documented owner directories. Do not add compatibility symlinks or retired directories.
- Operator math and execution live together under `model.operators.<operator>.{numerics,backend}`. Separate
  fields remain for independent axes such as `vision_qkv_layout` and
  `training_attention_execution`. Keep the component-owned Hugging Face
  `vlm_config.attn_implementation` map unchanged. Retired `*_implementation` operator fields require explicit
  offline migration, not runtime aliases. See `docs/configuration/index.md#operator-field-naming`.
- Operator pairs describe execution. PaliGemma's reference tanh GELU is
  `flax_tanh / torch_eager`; PyTorch tanh/erf GELU use `tanh / torch_gelu` and
  `erf / torch_gelu`; GLU eager/compile use `activation_product` with
  `torch_eager` or `torch_compile`. Attention reference, SDPA, and FA2 use
  `qk_softmax_fp32 / torch_eager`, `scaled_dot_product / torch_sdpa`, and
  `scaled_dot_product / flash_attention_2`. The packed visual MHA pair is
  `packed_qkv / torch_mha`; provider-owned visual backends use
  `provider_default` with the selected backend. Migrate old checkpoint values with
  `--rename-operator-values` and split the retired MLP selector in the same explicit offline migration.
  See `docs/configuration/index.md#operator-value-naming`.
- Select model operators with `model.operators.<operator>.{numerics,backend}`. Use one complete pair per override. Runtime precision remains independent. For legacy checkpoints use `tools/checkpoint/migrate_artifact_schema.py --split-operator-selection` with an explicit destination. See `docs/configuration/index.md#operator-field-naming`.

## Pi0.5 model selection

Use `pi05` for standard single-frame training with native vision. Both `pi05` and `pi05-openpi` load a compatible converted H50 base directly. `pi05-openpi` selects Flax tanh-GELU and SDPA MoT with `split` execution for the OpenPI 20-step LIBERO golden. `pi05-rlinf` selects the RLinf comparison recipe and requires matching packed vision QKV weights. `pi05-video-vit` selects visual history and requires a matching visual-memory checkpoint. [Four model YAMLs and initialization requirements](../../../../docs/architecture/models/layerwise_action_flow.md#openpi-pi05-configs)

For strict legacy H50/RTC eager runs, use the canonical SDPA model with `--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' --set model.training_attention_execution=split`. For legacy LIBERO eager debugging, use the same operator override with `--set model.training_attention_execution=joint`. Apply both overrides to `ckpt export-init` as well when preparing that recipe from a plain PaliGemma VLM. Operator tests cover the eager formula and FA2 execution and fallback. [Temporary overrides](../../../../docs/configuration/index.md#pi05-eager-overrides)

## Overrides

For a one-off SFT experiment, use a CLI override:

```bash
enactive train default default --runtime default --init "$INIT_CHECKPOINT" --set training.learning_rate=5e-6
```

The offline Actor-Critic route does not accept SFT's `--set`. Put head structure in the complete Stage 2 Model shared by offline fit and online episode jobs; keep objectives and execution in the Runtime. `enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic` checks the pair; omitting `--model` checks only the Runtime. Use the same offline Runtime for preparation and fitting. Only fitting needs the Stage 2 Model and checks its frozen fields against the Stage 1 checkpoint.

The ownership boundaries are strict:

- Data owns raw sources, adapter selection, canonical action semantics, and `action_horizon`.
- Model owns architecture and operator selection. In SFT, `--init` supplies the initial policy weights. In offline Stage 2, it selects only the frozen feature policy.
- Runtime owns optimization, objectives, prompts, precision policy, diagnostics, and training-only behavior.
- Accelerate owns process and sharding topology.
- Inference owns compute-time execution settings.
- High Policy owns task-level planning; it does not change the Low Policy checkpoint ABI.
- Client/simulator owns environment-native execution and per-cycle execution windows.

A robot or simulator name in Data identifies recorded samples, not an online backend. Equal action widths are not enough: match axis order, units, reference frame, representation and horizon to the feature checkpoint. RLT's offline Actor-Critic Runtime does not acquire an executor. For an online job, explicitly choose a registered backend that supports the requested algorithm and action contract; check that backend's calibration and capability requirements. An `online client` integration alone is not an online RL integration.

For offline Actor-Critic, keep these owners distinct:

- `runtime` owns `recipe`, feature extraction `device`, `chunk_size`, optional `num_inference_steps`, `feature_compute_precision` and `feature_parameter_precision`.
- Stage 1 RLT Models (`pi05-rlt`, `pi05-rlt-eager`) declare only the backbone and `model.rlt`; Stage 2 RLT Models (`pi05-rlt-actor-critic`, `pi05-rlt-actor-critic-eager`) reuse those frozen fields and add sibling `model.rlt_head`. `model.rlt_head.actor` sets `hidden_dims`, `output_activation` and normalized `action_std`; `model.rlt_head.critic` sets `hidden_dims`, `num_q_heads` and `input_projection`. The cache binds feature identity, input widths, horizon and physical coordinates, not these architecture choices.
- `runtime.objectives.behavior_cloning` sets `weight` (30.6), `reference_dropout_prob` (0.5) and `weight_schedule`. Actor supervision is masked MSE on demonstrated actions, not the frozen reference actions.
- `runtime.objectives.monte_carlo_return` sets `gamma` (0.99) for the discounted return label and `weight` (1.0) for Q-head regression MSE. Monte Carlo is the label construction, not another loss. These are the two implemented offline objectives.
- `training` remains a sibling of `runtime`; optimizer settings, budget and `critic_actor_ratio` stay there. Legacy standalone jobs and a sole `runtime.bc_mc` retain their own route; `runtime.actor` / `runtime.critic` is rejected. Do not mix layouts or rewrite versioned artifacts.

Keep physical `action_encoding`, robot profiles and executor settings out of the offline Runtime. Feature extraction compute (CPU or CUDA) is not an execution backend. Top-level Data `joint_action_coordinates` defines `delta_mask`, `lower`, `upper`, optional per-axis `axis_units` and `gripper_unit`. `master` actions require explicit `source_to_robot_scale` and `source_to_robot_offset`. Use reliable frozen action statistics only for supported robot-frame coordinates. If statistics are missing or degenerate, supply explicit coordinates; for an old Stage 1 checkpoint without them, prepare a new cache with matching Data. Encoding ranges are not motion limits. [Data contract](../../../../docs/data/configuration.md#joint-action-coordinates)

Online ARX, Cobot and MuJoCo RLT episodes require `model.config` to select a complete Stage 2 Model YAML, preset (`pi05-rlt-actor-critic` or `pi05-rlt-actor-critic-eager`) or inline `model` mapping. Frozen fields must match the feature checkpoint; `rlt_head` constructs the Actor and Critic through the existing component factory. Optional `training.component_init_dir` warm-starts Actor and full Critic (including Q projections) from a validated v2 offline fit (`$RUN/model`), with fresh online optimizer/replay/counters; it is mutually exclusive with `training.actor_init_dir`, and exact snapshot resume preserves originating provenance (`component_initialization`) with snapshot precedence. Existing live ARX holdout (`actor_init_dir`) or explicit `vla_warmup` gates and actor-only guard/rehearsal/calibration rules remain unchanged. Move `algorithm.action_std` and `algorithm.output_activation` to Model `rlt_head.actor`, and `algorithm.critic_input_projection` to Model `rlt_head.critic.input_projection`; retired fields produce migration errors. Declare physical conversion in `env.<backend>.action_encoding` even when the checkpoint contains coordinates: they must agree, and the checkpoint cannot replace site calibration. Actor activation is bound after the backend resolves coordinates. Version 5 episode snapshots record the normalized complete Model and head component; old snapshots require their original runtime rather than silent structural reinterpretation. ManiSkill `native_batched` retains its pinned reference protocol and does not support `training.component_init_dir`. [Online episode configuration](../../../../docs/training/rlt.md#episode-action-config)

Check file and section ownership before converting YAML to trainer arguments. The
public CLI and direct training entry points must reject misplaced fields and
duplicate definitions across YAML sections or files. Apply an explicit override
to the owning scope, for example `--set runtime.enable_relative_aux_abs_loss=true`.
The argument class or checkpoint record that consumes a value does not determine
its YAML owner.

Checkpoint-local metadata is authoritative for model structure, prompt, tokenizer, normalization, visual-memory history, action horizon, and other inference contracts. Do not make loaders infer these values from a current repository default.

## Public-surface changes

If a change adds, removes, renames, or changes a config field, preset, CLI option, checkpoint/manifest field, capability, or train/eval/online behavior, use the public-surface audit in `enactive-docs/references/public_surface_change.md`. Inspect the real `--help`, docs, presets, parser, validators, checkpoint writers, and downstream consumers before declaring the change complete.

## Online policy rules

Use the canonical policy server and `/act` route. Start it with `enactive online server`; use `enactive online client` or a documented online evaluator for the environment. Do not create a model-specific server or move client execution semantics into the model.

The model's full output horizon comes from the checkpoint. A client-side `--action-execute-horizon` changes only the current execution window. `--action-chunking auto|sync|rtc` independently controls overlap behavior.

High Policy is selected with `--high-policy-config <yaml>`. Provider-specific fields belong in that YAML; do not restore provider-specific server flags.
