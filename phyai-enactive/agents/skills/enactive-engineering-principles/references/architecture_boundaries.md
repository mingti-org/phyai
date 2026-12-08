# Architecture boundaries

## One composable product path

Enactive has one composable path:

```text
data config -> adapter registry -> canonical sample
action/runtime config -> objective and collator
model config -> model registry -> model runtime -> shared trainer/checkpoint/inference
external environment -> client/simulator -> canonical HTTP -> one policy service
```

Each concern has one owner. Extend that owner and its registry or hook; do not add a second loader, server, wrapper, or model-name dispatch branch. `common` must stay dependency-neutral. Dataset code must not import model/trainer/inference; simulator code must not import inference runtime; inference code must not import evaluation or dataset builders; shared trainer/checkpoint code must not import a concrete model family.

The product package is `enactive/`; `cli/main.py` owns the CLI. Retired packages and compatibility shells must not return.

The package is physically grouped as `core/{common,config,checkpoint,geometry,prompt}`,
`modeling/{models,components,ops}`, `data/{common,trajectory,dagger}`, `training/{sft,rl}`,
`runtime/{inference,client,simulator}`, and `evaluation/{online,open_loop,diagnostics}`. Grouping expresses ownership and
packaging; it does not prohibit contract-preserving dependencies between domains.

## Contract owners

- Data owns raw-to-canonical samples, adapters, action semantics, and statistics.
- Model owns forward/loss, model runtime formatting, generation, and model-specific checkpoint hooks.
- Runtime owns objectives, precision, training input augmentation, and task-neutral execution settings.
- Trainer owns the shared loop and reads model hooks instead of model-name branches.
- Checkpoint owns self-contained metadata, sidecars, consistency markers, and recovery.
- Inference owns the single policy service and task handlers.
- Client/simulator owns environment protocol, coordinate transforms, and execution.
- Evaluation consumes policy outputs and artifacts and uses the shared inference contract.

Keep public configuration ownership through parsing and wiring. Model YAML
selects structure; launch inputs select initialization weights. Runtime YAML selects training objectives and
execution. The model implements the loss calculation and receives its training
settings explicitly through runtime wiring. For example, the auxiliary absolute
trajectory objective is `runtime.enable_relative_aux_abs_loss` and is parsed into
`TrainingRuntimeArguments`. Model config enables the discrete action classifier,
Runtime config sets its loss weight, and data readers take an explicit request
for the classifier's labels. Validate ownership before converting scoped YAML
into shared CLI arguments. Add coverage at the direct entry point when changing
this boundary.

All public Model YAMLs require `model_type`, including fits that train only a subgraph. In RLT, Stage 1 presets (`pi05-rlt`, `pi05-rlt-eager`) declare only the backbone and `model.rlt` without `model.rlt_head`. Stage 2 offline fit and online episode RL share the matching complete Stage 2 Model (`pi05-rlt-actor-critic`, `pi05-rlt-actor-critic-eager`), verify its frozen structure against `--init` / `model.model_path`, and build `model.rlt_head` through the existing component factory. The cache fixes feature identity, dimensions and coordinates; it does not choose head architecture. The version 2 component manifest records the full Stage 2 Model, `trainable_component: rlt_head`, `input_contract` and `training_data_identity`, so reload needs no Runtime. The component is not a serving policy or a held-out `training.actor_init_dir`; online episode RL can warm-start Actor and full Critic from it via `training.component_init_dir` (mutually exclusive with `actor_init_dir`), with fresh optimizer/replay and snapshot-precedence resume.

Online episode RLT also requires the complete Stage 2 Model through `model.config`. Validate the frozen feature structure,
bind backend-owned physical coordinates to the Model's `rlt_head`, and build that head through the component factory.
Algorithm settings must not select Actor activation, noise parameters, Critic projections, hidden widths or Q-head
count. The learner's versioned snapshot records the normalized Model, bound component and optional `component_initialization` digest; restoring an older
algorithm-owned structure requires its original contract, not silent reinterpretation.

## Canonical identities

Runtime `model_type` is one of `layerwise`, `conditioned`, `generator`, `understander`, or diagnostic `tiny`. External source names and `XXX-like` labels may appear in import reports or historical evidence, but never select a runtime class, checkpoint ABI, or preset. An external weight source is an import boundary; conversion must produce source-neutral keys and config.

Use capability intersection for optional behavior. Checkpoint, model hook, handler, client, and backend each declare what they support. Do not use task, dataset, benchmark, model family, or backend names as hidden capability selectors.

## Services and external references

`enactive/runtime/inference/server.py` and `service.py` are the only policy host. Simulator workers may serve environment RPC but must not load policy models. Reference-only source checkouts belong in explicit parity, conversion, or benchmark commands. Supported runtime dependencies, including source dependencies pinned in `dependencies.toml`, must use their documented integration owner and installation path; do not load an arbitrary reference checkout or hard-code its local path in production configs.

## Change gate

Before editing, identify owner, contract, registry, consumers, and current docs. After editing, search new and retired names, run the relevant contract tests, and verify all valid combinations of the changed axes. Delete replaced paths instead of maintaining parallel compatibility indefinitely.
