---
name: enactive-engineering-principles
description: Use for Enactive Python, architecture, model, data, trainer, checkpoint, inference, simulator, client, service, configuration, CLI, evaluation, RL, or distributed-training changes.
---

# Enactive Engineering Principles

Use this skill for implementation or architecture review. First load `enactive-docs` when the change touches a documented or public contract, and load `enactive-experiment-lessons` when it changes model structure, objectives, memory, action pipelines, DAgger, RL, or evaluation.

## Non-negotiable boundaries

1. **One composable path.** New models, data adapters, trainers, clients, simulators, services, and evaluators must enter the existing registry and shared contracts. Do not add a second trainer, policy server, loader, transport, or input adapter.
2. **One owner per concern.** Models own forward/loss/action hooks; data adapters own raw-to-canonical samples; runtime owns objectives and optimization; checkpoint code owns portable metadata; inference owns model execution; clients/simulators own environment execution; High Policy owns task-level planning.
3. **Configuration drives composition.** Put reusable choices in the owning YAML, argument class, and registry. Carry file and section ownership through validation before composition. Pass runtime objectives to model loss hooks explicitly. Use an override in the owning scope for a one-off experiment.
4. **Keep external sources out of runtime identity.** External names are allowed in conversion/parity tools and reports. Runtime model configs and checkpoints use Enactive families and reusable capabilities.
5. **Do not create `XXX-like` contracts.** Historical or internal terms such as Pi-like, DreamZero-like, or Cosmos3-like describe information flow only. Real differences belong to a formal family or a reusable capability; they never select a runtime identity.
6. **Preserve multi-GPU behavior.** New code must be safe under DDP/DeepSpeed/FSDP, rank-aware logging, checkpoint save/resume, and deterministic per-sample randomness where the contract requires it.
7. **Keep runtime dependencies in the repository environment.** Dependencies required by Enactive-owned code belong in the root `.venv`, declared in functional `pyproject.toml` dependency groups and resolved by `uv`. External environment directories and hard-coded external Python interpreters are not runtime dependencies; external source checkouts may only provide an explicitly isolated source boundary.

Read [references/architecture_boundaries.md](references/architecture_boundaries.md), [references/code_quality.md](references/code_quality.md), and [references/distributed_safety.md](references/distributed_safety.md) for detailed checks.

## Package ownership

The source package has six physical domains: `core/{common,config,checkpoint,geometry,prompt}`;
`modeling/{models,components,ops}`; `data/{common,trajectory,dagger}`; `training/{sft,rl}`;
`runtime/{inference,client,simulator}`; and `evaluation/{online,open_loop,diagnostics}`. Choose a nested owner by
behavior, not by file size. Keep operators separate from model structures, dataset helpers separate from
cross-subsystem `core/common`, and environment I/O separate from policy inference. Retired ungrouped paths
must not return through wrappers, aliases, or symlinks; persisted import targets and wheel manifests must use
the grouped paths.

## Existing-interface gate

For operator changes, read the operator-selection rules in the repository `AGENTS.md` and
the [code quality reference](references/code_quality.md#operator-selection-contract).
Audit the final assembled model's actual dispatch, not only an isolated kernel or a saved config label.

For a request to enable, disable, switch, or set behavior:

1. Check the real CLI `--help`.
2. Check `enactive config list/resolve/inspect`, presets, schema/validators, and documented environment variables.
3. Use the existing interface if it can express the request.
4. Change code only when the interface is absent, demonstrably broken, or the user explicitly asks to change the global API/default.

Do not turn a usage problem into a new code path.

## Public contracts

Use `enactive-docs/references/public_surface_change.md` for any change to a public config field, preset, CLI option, checkpoint/manifest/status/wire field, capability, or user-visible train/eval/online/deployment behavior.

Before editing, identify the owner, contract, registry, and consumers. After editing, audit the final diff against:

- parser and validators;
- presets and config resolution;
- checkpoint writers/loaders and sidecars;
- training, evaluation, server, client, and simulator consumers;
- `docs/`, `cli/README.md`, and agent guidance.

## Contract invariants

- Every public Model YAML declares a complete policy with `model_type`. The policy path is `model config -> registry -> EnactiveBase -> shared trainer/checkpoint/inference`. `component_type` identifies a component, not an alternative Model or preset.
- A frozen-feature fit still takes a complete Stage 2 Model (`model_type`, frozen backbone + `model.rlt`, and `model.rlt_head`; Stage 1 presets omit `model.rlt_head`). RLT Stage 2 checks its frozen structure against `--init`, then builds only `model.rlt_head` through the existing component factory and fits it with the shared Trainer. The cache binds inputs and coordinates, not head architecture. Persist the full Stage 2 Model, selected subgraph, resolved inputs and training data identity with the component weights; the result is not a deployable policy, though online episode RL can admit it via `training.component_init_dir`.
- The data path is `data config -> adapter registry -> canonical sample -> shared collator/trainer`.
- The online path is `client/simulator -> canonical HTTP -> one policy server -> checkpoint-selected handler -> model hook`.
- `action_horizon` is a data-owned training input and is committed to the checkpoint. A client execution window is a separate client concern.
- `compute_precision`, loading `parameter_precision`, `optimizer_precision`, `reduction_precision`, and portable `export_precision` are separate axes. Changing export dtype must not change training or exact resume. Validate actual tensors and collectives, not just configuration labels.
- Checkpoint-local config, manifest, normalization, tokenizer, prompt, and visual-memory metadata are authoritative at inference. Do not guess them from repository defaults.
- Shared layers must not branch on dataset names, model brands, task identities, or backend names when a capability contract should decide behavior.

## Implementation and verification

Prefer the smallest owner-local change. Before declaring completion, run checks proportional to the blast radius:

- configuration/CLI: real `--help`, the owning config resolver/validator, and the affected command's dry run where supported;
- checkpoint: `enactive ckpt validate` plus load/save or contract checks;
- model/data/runtime: focused contract tests; use a matched canary when policy behavior changes or an improvement is claimed;
- online/simulator/client: canonical protocol checks and a closed-loop smoke when execution behavior changes;
- distributed behavior: the multi-process/GPU checks in [distributed_safety.md](references/distributed_safety.md), with unavailable checks reported explicitly;
- documentation: strict docs build.

Do not add tests that only mirror an implementation detail. Report what was tested and any meaningful limitation.

## Adding a model

Read [references/add_model.md](references/add_model.md). A new family must provide config, model, runtime hooks, initialization/export behavior, registry metadata, configuration, architecture docs, and the shared `forward()`/`get_action()` contracts. A new VLM, memory, state route, tokenizer, or head normally belongs in the existing component slot instead of a new family.
