---
name: enactive-cli
description: Use for Enactive CLI, configuration, training, evaluation, deployment, checkpoint, DAgger, RL, data, and diagnostic workflows. Inspect the current public interface before changing code or configuration.
---

# Enactive CLI

Use this skill when a task involves running or changing an Enactive command, preset, YAML configuration, checkpoint workflow, evaluation, deployment, DAgger, online RL, data tool, or diagnostic tool.

This is an operational router. It does not define model architecture, training health, evaluation methodology, or simulator internals. Load the companion skill that owns those decisions:

- `enactive-docs` for repository documentation and public-surface audits.
- `enactive-engineering-principles` for Python, architecture, configuration, checkpoint, or CLI changes.
- `enactive-eval` for fixed checkpoint comparisons and serving closed-loop artifacts.
- `enactive-training` when starting, monitoring or profiling training.
- `enactive-experiment-lessons` when designing a model or experiment.

## Interface-first procedure

Before editing code, changing a reusable YAML, or inventing a command:

1. Read the repository `AGENTS.md` and the relevant `docs/` entry.
2. Check the real command help: `uv run python -m cli <group> --help`.
3. Resolve or inspect the current preset/config when its scope is supported by `config`; otherwise use the owning parser, validation, or plan entry point. Examples for supported scopes:

   ```bash
   uv run python -m cli config list
   uv run python -m cli config inspect --model default --data default --runtime default
   uv run python -m cli config resolve <scope> <name>
   ```

4. Check documented `--set` overrides and environment variables before adding a field or code path.
5. Prefer the existing CLI entry point. Use a lower-level script only when the CLI does not expose the required operation.

An existing interface that expresses a one-off value is sufficient: use it without changing defaults or public APIs.

## Command map

Use the installed console script when available. From an unsynchronized checkout, use `uv run python -m cli`.

| Need | Stable entry point |
| --- | --- |
| Environment and GPU checks | `enactive doctor`, `enactive gpu` |
| Presets and config validation | `enactive config ...` |
| Model/component discovery | `enactive model ...` |
| Supervised training and RLT Stage 1 | `enactive train [MODEL DATA] --runtime RUNTIME --init CHECKPOINT` |
| Offline/open-loop evaluation | `enactive eval data ...` |
| Policy server and clients | `enactive online ...` |
| Data inspection and statistics | `enactive data ...` |
| Checkpoint and sidecars | `enactive ckpt ...`, `enactive metadata ...` |
| DAgger | `enactive dagger ...` |
| Online PPO/GRPO/RLT | `enactive train --config JOB` |
| RL setup, validation, planning, and evaluation | `enactive train setup`, `enactive train validate JOB`, `enactive train plan JOB`, `enactive train evaluate JOB` |
| Offline Actor-Critic | `enactive train prepare --runtime RUNTIME --init STAGE1 --data DATA --annotations FILE --output CACHE`, then `enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$STAGE1" --features "$CACHE" --output "$RUN"` |
| Legacy offline actor fit | `enactive train prepare --config OBSERVE_JOB --data DATA --output CACHE`, `enactive train --config JOB`, `enactive train evaluate-actor COMPONENT --features CACHE --output FILE` |
| Analysis tools | `enactive tool ...` |
| Official model conversion/parity | `enactive openpi ...`, `enactive psi0 ...` |
| Benchmarks, tokenizers, profiling, distributed helpers | `enactive benchmark ...`, `enactive tokenizer ...`, `enactive profile ...`, `enactive distributed ...` |

These specialized groups are routed through their own `--help` output and owner documentation; do not add a second wrapper in a general-purpose script.

`enactive train --config YAML` selects the fit from the contents. Like Model and Runtime file paths, `--config` accepts an absolute path or a path relative to `--repo` (the project root by default). A `runtime:` reference inside an online job resolves relative to that job's directory.

A regular SFT Runtime composes with positional Model and Data and `--init` or `--resume`. Only ordinary SFT uses the existing defaults when no configuration is supplied. The offline Runtime declares `runtime.recipe: offline_actor_critic`. Prepare features without a Model; for fitting, pass a complete Stage 2 Model with `model.rlt_head` (such as `pi05-rlt-actor-critic`) whose frozen backbone matches Stage 1. The Runtime selects its `model.rlt_head` subgraph. An online job declares `algorithm.name` and can optionally warm-start episode Actor+Critic weights from a validated v2 offline fit via `training.component_init_dir` (mutually exclusive with `training.actor_init_dir`). A legacy actor imitation job supplies `features`, `output_dir`, and `validation_episodes`. Older grouped commands remain compatibility aliases. A sole `runtime.bc_mc` uses the legacy path; never mix it with canonical fields. The intermediate `runtime.actor` / `runtime.critic` layout is rejected, not converted.

Install RL dependencies in the repository `.venv` with `enactive train setup --group rl` for the core RLinf stack or `enactive train setup --group maniskill` for ManiSkill RLT.

Run these public commands from the project checkout or pass `--repo`. The installed skill directory is not a project root. For `tool run`, arguments after `--` belong to the tool, including names that also exist as CLI global flags.

Canonical examples:

```bash
uv run python -m cli doctor --train-default --gpu-profile safe
uv run python -m cli config validate --model default --data default --runtime default
uv run python -m cli train default default --runtime default --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
uv run python -m cli eval data <checkpoint> --output outputs/eval/<name>
uv run python -m cli online server <checkpoint> --port 9998 --cuda 0
uv run python -m cli online client --backend <backend> --server-url <url>/act
```

Read [references/workflows.md](references/workflows.md) for task-specific command sequences and [references/evaluation.md](references/evaluation.md) before interpreting metrics.

## Configuration and path invariants

- Python environments are repository-owned: declare Enactive, RL, and simulator dependencies in `pyproject.toml` dependency groups and install them into the root `.venv` with `uv sync --group <name>` or `uv run --group <name>`. Do not add or depend on an external `Enactive-envs` directory or a hard-coded external runtime interpreter. A vendored or clean upstream source checkout is a source boundary, not a second Python environment.
- Model, data, runtime, accelerate, inference, High Policy, robot, prompt, simulator, DAgger, and RL configurations have separate owners. Use the directory matching the owner under `scripts/configs/`.
- Prefer explicit YAML paths for model, data, runtime, and accelerate configs in formal training commands. For a config saved from Config Studio, use its saved YAML path under `outputs/config_studio/<kind>/`. Use recognizable preset names as shortcuts for common repository configurations.
- For SFT and RLT Stage 1, use the trainer argument schema for `config validate` and `train --dry-run`. Reject unknown and misplaced fields and detect duplicate keys before loading loses them. Model structure and training policy populate separate argument classes. For another fit, `enactive train --config YAML --help` shows its arguments.
- Start SFT from an explicit `--init` policy or `--resume` training checkpoint. Keep source paths and export controls out of Model and Runtime YAML. Build component-based policies with `enactive ckpt export-init` before submission.
- Data is the sole training configuration source for `action_horizon` and owns canonical action semantics. Model construction and checkpoints may store the resolved value; Model and Runtime YAML must not introduce another source.
- RLT Stage 1 uses feature-only `pi05-rlt` (or `pi05-rlt-eager`), matching Data and an SFT Runtime, with optional Accelerate; Stage 1 presets omit `model.rlt_head`. Stage 2 offline fit and online episode jobs share the matching complete Stage 2 Model (`pi05-rlt-actor-critic` or `pi05-rlt-actor-critic-eager`) declaring `model.rlt_head`. For offline Stage 2, run `enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic`; validating the Runtime alone checks only the recipe. Fit checks the Stage 2 Model's frozen fields against the Stage 1 feature policy (`--init`, not head weights). The cache binds feature identity, input shape and coordinates; `runtime.objectives` selects supervision. Online episode jobs can warm-start Actor+Critic weights from `$RUN/model` via `training.component_init_dir` (mutually exclusive with `training.actor_init_dir`; live ARX still requires `actor_init_dir` or explicit `vla_warmup`). Only online collection selects an environment backend; check its supported actions and calibration.
- Checkpoints own the model, prompt, tokenizer, normalization, visual-memory, and action contracts required for inference. Evaluation and deployment must not reconstruct them from repository defaults.
- Online execution uses the single canonical policy server and `/act` contract. Clients and simulators own environment-native execution.
- Training `action_horizon` and client `--action-execute-horizon` are different values. Do not change a model or data config to alter one client execution window.
- Use `--set` or a documented environment override for a one-off experiment. Change a reusable YAML only when the workflow itself is being changed.
- Do not restore retired paths or create compatibility symlinks. Current stable paths are `scripts/configs/{models,data,runtime,inference,high_policy,robots,prompts,simulators,dagger,rl}` and `scripts/entrypoints/`.
- Keep reference-only checkouts out of runtime dependencies. Supported pinned dependencies such as RLinf use their owning integration and documented setup commands.

Enactive source imports follow the six package domains: `core`, `modeling`, `data`, `training`, `runtime`, and
`evaluation`. CLI commands must resolve these grouped package paths from the installed wheel as well as from a
checkout. Do not add a second command or compatibility package for a retired ungrouped path.

When a public field, CLI argument, checkpoint field, or runtime behavior changes, apply the public-surface audit in `enactive-docs`. Consult the [configuration naming and ownership rules](references/configs.md).

## Validation and reporting

Match validation to the operation:

- Config or preset change: resolve the affected configuration and use its owner's validation, plan mode, or relevant contract checks. Run a training dry run when training composition changes.
- CLI change: check the real `--help`, the affected command, and `docs/cli.md`/`cli/README.md`.
- Checkpoint change: run `enactive ckpt validate <checkpoint>` and verify checkpoint-local sidecars.
- Diagnose training health with `enactive-training` and check policy behavior on fixed samples.
- Compare behavior with `enactive-eval` using fixed samples, episodes, and inference settings.
- Documentation change: run `uv run --only-group docs python docs/serve.py build --strict`.

Put temporary outputs under `outputs/tmp/` or the task-specific `outputs/` directory. Do not leave test directories at the repository root. Report the exact command, resolved configuration, output path, and any skipped check.

For migration, metadata mismatch, missing commands, or OOM, read [references/troubleshooting.md](references/troubleshooting.md) before changing implementation.
