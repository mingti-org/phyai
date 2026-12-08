---
name: enactive-docs-reader
description: Use before changing Enactive code or auditing its architecture, data, training, evaluation, simulator, deployment, CLI, checkpoint, or public configuration behavior.
---

# Enactive Documentation Reader

Use this skill to establish the current Enactive contract before making an architecture or public-surface decision. Start with stable documentation, then verify behavior against the parser, registry, and checkpoint runtime before changing a public contract.

## Reading order

Start with the repository root `AGENTS.md`, then read only the pages relevant to the task:

- General entry points: `docs/index.md`, `docs/quickstart.md`, `docs/configuration/index.md`, `docs/cli.md`, `docs/development/code_map.md`, and `docs/development/directory_layout.md`.
- Model structure: `docs/architecture/index.md`, `docs/architecture/models/index.md`, the relevant family page, and the relevant component pages.
- Data and training: `docs/data/index.md`, `docs/data/configuration.md`, `docs/training/index.md`, `docs/training/runtime.md`, and the relevant loss/evaluation page.
- Closed loop: `docs/closed_loop/index.md`, `deployment.md`, `simulator.md`, and `dagger.md`.
- High Policy: `docs/architecture/high_policy/index.md` and the selected navigation or manipulation provider page.
- Extension work: `docs/development/index.md` and the matching `add_*.md` page.

Use the focused routes in `references/` when a task concerns model, data/training, development, or public-surface changes:

- [model_docs_path.md](references/model_docs_path.md) for canonical model families and component routes;
- [data_training_docs_path.md](references/data_training_docs_path.md) for data, context, training, and evaluation;
- [development_docs_path.md](references/development_docs_path.md) for extension-point ownership;
- [public_surface_change.md](references/public_surface_change.md) for configuration, CLI, checkpoint, capability, and wire changes.

## Documentation authority

Use this precedence when sources disagree:

1. Current code, parser, registry, and checkpoint behavior for what the system does.
2. Current `docs/` pages for the supported public contract and intended workflow.
3. Current `README.md`, `cli/README.md`, and documented presets.
4. `agents/` and skill references.
5. Historical experiment logs.

When docs and implementation disagree, record the discrepancy and follow the real parser/runtime behavior for a code change; update the public docs when the implementation is intentional. Historical logs can explain why a direction was rejected, but they do not define a current interface or default.

Environment setup is part of the public contract: document repository-owned `.venv` dependency groups and `uv` commands for every supported runtime. External environment directories and hard-coded external interpreters must not appear in current setup instructions; source-only checkouts and downloaded assets must have separate, explicit provenance.

## Public-surface audit

For any change to a config field, preset, CLI command or option, checkpoint/manifest/status/wire field, model/data/backend capability, or user-visible train/eval/online/deployment behavior, read [references/public_surface_change.md](references/public_surface_change.md).

Build an impact matrix before implementation and repeat the audit against the final diff. Check the real command help, parser/validator, presets, checkpoint writers/loaders, downstream clients, and all relevant docs. Search both the new name and the retired name.

## Architecture reading rules

- Identify the owner, public contract, registry, and downstream consumers before editing.
- Read the six package domains before choosing a new path: `core/`, `modeling/`, `data/`, `training/`, `runtime/`,
  and `evaluation/`. The domain is a physical grouping; the nested owner (`models`, `components`, `ops`,
  `dataset`, `inference`, and so on) owns the contract.
- Preserve the single model/data/trainer/checkpoint/inference/simulator path described in the architecture docs.
- Treat `model_type`, capability fields, action semantics, checkpoint metadata, and client execution semantics as separate contracts.
- Do not infer current behavior from a model name, output directory, or an old experiment.
- When a task crosses architecture and experiment design, also load `enactive-engineering-principles` and `enactive-experiment-lessons`.

## Documentation validation

After editing docs, run:

```bash
uv run --only-group docs python docs/serve.py build --strict
```

A strict build checks Markdown structure and links. It does not prove CLI, checkpoint, configuration, or runtime semantics; those require the public-surface audit and the relevant contract checks.
