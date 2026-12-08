# Public surface change gate

Use this gate for configuration fields, CLI commands or options, checkpoint/manifest/wire fields, capability contracts, or user-visible train/eval/online/deployment behavior.

## 1. Build an impact matrix

For each changed surface, record the unique code/config owner, user entry point, persistence or protocol, downstream train/eval/deploy consumers, authoritative docs, and contract test. Record “none” explicitly when a column does not apply. For cross-layer capabilities, list checkpoint learned capability, model hook, handler, client, and backend execution separately; task or model identity is routing, not a capability axis.

## 2. Read the owning docs

| Change | Minimum sources |
| --- | --- |
| Model/runtime/inference config | `docs/configuration/index.md`, model/training pages, presets, CLI docs |
| Data capability or contract | `docs/data/index.md`, `docs/data/configuration.md`, `docs/development/add_data.md` |
| CLI command, option, or default | `docs/cli.md`, `cli/README.md`, task page, real `--help` |
| Checkpoint, manifest, status, or wire field | configuration, model/checkpoint, evaluation, deployment, recovery docs |
| Model or data capability | model index/family pages, `docs/development/add_model.md`, data index/configuration |
| Backend, client, simulator | closed-loop and deployment pages, `docs/development/add_simulator.md` |
| Training, loss, or evaluation behavior | runtime, losses, evaluation, and the task recipe |
| Agent operation flow | the matching `agents/skills/*` bundle and `enactive-cli` |

Read the selected pages as contracts, including adjacent exceptions.

## 3. Audit the final diff

After implementation, inspect `git diff --name-only` and `git diff`; search both the new term and the retired term across `README.md`, `docs/`, `cli/README.md`, and `agents/`. Compare the parser, validator, checkpoint writer/loader, registry, downstream client, and evaluation path with the matrix. Record intentional non-changes. When a backend transforms, clips, retimes, or quantizes an action before feeding it back, confirm that execution, artifacts, and model conditioning use the same committed value.

```bash
git diff --name-only
rg -n '<new-term>|<retired-term>' README.md docs cli/README.md agents
git diff --check
```

Replace the placeholders with terms from the actual change.

## 4. Verify the real entry point

For an operator selector, include the final assembled model and checkpoint reload in the
impact matrix. Observe the actual operator calls after all configuration hooks; verify
that changing a projection/precision/activation field cannot override an explicitly
selected backend. Document capability fallbacks with requested/executed identity and
their reason. Retired overloaded selectors need an explicit offline migration.

Choose the smallest sufficient checks:

```bash
enactive <command> --help
enactive config validate --model <model> --data <data> --runtime <runtime> --accelerate <accelerate>
enactive train <model> <data> --runtime <runtime> --accelerate <accelerate> --dry-run --print-cmd
uv run pytest -q <relevant-contract-tests>
uv run --only-group docs python docs/serve.py build --strict
```

Help proves parser availability; config validation and dry-run prove composition; contract tests prove structured behavior; the strict docs build proves publishability. They are complementary.

## Completion

The matrix is complete, the authoritative docs and root README are updated when applicable, `docs/cli.md` and `cli/README.md` are both checked for CLI changes, old terminology is explained or removed, relevant contracts pass, and the final report names public surfaces, documentation, verification, and deliberate limitations.
