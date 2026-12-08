## Summary

<!-- Describe the behavior and ownership boundary changed by this PR. -->

## Verification

<!-- List the exact config validation, dry-run, tests, and docs build commands run. -->

## Public Surface Change

Choose one:

- [ ] This PR does not change public config/presets, CLI, checkpoint/status/wire fields, capabilities, or user-visible train/eval/online/deployment behavior.
- [ ] This PR changes a public surface and completed `enactive-docs/references/public_surface_change.md`.

When the second option applies:

- [ ] The final impact matrix covers owners, consumers, authoritative docs, contract tests, and intentionally unchanged limitations.
- [ ] CLI changes were checked against real `--help`, `docs/cli.md`, `cli/README.md`, and the owning task page.
- [ ] New symbols and retired/stale behavior were searched across `README.md`, `docs/`, `cli/README.md`, and `agents/`.
- [ ] Relevant contract tests and `uv run --only-group docs python docs/serve.py build --strict` pass.
