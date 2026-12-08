# Enactive Troubleshooting

## `enactive` Command Not Found

Use:

```bash
uv run python -m cli <command>
```

## Old Path Fails

Do not recreate old symlinks. Use new paths:

- `scripts/configs/data`
- `scripts/configs/models`
- `scripts/configs/runtime`
- `scripts/configs/prompts`
- `scripts/entrypoints`
- `scripts/entrypoints/{train,eval}`

## OOM or Low GPU Utilization

Start with:

```bash
uv run python -m cli gpu --model default --profile safe
```

Then preview:

```bash
uv run python -m cli train --runtime default --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
```

Use profile-based selection before manually editing accelerate YAML.

## Metadata / Post-Transform Mismatch

Check whether checkpoint-local `vla_metadata.json`, `checkpoint_manifest.json`, `normalization.json`,
and canonical-action settings match the explicitly supplied runtime data config. Checkpoints never contain
dataset configuration, and tools must not infer it from repository defaults.

For navigation training artifacts, require
`checkpoint_manifest.json.runtime.canonical_history_target_path_length_m` to be either a positive finite
distance or explicit `null`. A missing field is an invalid historical artifact, not permission to fall back
to fixed-key history. After confirming the original training-time distance from its config and logs, repair
only the missing manifest fact with:

```bash
enactive ckpt repair-canonical-history <checkpoint> --target-path-length-m 1.5
enactive ckpt validate <checkpoint>
```

Never infer the repair value from the current repository defaults or overwrite an existing conflicting value.

## Docs Build

```bash
uv run --only-group docs python docs/serve.py build --strict
```

Output goes to `outputs/docs/site/`.
