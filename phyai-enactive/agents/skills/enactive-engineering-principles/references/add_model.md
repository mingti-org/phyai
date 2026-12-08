# Adding a model family

Use this reference only for a real new Enactive family. A new VLM, memory, action head, or tokenizer belongs in its component owner and should not copy a model family.

## Required surface

```text
enactive/modeling/models/<family>/{__init__.py,config.py,model.py,runtime.py,init_export.py}
scripts/configs/models/<family>__<variant>.yaml
docs/architecture/models/<family>.md
tools/<source>/convert_checkpoint.py       # optional import boundary
tools/<source>/check_<family>_parity.py   # optional parity
```

Add the family to the registry, bootstrap/export path, shared trainer integration, docs, and any necessary CLI preset. Keep data builders, DataLoaders, evaluation, and simulators outside the model.

## Contracts

- Extend `EnactiveConfig` and keep model-only fields in the family config. `config.json` contains structure and inference-load fields, never data paths, batch size, loss weights, or norm statistics.
- Extend `EnactiveBase`; implement the public `get_action(...)` contract and the family runtime hook needed for canonical sample-to-tensor formatting.
- `forward()` accepts the shared VLA batch and returns `loss` plus optional named sublosses.
- Reuse `VLACoTrainer`, shared checkpoint code, and common inference. If required behavior is missing, extend the shared contract and its owner; do not create a family-specific trainer or parallel training loop.
- Store prompt recipes, data adapters, and client execution in their owners.
- Checkpoints are self-contained and use source-neutral canonical identities. Use an explicit offline migration for retired namespaces; do not add permanent loader aliases.

## Verification

```bash
uv run python -m py_compile enactive/modeling/models/<family>/config.py enactive/modeling/models/<family>/model.py enactive/modeling/models/<family>/init_export.py
uv run python -m cli config resolve model <preset>
uv run python -m cli train <preset> --auto --gpu-profile safe --dry-run --print-cmd
```

Also verify exporter creation, save/reload, `load_enactive_model(path)`, output shapes, registry discovery, and any source parity test. Read the current `docs/development/add_model.md` before implementation.
