# Development documentation route

Start with `docs/development/index.md`, `docs/development/directory_layout.md`, and `docs/development/code_map.md`. Use the extension-point table to identify the owner before adding a configuration or runtime path.

- Model or shared component: `docs/development/add_model.md` or `add_component.md`.
- Dataset adapter: `docs/development/add_data.md` and `docs/data/index.md`.
- Prompt: `docs/development/add_prompt.md` and `docs/action_context/prompt.md`.
- High Policy: `docs/development/add_high_policy.md` and `docs/architecture/high_policy/index.md`.
- Simulator or DAgger: `docs/development/add_simulator.md`, `docs/closed_loop/simulator.md`, and `docs/closed_loop/dagger.md`.
- CLI command: `docs/development/add_cli.md` and `docs/cli.md`.

Finish with `docs/development/ci.md`, the relevant contract checks, and the strict documentation build. A new model must update config, registry, exporter, trainer integration, documentation, and any necessary CLI preset. A new backend, adapter, prompt, or simulator should extend its owner rather than copy a model family or main pipeline.
