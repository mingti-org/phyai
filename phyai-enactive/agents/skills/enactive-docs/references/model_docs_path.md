# Model documentation route

Start with `docs/architecture/models/index.md#external-model-correspondence` when a configuration or checkpoint appears to come from an external model. Distinguish a complete architecture/weight import, a component source, and an Enactive composition. Do not infer identity from a VLM name, YAML filename, or checkpoint directory.

## Canonical families

- Layerwise action flow: `docs/architecture/models/layerwise_action_flow.md`, then `docs/architecture/visual_memory.md` and `docs/architecture/state_input.md`.
- Layerwise video-action flow: `docs/architecture/models/layerwise_video_action_flow.md`.
- Conditioned: `docs/architecture/models/conditioned.md`, then `docs/training/runtime.md` and `docs/training/distributed.md`.
- Generator: `docs/architecture/models/generator.md`.
- Understander or tokenizer-driven action prediction: use the model index and the selected component pages.

For geometry or VGGT work, also read `docs/architecture/geometry_memory.md`. For native/video history or navigation failure analysis, read `docs/architecture/visual_memory.md`.

## Inputs and actions

For context mixing, prompt, summary, or action-token changes, read:

```text
docs/action_context/index.md
docs/action_context/prompt.md
docs/action_context/summary.md
docs/architecture/components/action_tokenizer.md
```

A generator must not consume training-only labels. Current canonical runtime identities are `layerwise`, `conditioned`, `generator`, `understander`, and diagnostic `tiny`; historical source names are migration evidence, not runtime selectors.
