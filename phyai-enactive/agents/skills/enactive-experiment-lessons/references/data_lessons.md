# Data and action lessons

## Canonical action

Mixed sources must share one canonical action and token space. Reconstruct the trajectory or path before extracting actions, align by spatial progress or local path length rather than raw timestamps, and compute normalization from the post-transform action. Training and inference must load the same metadata and statistics.

Minti dense trajectories and Seg-CE keypose/action records have different raw granularity. Without canonical alignment, models can under-shoot, over-shoot, or learn incompatible length scales.

## Checkpoint metadata

For a stats or configuration mismatch, inspect checkpoint-local `vla_metadata.json`, `checkpoint_manifest.json`, `normalization.json`, tokenizer assets, and canonical action settings before changing global data code. A one-off checkpoint fix belongs in an explicit migration or resolved config, not in a dataset-wide special case.
