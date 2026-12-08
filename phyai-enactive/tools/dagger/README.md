# DAgger Collection and Training

This directory contains scripts that operate on simulator-neutral DAgger
records produced by `enactive.data.dagger`.

## Collection

`enactive/runtime/inference/navigation/handler.py` owns navigation inference. DAgger collection is delegated to
`enactive.data.dagger.DaggerCollector`, so simulator-specific code only needs to provide
a `SimulatorObservation`.

Useful environment variables:

- `ENACTIVE_DAGGER_COLLECT=1`: enable collection.
- `ENACTIVE_DAGGER_DIR=<path>`: output directory. Relative paths are resolved under
  the simulator debug directory.
- `ENACTIVE_DAGGER_EVERY_N=1`: collect every N simulator steps.
- `ENACTIVE_DAGGER_NEAR_GOAL_M=1.0`: near-goal stop correction threshold.
- `ENACTIVE_DAGGER_RECOVERY_AFTER_BAD_STEPS=3`: require this many consecutive
  wall-hit/sliding Habitat steps before emitting a recovery correction.
- `ENACTIVE_DAGGER_RECOVERY_TURN_ACTION=2`: turn direction used by the recovery
  teacher.
- `ENACTIVE_DAGGER_RECOVERY_TURN_STEPS=12`: number of 15 degree turn steps, so the
  default is a 180 degree turn.
- `ENACTIVE_DAGGER_RECOVERY_BACKTRACK_STEPS=3`: number of forward steps after the
  180 degree turn, which moves the agent back along the opposite direction.
- `ENACTIVE_DAGGER_DATASET_FORMAT=auto|both|jsonl|map|sharded`:
  write execution-specific views next to the canonical JSONL.
- `ENACTIVE_DAGGER_DEMO_DATASET=<path>`: optional demonstration dataset config/root
  used when `ENACTIVE_DAGGER_DATASET_FORMAT=auto`.

The canonical records are written to:

- `<dagger_dir>/all_samples.jsonl`
- `<dagger_dir>/records/all_samples.jsonl`

Execution views are written to:

- `<dagger_dir>/formats/map/`
- `<dagger_dir>/formats/sharded/`

The views are lightweight manifests over the canonical samples/images.  Full
LeRobot materialization should be a separate offline conversion step, not part
of the simulator loop.

## Merge

Merge parallel shard outputs before training:

```bash
python tools/dagger/merge_dagger_samples.py \
  --input outputs/dagger/<collection> \
  --output outputs/dagger/<collection>/merged
```

## Visualization

Render a top-down animated trajectory from a DAgger collection or JSONL:

```bash
python tools/dagger/visualize_dagger_trajectory.py \
  outputs/dagger/<collection> \
  --episode-id 10_sub0 \
  --output outputs/dagger/<collection>/trajectory_10_sub0.gif
```

Use `--list-episodes` to inspect available episode ids. The animation shows the
agent position over time, current heading, optional student/teacher action
endpoint arrows, and the Habitat `reference_path` when the matching subtasks
JSON is available. Pass `--no-gt` to hide the reference path.

## Training

DAgger samples should be mixed into the normal VLA training pipeline, not trained
with a separate correction-only objective.  Add a `dagger_jsonl` entry to the
trajectory data config and launch `scripts/entrypoints/train/train_enactive.sh` from the checkpoint being
improved:

```bash
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/gr00t__seg_ce_r2r_rxr_dagger__h16.yaml \
RESUME_CHECKPOINT=output/<run>/checkpoint-34300 \
OUTPUT_DIR=output/<dagger-run> \
bash scripts/entrypoints/train/train_enactive.sh
```

The unattended round scripts also require an external data config. Set
`BASE_DATA_CONFIG=/path/to/data.yaml` when launching them; they intentionally do
not search inside the checkpoint or fall back to a repository preset.
