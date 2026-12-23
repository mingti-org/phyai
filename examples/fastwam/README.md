# FastWAM

Predict one action chunk with [run_fastwam.py](run_fastwam.py) on one CUDA GPU. The first-frame policy encodes the camera views once and reuses the video attention keys and values for every action step. The PhyAI plugin runs without the upstream training repository.

[Inference guide](../../docs/models/fastwam/inference.mdx) · [中文推理指南](../../docs/zh/models/fastwam/inference.mdx)

## Prepare a LIBERO observation

Follow the [source installation instructions](../../README.md#installation) and run the commands from the repository root. The examples use Wan2.2-TI2V-5B and local files. Replace the paths and example state with values from the same observation.

- Put the Wan2.2 TI2V VAE weights at `checkpoints/Wan2.2_VAE.pth`. Use a **trained policy checkpoint** in addition to the VAE. The base video model alone has no trained action head.
- Supply upright RGB images in front, wrist order and eight state values. The processor resizes the two views to 224 × 224 each and joins them horizontally.
- Supply a prompt cache for the policy. Each `.pt` file contains a dictionary with `context` shaped `[tokens, 4096]` and an optional boolean `context_mask` or `mask` shaped `[tokens]`. Don't add a batch dimension.
- To use a new instruction, replace `--text-cache` and its path with `--instruction "pick up the mug"`, `--tokenizer` pointing to the tokenizer directory, and `--text-encoder` pointing to the Wan UMT5 weights. The processor adds the task prompt template.

## Run the first-frame policy

Use the first-frame checkpoint and its matching statistics from [yuanty/fastwam](https://huggingface.co/yuanty/fastwam).

```bash
uv run python examples/fastwam/run_fastwam.py \
  --checkpoint checkpoints/fastwam/libero_uncond_2cam224.pt \
  --stats checkpoints/fastwam/libero_uncond_2cam224_dataset_stats.json \
  --vae checkpoints/Wan2.2_VAE.pth \
  --images inputs/front.png inputs/wrist.png \
  --state 0.12 -0.05 0.21 0 0 0 0.03 0.03 \
  --text-cache inputs/fastwam.pt --steps 8 --seed 42 \
  --output fastwam-actions.pt
```

For an Optional-IDM checkpoint, pass `--config` with a JSON file containing `{"mode": "optional_idm"}`. The default IDM path generates video latents before predicting actions. Add `--action-infer-mode first_frame` to skip video generation with the same weights.

## Read the result

The CLI saves a CPU `float32` tensor, not a dictionary. With the LIBERO defaults, each row is one seven-dimensional action. `--stats` normalizes the input state and converts the output back to the dataset's action units. Omit it only if your state is already normalized and you want normalized actions.

```python
import torch

actions = torch.load("fastwam-actions.pt", map_location="cpu", weights_only=True)
assert actions.shape == (32, 7) and torch.isfinite(actions).all()
```

For RoboTwin, use `--benchmark robotwin`, a matching checkpoint and stats, three images in head, left wrist, right wrist order, and 14 state values. The default action shape is `[32, 14]`. If you pass a JSON config, set `action_dim` and `proprio_dim` to `14` in that file. The CLI only infers these dimensions when you omit `--config`.
