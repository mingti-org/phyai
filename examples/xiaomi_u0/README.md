# Xiaomi U0 image, scene and video generation

Generate an image from text, edit a reference image, generate a multi-view robot scene, transfer depth observations to RGB, or predict a robot video. PhyAI runs U0 with BF16 and FlashInfer paged attention. The native Emu3.5 encoder and decoder use the released FP32 weights.

You need one CUDA GPU, the repository runtime, and two local checkpoints:

- `Xiaomi-Robotics-U0-4B` for image tasks or `Xiaomi-Robotics-U0-4B-Sequence` for Video Gen. Both contain model weights, `config.json`, `unis.tiktoken`, and `unis_vision_tokens.txt`.
- `Emu3.5-VisionTokenizer`, containing model weights and `config.json`.

See the [text-to-image guide](../../docs/models/xiaomi-u0/text-to-image.mdx) or the [image editing guide](../../docs/models/xiaomi-u0/image-editing.mdx) for checkpoint setup and output files.

## Install

From the repository root:

```bash
uv lock
uv sync --locked
```

`phyai-utils-tools` installs `tiktoken` as a regular dependency. If you already have a working environment, preview the install plan with `uv sync --locked --dry-run`.

## Generate an image

Check GPU availability with `nvidia-smi`, then run:

```bash
PHYAI_FLASHINFER_WORKSPACE_BYTES=536870912 \
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B \
  --vision-tokenizer-dir /path/to/Emu3.5-VisionTokenizer \
  --prompt "A studio photograph of a ceramic teapot on a wooden table." \
  --output-dir ./outputs/u0-teapot \
  --seed 42 \
  --max-new-tokens 4169
```

The 512 MiB FlashInfer workspace is needed when planning the full sequence; the default 128 MiB workspace is too small for this configuration. The workspace uses GPU memory alongside the model and KV caches.

Use an empty output directory. The script saves the generated tokens to `generated_ids.npy` and the decoded image to `image.png`. It also saves the input tokens and records the stop reason, token count, image size, and timings in `generation.json`. It closes the AR engine before loading the image decoder to release GPU memory between stages.

To inspect prompt tokenization without loading either model:

```bash
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B \
  --prompt "A compact industrial inspection camera on a brushed steel workbench, precise studio lighting." \
  --output-dir ./outputs/u0-prepare \
  --prepare-only
```

## Edit a reference image

Pass one image with `--reference-image` and describe the edit in `--prompt`. Use a 1 GiB FlashInfer workspace for this example.

```bash
PHYAI_FLASHINFER_WORKSPACE_BYTES=1073741824 \
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B \
  --vision-tokenizer-dir /path/to/Emu3.5-VisionTokenizer \
  --reference-image docs/images/models/xiaomi-u0/teapot-stoneware-reference.png \
  --prompt "Give the ceramic teapot a speckled stoneware glaze while keeping its shape and the wooden table." \
  --output-dir ./outputs/u0-stoneware \
  --seed 42
```

Open `outputs/u0-stoneware/image.png`. The output directory also contains `reference_codes.npy` and the two prompt token arrays. With `--reference-image`, `--prepare-only` still loads the vision encoder to produce these files.

| 4:3 reference | Edited result |
| --- | --- |
| ![Cream ceramic teapot on a wooden table](../../docs/images/models/xiaomi-u0/teapot-stoneware-reference.png) | ![Speckled stoneware teapot filling more of the square frame](../../docs/images/models/xiaomi-u0/teapot-stoneware-result.png) |

## Generate a robot scene

Pass `--task scene-gen` and describe the robot workspace, objects, lighting, and background. The prompt requests one RGB image with one full-size view above two half-size views. The model determines the output dimensions.

```bash
PHYAI_FLASHINFER_WORKSPACE_BYTES=1073741824 \
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B \
  --vision-tokenizer-dir /path/to/Emu3.5-VisionTokenizer \
  --task scene-gen \
  --robot-arm-type "AgiBot G1" \
  --prompt "Workspace: A wooden workbench. Objects: A red mug to the left of a blue tray. Lighting: Soft overhead light. Background: White shelves with clear storage bins." \
  --output-dir ./outputs/u0-scene \
  --seed 42
```

Open `outputs/u0-scene/image.png` for the composite image. In `generation.json`, `image_end` indicates that generation reached the end of the image and `image_grid_shape` gives the token grid height and width. Scene Gen defaults to an 8192-token budget. Larger grids may need a higher `--max-new-tokens` setting and more GPU memory. Use `--prepare-only` to save the two prompts as token arrays without loading the model.

## Transfer a multi-view observation to RGB

See the [Transfer guide](../../docs/models/xiaomi-u0/transfer.mdx) for the Thor examples and the complete RGB input command.

Pass `--task transfer` and a single horizontal triptych of inverse-depth maps with brighter pixels for nearer surfaces. The scene description and `--image-style real` or `--image-style simulator` control the appearance. Use the [official towel depth triptych](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U0/blob/main/inference/examples/assets/transfer/towel_depth_triptych.png) to try the example.

```bash
PHYAI_FLASHINFER_WORKSPACE_BYTES=1073741824 \
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B \
  --vision-tokenizer-dir /path/to/Emu3.5-VisionTokenizer \
  --task transfer \
  --reference-image /path/to/towel_depth_triptych.png \
  --prompt "Workspace: A polished black granite slab. A robotic arm grips a beige towel, with a brown woven basket to the left. Lighting: Soft overhead light." \
  --output-dir ./outputs/u0-transfer
```

The output `image.png` contains the RGB views on a single horizontal canvas. `generation.json` records the generated grid size and the `image_end` stop reason. The example defaults to 8192 generation tokens to limit KV cache allocation. Increase `--max-new-tokens` if generation reaches the limit before completing the image.

For a horizontal RGB triptych, install the [optional Depth Anything 3 dependencies](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U0/blob/main/inference/README.md#rgb-transfer-depth-setup-optional) into the PhyAI environment and add `--input-image-type rgb`. Use `uv run --no-sync` to keep those extra packages available. The default DA3 checkpoint is `depth-anything/DA3-LARGE-1.1`. Pass `--da3-model-path` to use a local copy. Both input types use the native vision encoder, including with `--prepare-only`.

## Predict a robot video from one observation

See the [Video Gen guide](../../docs/models/xiaomi-u0/video-generation.mdx) for the official prompt and Thor example.

Use the [U0-4B-Sequence checkpoint](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U0-4B-Sequence), the same Emu3.5 vision tokenizer as the image tasks, and FFmpeg with the `libx264` encoder on `PATH`. Pass one initial RGB observation with width and height divisible by 16. The [official video example](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U0/blob/main/inference/examples/assets/interleave/video/input_000.png) uses a 592 × 448 frame.

```bash
PHYAI_FLASHINFER_WORKSPACE_BYTES=1073741824 \
uv run --locked python examples/xiaomi_u0/run_xiaomi_u0.py \
  --checkpoint-dir /path/to/Xiaomi-Robotics-U0-4B-Sequence \
  --vision-tokenizer-dir /path/to/Emu3.5-VisionTokenizer \
  --task interleave_video \
  --reference-image /path/to/input_000.png \
  --robot-arm-type aloha-agilex \
  --prompt "Lift the long thin bottle from the table upright." \
  --output-dir ./outputs/u0-video \
  --seed 42
```

Open `video.mp4` for the initial observation followed by predicted frames at 1 FPS. `frames/` contains the PNGs in playback order. `generation.json` records the generated frame count and whether the model reached EOS after a complete sequence. If the token limit is reached first, only complete frames are exported. The default 5357-token budget covers five frames at the example grid size plus the sequence trailer. Use `--max-new-tokens` for larger frames or longer outputs. `--prepare-only` saves the input tokens, reference codes and unconditional RoPE positions without running the autoregressive model or FFmpeg.

## Text-to-image examples

These images were generated on Thor with seed 42, using FlashInfer and the native PhyAI decoder.

### Ceramic teapot

Prompt: A studio photograph of a ceramic teapot on a wooden table.

![Ceramic teapot](../../docs/images/models/xiaomi-u0/teapot-native.png)

### Inspection camera

Prompt: A compact industrial inspection camera on a brushed steel workbench, precise studio lighting.

![Inspection camera](../../docs/images/models/xiaomi-u0/camera-native.png)

### Robotic gripper

Prompt: A robotic gripper holding a small metal component on an assembly line, realistic industrial photography.

![Robotic gripper](../../docs/images/models/xiaomi-u0/gripper-native.png)

To reproduce the camera or gripper, use its prompt in the generation command above and choose a new `--output-dir`.

## Supported configuration

The example processes one request on one GPU with CUDA Graph disabled. T2I and X2I generate a fixed 64 × 64 output code grid with no-text classifier-free guidance at scale 3. X2I and Transfer include the reference in both guidance branches. Scene Gen and Transfer sample the output dimensions and use guidance scales of 2 and 3 respectively.

## Validation

On Thor, the native decoder passed a numerical comparison with the released decoder for one saved code grid. Each of the three prompts above produced a 1024 × 1024 image with seed 42, using FlashInfer and the native decoder.

The 4:3 edit and a text-to-image regression both reached EOS after 4169 generated tokens on Thor. The edit encoded the reference as a 55 × 74 grid and saved a 1024 × 1024 RGB result.

On Jetson Thor, Xiaomi's official towel depth triptych reached `image_end` after 4152 generated tokens and produced a 1776 × 592 RGB PNG with seed 42. Using that RGB triptych as input, DA3 generated inverse-depth maps for all three views. The subsequent RGB Transfer run also reached `image_end` after 4152 tokens and saved a 1776 × 592 RGB PNG.

On Jetson Thor, U0-4B-Sequence reached `eos` after 5357 generated tokens with seed 42, using FlashInfer and the native vision tokenizer. The 592 × 448 H.264 MP4 contained the initial observation and five predicted frames at 1 FPS. In the final prediction, the gripper held the green bottle nearly upright.

See the [full guide](../../docs/models/xiaomi-u0/text-to-image.mdx#validation) for a validation summary and links to the comparison results.
