# Xiaomi Robotics U1 ScanAR

These four examples were generated with the released 34B ScanAR checkpoint. Install the workspace with `uv sync --frozen`, then run the commands in Bash from the repository root with one CUDA GPU. The runner uses BF16 weights and FlashInfer paged attention. The separate Emu3.5 tokenizer encodes and decodes images in FP32. See the [PhyAI model card](../../docs/models/xiaomi-u1/inference.mdx).

Set the paths to your local [U1 ScanAR checkpoint](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U1-ScanAR) and [Emu3.5 vision tokenizer](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer). The following function runs the same CLI for each task.

```bash
export U1_CHECKPOINT=/path/to/Xiaomi-Robotics-U1-ScanAR
export U1_VISION_TOKENIZER=/path/to/Emu3.5-VisionTokenizer

u1() {
  uv run --no-sync python examples/xiaomi_u1/run_xiaomi_u1.py \
    --checkpoint-dir "$U1_CHECKPOINT" \
    --vision-tokenizer-dir "$U1_VISION_TOKENIZER" "$@"
}
```

Each run writes one PNG per view. The gallery contains lossless WebP copies of those outputs. The default 32,768-slot cache uses 16 GiB in addition to the model weights. For a shorter request, `--capacity 8192` reduces that cache to 4 GiB. The prompt and all output views must fit within the chosen capacity.

## Edit three camera views

> Change the lighting to cold blue moonlight.

| | Head | Left wrist | Right wrist |
| --- | --- | --- | --- |
| Input | ![Original head view](assets/input-head.jpg) | ![Original left wrist view](assets/input-left-wrist.jpg) | ![Original right wrist view](assets/input-right-wrist.jpg) |
| Output | ![Head view under blue light](assets/moonlight-head.webp) | ![Left wrist view under blue light](assets/moonlight-left-wrist.webp) | ![Right wrist view under blue light](assets/moonlight-right-wrist.webp) |

```bash
u1 --task scene_edit \
  --images examples/xiaomi_u1/assets/input-{head,left-wrist,right-wrist}.jpg \
  --prompt 'Change the lighting to cold blue moonlight.' \
  --seed 0 --output-dir outputs/u1/moonlight
```

The three input photographs come from [Xiaomi Robotics' example assets](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U1/tree/47cac37fb9df1d219e2dfaa6d4445a429737bd32/examples/assets). They are distributed under the [upstream Apache 2.0 license](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U1/blob/47cac37fb9df1d219e2dfaa6d4445a429737bd32/LICENSE).

## Generate a scene from robot state

The prompt has four lines. The [AgiBot G1 pose](assets/agibot-g1-pose.json) specifies the positions, orientations and gripper openings of both arms. It is the released `agibot_02` pose selected by seed 42.

```bash
u1 --task scene_gen --arm-type 'AgiBot G1' \
  --proprio-json examples/xiaomi_u1/assets/agibot-g1-pose.json \
  --prompt 'Workspace: A light wooden table.
Objects: A red bowl sits in the center of the table.
Lighting: Warm overhead light.
Background: A plain white wall.' \
  --seed 42 --output-dir outputs/u1/red-bowl
```

| Head | Left wrist | Right wrist |
| --- | --- | --- |
| ![Generated head view of the workspace](assets/scene-head.webp) | ![Generated left wrist view](assets/scene-left-wrist.webp) | ![Generated right wrist view](assets/scene-right-wrist.webp) |

## Generate an image from text

```bash
u1 --task t2i --prompt 'A red apple on a wooden table.' \
  --aspect-ratio 4:3 --image-area 262144 \
  --seed 0 --output-dir outputs/u1/apple
```

![A red apple on a wooden table, generated at 576 by 432 pixels](assets/apple.webp)

## Edit one image

```bash
u1 --task x2i --images examples/xiaomi_u1/assets/input-head.jpg \
  --prompt 'Change the lighting to warm golden sunlight.' \
  --seed 0 --output-dir outputs/u1/golden-light
```

| Input | Output |
| --- | --- |
| ![Original head camera image](assets/input-head.jpg) | ![Head camera view in warm golden light](assets/golden-light.webp) |
