# OpenDM import tools

This directory is an offline import boundary. OpenDM source names and tensor
names are accepted here, but they are not Enactive model families, backend
names, checkpoint identities, or runtime dependencies.

Import a local composite checkpoint as a self-contained layerwise action-flow initialization checkpoint:

```bash
enactive tool run opendm/convert_dm05_to_pi.py -- \
  --dm05-checkpoint /path/to/DM05 \
  --output-dir output/policy-init-layerwise-gemma3
```

在具备 CUDA、BF16 和 `flash_attn` 的机器上，若要固定官方标准 PyTorch
推理的 attention 组合，显式使用：

```bash
enactive tool run opendm/convert_dm05_to_pi.py -- \
  --dm05-checkpoint /path/to/DM05 \
  --output-dir output/policy-init-layerwise-gemma3 \
  --mot-attention '{"numerics":"scaled_dot_product","backend":"torch_sdpa"}' \
  --vision-attention '{"numerics":"provider_default","backend":"flash_attention_2"}'
```

转换出的 checkpoint 配合
`enactive_layerwise__gemma3_action_native_und_state.yaml` 使用；训练 runtime
选择 `compute_precision: bf16` 和 `parameter_precision: bf16`，推理 runtime 选择
`compute_precision: bf16`，参数 dtype 则由导入 checkpoint 固化。

导入器把 OpenDM 的结构拆成现有 layerwise action-flow 配置的组合：`model_type=layerwise`、`generator_core=action_flow`、Gemma3 backend、`state_input_mode=und`、
`adarms_layout=split_per_norm`、prefix text attention=`eager`、action suffix
`operators.mot_attention = scaled_dot_product / torch_sdpa`、
`operators.gelu = flax_tanh / torch_eager`、`operators.glu = activation_product / torch_eager`，以及共享 generator
`flow_matching_padding_mode=valid_only`。该 padding 模式在训练时 mask 混合后的无效动作维，并按每个样本的
有效元素数计算 loss；推理每个 ODE step 进入 action expert 前也使用同一 mask。
这些字段分别表达结构、VLM kernel、MoT kernel、参数布局和激活；prefix 先构造 KV cache，action suffix 再通过
self-attention 读取它，沿用 layerwise action-flow 的 prefix-KV/suffix-self-attention 信息路径，不需要来源专属 recipe。连续动作 projection/timestep
边界遵循 checkpoint 参数 dtype 和 runtime precision。OpenDM action expert 的 Triton suffix kernel 没有与
Enactive MoT selector 一一对应的 kernel 名称；这里保持共享 Pi-like KV/self-attention 的 dense-mask 语义，
而不是宣称 source-kernel parity。
需要固定 vision backend 时显式传入：

```bash
enactive tool run opendm/convert_dm05_to_pi.py -- \
  --dm05-checkpoint /path/to/DM05 \
  --output-dir output/policy-init-layerwise-gemma3 \
  --vision-attention '{"numerics":"provider_default","backend":"flash_attention_2"}'
```

`--vision-attention` 写入目标 checkpoint 的 `operators.vision_attention`；它不是
`operators.mot_attention`，也不意味着 action-flow 的 MoT dense-mask 路径会使用 FA2。

The converter maps the embedded Gemma3 VLM to `understander.*`, maps the
layer-compatible action expert to `generator.flow_model.*`, copies the Gemma3
processor through the normal Enactive save path, and publishes:

```text
model_type: layerwise
generator_core: action_flow
understander_backend: gemma3
```

The official checkpoint uses a 2560/10240 Gemma3 language stack and a smaller
1024/4096 action expert. The importer reads the generator widths from
`action_config`; it only requires the layer count, attention heads, head
dimension, hybrid layer layout, and RoPE contract needed for prefix-KV reuse to
match the language stack. `chunk_size` becomes both the layerwise config and manifest
`action_horizon` (or the explicit `--action-horizon` value), so conflicting
metadata is rejected by normal checkpoint validation.

The source's Transformers 5 tokenizer metadata is normalized while loading and
the target archives a reloadable Gemma3 processor (`tokenizer.json`, tokenizer
config, image processor config, chat template, and processor config). This
Gemma3 path does not create `policy_tokenizer.model`: that SentencePiece
sidecar belongs to the PaliGemma/OpenPI manual π₀.₅ input contract. Training
from the converted Gemma3 checkpoint consumes its checkpoint-local HF
processor and does not need a separate policy-tokenizer argument.

The importer selects the source-neutral `cobot_joint_state_3view.py` recipe for
the released 14-D Aloha-layout input: Robot, overall speed, task, labeled
Head/Left wrist/Right wrist images, and 14 normalized state bins. The source
wrapper marker is consumed only while validating the import. It is
not copied into the target `config.json`. The converted checkpoint enters the
normal Enactive training path through
`scripts/configs/models/enactive_layerwise__gemma3_action_native_und_state.yaml`;
the separate
`gen_state` preset is a native Enactive variant and is not the source action
expert's state-token contract.

The imported generic configuration composition matches the official DM05 standard-PyTorch
attention/numeric boundaries at the realization level. It uses the same prefix-KV to suffix-self-attention path as other layerwise action-flow configurations. This import does not claim source server parity. The selected robot/control profile, image preprocessing, action representation, and dataset-derived normalization must still be validated before publishing an eval/server-ready policy checkpoint.

Run the isolated tiny training-step lockstep against a clean checkout pinned to
official commit `c4762fed95e430bf14e86beed73166b8dd18b094` and an environment
with Torch 2.11 / Transformers 5.3:

```bash
python tools/opendm/check_dm05_train_step_parity.py \
  --official-root /path/to/opendm \
  --official-python /path/to/opendm/.venv/bin/python
```

The runner uses separate official and Enactive Python processes and compares a
fixed, pre-tokenized, text-only FP32 batch through prefix/suffix masks, velocity,
per-sample loss, and selected gradients. It does not cover the image processor,
optimizer/EMA, BF16/CUDA, real released weights, FSDP, or distributed checkpoint
save/reload. The committed CPU CI golden under
`tools/ci/fixtures/opendm_dm05_train_step_v1/` was generated by the same runner.
