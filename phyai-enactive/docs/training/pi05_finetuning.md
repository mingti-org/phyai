# Pi0.5 微调

本文说明如何用统一训练入口微调 layerwise action-flow 的 Pi0.5 结构。重点不是某个数据集或某台机器，而是让
Model、Data、Runtime 和 Accelerate 四份配置各自只拥有自己的合同，并在启动前完成联合校验。

如果尚不熟悉配置 scope，先读[配置体系](../configuration/index.md)；action-flow 内部结构和`scaled_dot_product / torch_sdpa` 与 `qk_softmax_fp32 / torch_eager` 的差异见[layerwise action-flow](../architecture/models/layerwise_action_flow.md)。完整配置与公开具身模型的对应关系统一见[外部模型对应表](../architecture/models/index.md#external-model-correspondence)。本文的 SDPA/PyTorch GELU、VideoViT、subtask 和 RTC 组合是微调或扩展配方；不能仅凭文件名把它们标为官方 π₀.₅ base、官方 LIBERO 权重或官方训练复现。

## 四份配置分别负责什么

| 配置 | 负责 | Pi0.5 微调必须确认 | 不负责 |
|---|---|---|---|
| Model | 模型结构、算子与训练 attention 执行方式 | `action_dim`、VLM backend、state 输入位置、MoT attention、GELU、GLU、visual memory | Horizon、权重来源、数据路径、学习率、GPU 数、trained RTC 训练选择 |
| Data | 原始数据和物理/canonical action 语义 | `action_horizon`、`trajectory_representation`、图像视角、joint/action 字段与有效维度 | attention、dtype、optimizer、trained RTC 训练选择 |
| Runtime | 训练策略和产物合同 | compute/parameter/optimizer precision、objectives、全局 batch、optimizer/scheduler、epoch、Prompt、`rtc_training_max_delay_steps`、`online_policy_contract` | Horizon、GPU 拓扑、数据路径 |
| Accelerate | 分布式启动拓扑 | 进程数、FSDP/DDP/DeepSpeed、非模型 FSDP 行为变体 | batch、梯度累积、clip、precision、模型数学、wrap class |

四份配置不是四套训练实现。它们联合校验后进入同一个 `train_builder.py -> VLACoTrainer` 主链。

对新的 Pi0.5 joint-position 实验，推荐把 trained-prefix RTC 一起训练并在推理时显式启用。本文的主示例是
H50 `cot_fut_gen` 配方 `D=10`；action-only 的 D5 数值对齐示例使用 `D=5`。`D` 是本次 Runtime override，不是所有 Pi0.5 任务的固定默认值。

## 关键合同

### Model

| CLI 主别名 | 正式 CLI 入口（canonical entry） | 常见用途与算子 |
|---|---|---|
| `pi05` | `layerwise-paligemma-action-native-und-gelu-tanh-prefix-attention-scaled-dot-product` | 原生视觉高吞吐训练。语言前缀、MoT 和视觉均用 Torch SDPA，MLP 用 PyTorch 原生 tanh-GELU 和 Triton GLU。 |
| `pi05-openpi` | `layerwise-paligemma-action-native-und` | OpenPI 数值参考。LIBERO H10 的 20 步 CI golden 使用原生视觉、MoT Torch SDPA、Flax tanh-GELU 和 eager GLU。 |
| `pi05-rlinf` | `layerwise-paligemma-action-native-und-vision-packed-qkv` | RLinf 数值对照。使用 packed 视觉 QKV、erf-GELU 和 compiled GLU，训练执行方式为 `joint`。 |
| `pi05-video-vit` | `layerwise-paligemma-action-video-vit-und` | 用 VideoViT 编码视觉历史，使用 Flax tanh-GELU 一阶查表和 Triton GLU。 |

在训练命令的 Model 位置显式写 `pi05` 即选择常规 π₀.₅ 配方。项目的 Model `default` 指向 Qwen3-VL，`--runtime` 选择训练策略，`--init` 指定实际加载的权重。

### 八卡 Cross-Transfer H50 续训

在分配到的八张 H800 上运行以下命令。`CHECKPOINT` 指向原训练的 `checkpoint-6000`，`DATA_ROOT` 指向包含 `sim` 子目录的数据集根目录。

```bash
export ENACTIVE_SIM_DATA_ROOT="$DATA_ROOT/sim"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
enactive train pi05 scripts/configs/data/joint_position_15d__sim_cross_transfer_six_batches__h50.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate scripts/configs/runtime/accelerate/fsdp_shard_grad_g8_sharded_state.yaml \
  --nodes 1 --gpus-per-node 8 --resume "$CHECKPOINT" \
  --set training.num_train_epochs=5 \
  --set 'runtime.gradient_checkpointing_prefix_skip_layers=[16]'
```

全局 batch 为 1088，每卡 136，使用 BF16 计算和归约、FP32 优化器状态、FSDP1 `SHARD_GRAD_OP`，CUDA Graph 采用关闭的默认值。2026-12-01 的 node14 作业 `21980` 用同一层重算策略在第 6005 至 6022 步测得 5.946 秒/步，峰值 PyTorch 预留显存为 62.81 GiB/卡。该作业使用当时的实验钩子，计时窗口不含周期 checkpoint 保存。

`pi05` 和 `pi05-openpi` 都能从同一份兼容的 OpenPI H50 转换 base 开始微调。2026-11-28 的 ManuFacet 三视角测试每路只取当前帧，8 张 H800、每卡 B64、全量梯度重算时，两者的总吞吐分别为 180.86 和 87.11 样本/秒。在另一组八卡、全局 batch 8 的配对训练中，两者训练 20 步后对官方 JAX 的动作 RMSE 分别为 0.016258 和 0.009105。[四份现行 YAML 与测量条件](../experiments/pi05-manufacet-2026-11-28/index.md#current-configs) · [各 batch 吞吐和显存图](../experiments/pi05-manufacet-2026-11-28/throughput.md) · [逐步训练与动作误差](../experiments/pi05-manufacet-2026-11-28/alignment.md)

复现历史 H50/RTC eager 训练时，从 `pi05-openpi` 对应的 `enactive_layerwise__paligemma_action_native_und_state.yaml` 出发，同时覆盖 MoT 算子和训练执行方式，见下方 D=5 示例。

- 训练命令的 `--init` 指向自包含的 layerwise action-flow Pi0.5 初始化 checkpoint；训练和部署不能在运行时借用外部
  OpenPI checkout。
- 从普通 PaliGemma 组件导出时，`ckpt export-init --vlm-path` 加载 understander 并新建 action expert。
  复用官方 π₀.₅ 权重时，以 `--init` 对应的源 checkpoint 和转换记录区分 base 与 LIBERO 微调权重。`source_format=openpi_pi05` 和 `policy_recipe=pi05_libero` 分别记录转换格式与输入 recipe。
- Model YAML 和文件名都不声明 Horizon；本次训练 Horizon 只读取 Data。
- `action_dim` 是模型张量容量。较短的真实关节向量由数据合同提供有效维度并 pad，不能把模型结构改成
  某个机器人的临时维数。
- `operators.mot_attention` 的 `scaled_dot_product / torch_sdpa` 使用 PyTorch SDPA。
  算子调试可覆盖为 `qk_softmax_fp32 / torch_eager` 或 `scaled_dot_product / flash_attention_2`。后者支持标准双向 prefix 的 varlen 训练，遇到任意 block mask 时回退到 SDPA。
- `pi05-openpi` 用 `flax_tanh / torch_eager` 逐步计算 GELU。`pi05` 使用 `tanh / torch_gelu`，
  并用 Triton 执行 GLU、RMSNorm、RoPE 和 gated residual。完整算子对照见[配置清单](../architecture/models/layerwise_action_flow.md#openpi-pi05-configs)。
  action-only 训练可选 `--runtime pi05-joint-position-bf16-reduce`（全局 batch 48）或 `--runtime pi05-joint-bf16-diagnostics`（`vla__pi05_joint_position_bf16_reduce_diagnostics.yaml`，BF16 梯度归约 + 扩展诊断 + 全局 batch 1088 / 8 卡每卡 136 + `workers=12` / `prefetch=1` + 每 1000 步保存）启用高吞吐训练。完整组合和旧 checkpoint 迁移见[算子配置](../configuration/index.md#operator-field-naming)。
- `state_input_mode` 和 `visual_memory.type` 会写入 checkpoint，推理从 checkpoint 恢复。

需要多相机历史时，可从 `pi05-video-vit` 和匹配 VideoViT 结构的初始化权重开始。要在同一 patch 上融合历史帧，在 `visual_memory` 下选择`type: video_vit`、`temporal_attn_mode: same_patch`、`temporal_weight_sharing: shared`、`temporal_placement: before_spatial`、`pose_dim: 0` 和 `history`。配置与限制见[视觉记忆](../architecture/visual_memory.md)。每路相机各自融合过去观测，prompt 仍保留当前三视角。历史默认按 timestamp 取样；Ebbinghaus、均匀或固定 stride 等选择仍写在同一 `history.sampling`。训练按 episode 数据行、在线按成功提交观测计数，使用按记录采样的策略时必须匹配两端记录频率。历史窗口只提供视觉输入，当前 state 仍通过所选状态输入路径提供；action-only 训练应保持有效的 action
gradient 路径，不要在缺少 LM/FAST 监督时仅因为来源文档称作 PI-MEM 就开启 knowledge insulation。这项工程能力不改变现有 runtime 默认值，也不声称完整复现外部模型或提高任务成功率。物理 history 使用 action-only 的推理合同；需要在线生成标签的 context mode 组合会在组装时拒绝，避免训练与部署使用不同的历史信息。原有不带该 history 的 `cot_fut_gen` 等配方保持可用。

### Data

关节位置数据应使用 `adapter: joint_position`，并显式声明动作参考系。最小结构是：

```yaml
action_horizon: 50
trajectory_representation: chunk_anchor

datasets:
  - adapter: joint_position
    path: datasets/<joint-task>
    image_views:
      base: <base-image-field>
      left_wrist: <left-wrist-image-field>
      right_wrist: <right-wrist-image-field>
```

关键点：

- Data 的 `action_horizon` 决定本次训练的 Horizon。H50 关节训练通过 `--init` 选择兼容的 H50 checkpoint，
  LIBERO H10 则选择 H10 checkpoint。启动前需核对 checkpoint 配置和已保存的轨迹归一化 buffer，其中 `traj_min`、`traj_max` 的第一维应与 Data 的 Horizon 相符。
  Runtime、Model 和 Accelerate 都不能声明 Horizon。
- `chunk_anchor` 不是逐步 delta。默认双臂合同中，未来手臂目标统一减去当前 observation state，夹爪保持
  绝对语义；在线 decoder 再用实时 state 还原绝对关节目标。
- 若数据不是默认的 `[6 arm delta, 1 gripper absolute] x 2` 布局，必须显式配置
  `delta_action_mask`，不能只按维数猜语义。
- 图像视角和 Prompt recipe 必须一致。训练使用三视角时，在线 client 也必须提供同名视角。
- normalization 由 post-transform 的有效 H-step target 计算；episode 尾部 padding 不进入统计。
- 单任务数据需要统一总体 Prompt 时，可在对应 source 设置 `instruction_override`。它只改变 user instruction；
  frame-level `task_index` 解析出的 semantic subtask/`cot` 保持不变。

完整字段见 [Data YAML 配置合同](../data/configuration.md)。

若训练 semantic subtask，LeRobot `meta/tasks.parquet` 必须包含帧级 `task_index` 对应的自然语言 label。`joint_position` adapter 将该 label 写入公共 `cot` 字段；这里有意复用 `cot` 这个跨模型 ABI 字段名，不要按字面理解成必须提供 chain-of-thought 推理文本。在 Pi0.5 joint-position recipe 中，`cot` 的语义就是当前 subtask label。episode metadata 的首个 `tasks` 文本作为总体 task instruction。`cot_fut_gen`期望 `cot` 提供比总体 instruction 更具体的当前阶段语义，例如 `grasp the left corner`、`align the cloth edge` 或 `fold the cloth toward the center`。如果数据只含 `fold the cloth` 一个
task label，则会退化成 `instruction == "fold the cloth"` 且 `cot == "fold the cloth"`；这只能说明缺少分阶段 subtask 标注，不应把它当成有效的 subtask 条件化数据。需要 subtask 实验时，应先在数据中补充多个 `task_index -> subtask` 标注，并让 frame-level `task_index` 随阶段变化。

### Runtime

Pi0.5 关节微调的拓扑无关 runtime 是：

```text
scripts/configs/runtime/vla__pi05_joint_position.yaml
```

这份 action-only 基线选择同一个 `openpi_pi05_subtask_context_3view.py` prompt，并显式写成`context_mix: {none: 1.0}`。mode 3 渲染出的文本仍是原来的 instruction-only 形式，例如`fold the cloth\n`；它不会监督 assistant label，不追加 FAST future Token，也不会扩展 action-token
vocab。对应 runtime 将 `objectives.language.weight` 设为 `0.0`，训练 loss 只来自连续 action。复现历史 H50 action-only、uniform `D=5` 的 trained-RTC 运行时，把 `INIT_CHECKPOINT` 设为兼容的 H50 权重。两个 Model 覆盖恢复 eager MoT 和 `split` 执行，Runtime 覆盖选择训练前缀长度。

```bash
enactive train pi05-openpi scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml \
  --init "$INIT_CHECKPOINT" --runtime pi05-joint-position --accelerate fsdp-limit-all-gathers-g8 \
  --set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' \
  --set model.training_attention_execution=split \
  --set runtime.rtc_training_max_delay_steps=5 \
  --dry-run --print-cmd
```

同步训练基线保留两个 Model 覆盖，省略 RTC 覆盖即可使用 Runtime 的默认值 `0`。

需要 semantic subtask + action-token 条件化时，仓库提供两份 runtime：

```text
scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen.yaml
scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml
```

两者同样选择 `openpi_pi05_subtask_context_3view.py`，配置为 `context_mix: {cot_fut_gen: 1.0}`，并声明 `pi_native` FAST 资产。第一份使用全局 batch 48、auto local batch、2 epochs，第二份使用全局 batch 128、3 epochs 和扩展训练诊断；`auto` 始终按所选 Accelerate 进程数解析单卡 batch。
H50 trained RTC 在第二份 runtime 的训练命令增加 `--set runtime.rtc_training_max_delay_steps=10`。
training-free RTC 不需要新 runtime 文件，部署或 open-loop 时用`--rtc-strategy training-free` 选择。

采用 100% `cot_fut_gen` 不是从论文中臆造一个 mixture 百分比。π0.5 论文明确描述了在带层级标注的 robot数据上联合预测 subtask 文本和动作，并让 action 条件化在 subtask 上；其联合目标同时包含 FAST action
token 的 next-token loss 与 flow-matching action expert。因此，对这份只研究该合同的 runtime，100% 与推理条件最一致；论文并未给出可直接照抄到本仓库三种 context mode 的采样比例。见[π0.5 论文](https://www.physicalintelligence.company/download/pi05.pdf)第 IV-B/IV-C 节。

常规实验不要把 `cot_only/cot_fut/fut_only` 与`cot_only_gen/cot_fut_gen/fut_only_gen` 两族同时配置。底层混合能力用于 visibility ablation；正式 Pi
subtask runtime 使用单一 `cot_fut_gen`。该 prompt 的默认推理模式也是 `cot_fut_gen`：先生成当前 subtask和 future Token，再让 flow-matching generator 读取生成 label。这个默认值随 checkpoint `config.json`固化；manipulation deployment 不从当前 shell 重猜训练 mode。

所有 subtask runtime 都不带 `h50` 或 `gN`，因为 Horizon 只属于 Data，GPU 数属于 Accelerate；扩展
global-batch/diagnostics 配方使用语义后缀 `diagnostics`。重点检查：

- `compute_precision` 决定前向/反向 autocast；`parameter_precision` 决定模型加载和标准 checkpoint 权重
  dtype；`optimizer_precision` 独立决定 Adam master 参数和 `m/v` 状态，省略时为 FP32。需要数值对照时可用 `--set runtime.parameter_precision=fp32`，普通训练可用 BF16 参数。
- `expected_global_batch_size` 是每个 optimizer update 的全局样本数，
  `per_device_train_batch_size: auto` 根据 Accelerate 进程数物化单卡 batch。例如全局 batch 48 在三进程下是每卡 16、GA 1。
- `objectives` 只决定 action/language loss 是否启用及权重，不改变数据源采样比例。
- `lr_scheduler_type: cosine` 表示 warmup 后进入 cosine 衰减；optimizer parameter-group contract 不得覆盖
  scheduler。
- `artifact.online_policy_contract: manipulation` 写入 checkpoint manifest，使统一 server 选择操控 handler；
  不能从模型名、Prompt 名或机器人 backend 猜测。
- `rtc_training_max_delay_steps=10` 表示训练时从 `[0, 10]` 均匀采样干净 action 前缀，并只监督后缀；
  它与 `cot_fut_gen` 独立，并会固化到 checkpoint generator config 供 trained-prefix 部署能力协商。
- Data 不提供额外 RTC label；干净前缀直接来自当前 canonical action target。Model YAML 只声明模型结构，
  `supports_action_prefix_conditioning` 由 action-flow core capability 声明，Inference YAML 仍只选择计算精度。`supports_action_prefix_guidance` 是 action-flow 的 training-free 推理能力，不改变训练数据合同。
- 训练轮数、学习率和参数精度等一次实验取值使用 `--set` 覆盖，不复制带 `4epoch`、`fp32` 或 `gN` 后缀的
  runtime。

### Accelerate

仓库提供 `fsdp-limit-all-gathers-g2/g3/g4/g8/g16/g32` presets；G16 是两节点各 8 卡的`HYBRID_SHARD_ZERO2`，G32 是四节点各 8 卡的 `HYBRID_SHARD_ZERO2`，其余是单节点 `FULL_SHARD`。它们只选择 GPU 进程数和 FSDP 分片/内存行为，不拥有训练超参数或模型结构。PaliGemma/SigLIP 的
FSDP auto-wrap class 由训练入口根据 Model config 物化到 `resolved_configs/accelerate.yaml`。旧的 `fsdp-openpi-pi05-g*` 名称只保留为兼容 alias；新命令优先使用中立 preset 名。

选择 topology 时确认：

- preset 的进程数等于本次实际 GPU 数；
- `expected_global_batch_size` 能被 `num_processes * gradient_accumulation_steps` 整除；
- source accelerate 文件名和内容不包含 `qwen`、`gemma`、`siglip` 等模型结构名；
- Accelerate 的 `mixed_precision` 保持 `no`，真实计算精度由 Runtime 唯一决定。

## 8×H800 高吞吐 action-only 全流程（零 `--set`） {#pi05-h800-fast-workflow}

对 8×H800（80 GiB）关节位置 action-only 微调，推荐直接使用预置 Runtime `pi05-joint-bf16-diagnostics`（`scripts/configs/runtime/vla__pi05_joint_position_bf16_reduce_diagnostics.yaml`）配合 `fsdp-limit-all-gathers-g8`。该 Runtime 已内置 BF16 梯度归约、全局 batch `1088`（8 卡自动物化为 `136/卡`，在 H16/H50 下均兼顾满载吞吐与长训显存余量）、`dataloader_num_workers=12`、`prefetch_factor=1`、每 10 步记录与每 1000 步保存以及全套诊断/尖刺落盘，标准训练无需任何 `--set`。

### 1. 上游准备：转换初始化权重与检查数据配置

`--init` 权重的 `action_horizon` 必须与 Data YAML 一致。首次使用目标 Horizon（例如 H50）时，从官方 `pi05_base` 一次性转换并校验：

```bash
USE_TF=0 .venv/bin/enactive openpi convert \
  --openpi-checkpoint "$PI05_BASE_CHECKPOINT" \
  --policy-tokenizer <path/to/policy_tokenizer.model> \
  --output-dir outputs/init/pi05_base_h50 \
  --action-horizon 50 \
  --dtype float32

USE_TF=0 .venv/bin/enactive ckpt validate outputs/init/pi05_base_h50
```

若使用 LeRobot 视频数据集，确保 Data YAML 包含 `shuffle_block_frames: 16` 与 `video_decode_threads: 1`，避免每帧随机 seek 解码拖慢 GPU。

### 2. 训练前校验与启动（零 `--set`）

先做配置联合校验与 dry-run：

```bash
.venv/bin/enactive config validate \
  --model pi05 \
  --data scripts/configs/data/<your_data_config>.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate fsdp-limit-all-gathers-g8 \
  --strict-paths

.venv/bin/enactive train pi05 scripts/configs/data/<your_data_config>.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate fsdp-limit-all-gathers-g8 \
  --init outputs/init/pi05_base_h50 \
  --dry-run --print-cmd \
  -o outputs/<run-name>
```

确认无误后去掉 `--dry-run` 直接启动（`train_enactive.sh` 已默认开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，日常仅建议前置 `OMP_NUM_THREADS=1` 避免多 worker CPU 线程争抢）：

```bash
OMP_NUM_THREADS=1 .venv/bin/enactive train pi05 scripts/configs/data/<your_data_config>.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate fsdp-limit-all-gathers-g8 \
  --init outputs/init/pi05_base_h50 \
  -o outputs/<run-name>
```

按需微调：

- 修改轮数或 batch：仅追加对应 `--set`，如 `--set training.num_train_epochs=5`、`--set runtime.expected_global_batch_size=1152`。
- 续训：把 `--init <init_dir>` 替换为 `--resume outputs/<run-name>/checkpoint-XXXX`。
- Slurm / 长训托管：追加 `--watchdog --tmux-session <run-name> --tmux-window-name train`，并将 `TRITON_CACHE_DIR` 指向本机 `/tmp` 避开 NFS 缓存锁。

### 3. 下游校验、开环评测与部署

训练完成后按顺序执行 checkpoint 校验、离线开环评估与在线服务（详细 RTC 与真机部署见下文[训练后：校验与 open-loop 推理](#pi05-rtc-workflow)）：

```bash
CKPT=outputs/<run-name>   # 或指定 outputs/<run-name>/checkpoint-XXXX

.venv/bin/enactive ckpt validate "$CKPT"
.venv/bin/enactive eval data "$CKPT" \
  --action-chunking sync \
  --samples 64 \
  --output outputs/eval/<run-name>_sync
```

## 通用训练模板（subtask + trained RTC）

下面的 H50 常规训练使用 `pi05`，也可将 `MODEL_CONFIG` 写成等价的 `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml`。将 `INIT_CHECKPOINT` 指向与 Data 的 Horizon 和动作合同兼容的完整策略，并按 GPU 数选择 topology。

```bash
cd <repo>

MODEL_CONFIG=pi05
RUNTIME_CONFIG=scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml
DATA_CONFIG=scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml
ACCELERATE=fsdp-limit-all-gathers-g8
INIT_CHECKPOINT=${INIT_CHECKPOINT:?set INIT_CHECKPOINT to a compatible H50 policy}
OUTPUT=${OUTPUT:?set OUTPUT to a new run directory}
```

`config inspect` 和 `config validate` 只读取所选 preset 或 YAML，均不提供 `--set`。使用 `--strict-paths`还会校验本机数据路径。带覆盖项的最终组合由下一步 `train --dry-run` 检查。

```bash
.venv/bin/enactive config inspect \
  --model "$MODEL_CONFIG" \
  --data "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE"

.venv/bin/enactive config validate \
  --model "$MODEL_CONFIG" \
  --data "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE" \
  --strict-paths
```

再做 dry-run，确认输出中的四个 resolved path、进程数、单卡 batch 和输出目录：

```bash
.venv/bin/enactive train "$MODEL_CONFIG" "$DATA_CONFIG" \
  --init "$INIT_CHECKPOINT" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE" \
  --output "$OUTPUT" \
  --set runtime.rtc_training_max_delay_steps=10 \
  --dry-run --print-cmd
```

确认无误后去掉 `--dry-run` 启动。下面示例将 epoch 改为 4，但不会修改共享 runtime 文件：

```bash
.venv/bin/enactive train "$MODEL_CONFIG" "$DATA_CONFIG" \
  --init "$INIT_CHECKPOINT" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE" \
  --output "$OUTPUT" \
  --set runtime.rtc_training_max_delay_steps=10 \
  --set training.num_train_epochs=4 \
  --print-cmd
```

CLI 会把最终四份配置写入 `OUTPUT/resolved_configs/`。同一输出目录 resume 时必须保持这些 resolved configs一致；不要直接编辑仓库 YAML 后继续同一个 run。

上面的模板是当前推荐的 H50 diagnostics + trained RTC 配方：`cot_fut_gen=100%`、`D=10`。GPU 数由
Accelerate 单独选择。`D=10` 让 checkpoint 学会 `trained-prefix`；推理时还要在 Eval/Client 显式选择`--action-chunking rtc --rtc-strategy trained-prefix`。Model、Data、Inference 和 Server 命令都不增加第二个 RTC 开关。

### 训练后：校验与 open-loop 推理 {#pi05-rtc-workflow}

训练完成后先验证发布产物，再用同一 checkpoint 做同步基线和 RTC 对照。H50 默认执行窗口是 25；H10/H16可以在 Eval/Client 中省略该参数让入口自动使用 5/8，或显式传入相应值。

```bash
CKPT=${CKPT:?set CKPT to a checkpoint or final policy directory}

.venv/bin/enactive ckpt validate "$CKPT"
.venv/bin/enactive ckpt inspect "$CKPT"

.venv/bin/enactive eval data "$CKPT" \
  --action-chunking sync \
  --samples 50 \
  --output outputs/eval/pi05_sync

.venv/bin/enactive eval data "$CKPT" \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/pi05_trained_rtc
```

`sync` 是比较基线；`rtc` 会在执行上一预测的同时请求下一预测，前缀来自同一 episode 中上一预测尚未执行的后缀，不使用 ground-truth action。固定对比时显式写出两个模式和 `--rtc-strategy`，不要让 `auto` 的能力回退改变实验分组。

### 在线推理：Server 不加开关，Client 启用 RTC

RTC 的选择属于在线 Client。Server 只加载 checkpoint 并提供 `/act`；Inference YAML、Model/Data YAML 和
Robot YAML 都不需要 RTC 字段。Pi0.5 H50 trained-prefix 的最小部署流程如下，第一次联调先保持`--disable-motion` 观察策略输出：

本节沿用上一节的 `CKPT` 变量；单独执行时先设置：

```bash
CKPT=${CKPT:?set CKPT to a checkpoint or final policy directory}
```

终端 1，在 GPU 机器前台启动 Server：

```bash
.venv/bin/enactive online server "$CKPT" \
  --port 9998 \
  --cuda 0 \
  --compute-precision bf16
```

终端 2，在环境机或机器人启动 Client：

```bash
.venv/bin/enactive online client \
  --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --disable-motion \
  --dashboard \
  --output outputs/deploy/pi05_trained_rtc
```

确认图像视角、左右臂顺序、单位、checkpoint capability 和安全检查后，才从 Client 命令中移除`--disable-motion`。`--action-chunking rtc` 会要求当前 strategy 所需的 backend、handler、model 和 checkpoint
capability 有安全交集；`trained-prefix` 还要求 checkpoint 学过正 prefix。不满足时会快速失败；`--action-chunking auto --rtc-strategy auto` 才会按 capability 选择 `trained-prefix`、`training-free` 或同步模式。

如果 checkpoint 没有用 `rtc_training_max_delay_steps > 0` 训练，可以使用不需要训练前缀的独立路径：

```bash
.venv/bin/enactive eval data "$CKPT" \
  --action-chunking rtc \
  --rtc-strategy training-free \
  --rtc-max-prefix-steps 5 \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/pi05_training_free_rtc
```

`training-free` 不等于 `trained-prefix`，两者应分别记录和比较。H50、`D=10`、默认 `s=25` 时，训练过的
prefix 先受 `min(D, s-1, H-s)=10` 限制，再按每次策略请求的 measured latency 裁剪；实际调度信息会写入
episode 结果中的 `rtc_inference_ms`、`rtc_measured_delay_steps` 和 `rtc_scheduled_delay_steps`。

## 训练后到部署前

1. 使用 `enactive ckpt validate <checkpoint-or-final-policy-dir>` 验证权重、manifest、normalization 和动作
   sidecar 完整。
2. 用固定样本运行 `enactive eval data`，检查每个关节/夹爪的 action 分布、ADE/FDE 和 endpoint 指标。
3. 确认 checkpoint manifest 的 `online_policy_contract` 是 `manipulation`，图像视角、action horizon、
   representation 和 normalization 与训练一致。
4. 真机先只观测和检查策略输出，确认 ROS topic、左右臂顺序、单位和安全限制后才显式启用运动。

GPU server、独立 SSH 通道和机器人 client 的通用三终端流程见[在线部署](../closed_loop/deployment.md)。
