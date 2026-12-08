# π₀.₅ 在 ManuFacet 上的训练速度与数值对齐

2026 年 11 月 26–28 日，在 ManuFacet 装配任务上测量了八份 Enactive Model YAML。三视角、每卡 B64、全重算时，原生视觉配方 `pi05` 的八卡总吞吐最高，达 **180.86 样本/秒**。使用同一份 H50 base 的 `pi05-openpi` 在八卡上训练 20 步后，对同步官方 OpenPI JAX 策略的动作 RMSE 为 **0.009105**。

## 四份现行配置怎么选 {#current-configs}

表中按四份配置的实测训练吞吐降序排列。8 张 H800 每卡 B64（全局 512），三视角各取当前帧（`T=1`），预测 H50 动作。Enactive 采用 FSDP `FULL_SHARD`、BF16 计算、FP32 梯度归约和全量激活重算。输入预载到 GPU，预热两步后，取后三个完整优化器步各自最慢 rank 耗时的均值。动作列来自另一组全局 batch 为 8 的实验，在相同的 8 个留出窗口上比较第 20 步后的归一化动作（8 个窗口 × H50 × 7 个有效坐标）。官方 JAX 使用 8 卡，末列为动作对照所用的 Enactive 卡数。

| CLI 主别名 | 正式 Model YAML 文件名 | 用途 | 八卡样本/秒 ↑ | 硬件分 ↑ | 对 JAX 动作 RMSE ↓ | 动作对照卡数 |
|---|---|---|---:|---:|---:|---:|
| `pi05` | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 常规高吞吐原生视觉训练，组合使用 Torch tanh-GELU、视觉与 MoT SDPA 及 Triton 融合算子 | 180.86 | 58.29 | 0.016258 | 8 |
| `pi05-video-vit` | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 需要视觉历史时使用 VideoViT，本次测得单帧性能 | 163.49 | 52.69 | 0.010785 | 2 |
| `pi05-rlinf` | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | RLinf 数值对照，使用 packed 视觉 QKV | 132.98 | 42.86 | 0.016767 | 2 |
| `pi05-openpi` | `enactive_layerwise__paligemma_action_native_und_state.yaml` | OpenPI 数值参考，使用 Flax tanh-GELU + SDPA | 87.11 | 28.07 | 0.009105 | 8 |

硬件分由实测吞吐折算，以 55% 有效 MFU 计 100 分。`pi05` 在 B64 的有效 MFU 为 32.06%，对应 58.29 分。每卡 B123 开重算时，`pi05` 达 190.47 样本/秒（61.39 分）。每卡 B8 关重算时，官方 OpenPI 达 132.86 样本/秒，`pi05` 为 128.21。`pi05` 与 `pi05-video-vit` 的 B64 计时来自作业 `20492`，其余两份来自同协议的 `large_batch_matrix`。[各批次原始计时与评分](data/review-job-20492.csv) · [评分公式与显存](throughput.md#memory)

`pi05` 和 `pi05-openpi` 均可从同一份转换后的官方 H50 base 初始化，该权重包含动作专家。packed QKV 配置需先转换视觉投影布局，VideoViT 需提供含时间模块的初始化权重。配对实验复核了两种结构的初始化张量。四份 YAML 的完整 SHA-256 都与测量原件一致。[初始化校验 CSV](data/init-coverage.csv) · [逐张量记录](data/gpu_training/enactive/backfill/cpu-initializers.json) · [微调指南](../../training/pi05_finetuning.md)

Flax SDPA 同一份 YAML 改用两卡、每卡累积四个微步后，对八卡 JAX 的动作 RMSE 为 **0.015240**。比较两卡与八卡的行时，需要计入梯度累积和归约顺序的影响。ManuFacet H50 的这些数值描述固定输入上的训练与开环动作。正式 OpenPI CI 使用独立的 LIBERO H10、20 步 `sdpa` 基准。[同一配置的卡数对照](alignment.md#topology) · [CI 验证范围](../../golden_path.md)

## 按问题查看图表

| 要比较什么 | 本次测量覆盖 | 图表与可下载数据 |
|---|---|---|
| 训练速度、显存和输入长度 | 八份 YAML 加官方 OpenPI、RLinf 两个独立实现。三视角共 50 组 batch/重算组合，另测单视角，记录 OOM 和首步实际 attention 后端 | [吞吐与显存](throughput.md) |
| 优化消融、并行策略与算子归因 | 关闭重算容量边界、`genonly` 重算 OOM、DDP / FSDP1 / FSDP2、Vision SDPA、BF16 归约、Packed QKV、前缀裁剪与 B8 GPU Kernel 归因 | [优化消融与并行策略](optimization_ablations.md) |
| 同一批数据训练后偏离官方多少 | 官方 JAX 作业 20598 和八份 Enactive 配置各训练 20 步，对比速度场、损失、输出投影更新和训练前后的留出动作 | [GPU 逐步对齐](alignment.md) |
| 训练前的动作是否稳定 | 相同窗口、相同起点与不同噪声种子的动作误差，官方 CPU JAX 推理对照，以及三视角 B8 的五步训练稳定性 | [固定窗口与复测](open_loop.md) |
| FSDP 断点续训是否一致 | 4×H800 三视角 drawer 从第 3 步恢复与连续训练/独立重复对照，含 813 个 DCP Adam step 探针 | [三视角 FSDP 断点续训对照](resume_parity.md) |

## 图例与历史文件名 {#config-map}

旧图和 CSV 保留作业提交时的名称。按完整 SHA-256 匹配，八份中四份对应上表的正式配置，其余四份作为历史对照。下表同时给出留出评测的初始化条件和当时保存的 LIBERO profile，便于用原始指标定位同一配置。[作业 20493 的 SHA-256 清单](data/quality/job-20493/presets.sha256) · [训练作业、卡数及逐份结论](data/gpu_training/enactive/backfill/monitor/conclusion.json)

| 测量时的 Model YAML 文件名 | 图中简称 / 对应配置 | B8 执行 | 直接加载 H50 base | 当时的 LIBERO profile | SHA-256 前 12 位 |
|---|---|---|---|---|---|
| `enactive_layerwise__paligemma_action_native_und_state_pi05.yaml` | Flax SDPA → 现行原生视觉数值参考 | split | 通过 | `sdpa` | `6b88f1895632` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | Bootstrap eager，历史 | split | 通过 | — | `d969a96abc4f` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu.yaml` | Torch GELU + SDPA → 现行原生视觉吞吐配置 | split | 通过 | — | `19ba56992abe` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | Torch GELU + FA2 请求，历史 | split | 通过 | — | `273dafe66e9b` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | Flax eager（joint），历史 | joint | 通过 | `qk_softmax_fp32_torch_eager` | `65dd0d94375e` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | Flax FA2 请求，历史 | split | 通过 | `flash_attention_2` | `924945d8a488` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_rlinf.yaml` | RLinf 配方 → 现行 packed 视觉 QKV 配置 | joint | 需转换 QKV | — | `c6dda58b00f4` |
| `enactive_layerwise__paligemma_action_video_vit_und_state_pi05.yaml` | VideoViT → 现行视觉历史配置 | split | 需匹配 VideoViT 结构 | — | `cfa81cde27a0` |

## 实验记录

八份配置使用同源 π₀.₅ 权重、H50 和七个有效动作坐标。配对训练从 64 条固定输入按清单选样，20 次更新各用 8 个槽位。独立的留出推理保留每个窗口的帧号和噪声种子。相同噪声和时间下，官方原生损失与显式传入样本的实现对 400 个损失项逐项核对，最大绝对差为零。[训练交换清单](data/gpu_training/exchange/manifest.json) · [官方 GPU 核验](data/gpu_training/official/audit-20598.json) · [原生损失复核](data/gpu_training/official/run/native-control.json) · [留出窗口清单](data/quality/job-20493/holdout.json)

可下载 50 组吞吐、160 行逐步训练指标、72 行动作比较（逐窗口及汇总）和 56 行逐坐标比较。CSV 中的作业路径和旧文件名保留测量时的记录。各页的图均来自 2026-11-28 完成的测评报告。[吞吐 CSV](data/review-job-20492.csv) · [逐步训练 CSV](data/gpu_training/analysis/steps.csv) · [留出动作 CSV](data/gpu_training/outcomes/paired-actions.csv) · [逐坐标 CSV](data/gpu_training/outcomes/action-coordinates.csv)
