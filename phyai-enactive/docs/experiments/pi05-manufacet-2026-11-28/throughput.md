# ManuFacet π0.5 训练吞吐、显存与输入长度

在 8 张 H800 上，`pi05` 从完整 ManuFacet-1K 发布版读取三路视频并训练 H16 动作，稳态吞吐为 **172.40 样本/s**。下文先给出这次端到端训练的设置，再列出预载输入的 H50 算力对照。

H50 对照使用三路当前帧预测 50 步动作。每卡 64 个样本（B64）、开启激活重算时，Torch GELU + SDPA 的八卡总吞吐为 **180.86 样本/s**，单卡峰值分配 **29.65 GiB**。每卡增至 B123 时，它达到 **190.47 样本/s**，比同档官方 RLinf（150.42）快 **26.6%**，比官方 OpenPI（125.46）快 **51.8%**。每卡 B8 关闭重算时，官方 OpenPI 以 **132.86 样本/s** 居首，Torch GELU + SDPA 为 **128.21**。

## H16 全量视频读取与训练 {#full-release-h16}

`enactive train pi05 manufacet-h16` 使用 20 个发布分片，每轮 34,663,189 帧，模型文件为 `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml`。`pi05-joint` 配合 `fsdp-limit-all-gathers-g8` 读取 3 路视频和 13 维状态，预测 16 步 7 维末端动作。初始化来自官方 `pi05_base`，按 H16 转换后的 811 个有效权重张量与源文件逐位相同。

同一批真实帧在 H800-node11 上进行了 CPU 读取对照。4 个 worker，每批 32 帧，按 16 帧块打乱，每轮测试先预热 6 批。共享内存路径按相机打包 PyTorch 张量。832 个样本的图像、向量和样本身份摘要全部相同。每批 RGB 像素仍占 88,473,600 字节，进程间队列序列化的消息由约 88.50 MB 降至 25.6 kB。

| 每种实现的计时窗口 | 原始 NumPy 传输（样本/s） | 按视角共享内存（样本/s） |
|---|---:|---:|
| 2 × 20 批 | 103.58 | 105.27 |
| 2 × 40 批 | 93.00 | 106.15 |
| 四个窗口合计，按总耗时计算 | 96.28 | 105.86 |

2026 年 11 月 28 日在 node14 使用 8 张 H800，通过训练 CLI 做 batch 筛选。每档从 base 运行 8 次参数更新，取所有 rank 中最晚的取批完成时间，计算第 3 至第 8 批之间 5 个完整步间隔的吞吐。每个 rank 开 8 个 worker、预取 1 批。B64 和 B96 使用原传输，B144 使用共享内存。三档使用修复前的本地数据和对应统计，适用于整个启动配方的比较。

| Slurm 作业 | 每卡 batch | 全局 batch | 八卡训练吞吐（样本/s） |
|---|---:|---:|---:|
| 20896 | 64 | 512 | 147.58 |
| 20896 | 96 | 768 | 149.23 |
| 20906 | 144 | 1,152 | 172.96 |

正式 Data preset 读取固定发布版 `43ed790803362f882b7a981623d7c0788984fa31` 的本地副本。`Facet0-1` 有 228 个 episode 补齐了当前发布版的 Parquet 和三路视频，共 912 个替换文件。25,153 个 Parquet 均已核对 SHA-256，全部 34,663,189 帧的 `task_index` 均与指令目录一致，归一化分位数来自这份副本。[数据配置](../../data/configuration.md#manufacet-1k)

作业 `20920` 用校正后的发布版、重新计算的统计和每卡 B144 跑了 24 步。取第 10 至第 24 批之间的 14 个完整更新间隔，八卡合计 **172.40 样本/s**，平均 **6.68 秒/步**。各步取最慢 rank 的取批等待，其中位数为 **0.27 ms**，最大值为 **0.53 ms**。同一窗口每两秒采样一次的 `nvidia-smi` 记录显示，GPU 利用率中位数为 **100%**，单卡最高显存占用为 **71,735 MiB**。按这个稳态速度，两轮训练耗时约 112 小时，周期 checkpoint 和最终导出会再增加耗时。

正式作业 `20927` 使用同一配方。从第 20 步完成到第 120 步完成，Trainer 日志中的累计时间由 2 分 26 秒增至 13 分 34 秒。100 次更新处理了 115,200 个样本，耗时 668 秒，折合 **约 172.46 样本/s**。这段窗口位于第一次保存 checkpoint 之前。

![CPU 四个 worker 的合并读取吞吐及八卡 H16 参数更新吞吐](figures/full-release-h16.png)

左图按四个 CPU 计时窗口的总耗时计算，右图使用 node14 的实际训练步间隔。`144 verified` 对应作业 `20920`。[逐项数据（CSV）](data/full-release-h16.csv)

### 在 node14 复现两轮训练 {#launch-h16}

从仓库根目录、在 8 张 H800 和 128 个 Slurm CPU 的分配内执行。`base-h16` 是这次由官方 `pi05_base` 转换并校验的初始化目录。每卡处理 144 个样本，8 个常驻 worker 各预取一批。原作业显式指定 13 维状态提示。当前命令从 ManuFacet 数据契约自动读取这 13 维。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export USE_TF=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMUX_TMPDIR="${SLURM_TMPDIR:-/tmp}/enactive-manufacet-${UID}-${SLURM_JOB_ID}"
install -d -m 700 "$TMUX_TMPDIR"
.venv/bin/enactive train pi05 manufacet-h16 \
  --runtime pi05-joint --accelerate fsdp-limit-all-gathers-g8 \
  --init outputs/training_analysis/manufacet_train_h16_20261128/base-h16 \
  --set runtime.expected_global_batch_size=1152 \
  --set training.dataloader_num_workers=8 --set training.dataloader_prefetch_factor=1 \
  --set training.num_train_epochs=2 --set training.max_steps=-1 \
  --set training.save_strategy=steps --set training.save_steps=1000 \
  --watchdog --tmux-session pi05-manufacet-h16 --tmux-window-name train \
  -o outputs/pi05-manufacet-h16-2e
```

两轮计划 60,180 次参数更新，每 1,000 步保存 checkpoint，保留最近两份。2026-11-28 21:17（UTC+8）按用户要求取消正式作业 `20927` 和后继作业 `20934`，并停用自动续跑。训练日志最后记录为第 739 步。上文的实测吞吐取自取消前的窗口。独立复跑请为 `-o` 指定新的目录。

## 测量条件与数据来源 {#protocol}

- **数据与输入。** 2026 年 11 月 26–27 日的测速使用 ManuFacet-1K / Facet0-1 的 CPU 装配任务。固定 48 个 episode 中的 64 个样本，种子为 42，更大批次循环取样。三路输入为当前帧 `view1`、腕部 `hand` 和使用发布版均值图的 `view2`。每路占 256 个图像位置，加上含 padding 的 200 个文本槽，共 968 个前缀位置，后接 50 个动作位置（H50）。
- **模型与更新。** 八份 Enactive YAML 从同一份转换后的 OpenPI π0.5 base 权重起步，再应用各自的视觉模块、权重布局和算子设置。Enactive 使用 FSDP1 `FULL_SHARD`、BF16 计算、FP32 梯度归约和 FP32 AdamW 更新。每卡每次更新处理一个 batch，B8、B32、B64、B123 分别对应全局 64、256、512、984 个样本。重算全开表示对理解器和生成器启用非重入激活检查点。官方 OpenPI 使用 PyTorch DDP，官方 RLinf 使用 FSDP，两者均按上游实现的重算边界计时。
- **计时。** 输入预先驻留 GPU。Enactive 的每个计时步包含前向、反向、梯度裁剪和优化器更新。前 2 步预热，后 3 步在 CUDA 同步后各取最慢 rank 的耗时，再取三步均值。八卡总吞吐等于全局 batch 除以该均值（秒）。官方对照使用各自的稳态窗口，B8 的 OpenPI 取 4 步，RLinf 配对复测取 3 步。
- **复测来源。** 50 个组合中，作业 `20492` 重新测量了 Torch GELU + SDPA、Torch GELU + FA2 请求和 VideoViT 的全部 15 格。其余 35 格来自同一基准的历史测量，其中 14 格取自 `B8_RECOMPUTE`，21 格取自 `large_batch_matrix` 的首个验证运行或该档 OOM 记录。[逐格来源与计时（CSV）](data/review-job-20492.csv)

## 三视角的 50 个组合 {#three-view}

[![B64 全重算的八卡吞吐排名，Torch GELU + SDPA 和 Torch GELU + FA2 请求分别为 180.86 和 180.48 样本/s](figures/review-job-20492-B64.png)](figures/review-job-20492-B64.png)

图 1 取 B64 开重算这一列。深色三行是作业 `20492` 的复测，浅色七行是同协议历史记录。两份 Torch GELU 配置只差 0.38 样本/s，判断这种小差异需要同档独立复测。第二行 FA2 请求的 MoT 首步实际执行 SDPA。VideoViT 的 **163.49 样本/s** 对应每个视角只用当前帧（T=1），多帧历史的吞吐、显存和动作质量需另测。[FA2 首步计数](#fa2)

表中单位均为**八卡合计样本/s**，行序与图 1 一致。B8 有开、关两档，较大 batch 均开重算。`OOM` 表示该档实际运行耗尽显存。42 格完成，另外 8 格 OOM，集中在同四份 YAML 的 B8 关重算和 B123 开重算。四份保留配置显示现行文件名，与测速时的 YAML 已按 SHA-256 对应。其余四份显示原文件名。[图例与历史文件名映射](index.md#config-map)

| 图例与 Model config 文件名 | B8 开 | B8 关 | B32 开 | B64 开 | B123 开 |
|---|---:|---:|---:|---:|---:|
| Torch GELU + SDPA<br>`enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 97.38 | 128.21 | 166.49 | 180.86 | 190.47 |
| Torch GELU + FA2 request（请求）<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 96.71 | 127.99 | 166.06 | 180.48 | 190.31 |
| VideoViT（T=1）<br>`enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 89.69 | 118.62 | 150.91 | 163.49 | 170.98 |
| Official RLinf (FSDP)<br>官方独立实现 | 60.28 | 104.84 | 135.50 | 145.34 | 150.42 |
| Enactive RLinf style（packed 视觉 QKV）<br>`enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 89.56 | 114.22 | 128.88 | 132.98 | 136.32 |
| Official OpenPI (DDP)<br>官方独立实现 | 88.18 | 132.86 | 115.56 | 121.26 | 125.46 |
| Native FA2 preset（Flax，FA2 请求）<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 61.70 | OOM | 82.72 | 87.15 | OOM |
| Native SDPA（Flax）<br>`enactive_layerwise__paligemma_action_native_und_state.yaml` | 61.89 | OOM | 83.24 | 87.11 | OOM |
| Bootstrap FP32 eager<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 61.86 | OOM | 82.84 | 86.71 | OOM |
| Native FP32 eager（Flax，joint）<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 58.72 | OOM | 76.04 | 78.80 | OOM |

[![十种配置的三视角吞吐随每卡 batch 变化，叠加 B8 关闭重算的结果和 OOM 位置](figures/throughput-three-view.png)](figures/throughput-three-view.png)

图 2 的青色圆点连线表示开启重算，橙色菱形表示 B8 关闭重算。固定 B8 时，Torch GELU + SDPA 从开重算的 97.38 升到关重算的 128.21 样本/s，每卡峰值分配从 9.99 增至 36.51 GiB。沿圆点向右读则是增大每次更新的样本数。

### FA2 请求在吞吐工况下的实际执行 {#fa2}

B64 图中的 **180.48 样本/s** 属于 Torch GELU + FA2 请求配置。该次首步的 18 层 MoT 动作注意力都请求 `flash_attention_2`，生成器传入显式稠密掩码后，实际执行 `torch_sdpa`，回退原因为 `dense_attention_mask`。视觉侧单独配置为 SDPA。两份 FA2 YAML 共留下 **8 份首步记录 × 18 层 = 144 次回退**。计数范围为这些工况中 rank 0 捕获的首次前向。

| Model config 文件名 | 有首步记录的工况（每卡 B） | 首步记录数 | 回退到 SDPA 的层调用数 |
|---|---|---:|---:|
| Flax FA2 请求<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 三视角 B8 开重算，单视角 B8 开重算 | 2 | 36 |
| Torch GELU + FA2 请求<br>`enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 三视角 B8 开和关、B32/B64/B123 开，单视角 B8 开 | 6 | 108 |

2026 年 11 月 28 日的 **4 项 CPU 合同测试通过**，覆盖逐样本可见性、完全屏蔽 query 的前向和反向、显式块掩码逐元素回退到 SDPA，以及逐样本打包非相邻前缀。[CPU 逐项结果（XML）](data/attention-contract.xml)

同日 H800-node14 作业 `20589` 的 **2 项 GPU 正向对照通过**。无显式掩码的 BF16 GQA 执行 Flash，输出及 Q/K/V 梯度均与 FP32 softmax 参考值在容差内一致。另一项将两条含 padding 的样本按前缀打包，Flash 与稠密 SDPA 在有效 query 上的输出一致到指定容差。batch 大于 1 时也可以执行 Flash，分派取决于传给算子的掩码表示。[GPU 逐项结果（XML）](data/attention-gpu.xml)

## B64 显存与硬件评分 {#memory}

每卡 B64、全局 512、开重算。分配显存（allocated）是张量占用的 allocator 峰值，保留显存（reserved）是分配器持有的峰值，含其缓存。两列都取稳态八卡中的单卡最大值，单位为 GiB。

[![B64 开重算下十种配置的单卡峰值分配与保留显存](figures/memory-b64.png)](figures/memory-b64.png)

图 3 的青色条为分配显存，灰蓝色条为保留显存。官方 RLinf 和 Torch GELU + SDPA 的峰值分配分别为 **28.90** 和 **29.65 GiB/卡**，官方 OpenPI 为 **49.48 GiB/卡**。表格按图中从上到下的顺序排列。

| Model config 文件名或官方实现 | 分配 / 保留（GiB/卡） | ms/步 | 有效 MFU（%） | 估算 HFU（%） | 硬件分 |
|---|---:|---:|---:|---:|---:|
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | 52.11 / 60.37 | 5877.42 | 15.44 | 20.59 | 28.07 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 52.11 / 60.37 | 5904.83 | 15.37 | 20.49 | 27.94 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 51.22 / 62.60 | 6497.66 | 13.97 | 18.62 | 25.39 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 52.11 / 64.06 | 5874.85 | 15.45 | 20.60 | 28.09 |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 30.37 / 47.91 | 3850.10 | 23.57 | 31.43 | 42.86 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 29.65 / 40.42 | 2830.99 | 32.06 | 42.74 | 58.29 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 29.65 / 40.33 | 2836.94 | 31.99 | 42.65 | 58.16 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 31.59 / 44.10 | 3131.68 | 28.98 | 38.64 | 52.69 |
| 官方 OpenPI（DDP） | 49.48 / 50.94 | 4222.21 | 21.49 | 28.66 | 39.08 |
| 官方 RLinf（FSDP） | 28.90 / 40.99 | 3522.66 | 25.76 | 34.35 | 46.84 |

三视角每样本的有效训练工作量统一估为 **14.03 TFLOP**，涵盖 SigLIP 的 `3 × 256` 个图像位置、PaliGemma 的 968 个前缀位置、动作专家的 50 个位置及相应注意力计算。以单张 H800 的稠密 BF16 峰值 **989.4 TFLOP/s** 为基准，八卡合计 **7915.2 TFLOP/s**。设 `S` 为八卡样本/s，有效 `MFU = S × 14.03 / 7915.2 × 100%`。估算执行工作量时，全重算按有效工作量的 `4/3` 计，故 `HFU ≈ MFU × 4/3`，关重算时 `HFU ≈ MFU`。硬件分以 **55% 有效 MFU** 为实用上限基准，`分数 = 100 × MFU / 55%`。VideoViT 的 T=1 使用同一工作量近似。

以每卡 **B123** 开重算为例，Torch GELU + SDPA 在作业 `20492` 的 **190.47 样本/s** 对应 **5166.13 ms/步**，每卡分配 / 保留 **50.67 / 62.29 GiB**，有效 MFU **33.76%**、估算 HFU **45.02%**、硬件分 **61.4**。历史作业 `20421` 同样在 B123 开重算，采用 BF16 梯度归约、融合的残差加法与 RMSNorm，按稳态步耗时的中位数得到 **191.29 样本/s**。[各批次计时、显存及评分（CSV）](data/review-job-20492.csv) · [完整优化消融、FSDP2 与重算边界](optimization_ablations.md)

## 输入长度与相机数 {#input-length}

固定每卡 B8、全局 64、开启重算。三视角的前缀为 `3 × 256 + 200 = 968` 个位置。单视角只保留 `view1` 的完整图像，前缀为 `1 × 256 + 200 = 456` 个位置。两组保留相同的文本和 padding、50 个动作位置、状态、噪声及时间。

单视角初测作业 `20494` 因共享 Triton 缓存缺文件中断。作业 `20496` 改用每个 rank 独立的缓存，在独占的 H800-node14 上重新测完八份 YAML。每份 YAML 的首步都逐 rank 检查了视觉 patch 数和动作模型收到的输入形状。三视角取三视角矩阵的 B8 开重算列，长短输入跨作业配对，每份 YAML 在每个长度下各有一次计时。

[![八份 YAML 在 B8 开重算下的三视角与单视角吞吐，单视角加速介于 1.15 至 1.52 倍](figures/input-length.png)](figures/input-length.png)

图 4 每条连线代表同一份 YAML，左端橙点为三视角，右端青点为单视角，右侧倍率为单视角吞吐除以三视角吞吐。减少两路图像同时节省了视觉塔编码和 Transformer 处理前缀的计算。Torch GELU + SDPA 从 **97.38** 升至 **111.90 样本/s**（1.15 倍），Flax eager（joint）从 **58.72** 升至 **89.19**（1.52 倍）。表格与图中行序一致。

| Model config 文件名 | 三视角 968+50（样本/s） | 单视角 456+50（样本/s） | 加速倍数 | 单视角 ms/步 | 单视角分配 / 保留（GiB/卡） |
|---|---:|---:|---:|---:|---:|
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 96.71 | 117.47 | 1.21× | 544.80 | 9.96 / 16.75 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 97.38 | 111.90 | 1.15× | 571.93 | 9.96 / 16.85 |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 89.56 | 110.64 | 1.24× | 578.48 | 9.96 / 16.45 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 89.69 | 108.54 | 1.21× | 589.62 | 10.03 / 16.66 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 61.70 | 91.59 | 1.48× | 698.76 | 9.96 / 16.51 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 61.86 | 90.83 | 1.47× | 704.65 | 9.96 / 16.51 |
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | 61.89 | 90.57 | 1.46× | 706.62 | 9.96 / 16.51 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 58.72 | 89.19 | 1.52× | 717.57 | 9.97 / 16.40 |

官方 OpenPI、官方 RLinf 的对照只覆盖三视角，表中 packed 视觉 QKV 的单视角数据来自 Enactive。短输入的 MFU、HFU 和硬件分需要 `456+50` 专属的 FLOP 核算，现有记录提供实测吞吐、耗时及显存。[逐配置长短输入数据（CSV）](data/length/results.csv)
