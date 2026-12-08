# π₀.₅ 优化消融、并行策略与算子归因

本页归档 2026 年 11 月 26–27 日在 `H800-node14`（8 张 H800）上围绕 ManuFacet 三视角 H50 训练进行的中间优化消融与负结果，涵盖**激活重算边界（全关 / 流级选择性重算 / 全开）**、**并行与通信策略（DDP / FSDP1 `FULL_SHARD` / `SHARD_GRAD_OP` / FSDP2 / BF16 归约）**、**Packed QKV 与前缀截断**以及 **B8 GPU Kernel 分段归因**。所有表内数值均来自原始 Slurm 作业日志，可下载汇总数据见 [优化消融明细（CSV）](data/optimization-ablations.csv)。

与主吞吐页的口径一致：三视角当前帧（`3 × 256 + 200 = 968` 前缀位置 + 50 动作位置），每样本有效工作量估为 **14.03 TFLOP**，八卡 H800 稠密 BF16 峰值合计 **7915.2 TFLOP/s**；全重算时 `HFU ≈ MFU × 4/3`，关重算时 `HFU ≈ MFU`。

## 激活重算与容量边界 {#recompute-capacity}

在 `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml`（CLI 别名 `pi05`）上，对比了**完全关闭重算**（作业 `20131` / `20294`）、**仅对 Generator 开重算（`genonly`，Understander 关重算）**（作业 `20421` / `20424`）以及**全量重算**（作业 `20421` / `20424`）。

[![8×H800 上不同重算策略的批大小容量曲线，以及 DDP、FSDP1、FSDP2、Vision SDPA 与 BF16 归约的吞吐消融对比](figures/optimization-recompute-parallelism.png)](figures/optimization-recompute-parallelism.png)

图 1 左图横轴为每卡微批次 `B`，纵轴为八卡总吞吐（样本/s），红叉标出实测 `CUDA OOM` 边界；右图为固定批次下并行策略与算子消融的横向对比（8×H800，三视角 H50，预载 GPU 固定窗口）。

| 重算策略与实验项 | Model YAML | 并行与归约 | 每卡 `B`（全局） | 状态 | 八卡样本/s ↑ | 单步 ms ↓ | 单卡分配 GiB ↓ | 有效 MFU（%） | 估算 HFU（%） | 作业 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 关闭重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · FP32 | 4（32） | 成功 | 72.67 | 440.38 | 25.89 | 12.88 | 12.88 | 20294 |
| 关闭重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · FP32 | 8（64） | 成功 | 116.31 | 550.27 | 45.25 | 20.62 | 20.62 | 20294 |
| 关闭重算（峰值） | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · FP32 | 12（96） | 成功 | 143.23 | 670.26 | 64.84 | 25.39 | 25.39 | 20294 |
| 关闭重算（抖动） | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · FP32 | 13（104） | 成功 | 82.66 | 1258.15 | 69.72 | 14.65 | 14.65 | 20294 |
| 关闭重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · FP32 | 14（112） | OOM | — | — | — | — | — | 20294 |
| 仅 Generator 重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · BF16 | 64（512） | OOM | — | — | 73.58+ | — | — | 20421 |
| 仅 Generator 重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP2 · BF16 | 64（512） | OOM | — | — | 69.90+ | — | — | 20421 |
| 仅 Generator 重算（Packed） | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · BF16 | 64（512） | OOM | — | — | 75.67+ | — | — | 20424 |
| 全量重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · BF16 | 64（512） | 成功 | 182.63 | 2803.41 | 29.41 | 32.37 | 43.16 | 20421 |
| 全量重算（峰值） | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · BF16 | 123（984） | 成功 | **191.29** | 5144.04 | 53.52 | **33.91** | **45.21** | 20421 |
| 全量重算 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | FSDP1 `FULL_SHARD` · BF16 | 160（1280） | OOM | — | — | — | — | — | 20421 |

核心结论：

- **完全关闭重算打不过全量重算配大 batch**：关闭重算虽在 `B8` 比开重算快约 31%，但单卡在 `B12`（`143.23 样本/s`）即触顶，`B13` 触发 allocator 抖动掉至 `82.66 样本/s`，`B14` 直接 OOM；未做 GELU 融合的 Flax 配方（`pi05-openpi`、`pi05-video-vit`）关闭重算在 `B8` 即 OOM（最大仅跑通 `B7`）。
- **流级选择性重算（只开 Generator）在 `B64` 必然 OOM**：90% 以上的激活显存位于 Understander（27 层 SigLIP + 18 层 2B 语言塔），仅对 300M Action Expert 开重算无法释放足够显存。

## 并行策略、FSDP2、Vision SDPA 与 BF16 归约消融 {#parallelism-fsdp2}

在同一 `pi05` 配方上，作业 `20294`（FP32 归约、关重算）比较了 `DDP`、`FSDP1 SHARD_GRAD_OP` 与 `FSDP1 FULL_SHARD`；作业 `20421`（Round 2 四轴消融）依次叠加了 Triton `add+RMSNorm` 融合、Vision SDPA、BF16 梯度归约以及 **FSDP2**；作业 `20424`（Round 3）进一步验证了 **Packed QKV** 与超大容量（`B144`–`B160`）。

| 实验组 | 并行策略 | 重算与归约 | 每卡 `B` | 状态 | 八卡样本/s ↑ | 单步 ms ↓ | 单卡分配 GiB ↓ | 作业 |
|---|---|---|---:|---|---:|---:|---:|---:|
| DDP 基线 | DDP | 关重算 · FP32 | 4 | 成功 | 68.04 | 470.32 | 75.27 | 20294 |
| DDP 容量边界 | DDP | 关重算 · FP32 | 5 / 8 | OOM | — | — | — | 20294 |
| FSDP1 `FULL_SHARD` | FSDP1 `FULL_SHARD` | 关重算 · FP32 | 8 | 成功 | 116.31 | 550.27 | 45.25 | 20294 |
| FSDP1 `SHARD_GRAD_OP` | FSDP1 `SHARD_GRAD_OP` | 关重算 · FP32 | 8 | 成功 | 130.95 | 488.73 | 49.53 | 20294 |
| FSDP1 `SHARD_GRAD_OP` 边界 | FSDP1 `SHARD_GRAD_OP` | 关重算 · FP32 | 12 | 成功 | 91.39 | 1050.41 | 69.13 | 20294 |
| Round 2 · `+Triton add-RMS`（Vis Eager） | FSDP1 `FULL_SHARD` | 关重算 · FP32 | 8 | 成功 | 145.25 | 440.61 | 42.03 | 20421 |
| Round 2 · `+Vision SDPA` | FSDP1 `FULL_SHARD` | 关重算 · FP32 | 8 | 成功 | 148.71 | 430.38 | 40.75 | 20421 |
| Round 2 · `+BF16 梯度归约` | FSDP1 `FULL_SHARD` | 关重算 · BF16 | 8 | 成功 | **157.04** | 407.54 | 40.76 | 20421 |
| Round 2 · **FSDP2** | FSDP2 | 关重算 · BF16 | 8 | 成功 | 151.53 | 422.36 | 41.21 | 20421 |
| Round 2 · `Vision Eager` | FSDP1 `FULL_SHARD` | 全重算 · FP32 | 64 | 成功 | 174.78 | 2929.45 | 29.42 | 20421 |
| Round 2 · `+Vision SDPA` | FSDP1 `FULL_SHARD` | 全重算 · FP32 | 64 | 成功 | 181.61 | 2819.27 | 29.41 | 20421 |
| Round 2 · `+BF16 梯度归约` | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 64 | 成功 | **182.63** | 2803.41 | 29.41 | 20421 |
| Round 2 · FSDP1 + BF16 归约 | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 123 | 成功 | **191.29** | 5144.04 | 53.52 | 20421 |
| Round 2 · **FSDP2** | FSDP2 | 全重算 · BF16 | 123 | 成功 | 190.64 | 5161.49 | 54.60 | 20421 |
| Round 3 · Packed QKV | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 64 | 成功 | 178.76 | 2864.18 | 32.77 | 20424 |
| Round 3 · Packed QKV | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 123 | 成功 | 187.26 | 5254.82 | 53.56 | 20424 |
| Round 3 · Packed QKV | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 144 | 成功 | 180.33 | 6388.38 | 65.21 | 20424 |
| Round 3 · Packed QKV（抖动） | FSDP1 `FULL_SHARD` | 全重算 · BF16 | 152 / 160 | 成功 | 166.57 / 120.45 | 7300 / 10627 | 68.26 / 71.32 | 20424 |

核心结论：

- **单切 FSDP2 没有超过 FSDP1**：在 Eager（未配合整层 `torch.compile`）条件下，`B8` 关重算时 FSDP2（`151.53`）慢于 FSDP1 + BF16 归约（`157.04`）；`B123` 全重算时 FSDP2（`190.64`，`54.60 GiB`）与 FSDP1（`191.29`，`53.52 GiB`）基本打平且略多占 `1.08 GiB`。此外，H800 驱动 `570.172.08` + Torch `2.8.0+cu128` 下 FSDP2 进程退出阶段偶发 PTX 清理 `SIGSEGV`，需设置 `CUDA_FORCE_PRELOAD_LIBRARIES=1`（见 [CI 排查记录](../../development/ci.md#self-hosted-runner)）。
- **DDP 与 `SHARD_GRAD_OP` 仅适合极小 batch**：DDP 在 `B5` 即 OOM；`SHARD_GRAD_OP` 在 `B8` 领先 `FULL_SHARD` 12.6%（`130.95` vs `116.31`），但到 `B12` 因显存逼近上限（driver 99.97%）退化至 `91.39`。
- **Vision SDPA 与 BF16 归约收益明确**：`B64` 下 Vision SDPA 带来 **+3.9%**（`174.78 → 181.61`），`B8` 下 BF16 归约带来 **+5.6%**（`148.71 → 157.04`）。
- **Packed QKV 未胜出**：同等条件下 Packed QKV 在 `B64`/`B123` 均比标准 `pi05` 慢约 2%，且 `B144` 以上进入显存分配器抖动区（`B160` 掉至 `120.45 样本/s`）。

## 前缀右填充裁剪（未采纳） {#prefix-trim}

作业 `20298`（8×H800，`B8` 关重算）测试了在进入模型前裁掉 batch 公共右填充（前缀位置从 `968` 缩至 `912`）：

| 动作注意力配置 | 原始 968（样本/s） | 裁剪 912（样本/s） | 增速 | 单卡分配 GiB | 首步速度场最大绝对差 ↓ | 结论 |
|---|---:|---:|---:|---:|---:|---|
| Torch SDPA | 115.83 | 118.46 | +2.27% | 45.25 → 43.17 | 0.01687 | 拒绝（超重复运行数值容差） |
| FP32 QK/softmax eager | 114.46 | 116.21 | +1.53% | 45.25 → 43.18 | 0.01716 | 拒绝（超重复运行数值容差） |
| FA2 请求（稠密 mask 回退 SDPA） | 115.64 | 118.50 | +2.47% | 45.25 → 43.17 | 0.01687 | 拒绝（超重复运行数值容差） |

裁剪虽节省约 `2.08 GiB/卡` 并提速 1.5%–2.5%，但改变了 BF16 序列形状下的归约次序，导致首步归一化动作速度场偏移 `max_abs ≈ 0.017`（超出独立对照容差），因此保留固定 `968` 位置输入。

## B8 GPU Kernel 时间归因 {#kernel-attribution}

作业 `20150` 在 `H800-node14` 的 rank 0 上用 Nsight Systems 采集了 `B8` 单次更新的前向+反向 NVTX 窗口内各类 GPU Kernel 累计时长（注意不同流可并行重叠，总和大于墙钟步长）。

[![B8 单次更新前向与反向窗口内各类 GPU Kernel 累计时长堆叠图，展示 Flax GELU、Torch GELU 与 RLinf 在 GEMM、NCCL 与 Elementwise 乘法上的耗时差异](figures/kernel-attribution-b8.png)](figures/kernel-attribution-b8.png)

图 2 横轴为 rank 0 在前向+反向 NVTX 窗口内累计的 GPU Kernel 时长（ms），纵轴为不同 Model YAML 与重算配置，颜色区分 GEMM、NCCL、Multiply/Elementwise、Copy/Cast 与 Mask/Select 五类算子。

| 预设简称 | 重算 | NCCL ms | GEMM ms | Copy/Cast ms | Multiply ms | Mask/Select ms |
|---|---|---:|---:|---:|---:|---:|
| `native_und_state_pi05`（Flax SDPA） | 开 | 191.4 | 197.6 | 96.5 | **246.1** | 9.0 |
| `native_und_state_pi05_mot_attention_..._eager` | 开 | 158.9 | 224.5 | 95.6 | **240.2** | 12.8 |
| `video_vit_und_state_pi05`（T=1） | 开 | 191.8 | 198.1 | 96.7 | **246.6** | 9.0 |
| `native_und_state_pi05_gelu_tanh_torch_gelu`（`pi05`） | 开 | 174.0 | 200.2 | 69.1 | **75.6** | 9.4 |
| `..._gelu_tanh_torch_gelu_..._flash_attention_2`（回退 SDPA） | 开 | 171.8 | 200.3 | 68.9 | **75.9** | 9.2 |
| `native_und_state_pi05_rlinf` | 开 | 154.1 | 227.4 | 63.0 | **44.1** | 12.7 |
| `native_und_state_pi05_gelu_tanh_torch_gelu`（`pi05`） | 关 | 168.0 | 166.3 | 48.3 | 62.2 | 4.4 |
| `native_und_state_pi05_rlinf` | 关 | 162.2 | 163.3 | 50.6 | 39.8 | 9.0 |

归因直接解释了两件事：一是把展开的 Flax tanh-GELU 换成 PyTorch tanh-GELU + Triton 融合算子后，Elementwise 乘法耗时从 **246.1 ms** 骤降至 **75.6 ms**（降幅 69%），这是 `pi05` 吞吐翻倍的主因；二是优化后剩余耗时的大头已经集中在 **GEMM** 与 **NCCL**，单纯替换中等序列长度（~1000 token）的 Attention 后端收益有限。

## 尚未验证的后续优化方向 {#unverified-frontiers}

以下方向尚未在 8×H800 上完成端到端 `pi05` 训练闭环实测，不计入当前已验证数据：

- **FP8 训练**：当前全链路为 BF16 计算（有效 MFU 峰值 `33.9%`），尚未在 `pi05` 上实测 TransformerEngine / `torchao` FP8 训练的吞吐与数值收敛。
- **逐层 / 算子级选择性重算（SAC）**：目前只测过全开、全关与 `genonly` 三种流级开关，尚未测 Understander 逐层部分重算或仅重算非 GEMM 激活的 SAC 策略。
- **FSDP2 + 整块 `torch.compile` 联合**：已单测 FSDP2（Eager 下未超 FSDP1）与单算子/推理侧 `torch.compile`，尚未完成 FSDP2 与 Transformer block 级全图 `torch.compile` 的联合训练基准。
- **MoT `FlexAttention` / batched varlen FA2/FA3**：当前 `flash_attention_2` 在 `batch > 1` 的显式稠密掩码下回退至 `torch_sdpa`（见 [FA2 首步计数](throughput.md#fa2)），尚未为 MoT 块掩码接入 `FlexAttention`。
