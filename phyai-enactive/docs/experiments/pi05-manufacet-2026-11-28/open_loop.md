# π₀.₅ 在 ManuFacet 固定窗口上的开环动作与五步训练稳定性

2026 年 11 月 27–28 日，八份 Enactive Model YAML 从同一份 π₀.₅ 转换权重出发，在 ManuFacet 的 CPU 装配任务上预测未来 50 步动作。固定输入和噪声后，隔天独立加载模型，八份配置都逐元素复现了各自的动作。只改变采样噪声，同一配置对数据标签的平均 MSE7 就可相差约 0.04。

官方 **CPU JAX** 作业 20592 用初始权重推理，Flax SDPA 对它的动作 RMSE 为 **0.005405**。在独立的 **GPU 配对训练**中，官方 JAX 作业 20598 用 8 张 H800 做 20 次全参数更新。八卡 Flax SDPA 在相同留出窗口上对同步 GPU JAX 的 RMSE，更新前为 **0.005137**，第 20 次更新后为 **0.009105**。该训练的全局 batch 为 8，Enactive 的三份配置用八卡各一个单样本微步，其余五份用两卡各累积四个微步。[GPU 配对训练与动作对照](alignment.md)

各表列出完整 Model YAML。四份现行配置按完整 SHA-256 与作业 20493 冻结的原件匹配，其余四份沿用测量时的文件名。原图和 CSV 保留历史名称，其中 *OpenPI eager* 指 Enactive 的 Flax eager（joint）参照，FA2 指配置请求的后端。[图例与历史文件名对照](index.md#config-map)

## 八个固定窗口如何评分

数据来自 ManuFacet-1K 的 `Facet0-1`，发布版为 `facet0_1_10hz_v1`。任务提示为 `Install the CPU in its socket.`。每个 episode 取一个 H50 窗口，输入起始帧的状态、提示词及按 `view1`、`hand`、`view2` 排列的三路图像。第三路是发布方提供的均值图。VideoViT 与其余配置同样只看一个时刻（`T=1`）。按 10 Hz 采样，预测步 1 对应起始帧，步 50 对应其后 4.9 秒。

| 窗口序号 | Episode | 评分帧号（含首尾） | 同 episode 的训练起始帧 | 初测噪声种子 |
|---:|---:|---|---|---:|
| 0 | 1015 | 105–154 | 1002 | 271828 |
| 1 | 1037 | 41–90 | 1955 | 271829 |
| 2 | 1009 | 1588–1637 | 2066、1263 | 271830 |
| 3 | 1018 | 630–679 | 991 | 271831 |
| 4 | 1019 | 1843–1892 | 580、1444 | 271832 |
| 5 | 893 | 1730–1779 | 2207 | 271833 |
| 6 | 995 | 2228–2277 | 1583 | 271834 |
| 7 | 1026 | 2575–2624 | 1929、1839 | 271835 |

训练 fixture 和留出窗口共享这八个源 episode。选窗要求同一 episode 内的起点至少相隔 250 帧，清单中的最近间隔为 325 帧。标签按 fixture 的 q01/q99 统计量归一化。动作掩码在 32 维中只启用前七维 `x`、`y`、`z`、`rx`、`ry`、`rz`、`gripper`。每个窗口计 50 × 7 = 350 个坐标，每份配置共 2,800 个，等权计算。MSE7 取预测与参照之差的平方均值，RMSE 取其平方根，MAE7 取绝对差均值。表中动作误差均以归一化坐标计。[固定窗口清单](data/quality/job-20493/holdout.json) · [逐窗口得分](data/quality/job-20493/windows.csv)

## 初始化动作与官方 CPU JAX 对齐

11 月 27 日 17:07:38–17:08:59（北京时间，下同），作业 20493 在 `H800-node14` 的八卡上每卡加载一份 YAML。Enactive 使用 `converted-base`、模型种子 42 和 BF16 autocast，调用 `get_action` 去噪 10 步。11 月 28 日，作业 20592 在同一节点以 JAX 0.6.2 的 CPU 后端运行官方 OpenPI `Pi0.sample_actions`，作业墙钟耗时 88 秒。两侧逐窗口核对图像、状态、提示 token 和掩码，每个窗口共用同一份 1 × 50 × 32 的 FP32 高斯初始噪声。官方返回 FP32 动作，评分取前七维。

表中 MSE7、MAE7 衡量采样动作离数据标签有多远。随后两列衡量实现之间的差距，分别以 Enactive eager 和官方 CPU JAX 的采样动作为参照。末列另取 **8 个固定训练样本**的 2,800 个有效坐标，将更新前的首步速度场与官方 OpenPI **PyTorch DDP** 的预测比较。[数据标签与 eager 参照](data/quality/job-20493/summary.csv) · [八份 YAML 对 CPU JAX 的动作差](data/actions-vs-openpi-jax.csv)

| 配置 | Model YAML（完整文件名） | 动作对数据 MSE7 ↓ | 动作对数据 MAE7 ↓ | 动作对 Enactive eager RMS | 动作对官方 CPU JAX RMSE | 初始速度场对官方 PyTorch RMSE |
|---|---|---:|---:|---:|---:|---:|
| Torch GELU + SDPA | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.096481 | 0.243622 | 0.005053 | 0.006266 | 0.009935 |
| Torch GELU + FA2 请求 | `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.097239 | 0.244465 | 0.005094 | 0.006993 | 0.009935 |
| VideoViT | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.096216 | 0.242966 | 0.002576 | 0.005266 | 0.009943 |
| RLinf 配方 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.096844 | 0.243777 | 0.004159 | 0.006366 | 0.010922 |
| Flax FA2 请求 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.095276 | 0.241725 | 0.002313 | 0.004910 | 0.009399 |
| Flax SDPA | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.095730 | 0.242232 | 0.000605 | 0.005405 | 0.009399 |
| Bootstrap eager | `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.095729 | 0.242250 | 0.000000 | 0.005393 | 0.009410 |
| Flax eager（joint） | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.095729 | 0.242250 | 0.000000 | 0.005393 | 0.010232 |

[![八份配置在八个固定窗口上的动作对数据 MSE7 热图](figures/mse7-fixed-windows.png)](figures/mse7-fixed-windows.png)

每格是一个窗口的 350 个动作坐标对数据标签的 MSE7。在基础种子 271828 下，逐配置平均为 **0.095276–0.097239**。按窗口看，八份配置在 episode 1037 上为 0.24260–0.24732，在 episode 1026 上为 0.02860–0.02941。

[![Enactive H800 动作与官方 CPU JAX 初始化动作的逐窗口和总体 RMSE](figures/action-parity-jax.png)](figures/action-parity-jax.png)

圆点是单个窗口对 CPU JAX 的动作 RMSE，菱形是汇集 2,800 个坐标后开方的总体 RMSE，八份配置介于 **0.004910–0.006993**。官方 CPU JAX 本身对数据标签的 MAE 为 **0.241037**。两份 Torch GELU 配置各有 6/8 个窗口对官方的 MAE 高于 Flax eager（joint）。实测差值包含 CPU 与 H800 后端、视觉和其余算子的共同影响。[三份配置的官方对照明细](data/official_holdout/jax-differences.csv) · [对应的 24 条逐窗口记录](data/official_holdout/jax-windows.csv)

官方 JAX 从原始 Orbax base 恢复了 51 个参数叶，以 BF16 加载权重。将同源官方转换产物与 Enactive 初始化来源按 BF16 逐张量比对，812 个张量中 811 个完全一致。差异项为动作专家的 `lm_head.weight`，官方采样器通过 `action_out_proj` 输出动作。[权重逐项核验](data/official_holdout/jax-weights.csv)

在训练样本上，两份 Torch GELU 对官方 PyTorch 首步速度场的 RMSE 均为 0.0099355。以官方速度场自身的 RMS 1.0807 为分母，得到相对 L2 误差 0.92%。[速度场全精度数据](data/initial-velocity.csv)

## B8 全重算的五步训练稳定性

11 月 27 日，每份 YAML 在 **8 张 H800、每卡 B8、全局 batch 64** 下，用同一批 64 条三视角样本连续更新 5 次，种子为 42。五份配置取自作业 20111，三份取自 20492。Enactive 使用 FSDP `FULL_SHARD`、BF16 计算和 FP32 梯度归约，理解器与生成器均开启梯度检查点。下表的损失是八卡训练损失的均值，范数是 FSDP 裁剪前的全局梯度范数。

| 图列 | Model YAML（完整文件名） | 损失（首 → 末） | 裁剪前范数（峰 → 末） | 首步 / 稳态均时（秒） | 稳态 CV | 来源作业 |
|---:|---|---:|---:|---:|---:|---:|
| 01 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.071859 → 0.020006 | 1.7064 → 0.1698 | 2.392 / 1.034 | 0.14% | 20111 |
| 02 | `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.071865 → 0.020343 | 1.7063 → 0.1718 | 2.311 / 1.035 | 0.11% | 20111 |
| 03 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.071817 → 0.020112 | 1.7092 → 0.1700 | 2.316 / 1.090 | 0.29% | 20111 |
| 04 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.071859 → 0.020066 | 1.7073 → 0.1680 | 2.213 / 1.037 | 0.87% | 20111 |
| 05 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.071401 → 0.020424 | 1.6893 → 0.1706 | 35.513 / 0.715 | 0.27% | 20111 |
| 06 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.071615 → 0.020439 | 1.6924 → 0.1714 | 7.775 / 0.657 | 0.53% | 20492 |
| 07 | `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.071615 → 0.020524 | 1.6924 → 0.1735 | 12.992 / 0.662 | 0.32% | 20492 |
| 08 | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.071813 → 0.020092 | 1.7051 → 0.1677 | 18.185 / 0.714 | 0.42% | 20492 |

[![八份配置五次实际更新的损失、裁剪前全局梯度范数和单步耗时](figures/trajectories.png)](figures/trajectories.png)

图列 01–08 对应本表。每一行共用纵轴，梯度面板虚线为裁剪阈值 1.0，耗时面板为对数轴。步号从 0 开始，阴影内的步 0、1 是实际执行的预热更新。每步在设备同步后开始计时，直至优化器更新并再次同步，取八卡中最长的时长。稳态均时只取步 2–4，CV 是这三步的样本标准差除以均值。RLinf 配方首步耗时 35.513 秒，为稳态均值的 49.7 倍。首步计时还包含 Python 调用跟踪、张量捕获及部分 CPU 拷贝，原记录只给出合计时间。[五步汇总与计时](data/stability/summary.csv)

40/40 条逐步记录与原始 JSON、训练日志一致。损失、范数和耗时均有限，耗时为正，rank 0 时间戳与步号有序。八份配置的损失均在第二次更新（步 1）暂时升高，末步均低于首步。范数超过 1.0 的 8 次全部发生在首步。每份配置只有一个种子和一个固定批次，配置间还有损失归约差异，这五步描述的是短程优化与计时表现。[40 条逐步记录](data/stability/steps.csv)

## 八个 episode 的分步与分维动作误差

用作业 20493 的初始化预测，按 episode、任务及连续帧号从源 Parquet 重取动作，再用同一组 q01/q99 统计量重建标签。八份归档中的目标均与重建的 8 × 50 × 7 个坐标逐元素相等，各配置同一窗口的输入及噪声哈希也相同。这里的步号是一次采样输出的动作在预测序列中的位置。前 10 步指 1–10，后 10 步指 41–50。[64 条窗口与哈希核验记录](data/action_error/episode_checks.csv)

| 图中编号 | Model YAML（完整文件名） | H50 MAE | 前 10 步 MAE | 后 10 步 MAE | H50 RMSE |
|---|---|---:|---:|---:|---:|
| Y1 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.242232 | 0.182516 | 0.306056 | 0.309402 |
| Y2 | `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.242250 | 0.182536 | 0.306082 | 0.309401 |
| Y3 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.243622 | 0.184194 | 0.306796 | 0.310614 |
| Y4 | `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.244465 | 0.184429 | 0.308155 | 0.311832 |
| Y5 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.242250 | 0.182536 | 0.306082 | 0.309401 |
| Y6 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.241725 | 0.182294 | 0.305393 | 0.308669 |
| Y7 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.243777 | 0.183899 | 0.307458 | 0.311198 |
| Y8 | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.242966 | 0.183142 | 0.306628 | 0.310186 |

[![初始化动作在预测步 1–50 上的平均 MAE 与八个 episode 的四分位带](figures/horizon.png)](figures/horizon.png)

八份配置的后 10 步 MAE 均高于前 10 步。实线在每个预测步平均 8 个 episode × 7 个坐标的绝对误差。阴影先对每个 episode 的七维取 MAE，再取八个 episode 的第 25 至 75 百分位，显示同一步上各窗口的差异。[配置汇总](data/action_error/summary.csv) · [逐预测步误差](data/action_error/by_step.csv)

[![七个归一化动作维度在八份配置中的 MAE 热图，行号对应 Y1–Y8](figures/dimensions.png)](figures/dimensions.png)

每个热图格汇集一个维度的 400 个值。按平方误差分解，**8/8 份配置均以 `x` 维贡献最大，占总平方误差的 24.6%–25.0%**。全精度 CSV 同时保留 MAE、MSE、RMSE 和有符号偏差（预测减标签的均值）。细分到「预测步 × 维度」时，每格含八个配对 episode 的观测。[逐有效维度](data/action_error/by_dimension.csv) · [预测步 × 维度](data/action_error/step_dimension.csv)

## 同种子复测与三个配对噪声种子

11 月 28 日 08:42:24–08:44:18，作业 20588 在 `H800-node14` 的八张 H800 上各加载一份 YAML，沿用模型种子 42、BF16 autocast、`get_action` 十步去噪及同一组起始帧。每个窗口的噪声由 CPU Torch 生成器用「基础种子 + 从 0 起的窗口序号」生成。每份 YAML 用 271828 采样两轮，再用 314159、161803 各采样一轮，共 4 轮 × 8 窗口 × 8 份配置 = **256 次新推理**。同一窗口同一种子的噪声哈希在八份配置间相等，三个基础种子对应三份不同噪声。

| Model YAML（完整文件名） | MSE7 · 271828 | MSE7 · 314159 | MSE7 · 161803 | 同种子重复的最大动作绝对差 |
|---|---:|---:|---:|---:|
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.095730 | 0.087903 | 0.127287 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.095729 | 0.087934 | 0.127245 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.096481 | 0.089081 | 0.128696 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.097239 | 0.089381 | 0.129371 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.095729 | 0.087934 | 0.127245 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.095276 | 0.087672 | 0.127057 | 0 |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.096844 | 0.089151 | 0.129273 | 0 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.096216 | 0.088263 | 0.127640 | 0 |

[![三个基础噪声种子下各配置的 MSE7 及相对 Enactive eager 的配对差](figures/paired-seeds.png)](figures/paired-seeds.png)

每个点等权平均八个窗口，每个基础种子只计一轮。右图先在每个窗口减去同种子 Flax eager（joint）的 MSE7，再平均，负值表示该配置在这些配对窗口上的误差较低。固定 YAML 时，三个种子间平均 MSE7 的极差为 **0.039312–0.040122**。固定基础种子 271828 时，八份 YAML 间的极差为 **0.001963**。[每轮 MSE7、MAE7 与配对差](data/repeat/summary.csv) · [逐窗口与噪声哈希](data/repeat/windows.csv)

以种子 271828 的首轮预测为参照，作业内第二轮和作业 20493 独立加载的预测，在每份配置的 2,800 个坐标上最大绝对差均为 0。Bootstrap eager 与 Flax eager（joint）在三个基础种子下也分别给出了逐元素相等的动作。[同作业与跨作业复测](data/repeat/repeat-check.csv)

这些观测量化了共同初始化在八个同源窗口上的开环误差、随预测步的变化和采样复现性。闭环装配成功率、跨 episode 或跨任务的泛化、多帧 VideoViT 的表现，以及长期训练收敛，都需要各自的独立评测。
