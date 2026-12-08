# ManuFacet H50 上的 20 次 GPU 配对更新

2026-11-28，八份 Enactive π₀.₅ Model YAML 在 ManuFacet 的 CPU 装配任务上各完成连续 20 次全参数更新，与官方 OpenPI JAX 作业 20598 逐步配对。第 20 次更新**前**，八份配置的速度场对 JAX 的 RMSE7 为 **0.014533–0.023935**。第 20 次更新**后**，在同一批 8 个留出窗口上，归一化动作对同步 JAX 策略的 RMSE 为 **0.009105–0.019136**。

8/8 指八份配置都有训练和留出动作记录。JAX 全程使用 8 张 H800，Enactive 的主测包括 3 份八卡配置和 5 份两卡配置。下表用现行文件名标识仍保留的四份 YAML，其余四份沿用作业提交时的文件名。索引给出了图例、CSV 所用历史名与现行名的对应关系。[配置名与图例映射](index.md#config-map) · [各配置的作业、卡数与结果](data/gpu_training/enactive/backfill/monitor/conclusion.json)

## 配对更新与捕获范围

双方从同源 π₀.₅ base 开始训练，使用 BF16 计算和 FP32 主权重。作业 20598 从官方 Orbax 权重初始化，在 `H800-node14` 上用 JAX 0.6.2 和 Optax 0.2.4 完成训练。双方的 AdamW 均使用固定学习率 1×10⁻⁵、β₁ = 0.9、β₂ = 0.95、ε = 1×10⁻⁸、权重衰减 0，全局梯度范数裁剪上限为 1。[官方八卡运行核验](data/gpu_training/official/audit-20598.json)

每步按同一份交换清单取 8 个样本槽，20 步共使用 160 个槽位，循环读取 64 条固定训练输入。每个槽都有自己的三视角 224 × 224 当前帧、状态、文本、动作、噪声 `noise` 和时间 `time`。图像已预处理，训练关闭随机图像增强。为核验显式传入噪声和时间的实现，官方原生损失和配对版本另用同一组随机值比较了 8 × 50 个损失项。两者的均值均为 0.072917953，400 项的最大绝对差为 0。[训练交换清单](data/gpu_training/exchange/manifest.json) · [原生损失对照](data/gpu_training/official/run/native-control.json)

双方逐步保存 8 × 50 × 32 的速度预测、裁剪前全局梯度范数，以及动作输出投影的完整 FP32 梯度和更新前后参数（32 × 1024）。速度误差可以按样本复算，投影梯度已在全局 batch 上聚合。JAX 另存每个参数叶子的梯度 RMS。存档中逐元素梯度差的比较范围限于聚合后的输出投影。

两份需要适配结构的配置另有初始化核验。作业 20618 逐元素核对了 RLinf 配方的 163 个张量（输出投影及 27 层视觉 Q/K/V 权重和偏置），以及 VideoViT 的 61 个张量（输出投影和附加时间模块）。本次 VideoViT 每个视角使用一帧。[初始化张量核验](data/gpu_training/enactive/backfill/cpu-initializers.json)

## 同一份 Flax SDPA 的 2 卡与 8 卡对照 {#topology}

八卡主测（20599）和两卡复跑（20615）每步读取相同的 8 条样本，每卡每次前向处理 1 条。八卡每次更新用 1 个微步，两卡每次更新累积 4 个微步，每个微步将损失除以 4 再反传。两种拓扑都在汇集 8 个槽后做一次全局裁剪和一次 AdamW 更新。主测的 160 行中，Flax SDPA 取八卡作业，两卡复跑单列作对照。

表中动作来自训练前后的留出推理。末步速度场取第 20 次更新前的训练预测，投影参数取这次更新后的 FP32 权重。两卡对 JAX 的投影 RMSE 由两份末步记录的 `after` 张量复算。

| Model config YAML 文件名 | 比较双方 | 更新前动作 RMSE | 20 次更新后动作 RMSE | 第 20 步速度场 RMSE7 | 第 20 次更新后投影参数 RMSE |
|---|---|---:|---:|---:|---:|
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | Enactive 2 卡 / Enactive 8 卡 | 0 | 0.00741997 | 0.0122684 | 2.43212e-06 |
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | Enactive 2 卡 / JAX 8 卡 | 0.005137 | 0.015240 | 0.023455 | 1.3230e-05 |
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | Enactive 8 卡 / JAX 8 卡 | 0.005137 | 0.009105 | 0.014533 | 1.2875e-05 |

首行对比同一 YAML 的两次运行。2,800 个留出动作坐标在训练前逐元素相同，训练后相差 0.00741997 RMSE。这个差值包含卡数、梯度累积和集体归约顺序的共同影响。比较五份两卡配置时，同卡数的 Flax SDPA 基线对官方 JAX 的动作 RMSE 为 0.015240，两卡 Flax eager（joint）和 Flax FA2 请求分别为 0.012900、0.010166。

## 八份配置的逐步训练轨迹

每份配置都有第 1–20 步的记录，共 160 行，按交换输入的步号和 SHA-256 与作业 20598 配对。每个点的速度和损失取该次优化器更新**前**的前向。速度场 RMSE7 直接比较 Enactive 与 JAX 的预测。训练 MSE7 则将各自的预测与同一步的目标 `noise − actions` 比较。两者都对 `action_mask` 选中的前七维等权统计，每步共 8 × 50 × 7 = 2,800 个元素。

[![八份 YAML 在 20 次配对更新中的速度场、训练损失、梯度和投影更新轨迹](figures/training-trajectories.png)](figures/training-trajectories.png)

图例 01–08 对应下表。左上为速度场 RMSE7，右上黑色虚线为官方对目标的 MSE7。中排为原生损失之差（Enactive 减 JAX）和全局梯度范数绝对差除以官方范数。下排为投影梯度相对 L2 和单步投影更新 RMSE。[160 行逐步指标](data/gpu_training/analysis/steps.csv) · [8 份末步汇总](data/gpu_training/analysis/final.csv)

| 图例 | Model config YAML 文件名 | 速度场 RMSE7（第 1 → 20 步） | 第 20 步预测对目标的 MSE7（Enactive / JAX） | 第 20 次更新后投影参数 RMSE | 累计投影更新相对 L2 |
|---:|---|---:|---:|---:|---:|
| 01 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.011012 → 0.014533 | 0.017559 / 0.017516 | 1.2875e-05 | 0.17219 |
| 02 | `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.011080 → 0.016420 | 0.017584 / 0.017516 | 1.3140e-05 | 0.17573 |
| 03 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.011229 → 0.021204 | 0.017690 / 0.017516 | 1.3297e-05 | 0.17783 |
| 04 | `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.011229 → 0.023935 | 0.017443 / 0.017516 | 1.3309e-05 | 0.17800 |
| 05 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.011136 → 0.020072 | 0.017665 / 0.017516 | 1.3077e-05 | 0.17490 |
| 06 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.011012 → 0.015998 | 0.017662 / 0.017516 | 1.2937e-05 | 0.17302 |
| 07 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.012905 → 0.020495 | 0.017574 / 0.017516 | 1.3149e-05 | 0.17586 |
| 08 | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.010809 → 0.016565 | 0.017493 / 0.017516 | 1.3033e-05 | 0.17430 |

八份配置的初始 FP32 输出投影均与 JAX 逐元素相等。Enactive 与 JAX 各自的 20 步记录内，相邻两步的投影也首尾相接，19 处均逐元素相等。投影误差覆盖全部 32 × 1024 个元素，先将 FP32 参数转为 FP64，再用 `after − before` 计算单步更新。相对 L2 用两侧向量之差的 L2 范数除以对应 JAX 向量的 L2 范数。表末列的向量取累计更新 `末步 after − 首步 before`。CSV 另列相对于 JAX 最终参数范数的 `final_projection_rel_l2`，分母为零的相对量留空。

## 原生训练损失与 MSE7、MSE32

该 base 保存的 `padded_denoise` 让有效时刻的全部 32 个通道参与去噪。每步从保存的预测对 `noise − actions` 独立复算平方误差，MSE7 对 2,800 个有效元素取均值，MSE32 对全部 12,800 个元素取均值。JAX 的原生训练目标覆盖 32 维。表中列出原生损失首末值，以及原生损失与两种复算值在 20 步内的最大绝对差。

| Model config YAML 文件名 | 构建记录的归约 / 填充 | 原生损失（第 1 → 20 步） | 与 MSE7 最大绝对差 | 与 MSE32 最大绝对差 |
|---|---|---:|---:|---:|
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | `masked_mean` / `padded_denoise` | 0.068600 → 0.004303 | 0.17110 | 3.4902e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | `masked_mean` / `padded_denoise` | 0.068677 → 0.004307 | 0.17233 | 2.6364e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | `masked_mean` / `padded_denoise` | 0.068202 → 0.004338 | 0.17505 | 3.4923e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | `masked_mean` / `padded_denoise` | 0.068202 → 0.004270 | 0.17404 | 2.2325e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | `masked_mean` / `padded_denoise` | 0.068653 → 0.004319 | 0.17257 | 3.6973e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | `masked_mean` / `padded_denoise` | 0.068600 → 0.004331 | 0.17352 | 3.9604e-09 |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | `dense_mean` / `padded_denoise` | 0.067819 → 0.004297 | 0.17371 | 8.4996e-09 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | `masked_mean` / `padded_denoise` | 0.068791 → 0.004286 | 0.17054 | 3.0278e-09 |
| 官方 OpenPI JAX（20598） | 全 32 维均值 | 0.068344 → 0.004284 | 0.16519 | 5.1783e-09 |

八份配置的原生训练损失与 MSE32 的最大绝对差均小于 8.5×10⁻⁹，包括构建归约为 `masked_mean` 的七份配置。比较有效动作维上的训练误差时，逐步 CSV 中对应的两列为 `mse7` 和 `official_mse7`。

## 训练前后的开环动作与数据误差

在第 1 次更新前和第 20 次更新后，两侧都在相同的 8 个留出窗口上做十步去噪。窗口各来自一个与训练同源的 episode，起点与该 episode 的训练窗口至少相隔 250 帧。每个窗口固定 32 通道初始噪声，种子为 271828 加从 0 起的窗口序号。实际评分取七维归一化动作，每行共 8 × 50 × 7 = 2,800 个坐标。

两列「对 JAX」都与同一时点的官方策略配对。「动作变化差」先逐坐标计算两侧各自的训练后动作减训练前动作，再对两侧变化量之差求 RMSE。对数据的 MAE7 和 MSE7 则由各自 `holdout.npz` 中的 `before`、`after` 与同一组动作标签 `target` 复算。

| 图例 | Model config YAML 文件名 | 训练前对 JAX RMSE | 训练后对 JAX RMSE | 动作变化差 RMSE | 对数据 MAE7（前 → 后） | 对数据 MSE7（前 → 后） |
|---|---|---:|---:|---:|---:|---:|
| A1 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 0.005137 | 0.009105 | 0.009809 | 0.242232 → 0.144658 | 0.095730 → 0.050621 |
| A2 | `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.005121 | 0.012996 | 0.013093 | 0.242250 → 0.145526 | 0.095729 → 0.051395 |
| A3 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 0.006412 | 0.016258 | 0.015571 | 0.243622 → 0.146488 | 0.096481 → 0.052107 |
| A4 | `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.007130 | 0.019136 | 0.018469 | 0.244465 → 0.147627 | 0.097239 → 0.052924 |
| A5 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 0.005121 | 0.012900 | 0.013085 | 0.242250 → 0.145438 | 0.095729 → 0.051458 |
| A6 | `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 0.004479 | 0.010166 | 0.010024 | 0.241725 → 0.144610 | 0.095276 → 0.050817 |
| A7 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 0.006636 | 0.016767 | 0.017323 | 0.243777 → 0.147034 | 0.096844 → 0.052703 |
| A8 | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 0.004973 | 0.010785 | 0.011481 | 0.242966 → 0.144812 | 0.096216 → 0.050935 |
| 参照 | 官方 OpenPI JAX（20598） | — | — | — | 0.241765 → 0.142621 | 0.095245 → 0.049021 |

[![相同留出窗口上各配置在训练前和训练后对同步 GPU JAX 的动作 RMSE](figures/before-after.png)](figures/before-after.png)

圆点为训练前、菱形为 20 次更新后。八份配置对数据标签的平均绝对误差均下降，同一时点对 JAX 的动作 RMSE 均增大。官方 JAX 对标签的 MAE 在 7 个窗口下降，在 episode 893 的窗口上升。[逐窗口与总体动作误差，72 行 CSV](data/gpu_training/outcomes/paired-actions.csv)

[![第 20 次更新后按动作坐标与留出窗口分解的配对 RMSE 热图](figures/action-detail.png)](figures/action-detail.png)

两幅热图共用色标，行均为 A1–A8。左图每格比较一个动作坐标的 8 × 50 = 400 对数值，右图每格比较一个窗口的 50 × 7 = 350 对数值。以 A1（八卡 Flax SDPA）为例，逐坐标 RMSE 从夹爪的 0.002785 到 `rx` 的 0.011365，逐窗口 RMSE 从 episode 1018 的 0.004049 到 episode 1015 的 0.012376。逐坐标 CSV 还保留训练后 Enactive 减 JAX 的平均有符号偏差。[逐坐标误差，56 行 CSV](data/gpu_training/outcomes/action-coordinates.csv)

## 首步 MoT 实际执行的注意力后端

各作业的 `observed_first_forward` 记录了第 1 次更新、rank 0 首个单样本微步的调用。本表按该 YAML 的 MoT 数值约定和请求后端筛选返回记录，前缀中请求同一实现的调用也计入。两份请求 `flash_attention_2` 的配置在这个样本上各有 18 次因 `dense_attention_mask` 回退，实际执行 `torch_sdpa`。

| Model config YAML 文件名 | 作业（卡数 × 每卡微步） | MoT 数值约定 | 请求后端 | 实际后端 × 次数 | 执行情况或回退原因 |
|---|---|---|---|---|---|
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | 20599（8 × 1） | `scaled_dot_product` | `torch_sdpa` | `torch_sdpa` × 18 | 直接执行 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_bootstrap_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 20595（8 × 1） | `qk_softmax_fp32` | `torch_eager` | `torch_eager` × 18 | 直接执行 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 20599（8 × 1） | `scaled_dot_product` | `torch_sdpa` | `torch_sdpa` × 18 | 直接执行 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 20695（2 × 4） | `scaled_dot_product` | `flash_attention_2` | `torch_sdpa` × 18 | `dense_attention_mask` |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_qk_softmax_fp32_torch_eager.yaml` | 20697（2 × 4） | `qk_softmax_fp32` | `torch_eager` | `torch_eager` × 18 | 直接执行 |
| `enactive_layerwise__paligemma_action_native_und_state_pi05_mot_attention_scaled_dot_product_flash_attention_2.yaml` | 20698（2 × 4） | `scaled_dot_product` | `flash_attention_2` | `torch_sdpa` × 18 | `dense_attention_mask` |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 20699（2 × 4） | `qk_softmax_fp32` | `torch_eager` | `torch_eager` × 18 | 直接执行 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 20700（2 × 4） | `scaled_dot_product` | `torch_sdpa` | `torch_sdpa` × 18 | 直接执行 |

## 与 LIBERO H10 CI 和固定输入初测的区别

LIBERO H10 的正式 20 步 CI golden 使用 `sdpa` profile、`split` 训练以及该基准自己的固定输入与容差。ManuFacet 的固定输入初测在初始权重上运行，留出动作参照是作业 20592 的官方 **CPU JAX** 十步去噪输出，首步速度场参照则是官方 **PyTorch DDP**。本文两次留出动作的参照都来自作业 20598 的 **GPU JAX**，分别取初始化策略和完成 20 次配对更新的策略。动作误差描述这 8 个 H50 窗口上的开环表现，闭环任务成功率需要实际执行策略来测量。
