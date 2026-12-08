# 模型 YAML 逐文件索引

`scripts/configs/models/` 有 42 份模型配置。`cli/presets/models.yaml` 为其中 38 份登记了正式入口，共有 22 个别名。下表的 CLI 列优先列出别名，其余列出正式入口。“传路径”表示用 `scripts/configs/models/` 加该行文件名代替预设。RLT 两个阶段各自选择对应的完整 Model：Stage 1 用仅含底座与 `model.rlt` 的模型（如 `pi05-rlt`），Stage 2 离线拟合与在线 episode 共用带 `model.rlt_head` 的完整 Model（如 `pi05-rlt-actor-critic`）。用 `enactive config resolve model pi05-rlt-actor-critic` 可核对短名指向的文件。[配置与 preset 的解析规则](index.md#model-preset-aliases)

## 逐层动作生成（30 份）

`model_type: layerwise` 配合 `generator_core: action_flow` 时，理解器提供逐层前缀 K/V，动作生成器通过流匹配预测连续动作。`gen_state` 把数值状态送进生成器，`und_state` 把状态交给理解器侧的提示词模板。`native` 使用后端原生视觉编码，`video_vit` 在视觉塔内融合时间信息，`current_only` 指语言模型只接收当前时刻的视觉 Token。[动作生成核心](../architecture/models/layerwise_action_flow.md) · [状态输入](../architecture/state_input.md) · [视觉记忆](../architecture/visual_memory.md)

### PaliGemma 与 π₀.₅（9 份）

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml` | `pi05` | 常规原生视觉单帧训练，语言前缀、MoT 动作注意力和 SigLIP 视觉注意力都显式选 Torch SDPA，配 PyTorch tanh-GELU。 |
| `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | 传路径 | ManuFacet 历史测速的基础配方，独立语言前缀沿用文本组件，MoT 与视觉选 SDPA，Torch tanh-GELU 配合 Triton 融合的 GLU、RMSNorm、RoPE 和门控残差。 |
| `enactive_layerwise__paligemma_action_native_und_state_rlt_gelu_tanh.yaml` | `pi05-rlt` | RLT Stage 1 优化版特征 Model：只声明底座与 `model.rlt` 表征分支（不含 `model.rlt_head`）。沿用 Torch tanh-GELU、MoT 与视觉 SDPA、Triton 融合 GLU，独立语言前缀仍沿用文本组件。 |
| `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml` | `pi05-rlt-actor-critic` | RLT Stage 2 优化版完整 Model：沿用 `pi05-rlt` 的冻结特征与算子，并增加同级 `model.rlt_head`（`identity` Actor、标准差 `0.002` 与带投影双 Q），供离线拟合与在线 episode 共用。 |
| `enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml` | `pi05-rlt-eager` | RLT Stage 1 eager 特征 Model：只声明底座与 `model.rlt` 表征分支（不含 `model.rlt_head`），MoT 用 `qk_softmax_fp32 / torch_eager`，Flax tanh-GELU 与 GLU 也用 eager，动作专家宽度随初始化策略。 |
| `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_mot_attention_qk_softmax_fp32.yaml` | `pi05-rlt-actor-critic-eager` | RLT Stage 2 eager 完整 Model：沿用 `pi05-rlt-eager` 的冻结特征与算子，并声明 `tanh` Actor、标准差 `0.002` 与无投影双 Q，供 Cobot 等 eager 配方复用。 |
| `enactive_layerwise__paligemma_action_native_und_state.yaml` | `pi05-openpi` | OpenPI 数值参考使用 MoT SDPA、Flax tanh-GELU 和 eager GLU，LIBERO H10 的 20 步对照采用 `split` 训练。 |
| `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | `pi05-rlinf` | RLinf 数值对照采用 packed 视觉 QKV 和 `torch_mha`，训练走 `joint`、FP32 QK/softmax 的 eager MoT，MLP 选 erf-GELU 和编译 GLU。 |
| `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | `pi05-video-vit` | 需要视觉历史时选这份，每四层用 `joint_causal` VideoViT 融合历史并输出当前帧，Flax tanh-GELU 选一阶 Triton 查表。 |

`pi05-rlt` 与 `pi05-rlt-actor-critic` 的正式入口分别是 `layerwise-paligemma-action-native-und-rlt-gelu-tanh` 和 `layerwise-paligemma-action-native-und-rlt-actor-critic-gelu-tanh`；对应的 eager 配对是 `pi05-rlt-eager` 与 `pi05-rlt-actor-critic-eager`。四份 RLT 的表征模块规格相同，编码器和解码器各 2 层、8 个头，将长度上限 1024 的前缀压成一个 2048 维 `z_rl`，再重建停止梯度的有效前缀。复现 Cobot 的 eager 实验时，Stage 1 选 `pi05-rlt-eager`、Stage 2 选 `pi05-rlt-actor-critic-eager`，并匹配原实验的绝对关节目标和归一化。[表征 Token](../architecture/models/representation_tokens.md) · [RLT 第一阶段](../training/rlt.md#stage-1-feature-checkpoint)

#### 训练速度的实测范围

2026 年 11 月 26–27 日的 ManuFacet H50 对照将三视角当前帧（每路 T=1）预载到 8 张 H800，采用 FSDP1 全分片、BF16 计算和全量激活重算。下表是每卡 B64、FP32 梯度归约的八卡合计吞吐。前两行来自作业 `20492` 的复测，后两行取同协议 `large_batch_matrix` 的首个验证运行。[计时协议](../experiments/pi05-manufacet-2026-11-28/throughput.md#protocol) · [逐项计时 CSV](../experiments/pi05-manufacet-2026-11-28/data/review-job-20492.csv)

| 本页对应配方 | 测速作业记录的原始 YAML 路径 | 原件 SHA-256 前 12 位 | 八卡样本/秒 |
|---|---|---|---:|
| 独立语言前缀沿用文本组件的 tanh-GELU 基线 | `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_pi05_gelu_tanh_torch_gelu.yaml` | `19ba56992abe` | 180.86 |
| VideoViT 单帧（`pi05-video-vit`） | `scripts/configs/models/enactive_layerwise__paligemma_action_video_vit_und_state_pi05.yaml` | `cfa81cde27a0` | 163.49 |
| Enactive 的 packed QKV 配方（`pi05-rlinf`） | `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_pi05_rlinf.yaml` | `c6dda58b00f4` | 132.98 |
| Flax tanh-GELU + SDPA 参考（`pi05-openpi`） | `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_pi05.yaml` | `6b88f1895632` | 87.11 |

报告中当时称为 `pi05` 的第一行对应现行 `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml`，作业记录的独立语言前缀为 `provider_default / inherit`。四行原件的 `operators` 均与各自对应的现行 YAML 一致，旧版顶层视觉字段现已归入 `visual_memory`。表中哈希用于核验作业原件。[原件 SHA-256 清单](../experiments/pi05-manufacet-2026-11-28/data/quality/job-20493/presets.sha256) · [历史文件对应表](../experiments/pi05-manufacet-2026-11-28/index.md#config-map)

该基础配方在每卡 B123、BF16 梯度归约的作业 `20421` 测得 **191.29 样本/秒**。11 月 28 日另一项 H16 端到端测试实际读取三路视频，每卡 B144，作业 `20920` 的 14 个稳态更新间隔合计 **172.40 样本/秒**。两项均测普通动作训练。现行 `pi05` 显式选择前缀 SDPA，两份 RLT 增加表征编码和重建，多帧 VideoViT 增加历史输入，各自的吞吐和加速比需要在相同硬件、视角、Horizon、batch 和重算设置下另测。[算子与并行消融](../experiments/pi05-manufacet-2026-11-28/optimization_ablations.md#parallelism-fsdp2) · [H16 实际读取与训练](../experiments/pi05-manufacet-2026-11-28/throughput.md#full-release-h16)

RLT 第二阶段另有在线计时。2026 年 11 月 13 日原生对照作业 `15480` 第 28–47 轮平均 **234.52 秒/轮**，其中环境交互与采样占 **84.09%**。这个计时窗口衡量整轮在线作业，第一阶段的模型训练速度应按优化器更新单独测量。[第二阶段逐轮耗时](../experiments/stage2-rlt-speed-breakdown-2026-11-13/index.md)

### Qwen3-VL 与 Qwen3.5（14 份）

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml` | `default`、`qwen3-vl-video-vit` | 默认导航配方，取前视 10 个时刻，用 `joint_causal_replace` VideoViT 融入当前帧，连续状态进入 1024/4096 的动作生成器。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_und_state.yaml` | `layerwise-qwen3-vl-action-video-vit-und` | 使用前视 10 个时刻和 VideoViT 当前帧输出，状态改由理解器提示提供。 |
| `enactive_layerwise__qwen3_vl_action_native_gen_state.yaml` | `qwen3-vl-native` | 以原生视觉替换 VideoViT，生成器仍接收连续状态，用于和默认导航视觉路径对照。 |
| `enactive_layerwise__qwen3_vl_action_native_und_state.yaml` | `layerwise-qwen3-vl-action-native-und` | 原生视觉与状态提示都走理解器，供 1024/4096 的动作生成器读取前缀条件。 |
| `enactive_layerwise__qwen3_vl_action_native_und_state_g1_init.yaml` | `layerwise-qwen3-vl-action-native-und-g1-init` | 对接 G1 初始化，前视相机按 `frame_ebbinghaus` 取两个时刻，以原生视觉和理解器状态提示组成输入。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_und_state_g1_init.yaml` | `layerwise-qwen3-vl-action-video-vit-und-g1-init` | G1 的 VideoViT 版本将同样两个前视时刻融合为当前帧 Token，保留理解器侧的状态提示。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_ovon_init.yaml` | 传路径 | 配套 OVON 初始化权重，显式用 `generator_attention_layout: match_understander`，沿用 10 个前视时刻与生成器状态输入。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_fused_per_layer_adarms.yaml` | 传路径 | 用于读取旧 checkpoint 按层融合的 adaRMS 参数，`adarms_layout: fused_per_layer` 对应其投影权重的键名和形状。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_slot_mlp_cognitive_map.yaml` | `qwen3-vl-cognitive-map` | 在 10 帧 VideoViT 配方上加 `slot_mlp` 认知地图，把窗口内的位姿、帧间隔和视觉特征压成地图 Token。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_discrete_action_classifier.yaml` | `layerwise-qwen3-vl-action-video-vit-gen-discrete-action-classifier` | 为连续动作生成增加 Habitat 下一动作的四分类辅助头，使用带离散动作标签的样本监督该头。 |
| `enactive_layerwise__qwen3_vl_action_native_gen_state_vggt_omega_geometry.yaml` | `qwen3-vl-native-vggt` | 原生视觉给理解器当前图像，冻结的 VGGT-Omega 从历史图像提取额外的几何 Token。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_vggt_omega_geometry.yaml` | `qwen3-vl-video-vit-vggt` | 同时保留 10 帧 VideoViT 和 VGGT-Omega 几何 Token，训练时当前图像 Token 的丢弃概率为 0.20。 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml` | 传路径 | 每次只取最新前视帧，用 16 个寄存 Token 和 TTT 快权重保存同一 episode 的记忆，配合整条轨迹训练。 |
| `enactive_layerwise__qwen3_5_0p8_action_video_vit_gen_state.yaml` | `layerwise-qwen3-5-0p8-action-video-vit-gen` | Qwen3.5-0.8B 理解器保留 18 层线性和 6 层全注意力，配 24 层全注意力、1024/3584 宽的动作生成器与 10 帧 VideoViT。 |

G1 和 OVON 的 `_init` 标记描述与来源权重匹配的结构，训练时通过 `--init` 传入相应策略。TTT 则先从已有策略导出带记忆模块的初始化。[生成器记忆](../architecture/models/layerwise_generator_memory.md) · [几何记忆](../architecture/geometry_memory.md) · [认知地图](../architecture/components/cognitive_map.md)

### PaliGemma2（4 份）

这四份 Enactive 组合共用隐藏宽 1024、前馈宽 4096 的动作生成器，可交叉比较视觉编码和状态输入位置。OpenPI π₀.₅ 权重导入使用前述 PaliGemma v1 结构。[外部模型与权重来源](../architecture/models/index.md#external-model-correspondence)

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_layerwise__paligemma2_action_native_gen_state.yaml` | `layerwise-paligemma2-action-native-gen` | 原生视觉编码图像，生成器另收连续状态，是本组的生成器状态基线。 |
| `enactive_layerwise__paligemma2_action_native_und_state.yaml` | `layerwise-paligemma2-action-native-und` | 保留原生视觉，将状态移入理解器提示，可与上一行比较状态路由。 |
| `enactive_layerwise__paligemma2_action_video_vit_gen_state.yaml` | `layerwise-paligemma2-action-video-vit-gen` | 在生成器接收连续状态时，用每四层一次的 `joint_causal` VideoViT 融合历史。 |
| `enactive_layerwise__paligemma2_action_video_vit_und_state.yaml` | `layerwise-paligemma2-action-video-vit-und` | VideoViT 以 `current_only` 输出视觉条件，同时由理解器提示接收状态。 |

### Gemma3（3 份）

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_layerwise__gemma3_action_native_und_state.yaml` | `dm05` | OpenDM 的 DM0.5 网络权重导入入口，状态走理解器，导入的文本注意力用 eager、动作 MoT 用 SDPA，动作专家宽度取自 checkpoint。 |
| `enactive_layerwise__gemma3_action_native_und_state_mot_attention_qk_softmax_fp32.yaml` | `layerwise-gemma3-action-native-und-mot-attention-qk-softmax-fp32` | 在相同原生视觉、理解器状态和导入权重下，把 MoT 换为 `qk_softmax_fp32 / torch_eager` 做数值对照。 |
| `enactive_layerwise__gemma3_action_native_gen_state.yaml` | `layerwise-gemma3-action-native-gen` | Enactive 的生成器状态变体，显式配置 1024/4096 动作专家，以连续状态和 SDPA 运行。 |

## 逐层视频与动作生成（5 份）

`layerwise` 的 `video_action_flow` 核心把视频与动作 Token 排进同一条生成序列。下表中的动作维度是模型容量，`action_factorization` 将移动与操控交给各自的前馈网络，`latent_action` 则控制是否从视觉变化提取潜动作。[视频与动作生成核心](../architecture/models/layerwise_video_action_flow.md)

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_layerwise__qwen3_vl_video_action_omni_2p2.yaml` | `layerwise-qwen3-vl-video-action-omni-2p2` | Qwen3-VL 的 2B+2B 基线，启用理解器 ViT，对视频和 16 维动作使用 `condition_block_causal` 可见性。 |
| `enactive_layerwise__qwen3_vl_video_action_factorized_action_omni_2p2.yaml` | `layerwise-qwen3-vl-video-action-factorized-action-omni-2p2` | Qwen3-VL 的 48 维分解消融，`world_action_cascade` 配 16 维移动和 32 维操控专家，关闭潜动作桥。 |
| `enactive_layerwise__qwen3_vl_video_action_world_action_omni_2p2.yaml` | `layerwise-qwen3-vl-video-action-world-action-omni-2p2` | 在同一组移动/操控专家之上启用 64 维视觉变化潜动作桥，并开启 `dream_forcing`。 |
| `enactive_layerwise__qwen3_5_0p8_video_action_factorized_action_omni.yaml` | `layerwise-qwen3-5-0p8-video-action-factorized-action-omni` | 48 维分解版本改配 Qwen3.5-0.8B 混合注意力理解器，生成器逐层用全注意力，潜动作桥关闭。 |
| `enactive_layerwise__native_video_action_nano.yaml` | `cosmos3-nano-video` | 导入 Cosmos3-Nano 原生视频/动作子路径，关闭声音和理解器 ViT，64 维动作用 `all_visible`，公开对照覆盖固定输入的视频帧指纹。 |

## 显式条件动作生成（2 份）

`model_type: conditioned` 先从理解器取条件，再送给独立的扩散 Transformer（DiT）。两份文件都用 Qwen3-VL，但条件投影、动作头和可导入的权重各有区别。[显式条件动作生成](../architecture/models/conditioned.md)

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_conditioned__qwen3_vl_cross_attention_dit.yaml` | `conditioned-qwen3-vl-cross-attention-dit` | 末层文本与第 14 层视觉位置经 Q-Former 条件化 32 维交叉注意力 DiT，可用 GR00T 和 DepthAnythingV2 的部分权重初始化组件。 |
| `enactive_conditioned__qwen3_vl_joint_attention_dit.yaml` | `psi0-vla` | 最后一层完整隐状态经 `identity` 直接送入 36 维联合注意力 DiT，连续状态进生成器，对应 Ψ₀ 的 System 2/1 VLA 导入范围。 |

## 独立生成器（3 份）

`model_type: generator` 由 Wan 生成器及其文本、图像编码器和视频 VAE 负责生成。三份配置可配 `droid-h24` Data，DROID 的关节与夹爪共 8 个有效动作坐标，模型以 32 维填充张量工作。[生成器结构、先验与 DROID 数据](../architecture/models/generator.md)

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_generator__wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14_droid.yaml` | `dreamzero-droid` | Wan2.1 I2V 14B、UMT5-XXL 与 CLIP ViT-H/14 处理 352×640 视频，导入完整 DreamZero-DROID checkpoint 可恢复已训练的动作和状态分支。 |
| `enactive_generator__wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14_droid.yaml` | `dreamzero-5b-train` | 上游 DreamZero 5B 训练配方，Wan2.2 TI2V 与 VAE38 处理 160×320 视频，保留 XXL/H 编码器，从 Wan 先验起步仍需训练动作与状态分支。 |
| `enactive_generator__wan2_2_ti2v_5b_umt5_large_clip_vit_l_14_droid.yaml` | `wan-droid-5b-small` | Enactive 的 5B-small 实验保留 5B DiT 和 VAE38，将条件编码器缩为 UMT5-Large 与 CLIP ViT-L/14，需匹配这两套编码器的权重。 |

## 理解器自回归动作（1 份）

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_understander__paligemma_native_und_state.yaml` | `pi0-fast` | PaliGemma 用原生视觉和状态提示自回归生成动作 Token，上限 256 个，再由动作分词器解码。π₀-FAST base 与 DROID 用各自的转换权重、词表和 Data。 |

官方 FAST base 默认 D32/H32，DROID 导入需匹配该策略的动作与状态宽度和 H10 Data。两者都要恢复对应的动作编码、提示模板和归一化。[π₀-FAST 导入与输入要求](../architecture/models/understander.md#official-fast-import)

## CPU 安装自检（1 份）

| 文件名 | CLI 入口 | 用途与差别 |
|---|---|---|
| `enactive_tiny__smoke.yaml` | `smoke-tiny` | 4 维确定性路点模型，配同名 Data、Runtime 和包内 fixture，在 CPU 上检查 checkpoint 导出、重载及 `get_action()` 调用。 |

自检入口是 `enactive doctor smoke`。[安装自检与覆盖范围](../architecture/models/enactive_tiny.md)

<a id="rlt-actor-critic-model"></a>

## Stage 2 RLT Model 的表征与训练头 {#rlt-head}

下面节选自 `pi05-rlt-actor-critic` 对应的 `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml`。Stage 1 的 `pi05-rlt` 只声明底座和 `model.rlt`，不包含 `model.rlt_head`；Stage 2 的完整 Model 沿用同一底座与 `model.rlt`，并增加同级 `model.rlt_head`。离线 Stage 2 通过 `--model` 选择这份完整 Stage 2 Model，在线 episode 通过作业的 `model.config` 选择同一 Model，两者都通过组件工厂构建其中的 `rlt_head`。

```yaml
model:
  model_type: layerwise
  generator_core: action_flow
  rlt:
    embed_dim: 2048
    prefix_seq_len: 1024
    num_layers: 2
    num_heads: 8
    mlp_ratio: 4.0
    dropout_rate: 0.0
  rlt_head:
    component_type: rlt_actor_critic
    component_version: 1
    actor:
      hidden_dims: [256, 256, 256]
      output_activation: identity
      action_std: 0.002
    critic:
      hidden_dims: [256, 256, 256]
      num_q_heads: 2
      input_projection: {z_dim: 128, action_dim: 128, proprio_dim: 32}
```

`model.rlt_head.actor.action_std` 是归一化动作的标准差；预设标量按实际动作轴数展开，不表示弧度、米或关节限位。`model.rlt_head.critic.input_projection` 的数值是投影**输出**宽度，不是缓存输入维度。拟合时核对完整 Model 与 `--init` 选定的冻结特征 checkpoint；缓存提供特征身份、实际输入形状和动作坐标，不初始化头，也不决定头的结构。目标和权重见[离线 Runtime](yaml-training.md#offline-actor-critic-runtime)，完整命令与组件产物见[离线 Stage 2](../training/rlt.md#offline-stage2-actor-critic)。

在线 episode 作业在 `model.model_path` 指定冻结 checkpoint，并用 `model.config` 选择与离线拟合相同的完整 Stage 2 Model；也可在 `training.component_init_dir` 传入离线拟合的 `$RUN/model` 热启动 Actor 与 Critic。Stage 1 使用自定义维度或算子时，请在对应的 Stage 2 Model YAML 中保留这些冻结字段并声明 `rlt_head`。Actor 输出激活、探索标准差与 Critic 投影由该 Model 的 `rlt_head` 声明，物理动作转换由 `env.<backend>.action_encoding` 提供。v5 快照保存解析后的 Model、绑定输入后的 `head_component` 以及可选的组件初始化摘要，供恢复时核对。[在线字段与迁移示例](../training/rlt.md#episode-action-config)

## 模型、权重与 Data 如何配对

- 对于 SFT，Model 选架构、算子、视觉历史和状态路由。用 `--init` 指定完整初始策略，用 `--resume` 指定含优化器与步数的训练 checkpoint。若手头只有 VLM、Wan 或动作头组件，先用相应转换器或 `enactive ckpt export-init` 组装。评测和部署从产出的 checkpoint 恢复模型、提示模板、分词器、归一化和动作语义。[训练组合与 checkpoint](index.md)
- Data 决定动作字段顺序、有效维度、单位、参考系、轨迹表示、相机映射，以及训练时唯一的 `action_horizon`。对齐 checkpoint 的动作容量与归一化统计，若保存了逐步 `traj_min` 或 `traj_max`，首维须与 Data 的 H 相同。历史相机和采样时刻另由 Model 的 `visual_memory.history` 指定。[Data 配置合同](../data/configuration.md) · [视觉历史](../architecture/visual_memory.md)
- π₀.₅ 原生视觉的 `pi05` 和 `pi05-openpi` 都能从兼容的、含预训练动作专家的 H50 转换 base 起步。复现 LIBERO 请配 H10 Data、对应 checkpoint 和 `openpi-pi05-libero` Runtime。改选 `pi05-rlinf` 要先匹配 packed 视觉投影权重，改选 `pi05-video-vit` 要准备含时间模块的初始化。[π₀.₅ 初始化条件](../architecture/models/layerwise_action_flow.md#openpi-pi05-configs)
- RLT 的 ARX X5 实例用 H50 双臂 Data 将 14 维关节与夹爪目标按 `chunk_anchor` 编码，`vla__representation_action.yaml` 将动作和表征重建的权重各设为 1。第二阶段冻结训练后的特征 checkpoint，离线 Actor-Critic 通过 `--init` 读取，在线 `rlt_ac` 通过作业的 `model.model_path` 读取。[RLT 两阶段的配置分工](../training/rlt.md#rlt-config-ownership)

在仓库根目录将 `ENACTIVE_ARX_DATASET` 指向 ARX 示范目录后，可先静态校验第一阶段组合，再将匹配的初始策略传给 `enactive train`。

```bash
enactive config validate --model pi05-rlt \
  --data scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml \
  --runtime scripts/configs/runtime/vla__representation_action.yaml \
  --accelerate ddp-g2
```
