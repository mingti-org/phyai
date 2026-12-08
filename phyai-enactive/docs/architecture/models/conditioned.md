# Conditioned

`model_type=conditioned` 使用 `ConditionedModel` / `ConditionedConfig`，实现位于 `enactive/modeling/models/conditioned/`。本文讲解显式条件张量输入独立动作核心的结构、初始化来源和 attention 路径；该架构复用既有组件实现，GR00T / Psi0 表示外部权重案例。模型配置和 checkpoint metadata 使用 `conditioned_*` 字段。数据体系、训练 runtime、公共 Loss、动作输入语义、动作分词器、eval 和多机启动见 [../../data/index.md](../../data/index.md)、[../../training/runtime.md](../../training/runtime.md)、[模型输入、动作与上下文](../../action_context/index.md)、[动作分词器](../components/action_tokenizer.md)、[../../training/losses.md](../../training/losses.md)、[../../training/evaluation.md](../../training/evaluation.md) 和 [../../training/distributed.md](../../training/distributed.md)。

> **本文档目标：** 将可替换的 VLM、条件投影与动作核心组装为完整模型，并进行端到端联合训练。Qwen3-VL 是下文的来源示例。

## 定位与边界

**前置条件：**
- 已完成 [../../data/index.md](../../data/index.md) 的数据准备
- 如需使用训练后的 generator，先通过 `scripts/entrypoints/train/train_conditioned_generator.py` 得到 conditioned generator checkpoint

第一份配置（`enactive_conditioned__qwen3_vl_cross_attention_dit.yaml`）只用 GR00T 与 DepthAnythingV2 的部分权重初始化组件，完整模型不对应 GR00T。第二份配置（`enactive_conditioned__qwen3_vl_joint_attention_dit.yaml`）提供 Ψ₀ 的 System-2 / System-1 VLA 导入结构，但 YAML 默认初始化本身不等于 Ψ₀；需要导入配套的完整 VLM 与 action header，在线策略还需恢复同一 task run 的输入、归一化与动作合同。该导入不包含官方 System-0 locomotion controller，因此不能称为完整 Ψ₀ 机器人系统。统一分类见[外部模型对应关系](index.md#external-model-correspondence)。

两份配置都产出包含 understander、condition projector、generator 和 policy sidecar 的自包含 checkpoint，分别使用 `cross_attention_dit` 与 `joint_attention_dit`。模型目录和 Studio 的模型列表只提供完整模型配置。独立 Generator 的初始化和预训练沿既有组件入口完成，不提供标准 Model preset；其 component artifact 不能交给 canonical policy server，也不能为了任一结构复制第二套端到端 Trainer。

## 核心结构与数据流

### Conditioned 生成器与三轴装配

Conditioned generator 是该架构的 flow-matching 动作头，负责根据理解流条件预测连续动作轨迹。`model_type` 始终是 `conditioned`。完整 policy checkpoint 用三个彼此独立、来源中立的顶层字段表达组件装配；`dit_config` 只保存 action core 的数值超参数和 tensor ABI，不再承担整条模型路径的选择。

| 配置轴 | 当前值 | 职责 |
|---|---|---|
| `conditioned_action_core` | `cross_attention_dit`、`joint_attention_dit` | 动作 token 网络与 flow objective capability |
| `conditioned_condition_source` | `understander_hidden_states`、`latent_tokens` | condition projector 的输入序列 |
| `conditioned_condition_projector` | `qformer`、`mlp`、`identity` | understander 条件到 action core 条件空间的映射 |

核心类分别为 `CrossAttentionDiT` 和 `JointAttentionDiT`，训练与采样入口分别为 `CrossAttentionFlowMatchingGenerator` 和 `JointAttentionFlowMatchingGenerator`。配置、preset 与 Python 导入只接受当前名称，不保留旧名称别名；已有 checkpoint 的核心标识必须显式更新后再加载。本次命名与基础层精简保留 tensor 权重键和计算语义。Cross 核心的 `diffusion_model_cfg` 不接受原本无效的 `compute_dtype`、`num_embeds_ada_norm`；`vl_self_attention_cfg` 还不接受原本无效的 `output_dim`、`interleave_self_attention`。已有配置如包含这些字段，须移除后再构造；计算精度仍由公共训练 runtime 管理。

三轴形成完整笛卡尔积：`2 action cores × 2 condition sources × 3 projectors = 12` 种结构组合。这三轴与 `qwen3_vl`、`qwen3_5`、`paligemma`、`paligemma2`、`gemma3` 后端独立组合。`state_input_mode=gen|und|both` 在两个核心中遵循相同路由：`gen`／`both` 注入连续 state tokens，`und` 只由公共输入层把状态序列化进理解 prompt，Generator 省略 state tokens。训练和采样共用该路由。source 统一输出 `[batch, sequence, source_dim] + attention_mask`；projector 只做 sequence-to-sequence 映射并输出 action condition；两个 action core 都只读取这份 condition 合同。`identity` 不改变 token 或 mask，因此要求 source dim 与 action condition dim 相等；这是 tensor shape 校验，不是组合白名单。

导入现有 Generator 组件时，完整模型沿用组件保存的 DiT、视觉投影与条件宽度，并严格加载其权重。VLM hidden width 与 Generator condition width 可以不同。`qformer` / `mlp` 负责映射，`identity` 要求相等。导出器保留来源组件的层宽和层数，并依据实际 VLM 写入 `bridge_config.vlm_hidden_dim`。Model YAML 省略这一派生宽度。Model YAML 可直接使用 `dit_config`、`bridge_config`、`num_latent_tokens` 配置结构：`dit_config.generator_cfg` 中的条件宽度、DiT 输入／输出宽度、层数、heads，以及 `joint_*` 尺寸都会进入实际构造。关联尺寸在未显式提供时推导；例如条件宽度带动 cross-attention 输入维度，heads × head_dim 决定 DiT 输入宽度。同时显式设置的字段若冲突会报错，不通过改 checkpoint metadata 掩盖尺寸问题。

没有 `conditioned_generator_path`、已有来源组件目录或 GR00T／DepthAnything 权重时，两种 core 均可随机初始化；从带来源的 preset 修改结构时，应清空不兼容的来源或选择匹配的权重。VLM backend 与该选择独立。这些字段在 Studio 的组件参数面板可直接编辑，YAML mapping 与 CLI JSON 经过同一个初始化入口。`generator_hidden_size/intermediate_size` 是逐层 Generator 的参数；Conditioned 使用上述独立动作核心的结构配置。

Understander 是一个完整 VLM；例如 Qwen3-VL 已包含视觉编码器和语言 Transformer，不能把 Qwen3-VL 与另一个 VLM 画成串联的两个模型。`understander_hidden_states` 选择 VLM 的完整 hidden sequence；`latent_tokens` 先在 VLM 输入末尾追加可学习轨迹 Token，再取这些位置的输出。选择位置和层不增加网络模块。`qformer` 用可学习 query 从选定序列提取固定数量的条件 Token，`mlp` 逐 Token 映射，`identity` 原样传递，不增加可学习 Bridge。是否存在 latent token 或 Bridge 不能由 action core 反推。

`conditioned_condition_layer_index` 是 source 的基础 hidden layer；`conditioned_condition_visual_layer_index` 可选地只替换图像 token 位置，用于保留历史 chimeric hidden source，且仅适用于 `understander_hidden_states`。它们是 source 参数，不是 projector/action-core 选择器。图像／视频位置从实际 VLM 配置的 Token ID 解析，并排除 padding；不使用某个后端固定的视觉 Token ID。双分支训练的动作侧统一对 prompt 和可选 latent tokens 做完整 VLM 前向，梯度不再因后端是否返回原生 KV cache 而改变。相比旧 latent 分支的 detached-prefix cache，这条路径保留动作损失对上下文的梯度，也会增加其激活内存；视觉编码结果仍可在语言与动作两次调用间复用。Qwen3.5 返回逐层 hidden states 与语言损失，Q-Former 允许计算 dtype 与参数存储 dtype 分离。Psi0 使用 `-1 + null`，即最后一层完整 hidden states；原 cross-attention preset 使用 `-1 + 14`。

`conditioned_visual_source` 不是独立轴。`cross_attention_dit` 的独立 generator 图像编码器是该 action core 的内部输入 ABI；`joint_attention_dit` 不消费 generator images。这项差异由 action-core capability 得出，不能反向选择 condition source/projector。新增 importer 只能把外部 namespace 映射到三轴结构；不能用来源名称增加 action core、训练入口或在线推理分支。RTC 等运行能力也只由组件 capability 得出。

新导出的 `cross_attention_dit` 启用 Generator 相对位姿输入，`joint_attention_dit` 关闭该输入。Conditioned Model YAML 省略 `inject_rel_pose_generator`。按任务归一化的导航训练要求关闭该输入。仅检查源配置时使用所选动作核心的默认值。`--init` 和 `--resume` 检查 checkpoint 中保存的值，旧 checkpoint 缺少该字段时按 `false` 读取。

### 两种动作核心的区别 {#action-core-comparison}

两个核心都用 flow matching 预测动作速度，并以 Euler 积分采样；区别在于去噪网络内部的信息交换，不能仅因输入输出相同就当作同一个计算图。

| 结构 | `cross_attention_dit` | `joint_attention_dit` |
|---|---|---|
| 注意力 | query 读取外部 condition K/V；默认交替执行 query self-attention | 动作与观测分别投影 Q/K/V，再拼接做联合注意力 |
| 条件是否随动作逐层更新 | condition 可先经独立预处理，但在 DiT 层间保持不变 | 非末层同时更新动作和观测；末层只输出动作流 |
| Generator 图像输入 | 内置 DINOv2 与视觉 Q-Former，消费独立图像流 | 无独立图像编码器，视觉信息来自统一 condition |
| 层内更新 | query 流的时间调制 LayerNorm、attention 与 FFN | 动作和观测各自的时间调制、残差门控与 FFN |

两个核心共用 `ConditionedModel`、条件 source/projector 合同、Generator 调用入口及公共训练和服务路径。复用边界是公共输入与生命周期；直接替换注意力核心会改变计算和权重结构。下述 CFG、RTC 等支持差异是当前实现能力，不是两种注意力机制的理论限制，也不能据此判断哪个核心效果更好。

`cross_attention_dit` 数据流：

- 独立图像流：Generator 内的 DINOv2 编码历史帧和当前图像；历史特征先做 Grid Pooling，再与当前特征一起送入视觉 Q-Former，输出 `vision` Token。DepthAnythingV2 是这套 DINOv2 的初始化权重来源。
- VLM 条件流：选定的 VLM hidden states 经 condition projector 输出 `condition` Token，再由 Generator 按配置执行 LayerNorm 和条件 self-attention。此处的条件 Q-Former 与图像流的视觉 Q-Former 是两个独立模块。
- 状态和动作：状态 MLP 把连续 state 编成 `state` Token；ActionEncoder 编码带噪动作与时间步，输出 `action` Token。
- DiT 输入：`q_sources` / `kv_sources` 决定四类 Token 的路由，默认 Q 为 `vision, state, action`，K/V 为 `condition`。query 序列逐层更新；默认 `interleave_self_attention=true` 时，cross-attention 与 query self-attention 交替，后者不读取外部 condition。
- 输出与采样：ActionDecoder 在动作位置输出 flow velocity；推理循环用 Euler 积分更新带噪动作，完成多步采样后才得到连续动作块。积分是计算步骤，不是额外的可学习网络。

`joint_attention_dit` 直接消费统一 condition 与最新连续 state：内部 `views_proj` 投影的是 condition Token，状态投影把 state 编成 observation Token；动作输入投影另行编码带噪动作。两流在同一 attention 中共同形成 Q/K/V，并逐层更新，末层只保留动作输出。时间网络调制各层，输出头预测速度，随后也由 Euler 积分形成动作。该 core 没有独立 DINOv2/视觉 Q-Former；它仍可接前述任一 condition source/projector。

完整 policy 不在 VLM 与 condition projector 之间增加 GoalEncoder。点目标/目标图像编码器属于独立 generator 组件训练的目标条件路径，由完整 policy 的 VLM condition 路径接替。独立组件中的 `PointGoalEncoder` 用两层 MLP 编码 `(x, y, z, yaw)`，`ImageGoalEncoder` 用 DINOv2 与 Q-Former 编码目标图像；两者统一通过 PyTorch `forward()` 调用。Q-Former 参数只控制视觉投影，点目标编码器不接受原本无效的 Q-Former、dropout 或位置编码参数。训练与推理共用目标编码路径，训练保留随机目标混合和条件 dropout，推理在两种目标同时存在时取平均。

两个动作核心对显式随机性共用同一条生成器分发路径：训练接收形状为 `[batch, action_horizon, action_dim]` 的 `noise` 与形状为 `[batch]` 的 `sigmas`；推理接收相同动作形状的 `initial_noise`。传入的张量会直接控制流轨迹，而不会被随机采样覆盖（包括稳定噪声服务路径）。未传入这些张量时，各核心保留自身的采样分布。配置 `expand_batch` 时，cross-attention 核心会将显式训练张量与样本一并重复；它会拒绝 RTC 训练种子与 action-prefix conditioning，这些仍属于 joint action core 的能力。

Classifier-free guidance 专属于 `cross_attention_dit`，其默认 `cfg_scale` 仍为 `2.0`。joint action core 使用中性缩放值 `1.0`，省略时在保存的配置中即解析为该值；若配置或推理调用显式请求其他缩放值，会直接报错而不会静默忽略。

cross-attention 生成器与视频生成器共用 `models/common/action_encoding.py` 中按类别区分的动作层。这些层接收逐 token 时间步 `[batch, horizon]`；cross-attention 调用方会在编码前将逐样本时间步展开。参数名称与张量布局保持不变，同时两个调用方均支持 FP32 参数搭配 BF16 激活，并保留传向所选 embodiment 参数的梯度。

### 注意力路径与损失边界

Conditioned 使用显式条件张量连接 VLM 与动作核心；layerwise 的 und/gen MoT attention matrix 不属于这条信息路径。

| 模块 | attention 语义 |
|------|----------------|
| VLM / Qwen3-VL | 同一个视觉语言模型，联合编码图像和文本，输出供 condition source 选择的 hidden states |
| Latent Token（可选） | 追加到 VLM 输入的可学习 Token；仅选择 `latent_tokens` source 时使用 |
| 条件 Bridge / Q-Former（可选） | 从选定的 VLM hidden sequence 提取固定数量条件 Token；`mlp` 为逐 Token 映射，`identity` 不增加可学习模块 |
| Generator 视觉 Q-Former | 只在 cross core 中存在，读取独立 DINOv2 图像特征，输出 `vision` Token |
| Cross-attention DiT | 按 Q/KV 配置路由 `vision/state/action/condition`；query 序列经 cross-attention 与可选交替 self-attention 更新 |
| Joint attention DiT | 投影后的 condition/state observation Token 与 action Token 联合 attention；condition source/projector 的选择与该 core 独立 |

因此，公共 `context_mix` 只能定义 batch 中有哪些 prompt、hist action、summary 和 future token；conditioned 内部如何把 VLM hidden state、Bridge 条件和 DiT action query 连接起来，由 Conditioned 模型结构决定。

`cross_attention_dit` 的连续动作目标与 action_flow 共用 `enactive/modeling/models/common/flow_matching_loss.py`，可选择 yaw weighting、timestep reweight、velocity smooth 和 relative auxiliary losses。`joint_attention_dit` 固定使用与其 checkpoint 数学合同一致的 uniform-time flow MSE：先按 Horizon 求和、再按 batch 和 action dimension 求平均，不能由公共辅助 loss 开关改写。前者的 Loss 细节见 [../../training/losses.md](../../training/losses.md)。

## 配置与预设

### 当前模型预设

| Model config | 结构与用途 |
|---|---|
| `enactive_conditioned__qwen3_vl_cross_attention_dit.yaml` | 完整 conditioned policy：Qwen3-VL understander + 条件 Q-Former + 独立 DINOv2 视觉编码与 Cross-attention DiT。已有 generator 时读取 `conditioned_generator_path`；执行 `ckpt export-init` 时若提供 GR00T 和 DepthAnythingV2 来源，会先自动创建缺失的 generator component，再导出完整 policy。 |
| `enactive_conditioned__qwen3_vl_joint_attention_dit.yaml` | 完整 conditioned policy：Qwen3-VL understander + 来源中立的 joint attention DiT。此 preset 选择最后一层完整 hidden sequence 与 `identity`，因此没有外部 Bridge 或 latent token；joint core 本身不消费独立 generator 图像流。可从结构兼容的 action-header safetensors 初始化。 |

### 准备 VLM 与自动初始化字段

conditioned 的 understander 与 layerwise action-flow 共用 `enactive/modeling/components/vlm/` backend registry。默认配置使用 Qwen3-VL 系列模型；如果 backend adapter 已实现，也可以通过 `understander_backend` 使用其它 HuggingFace VLM。conditioned generator 的 pretrained conditioning dim 必须和 VLM hidden size 一致，导出 init checkpoint 时会提前检查，不一致会直接报错。

**方式一：下载官方 Qwen3-VL**

```bash
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir <models-dir>/Qwen3-VL-2B-Instruct
```

也可以使用更大的变体（7B 等），但需要更多显存。

**方式二：使用自己微调过的 VLM**

直接跳过下载，将已有的微调模型目录路径记录好，在后续 `--vlm-path` 中填写该路径即可。`understander_backend: auto` 会从 HuggingFace config 推断；不能自动推断时显式写 backend 名。

`enactive ckpt export-init MODEL DATA --vlm-path VLM --conditioned-generator-path GENERATOR --output INIT` 将 Qwen3-VL 和选定 generator 合并成统一的 conditioned init。是否注入 latent token 只由 `conditioned_condition_source` 决定，是否创建 Bridge 只由 `conditioned_condition_projector` 决定，与 action core 的选择相互独立。

```yaml
model:
  model_type: conditioned
  understander_backend: auto
  conditioned_action_core: cross_attention_dit
  conditioned_condition_source: understander_hidden_states
  conditioned_condition_layer_index: -1
  conditioned_condition_visual_layer_index: 14
  conditioned_condition_projector: qformer
```

| 字段 | 说明 |
|------|------|
| `model_type` | 必须为 `conditioned`，用于 `ckpt export-init` 选择导出器以及训练加载时选择模型架构 |
| `understander_backend` | 默认 `auto`，从 `vlm_path` 的 HuggingFace config 推断；也可显式写 `qwen3_vl` / `paligemma2` 等已登记 backend |
| `conditioned_action_core` | 动作核心结构；不表示 checkpoint 来源 |
| `conditioned_condition_source` | condition projector 的输入 token 来源 |
| `conditioned_condition_layer_index` | condition source 使用的基础 VLM hidden layer，默认 `-1` |
| `conditioned_condition_visual_layer_index` | 可选的图像 token 替换层；`null` 表示不混层 |
| `conditioned_condition_projector` | `qformer`、`mlp` 或 `identity`；替代旧 `bridge_config.bridge_type` |
| `conditioned_generator_path` | generator 目录：`cross_attention_dit` 使用 component checkpoint；`joint_attention_dit` 初始化时接受结构兼容的 action-header safetensors 文件或目录 |

如果没有现成 generator，可以在 `ckpt export-init` 中提供 `conditioned_generator_output_dir`、`gr00t_checkpoint`、`depth_anything_checkpoint`；导出器会先自动初始化 generator，再写出完整 conditioned policy。之后使用 `train --init` 加载该完整 checkpoint。generator 的独立训练仍然使用 `scripts/entrypoints/train/train_conditioned_generator.py`，不会被端到端训练隐式替代。

独立 generator 是 component artifact：目录必须包含 `component_manifest.json`、`config.json` 和 safetensors 权重。它不是完整 policy checkpoint，因此不能包含 `checkpoint_manifest.json`、VLA metadata、normalization 或 action-tokenizer sidecar；所有加载入口都会在读取权重前严格校验这一契约。组件与完整策略复用同一个 safetensors 布局校验器，检查实际文件头、张量名称与分片索引的一致性。`trajectory_representation` 必须写明 `step_delta`、`chunk_anchor` 或 `absolute_target`；不再接受含糊的旧值 `relative` / `absolute`。

### 外部权重案例

和 layerwise action-flow 文档中的 OpenPI Pi0.5 案例一样，下面的名称只描述**外部初始化或 parity 来源**，不新增 `model_type` 值，也不成为训练、推理或服务的选择器。两者最终都落到前述三轴 assembly，但导入语义不同：

| 案例 | 解析后的 conditioned assembly | 外部权重用途 | 数值承诺 | 产物生命周期 |
|---|---|---|---|---|
| GR00T + DepthAnythingV2/DINOv2 | `cross_attention_dit + understander_hidden_states + qformer` | GR00T warm-start action core，DepthAnythingV2 warm-start action-core 内部视觉编码器 | `strict=False` 的部分初始化，不承诺与整个 GR00T policy 逐步等价 | 先生成 generator component，再合入完整 conditioned policy |
| Ψ₀ System-2 / System-1 VLA | `joint_attention_dit + understander_hidden_states + identity` | 把官方 VLM 与 action header 逐 tensor 导入来源中立 namespace | 转换要求双射和值零差异；action-header 训练可用隔离 lockstep 验证，不能据此宣称完整 VLM 前向或闭环 parity | 直接生成自包含完整 conditioned policy |

#### GR00T + DepthAnythingV2/DINOv2：交叉注意力 DiT {#conditioned-gr00t-example}

这个案例对应历史 conditioned DiT 路径。GR00T 不是新的 action-core 类型：导入器只选择 `generator.*` namespace，去掉前缀后写入 conditioned `flow_model`；不属于 action core 的 GR00T tensor 不会进入 checkpoint。DepthAnythingV2 权重写入 action core 固有的视觉编码器，`dinov2_encoder_name` 只选择对应的 DINOv2 骨架。Qwen understander 仍由完整 policy 的 `vlm_path` 独立提供。运行时只保留 DINOv2 特征提取器，不包含 DepthAnything 深度预测头及其图像推理工具；原始深度头权重不进入策略。

| 外部输入 | Enactive 目标 owner | 导入方式 |
|---|---|---|
| GR00T `generator.*` tensors | generator component 的 `generator.flow_model.*` | 去前缀后部分加载；不匹配项不伪装成精确 remap |
| DepthAnythingV2 ViT tensors | `cross_attention_dit` 内部 `vision_encoder` | 部分加载到选定的 DINOv2 骨架 |
| Qwen VLM checkpoint | 完整 policy 的 `understander.*` | full-policy init 阶段加载，与 generator component 生命周期分离 |

完整 policy 的来源中立结构是：

```yaml
model:
  model_type: conditioned
  conditioned_action_core: cross_attention_dit
  conditioned_condition_source: understander_hidden_states
  conditioned_condition_layer_index: -1
  conditioned_condition_visual_layer_index: 14
  conditioned_condition_projector: qformer
  conditioned_generator_output_dir: <models-dir>/flow-generator
  gr00t_checkpoint: <models-dir>/GR00T-N1.5-3B
  depth_anything_checkpoint: <models-dir>/depth_anything_v2_vits.pth
  dinov2_encoder_name: vits
```

这组值对应 `enactive_conditioned__qwen3_vl_cross_attention_dit.yaml`。其中 source checkpoint 字段只参与 init export；保存后的 policy config 以三轴结构和 tensor ABI 为真相源。

执行完整 policy 的 `ckpt export-init` 时，如果 `conditioned_generator_output_dir/config.json` 不存在，导出器会自动创建 generator init。训练入口只加载已经导出的完整 policy；需要独立预训练目标条件 Generator 时，既有 `train_conditioned_generator.py` 从显式参数或用户提供的外部配置接收初始化来源与训练设置，不再依赖 `scripts/configs/models/` 中的组件配方。目标点 MLP、目标图像编码器、DINOv2 和 Cross-attention DiT 仍由同一组件实现负责，产物可用于完整 Conditioned 模型。通过 launcher 显式传入初始化来源：

```bash
MODEL_NAME_OR_PATH=output/flow-generator-init \
ENACTIVE_GROOT_CHECKPOINT=<models-dir>/GR00T-N1.5-3B \
ENACTIVE_DEPTH_ANYTHING_CKPT=<models-dir>/depth_anything_v2_vits.pth \
DATASET_PATHS="<dataset-a> <dataset-b>" \
./scripts/entrypoints/train/train_conditioned_generator.sh
```

`MODEL_NAME_OR_PATH` 默认为仓库下的 `output/flow-generator-init`，`DINOV2_ENCODER_NAME` 默认为 `vits`。如果该目录已有组件 checkpoint，无需再填写两项初始化来源。也可以显式设置 `MODEL_CONFIG_FILE=<your-generator-training.yaml>`；此时模型参数只从这份用户配置读取，不再注入上述默认值。

该 launcher 使用[统一训练精度合同](../../training/runtime.md#training-precision)，默认 `COMPUTE_PRECISION=bf16`、`PARAMETER_PRECISION=fp32`、`OPTIMIZER_PRECISION=fp32`，分别控制计算、参数加载和 Adam master/`m/v`。梯度归约与 portable 导出使用独立的 `runtime.reduction_precision`、`runtime.export_precision`；省略时分别跟随 optimizer 和参数加载精度。launcher 也透传共享命令行参数，例如 `--reduction-precision fp32 --export-precision bf16`。不要再额外传 `--bf16` 或在 Accelerate 中声明另一种 mixed precision。

训练完成后，完整 conditioned 阶段可以用 `conditioned_generator_path` 指向 generator checkpoint。component artifact 通过 `component_manifest.json`、component config 和 safetensors 描述；它不能直接交给 policy server。训练时的 component manifest 另记录计算、参数、优化器精度和组件覆盖，与完整 policy 共用恢复前的合同比较。周期 checkpoint 还保存 optimizer、scheduler、RNG 等续训状态；初始化组件不包含这些训练状态。

`joint_attention_dit` 不使用 generator-only 预训练入口，也不依赖 GR00T、DepthAnything 或 DINOv2。它仍实现 `ConditionedGenerator.forward()` / `get_action()` 的统一合同，因此训练、checkpoint、eval 和 server 不需要识别权重来源。

#### Psi0：联合注意力 DiT（Joint Attention DiT） {#conditioned-psi0-example}

Psi0 只作为外部 checkpoint 来源和 reference runner 名称出现。正式模型配置、tensor target namespace 和训练 forward 都只认识 Conditioned 的 `joint_attention_dit`；不存在 `psi0_generator.py`、`psi0` 模型类型或按来源名称选择的训练分支。

对应 `enactive_conditioned__qwen3_vl_joint_attention_dit.yaml` 的结构是：

```yaml
model:
  model_type: conditioned
  conditioned_action_core: joint_attention_dit
  conditioned_condition_source: understander_hidden_states
  conditioned_condition_layer_index: -1
  conditioned_condition_visual_layer_index: null
  conditioned_condition_projector: identity
  inject_rel_pose_generator: false
  state_input_mode: gen
```

这里的 `-1 + null` 表示直接使用最后一层完整 VLM hidden sequence；`identity` 不增加外部 bridge。action header 内部的 `views_proj` 仍是 action core 自身的一部分，不能误写成第四个 visual-source 轴。

## 训练、推理与校验

### 端到端联合训练

完整的 conditioned 一定包含 VLM 和 generator；condition projector 是否存在由 assembly 决定：

- **VLM（Qwen3-VL）：** 接收图像和语言指令，输出文本/视觉 hidden states
- **Condition source：** `understander_hidden_states` 提供完整 hidden sequence；`latent_tokens` 提供追加在上下文末尾的 learned token sequence
- **Condition projector：** `qformer` 抽取固定数量 token，`mlp` 逐 token 映射，`identity` 原样传递；三者都可连接任一 source 和任一 action core
- **Generator：** `cross_attention_dit` 读取统一 condition 并在 core 内编码独立图像流；`joint_attention_dit` 读取统一 condition 和 state。两者都预测连续 flow velocity

参与训练的组件由 runtime 策略决定；官方 joint-action post-training 冻结 VLM，只优化 FP32 generator。

**脚本选择：**
- **DeepSpeed Zero2：** `scripts/entrypoints/train/train_enactive.sh`，通过 `MODEL_CONFIG_FILE=scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml` 选择 conditioned

训练入口的 launch、batch、resume、data config、prompt、context mix、Loss 和日志配置见 [../../training/runtime.md](../../training/runtime.md)、[模型输入、动作与上下文](../../action_context/index.md)、[动作分词器](../components/action_tokenizer.md)和 [../../training/losses.md](../../training/losses.md)。本节只保留 conditioned 专属开关。

#### Conditioned 专属微调策略

train runtime YAML 中的这些字段控制 Conditioned 的 Bridge、generator 和 VLM 是否参与梯度更新，以及 VLM 是否使用 LoRA：

```yaml
runtime:
  tune_bridge: true
  tune_dit: true
  tune_vlm: true
  tune_understander_lora: false
  lora_r: 128
  lora_alpha: 256
  lora_dropout: 0.05
  understander_action_grad_last_n_layers: -1
```

runtime 只决定策略。`model_wiring.py` 将这些字段投影为 `ModelTrainingPolicy`；`ConditionedModel` 继承的 `configure_training()` 执行 stream 冻结，VLM backend 决定自己的 LoRA target 和注入方式，conditioned 自己保证 latent trajectory embedding 与 Bridge 的可训练约束。整个过程发生在 Trainer/optimizer 创建前。

**常见策略组合：**

| 场景 | `tune_bridge` | `tune_dit` | `tune_vlm` | 说明 |
|------|:---:|:---:|:---:|------|
| 完整联合训练（推荐） | ✅ | ✅ | ✅ | 三个模块全部更新，效果最好 |
| 先暖身 VLM，再解冻 generator | ✅ | ❌ | ✅ | 分阶段训练，第一阶段冻结 DiT |
| 只调 generator，VLM 已收敛 | ✅ | ✅ | ❌ | VLM 固定，只更新动作头 |
| 显存极度不足 | ✅ | ✅ | ✅ | 开启 `tune_understander_lora: true`，VLM 用 LoRA |

**`understander_action_grad_last_n_layers` 说明：**动作损失（VLA loss）反传到 VLM 的范围：

| 值 | 含义 |
|----|------|
| `-1` | 反传到 VLM 全部层（默认，效果最好） |
| `0` | 只更新 Latent Token 的 embedding，VLM 主体完全不更新 |
| `N > 0` | 只更新 understander 最后 N 层 + Latent Token embedding |

#### Conditioned 时序配置

```bash
# 在脚本末尾 accelerate launch 命令中（不要修改）：
--memory_size 8       # 历史缓冲区总帧数
--memory_step 4       # 历史帧采样间隔（每隔 4 步取 1 帧）
--goal_step 60        # 目标图像在未来多少步处
```

> 这三个参数与数据预处理时的设置强绑定，**不要随意修改**，否则训练数据对应关系会错乱。

#### 启动训练

配置完成后，在项目根目录执行：

```bash
# 多 GPU（DeepSpeed Zero2，推荐）
MODEL_CONFIG_FILE=scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__conditioned_cot_only.yaml \
./scripts/entrypoints/train/train_enactive.sh
```

脚本启动时会打印配置摘要（GPU 数、batch size、输出目录等），**确认无误后再等待训练开始**。

### 官方权重导入、在线服务与逐步对齐 {#psi0-import-lockstep}

下载器固定官方 Hugging Face revision，转换器执行双射 remap：VLM tensor 映射到 `understander.*`，action header 的 181 个 tensor 映射到 `generator.flow_model.*`。默认报告写在目标 checkpoint 旁边，逐 tensor 记录 source/target key、shape、dtype、值相等性和 `max_abs`；缺失、额外、shape/dtype 不同或非零值差异都会使转换失败。来源信息保留在报告中，不写进运行时 checkpoint config。

```bash
git clone https://github.com/physical-superintelligence-lab/Psi0 ../reference/Psi0
cd ../reference/Psi0 && uv sync --group psi && cd -

enactive psi0 download --output-dir outputs/weights/psi0

VLM=outputs/weights/psi0/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k
ACTION=outputs/weights/psi0/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k/action_header.safetensors
enactive psi0 convert \
  --vlm-checkpoint "$VLM" \
  --action-checkpoint "$ACTION" \
  --output-dir output/policy-init-conditioned-joint-attention-dit
```

基础 action-header 导入只用于结构、训练和 parity。需要在线服务或 SIMPLE benchmark 时，必须导入完整官方任务 run；转换器从 `run_config.json` 和 task checkpoint 恢复训练后的 H/D、单/多视角顺序、图像 resize/crop、state/action bounds normalization 和 RTC capability，并把这些来源中立合同固化到自包含 checkpoint：

```bash
enactive psi0 convert \
  --vlm-checkpoint "$VLM" \
  --run-dir <official-task-run> \
  --checkpoint-step 40000 \
  --output-dir output/policy-conditioned-joint-attention-task

enactive online server output/policy-conditioned-joint-attention-task \
  --compute-precision bf16
```

统一 manipulation handler 只读取 checkpoint 的 `policy_input`、normalization 和公共模型 hooks；它不会按模型架构、权重来源或 benchmark 名称选择推理实现。没有 task normalization 的基础转换 checkpoint 会拒绝物理在线服务，不能用未归一化 action 冒充可执行 benchmark policy。Conditioned 模型通过同一个 runtime metadata hook 把三轴 assembly 暴露到 `/health`；这是状态信息，不是 server 的模型选择器。

Conditioned family 声明通用 `supports_action_prefix_conditioning` capability，但具体 checkpoint 是否能用 RTC 仍由结构与训练合同共同决定：提供该 capability 的 action core 支持逐 action timestep 和干净前缀 inpainting，当前 `cross_attention_dit` action core 不提供它；checkpoint 还必须保存正数 `rtc_training_max_delay_steps`。官方配置的 `max_delay=8` 是 `torch.randint` 的 exclusive 上界，转换后保存的最大合法前缀是 7。在线执行窗口由 eval/client 显式选择，不从外部训练 run 的默认执行窗口猜测；H30、执行 24 步时，公共 overlap 公式得到 6 步前缀。Conditioned 目前不声明 `supports_action_prefix_guidance`，因此不会被 `--rtc-strategy training-free` 选中。

固定 batch 的训练 lockstep 只验证 action header：官方和 Enactive 隔离环境分别读取同一组预生成 VLM hidden、state、action、noise、sigma 和 dropout seed。每一步比较 loss、global grad norm、梯度 probe、参数 probe，并在指定里程碑逐 tensor 比较全部 181 个 action-header 参数。两侧都使用 BF16 autocast、FP32 action header、AdamW (`lr=1e-4, betas=(0.9,0.999), eps=1e-8, weight_decay=0`)、constant LR 和 grad clip 1.0。官方配置保留 `warmup_steps=1000`，但 Transformers 的 `constant` scheduler 不消费 warmup，实际第一个 update 即使用完整 LR。

```bash
enactive psi0 train-lockstep \
  --action-checkpoint "$ACTION" \
  --enactive-checkpoint output/policy-init-conditioned-joint-attention-dit \
  --reference-root ../reference/Psi0 \
  --workspace outputs/analysis/psi0_lockstep \
  --num-steps 20 \
  --snapshot-steps 1,10,20 \
  --atol 0 --rtol 0
```

对完整 RTC task checkpoint 做同样验证时，`--action-checkpoint` 可直接指向官方 combined `model.safetensors`，并把官方 exclusive 上界显式传给 fixture：

```bash
enactive psi0 train-lockstep \
  --action-checkpoint <official-task-run>/checkpoints/ckpt_40000/model.safetensors \
  --enactive-checkpoint output/policy-conditioned-joint-attention-task \
  --rtc-max-delay 8 \
  --reference-root ../reference/Psi0 \
  --workspace outputs/analysis/psi0_task_rtc_lockstep \
  --num-steps 20 --snapshot-steps 1,10,20 --atol 0 --rtol 0
```

正式训练仍走统一入口。Data YAML 是 H16 的唯一 owner，canonical action width 必须不超过 D36；初始化 checkpoint 的 H16 learned positional embedding 不允许被其他 Horizon 静默 retarget。官方 post-training 数值合同使用 `joint-attention-dit-posttrain` runtime 和普通 DDP：

```bash
enactive train --init "$INIT_CHECKPOINT" conditioned-qwen3-vl-joint-attention-dit <compatible-h16-data-preset-or-yaml> \
  --runtime joint-attention-dit-posttrain \
  --accelerate ddp-g2 \
  --output output/conditioned-joint-attention-dit-posttrain
```

### 阶段产出

| 产出 | 路径示例 |
|------|---------|
| policy-init（完整初始模型） | `<models-dir>/policy-init` |
| 训练检查点 | `./output/enactive_cotrain_xxx/checkpoint-XXXXX` |

> 下一步使用 [../../training/evaluation.md](../../training/evaluation.md) 评估训练好的模型。
