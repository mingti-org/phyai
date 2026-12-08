# Layerwise · Action Flow

运行时使用 `model_type=layerwise`、`generator_core=action_flow`。模型入口是 `LayerwiseModel`，`ActionFlowConfig` 描述动作组件配置，`ActionFlowCore` 拥有数值计算；实现位于 `enactive/modeling/models/layerwise/action_flow/`。

其嵌套动作生成器使用 `ActionFlowGeneratorConfig`（`model_type=action_flow_generator`）。`LayerwiseFlowMatchingGenerator` 为受支持的 VLM 后端实现共享的 decoder-based action flow。

本文中的 Pi / OpenPI 描述结构与外部权重来源案例，不是独立模型包或主类名。

本文完整描述逐层动作生成的模型边界、forward 主线、内部维度和 attention 语义。公共输入协议、prompt、action token、visual memory、geometry memory、loss 和评估不在这里重复，分别见：

| 主题 | 文档 |
|------|------|
| 数据与 metadata | [../../data/index.md](../../data/index.md) |
| prompt 与 message layout | [../../action_context/prompt.md](../../action_context/prompt.md) |
| 动作表示、hist/future Token 与 context mix | [模型输入、动作与上下文](../../action_context/index.md)、[动作分词器](../components/action_tokenizer.md) |
| state 输入位置 | [../state_input.md](../state_input.md) |
| video_vit / visual memory | [../visual_memory.md](../visual_memory.md) |
| VGGT-Omega / geometry memory | [../geometry_memory.md](../geometry_memory.md) |
| loss 组合 | [../../training/losses.md](../../training/losses.md) |
| 训练 runtime | [../../training/runtime.md](../../training/runtime.md) |

## 定位与边界

layerwise action-flow 是一个 **VLM understanding stream + generator generation stream** 的 flow-matching 动作模型，可用于导航和操控。Pi/OpenPI 描述外部结构与权重来源；完整结构对应、官方权重来源和数值复现是三个分别验证的事实。两个逐层对应的 transformer tower 通过 prefix KV/self-attention 传递条件，这里沿用 **MoT（Mixture-of-Transformers）** 作为 attention substrate 的名称。代码和配置使用 `und/gen` 表达这两个 stream：

```text
Instruction + current/history visual inputs + optional memory tokens
        |
        v
VLM und stream
        |
        | hidden states / KV
        v
prefix KV -> suffix self-attention
        ^
        |
state token + noisy action tokens + timestep
        |
        v
Generator gen stream
        |
        v
flow-matching trajectory head
        |
        v
canonical H-step action
```

它的核心不是“让 VLM 直接输出动作文本”，而是让 VLM 产生可供 generator 读取的语言-视觉上下文；连续动作仍由 flow matching generator 生成。

### 对外模型身份

完整模型与官方模型的对应关系统一见[外部模型对应表](index.md#external-model-correspondence)。本页后面的清单负责具体文件、算子和使用条件，不另维护一套模型身份表。`generator_hidden_size=1024`、adaRMS 或 `action_flow` 都不能单独证明模型是 π₀.₅；`source_format=openpi_pi05` 只说明转换格式，`policy_recipe=pi05_libero` 只说明输入 recipe，二者都不能证明源权重经过 LIBERO 微调。官方权重身份必须追溯实际下载来源和转换记录。

### 职责边界

| 层 | layerwise action-flow 负责 | 不负责 |
|----|--------------|--------|
| VLM und | 加载 Qwen / PaliGemma backend，生成 understanding hidden states | 数据采样、prompt 文案选择 |
| Memory 输入 | 接收 visual/geometry memory adapter 产出的 embeddings | 定义 memory adapter 内部算法 |
| MoT cross-path attention | 规定 und 和 gen 如何互相可见 | 定义 context mix 的采样比例 |
| Generator | 用 timestep 调制 gen transformer，预测速度场 | 定义 action norm stats |
| Inference | 复用 und cache，迭代 denoise action | Habitat planner / simulator 状态管理 |

这条边界很重要：同一批 VLA sample 可以被 layerwise、conditioned 或未来模型消费；但 und/gen attention 拓扑属于 action-flow 模型内部，不属于 dataloader 或 prompt。

### 与相近 VLA 结构的关系及设计取舍

#### OpenPI π0 / π₀.₅ 对齐与扩展

layerwise action-flow 保留了 π0/π0.5 的关键形状：

- VLM und stream + generator gen stream；
- gen generator 通过 MoT cross-path attention 读取 und context；
- generator 使用 timestep-conditioned adaRMS；
- flow matching 生成 action chunk。

但 layerwise action-flow 面向导航做了额外工程化：

| 方面 | layerwise action-flow 扩展 |
|------|--------------|
| 输入 | VLN instruction、历史图像、hist action、可选 geometry memory |
| 动作 | canonical navigation action，通常有效维度为 `dx, dy, dz, dyaw` |
| 评估 | 同时看 open-loop action 误差和 Habitat closed-loop |
| 记忆 | video_vit / geometry memory 可插拔，不写死在 action-flow head |

layerwise action-flow model YAML 描述结构，并用公开的 attention/layout/activation 字段组成 prefix-KV/self-attention 主路径；它们不选择输入协议，也不绑定 data adapter。需要逐元素 attention 对齐时使用 `qk_softmax_fp32 / torch_eager`，普通训练使用 `scaled_dot_product / torch_sdpa`，BF16/FP16 CUDA 推理可以显式使用 `scaled_dot_product / flash_attention_2`。严格复现 OpenPI 时仍应优先保持 checkpoint 固化的 attention 合同。固定形状的服务进程可以通过 inference runtime 的 `compile_mode` 选择只编译 tensor-only action suffix；BatchFeature 整理和 prefix KV cache 构建保持 eager。该路径拒绝 RTC-trained checkpoint 和动态 action prefix。编译延迟到实际调用，新的 batch 或 prefix KV 序列长度可能触发新图，因此需要按实际请求形状预热，而非仅按配置预热一次。

π₀.₅ base 与 LIBERO 的 OpenPI 参考配方共用 Model 别名 `pi05-openpi`。base 输入选 `openpi-pi05-base` Runtime，LIBERO H10 参考选 `openpi-pi05-libero` Runtime 和默认的 SDPA、`split` 执行。对应 Runtime 的 `prompt_path` 分别指向 `openpi_pi05_state_instruction.py` 和 `openpi_pi05_instruction.py`，它们只决定文本和媒体排列；base 输入的精确 token/image 序列化仍由 PaliGemma backend processor 处理。这里的 model 与 prompt 名称只描述结构、算子和输入格式；LIBERO 只保留在数据、runtime、eval 与初始化 checkpoint 来源中。LIBERO 训练的 `libero_joint_action` adapter 只生成 base/wrist RGB、proprio state、action 和 instruction 的 `libero_joint_physical_v1` 物理合同。`enactive/modeling/models/layerwise/action_flow/runtime.py` 的 `Pi05TrainingFeatureAdapter` 再生成官方 token ids、position ids、image prefix 和 state/action padding，因此模型数学不由数据 builder 决定，也不依赖转换 checkpoint 中不存在的 `AutoProcessor`。训练组装完成后，有效 `prompt_path` 以文件名写进 checkpoint，实际使用的模板文件由共享保存流程一并携带。恢复训练、合并分片和导出 RLT 策略均沿用产物内的模板，移动 checkpoint 后不依赖原路径或仓库同名模板。这里携带的是所选模板文件本体；模板导入的 Python 模块仍由运行环境提供。

Model/Data/Runtime/Accelerate 的完整组合和启动检查见 [Pi0.5 微调](../../training/pi05_finetuning.md)。同一 adapter 也可消费 `joint_position_physical_v1`：state/action 维度可在 32 以内变化，数据层提供 post-transform q01/q99 和显式 physical `valid_dim`，adapter 统一 pad 到模型 32 维。若数据显式提供 `right_wrist`，第三路图像及其 token mask 会启用；未提供时仍沿用第三路空白图像。episode 尾部的无效 timestep 通过 `action_mask` 排除；单步 width padding 是否参与主 loss 则由 checkpoint 的 `flow_matching_padding_mode` 决定。

action-flow 还声明 `supports_action_prefix_conditioning` 和 `supports_action_prefix_guidance`。trained-prefix RTC 的 checkpoint 在 action expert 内使用逐 token timestep：已承诺前缀取 `t=0`，后缀取当前 ODE timestep；split/fused adaRMS 都接受同一逐 token condition，不改变 checkpoint 参数形状。推理的每个 ODE step 前后都会把前缀硬钳回 checkpoint-normalized action，只有后缀被更新。training-free RTC 不要求 checkpoint 学过 prefix；action-flow generator 把同一 encoded prefix 作为 endpoint guidance target，在 ODE 内用 `action_prefix_strategy=training_free` 修正速度场，但仍不接受 client/raw `previous_action_chunk` 或 `rtc_action_mask`。handler status 通过 `rtc_strategies` 暴露实际可用策略。action-flow runtime 是 prefix 编码的唯一模型 owner：关节前缀按 checkpoint 的 `chunk_anchor`/`absolute_target` 合同编码，navigation prefix 使用 navigation checkpoint normalizer；两个 handler 只提交 canonical physical prefix，不拥有 action-flow 内部 padding 或 action expert 逻辑。

PaliGemma/OpenPI 的 SentencePiece 来源只传给 `enactive openpi convert --policy-tokenizer`；转换后的 checkpoint 将其归档为 `policy_tokenizer.model`，之后训练与推理都使用 checkpoint-local 文件，model YAML 不保存来源路径。LIBERO 的在线 handler 由 runtime YAML 的 `artifact.online_policy_contract: manipulation` 写入 checkpoint manifest，不属于模型结构，也不从上述 Prompt 名称推断。这些输入 recipe 不记录权重的训练历史：LIBERO 训练可从官方 base 权重开始，只有实际源 checkpoint 是官方发布的 LIBERO 微调权重时，才应标为官方 π₀.₅-LIBERO。`runtime.compute_precision` 只建立本次训练的 autocast，`runtime.parameter_precision` 决定模型加载和标准 checkpoint 权重 dtype，`runtime.optimizer_precision` 独立决定 Adam master 参数和 `m/v` 状态。FSDP reduce 仍由训练 backend 的明确策略负责，不能从 optimizer dtype 隐式推导。推理 autocast 由 `inference.compute_precision` 选择，参数 dtype 由 checkpoint 恢复。模型在每次前向读取当前 autocast dtype。`operators.gelu` 选择激活计算，`operators.glu` 选择逐步执行或编译激活与乘法。VLM 的原生文本 attention 配置由 `vlm_config.attn_implementation` 保存。数据 adapter 和 runtime 都不能改写模型算子。加入 video_vit 或 geometry memory 的配置不再是 OpenPI 原版等价路径。

#### 结构对比

| 项目/范式 | 结构特点 | 和 layerwise action-flow 的关系 |
|-----------|----------|------------------|
| OpenPI π0/π0.5 | VLM und + generator gen + flow matching | layerwise action-flow 的基本骨架来源 |
| GigaBrain-style Joint LM loss | und 输出接 lm_head，generator 同图训练 | layerwise action-flow 保留这种正则化思路 |
| Alpamayo-style CoT / future token | 文本推理和离散 future token 作为辅助监督 | layerwise action-flow 通过公共 context mix 消费类似训练信号 |
| UnifoLM-style VLM encoder + DiT | VLM hidden 作为 generator 条件 | 与 action-flow 的 prefix-KV/self-attention 路径不同，更像独立 policy decoder |
| Geometry-aware VLA | 3D/geometry features 通过 projector 注入 policy | layerwise action-flow 用 geometry memory adapter 保持解耦 |

#### 设计取舍

| 选择 | 好处 | 风险 |
|------|------|------|
| 同深度、缩宽度 generator | 保留层级对齐，降低参数量 | generator 表达能力受 hidden size 限制 |
| MoT cross-path attention 读取 und | generator 可以直接使用 VLM 上下文 | attention mask 必须严格保证训练/推理一致 |
| Joint LM loss | 保持 und 表示的语言性和可解释性 | LM loss 与 action loss 可能冲突 |
| flow-matching action chunk | 连续动作平滑，适合 h16/h32 chunk | denoise 步数、采样温度会影响推理稳定性 |
| 可插拔 visual/geometry memory | 结构扩展清晰 | 必须用 ablation 证明 memory 确实被使用 |

### 代码边界

| 位置 | 责任 |
|------|------|
| `enactive/modeling/models/common/mot_attention.py` | layerwise cores 唯一共享的 MoT Q/K/V 拼接、visibility mask、eager prefix operator 和 attention backend dispatch |
| `enactive/modeling/models/common/operator_config.py` | 统一算子（含 GELU、GLU、attention）实现选择与持久化校验 |
| `enactive/modeling/models/common/operator_config.py` | 算子名称、退役字段拒绝及 MLP 持久化语义版本合同 |
| `enactive/modeling/models/layerwise/` | layerwise cores 共用的 `LayerwiseModel`、配置 codec 和生成器执行组件注册表 |
| `enactive/modeling/models/layerwise/action_flow/config.py` | action-flow checkpoint 的 attention/layout/activation 配置归一化、旧字段迁移拒绝和单一序列化入口 |
| `enactive/modeling/models/layerwise/action_flow/model.py` | `ActionFlowCore` 执行组件，由 `LayerwiseModel` 调用 |
| `enactive/modeling/models/layerwise/action_flow/runtime.py` | action-flow 训练/推理输入、condition 构造、action denoise 与输出裁剪 specialization；Pi0.5 policy tensor 合同也只在这里 |
| `enactive/modeling/models/layerwise/action_flow/flow_matching_generator.py` | action token、adaRMS、共享 prefix-KV/suffix-reader forward 与 KV cache |
| `enactive/modeling/components/vlm/gemma3.py` | Gemma3 processor、视觉占位符、decoder math 与 backend-owned attention mask |
| `tools/opendm/convert_dm05_to_pi.py` | OpenDM 组合权重到 layerwise action-flow namespace 的一次性离线导入 |
| `tools/opendm/check_dm05_train_step_parity.py` | 固定官方版本与 Enactive 的隔离 tiny training-step lockstep |

Physical sample 的训练与推理共用 action-flow runtime 中的相机槽位、SentencePiece 编码和 state padding。当前 state 统一 padding；训练读取数据统计，在线读取 checkpoint-local normalizer。Processor prompt 的渲染保持由公共 prompt adapter/collator 负责。

action-flow 的 `model.py` 不再手写第二套推理流程，也不存在来源专属 cross-path runtime。所有训练和推理都先编码 prefix，再由 suffix reader 消费对应层的 KV；代码中的 `_encode_prefix` 与 `_read_suffix` 是这两个阶段的唯一主入口。推理可以跨 ODE step 复用 cache，训练可以按一次调用建立临时 cache，但这只是 cache 生命周期差异，不是两种模型范式。模型差异只在 `runtime.py` 的 token/conditioning specialization，attention 骨架是公共实现。`operators.mot_attention` 供 action/Gen attention 使用，`operators.vision_attention` 供显式视觉覆盖使用。Gemma3 的视觉 `auto` 可在 CUDA FP16/BF16 环境解析到 HuggingFace `flash_attention_2`。`operators.gelu` 选择受支持组件的 GELU，`operators.glu` 独立选择 PaliGemma gated MLP 中 GELU 与 up 乘法的执行方式。SigLIP 仅受 GELU 选择影响；continuous projection 和 timestep 在通用实现中使用模型参数 dtype，并在必要的输入/输出边界使用 FP32，因此可由 parameter/compute precision 组合出不同来源的数值口径，而不需要 recipe 对象。π₀.₅ 的 eager attention 算子测试直接校验 `qk_softmax_fp32 / torch_eager` 的 grouped-GQA、FP32 QK 累积和 FP32 softmax。`pi05-openpi` 选择 PyTorch SDPA，其完整模型对照使用已保存的 LIBERO H10 训练轨迹。SDPA 对有效 query 保留 fused kernel，对全 mask query 显式恢复官方有限负 mask 的均匀 P×V 及其 V 梯度语义，避免 PyTorch SDPA 的零输出行为形成 checkpoint 数值合同差异。`flash_attention_2` 对标准双向 understander prefix 训练，把每个样本的有效 understander token 与完整 generator token 打包成 varlen 序列：understander query 只看 understander，generator query 看 understander+generator；同一打包计划在各层复用。它也对 B=1 padding-only cache 推理先选出有效 understander token/KV，再使用 PyTorch 内置 FlashAttention2 kernel 和原生 GQA，后续 denoise 不再逐层重复 unpad；原输入没有 padding 时也属于这条 unmasked 路径。cache 构建阶段显式返回 `fa2_unmasked_eligible`，generator 必须沿调用链传递该值，不能根据 KV 长度是否缩短推断资格，否则无 padding 样本会错误保留全 True mask 并回退 SDPA。任意 CoT/future/causal/block mask 显式回退到共享 SDPA。真正选择 unmasked FA2 但 CUDA、dtype 或 shape 不兼容时不会静默换 kernel，而是直接报错。三种 MoT 实现都不受 BHSD/BSHD tensor layout 或 `adarms_layout` 影响；`adarms_layout` 只定义 split/fused 参数模块、权重名称和 shape 的 checkpoint ABI。不存在按 `layer_aligned` / `cached_suffix` 选择拓扑的主循环分支；旧 selector 只由离线迁移工具改写，业务 loader 不再解释它们。

## 核心结构与数据流

![图像、视频、几何和文本经 VLM Processor 形成 Understanding States；prefix 产生逐层 KV，action suffix 通过 self-attention 读取，再输出 Velocity Field。](../../assets/images/architecture/pi-main-structure.png)

*layerwise action-flow 的双流主结构：Understander 先提供逐层 KV，Generator 的 action suffix 读取条件并预测 flow-matching velocity field。*

### 理解流（Und Stream）

Und stream 是可插拔 VLM backend。当前主要 backend：

| backend | 说明 |
|---------|------|
| `qwen3_vl` | 默认 Qwen3-VL 路径，支持 image/video processor、DeepStack visual features |
| `qwen3_5` | Qwen3.5 hybrid understander；generator 由 `generator_attention_layout` 控制，新 preset 使用 24 层 Full Attention |
| `paligemma2` | PaliGemma2 路径 |
| `gemma3` | Gemma3 路径；image-placeholder + 逐层 decoder adapter，并保留 q/k norm 与 local/global RoPE |

`gemma3` 不是新 family，而是 Pi-like 可复用 VLM backend。DM0.5-like 也不是另一种 `model_type`：它的本体仍是 understander prefix 形成 KV、action suffix 通过 self-attention 读取这些 KV。Flow matching、Euler solver 和 Gemma3 action expert 是 generator 实现细节，不改变这条信息传递哲学。

OpenDM 发布的组合 checkpoint 使用自己的外部 tensor namespace。该来源不能直接成为 Enactive runtime identity，需先做一次性导入：

```bash
enactive tool run opendm/convert_dm05_to_pi.py -- \
  --dm05-checkpoint /path/to/DM05 \
  --output-dir output/policy-init-pi-gemma3
```

转换器把 `model.vlm.*` 映射到 `understander.*`，把 layer-compatible action expert、action projection、time MLP 和 split adaRMS modulation 映射到 action-flow generator。官方 checkpoint 的 language stack 为 2560/10240，action expert 为 1024/4096；转换器从 `action_config` 固化 generator 宽度，同时校验 prefix-KV 复用所需的层数、attention heads、head dimension、hybrid layer layout 和 RoPE 一致。它还将共享的 `flow_matching_padding_mode` 固化为 `valid_only`：训练时 mask 混合后的 padding action 并按逐样本有效元素计算 loss，推理时每个 ODE step 进入 action expert 前使用同一 mask。输出初始化 checkpoint 的身份只保存 `model_type=layerwise` + `generator_core=action_flow` 与 `understander_backend=gemma3`，并归档可重载的 Gemma3 HF processor/tokenizer 资产；它不生成 PaliGemma/OpenPI 专用的 `policy_tokenizer.model`。来源标签留在离线转换报告，不参与 train/eval/server dispatch。OpenDM 的 prompt serialization、robot/control-mode profile 和 `norm_stats.json` 还需要由下游 Enactive data/runtime 显式对齐并通过评估，因此这一步不直接宣称 source server parity。

Und stream 输出两类信息：

- 给 language modeling head 的 und hidden states；
- 给 generator 读取的 und KV / hidden states。

#### 理解流典型内部维度

Qwen3-VL 2B 路径的典型结构如下。真实结构始终以 checkpoint `config.json` 为准。

| 组件 | 典型维度 | 说明 |
|------|----------|------|
| Vision tower | depth=24, hidden=1024, heads=16 | 由 VLM backend 决定 |
| Token embedding | vocab -> hidden=2048 | Qwen3-VL 语言 token embedding |
| LM transformer | 28 layers, hidden=2048 | understanding stream 主体 |
| Attention | 16 heads, 8 kv heads, head_dim=128 | 与 generator 的 attention head_dim 对齐 |
| MLP | intermediate=6144 | Qwen3-VL 2B 典型配置 |
| lm_head | hidden=2048 -> vocab | 用于 Joint LM loss |

Qwen3.5-0.8B 来源配置使用另一组维度：ViT depth=12、hidden=768、output=1024；text hidden=1024、24 层、intermediate=3584、8 heads、2 kv heads、head_dim=256。Qwen3.5 的 linear attention 是 causal recurrent mixer，因此该 backend 强制 `vlm_und_causal=true`。新 preset 中 understander 按 `3 x linear_attention + 1 x full_attention` 重复，保留原生 18 个 GatedDeltaNet + 6 个 Full Attention 层，该 preset 默认使用同深度同宽度的 Generator，并在 24 层都使用 Full Attention：

- understander 的 Full-Attention 层直接提供原生 K/V；
- understander 的 GatedDeltaNet 层继续按原生 recurrent 路径更新 und，同时由对应 generator attention 的 K/V projection 从归一化 und hidden 生成 condition K/V；
- generator 每层都以自己的 Q 读取 `[K_und; K_gen] / [V_und; V_gen]`，所以 24 层都有 und→gen 条件；
- 推理 cache 的 24 个 entry 都保存 und condition K/V。

Generator 的 hidden 和 FFN 宽度可通过 `generator_hidden_size` 与 `generator_intermediate_size` 独立调整，包括只设置 FFN 的情况。Hybrid 理解层对应 Full-Attention 生成层且宽度不同时，由 Generator 自有的 condition K/V 投影连接两流；KI 只隔离 Understander 动作梯度，保留这些投影的训练梯度。已有 checkpoint 的尺寸与归一化布局必须匹配请求，不能仅改元数据继续训练。

`generator_attention_layout=match_understander` 只用于兼容已经导出的旧 hybrid action-flow checkpoint；新 Qwen3.5 配置显式使用 `full`。条件 K/V 投影复用 `enactive/modeling/components/vlm/decoder.py`，纯 PyTorch 可见性 mask 放在 `enactive/modeling/models/common/attention.py`。两个 layerwise core 的 cross-path Q/K/V 拼接、GQA、mask dispatch 和 attention 数值实现都走 `enactive/modeling/models/common/mot_attention.py`；`operators.mot_attention` 显式选择数值约定与后端，BHSD/BSHD 只描述 tensor layout，不选择 kernel。adaRMS、flow-matching residual 和生成 token 类型仍是 generator specialization，不是另一套 attention 架构。

如果启用 geometry memory，geometry tokens 会先由 `enactive/modeling/components/geometry_memory/` 投影到 VLM hidden dim，再按 prompt marker 插入 und embedding 序列。layerwise action-flow 只消费这些 embeddings，不关心 VGGT-Omega 内部如何产生 tokens。

物理观测历史通过已有 `supports_observation_history` stream capability 校验。历史相机各自经同一 visual-memory adapter 压缩，保留当前相机 token 数。历史输入只包含视觉观测与时间信息，不创建历史状态投影或额外状态 tokens。当前机器人状态仍由 `state_input_mode` 选择的文本或 generator 输入路径提供。

如果启用 `cognitive_map`，prompt 会放入一个普通文本 marker：`<cognitive_map>`。action-flow 在 und context 构建后，把这个 marker 的 token span 替换成少量同质的 CognitiveMap continuous embeddings；没有新增 tokenizer special token，也不需要扩 Qwen embedding 表。v0 只使用训练/推理已经存在的因果历史输入：`visual_memory_pixel_values_videos`、`visual_memory_video_grid_thw`、`visual_memory_pose_delta` 和 `visual_memory_frame_gaps`；不会读取未来轨迹，也不要求数据集先新增字段。默认结构是固定 K=8 map slots + per-slot MLP + flatten MLP，避免自由 attention 的不稳定性。这些 token 不对应不同 tokenizer id，也不按 start/turn/loop 等类型分色；slot 类型只在 encoder 输入侧作为可选特征，输出给 action-flow 的是统一 token 接口。

### 生成流（Gen Stream）

Gen stream 是 generator。输入 token 结构：

```text
[state_token, action_token_1, ..., action_token_H]
```

| token | 来源 | 用途 |
|-------|------|------|
| `state_token` | `state_proj(current_state)` | 给 generator 一个当前连续 state 上下文 |
| `action_tokens` | `action_in_proj(noisy_actions)` | flow matching denoise 的动作序列 |
| `timestep` | sinusoidal time embedding | 通过 adaRMS 调制每层 generator |

训练/推理时只取 action token 对应的输出预测速度场；`state_token` 的输出不直接回归动作：

```text
gen_output[:, 1:, :] -> action_out_proj -> v_t
```

#### 生成流典型内部维度

| 组件 | 典型维度 | 说明 |
|------|----------|------|
| generator transformer | 28 layers, hidden=1024 | Qwen3-VL 2B 路径与 und 同深度、缩宽度 |
| Attention | 16 heads, 8 kv heads, head_dim=128 | head_dim 与 und 对齐，便于拼接 Q/K/V |
| MLP | intermediate=1536 | 缩宽度 generator |
| state projection | state_dim -> 1024 | 当前连续 state 变成 1 个 gen token |
| action input projection | action_dim -> 1024 | noisy action tokens |
| action output projection | 1024 -> action_dim | 预测 flow-matching velocity field |

Und hidden size 和 generator hidden size 可以不同，但逐层 KV 对接所需的 `num_heads` / `head_dim` 必须对齐。hidden size 的差异只影响各自 Q/K/V projection 的输入维度。

### adaRMS 布局（adaRMS Layout）

Generator 使用 timestep-conditioned adaRMS。当前默认是 split-per-norm 布局，兼容 OpenPI pi0.5 风格：

```text
timestep -> time MLP -> per-layer adaRMS parameters

attention norm:
  norm(x) * (1 + scale_attn) + shift_attn
  residual + gate_attn * attention(...)

ffn norm:
  norm(x) * (1 + scale_ffn) + shift_ffn
  residual + gate_ffn * ffn(...)
```

archived checkpoint 可能使用 fused-per-layer 布局；这种结构应通过 archived 模型配置显式声明，不应写进新默认配置。

### 参数量口径

| 模块 | 典型规模 | 说明 |
|------|----------|------|
| VLM vision tower | 约数亿参数 | 由 VLM backend 决定，可冻结或微调 |
| VLM LM und stream | 约 1B+ | Qwen / PaliGemma 主体 |
| generator | 约数亿参数 | gen stream |
| adaRMS / generator projections | 约数千万到亿级 | 取决于层数和 hidden size |
| Qwen3.5-0.8B layerwise preset | 1,450,703,968 | VLM 853,766,208 + generator 596,937,760 |

Qwen3.5 action-flow generator 的 596,937,760 个参数进一步分为：24 层 Full-Attention transformer 440,414,208（attention 176,173,056 + MLP 264,241,152），以及 state/action/time/adaRMS projections 156,523,552。VLM 数量包含 init exporter 加入 action tokenizer 后扩展的 762 个 embedding rows；未扩 tokenizer 的原始 Qwen3.5 VLM 是 852,985,920 个参数。相比旧 hybrid generator，总参数减少 57,648,960；原因是该配置下 GatedDeltaNet 的 projection 与 recurrent mixer 参数总量高于对应 Full-Attention 层。

参数量只用于判断显存和 checkpoint 兼容性，不应写进训练 runtime。真实模型规模以 checkpoint `config.json` 和 state dict 为准。

### 注意力可见性与训练/推理一致性

layerwise action-flow attention 只回答一个模型内部问题：**generator suffix 能读取哪些 prefix KV？**基础模式遵循 train-test 一致性：generator 读取 instruction、视觉/记忆 token 和 hist action context，不读取仅用于训练监督的 CoT、future action token 或本步 summary label。显式 `*_gen` 实验模式例外：训练时读取当前 GT assistant label，推理时先由 understander 生成同类 label，再将生成结果交给 generator。

公共 `context_mix` 只定义 batch 中有哪些 token 和 label；动作语义与时间轴见[模型输入、动作与上下文](../../action_context/index.md)，tokenizer 生命周期见[动作分词器](../components/action_tokenizer.md)。layerwise action-flow 只负责消费公共 batch，并通过 `EnactiveBase` 的 optional `UnderstanderVisibility` contract 表达可见性；两个 layerwise core 共用同一 MoT attention helper。

#### 理解流与生成流分区（Und / Gen）

```text
U: understanding context
   instruction + visual tokens + memory tokens + hist action
   + optional historical summary context

C: CoT / reasoning label
F: future action token label
Y: current-step summary label
G: generation tokens
   state token + noisy action tokens
```

训练时会根据 `context_mix` 出现 `U + C + G`、`U + C + F + G`、`U + F + G`、`U + Y + G` 或 `U + Y + F + G`。基础模式推理时通常只有 `U + G`；`*_gen` 推理先生成 `C/F/Y`，再运行 action generator。各区段的可见性为：

| 区段 | generator 是否可见 | 原因 |
|------|-----------------|------|
| `U` | 可见 | 推理时真实存在的上下文 |
| `C` | 基础模式不可见；对应 `*_gen` 可见 | CoT label visibility 由逐样本 mode 决定 |
| `F` | 基础模式不可见；对应 `*_gen` 可见 | future Token visibility 由逐样本 mode 决定 |
| `Y` | 基础模式不可见；`*_gen` 可见 | Summary 与同一 assistant label 共享 visibility |
| `G` | 可见 | generator 自身通常双向 denoise |

#### 理解流可见性（Understander Visibility）

当前公共 `UnderstanderVisibility` contract 使用 `und_ar_mask` 表示 understander token 分组：

| 值 | 语义 | generator 可见性 |
|----|------|----------------|
| `0` | prompt / visual / hist / historical summary context | 可见 |
| `1` | causal CoT / summary label | 取决于 `gen_block_threshold` |
| `2` | causal future action token / T/T coordinate target | 通常不可见 |

实际规则是 `und_ar_mask < gen_block_threshold`，并与 padding mask 相交：

- `gen_block_threshold=1` 时只读取值 `0`；用于 `cot_only/cot_fut/fut_only/none`。
- `gen_block_threshold=2` 时读取值 `0/1`；用于 `cot_only_gen`，也兼容旧 `full_cot_gen/full_cot_cache`。
- `gen_block_threshold=3` 时读取值 `0/1/2`；用于 `cot_fut_gen/fut_only_gen`。
- threshold 可以是 batch 内逐样本张量，因此基础模式与 `*_gen` 可以按比例混在同一个 batch。
- padding token 永远不作为 generator 可见 key。

逐样本混合是 attention contract 支持的消融能力，不是推荐的默认 recipe。正常训练选择基础族或 `*_gen` 族之一；Pi0.5 subtask runtime 使用 `cot_fut_gen: 1.0`，其中公共 `cot` label 表示 semantic subtask。

训练组装会把 Prompt recipe 的默认 inference context 写入 checkpoint `config.json`。Manipulation handler 仍只调用 model-owned `build_policy_inputs()` / `infer_policy()` hook；action-flow hook 恢复该字段并用同一 PromptAdapter 渲染 prompt。`cot_fut_gen` 时先 autoregressive 生成 subtask 与 FAST future Token，再将生成后的完整 understander 序列交给 flow-matching action expert。旧 checkpoint 没有该字段时保持单阶段路径。

不要把 mask 值 `1` 本身写成“generator 可见”或“generator 不可见”；可见性必须和 threshold 一起解释。

`vlm_und_causal` 只控制 understanding stream 内部 prompt 区段的可见性，必须保存在模型 config 中：`false` 表示 encoder-style 双向 prompt，`true` 表示更接近 autoregressive VLM 预训练的 causal prompt。无论该开关如何，generator 都只能读取当前路径允许、且推理时真实存在的 context。

#### 推理矩阵

推理时没有 CoT / future / current-summary label：

```text
       key:    U        G
query:
U             U->U     blocked
G             G->U     G->G
```

- `G->U` 允许 generator 读取 prompt / visual / memory / hist context。
- `G->G` 通常双向，因为 flow matching 需要并行 denoise action chunk。
- `U->G` blocked，VLM und stream 不读取 generator token。

#### 训练矩阵

存在 CoT、summary label 或 future token 时，当前一致性原则可写成：

```text
       key:    U        C/Y       F        G
query:
U             allowed   blocked   blocked  blocked
C/Y           allowed   causal    blocked  blocked
F             allowed   allowed   causal   blocked
G             allowed   blocked   blocked  allowed
```

这不是要求所有 backend 物化同一张二维矩阵，而是要求 label 区段能读取必要前文、prompt 区段不能读取未来 label、generator 不能读取 training-only label，且 gen 内部可以双向 denoise。

#### Summary 的两种位置

| 名称 | 位置 | generator 可见 |
|------|------|-------------|
| `Y_in` / summary context | user prompt 中的历史进度文本，属于 `U` | 可见 |
| `Y_out` / summary label | assistant 端本步 summary 目标，属于 `Y` | 不可见 |

启用 summary 的在线流程是：上一步 `_last_summary` 先渲染进本步 user prompt；generator 基于当前 prompt 预测动作；另一次 generation 产生本步 `<summary>...</summary>`；解析结果只供下一步使用。本步生成的 `Y_out` 不进入本步 generator。

#### 数据时间轴约束

```text
history images / memory frames: 过去若干帧到当前帧
hist action tokens:            t-K ... t-1
action target:                 t ... t+H-1
```

Hist action 和 future target 不得重叠；当前帧是动作预测起点。图像历史长度不能用于推断 action horizon，两者都应从 checkpoint / data config 恢复。`frame_ebbinghaus` 或 `arc_ebbinghaus` 只改变历史图像选择，不改变 action target 语义。

离散动作辅助头和推理采样后处理由公共 owner 提供。action-flow 支持 `num_samples`、`smooth_sigma`、`chunk_ensemble`、`act_lambda`，实现位于公共 action sampling helper；`discrete_action_classifier` 通过 `EnactiveBase.set_discrete_action_classifier_config(...)` 构建，默认不开启。

### 联合语言建模损失（LM Loss）

layerwise action-flow 可以在同一次 MoT forward 中计算 LM loss：

```text
und output -> lm_head -> next-token CE
gen output -> action_out_proj -> flow matching loss
```

这个设计让语言/视觉 und stream 不只是 generator 的静态 encoder，也能被语言目标正则化。是否启用 LM loss、future token CE、summary CE、action loss 权重，由 train runtime 和 loss 配置控制，详见 [../../training/losses.md](../../training/losses.md)。

## 配置与预设

`scripts/configs/models/` 下的 Model YAML 声明结构与算子。新训练用 `--init` 指定实际策略权重，Data 决定动作 Horizon，Runtime 和 Accelerate 分别管理训练策略与分布式拓扑。

RLinf π₀.₅ 数值对照使用 Model 别名 `pi05-rlinf`，对应的配置采用 packed 视觉 QKV。该配置选择 joint `qk_softmax_fp32 / torch_eager` attention、shared-FP32 RMSNorm、`erf / torch_gelu` GELU、`activation_product / torch_compile` GLU、compiled RoPE/residual 和显式输入缩放。[完整字段与使用条件](../../configuration/index.md#pi05-numerical-comparison-preset)

使用 `fp32_rotation / torch_compile` RoPE 对应已完成的完整模型对照（历史记录中的名称为 `fused`）；独立可选的 `compiled_static` 尚不能由这份完整模型证据替代验证。

证据分为两个范围：2026-10-27 的 8753 对照使用固定训练输入和显式 MATH SDPA、单 rank CI FP64 norm 累积后 FP32 clip 系数，两步完整梯度/Adam/权重摘要及原始 microbatch loss 一致；这不是默认分布式 optimizer 的逐位证明。2026-10-28 的 8905 对照使用同一 16 环境观测、同一显式噪声及 5 次 denoise，在匹配有效加载权重、归一化且两臂关闭 MHA fastpath 后，5120 个模型动作元素和 1280 个物理动作元素逐值一致。后者是固定输入推理证据，未运行闭环任务，两者都不能单独证明 SFT 或 RLT 学习有效。导入、归一化和运行条件属于[独立配套合同](../../training/rlt.md#reusable-pi05-numerical-comparison-configuration)。

训练 Runtime 通过 `runtime.image_training_augmentation` 选择图像变换。默认 `random`，`none` 保留已经准备好的图像，仅展平相机 batch，不裁剪、不归一化、不消耗增强随机数；`fixed_crop` 对主相机做左上角 95% crop 和 torchvision antialias resize，腕部图像不裁剪，不抽取随机数。推理不使用训练增强。`dit_config.generator_cfg.flow_randomness` 默认 `sample_seed`，保持逐样本随机键；`process_rng` 使用设备上的 FP32 Gaussian，然后使用 CPU Torch Beta(1.5, 1) 采样时间并传到设备。后者依赖每个 rank 的实际 RNG 状态及调用顺序，只设相同 seed 不足以证明等价。显式传入 `noise` / `time` 仍优先于这两种采样来源。

图像 resize/normalize 与训练增强在模型设备执行；训练 feature adapter 通过公共 collator 的 `prepare_on_device` 接收目标设备，推理通过 `build_policy_inputs(..., device=...)` 走同一图像规则。像素归一化读取 `operators.pixel_normalization`。默认 `tensor_rescale` 保留设备原有 FP32 除法；`fp32_divide` 对 uint8 resize 结果在同设备用 FP64 除 255 后立刻转回 FP32，再乘 2、减 1，以复现 FP32 除法的舍入。输出仍为 FP32，当前帧与历史帧遵守同一选择，不改变模型权重/激活精度。非 uint8 输入和独立 processor collation 不支持此可选模式，会明确报错。OpenPI uint8 的 Pillow bilinear/padding 采用设备上的整数计算，FP32 图像输入与模型权重 dtype 分别管理。匹配 RLinf 的 SFT 适配器也先搬运 observation，再调用原版预处理，避免 CPU/GPU 裁剪缩放实现不同造成额外输入差异。完整设备边界见[训练运行时](../../training/runtime.md#image-preprocessing-device)。

无状态表示 checkpoint 的 `extract_rl_observation_batch` 复用输入准备和动作解码，并对整个 batch 执行一次 VLA/表示前向，返回 `z_rl`、归一化后的 `proprio` 和物理控制量 `ref_chunk`。它目前接收固定长度 token/image 输入，不支持异构 processor 的批量推理。已有单样本 `extract_rl_observation` 保持原有物理 proprio 合同，调用方不能混用两种坐标。

### 先选哪一个

| 目标 | Model config | 说明 |
|------|--------------|------|
| 默认导航 layerwise action-flow | `enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml` | Qwen3-VL + video_vit + generator state；也是 `default` model preset 的目标 |
| π₀.₅ 原生视觉常规训练 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml` | `pi05` 选择 PyTorch tanh-GELU，语言前缀、MoT 和 SigLIP 都选择 SDPA。 |
| OpenPI π₀.₅ 参考与 base 初始化 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | `pi05-openpi` 选择原生视觉、Flax tanh-GELU 和 SDPA。LIBERO H10 的 20 步 golden 使用 `split` 训练执行。 |
| `pi05-rlt`，Stage 1 优化版表征训练 | `enactive_layerwise__paligemma_action_native_und_state_rlt_gelu_tanh.yaml` | 仅声明底座与 `model.rlt` 表征分支（不含 `model.rlt_head`），用于 Stage 1 联训动作与表征。MoT `scaled_dot_product / torch_sdpa`、GELU `tanh / torch_gelu`、GLU `activation_product / triton_fused`。[两阶段配置实例](../../training/rlt.md#rlt-config-ownership) |
| `pi05-rlt-actor-critic`，Stage 2 优化版完整 Model | `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml` | 沿用 `pi05-rlt` 的冻结特征并声明同级 `model.rlt_head`（`identity` Actor 与带输入投影的双 Q），供离线拟合与在线 episode 共用。MoT `scaled_dot_product / torch_sdpa`、GELU `tanh / torch_gelu`、GLU `activation_product / triton_fused`。[离线与在线 Stage 2](../../training/rlt.md#offline-stage2-actor-critic) |
| `pi05-rlt-eager`，Stage 1 eager 表征训练 | `enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml` | 仅声明底座与 `model.rlt` 表征分支（不含 `model.rlt_head`）；MoT attention `qk_softmax_fp32 / torch_eager`、GELU `flax_tanh / torch_eager`、GLU `activation_product / torch_eager`。[RLT 初始化与训练目标](../../training/rlt.md) |
| `pi05-rlt-actor-critic-eager`，Stage 2 eager 完整 Model | `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_mot_attention_qk_softmax_fp32.yaml` | 沿用 `pi05-rlt-eager` 的冻结特征并声明同级 `model.rlt_head`（`tanh` Actor、标准差 `0.002` 与无投影双 Q），供 Cobot 等 eager Stage 2 配方复用。MoT attention `qk_softmax_fp32 / torch_eager`、GELU `flax_tanh / torch_eager`、GLU `activation_product / torch_eager`。[RLT 初始化与训练目标](../../training/rlt.md) |

比较算子吞吐时要固定硬件、每卡 batch、视角数、重算设置和 **Data Horizon**。H10 比 H50 生成的 token 少，单步用时也会受输出长度影响。Model 文件名只标出需要区分的结构与算子数值选择，Horizon 由 Data 指定。FlashAttention2 只在标准双向 understander prefix 等受支持布局上走 varlen 快路径；CoT/future/causal 或任意 block mask 会按模型合同回退到 SDPA。

下面清单列出 Attention 和 GELU/GLU 配置声明。仓库全部 action-flow Model YAML 已显式填写 `operators.gelu` 和 `operators.glu`。表中按 `numerics / backend` 列出 YAML 选择的组合。[算子取值表](../../configuration/index.md#operator-value-naming) GELU 选择激活公式与实现，GLU 选择 `activation(gate) * up` 的执行方式，详见[逐步计算示例](../../configuration/index.md#gelu-glu-operators)。新建模型与 init exporter 也默认使用这组值。训练加载时，显式 YAML 值覆盖 checkpoint 的对应选择；自定义 YAML 省略字段才保留 checkpoint 选择。加载遵循版本化合同，旧合同须显式迁移。当前 GELU/GLU 的非默认实现仅支持 PaliGemma。其他 backend 的默认组合保留原生激活；Gemma3、PaliGemma2 默认是原生 tanh 近似 GELU，Qwen 文本 MLP 是 SiLU。Qwen 表中的 `flax_tanh / torch_eager` 是共享 generator GELU 声明，不能据此判断其真实文本激活；显式非默认选择会报错。

### Qwen 系列完整清单

| Model config | MoT Attention | GELU / GLU 声明 | 对应结构与用途 |
|--------------|-----------|----------------|----------------|
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Qwen3-VL、video_vit 历史视觉、state 进入 generator；当前默认导航配置 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 同一 action-flow generator 启用可选 TTT 记忆；当前视角输入、完整 episode 训练，见 [生成器记忆](./layerwise_generator_memory.md) |
| `enactive_layerwise__qwen3_vl_action_video_vit_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 默认结构的 und-state 消融：state 注入 understander，不注入 generator |
| `enactive_layerwise__qwen3_vl_action_native_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Qwen3-VL 原生视觉、gen state；不使用 video_vit 历史编码器 |
| `enactive_layerwise__qwen3_vl_action_native_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Qwen3-VL 原生视觉、und state；用于同时消融 video_vit 和 gen-state 注入 |
| `enactive_layerwise__qwen3_5_0p8_action_video_vit_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Qwen3.5-0.8B hybrid understander；24 层 Full-Attention generator、video_vit、gen state |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_slot_mlp_cognitive_map.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 默认 Qwen/video_vit/gen-state 路径增加实验性 CognitiveMap-v0 tokens |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_discrete_action_classifier.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 默认路径增加四分类 Habitat 下一离散动作辅助头；只用于该辅助目标实验 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_ovon_init.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 与默认结构相同，但从指定的 OVON 预训练 init checkpoint 继续训练 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_fused_per_layer_adarms.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 旧 `fused_per_layer` adaRMS checkpoint 的只读兼容配置；不用于新训练 |
| `enactive_layerwise__qwen3_vl_action_native_gen_state_vggt_omega_geometry.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | native 当前图像 + VGGT-Omega geometry tokens + gen state；实验性 geometry-only 历史路径 |
| `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_vggt_omega_geometry.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | video_vit 与 VGGT-Omega geometry tokens 相加组合，并带 video_vit modality dropout 的实验路径 |
| `enactive_layerwise__qwen3_vl_action_native_und_state_g1_init.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 使用 G1 init checkpoint 身份的 Qwen3-VL、native visual memory、und state 变体 |
| `enactive_layerwise__qwen3_vl_action_video_vit_und_state_g1_init.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | 使用 G1 init checkpoint 身份的 Qwen3-VL、video_vit、und state 变体 |

### PaliGemma2 系列完整清单

| Model config | MoT Attention | GELU / GLU 声明 | 对应结构与用途 |
|--------------|-----------|----------------|----------------|
| `enactive_layerwise__paligemma2_action_native_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | PaliGemma2、native visual memory、gen state |
| `enactive_layerwise__paligemma2_action_video_vit_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | PaliGemma2、video_vit、gen state |
| `enactive_layerwise__paligemma2_action_native_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | PaliGemma2、与官方 π₀.₅ action expert 同宽度的 generator、native visual memory、und state；不是官方 π₀.₅ |
| `enactive_layerwise__paligemma2_action_video_vit_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | PaliGemma2、与官方 π₀.₅ action expert 同宽度的 generator、video_vit、und state；不是官方 π₀.₅ |

### Gemma3 后端系列完整清单

| Model config | MoT Attention | GELU / GLU 声明 | 对应结构与用途 |
|--------------|-----------|----------------|----------------|
| `enactive_layerwise__gemma3_action_native_gen_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Gemma3 understander backend、原生视觉、gen state 入口 |
| `enactive_layerwise__gemma3_action_native_und_state_mot_attention_qk_softmax_fp32.yaml` | `qk_softmax_fp32 / torch_eager` | `flax_tanh / torch_eager`、`activation_product / torch_eager` | Gemma3 原生视觉、und state、checkpoint 保存的 action-expert 宽度，用于比较 FP32 QK 和 softmax 的数值。 |
| `enactive_layerwise__gemma3_action_native_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`; `activation_product / torch_eager` | Gemma3 understander backend、原生视觉、checkpoint 固化的 action-expert 宽度、und state；通用配置组合的官方 BF16 mixed 对照 |

文件名中的 `mot_attention_qk_softmax_fp32` 对应 MoT 的数值约定，其 `torch_eager` 后端由 YAML 指定。Prefix 产生逐层 KV，action suffix 通过 self-attention 读取。prefix 的 text/vision kernel 由 `vlm_config.attn_implementation` 的文本配置、`operators.prefix_attention` 和 `operators.vision_attention` 管理。Suffix 由 `operators.mot_attention` 管理，decoder 参数布局由 `adarms_layout` 和 `generator_attention_layout` 管理。

`training_attention_execution=split` 是兼容默认 loss forward 路径（训练和 eval loss）。可选 `joint` 在完整训练序列上联合计算 prefix/suffix attention，统一采用 `operators.mot_attention`，保留同一可见性 mask；prefix 独立 kernel 在该训练路径中不执行。该选择要求全注意力、`adarms_layout=split_per_norm`、关闭 knowledge insulation 和 generator memory。缓存动作推理继续走 split，不因该训练选项重建缓存。`joint` 启用梯度 checkpoint 时只支持 `use_reentrant=False`；显式 `True` 会报错。

PaliGemma v1 的 split 训练在末层 prefix hidden 无下游消费者时，只计算带梯度的 K/V 和 K 的 RoPE。该路径继续调用 decoder layer，保留 FSDP hook、梯度 checkpoint 和配置选定的 RoPE 数值约定。

CUDA Graph 捕获时，PaliGemma v1 从视觉特征形状确定图像 token 索引的长度，并在 GPU 上校验占位符数量。同形状的新批次可在回放时改变占位符的位置，梯度仍写回当前批次的图像特征和文本嵌入。

`joint` 根据 rotary adapter 声明的旋转规则和 Q/K 布局能力，自动在兼容时拼接后旋转；两流投影、参数和模块边界保持独立，不改变所选 RoPE 算术或精度。支持 `fp32_rotation / torch_compile`；该后端仅在实际 Q/K 为 BF16 且关闭梯度 checkpoint 时合并，包含 FP32 权重配 BF16 autocast。FP32 的 compiled、`compiled_static`、不兼容布局和其他未支持组合保持所选算子的逐流旋转。旧配置或 checkpoint 的 `joint_rotary` 值兼容读取为 `joint`，重新保存只写 `joint`，无需第三种执行选项。

Checkpoint 加载要求 `operators` 显式保存数值约定和后端。历史 checkpoint 先用[离线迁移工具](../../configuration/index.md#gelu-glu-operators)转换。新建 action-flow 模型的 MoT 默认组合为 `scaled_dot_product / torch_sdpa`。

如果目标是对齐官方 DM05 的标准 PyTorch 推理算子组合，应选择上面的 `enactive_layerwise__gemma3_action_native_und_state.yaml`，并让导入器/初始化 checkpoint 保留 `text_config=eager`、`operators.mot_attention` 为 `scaled_dot_product / torch_sdpa`、`adarms_layout=split_per_norm`，并使用默认 GELU 和 GLU。训练 runtime 还必须使用 `runtime.compute_precision=bf16` 与 `runtime.parameter_precision=bf16`；推理选择 `inference.compute_precision=bf16`，参数 dtype 由 checkpoint 固化。OpenDM 的 prompt、图像顺序、action/chunk 形状和 normalization stats 仍需与同一官方 checkpoint 配套，配置本身不伪造 source-server parity。注意 OpenDM 的 model dataclass 默认把 LLM attention 写成 `flex_attention`，但其标准非 fast inference launcher 会把 LLM role 覆盖为 `eager`；本 preset 对齐的是后者。若要复现 fast backend，还需要 OpenDM 所要求的 FlexAttention/Triton/TensorRT 运行时，不能仅靠这份 Model YAML 宣称等价。

### OpenPI/PaliGemma v1 π₀.₅ 配置清单 {#openpi-pi05-configs}

五份 Model YAML 位于 `scripts/configs/models/`，共享 PaliGemma v1 understander、und state、32 维动作容量和 1024/4096 action generator。前四份使用原生视觉，VideoViT 在视觉塔内融合多帧历史。

动作 Horizon（H）由 Data 的 `action_horizon` 指定。若 checkpoint 保存了 `traj_min` 或 `traj_max`，每个已保存张量的首维都须等于 H，训练初始化时会逐项校验。

| CLI 主别名与常见用途 | Model YAML | MoT attention | GELU / GLU 实现 | 直接加载 H50 base |
|---|---|---|---|---|
| `pi05`，原生视觉单帧高吞吐训练 | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml` | `scaled_dot_product / torch_sdpa` | `tanh / torch_gelu`、`activation_product / triton_fused` | 结构兼容 |
| 旧版原生视觉 tanh-GELU 配置，语言前缀沿用 `provider_default / inherit` | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh.yaml` | `scaled_dot_product / torch_sdpa` | `tanh / torch_gelu`、`activation_product / triton_fused` | 结构兼容 |
| `pi05-openpi`，OpenPI LIBERO 20 步 CI 的 `sdpa` 参考 | `enactive_layerwise__paligemma_action_native_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / torch_eager`、`activation_product / torch_eager` | 通过 |
| `pi05-rlinf`，RLinf 数值对照，使用 `joint` 训练 | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | `qk_softmax_fp32 / torch_eager` | `erf / torch_gelu`、`activation_product / torch_compile` | 需先转换为 `packed` 视觉 QKV |
| `pi05-video-vit`，多帧视觉历史，输出 `current_only` | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | `scaled_dot_product / torch_sdpa` | `flax_tanh / triton_lookup_first_order`、`activation_product / triton_fused` | 需 `video_vit` 结构的 init |

- **官方转换 base。** 表中的结构校验取自 2026-11-28 的 `validate_training_init` 记录。所用 `pi05_base` 含预训练 action expert，采用 `native` 视觉、`separate` 视觉 QKV 和 H50 Data。`pi05` 和 `pi05-openpi` 均可用 `train --init` 直接加载这份权重。[八份 YAML 的初始化校验](../../experiments/pi05-manufacet-2026-11-28/index.md#config-map)
- **普通 PaliGemma 初始化。** `ckpt export-init --vlm-path` 核对源 VLM 的 backend、文本与视觉架构，加载 understander 并新建 action expert。复现旧 H50/RTC eager 时，导出和训练都在 `pi05-openpi` 上覆盖 eager MoT 和 `split`。旧 LIBERO eager 调试用同一 MoT 覆盖配 `joint`。导出物按所选 Model 与 Data 校验。[可复制的覆盖参数](../../configuration/index.md#pi05-eager-overrides)
- **OpenPI 20 步 CI。** 唯一启用的 `sdpa` profile 沿用 `tools/ci/fixtures/openpi_pi05_sdpa_lockstep_v1/` 中已有的 LIBERO H10、`split` 训练记录。CPU CI 按原 manifest 核验配置哈希、固定输入、20 步 loss 与梯度轨迹及里程碑张量。eager MoT 的 FP32 QK/softmax、FA2 的 CUDA 前后向及其 dense mask 回退由 attention 算子测试覆盖。[验证范围与命令](../../golden_path.md)

`pi05` 显式选择 SigLIP SDPA，并与 `pi05-video-vit` 一样选择 Triton GLU、RMSNorm、RoPE 和 gated residual。`pi05-rlinf` 使用 `packed_qkv / torch_mha` 视觉实现。其固定输入对照见[RLinf 配套合同](../../training/rlt.md#reusable-pi05-numerical-comparison-configuration)。

**对应的实测。** ManuFacet 的八份配置均有吞吐及 20 步 GPU 训练记录。两份历史 FA2 配置在配对训练首个微步的 18 层 MoT 都因 `dense_attention_mask` 实际执行 SDPA。VideoViT 的记录使用三视角、每路一帧，多帧设置由 `visual_memory.history` 指定。[四份现行配置的实测对照](../../experiments/pi05-manufacet-2026-11-28/index.md#current-configs) · [GPU 训练与算子记录](../../experiments/pi05-manufacet-2026-11-28/alignment.md) · [视觉历史采样](../visual_memory.md#manipulation-history-sampling)

Attention、GELU 与 GLU 是三个独立选择；不能从 `torch_sdpa`、`torch_eager` 或 `flash_attention_2` backend 推断后两者。已有 checkpoint 按[算子迁移说明](../../configuration/index.md#gelu-glu-operators)更新后加载。

### 最小配置与核心字段

最小字段：

```yaml
model:
  model_type: layerwise
  generator_core: action_flow
  action_dim: 32
  state_input_mode: gen
  operators:
    mot_attention: {numerics: scaled_dot_product, backend: torch_sdpa}
  visual_memory: {type: video_vit}
```

| 字段 | 说明 |
|------|------|
| `model_type` | 必须是 `layerwise`，并显式选择 `generator_core: action_flow`；与 checkpoint `config.json` 使用同一架构身份 |
| `understander_backend` | 默认 `auto`，按 HuggingFace config 推断 |
| `action_dim` | padded action 维度；有效动作维度由数据 metadata 决定 |
| `dit_config.generator_cfg.flow_matching_padding_mode` | checkpoint-owned padded action 数值合同；缺失时为 `padded_denoise`，OpenDM 导入产物为 `valid_only`；不由 Model/Runtime YAML 覆盖 |
| `state_input_mode` | `gen` / `und` / `both`，详见 [../state_input.md](../state_input.md) |
| `operators` | MoT、prefix、视觉 attention 和模型算术的数值约定与实现，见[完整算子表](../../configuration/index.md#operator-value-naming) |
| `vision_qkv_layout` | checkpoint-local PaliGemma/SigLIP QKV 投影：默认 `separate` 保留独立线性层调用；`packed` 在一个线性调用内联合投影并汇总输入梯度，参数名/形状及精度轴不变；FSDP 必须以整个 attention 为 owner |
| `flow_matching_loss_reduction` | 默认 `masked_mean` 保留有效损失项求和/有效掩码计数；`dense_mean` 对最终逐元素损失直接取 mean，要求最终有效 mask 全为 1，否则报错；不修改 padding/RTC/样本掩码语义或 dtype |
| `training_attention_execution` | checkpoint-local 训练执行：默认 `split`；`joint` 合并完整训练序列的两流 attention，兼容时自动拼接后旋转；均使用 MoT backend，要求 full attention + split adaRMS + 无 knowledge insulation/generator memory；缓存推理保持 split |
| `visual_memory.type` | `native` / `video_vit`，详见[视觉记忆](../visual_memory.md) |
| `visual_memory.history` | 唯一观测历史组；`num_frames` 是历史时间点数，`views` 从实际输入映射选择历史相机。action-flow 的 sequence-shaped 视觉 host 接收对齐的多相机图像历史，metadata 同样保存 `visual_memory`，不再读取旧 `visual_memory_history` key。时间 attention 仍复用 `video_vit` 通用配置 |
| `inject_rel_pose_generator` | 可显式选择是否向 Action Flow 输入相对位姿，加载时须匹配 checkpoint |
| `geometry_memory` | 可选历史几何记忆参数组，默认关闭，详见 [../geometry_memory.md](../geometry_memory.md) |
| `cognitive_map` | 可选 slot-aware CognitiveMap tokens；默认关闭，`true` 启用默认 v0。v0 从已有 causal understander/video_vit 历史窗口、pose delta 和 Qwen3-VL ViT pooled 历史视觉特征构造固定 K=8 map slots，并替换 prompt 中的 `<cognitive_map>` marker |

显式视觉 attention 写在 `operators.vision_attention`。SigLIP 逐步计算可选 `input_dtype_softmax / torch_eager`，整块融合可选 `packed_qkv / torch_mha`。融合实现要求 `vision_qkv_layout=packed` 和 `operators.vision_attention_scaling` 的 `scalar_multiply / torch_eager`。两种实现的数值约定与快路径条件见[完整算子表](../../configuration/index.md#operator-value-naming)。

新构造的 PaliGemma action-flow 配置会写入组件元数据 `vlm_config.vision_attention_contract_version=1`。这不是算子开关，而是已保存配置的语义版本。加载缺少该版本的旧 checkpoint（即使标为 eager／sdpa）或退役的 `packed_mha` 时会明确报错，避免旧隐式覆盖被悄悄换成另一种计算。保留旧实际算术时，使用现有离线迁移器；输出到新目录，原件保留：

```bash
python -m tools.checkpoint.migrate_artifact_schema SOURCE OUTPUT --model-family layerwise --migrate-vision-attention
```

迁移默认复制权重，输出 checkpoint 自包含；只有明确使用 `--link-large` 才会创建指向源目录的相对链接，这种输出不能作为可移植或 release-ready checkpoint。`--copy-large` 保留为显式的同义写法。

历史离线迁移把旧隐式视觉覆盖写成 `input_dtype_softmax / torch_eager`；旧 packed_mha 配合 scalar_multiply 写成 `packed_qkv / torch_mha`，配合 tensor_divide 则写成 `input_dtype_softmax / torch_eager`。旧实现忽略视觉 attention dropout，迁移将内嵌视觉配置的 `attention_dropout` 明确写为 0；迁移收据列出转换前后的 VLM 配置。已带版本 1 的配置只规范化字段和值，算术保持原样。仍使用外部 `vlm_config.model_path` 的旧配置需先嵌入已核验的 `vl_config`，迁移器不会猜测外部配置。文本后端保持原配置，运行时不再隐式覆盖视觉后端。

对 Gemma3，`flax_tanh / torch_eager` 保留的是其原生 `gelu_pytorch_tanh` 激活语义，不会把 Gemma3 MLP 替换成 PaliGemma 的实现；其余数值边界由参数 dtype、runtime precision 和 attention 配置共同决定。

## 训练、推理与校验

### 初始化与加载

新训练用 `--init` 选择完整策略；从组件初始化时先运行 `enactive ckpt export-init MODEL DATA --runtime RUNTIME --vlm-path PATH --output INIT`。

导出新 init 时，Data Horizon 会传入 exporter 并同时写入 checkpoint 顶层和 generator config。加载已有 init 时，action-flow 先比较 checkpoint 与 Data Horizon；由于 Horizon 不改变其参数 shape，统一的 model-owned retarget 合同会在模型构造前生成匹配配置。训练产物和 online inference 此后只读 checkpoint Horizon。不能安全 retarget 的模型 family 在同样的比较处直接拒绝不匹配。

VLM backend、generator 和 tokenizer/processor 文件会一起写入 checkpoint 目录。训练后评估必须读取 checkpoint-local config / metadata，不应在 eval 脚本里手写结构参数。

外部 eval/server 调用 `model.get_action(...)`，不要直接依赖 action-flow 私有的 `build_understander_condition()` / `generate_policy_action()`。需要 GT goal 探针时可以显式调用这两个内部方法，但那属于评估模式，不是通用推理接口。

### 推理流程

```text
1. 构造 prompt / visual memory / optional geometry memory
2. VLM backend 生成 und embeddings
3. 采样 noisy action x_t
4. 多步 Euler / flow matching denoise:
   a. state + x_t -> gen tokens
   b. und/gen MoT attention
   c. action_out_proj -> velocity field
   d. x_t 更新到下一步
5. denormalize action
6. 输出连续 h16/h32 action
```

在线 Habitat 中，server 原样返回 canonical action chunk，Habitat client 再做 SE(2) 重建和原生离散化；这属于 [../../closed_loop/simulator.md](../../closed_loop/simulator.md) 和 [../../training/habitat_eval.md](../../training/habitat_eval.md) 的职责。

### 新增 Action Flow 变体的检查项

新增或修改 layerwise action-flow 配置时，至少检查：

- Model YAML 只写结构和算子；不写 prompt、batch、lr、数据集路径、服务路由或独立 tokenizer 来源。
- layerwise action-flow 必须复用同一个 prefix KV -> action suffix self-attention 主路径；attention、layout、activation 和 precision 按各自 owner 的配置组合，并在 checkpoint/runtime 中保留会影响 forward 的字段。
- 会影响 forward 的字段必须保存进 checkpoint `config.json`。
- 只影响训练策略的字段放在 train runtime，不写进 model config。
- 新 visual memory 策略放在 `enactive/modeling/components/visual_memory/`。
- 新 geometry memory 策略放在 `enactive/modeling/components/geometry_memory/`。
- 新 VLM backend 放在 `enactive/modeling/components/vlm/`，不要复制整套 layerwise 模型。
- eval 必须从 checkpoint-local config / metadata 恢复 action horizon、norm stats、tokenizer 和 prompt。
- Pi0.5 physical 输入使用 quantile 归一化。共享 `PolicyNormalizer` 从 checkpoint 读取算法声明；此路径明确拒绝 `bounds`、未知算法和 state/action 算法不一致的元数据，避免与训练公式不同。state/action 统计各自的 `normalization_arithmetic` 缺省为 `float32`，另支持 `float64` 和 `float32_input_float64_stats`。混合模式保留 FP32 输入、FP64 统计，以及反归一化中先 FP32 `(x+1)/2` 再提升到 FP64 的次序；它独立于模型权重/激活精度，不改变前两种模式。
- 基础模式不能读取 CoT、future action token 或本步 summary label；`*_gen` 必须在推理时先生成训练中可见的同类 label，不能直接依赖 GT。
- `cot_only` / `cot_only_gen` 等无 action loss 样本必须正确关闭 diffusion loss；其他模式的推理路径要能对应训练子模式。
- summary carry-forward 只能把历史 summary 放进下一步 user prompt。
- 会改变 checkpoint 结构的字段必须单独建 archived 配置，不要把历史别名塞进默认路径。
