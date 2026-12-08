# Layerwise · Video Action Flow

运行时使用 `model_type=layerwise`、`generator_core=video_action_flow`。模型入口是 `LayerwiseModel`，组件配置类为 `VideoActionFlowConfig`，执行组件为 `VideoActionFlowCore`，实现位于 `enactive/modeling/models/layerwise/video_action_flow/`。本文中的 Cosmos3 描述外部结构、权重与 parity 来源案例。

## 定位与边界

`video_action_flow` 使用可替换的 VLM Understander 和 packed video/action Generator：

- `self.understander` 通过共享 VLM registry、context 和 decoder adapter 构造，保留原生视觉编码、位置编码与逐层计算。
- `self.generator` 负责 video latent / action token 的 flow-matching denoise，保留 packed token 与 3D RoPE。

`understander_backend` 可选 `auto`、`qwen3_vl`、`qwen3_5`、`paligemma`、`paligemma2`、`gemma3`，与 Generator 和配置模板独立。指定 `vlm_path` 时初始化读取实际 VLM 配置与权重；不再把来源套进固定 2B 结构。`understander_vit_enabled` 控制理解流是否消费图像，与 backend 选择独立；关闭时视频仍可由 Generator 的 VAE 编码。没有 `vlm_path` 而显式提供 `source_checkpoint_path` 时，沿用外部 Cosmos3 原生 checkpoint 导入路径。给已有 Enactive 视频动作策略安装生成器记忆时，使用 `source_checkpoint` 与 `generator_memory: {type: ttt}`。公共初始化流程严格保留源权重与 tokenizer/processor，只初始化记忆组件；未指定的结构字段继承源配置，显式冲突的字段报错。

`generator_hidden_size` 与 `generator_intermediate_size` 可以独立设置；留空继承来源 VLM 的 hidden／FFN 宽度。两流通过逐层 K/V 交换条件，不再要求拼接同宽 hidden states。层数和 K/V head 合同仍按实际张量匹配，不根据 backend 名称限定模板。`action_dim`、`latent_action.dim`、`action_factorization.mobility_dim/manipulation_dim` 控制动作空间；VAE latent 通道来自实际 VAE 配置。已有 checkpoint 的结构不能仅通过训练 YAML 改写，改变尺寸需导出到新初始化目录。

新导出保存完整原生 VLM 的 `understander.vlm_model.*` 权重与 `vlm_config`；旧的无 `vlm_config` 原生 Cosmos checkpoint 保留其既有键与计算路径。两者复用同一个 Generator、Trainer 和推理入口。`scratch` Generator 可与所有已实现的 VLM 组合；`generator_init=qwen` 是既有 Qwen 来源权重映射，只在对应 tensor 结构相符时导入，不限制其他后端从随机 Generator 初始化。

video_action_flow 不是 token-routed Mixture-of-Experts。代码中的 `mlp_moe_gen`、`norm_moe_gen` 等名称原样保留自 NVIDIA checkpoint schema，其中 `moe_gen` 表示 MoT generation tower 的参数命名；它们不能在不破坏 checkpoint 映射的情况下随意改名，也不代表存在 router、top-k expert selection 或 routed expert aggregation。

### 代码边界

| 位置 | 责任 |
|------|------|
| `enactive/modeling/models/common/mot_attention.py` | 两个 layerwise core 共享的 MoT Q/K/V 拼接、visibility mask 和 attention backend dispatch |
| `enactive/modeling/models/layerwise/` | 两个 layerwise core 共用的 `LayerwiseModel`、配置 codec 和生成器执行组件注册表 |
| `enactive/modeling/models/layerwise/video_action_flow/model.py` | `VideoActionFlowCore` 执行组件，由 `LayerwiseModel` 调用 |
| `enactive/modeling/models/layerwise/video_action_flow/config.py` | `VideoActionFlowConfig`（含 `native_understander_type` / 可选 `image_pad_token_id`）；内置默认结构供构造使用，实际导出从所选来源配置恢复 |
| `enactive/modeling/models/layerwise/video_action_flow/init_export.py` | 初始化入口：导入 VLM/VAE 或外部 reference 权重；已有 Enactive `source_checkpoint` 交给共享 layerwise 导出流程安装记忆 |
| `enactive/modeling/models/layerwise/video_action_flow/video_generation.py` | 可安装的视频生成/联合 video-action demo 实现；Golden Path 调用它，也可直接通过 `python -m` 运行 |
| `enactive/modeling/models/layerwise/video_action_flow/mot.py` | packed MoT runtime：原生 understander adapter 与 packed video-action generator |
| `enactive/modeling/components/vlm/qwen3_5.py` | Qwen3.5 hybrid decoder layer、source config 转换、兼容 ViT/visual-memory host 和 checkpoint namespace |
| `enactive/modeling/models/layerwise/video_action_flow/mot_layers.py` | packed MoT gen/action primitives：gen projections、3D RoPE、domain-aware action projection |
| `enactive/modeling/models/layerwise/video_action_flow/runtime.py` | packed input condition、flow-matching training loss 和 action denoise specialization；四类 action stream 共用一份 descriptor contract |
| `enactive/modeling/models/layerwise/video_action_flow/sequence_packer.py` | 单样本 text/video/action packed sequence 和 3D mRoPE index 构造 |

模型不注册 monolithic transformer 参数。archived checkpoint 的 flat / `transformer.*` / `understander.*` / `generator.*` keys 只在加载时 remap 到 `understander.*` 和 `generator.*`。

## 核心结构与数据流

Qwen3.5-0.8B 有 18 个 GatedDeltaNet 线性注意力层和 6 个 gated-Q 全注意力层。understander 保留这套原生顺序；全注意力层直接把预训练 K/V 提供给 generator cross-path，线性注意力层由对应 video-action generator layer 的可训练 `add_k_proj/add_v_proj` 生成 condition K/V。`generator_init=qwen` 会初始化全部 generator FFN 与 6 层兼容的全注意力投影；线性层没有等价 full-attention 权重，其 generator attention 保持 scratch。

这和新 Qwen3.5 layerwise preset 的 und→gen 契约一致：understander 可以是 hybrid，但 generator 每层都是 Full Attention，并在所有层读取 und condition K/V。两个 layerwise core 的 Q/K/V 拼接、GQA、visibility mask 和 attention backend dispatch 统一经过 `enactive/modeling/models/common/mot_attention.py`；`operators.mot_attention` 选择版本化数值约定和后端，BHSD/BSHD tensor layout 不再决定 kernel。`scaled_dot_product / flash_attention_2` 只对 unmasked BF16/FP16 CUDA 路径启用 PyTorch 内置 FA2；任意 dense block mask 使用共享 SDPA fallback。video_action_flow 默认使用 `scaled_dot_product / torch_sdpa`。π₀.₅ 的 action-flow 参考配方也使用 SDPA，对 OpenPI eager 公式的逐元素检查由 `qk_softmax_fp32 / torch_eager` 算子测试覆盖。差异只保留在 generator 内部：action-flow 使用 action-only adaRMS + flow matching，video-action-flow 使用 video/action packed tokens 与 timestep/modality conditioning，Enactive 变体还可显式启用 action factorization。

### 可见性与注意力执行

`model.training_attention_execution` 控制完整序列训练时两条流如何做 attention。默认 `split` 先算理解流，再让视频和动作 token 读取理解流的 K/V。`joint` 把两条流放进同一次 attention，保留各自的可见性规则。`model.operators.mot_attention` 单独选择计算算子。`joint` 支持 eager 和 SDPA，FlashAttention 2、知识隔离和 generator memory 使用 `split`。缓存采样仍按层复用理解流 K/V。

KI 语义与 action_flow 一致：action/video denoise loss 不反传进 Understander，LM/COT loss 保留其梯度。原生 K/V 在流边界 detach；由 Generator 产生的条件 K/V 先 detach Understander hidden 再投影，因此投影参数仍有动作梯度。实现位于 `runtime.py` 和 `mot.py`，不能把 Generator 条件投影后的 cache 再整体 detach。

两个 layerwise core 都按 MoT cross-path visibility 解释 `und_ar_mask`：`0` 是 prompt / image / history 等 generator-visible context，`1` 是 CoT / summary label，`2` 是 future action label；video_action_flow 当前固定使用 `gen_block_threshold=1`，因此 generator 不读取 `>=1` 的 understander token。padding mask 也参与同一规则，padding token 永远不作为 generator 可见 key。两者都走 `enactive.modeling.models.common.mot_attention` 的 attention-mask route；masked 情况不通过过滤 K/V token 实现。

video_action_flow 另有 generator 内部 video/action visibility 开关：`generator_visibility_mode=all_visible` 是默认行为，保持 packed generator tokens 全部互相可见；`condition_block_causal` 会在 `[vision tokens][action tokens]` 内构造按条件与时间块组织的 mask。第一版不引入 state block，也不重排既有 packed 顺序：`condition_vision_frame_indexes` 标记的 vision tokens 被当作全局 condition context，target/noisy vision 和 action 再按 temporal block 限制。target vision/action query 可以看所有 condition vision、过去/当前 target vision block、当前 action block，不能看未来 target/action block。`generator_vision_frames_per_block` 控制 latent target-video frames 分块大小；`generator_action_tokens_per_block` 可选，不填时 action horizon 会线性分桶到 target vision blocks，避免 action_horizon 和 target latent-T 不整除时报错。当前 `enactive_layerwise__qwen3_vl_video_action_omni_2p2.yaml` 打开了这个实验开关，新导出的 init checkpoint 会写入该配置；若复用已有 init checkpoint，训练加载后也会用 YAML runtime 覆盖 `model.config`。

### World-Action 与机制解耦

video_action_flow 的 world-action 变体仍然使用同一 `model_type=layerwise` + `generator_core=video_action_flow`，不新增独立 registry mode。它保留 Qwen3-VL understander 和 packed MoT backbone，把“动作前的世界预测”和“动作解码方式”拆成两个可独立 ablation 的机制：

```text
understander tokens
  -> packed MoT backbone
  -> [视觉 latent tokens][可选 latent-action tokens][单路 action 或 mobility/manipulation action tokens]
```

对应配置拆成根节点 `latent_action` 与 `action_factorization` 两个独立机制块；顶层不再有历史 `world_action` 包裹层，但机制自己的参数仍留在机制内部，例如 mobility/manipulation 维度放在 `action_factorization.mobility_dim` 与 `action_factorization.manipulation_dim`。`generator_visibility_mode=world_action_cascade` 表达 world-first 可见性：视觉 latent 作为世界状态，latent-action 可选地读取视觉并形成中间运动意图，单路 action 或 mobility/manipulation 两路 action 读取视觉与可选 latent-action。generator 内部按机制新增 `latent_action_proj_{in,out}` 或 `mobility_action_proj_{in,out}` / `manipulation_action_proj_{in,out}`，训练 loss 分别记录为 `latent_action_loss`、`mobility_action_loss`、`manipulation_action_loss`，外部推理仍返回兼容的 `action_pred` / `action_pred_full`。

`latent_action.source=visual_transition` 表示模型输入侧使用视觉转移/历史帧产生的中间潜动作槽位；如果 batch 显式提供 `latent_actions`，训练会使用该张量监督潜动作流，否则从 VAE latent 的帧间变化和绝对帧特征抽取目标。Dream Forcing 是 latent-action 内部训练策略，用 `latent_action.dream_forcing: true` 开启，并强绑定 latent-action 与 `world_action_cascade`：Phase A 生成 dreamed video latent 与 dreamed latent-action，Phase B 用二者替换未来 GT 条件训练 action。当前实现使用同一 CFM 采样时刻的 one-step clean estimate 作为 dreamed 条件，关闭该开关时不改变原 video_action_flow / world-action 单阶段训练路径。

压平后的完整配置面：

```yaml
latent_action:
  enabled: true
  dim: 64
  source: visual_transition
  dream_forcing: true
action_factorization:
  enabled: true
  mobility_dim: 16
  manipulation_dim: 32
```

配置、训练覆盖、初始化导出和 checkpoint 只接受上述两个机制映射。旧的 `world_action` 包裹层、根节点 `action_streams`、布尔缩写与 `action_factorization.streams.*.dim` 均报错，不再自动转换。维度直接使用 `mobility_dim` / `manipulation_dim`；`latent_action.source` 只支持 `visual_transition`。只覆盖一个机制时，另一个机制保持 checkpoint 中的配置。

| 配置 | latent-action bridge | action factorization | 用途 |
|------|------|------|------|
| video-action baseline | 关 | 关 | 未来视频 latent + 单路 action stream |
| latent-action only | 开 | 关 | 验证中间意图 token 是否被 action denoise 使用 |
| factorized action only | 关 | 开 | 验证 mobility/manipulation 双 action expert 是否有效 |
| full world-action | 开 | 开 | latent-action bridge + mobility/manipulation 双 action expert 组合结构 |

### 记忆与多模态输入适配

video_action_flow omni 的 understander 支持 Qwen3-VL、Qwen3.5、PaliGemma、PaliGemma2 和 Gemma3。`visual_memory.type=native` 和 `visual_memory.type=video_vit` 都走公共 adapter。Qwen3.5 保留 hybrid text layer 和 partial RoPE。Pali/Gemma 的 Video-ViT 使用 `same_patch` 或 `joint_causal`，不使用 packed host 的 `joint_causal_replace`。`video_vit` 只对 `understander_vit_enabled=true` 的 omni 变体有效。

`generator_memory: {type: ttt}` 使用与 `action_flow` 相同的逐层 TTT 组件、episode state 和轨迹训练入口，详见[生成器记忆](./layerwise_generator_memory.md)。寄存器只读取所有 generator query 都允许的条件，TTT 快权重更新也只使用这些公共可见 token，避免经由记忆绕过 `generator_visibility_mode` 的约束。每个去噪步骤从同一个输入记忆计算候选，最终步骤的候选随成功动作请求提交一次。

Geometry memory 也走公共 `GeometryMemoryEncoder` + `GeometryTokenProjector`。video_action_flow 在单样本 MoT packing 前用 projected geometry embeddings 替换 prompt 中的 geometry marker span；marker token 数必须和 geometry token 数一致，否则训练入口报错，避免 MoT sequence index 静默错位。

## 配置与预设

### 模型预设

这个核心支持在 Model YAML 中设置 `compute_dtype`，用于构造视频生成 checkpoint。训练计算精度由 `runtime.compute_precision` 决定。

`enactive_layerwise__native_video_action_nano.yaml` 从 **Cosmos3-Nano** checkpoint 导入视频/动作子路径。当前 exporter 固定 `sound_gen=False`、`sound_dim=None`，且不启用 ViT 图像理解，因此不能称为完整全模态 Cosmos3-Nano 原版，也不对应 Cosmos3 的机器人策略发布物。Qwen3-VL/Qwen3.5 omni、world-action、factorized-action 配置进一步改变理解器或动作结构，属于 Enactive 变体。统一分类见[外部模型对应关系](index.md#external-model-correspondence)。公开 Golden Path 验证的是固定输入与采样参数的视频生成；它不证明机器人动作或闭环策略效果已与官方对齐。

| `scripts/configs/models/` | 变体 |
|------|------|
| `enactive_layerwise__qwen3_vl_video_action_omni_2p2.yaml` | omni（ViT 开）：Qwen3-VL-2B understander + packed MoT generator，2B+2B |
| `enactive_layerwise__qwen3_vl_video_action_world_action_omni_2p2.yaml` | omni world-action：同一 Qwen3-VL + packed MoT backbone，可独立开启 latent-action bridge 与 mobility/manipulation factorization |
| `enactive_layerwise__qwen3_vl_video_action_factorized_action_omni_2p2.yaml` | omni factorized-action 消融：关闭 latent-action，只开启 mobility/manipulation 每层 FFN action experts |
| `enactive_layerwise__qwen3_5_0p8_video_action_factorized_action_omni.yaml` | Qwen3.5-0.8B hybrid understander + 同 hidden 规格的 packed factorized-action generator |
| `enactive_layerwise__native_video_action_nano.yaml` | Cosmos3-Nano 视频/动作子路径导入（声音分支与 ViT 关）：联合生成视频+动作；视频生成 demo 加载的变体（推理时 `--with_action` 出动作） |

这些 preset 使用仓库相对来源约定 `output/Cosmos3-Nano` 和 `output/Cosmos3-Nano/vae`，不读取个人 Hugging Face cache。也可以在运行时显式覆盖 `model.source_checkpoint_path` / `model.vae_path`；exporter 在来源缺失时直接报错。公开下载和固定 revision 转换走 Golden Path。

### Prompt 配置

video_action_flow 不在 model config 中绑定 prompt。作为 VLA 训练或策略推理时，它和 action-flow/conditioned 一样使用 runtime 选择的导航 prompt。公开 Cosmos3-Nano 视频生成 demo 使用 `scripts/configs/prompts/video_generation.py`，其中只保存参考 pipeline 的 system/user 文本和统一 formatter/layout；它不保存默认任务。`python -m enactive.modeling.models.layerwise.video_action_flow.video_generation --prompt_path ... --prompt ...` 要求调用方显式提供任务，并通过统一 `PromptAdapter` 渲染 chat。`cosmos3-nano-video` Golden profile 在 profile 内固定 canonical 任务和采样参数，以复现 `enactive_demo.mp4`；任务仍不属于 recipe。Qwen tokenizer、EOS 和 `<|vision_start|>` 后缀仍由外部 Cosmos3 demo 对齐所需的 tokenizer 序列化合同负责。共享 GPU 上可使用 `--offload_model_before_vae` 在 denoise 后释放 MoT 主干显存，再执行同一 VAE decode。

## 训练、推理与校验

### 共享训练特性 {#shared-training-features}

video_action_flow 与其他模型架构一样使用具体的 `VLACoTrainer`，模型自己的 `forward()` 负责返回总 `loss`，并同样暴露 `self.understander` 和 `self.generator`。它声明支持公共 `enable_knowledge_insulation`、`UnderstanderVisibility`、action context tokens、LM/COT CE loss、visual memory、geometry memory、离散动作辅助头和推理采样后处理 capability。离散动作辅助头默认不开，只有配置 `discrete_action_classifier.enabled=true` 且 batch 提供 `discrete_action_target` 时才增加辅助 CE loss。训练 YAML 的 `discrete_action_classifier_enabled` 通过共享训练特性入口安装同一分类器，不需要预先在初始化 checkpoint 中创建 head。

`state_input_mode=gen/both` 将最新 normalized state 投影成 generator 条件 token；训练与缓存动作采样使用相同路径。`und` 只通过公共 Prompt 输入状态，不创建数值 state 投影。数值 token 不作为预测目标，也不允许借由它把未来动作/视频目标泄漏给受限可见性分支。投影与输入宽度随 checkpoint 固化，从无数值 state 的初始化切换到 `gen/both` 需要重新导出；原生视频来源 preset 显式使用 `und`。从组件导出初始化时沿用公共数据路径的 64 维填充状态。已有 checkpoint 以自身 `max_state_dim` 为准，低层 `export_init(max_state_dim=...)` 可创建其他宽度的初始化，但数据与 policy-input 的填充宽度必须匹配；`max_state_dim` 不是新增的顶层训练 YAML 参数，不能只修改它而保留不匹配的数据输入。

训练 runtime 通过公共 `ModelTrainingPolicy` 选择 understander/generator 是否训练；`LayerwiseModel.configure_training()` 执行 stream trainability、gradient checkpointing 和视觉编码器冻结，并始终保持 VAE 冻结且处于 eval。LoRA 不是 video_action_flow 当前支持的训练架构，显式请求会在 Trainer 创建前失败。

`context_mix` 是公共 batch 语义。video_action_flow 可以消费 `cot_only`、`cot_fut`、`fut_only`、`none`：hist action token 进入 prompt/understander，future action token 作为文本 CE 监督，`und_ar_mask` 确保 generator 不读取 CoT/summary/future label。video_action_flow 尚未提供“推理时先生成 assistant label，再以该序列运行 action denoise”的端到端路径，因此配置校验会拒绝 `cot_only_gen/cot_fut_gen/fut_only_gen`。video_action_flow 的原生 action 仍是 generator modality；文本 future action token 是辅助 LM/COT 监督，不替代 action denoise loss。

推理入口统一走继承的 `EnactiveBase.get_action(...)`。`LayerwiseModel` 通过注册的执行组件调用 `build_understander_condition()` / `generate_policy_action()`，分别转发给对应 core 的 `runtime.py` 中的 MoT specialization。前者构造可复用的 understander condition，后者使用该 condition 运行 action denoise。不存在额外的 dict action dispatch 路径；video/action demo 直接复用该 core 拥有的联合生成器。

video_action_flow 复用公共 action sampling postprocess，接受 `num_samples`、`smooth_sigma`、`chunk_ensemble`、`act_lambda`。这些参数默认分别是 `1/0/1/0.1`，因此默认推理与单次 MoT denoise 等价；显式打开时才会做多次采样平均、chunk ensemble 或 temporal smoothing。

### Checkpoint 布局与迁移校验 {#checkpoint-layout}

新 checkpoint 的 state dict 应保存为：

```text
understander.*
generator.*
vae.*
```

VAE 是运行时必需组件，必须作为顶层 `vae.*` 权重保存在 `model.safetensors` / shard 中；`config.json` 只保存 `vae_config`，不能依赖外部 `vae_pretrained_path`、HF cache 或 symlink。

兼容加载只用于转换工具内部：

```text
transformer.*
<flat Cosmos3 HF transformer keys>
```

这些 archived source keys 只在 `from_pretrained()` 时转换，不作为新模型结构继续传播。

Checkpoint 配置使用 `operators.mot_attention`。旧选择器须通过[离线迁移](../../configuration/index.md#gelu-glu-operators)更新。可见性模式只接受 `all_visible`、`condition_block_causal` 或 `world_action_cascade`；`full` 属于 `generator_attention_layout`，不是可见性模式别名。
