# 模型架构

模型文档只写模型内部结构、初始化来源、forward/attention 路径和模型专属配置。公共数据、训练 runtime、Loss、token/context 和 eval 不在这里重复。第一次阅读应先看[架构设计](../index.md)，明确 Base、双流和 High/Low Policy 的层级。

| 架构 / 组件 | 文档 | 重点 |
|------|------|------|
| `layerwise` · `action_flow` | [逐层动作生成](./layerwise_action_flow.md) | VLM understanding stream、generator gen stream、内部维度、adaRMS、参数量及 MoT attention 语义；π₀.₅ 是外部结构与权重来源案例 |
| Representation tokens | [Action-flow representation tokens](./representation_tokens.md) | Optional prefix compression, reconstruction and portable RL actor attachment |
| `layerwise` · `action_flow` · `rlt_head` | [Actor-Critic 头](../components/action_heads.md#rlt-actor-critic) | Stage 1 用 `pi05-rlt` 仅声明并训练 `model.rlt`；Stage 2 用 `pi05-rlt-actor-critic` 复用底座并在离线与在线 episode 按 `model.rlt_head` 构建 Actor 和双 Q |
| `layerwise` · `generator_memory.type: ttt` | [Generator memory](./layerwise_generator_memory.md) | Episode-local fast weights、完整轨迹 TBPTT、教师蒸馏和事务式会话记忆 |
| `layerwise` · `video_action_flow` | [逐层视频与动作生成](./layerwise_video_action_flow.md) | 可替换 VLM understander + packed MoT generator；Cosmos3 是外部结构与权重来源案例 |
| `conditioned` | [显式条件动作生成](./conditioned.md) | cross-attention DiT 与 joint attention DiT、Bridge/Q-Former、条件张量与外部权重导入边界 |
| `generator` | [生成器拥有完整生成链](./generator.md) | DreamZero-DROID 完整导入、Wan2.2 5B 训练配方和实验性 5B-small 复用 `GeneratorModel` |
| `understander` | [理解器自回归动作](./understander.md) | VLM 直接输出动作 Token，经动作分词器解码；π₀-FAST 是这一架构的来源案例 |
| Enactive-Tiny | [Enactive-Tiny](./enactive_tiny.md) | 无外部权重的确定性 CPU smoke family；只验证安装、checkpoint 和公共模型 API，不代表真实模型效果 |
| 几何记忆 | [几何记忆](../geometry_memory.md) | 公共可选历史几何记忆路径，当前支持外部 VGGT-Omega backend + Qwen-compatible geometry tokens |

模型输入接口中的 VLM backend、state 放置、visual memory adapter、geometry memory 和 cognitive map 都是通用能力 / 公共输入契约；配置未写时使用默认值或关闭。完整 scope、兼容矩阵和组合入口见[通用能力与组件](../components/index.md)，具体 state 与 visual memory 见 [../state_input.md](../state_input.md) 和 [../visual_memory.md](../visual_memory.md)。

## 配置与完整外部模型的对应关系 {#external-model-correspondence}

本节是“某个 Model 配置对应哪个完整公开模型”的权威索引。首先核对完整神经网络结构与权重导入，再单独说明输入输出、部署与数值验证边界。只使用相同的 Qwen、PaliGemma、Wan、ViT 或相同宽度的 action expert，不构成完整模型对应。`model_type` 表示 Enactive 内部架构，不能代替外部模型名称；来源名也不参与运行时分派。

下表中的 CLI Model 主别名指向 `cli/presets/models.yaml` 的正式入口，对应的 Model YAML 均位于 `scripts/configs/models/`。**配置声明结构与加载入口；要获得官方模型，必须加载该模型的完整转换权重，并配套原有 tokenizer、图像处理、Prompt、Horizon 和 normalization。** 普通 VLM/Wan 先验加随机初始化动作头只属于初始化资产，即使目录叫 `pi05` 或 `droid`，也不能称为官方预训练策略。完整结构/权重对应、数值逐位一致和闭环性能复现是三种结论；后两者只由注明输入、精度、版本和范围的实际对照报告支持，不能由 YAML 或 CPU CI 通过推断。

下表列出完整神经网络结构与官方权重的导入对应，不等于整套机器人系统或官方训练流程已完全复现。

| 外部完整模型 | 当前 Model 配置 / 导入入口 | 对应条件与部署/验证边界 |
|---|---|---|
| **[OpenPI π₀.₅ base](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0_config.py)** | `pi05-openpi`（`enactive_layerwise__paligemma_action_native_und_state.yaml`） | 配 H50 Data 和 base state Prompt。`--init` 加载 `pi05_base` 的完整转换权重，包括预训练 action expert。从普通 PaliGemma 用 `ckpt export-init --vlm-path` 导出时会新建 action expert。旧 H50/RTC eager 训练使用同一 YAML，临时选择 eager MoT 和 `split`。 |
| **[OpenPI π₀.₅-LIBERO](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)** | `pi05-openpi`（`enactive_layerwise__paligemma_action_native_und_state.yaml`） | 配 H10 Data 和 `openpi-pi05-libero` Runtime，Prompt 只写指令。默认 SDPA 按已有 `split` 参考执行。旧 LIBERO eager 调试使用 eager MoT 和 `joint`。`pi05_base` 提供微调起点，`pi05_libero` 的完整转换权重提供官方已微调策略。[验证范围](../../golden_path.md) |
| **[DreamZero-DROID（14B）](https://huggingface.co/GEAR-Dreams/DreamZero-DROID)** | `dreamzero-droid`（`enactive_generator__wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14_droid.yaml`）、`tools/dreamzero/convert_checkpoint.py` | 对应完整 DreamZero-DROID 导入，包含训练后的动作/状态分支。仅从 Wan 视频先验导出的 init 会随机初始化这些分支。对照工具验证范围为相同 normalized input 到 action，是否通过以实际报告为准，见 [Generator](generator.md)。 |
| **[OpenPI π₀-FAST / π₀-FAST-DROID](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0_fast.py)** | `pi0-fast`（`enactive_understander__paligemma_native_und_state.yaml`）、`enactive openpi convert-fast` | 普通 PaliGemma 初始化也使用这份 YAML。官方导入加载完整 Orbax 转换权重，保留动作 Token 词表和后缀。base 默认 D32/H32。DROID 需使用 DROID 转换权重、对应的 action/state 宽度和 H10 Data，视角、预处理和归一化从该 checkpoint 恢复。复用 `autoregressive-action-fast` 时显式选择 FAST Prompt。Enactive 训练保留完整动作后缀。完整 JAX/HF BF16 逐位对照和真机闭环仍待验证。[FAST 导入](understander.md#official-fast-import) |
| **[Ψ₀ / Psi0 VLA](https://github.com/physical-superintelligence-lab/Psi0/blob/main/README.md)** | `psi0-vla`（`enactive_conditioned__qwen3_vl_joint_attention_dit.yaml`）、`enactive psi0 convert` | 导入完整官方 VLM 与 action header（System 2/1）网络。System 0 RL locomotion controller 属于模型外执行层，未包含在该导入中。通过 `--run-dir` 还可恢复任务 H/D、视角、预处理和 normalization；基础 header 不等于完整 task policy。详见 [Psi0 导入](conditioned.md#psi0-import-lockstep)。 |
| **[DM0.5](https://huggingface.co/Dexmal/DM05/blob/main/config.json)** | `dm05`（`enactive_layerwise__gemma3_action_native_und_state.yaml`）、`tools/opendm/convert_dm05_to_pi.py` | Gemma3 标准配置使用 `und` state、eager 文本注意力和 SDPA 动作注意力。完整神经网络结构/权重可导入，但当前导出 initialization；来源 Prompt、robot/control-mode、视角和 normalization 尚须对齐。text-only tiny FP32 lockstep 不证明完整官方服务等价。`gemma3_action_native_gen_state` 改了 state 路由，也不属于该对应项。详见 [Gemma3 / OpenDM](layerwise_action_flow.md)。 |

以下两项分别对应原生视频子路径和上游训练配方。

| 外部来源 | 当前配置 / 入口 | 已接入范围与缺口 |
|---|---|---|
| **[Cosmos3-Nano 的视频/动作生成路径](https://huggingface.co/nvidia/Cosmos3-Nano)** | `cosmos3-nano-video`（`enactive_layerwise__native_video_action_nano.yaml`） | 原生 snapshot 导入关闭 sound generation 和 understander ViT，只加载此路径需要的 MoT/tokenizer/VAE。固定 revision 的 Golden Path 已验证生成视频的帧指纹。该导入只覆盖全模态 Cosmos3-Nano 的子路径，**Cosmos3-Nano-Policy-DROID** 的 vision/state preprocessing 尚未接入。详见 [公开模型状态](../../golden_path.md)。 |
| **[DreamZero 上游 Wan2.2 5B 训练配方](https://github.com/dreamzero0/dreamzero/blob/main/docs/WAN22_BACKBONE.md)** | `dreamzero-5b-train`（`enactive_generator__wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14_droid.yaml`） | 对齐上游配方的完整结构。从 Wan 视频先验初始化时，动作/状态分支仍需训练。配套的官方已训练 DROID 5B 策略权重仍待核实。 |

π₀.₅ 的四份 Model YAML 中，三份使用原生视觉。`pi05` 用 PyTorch tanh-GELU 和 SDPA 做常规高吞吐训练，`pi05-openpi` 提供 LIBERO H10 的 20 步 CI 参考，`pi05-rlinf` 采用 packed 视觉 QKV 做 RLinf 数值对照。`pi05-video-vit` 则用 VideoViT 处理多帧视觉历史。`pi05` 和 `pi05-openpi` 都可直接从同一份兼容的 H50 转换 base 开始微调。项目的 Model `default` 指向 Qwen3-VL 导航配方。[四份配置与初始化条件](layerwise_action_flow.md#openpi-pi05-configs) · [旧 eager 配方的两项覆盖](../../configuration/index.md#pi05-eager-overrides)

以下配置属于仓库自有组合、结构改版或诊断模型：

| 配置组 | 正确含义 |
|---|---|
| `enactive_layerwise__qwen3_vl_action_*`、`enactive_layerwise__qwen3_5_0p8_action_*`、`enactive_layerwise__paligemma2_action_*` | 自有 VLM + action-flow 组合；不能称为官方 π₀.₅。 |
| `pi05-video-vit`（`enactive_layerwise__paligemma_action_video_vit_und_state.yaml`） | 在 π₀.₅ 结构上增加 VideoViT，处理多帧视觉历史。 |
| `enactive_layerwise__qwen3*_video_action_*` | 自有 Qwen understander + packed video/action generator，部分增加 latent-action 或 action factorization；不是官方 Cosmos3-Nano 或 Policy-DROID。 |
| `enactive_conditioned__qwen3_vl_cross_attention_dit.yaml` | 自有完整 conditioned policy；GR00T 与 DepthAnything 只部分初始化组件，不对应完整 GR00T-N1.5。 |
| `wan-droid-5b-small`（`enactive_generator__wan2_2_ti2v_5b_umt5_large_clip_vit_l_14_droid.yaml`） | 自有 5B-small 实验，缩小冻结编码器；不是官方发布的完整模型。 |
| `enactive_tiny__smoke.yaml` | CPU 安装诊断，不是具身模型。 |

## 四种运行时架构 {#runtime-architectures}

`model_type` 直接表示架构哲学，正式运行时有四种；`tiny` 是诊断扩展。
π₀.₅、Cosmos3、DreamZero、GR00T 和 Ψ₀ 是外部模型或权重来源。含来源名的 CLI Model 别名用于选择配置，运行时按配置中的 `model_type` 分派。

```mermaid
graph TD
    M[模型家族] --> L[layerwise]
    M --> C[conditioned]
    M --> G[generator]
    M --> U[understander]

    L --> A[action_flow]
    L --> V[video_action_flow]
    C --> X[cross_attention_dit]
    C --> J[joint_attention_dit]
    G --> W[causal_video_action_generator]
    U --> T[VLM 直接预测动作 Token]
```

第二层对应 `model_type`，底层展示各家族的生成核心或动作预测路径。Layerwise 用 `generator_core` 选择核心，
Conditioned 用 `conditioned_action_core` 选择核心；Generator 的叶节点是内部生成组件，Understander 则直接预测动作 Token。
Conditioned 的两个核心分别采用交叉注意力和联合注意力，具体差异见[动作核心对比](conditioned.md#action-core-comparison)。

| `model_type` | 信息传递方式 | 实现组件 |
|---|---|---|
| `layerwise` | Understander 逐层提供 K/V，Generator 读取对应层条件 | `generator_core: action_flow` 或 `video_action_flow`，两个核心都可组合 `generator_memory` |
| `conditioned` | 显式 condition source/projector tensor 输入独立 action core | action core、condition source、condition projector 三轴 assembly |
| `generator` | Generator 自己拥有编码器与完整生成过程 | 既有 Wan / UMT5 / CLIP / VAE 组件 |
| `understander` | VLM 自回归预测离散动作 Token，再解码为连续动作 | VLM backend + runtime action tokenizer；无独立 generator |

`understander` 已注册；当前支持 native / Video-ViT 视觉、und state 与动作 Token CE，具体支持范围见[家族页面](./understander.md)。

`action_flow` 与 `video_action_flow` 实例化同一个 `LayerwiseModel`。`generator_core` 选择已注册的无参数执行组件，具体输入整理、数值计算、loss 和组件初始化归组件所有；公共模型只调用统一 hook，不按来源名称分支，也不包装另一个完整 policy。`understander.*`、`generator.*`、`vae.*` 权重名称保持原样。配置 codec 持有各组件自己的张量参数，并统一保存 `model_type=layerwise`。

| 运行时 / 组件 | Python 目录 | 主类 / 配置类 |
|---|---|---|
| `layerwise` | `enactive/modeling/models/layerwise/` | `LayerwiseModel` / `LayerwiseConfig` |
| `action_flow` | `enactive/modeling/models/layerwise/action_flow/` | `ActionFlowCore` / `ActionFlowConfig` |
| `generator_memory.type: ttt` | `enactive/modeling/components/generator_memory/` | 两种 layerwise 核心共享的 episode-local 记忆、policy state 和轨迹训练合同 |
| `video_action_flow` | `enactive/modeling/models/layerwise/video_action_flow/` | `VideoActionFlowCore` / `VideoActionFlowConfig` |
| `conditioned` | `enactive/modeling/models/conditioned/` | `ConditionedModel` / `ConditionedConfig` |
| `generator` | `enactive/modeling/models/generator/` | `GeneratorModel` / `GeneratorConfig` |
| `understander` | `enactive/modeling/models/understander/` | `UnderstanderModel` / `UnderstanderConfig` |

Python 导入、checkpoint 配置和组件标识使用这些目录与来源中立名称；不保留来源名的旧模型包、主类 alias 或旧前缀字段。`understander.*`、`generator.*`、`vae.*` 等权重键描述组件角色，继续由对应结构拥有。

`action_flow` 提供动作 suffix、adaRMS、动作 flow matching；`video_action_flow` 提供 video/action packed tokens、模态条件和 VAE。能力在构造前由 core 与 generator-memory 完整组合解析：例如 RTC、物理历史、Horizon retarget 和训练输入策略不能从合并后的架构标签推断。训练、评估与 canonical server 继续复用既有入口。

`migrate-model-type` 转换下表列出的 checkpoint 模型身份。其他已退役身份需要按当前 schema 重新导出 checkpoint。

| 旧 `model_type` | 当前 `model_type` | `generator_core` |
|---|---|---|
| `pi` | `layerwise` | 补充 `action_flow` |
| `cosmos3` | `layerwise` | 补充 `video_action_flow` |
| `layer_conditioned` | `layerwise` | 保留已有显式值 |
| `conditioned_action` | `conditioned` | 不使用 |
| `dreamzero`、`generator_owned` | `generator` | 不使用 |

```bash
enactive ckpt migrate-model-type <checkpoint> --dry-run
enactive ckpt migrate-model-type <checkpoint>
```

迁移更新 `config.json` 与已有 `checkpoint_manifest.json` 的身份；旧 `pi` / `cosmos3` 补充对应 `generator_core`。该命令不迁移旧组件字段、类名或权重键。运行时 schema 拒绝旧来源前缀字段和组件身份；若 checkpoint 仍包含这些字段，必须按当前 schema 重新导出完整工件，不能只改模型身份就宣称兼容。旧长名不作为运行时 alias，不能根据路径或文件名猜组件；旧 `layer_conditioned` checkpoint缺少 `generator_core` 时须先明确组件身份。
这四种策略的 Model YAML 前缀分别为 `enactive_layerwise__`、`enactive_conditioned__`、`enactive_generator__`、`enactive_understander__`，正式 CLI 入口对应 `layerwise-*`、`conditioned-*`、`generator-*`、`understander-*`。CLI 的 Model 别名解析到对应的正式入口。逐层配置的文件名在理解器后标出 `action` 或 `video_action`，分别表示动作或视频＋动作生成；生成器差异以 `generator_core` 为准。RLT 第二阶段选择同一 Model 的 `rlt_head`，不改变模型身份。

## 公共 stream API

`EnactiveBase` 以 understander/generator 两个 stream 角色为稳定边界；架构可以省略未使用的 stream。`understander` 架构不创建独立 `generator`：

| 顶层属性 | 职责 |
|---|---|
| `model.understander` | 理解流：VLM/文本/视觉/历史 context、action tokenizer、visual memory、geometry memory |
| `model.generator` | 生成流：连续动作、离散动作分类、视频/action MoT，以及自带编码器的生成组件 |

模型通过 `training_consumes_generator_images` 声明 shared collator 是否应组装 canonical
`generator_images`。`action_flow` 为 `False`；依赖 generator 视觉历史的组件声明 `True`，并负责在缺失真实输入时明确失败。该字段是模型内部训练合同，不是 YAML 开关。

外部训练、评估、server 和工具不直接判断某个模型的私有结构。需要模型能力时走公共方法：

| 方法 | 用途 |
|---|---|
| `prepare_understander_processor_for_visual_memory(...)` | 对齐 video_vit processor |
| `set_visual_memory_config(...)` / `set_state_input_mode(...)` | 同步理解流视觉记忆和 state 放置 |
| `set_action_tokenizer(...)` / `get_action_tokenizer()` | 把 action tokenizer 挂在 understander stream |
| `requires_understanding_prompt_sync()` | 告诉 eval 是否必须复用同一次 processor 产出的 prompt ids |
| `uses_generator_images()` | 告诉 eval/server 是否需要构造 generator image history |
| `filter_generator_sampling_kwargs(...)` | 过滤当前 generator 接受的采样参数 |
| `set_discrete_action_classifier_config(...)` | 配置公共离散动作辅助头；模型声明支持后才可开启 |
| `get_action(...)` | 所有模型唯一的外部动作推理入口；`layerwise` / `conditioned` 继承公共默认实现，内部流程不同的模型可覆盖同名方法，调用方无需区分 |

`layerwise`、`conditioned` 和 `understander` 的 VLM 都通过 `enactive/modeling/components/vlm/` 的 backend registry 加载。Qwen3-VL / PaliGemma 走 HuggingFace model wrapper；Qwen3.5 因当前项目 Transformers 版本尚无官方类，走同一 registry 下的 Enactive-owned checkpoint-compatible backend。新增 VLM 时优先新增一个薄 backend adapter，并登记 module/class/config marker；新增 visual memory 策略时扩展 `enactive/modeling/components/visual_memory/` 的通用 adapter。`video_action_flow` 的 VLM 初始化同样复用 backend、context 与逐层 decoder adapter，支持五种已实现 VLM 和独立 Generator hidden/FFN 宽度；原生 Cosmos3 外部权重通过 importer 映射到内部组件 namespace。两个逐层生成核心复用 `enactive.modeling.components.vlm.qwen3_5` 的 hybrid text layer 和 Qwen-compatible ViT 服务。历史几何记忆路径属于 `enactive/modeling/components/geometry_memory/`，cognitive map 属于 `enactive/modeling/components/cognitive_map/`，都不应混入 `visual_memory` 或某个模型私有 head。

`cognitive_map` 和 `state_input_mode` 是公共插件 / 输入契约。所有 `EnactiveBase` 模型共享同一组配置字段：没写 `cognitive_map` 就关闭，默认 state 路由由模型配置声明；既有双流模型默认 `gen`，`understander` 固定 `und`。具体 generator 是否有连续 state token、是否把 cognitive-map tokens 插入 prompt marker，是模型内部消费公共插件条件的实现细节，不改变配置面。

离散动作辅助头和推理采样后处理是公共可选能力。模型通过 `EnactiveStreamCapabilities` 声明运行时支持，并由同一份定义生成可枚举 `ComponentSpec`；`action_flow` 和 `video_action_flow` 支持，默认配置均不开启离散头。可用 `enactive model components --kind model` 查看 capability，采样后处理参数仍由 `filter_generator_sampling_kwargs(...)` 过滤，未显式传入时不改变默认推理。

训练式动作前缀条件化由 `supports_action_prefix_conditioning` 声明。layerwise action-flow 和使用`conditioned_action_core=joint_attention_dit` 的 conditioned assembly 提供该能力；`cross_attention_dit` action core 会在训练加载时明确拒绝正数配置。Runtime 设置正数 `rtc_training_max_delay_steps` 时，配置校验会拒绝不支持的 family，并把训练后的最大前缀写入 checkpoint。training-free RTC 由独立的 `supports_action_prefix_guidance` 声明，目前由
layerwise action-flow 提供；handler status 通过 `rtc_strategies` 暴露 `trained_prefix` / `training_free` 的实际交集。这些 capability 允许同一个 `get_action()` 接受可选前缀和策略，不建立第二条模型推理路径。

旧 checkpoint namespace 不在业务模型加载路径里兼容。遇到旧的 `vlm_backend` / `discrete_generator` / 顶层 geometry 参数时，先用离线迁移工具生成新 checkpoint，再训练或评估。

新增模型时，在本目录增加一个独立页面，并同步更新 [../../development/add_model.md](../../development/add_model.md) 中的约定。
