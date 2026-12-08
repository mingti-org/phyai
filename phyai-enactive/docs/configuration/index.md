# 配置体系

要查某个 YAML 管什么，或按任务选一套文件，见 [YAML 选用与组合](yaml-guide.md)。其中列出主仓全部源 YAML，并给出训练、评测、部署和采集实例。

Enactive 是配置驱动的项目：Python 代码定义稳定 contract、registry 和执行主链，配置文件选择本次运行使用的模型结构、数据、训练策略、分布式拓扑、推理精度和可选高层策略。一个可复现实验不是“运行某个专用脚本”，而是一组有明确 scope 的配置加统一 CLI 命令。

推理 runtime 可以在固定输入形状的服务进程中选择 `inference.compile_mode: none|default|reduce-overhead`。默认 `none` 保持 eager 执行；其他模式只在模型加载后对模型 family 自己声明的纯 tensor 推理 block 做`torch.compile`，不改变 checkpoint 配置、权重或训练路径。编译模式是一次部署的运行覆盖，不写入模型身份；不支持该 block 或 RTC-trained checkpoint 会在配置编译时显式报错；动态 action prefix 请求与不支持的输入会在实际调用时报错。编译采用 `dynamic=False`，首次遇到新的 batch 或 prefix KV 序列长度可能触发编译；固定配置不代表所有请求形状已编译，`healthz` 也不触发模型预热。当前没有 server 形状预编译参数，部署前应通过真实请求覆盖目标 batch/序列长度和推理步数，分别记录首次编译、热态延迟及输出数值差异。

如果只想先跑通一次流程，看[快速开始](../quickstart.md)；如果要理解为什么命令要选择这些文件，从本页开始。

## 架构身份与生成器组件

每份公开 Model YAML 都描述完整策略，必须声明 `model.model_type`，只训练子图也不例外。`component_type` 标识组件，不能代替模型身份。正式架构有 `layerwise`、`conditioned`、`generator` 和 `understander`，另有用于 CPU 自检的 `tiny`。`layerwise` 通过 `generator_core` 选择 action-flow 或 video-action-flow，分别显式声明 `generator_core: action_flow` 或 `generator_core: video_action_flow`。action-flow 的可选记忆使用 `generator_memory` mapping，其中 `type` 为 `none` 或 `ttt`，由同一个组件配置控制训练初始化和 checkpoint；能力检查读取 core 与 memory 的完整组合。`generator_core` 是执行组件选择，不能替代其他 scope 的字段；只有 `layerwise` 接受它。完整的组件能力由架构与具体 core 联合解析。

Model YAML 前缀使用 `enactive_layerwise__`、`enactive_conditioned__`、`enactive_generator__`、`enactive_understander__`，正式 CLI 入口分别使用 `layerwise-*`、`conditioned-*`、`generator-*`、`understander-*`。数值对照可以通过别名选择同一个正式入口。
Python 主类、目录、checkpoint 配置和组件标识同步使用架构或通用结构名；运行时不保留旧来源前缀字段。

`architecture_family`、`model_family`、`variant` 不是新的配置轴。`enactive ckpt migrate-model-type` 可转换[支持的旧模型身份](../architecture/models/index.md)，该命令不迁移旧组件字段或权重键。运行时 schema 拒绝旧来源前缀字段与组件标识。含这类字段或不受支持的旧模型身份的工件必须按当前 schema 重新导出。
RLT 的 Stage 1 与 Stage 2 都使用完整 `layerwise/action_flow` Model：Stage 1 的 `pi05-rlt`（或 eager 版 `pi05-rlt-eager`）只声明底座和 `model.rlt` 表征分支；Stage 2 的 `pi05-rlt-actor-critic`（或 `pi05-rlt-actor-critic-eager`）复用同一底座和表征，并增加[同级 `model.rlt_head`](yaml-models.md#rlt-head) 声明离线拟合与在线 episode 共用的 Actor-Critic。组件类型不是新的 `model_type` 或独立组件预设。若 Conditioned 模型需要已有 Generator、GR00T 或 DepthAnything 权重，仍用 `enactive ckpt export-init` 将组件装配成完整 checkpoint，再用 `enactive train --init` 开始训练。详细合同见[四种运行时架构](../architecture/models/index.md#runtime-architectures)。某个文件是否对应官方 π₀.₅、DreamZero-DROID 或其他完整模型，统一查[外部模型对应表](../architecture/models/index.md#external-model-correspondence)。VLM 名字、action expert 宽度、文件 recipe 和输出目录名都不能单独证明官方权重身份。

`understander_backend` 与模板独立：五种已实现 VLM 均可用于两种 layerwise core、conditioned 和 understander。逐层架构通过 `generator_hidden_size/intermediate_size` 设置 Generator 尺寸；显式条件架构通过`dit_config`、`bridge_config`、`num_latent_tokens` 配置独立动作网络及条件投影，并支持无 Generator 权重的初始化。关联维度由各自构造 owner 推导／校验；已有 checkpoint 的显式结构冲突会报错，改变结构应使用新的初始化目录。

## 两种核心组合

### 训练组合

![训练配置由 Model、Data、Runtime 与 Accelerate 组成，经 Validate 和 Trainer 形成自包含 Checkpoint；在线输入由 Checkpoint、Inference、High Policy 与 Client Arguments 组成，进入 Policy Server 与 Client。](../assets/images/architecture/configuration-composition.png)

*训练与在线运行使用不同 scope 的配置，但都沿统一 CLI 和 checkpoint 合同组合，不复制模型或服务实现。*

最常用入口：

```bash
enactive config inspect --model default --data default --runtime default
enactive config validate --model default --data default --runtime default
enactive train default default --runtime default --init "$INIT_CHECKPOINT" --dry-run --print-cmd
```

`enactive train` 按配置内容分发。普通 Runtime 仍与位置参数 Model、Data 组合进入 SFT；`runtime.recipe: offline_actor_critic` 选择离线拟合，必须用 `--model` 指定带 `model.rlt_head` 的完整 Stage 2 Model（例如 `pi05-rlt-actor-critic`），以训练其中的 `rlt_head`。两者均用 `--runtime` 传预设名或 YAML 路径。在线作业用 `--config JOB`，由 `algorithm.name` 选算法；旧 Actor 模仿作业给出 `features`、`output_dir` 和 `validation_episodes`。`--config YAML` 也接受 Runtime 文件。省略配置时只有普通 SFT 沿用已有默认值，仍需选择 `--init` 或 `--resume`。[各入口的必需输入](../cli.md)

`--config` 的 YAML 路径按与 Model、Runtime 配置相同的规则解析，使用绝对路径或相对于 `--repo` 的路径，默认基准为项目根目录。读入在线作业后，其顶层 `runtime:` 引用以该作业文件所在目录为基准。

### 在线组合

在线组合对应上图下半部分：checkpoint 提供模型真相，inference 与 High Policy YAML 只选择在线运行能力，
client arguments 描述环境侧输入、执行窗口和 `auto/sync/rtc` action-chunk 策略。

示例：

```bash
enactive online server output/<run>/checkpoint-XXXX \
  --compute-precision bf16

enactive online server output/<run>/checkpoint-XXXX \
  --compute-precision bf16 \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml
```

`runtime.compute_precision` 决定训练计算精度。训练参数、优化器状态和梯度归约的精度也分别由 Training Runtime 指定。常规部署无需单独的 YAML。需要跨机器复用设置时，用 `--inference-runtime <path>` 读取自定义文件。`inference` 只接受 `compute_precision` 和 `compile_mode`。例如，用 FP32 权重和 FP32 计算训练的模型，可以在支持 BF16 的服务 GPU 上以 BF16 计算，参数仍以 checkpoint 中的 dtype 加载。

下面的文件选择 BF16 计算和默认编译模式。在 `online server` 命令上加 `--compile-mode none` 会单独关闭编译，仍使用文件指定的 BF16。导航服务省略文件和覆盖参数时，沿用设备的默认精度。`--compile-mode` 和 `--compute-precision` 可以独立使用，提供 YAML 时各自覆盖对应字段。

```yaml
inference:
  compute_precision: bf16
  compile_mode: default
```

物理开环评估也可以通过 `--inference-runtime` 复现部署设置。显式选择的 `compile_mode` 会传给模型，省略时使用 `none`（eager）。

部署时由 `online server` 的位置参数选择 checkpoint。模型结构、算子的数值语义和 backend、Horizon、Prompt 与 action sidecar 都从 checkpoint 恢复。机器人和 simulator 由 client 选择。

## 配置目录

### 核心训练配置

| 目录 | 选择什么 | 典型字段 | 不应该包含 |
|---|---|---|---|
| `scripts/configs/models/` | 完整策略的架构、组件与算子 | `model_type`、`understander_architecture`、`visual_memory_type`、`state_input_mode`；RLT 的 `rlt` 与 `rlt_head` | `action_horizon`、状态提示宽度、数据路径、batch、lr、Prompt、服务路由、独立 tokenizer 来源 |
| `scripts/configs/data/` | raw 来源与物理/canonical action 语义 | `datasets[].adapter`、`path`、`action_horizon` 和语义化 source options | profile/storage/execution、loss、模型 attention、optimizer、dtype、EMA |
| `scripts/configs/runtime/` | `runtime:` / `training:` 保存训练策略；SFT 可用 `artifact:` 声明产物服务元数据 | SFT 的 `prompt_path`、`context_mix`、`rtc_training_max_delay_steps`、精度、batch、lr、loss、`artifact.online_policy_contract`；离线 Actor-Critic 的 `recipe`、`objectives` 和特征提取设置 | `action_horizon`、模型或训练头结构、数据路径、初始化源 |
| `scripts/configs/runtime/accelerate/` | 进程和参数分片拓扑 | DDP/DeepSpeed/FSDP、GPU/节点数、sharding、非模型 FSDP 行为 | batch、GA、clip、precision、模型数学、模型层 wrap、数据语义、业务 Prompt |

离线拟合前用 `enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic` 校验完整 Stage 2 Model 的头声明与配方，不传 SFT Data 或 Accelerate。`enactive config validate --runtime rlt-offline-actor-critic` 可单独静态校验 Runtime。两种检查都不读取 checkpoint 或缓存；拟合还要核对所选 Model 的冻结部分与 Stage 1 特征 checkpoint 是否匹配。示范 Data 是 `train prepare` 的输入。

普通 SFT 的四类配置在进入 Trainer 前由 `enactive.core.config.validation.validate_config_bundle()` 联合校验。例如 Data 独占训练请求的 `action_horizon`，data 不能偷放 optimizer 字段，runtime 不能改 generator attention 结构。`config validate` 和 `train --dry-run` 使用正式训练入口的参数定义检查 Model 和 Runtime YAML，无需初始化 GPU。它们会拒绝未知字段、写错段落的字段，以及同一映射或不同文件中重复声明的字段。辅助绝对轨迹 loss 由`runtime.enable_relative_aux_abs_loss` 控制，进入 `TrainingRuntimeArguments` 后传给模型。单次实验通过 `--set runtime.enable_relative_aux_abs_loss=true` 覆盖。训练加载时，model family hook 将 Data Horizon 与初始化 checkpoint 校验：只有保存张量形状兼容的 checkpoint才能在构造前 retarget config；带轨迹归一化 buffer 的 Pi0.5 LIBERO H10 checkpoint 不能直接配 H50 数据。结构相关模型或 checkpoint 不匹配时直接失败。训练产物再把最终 Horizon 固化进 `config.json`，online 只读
checkpoint，不依赖训练 Data YAML。Model、Runtime 和 Accelerate YAML 都不能重复声明 Horizon。

`runtime.cuda_graph_prefix_length` 是 [CUDA Graph 训练](../training/runtime.md#cuda-graph-training)的可选执行配置，单位为含图像占位符的前缀 token 数。默认 `null`，与 Model YAML 的算子选择独立。

组件组合还经过共享的无权重结构检查：例如错误核心的表征组件、未实现的记忆路径和不兼容的视觉
host/时序模式在加载模型前报错，并给出可用选择。该检查也供 Config Studio 使用；通过结构检查不代表
checkpoint、Data、Prompt 和 Runtime 已经准备好。完整训练合同仍以本节的联合校验与 dry run 为准。

一套完整的 Pi0.5 关节微调组合、逐项检查和 dry-run 示例见 [Pi0.5 微调](../training/pi05_finetuning.md)。

### π₀.₅ 模型与临时算子覆盖 {#pi05-eager-overrides}

| CLI 别名 | Model YAML | 何时选用 |
|---|---|---|
| `pi05` | `enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml` | π₀.₅ 常规单帧原生视觉训练，语言前缀、MoT 和视觉均使用 Torch SDPA。 |
| `pi05-rlt` | `enactive_layerwise__paligemma_action_native_und_state_rlt_gelu_tanh.yaml` | RLT Stage 1 优化版特征 Model：仅声明底座与 `model.rlt`（不含 `rlt_head`），沿用 ManuFacet 测速中 Torch GELU + SDPA 基线的算子选择。 |
| `pi05-rlt-actor-critic` | `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml` | RLT Stage 2 优化版完整 Model：沿用 `pi05-rlt` 的冻结特征与算子并声明 `model.rlt_head`，供离线拟合与在线 episode 共用。 |
| `pi05-rlt-eager` | `enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml` | RLT Stage 1 eager 特征 Model：仅声明底座与 `model.rlt`，使用显式 FP32 QK/softmax 与 eager GELU/GLU。 |
| `pi05-rlt-actor-critic-eager` | `enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_mot_attention_qk_softmax_fp32.yaml` | RLT Stage 2 eager 完整 Model：沿用 `pi05-rlt-eager` 并声明 `tanh` Actor 与无投影双 Q，供 Cobot 等 eager 配方复用。 |
| `pi05-openpi` | `enactive_layerwise__paligemma_action_native_und_state.yaml` | 复现 OpenPI LIBERO H10 的 20 步 CI 参考。默认采用 Flax tanh-GELU、SDPA MoT 和 `split` 训练。 |
| `pi05-rlinf` | `enactive_layerwise__paligemma_action_native_und_state_vision_packed_qkv.yaml` | 对照 RLinf 的数值结果，使用 packed 视觉 QKV 和 `joint` 训练。 |
| `pi05-video-vit` | `enactive_layerwise__paligemma_action_video_vit_und_state.yaml` | 训练需要 VideoViT 编码的多帧视觉历史。 |

`pi05` 和 `pi05-openpi` 都能直接加载兼容的 OpenPI H50 base。[各配置的初始化条件](../architecture/models/layerwise_action_flow.md#openpi-pi05-configs) · [吞吐与硬件评分实测](../experiments/pi05-manufacet-2026-11-28/throughput.md)

复现旧 eager 配方时，在 `pi05-openpi` 上同时指定 MoT 算子和训练执行方式。将下表参数追加到 `enactive train` 命令。从普通 PaliGemma 组件制作同一配方的起点时，在 `enactive ckpt export-init` 上也传入对应的两项 `--set` 和 `--vlm-path`。

| 旧配方 | 本次命令的覆盖参数 |
|---|---|
| H50/RTC eager 严格复现 | `--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' --set model.training_attention_execution=split` |
| LIBERO H10 eager 调试 | `--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' --set model.training_attention_execution=joint` |

原配方的 Horizon 由 Data 提供，trained-prefix RTC 的延迟仍由 `runtime.rtc_training_max_delay_steps` 设置。单独测试 FA2 可临时传入 `--set 'model.operators.mot_attention={numerics: scaled_dot_product, backend: flash_attention_2}'`。算子测试覆盖 eager 数值公式、FA2 前后向和稠密 mask 回退到 SDPA 的路径。

### Pi0.5 数值对照模型预设 {#pi05-numerical-comparison-preset}

RLinf π₀.₅ 数值对照使用 `pi05-rlinf`，正式入口是 `layerwise-paligemma-action-native-und-vision-packed-qkv`。以下命令显示 YAML 路径和模型配置。

```bash
enactive config resolve models pi05-rlinf
enactive config inspect --model pi05-rlinf
```

| 模型能力 | 此预设的显式值 |
|---|---|
| 训练两流 attention / 独立 prefix kernel | `joint`；MoT 和 prefix 都选 `qk_softmax_fp32 / torch_eager` |
| Gemma RMSNorm | `fp32_rms / torch_eager` |
| GELU / GLU | `erf / torch_gelu`、`activation_product / torch_compile` |
| RoPE / gated residual | `fp32_rotation / torch_compile`、`gated_add / torch_compile` |
| SigLIP QKV / attention 缩放 | `packed`、`scalar_multiply / torch_eager` |
| SigLIP attention 实现 | `operators.vision_attention` 为 `packed_qkv / torch_mha` |
| 文本 embedding / uint8 像素缩放 | `scalar_multiply / torch_eager`、`fp32_divide / torch_eager` |
| 训练图像增强 / flow loss reduction | `none` / `dense_mean` |

模型仍是 `layerwise + action_flow + paligemma`，Generator 为 1024/4096、`split_per_norm`，
state 进入 understander，关闭 knowledge insulation。`joint` 需要全注意力、无 generator memory，梯度 checkpoint 只支持 non-reentrant；缓存推理仍走 split。`dense_mean` 只接受全一监督 mask，数据若需要排除 padding，必须显式选择合适的 loss reduction 并重新验证，不可直接套用此对照合同。

训练用 `--init /path/to/imported-policy` 指定完整的兼容 checkpoint。
Generator 尺寸与 adaRMS 布局会与源配置核验；其余结构、可选 RLT 表征、图像 microbatch、推理步数、Horizon 和元数据从 checkpoint 保留，Data 才能提出训练 Horizon 请求。预设没有创建 RLT 表征或设置训练目标，也不选择 parameter/compute/reduction/optimizer/export 精度。

新的 RLT native-batched 训练可用 `model.config` 选择此 Model YAML，同时用 `model.model_path` 指定原位置权重。模型实现选择走共享模型加载 hook，解析后的配置进入 feature 合同及 digest，并随 Stage2 actor 的评测元数据恢复。配置不能改变 checkpoint 的结构或归一化合同。该入口用于明确的新训练组合，冻结特征的新加载初值可单独通过 `model.initialization` 的版本化参数路径配置；它只对所选参数执行一次数值精度往返，保持存储 dtype，并进入 feature/evaluation 合同。普通在线 policy server 仍以 checkpoint-local 配置为准；详见[Stage2 配置](../training/rlt.md)。模型或数值对照选择应写入所属配置，不再为某次对齐增加专用 CLI 参数。

数值对照还要求匹配外部条件：原版有效加载权重可通过转换器显式`--weight-load-semantics rlinf_selective_bf16 --preserve-source-storage` 复现，归一化 sidecar使用 `float32_input_float64_stats`，推理两臂共同禁用 MHA fastpath，并保持相同观测、噪声、相机/动作语义和 denoise 设置。这些不是模型配置字段。完整操作和证据范围见[RLT 数值对照](../training/rlt.md#reusable-pi05-numerical-comparison-configuration)；选择模型预设本身不代表默认分布式训练逐位相等，也不证明任务学习有效。

data YAML 文件本身采用扁平结构，不写顶层 `data:`；`--set data.*` 中的 `data` 只是 CLI scope。完整字段表、adapter 清单、混合与 epoch 规则见 [Data YAML 配置合同](../data/configuration.md)。

视觉历史统一由 Model `visual_memory.history` 拥有：`num_frames` 是时间点数，`sampling` 选择取样，`views` 从输入映射选择历史相机。当前图像的槽位和顺序仍由 prompt、Data 映射和 adapter 描述，不能改写历史时间点数。训练将同一 `visual_memory` 合同保存到 config 与 metadata，部署和 RL 校验并恢复；旧 Data
sampler 和 checkpoint runtime count 只在相应组装边界集中迁移。在线实验使用显式 history override，不把它作为新的持久化 owner，详见[视觉记忆](../architecture/visual_memory.md)。

Pi0.5 LIBERO 的 PaliGemma/OpenPI SentencePiece 文件不属于训练配置。创建 checkpoint 时通过`enactive openpi convert --policy-tokenizer <path>` 显式提供，转换器将其归档为 checkpoint-local
`policy_tokenizer.model`；训练和部署只读取该归档文件，缺失时直接拒绝启动，不回退源码 YAML 或仓库默认路径。它不是动作 tokenizer。动作 tokenizer 描述历史/未来动作怎样离散成上下文 Token，其运行配置和`action_tokenizer_config.json` 生命周期独立。

官方 π₀-FAST 的 SentencePiece 同样由显式 `enactive openpi convert-fast --policy-tokenizer ...`归档。导入配置使用来源中立的 `action_token_layout`，记录 action code 对应的实际 Token ID、完整前后缀及前缀是否为已知条件。`max_token_len` 在 Enactive 中限定非图像前缀文本的长度，`action_token_max_length` 单独限定动作后缀长度。训练保留完整动作后缀。训练时可使用 CLI 别名 `pi0-fast`，通过 `--init` 指向导入的 checkpoint。复用 `autoregressive-action-fast` Runtime 时，显式设置`runtime.prompt_path=scripts/configs/prompts/action_token_state_instruction.py`。普通 VLM 初始化使用自身资产的 Prompt 和 added-token 布局。[官方 FAST 导入](../architecture/models/understander.md#official-fast-import)

运行时与 checkpoint reader 使用同一套规范名称：在线任务只接受 `navigation` / `manipulation`，动作表示只接受 `step_delta` / `chunk_anchor` / `absolute_target`，各任务进一步限制可用表示。旧 `model_owned`、`relative`、`absolute` 等名称会报错，不在加载、open-loop 或 DAgger 中静默转换。
Prompt 必须由 checkpoint 显式声明，或通过现有显式 override 提供；缺失 recipe、退休文件名或损坏的 JSON 不会触发仓库默认 Prompt 回退。checkpoint 内的相对 Prompt 路径优先从其自身目录解析。

`understander_backend` 与序列化的 `vlm_config.backend` 由同一个组件解析器处理，模型构建、配置检查和 FSDP wrap 选择一致；两者声明不同的具体 backend 时会报错。`auto` 可以使用已声明的 nested backend。旧 `model.vlm_backend` 字段不能作为备用入口。

`artifact.online_policy_contract` 只接受 `navigation` 或 `manipulation`，发布时写入`checkpoint_manifest.json`。它决定统一 server 选择哪个任务 handler，不参与 forward，也不写入模型`config.json`；Prompt 文件名和 inference precision 都不能推断或覆盖它。
Server 启动要求 manifest 明确声明此字段，不再从模型 family 或旧 `config.json` 字段猜测任务。

`runtime.rtc_training_max_delay_steps` 也是任务中立的唯一 trained-prefix RTC 训练入口：`0` 保留普通
action-chunk 基线，正整数让声明 `supports_action_prefix_conditioning` 的模型在当前 canonical action target 上训练
uniform 干净动作前缀。用户只在 Runtime 设置一次；训练组装把解析后的最大值写入 generator `config.json`，因为部署必须从
checkpoint 判断 learned prefix 能力是否存在。training-free RTC 不读取这个训练开关，它由模型声明`supports_action_prefix_guidance`，并在 handler status 的 `rtc_strategies` 中和 `trained_prefix` 一起暴露。在线是否重叠执行由 Client/Eval 的 `--action-chunking` 选择，模型如何利用 overlap prefix 由 `--rtc-strategy` 选择；Model/Data/
Inference/Robot YAML 不重复这些部署开关，最终由 client、backend、handler、model、checkpoint capability 共同校验，不按 navigation/manipulation 名称分派。

视觉历史只由 `model.visual_memory.history` 定义。Data preset 不再选择采样器，`--set` 覆盖与旧 checkpoint 离线转换用法见[视觉记忆](../architecture/visual_memory.md#historical-checkpoint-conversion)。

### 输入与在线配置

| 目录 | 作用 | 使用入口 |
|---|---|---|
| `scripts/configs/prompts/` | 声明 system/user 文本、媒体与 context layout；因包含 formatter 函数而使用受约束 Python recipe | 由 runtime `prompt_path`选择，训练后固化进 checkpoint |
| 可选的部署 YAML（路径自定） | 部署时的 `compute_precision` 和 `compile_mode` | `enactive online server --inference-runtime ...` |
| `scripts/configs/high_policy/` | navigation/manipulation High Policy provider、scheduler 和 provider 专属参数 | `enactive online server --high-policy-config ...` |
| `scripts/configs/robots/` | 真机 client 的 ROS/driver bring-up、传感器 topic、控制频率、单位映射与安全限位 | `enactive online client --backend <robot> --env-config ...` |
| `scripts/configs/simulators/` | simulator client 的可复用环境侧传感器合同 | `enactive online evtbench --camera-profile ...` |

Prompt recipe 不是第二套模型配置。它只能实现 `PromptAdapter`合同，不能声明 VLM backend、visual memory、tokenizer 实现或数据采样。High Policy YAML 也不能包含 checkpoint 结构、simulator 参数或 API key。机器人 YAML 只属于 client 侧硬件部署，不进入 checkpoint，也不选择模型 family、训练数据或 policy server。
Simulator YAML 同样只属于环境侧；例如 EVTBench camera profile 固定每步视角、真实安装高度和渲染 HFOV，不修改 checkpoint、Prompt 或 benchmark episode/metric 定义。

### 专项流程配置

| 目录 | 作用 | 特点 |
|---|---|---|
| `scripts/configs/dagger/` | DAgger 轮次计划及版本化 teacher 工件 | 计划只接收 `rounds` 和 `output`，阶段参数由 `collect`、`train` 和 `eval` 各自接收 |
| `scripts/configs/rl/` | 在线 RL 的 cluster、algorithm、reward、model、rollout、env、training、workers 和 data | `enactive train validate JOB` 校验作业，`enactive train plan JOB` 生成计划，`enactive train --config JOB` 启动 |

专项 YAML 是高层编排文件。它可以引用主链配置或 checkpoint，但不能另建模型 loader、policy server 或 simulator 协议。

在线 RL 作业可用顶层 `runtime: ../runtime/<name>.yaml` 引用 Training Runtime，路径相对于作业文件。PPO 和 GRPO 支持共享计算、参数、归约、优化器精度，以及 `training.learning_rate` 与 `training.weight_decay`。RLT 支持为冻结特征模型共享计算和参数精度。与作业重复声明或当前算法不支持的字段会报错。采集、回放和 worker 拓扑仍由在线作业声明。

RLT Stage 1 按普通 SFT 组合 Model、Data、Runtime，可另选 Accelerate 拓扑。例如 `pi05-rlt` 提供表征模块，ARX X5 Data 提供 H50 关节示范，`vla__representation_action.yaml` 为动作和重建各分配权重 1。Stage 2 冻结训练后的特征 checkpoint，有两条路径：

- 离线 `train prepare --runtime RUNTIME` 从匹配 Data 与审核标注生成缓存，不传 Model；`train --model pi05-rlt-actor-critic --runtime RUNTIME` 选择与 Stage 1 底座匹配的完整 Stage 2 Model，只构建并拟合其中的 `rlt_head`。两步的 `--init` 指定同一冻结特征策略，不初始化头。`runtime.objectives.behavior_cloning` 让 Actor 模仿示范，`runtime.objectives.monte_carlo_return` 控制 Q 头的回归监督。特征提取设置直属 `runtime`，优化设置仍在 `training`；物理坐标来自 checkpoint 或 Data 顶层的 [`joint_action_coordinates`](../data/configuration.md#joint-action-coordinates)。两步都不需要机器人、模拟器或在线作业。[离线配方与兼容规则](../training/rlt.md#offline-stage2-actor-critic)
- 在线作业以 `model.model_path` 选冻结 checkpoint、`model.config` 选同一完整 Stage 2 Model、`algorithm.name: rlt_ac` 选算法、`env.backend` 选执行后端；可选通过 `training.component_init_dir` 加载离线拟合的 v2 Actor+Critic 组件（与 `training.actor_init_dir` 互斥）。作业必须匹配后端支持的动作合同、所需标定与能力，不能从示范来源自动选设备。[在线后端对照](../training/rlt.md#rlt-config-ownership)

## 配置命名合同 {#config-naming-contract}

文件名描述可复用合同，不描述某次机器运行。仓库配置统一使用 ASCII 小写 `snake_case`；需要分开
owner/model_type 与独立变体的 scope 使用一个 `__`。CLI preset 使用小写 `kebab-case`。所有 scope 都禁止用户名、机器名、日期、时间戳、`runXX`、`Nepoch`、batch (`bN`) 和 gradient accumulation (`gaN`) 等临时实验标识。这些值属于输出目录、Runtime 字段、Accelerate 拓扑或本次命令，不属于可复用配置身份。

模型命名按对象所属层级使用同一规则：目录表达归属，文件表达该归属下的职责，配置字段表达参数的实际 owner。

| 对象 | 命名规则 | 示例 |
|---|---|---|
| 完整模型配置 | `enactive_<model_type>__<固定顺序的组件与结构>.yaml`；前缀与 YAML 的 `model_type` 一致 | `enactive_layerwise__qwen3_vl_action_native_gen_state.yaml` |
| 模型 Python 包 | `enactive/modeling/models/<model_type>/`，组件进入所属模型的结构子目录 | `enactive/modeling/models/layerwise/video_action_flow/` |
| Python 职责文件 | 目录已表达 owner 时使用 `config.py`、`model.py`、`runtime.py`、`init_export.py`；专用职责使用明确的 `snake_case` | `layerwise/video_action_flow/sequence_packer.py` |
| 配置字段 | 使用实际组件或职责命名；字段前缀不声明整个模型的架构 | `generator_visibility_mode` 属于生成器，模型仍可为 `layerwise` |

同一目录需要区分多个组件时采用 `<component>_<role>.py`，例如 `generator_config.py`；组件已有独立目录时使用`<component>/config.py`。目录布局详见[Python 模型目录规范](../development/directory_layout.md#model-python-naming)。正式 Model 文件名描述模型结构、已登记的变体和需要区分的算子数值选择。CLI 中可用系列名 `pi05` 选择常规训练配方，用 `pi05-rlinf` 等带后缀的别名选择对照框架或视觉变体。Torch、Triton 等实现库由 YAML 的算子 `backend` 指定。

只有真正拥有某个维度的 scope 才能把它写进文件名：Data 必须声明 `hN`，Accelerate 必须声明 `gN`；
Model 和 Runtime 禁止携带 Horizon，Runtime 也禁止携带分布式 GPU 数。`g1` 可以是已经定义的 G1 机器人/
模型身份，但不能用来暗示单卡训练。具体合同如下：

| 目录 / 类型 | 强制命名模式 | 当前示例 | 文件名拥有的语义 |
|---|---|---|---|
| `models/` / 完整 Model | `enactive_<model_type>__<固定组件槽位>.yaml`（见下表） | `enactive_layerwise__qwen3_vl_action_native_gen_state.yaml` | 固定顺序编码已注册组件；禁止自由尾部、Horizon、GPU 数和临时实验标量 |
| `data/` / Data | `<source>__<dataset_or_mix>__hN.yaml` | `openpi__libero__h10.yaml` | source/数据组合和唯一训练 `action_horizon`；文件名 `N` 必须等于 YAML 字段 |
| `runtime/` / Runtime | `<paradigm>__<training_recipe>.yaml` | `vla__pi05_joint_position.yaml`、`rlt__offline_actor_critic.yaml` | 文件名描述训练配方；离线 RLT 用 `offline_actor_critic`，Actor 目标和 Critic 标签写在 YAML 内。禁止 Horizon、GPU 数、batch/GA 和 run 标识 |
| `runtime/accelerate/` / Accelerate | `<backend>_<sharding>_gN[_<variant>][_multinode].yaml` | `fsdp_full_shard_g4_limit_all_gathers.yaml` | distributed backend、进程拓扑和非模型 FSDP 行为变体；禁止训练标量和模型结构 |
| `high_policy/` / High Policy | `<task>__<provider_variant>.yaml` | `navigation__mrr.yaml` | task contract 和 provider 变体；禁止模型或 simulator 配置 |
| `robots/` / Robot | `<backend>__<robot_variant>.yaml` | `agx_cobot__cobot_magic_2.yaml` | client backend 和机器无关硬件合同；禁止 IP、账号和运动授权 |
| `simulators/` / Simulator | `<backend>__<environment_variant>.yaml` | `evtbench__habitat_camera_aligned_current4view.yaml` | simulator 环境侧传感器合同；禁止 checkpoint、训练和服务参数 |
| `prompts/` / Prompt | `<message_recipe>.py` | `openpi_pi05_instruction.py` | message/layout recipe；帧数只有在确实改变模板结构时才可出现 |
| `dagger/` / DAgger | `<owner>_<stage>.yaml` | `enactive_dagger_stage.yaml` | `rounds` 与 `output` 决定轮次计划 |
| `rl/` / RL | `<environment>_<purpose>_<algorithm>_<workers>_<slots>.yaml` | `habitat_validation_ppo_8habitat_1slot.yaml` | 完整 online RL job；environment/algorithm 必须与 YAML 一致，worker/slot topology 属于该 job |

`scripts/configs/` 根目录不得直接放文件，也不得新增未登记的子目录。除 `runtime/accelerate/` 外不允许额外嵌套；Prompt 只接受 `.py`，其余配置只接受 `.yaml`，配置资产不能是 symlink。Python 运行产生的`prompts/__pycache__/` 和 `.pyc` 是 ignored cache，不属于配置资产，也不能提交。

### Model 有限 grammar {#model-config-finite-grammar}

Model 不接受自由 `<structure_and_math>` 或任意 `variant`。所有完整模型配置先以 `enactive_<model_type>__`声明架构，再按下表排列组件槽位。`layerwise` 配置统一使用 `enactive_layerwise__`前缀，理解器之后显式标记生成模态：`action` 对应 `generator_core=action_flow`，`video_action` 对应 `generator_core=video_action_flow`。`video_vit` 描述输入视觉记忆，不代表生成视频；模态标记描述生成器能力，不表示每次推理必须请求所有输出。文件名不参与运行时分派。下表列出各架构的结构文件名。两种 `layerwise` 配置均可在结构名后附加算子数值标记，完整格式为 `<结构名>[_<operator>_<numerics>...].yaml`。

| Family | 结构文件名 | 槽位允许值与顺序 |
|---|---|---|
| `layerwise` · `action_flow` | `enactive_layerwise__<understander>_action_<visual>_<state>[_vision_packed_qkv][_memory_ttt][_<geometry>][_<cognitive>][_<head>][_rlt][_<variant>].yaml` | `understander=qwen3_vl\|qwen3_5[_size]\|paligemma\|paligemma2\|gemma3`，`visual=native\|video_vit`，`state=gen_state\|und_state\|both_state`。登记的变体有 `g1_init`、`ovon_init`、`fused_per_layer_adarms`。 |
| `layerwise` · `video_action_flow` | `enactive_layerwise__<understander_route>_video_action_<generator_variant>[_memory_ttt].yaml` | route 为 `native\|qwen3_vl\|qwen3_5[_size]\|paligemma\|paligemma2\|gemma3`。variant 为 `nano\|omni_2p2\|world_action_omni_2p2\|factorized_action_omni[_2p2]`。启用 TTT 时追加 `memory_ttt`。 |
| `conditioned` | `enactive_conditioned__<understander>_<action_core>.yaml` | `action_core=cross_attention_dit\|joint_attention_dit`，必须与 YAML 的 `conditioned_action_core` 一致。例如 `enactive_conditioned__qwen3_vl_cross_attention_dit.yaml`、`enactive_conditioned__qwen3_vl_joint_attention_dit.yaml`。完整 policy 用 action core、condition source、condition projector 三轴装配；后两轴以 YAML 为准，GR00T 等初始化来源不代替 action-core 槽位。 |
| `generator` | `enactive_generator__<wan>_<text_encoder>_<image_encoder>_<embodiment>.yaml` | 当前只接受仓库声明的三套 WAN2.1/2.2 + UMT5 + CLIP ViT + DROID 组合，不能追加自由实验名 |
| `understander` | `enactive_understander__<understander>_<visual>_und_state.yaml` | `understander=paligemma\|paligemma2\|qwen3_vl\|qwen3_5\|gemma3`，`visual=native\|video_vit`，固定 und state。Runtime 选择动作分词器，并与 checkpoint 校验。 |
| Tiny | `enactive_tiny__smoke.yaml` | 安装 smoke 的唯一精确名称 |

文件名中的组件要与 YAML 一致。有 VLM 的配置核对 `understander_backend`。Action-flow 核对视觉记忆、state 路由和可选组件。`vision_qkv_layout: packed` 必须在 state 后写 `_vision_packed_qkv`，默认的 `separate` 布局省略该标记。Video-action-flow 核对理解器与生成器变体，Conditioned 核对 action core，Generator 核对 WAN、UMT5、CLIP 和 embodiment。

算子后缀可省略。需要区分同结构的配置时，按算子名排序，只写要区分的 `<operator>_<numerics>`。每个标记都须匹配 YAML 中显式选择的非默认数值约定。`gelu_tanh` 对应 `operators.gelu.numerics=tanh`，`mot_attention_qk_softmax_fp32` 对应 `operators.mot_attention.numerics=qk_softmax_fp32`。完整的 `numerics` 和 `backend` 组合见各 Model YAML 的 `model.operators`。[PaliGemma 配置实例](../architecture/models/layerwise_action_flow.md#openpi-pi05-configs)

官方 π₀-FAST 导入与普通 PaliGemma 初始化共用 `enactive_understander__paligemma_native_und_state.yaml`。训练时用 `--init` 指定权重。[官方 FAST 导入](../architecture/models/understander.md#official-fast-import)

Data 中的 `+` 只表示真实 source composition，例如 `vln_ce+ovon`；其他分词继续使用 `_`。名称不参与运行时分派，代码仍以配置内容和 registry 为真相源。同一目录中的每个 YAML 都必须是该 scope 下可独立选择的完整配置，不采用隐藏继承链。重复结构由公共 contract、registry 或明确生成工具复用，不能靠复制后让同名字段漂移。

`XXX-like` 只描述信息传递/计算组织哲学，不是模型专属 contract、checkpoint ABI 或配置 selector。任何需要持久化的差异都必须归入正式 family/capability contract 和正确 scope 的配置；不得因为一个外部来源属于某个 `XXX-like` 就增加同名 recipe、mode 或专用字段。

### 算子配置 {#operator-field-naming}

用 `model.operators.<算子>.numerics` 选择版本化的数值约定，用 `backend` 选择实现。同一对值必须在该算子的注册表中存在。训练精度由 Training Runtime 管理，部署时使用 `inference.compute_precision`。两者都保留 Model 选定的算子数值语义和 backend，算子按其数值约定在指定位置转换张量精度。`vision_qkv_layout` 和 `training_attention_execution` 分别控制投影布局和训练计算路径。
PaliGemma 的视觉 stem 直接接收原有布局的图像张量。更新自定义 Model YAML 时，删除旧的 `vision_input_layout` 字段。加载旧 checkpoint 时会忽略这个字段，新保存的 checkpoint 不再写入它。
Action-flow checkpoint 的 `dit_config.generator_cfg.flow_matching_padding_mode` 决定填充动作维度是否参与去噪。默认 `padded_denoise` 保留对填充维度的去噪，`valid_only` 只对有效维度去噪。该设置随权重发布。

```yaml
model:
  operators:
    mot_attention:
      numerics: qk_softmax_fp32
      backend: torch_eager
    gelu:
      numerics: flax_tanh
      backend: torch_eager
    glu:
      numerics: activation_product
      backend: torch_compile
```

训练配置可以只覆盖需要修改的算子。省略整个条目时沿用初始化 checkpoint。覆盖时写完整的一对值，例如`--set 'model.operators.mot_attention={numerics: scaled_dot_product, backend: torch_sdpa}'`。保存的 checkpoint 包含解析后的选择，并由训练、评测与部署共同读取。正式 CLI 名称和 Model 文件名使用相同的可选算子数值标记。

### 算子支持的数值约定和后端 {#operator-value-naming}

| 算子 | `numerics` | `backend` | 行为 |
|---|---|---|---|
| `mot_attention` / `prefix_attention` | `qk_softmax_fp32` | `torch_eager` | 先在输入 dtype 缩放 Q，再在 FP32 算 QK 和 softmax，概率转回 Q 的 dtype 后乘 V。全遮挡行产生均匀权重。 |
| `mot_attention` / `prefix_attention` | `scaled_dot_product` | `torch_sdpa`、`flash_attention_2` | 缩放点积，保留全遮挡行的均匀权重。PyTorch SDPA 根据张量和硬件选择内部 kernel。FA2 的显式密集 mask 走 SDPA，并记录回退原因。 |
| `prefix_attention` | `postscaled_logits_fp32_softmax` | `torch_eager` | 先算 QK 再缩放，FP32 softmax 后转换回 Q 的 dtype。 |
| `prefix_attention` | `postscaled_logits_fp32_softmax` | `triton_fused` | CUDA 上融合 QK 后缩放和布尔 mask bias，保留缩放后的 dtype 舍入与 FP32 softmax。CPU、无 mask 及不支持的布局使用 `torch_eager`。 |
| `prefix_attention` | `provider_default` | `inherit` | 沿用文本组件的 attention。 |
| `vision_attention` | `input_dtype_softmax` | `torch_eager` | SigLIP 的 softmax 用 Q 的 dtype。 |
| `vision_attention` | `packed_qkv` | `torch_mha` | 运行含 packed QKV 投影的原生 MHA，满足不了快路径条件时走 packed 投影和输入 dtype softmax。 |
| `vision_attention` | `provider_default` | `auto`、`torch_eager`、`torch_sdpa`、`flash_attention_2`、`flash_attention_3`、`torch_flex_attention` | 使用视觉组件支持的原生后端。 |
| `gelu` | `flax_tanh` | `torch_eager` | 按输入激活 dtype 逐步计算 tanh 近似。 |
| `gelu` | `flax_tanh` | `triton_lookup_first_order` | 实验性一阶训练。与 `triton_lookup_vjp` 共用设备自检、能力回退和值表。适用时前向和一阶反传均查表，仅保存输入。请在 CUDA autocast 外用 strided 余切量反传。查表反传会显式拒绝 `create_graph=True`；需要高阶导数时，请在构建模型时选择 `triton_lookup_vjp`。CPU 等回退路径使用完整 eager 求导图。 |
| `gelu` | `flax_tanh` | `triton_lookup_vjp` | 显式实验选项。可微前向执行一次参考表达式，一阶反传使用查表核，`create_graph=True` 沿原求导图反传。推理前向直接查表。仅在 H800、Torch 2.8.0、CUDA 12.8、Triton 3.4.0 上对非空连续 BF16 输入启用，支持关闭 autocast 或 BF16 autocast。每设备和精度模式首次使用时自检。其余设备、未通过自检或不支持的输入布局使用 eager。各 GELU 模块的 `_enactive_gelu_execution` 记录本次请求、实际路径和回退原因。 |
| `gelu` | `tanh`、`erf` | `torch_gelu` | 分别调用 PyTorch 的 tanh 近似和 erf GELU。 |
| `glu` | `activation_product` | `torch_eager`、`torch_compile` | 执行所选激活与 up 分支相乘。 |
| `rms_norm` | `provider_default` / `fp32_rms` | `inherit` / `torch_eager` | 沿用组件 RMSNorm，或用共享 FP32 RMS 算术并恢复输入 dtype。 |
| `rotary_embedding` | `provider_default` / `fp32_rotation` | `inherit` / `torch_compile`、`torch_compile_static` | 沿用提供方实现，或按 FP32 频率和旋转规则计算并恢复输入 dtype。静态后端按 shape 编译。 |
| `gated_residual` | `gated_add` | `torch_eager`、`torch_compile` | 执行 `residual + gate * branch`。 |
| `pixel_normalization` | `tensor_rescale`、`fp32_divide` | `torch_eager` | uint8 转为 `[-1, 1]` 的 FP32。`fp32_divide` 用 FP64 中间除法获得 FP32 舍入的商。 |
| `vision_attention_scaling` | `tensor_divide`、`scalar_multiply` | `torch_eager` | 分别使用激活 dtype 的除数张量和 Python 乘数。 |
| `text_embedding_scaling` | `tensor_multiply`、`scalar_multiply` | `torch_eager` | 分别使用激活 dtype 的张量或 Python 标量缩放。 |

显式独立 prefix 选择走投影后算子注册表。`provider_default / inherit` 在条件允许时可调用原生 HF 文本 forward。两个 Layerwise core 都支持 `model.training_attention_execution`，默认 `split`。`joint` 在训练和评测 loss 中统一用 `mot_attention`，要求兼容的全注意力层、关闭 knowledge insulation 和 generator memory，并选择 `qk_softmax_fp32 / torch_eager` 或 `scaled_dot_product / torch_sdpa`。`action_flow` 还要求 `split_per_norm` adaRMS。缓存推理继续走 split 路径。视频和动作的可见性由 [video_action_flow](../architecture/models/layerwise_video_action_flow.md) 的原有 mask 控制。

`vision_attention` 的 SigLIP 专用选择要求 PaliGemma。`torch_mha` 要求 `vision_qkv_layout: packed` 和`scalar_multiply / torch_eager` 的视觉缩放配置。融合快路径还要求 eval、无梯度、无 mask、关闭 autocast、偶数 heads、同设备同 dtype，以及 PyTorch MHA fastpath 可用。模块记录实际执行路径与失败条件。
Action-flow 的 `vlm_config.attn_implementation` 保留 HF 的文本及提供方默认配置入口，显式视觉覆盖使用 `operators.vision_attention`。

### GELU 与 GLU {#gelu-glu-operators}

PaliGemma 的门控 MLP 在 `gate_proj(x)` 上执行所选 GELU，然后和 `up_proj(x)` 相乘，最后调用 `down_proj`。`glu.backend: torch_compile` 编译激活与乘法，投影保持自己的模块和参数。SigLIP 的非门控 MLP 只使用 GELU 选择。
Gemma3、PaliGemma2 和 Qwen 文本组件沿用各自的原生激活，拒绝当前不支持的非默认覆盖。

旧 YAML 的 `*_implementation` 需要更新为 `operators`。已有 checkpoint 用离线迁移器写入新目录。

```bash
python -m tools.checkpoint.migrate_artifact_schema SOURCE OUTPUT \
  --model-family layerwise --split-operator-selection
```

更早的 checkpoint 可在同一次迁移中使用 `--split-mlp-operators` 或 `--migrate-vision-attention`，先还原已知旧语义，再迁移算子选择。视觉迁移保留旧隐式覆盖的实际算术与 dropout 行为。迁移器拒绝相互冲突的声明和无法确定语义的版本。默认复制权重，`--link-large` 用于明确接受依赖源目录的本地输出。源 checkpoint 所需的 processor/tokenizer 应已自包含。

正确示例：

```text
scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml
scripts/configs/data/joint_position__red_cube_on_green__h50.yaml
scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml
scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml
scripts/configs/high_policy/navigation__mrr.yaml
scripts/configs/robots/agx_cobot__cobot_magic_2.yaml
scripts/configs/prompts/openpi_pi05_instruction.py
scripts/configs/dagger/enactive_dagger_stage.yaml
scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml
```

其中同一次 H50 四卡训练只在 Data 名称出现 `h50`，只在 Accelerate 名称出现 `g4`；Model 和 Runtime保持可与其他 Horizon/拓扑交叉组合。

## Preset 不是配置副本

`cli/presets/*.yaml`只把稳定短名映射到真实配置路径，并提供描述和 GPU 推荐 metadata：

| Preset 文件 | 映射目标 |
|---|---|
| `models.yaml` | `scripts/configs/models/*.yaml` |
| `data.yaml` | `scripts/configs/data/*.yaml` |
| `runtime.yaml` | `scripts/configs/runtime/*.yaml` |
| `accelerate.yaml` | `scripts/configs/runtime/accelerate/*.yaml` |
| `eval.yaml` | 预留的固定评测组合命名空间 |

完整 Model 的正式入口按目标文件的组件顺序命名：去掉 `enactive_`，将 `__`/`_` 转成 `-`，并把`gen-state`/`und-state` 缩写为 `gen`/`und`。例如 `pi05-rlt` 是正式入口 `layerwise-paligemma-action-native-und-rlt-gelu-tanh` 的 CLI 别名，`pi05-rlt-actor-critic` 是正式入口 `layerwise-paligemma-action-native-und-rlt-actor-critic-gelu-tanh` 的 CLI 别名，它们都不是独立组件预设或模型架构身份。额外短名在 `aliases` 中登记。改名时同步更新调用方并删除旧键。
CI 会同时检查 entry 名称、目标文件和 alias target。

Preset 不合并字段，也不拥有运行语义。Model preset 可带 `vram_per_sample_gb`、`base_vram_overhead_gb`和 `accelerate_prefer_backend` 这类 CLI 推荐 metadata；它们不进入 Model YAML、Runtime YAML 或 checkpoint。
entry 和 alias 都使用小写 `kebab-case`，且 entry 必须指向自身类别的真实文件：Model/Runtime entry 不携带 Horizon，Data entry 以匹配文件的 `-hN` 结尾，Accelerate entry 必须包含 `-gN`。每个 alias 都指向同一 preset 文件中的现有 entry。`default`、`layerwise-qwen3-vl-action-native-gen`或 `upload-all-h16`最终都只解析成一个真实文件：

```bash
enactive config list model
enactive config resolve model default
enactive config inspect --model default
```

不需要为每个 YAML 建 preset。只有高频、稳定、需要人类可读短名的组合才登记；一次性实验直接传文件路径。

### 常用 Model 别名 {#model-preset-aliases}

在 `enactive train MODEL DATA` 的 `MODEL` 位置使用下表别名，用 `--init` 或 `--resume` 选择权重。`enactive config resolve model <别名>` 可查看实际的 YAML 路径。

| Model 别名 | 选择的配置 |
|---|---|
| `pi0-fast` | OpenPI π₀-FAST 自回归动作模型，base 和 DROID 共用结构 |
| `dm05` | OpenDM DM0.5 权重导入使用的 Gemma3 原生视觉、理解器状态输入配方 |
| `psi0-vla` | Psi0 的视觉语言模型与动作头（System 2/1） |
| `cosmos3-nano-video` | Cosmos3-Nano 原生视频/动作生成分支，已验证固定输入的视频帧指纹 |
| `dreamzero-droid` | DreamZero-DROID 14B 完整策略权重的导入入口 |
| `dreamzero-5b-train` | DreamZero 上游 Wan2.2 5B 训练配方 |
| `wan-droid-5b-small` | Enactive 的 Wan2.2 5B 实验配方，使用较小的文本和视觉编码器 |
| `qwen3-vl-video-vit` | Qwen3-VL 动作模型，用 VideoViT 编码视觉历史，也是 Model `default` 指向的配置 |
| `qwen3-vl-native` | Qwen3-VL 动作模型，使用原生视觉 |
| `qwen3-vl-cognitive-map` | Qwen3-VL 的 VideoViT 配置加认知地图 |
| `qwen3-vl-native-vggt` | Qwen3-VL 原生视觉加 VGGT-Omega 几何记忆 |
| `qwen3-vl-video-vit-vggt` | Qwen3-VL 的 VideoViT 加 VGGT-Omega 几何记忆 |

[π₀.₅ 模型配方](#pi05-eager-overrides) · [各上游模型的权重与验证范围](../architecture/models/index.md#external-model-correspondence)

## 解析与覆盖顺序

SFT 和 RLT Stage 1 按以下顺序确定配置。

1. `MODEL DATA` 位置参数和 `--runtime` 接受 preset 或配置文件。用 `--config YAML` 选择普通 SFT Runtime 时，仍可传入原有的 `MODEL DATA`。
2. 显式 `--model`、`--data` 优先于对应位置参数，也兼容 `--model-config`、`--data-config`。`--runtime-config` 是 `--runtime` 的兼容拼写。`--runtime` 与 `--config` 二选一。
3. `--set scope.key=value`只在临时副本上覆盖所选 YAML，不修改仓库文件。
4. 显式 `--accelerate`优先；未传时 CLI 按检测到的 GPU 数自动选择 topology。
5. 最终四份配置联合校验后，CLI 才把路径交给统一训练入口。

示例：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-native-gen upload-all-h16 \
  --runtime mix-vlnbpe \
  --set training.learning_rate=2e-5 \
  --set data.action_horizon=16 \
  --dry-run --print-cmd
```

`--set`适合临时标量诊断。需要复用或比较的结构变化应创建命名清楚的新 YAML，不能长期依赖 shell history。

## 配置、环境变量与密钥

| 输入 | 适合保存什么 | 示例 |
|---|---|---|
| 仓库配置 | 可复现、可审计、与机器无关的语义 | model family、dataset mixture、lr、provider 参数 |
| CLI 参数 | 本次运行目标和显式覆盖 | checkpoint、输出目录、端口、GPU、simulator profile、action 执行窗口/chunk 模式 |
| 环境变量 | 机器/部署差异和敏感信息 | CUDA 可见设备、远端 host、API key |

仓库 YAML 不写个人绝对路径、公网密钥或机器 IP。High Policy 的认证从专用环境变量或 Codex auth 读取；Prompt、model 和 data 配置不能暗中读取密钥决定结构。

## Checkpoint 保存什么

源码配置用于创建训练；完整 checkpoint 用于恢复推理。两者关系如下：

| 资产 | 来源 | 推理时作用 |
|---|---|---|
| `config.json` | 训练组装后的 model contract | 恢复模型 family、组件、输入结构，以及部署必须知道的 learned capability（例如 trained RTC 的最大前缀） |
| `checkpoint_manifest.json` | checkpoint 发布事务与服务 ABI | 声明 artifact stage、`online_policy_contract`、已解析的 canonical history 距离和必需 sidecar |
| `vla_metadata.json` | 数据与训练 payload | action stats 和字段 metadata |
| `normalization.json` | post-transform normalization contract | 恢复 state/action 归一化 |
| `action_tokenizer_config.json` | runtime action tokenizer | 恢复 Token 类型、horizon 和 delimiter |
| `policy_tokenizer.model` | PaliGemma/OpenPI 初始化时归档的 SentencePiece tokenizer | 恢复该手工 Pi0.5 输入合同的 Token 编码，不依赖仓库外部路径；Gemma3 使用 checkpoint-local HF processor/tokenizer 资产 |
| processor/tokenizer 资产与 Prompt recipe 身份 | model + runtime 组装结果 | 恢复 processor/tokenizer，并从安装包解析 canonical Prompt recipe |

数据 YAML 不打包进 checkpoint，因为重建 DataLoader 仍需要显式实验输入。policy artifact 必须保存模型、normalization、tokenizer 和 Prompt recipe 身份；action horizon-stat reduction 与 `canonical_history_target_path_length_m` 都由训练实际使用的数据 transform 写入 checkpoint runtime，推理不得从 adapter 名或当前 YAML 重新猜测。navigation 训练 checkpoint 在 canonical alignment 关闭时也必须显式保存 `null`，不能以字段缺失表示关闭。canonical Prompt recipe 随安装包提供并按身份解析，不能靠当前默认值猜测。自定义 recipe 若要跨机器部署，必须进入可安装配置资产或由显式诊断参数提供。

存在 `checkpoint_manifest.json` 的 policy 在加载时复用完整 checkpoint 校验，并直接消费其中的 runtime 声明；旧`vla_metadata_manifest.json`、action tokenizer sidecar 和 model config 不补齐或覆盖 manifest runtime。完全没有 policy/component manifest 的旧 HF policy 保留只读加载兼容；这条路径不能用于发布完成或训练恢复校验。存在 `component_manifest.json` 的工件始终按组件处理，即使同时有 `config.json` 和模型权重，也不能作为完整 policy 加载。

## 仓库级配置

以下文件管理项目本身，不是训练组合的一部分：

| 文件/目录 | 作用 |
|---|---|
| `pyproject.toml` | Python 包、依赖组、console script、ruff/pytest 等工具设置 |
| `uv.lock` | 可复现依赖锁定 |
| `mkdocs.yml` | 文档网站导航、主题和插件 |
| `.github/workflows/` | CI、手动 GPU/Golden Path 和定期任务 |
| `cli/presets/` | 用户短名索引，不拥有底层合同 |

项目源码目录与产物位置见[目录规范](../development/directory_layout.md)，公共 owner 见[代码地图](../development/code_map.md)。

## 新建或修改配置

1. 先确定 scope，不能为了方便把字段塞进正在编辑的 YAML。
2. 复用已有命名规则，文件名描述 family/数据语义/运行策略，不写临时 `runXX`。
3. 只对长期稳定组合增加 CLI preset。
4. 先 inspect/validate，再 dry-run；不要直接启动长训练验证字段是否生效。
5. 新字段必须有唯一 parser/owner、类型校验、checkpoint 恢复策略和对应文档。

```bash
enactive config inspect --model <model> --data <data> --runtime <runtime> --accelerate <accelerate>
enactive config validate --model <model> --data <data> --runtime <runtime> --accelerate <accelerate>
enactive train --init "$INIT_CHECKPOINT" <model> <data> --runtime <runtime> --accelerate <accelerate> --dry-run --print-cmd
```

进一步阅读：[架构设计](../architecture/index.md)、架构下的[模型输入、动作与上下文](../action_context/index.md)、[数据体系](../data/index.md)、[训练与评估](../training/index.md)和[仿真与闭环数据](../closed_loop/index.md)。

训练 Runtime 的 `runtime.image_training_augmentation` 默认 `random`，也可选 `fixed_crop`。回放已增强的输入时设为 `none`，模型只展平相机 batch。旧 Model YAML 应将该字段移到 Runtime YAML。从旧训练 checkpoint 恢复时，在 Runtime 中保留原训练使用的模式。

`model.flow_matching_loss_reduction` 是 action-flow 的 checkpoint-owned 损失归约选项。默认 `masked_mean` 保留逐元素损失求和后除以有效 mask 计数；`dense_mean` 使用直接 `mean()`，仅允许最终有效 mask 全为 1。padding、RTC 前缀或样本掩码产生任何排除位置时，`dense_mean`明确报错，不忽略掩码或改变训练目标。它只选择归约算术，不覆盖 parameter/compute/reduction/
optimizer/export 精度。训练覆盖省略时保留 checkpoint；旧检查点缺字段时为 `masked_mean`。
