# 模型输入、动作与上下文

本节属于“架构设计”，描述统一 VLA sample 离开数据层后，如何变成模型可消费的视觉、文本、state、连续动作目标、离散动作 Token 和跨步上下文。它定义模型家族共享的输入输出边界，不负责读取原始数据，也不定义某个模型内部的 attention 拓扑。

## 在主链中的位置

![原始数据经 dataset adapter 形成统一 canonical sample，再拆分为媒体、指令、state 与 canonical action，经 PromptAdapter 和 Collator 形成模型输入，交给 Understander 与 Generator。](../assets/images/architecture/model-input-contract.png)

*数据层止于统一 VLA sample；Prompt、collator 与模型输入合同在样本边界之后统一组织。*

[数据体系](../data/index.md)拥有主链左侧的原始格式、采样和统一 sample；本节拥有从统一 sample 到模型输入之间的公共语义。模型 family 只负责消费这些输入，并在自己的文档中定义 attention 和生成结构。

## 统一 Sample 边界

trajectory 的 map/sharded execution 最终必须产出同一概念合同；VQA 样本也从同一 facade 进入，但把 action mask 置为 0，只保留图文监督。稳定字段按职责分组：

| 概念字段 | 语义 | 下游消费者 |
|---|---|---|
| `instruction` | 当前任务指令 | PromptAdapter |
| `understander_images` | understander 的历史/当前视觉序列 | PromptAdapter、VLM backend、visual memory |
| `understander_current_view_images` | 可选多相机当前视角，顺序由配置固定 | Prompt layout |
| `generator_images` | generator family 需要的视觉条件；不需要时可缺省 | model-owned batch adapter |
| `action_input.state/action/action_mask` | 连续 state、动作目标和有效维度/时间步 mask | shared collator、generator loss；action-flow `valid_only` 推理 |
| `action_input.past_actions` | 可选历史物理动作；collator 按 checkpoint stats 归一化后编码 | 动作分词器 |
| `world_state_m` | understander/generator 可分别路由的物理 state | 状态输入组件、model runtime |
| `cot/cot_summary/cot_summary_context` | 可选即时文本监督和跨步状态 | Context Mix、PromptAdapter |
| `sample_meta` | 来源与诊断 metadata | 日志、评估；不参与模型数学 |

字段名是公共 sample ABI，不代表所有模型都消费每个字段。是否需要 `generator_images`、state 放在哪条 stream、视觉历史如何融合，由 checkpoint 选中的模型 family 和 `01.2` 组件决定；数据 adapter 不得替模型做这个选择。
layerwise action-flow checkpoint 使用 `flow_matching_padding_mode=valid_only` 时，在线 input runtime 从 checkpoint normalization记录的有效 action width 构造 `action_mask`；open-loop 直接使用 collated mask。generator 缺少该 mask 时立即失败，不会按 backend、数据集或模型来源猜测。

## 媒体、指令与 State

[Prompt 与上下文](prompt.md)通过 `USER_CONTENT_LAYOUT` 排列 instruction、图片/视频、当前多视角、hist Token 和可选组件 Token。最终 `RenderedPrompt` 同时返回 conversation/text 以及从该消息导出的 `images/videos`，processor 不得从另一套旁路重新猜媒体顺序。

视觉输入分为三个不同概念：

| 输入 | 负责什么 | 不等于什么 |
|---|---|---|
| 当前视角 | 当前决策可见的相机集合 | 历史视觉窗口 |
| understander 历史 | VLM 或[视觉记忆](../architecture/visual_memory.md)消费的过去帧 | generator 视频条件 |
| generator images | family generator 的显式视觉输入 | Prompt 中的媒体排列 |

连续 state 仍保持物理张量；它通过[状态输入](../architecture/state_input.md)选择 `gen/und/both` 路由。把 state 渲染为 understander Token 与把同一 state 输入 generator 是两条显式路径，不能由数据集名字或 Prompt 文件名隐式切换。

## 动作表示与监督

动作表示先确定物理量和时间轴，再进入连续监督或离散 Token 路径：

| 层次 | 语义 | Owner |
|---|---|---|
| 原始动作 | simulator 或数据集自己的坐标、关节和时间采样 | simulator / dataset adapter |
| 物理轨迹 | 统一到任务需要的米、弧度或关节物理量 | adapter transform |
| Canonical action | 可选的固定弧长、减速区和 horizon 重采样 | trajectory 公共操作与 adapter transform |
| `step_delta` | 第 `i` 个点相对第 `i-1` 个点 | data config + transform |
| `chunk_anchor` | 整个未来 chunk 相对当前 observation/state | data config + transform |
| `absolute_target` | 相对环境坐标原点或关节零位的真实目标 | data config + transform |
| Normalized action | 按 checkpoint 对应 q01/q99 等合同缩放 | normalization sidecar |
| Padded model action | 补到模型需要的维度；有效维度由 mask 指定 | model runtime adapter |

`trajectory_representation` 决定进入训练合同的参考系，不是画图选项。名称与任务类型解耦：导航 ego waypoint 和关节 current-state delta 都是 `chunk_anchor`。physical action width 由 adapter registry 声明，不能因为模型内部 pad 到 32D 就把数据动作宣称为 32D。

顺序不能交换：norm stats 必须基于最终 post-transform action 计算；离散动作编码也必须使用同一归一化口径。否则连续 generator 与离散 Token 会描述两条不同轨迹。

### 连续监督与离散监督

同一个样本可以同时携带连续监督、离散监督和历史动作上下文：

| 输出 | 用途 | 角色 |
|---|---|---|
| continuous action target | flow matching、diffusion 或 regression generator 的主监督 | 独立保留 |
| future action Token | VLM 的未来轨迹语言或辅助监督 | 不替代连续监督 |
| hist action Token | 当前决策的历史动作输入 | 不属于未来监督 |

[动作分词器](../architecture/components/action_tokenizer.md)只负责连续序列与离散 code 之间的转换。它是 `01.2 通用能力与组件` 下的 runtime 组件，不决定 canonical action、normalization、continuous action target 或 generator horizon。

### 时间轴与 Horizon

| 名称 | 含义 |
|---|---|
| `key_action_horizon` | dataset adapter 从原始轨迹取得的关键动作数量，可在后续插值 |
| `K_hist` | Action Tokenizer 期望的历史动作 step 数 |
| `action_horizon` / `H_fut` | generator 与 future Token 的最终未来 step 数 |

这些值可以相等，但不能因名字相近而互相推断。图像历史长度也不是动作历史长度：client 的图像窗口只决定视觉 observation，online runtime 仍应按 checkpoint 的 `K_hist/H_fut` 对 raw past actions 插值。旧 32-horizon checkpoint 与 H16 checkpoint 必须各自恢复自己的 horizon，评估和 server 不得硬编码 16 或 32。

### 上下文混合模式（Context Mix） {#context-mix}

`context_mix` 决定一个训练样本包含哪些 assistant 文本、future Token 监督，以及这些 label 是否对
generator 可见；它不改变 checkpoint 模型结构：

| 模式 | Assistant / LM 监督 | Generator 可见的 assistant label | 连续动作 loss |
|---|---|---|---|
| `cot_only` | CoT，可选 Summary | 无 | 关闭 |
| `cot_fut` | CoT/Summary + future Token | 无 | 保留 |
| `fut_only` | future Token，可选 Summary | 无 | 保留 |
| `none` | 无文本或仅 Summary | 无 | 保留 |
| `cot_only_gen` | 与 `cot_only` 相同 | CoT/当前 Summary | 关闭 |
| `cot_fut_gen` | 与 `cot_fut` 相同 | CoT/当前 Summary + future Token | 保留 |
| `fut_only_gen` | 与 `fut_only` 相同 | 当前 Summary + future Token | 保留 |

所有模式的输入都包含 recipe 声明的媒体、指令和 hist Token。三个 `*_gen` 模式只改变 generator
visibility，Prompt、LM label、future Token 和 action mask 均复用对应基础模式。训练时可见的是当前样本的
GT assistant label；推理时 layerwise action-flow 先生成同类 label，再把生成结果作为 action generator context。因此 `*_gen` 是显式的 label-conditioning 实验口径，不等于原模式的 train-test leakage-free 基线。

常规 runtime 应选择基础族（`cot_only/cot_fut/fut_only`，可加 `none`）或 generator-visible 族（`cot_only_gen/cot_fut_gen/fut_only_gen`）中的一族，不同时给两族分配正权重。底层允许混合是为了做严格的 visibility ablation；日常训练混合两族会同时改变样本条件分布与 generator 可见性，难以解释结果。`cot` 是公共字段名，不限定为自然语言推理，也不是对数据标注形态的要求。不同 recipe 可以把它解释为
reasoning、waypoint text、semantic subtask 或其他 assistant-side 文本监督；在 Pi0.5 joint-position
recipe 中它承载 semantic task/subtask。

比例配置属于 runtime YAML。[Prompt 与上下文](prompt.md)决定 hist Token、媒体和指令在消息中的排列；公共 collator 声明 batch 中有哪些 Token、label、连续 target 和逐样本 visibility threshold，不直接构造模型 attention matrix。具体模型 family 仍负责消费 visibility contract；当前只有 layerwise action-flow 声明`*_gen` 的端到端能力。

## 模型输出与执行边界

Low Policy 的动作输出沿一条公共链路返回环境：

```text
model.get_action()
  -> model-space action chunk
  -> 按 valid_action_dim / action mask 去除 padding
  -> 使用 checkpoint normalization 反归一化
  -> canonical 或已声明的 physical policy action
  -> 统一 inference handler / HTTP response
  -> client / simulator 转为环境原生动作并执行
```

模型 family 拥有 action sampling 和 family tensor decode；checkpoint sidecar 拥有反归一化语义；inference handler 只组装统一响应；client/simulator 才拥有坐标执行和环境原生 action 映射。任何一层都不能根据数据集品牌、server 参数或当前仓库默认值重猜 `valid_action_dim`、horizon、normalization 或坐标合同。

辅助离散 action head、future action Token 和 Summary 都不是第二套执行协议。它们可以提供监督、诊断或停止证据，但实际闭环动作仍必须回到同一个 canonical policy response。

trained RTC 的连续 action prefix 也沿这条主链：训练 Runtime 选择最大前缀 `D`，checkpoint 记录模型是否学过
prefix conditioning；backend 先把上一预测的未执行后缀提交成唯一的安全动作，Client 再把同一 committed prefix交给 handler，model family runtime 按 checkpoint 的 action representation 和 normalization 编码。物理执行与模型条件不能分别从 raw response 计算。它不是 Prompt/Context Mix 字段，也不要求 Data YAML 增加一份 RTC label。

## 从 Sample 到 Model-Ready Batch

```text
统一 sample
  -> VLACoTrainDataCollator
  -> PromptAdapter.render_sample()
  -> VLM processor + 动作分词器
  -> 公共 batch 字段
  -> model-owned training batch adapter
  -> EnactiveBase.forward()
```

| Batch 内容 | 合同 |
|---|---|
| processor tensors | `input_ids/attention_mask` 与对应 image/video tensors 必须来自同一 RenderedPrompt |
| `action_input` | 保留 `state/action/action_mask/embodiment_id`，可附带 past actions、DAgger 权重或离散辅助标签 |
| assistant labels | 由 Prompt recipe 与 Context Mix 共同产生；LM-only 样本不能伪造连续 action loss |
| `und_ar_mask` | `0` 为 Prompt/媒体/历史等 context，`1/2` 为不同级别的 causal label；generator 是否可见由 family threshold 决定 |
| 可选组件 payload | visual/geometry/cognitive memory 和 state routing 只通过声明的 capability 接入 |

模型专属 tensor 适配只允许发生在 `enactive/modeling/models/<family>/runtime.py` 暴露的 batch adapter 中。shared collator 不能按模型名分支，family adapter 也不能重新读取原始数据或另建 Prompt 路径。

## 两篇子文档

| 文档 | 核心问题 | 不负责什么 |
|---|---|---|
| [Prompt 与上下文](prompt.md) | 指令、图像/视频、动作 Token 和可选上下文如何组成统一消息 | 数据采样、VLM 专属 tokenization 数学 |
| [Summary 状态](summary.md) | 可选的跨步进度状态如何标注、注入、生成、保存和评估 | High Policy Memory、模型结构 |

动作合同先确定数值和时间轴，Prompt 再排列本次输入，Summary 只在启用时向 Prompt 增加跨步状态并向 assistant label 增加监督。

## Owner 与配置范围

| 能力 | 唯一 Owner | 配置来源 |
|---|---|---|
| physical/canonical action 与轨迹变换 | `enactive/data/trajectory/` 和 profile transform | data YAML |
| action normalization | post-transform stats 与 checkpoint sidecar | data YAML + checkpoint |
| FAST/action tokenizer | `enactive/modeling/components/fast_tokenizer/` | runtime 选择，checkpoint 固化 |
| Prompt recipe 合同 | `enactive/core/prompt/` | runtime `prompt_path`，checkpoint 固化 |
| media layout 与 processor 输入 | `PromptAdapter`、VLM backend | Prompt recipe + checkpoint processor |
| state stream 路由 | `enactive/modeling/models/common/state_input.py` + family capability | model config |
| sample 到公共 batch | `VLACoTrainDataCollator` | runtime + Prompt capability |
| family tensor 适配 | `enactive/modeling/models/<family>/runtime.py` | checkpoint model family |
| 动作采样、裁剪与 decode | model family runtime + checkpoint normalization | checkpoint |
| trained RTC action prefix | model family runtime + online client | runtime 训练选择 + checkpoint capability + Client mode |
| canonical policy 响应 | checkpoint-selected inference handler | online service contract |
| 环境原生执行 | client / simulator | environment profile |
| Context Mix 与 assistant label 组装 | `enactive/core/prompt/context_mix.py`、`VLACoTrainDataCollator` | runtime YAML |
| Summary 训练与在线 carry-forward | collator、Prompt recipe、navigation handler | runtime + checkpoint + online server mode |
| attention / generator 可见性 | 当前模型 family | model config |

## 训练与在线推理必须一致

训练和在线推理在数据来源上不同，但进入 checkpoint-owned 模型合同后必须收敛：

| 来源 | 边界前路径 | 共同入口 |
|---|---|---|
| 训练 | data facade → unified sample → collator | Prompt / processor / model hooks |
| 在线 | canonical observation → checkpoint handler | Prompt / processor / model hooks |

在线 handler 不重建训练 DataLoader，也不读取 data YAML；它从 canonical observation 准备同语义的媒体、state、历史动作和指令，再由 checkpoint 恢复 Prompt、processor、normalization、tokenizer 与模型 family。High Policy 可以决定何时调用 Low Policy，但不能改变 Low Policy 的模型输入 ABI。

以下字段会共同决定动作与上下文语义，不能在评估或部署时凭默认值重新猜测：

- `trajectory_representation`、`action_horizon` 和有效 action 维度。
- 相机名字、顺序、图像历史窗口与 processor resize 合同。
- state 物理单位、有效维度及 `gen/und/both` 路由。
- normalization contract 与 canonical action 配置。
- `action_tokenizer_config.json` 中的 tokenizer 类型、`K_hist`、`H_fut` 和 special tokens。
- checkpoint 记录的 Prompt recipe 与 `enable_summary` 状态。
- 模型 config 中真正改变 attention 或 generator visibility 的字段。

数据 YAML 仍是外部实验输入；模型 artifact 则必须自包含推理所需的 action、Prompt 和 processor 合同。两者不能互相冒充。

推理相关的动作资产至少包括：

| 文件 | 必须保存的语义 |
|---|---|
| `config.json` | 模型 action horizon、维度和结构字段 |
| `action_tokenizer_config.json` | tokenizer 类型、`K_hist/H_fut`、delimiter 和 Summary Token |
| `normalization.json` | post-transform normalization 合同 |
| `vla_metadata.json` | action stats 与数据字段 metadata |
| `checkpoint_manifest.json` | artifact stage 和运行时资产声明 |

## 本节不负责什么

| 问题 | 文档 Owner |
|---|---|
| 原始文件如何读取、采样和转换 | [数据体系](../data/index.md) |
| VLM、视觉/几何记忆、状态输入和动作分词器如何实现 | [通用能力与组件](../architecture/components/index.md) |
| understander/generator 的 tensor 拓扑和 loss | [模型家族](../architecture/models/index.md) |
| Prompt recipe 的字段与消息排列 | [Prompt 与上下文](prompt.md) |
| Summary 的离线标注和在线 carry-forward | [Summary 状态](summary.md) |
| HTTP、simulator 与 client 的 observation/action 协议 | [仿真与闭环数据](../closed_loop/index.md) |
| High/Low Policy 如何编排 | [Agent 与高层策略](../architecture/high_policy/index.md) |

## 一致性检查

模型训练正常但离线或闭环轨迹异常时，按顺序检查：

1. instruction、相机顺序、当前帧和历史帧是否进入预期 Prompt/layout。
2. state 的单位、维度和 `gen/und/both` 路由是否与 checkpoint 一致。
3. physical/canonical action 的坐标、单位、yaw wrap 和 horizon 是否一致。
4. norm stats 是否来自当前 post-transform pipeline，而非同 shape 的旧 cache。
5. `trajectory_representation`、`valid_action_dim`、action mask 和模型输出裁剪是否一致。
6. `action_tokenizer_config.json` 的类型、`K_hist/H_fut` 和 special tokens 是否被实际加载。
7. Prompt layout 是否真的包含 `hist_tokens`，Context Mix 是否与训练 runtime 一致。
8. 最后再检查模型 family 的 attention/visibility，而不是先在 eval 中添加特殊修正。

## 推荐阅读顺序

1. 先读本页，确定数值表示、监督和时间轴。
2. 需要离散动作 Token 时读[动作分词器](../architecture/components/action_tokenizer.md)。
3. 再读[Prompt 与上下文](prompt.md)，理解媒体、文本和 Token 的排列。
4. 只有实验启用跨步进度状态时，再读[Summary 状态](summary.md)。
5. 最后回到具体[模型家族](../architecture/models/index.md)，确认该模型如何消费这些公共输入。
