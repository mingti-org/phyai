# 架构设计

Enactive 是一个把 **VLA 模型、可复用模型能力、模型输入输出合同、在线策略和 simulator 执行**接到同一条主链上的框架。框架先固定公共合同，再由 `layerwise`、`conditioned`、`generator` 和 `understander` 四种架构承载不同的 tensor 结构；`tiny` 复用同一合同完成 CPU 安装与 API smoke，不代表真实模型能力。

## 设计原则

| 原则 | 含义 |
|---|---|
| 一条模型主链 | model config → registry → `EnactiveBase` → shared trainer/checkpoint/inference；模型家族不复制 trainer 或 policy server |
| 两个稳定 stream | `understander` 形成任务与环境条件，`generator` 生成动作或世界/动作模态；它们是架构角色，不是两个固定实现；`understander` 架构直接输出动作，不创建独立 generator |
| Family 拥有主结构 | 模型家族拥有主 `forward()`、generator shape、loss 组织和模型专属 runtime hook |
| 通用能力按槽位接入 | VLM backend、memory、state routing、辅助 head 和 tokenizer 只在 family capability 允许时接入 |
| 输入输出合同独立于 family | canonical action、normalization、Action Token、Prompt 和 Summary 先形成公共合同，再由各模型 family 消费 |
| High Policy 可选 | LLM planner 位于低层 checkpoint 之上；关闭后，client 仍能直接调用同一个 Low Policy 主链 |
| Checkpoint 是恢复真相源 | model config、manifest、normalization、prompt 与 tokenizer sidecar 随 checkpoint 保存；server 不用当前仓库默认值猜模型语义 |

## 从任务到动作

![任务指令与观察进入统一 /act 服务；可选 High Policy 参与决策，Low Policy 调用 EnactiveBase 的 Understander 与 Generator，最终动作块交给 client、simulator 或 robot。](../assets/images/architecture/framework-main-chain.png)

*从任务到动作只有一条在线主链；High Policy 是可选分支，关闭后不改变 Low Policy、checkpoint 或 canonical action 合同。*

`/act` 是唯一在线策略入口。High Policy、Low Policy、canonical response 和 simulator 执行是不同职责，不因为导航或操控场景而复制第二套服务协议。

## Base 与双流模型

`enactive/modeling/models/common/enactive_base.py` 定义公共模型父类。它提供 checkpoint 加载/保存、训练配置入口、公共推理合同和组件接线，但不规定所有 family 必须使用同一种 VLM 或 generator。

| 架构角色 | 稳定职责 | 可以变化什么 |
|---|---|---|
| `understander` stream | 消费视觉、文本、历史、state/action context，形成 generator 可消费的 condition | 可以由 VLM backend 实现，也可以是 family 自己的编码器组合 |
| `generator` stream | 根据 condition 产生连续动作、离散辅助输出或世界/动作模态 | action flow matching、独立 action core、Wan 与 packed MoT 等计算由相应组件 owner 持有 |
| `EnactiveBase` | 暴露 `forward()`、`get_action()`、checkpoint 和公共 capability/hook 边界 | 不保存具体 family 的 tensor 分支 |

因此，**Understander 不是一个可插接组件名**。它是所有模型讨论时使用的顶层角色；VLM 只是实现该角色的一类通用 backend。`layerwise`、`conditioned` 和 `understander` 复用 `enactive/modeling/components/vlm/`；`generator` 在同一个 Base 合同下拥有自己的编码组件。

模型外部只依赖公共调用面：训练调用 `forward()`；在线推理调用 `get_action()` 或 checkpoint 声明的模型 runtime hooks。外部 handler 不按模型名字访问私有层。

更细的结构合同见[模型总览](models/index.md)，各 family 的 tensor 路径见其独立页面；统一 sample 如何变成模型输入、动作监督和上下文见[模型输入、动作与上下文](../action_context/index.md)。

在内部讨论里，我们也会把家族归纳成 `prefix-kv`、`conditioned`、`generator-centric`、`packed-mot` 这类 shorthand；它们只描述信息传递或计算组织哲学，不替代正式 family 名字、公共 forward contract 或 checkpoint ABI，定义见[模型总览](models/index.md)。任何 `XXX-like` 都不得拥有模型专属 contract、selector 或 recipe；真实差异应落在可复用 capability、正式 family owner 和正确 scope 的配置中。

## 模型家族与通用能力

模型家族和通用能力解决不同问题：

| 层级 | 回答的问题 | Owner |
|---|---|---|
| Model family | 主 forward、动作预测路径、loss 和 checkpoint ABI 是什么 | `enactive/modeling/models/<family>/` |
| VLM backend | 某类 understander 如何加载 processor、vision tower 和 decoder adapter | `enactive/modeling/components/vlm/` |
| Memory / state / head | 历史信息和状态如何进入 stream，额外输出如何产生 | `enactive/modeling/components/` 与公共模型合同 |
| Action tokenizer | 轨迹如何编码为 prompt tokens，并如何随 checkpoint 恢复 | train runtime + tokenizer sidecar |

`ComponentSpec` 是统一的发现与兼容性 metadata，不等于所有条目都能热插拔。Generator 是 family-owned 结构单元；VLM backend 和 memory 等才是 capability 约束下的可组合能力。完整 scope 和 CLI 见[通用能力与组件](components/index.md)。

## High Policy 与 Low Policy

### Low Policy

Low Policy 是 checkpoint 恢复出的任务策略及其模型 runtime adapter。它负责把 observation 变成 canonical action chunk：

- 导航模型通过公共 action inference 生成连续轨迹；
- 操控模型通过 `build_policy_inputs / infer_policy / decode_policy_actions` 生成关节或末端动作；
- action normalization、horizon 和执行语义来自 checkpoint-local 合同。

Low Policy 不是某个 VLM backend，也不是 simulator controller。它可以在完全关闭 High Policy 时独立运行。

### High Policy

High Policy 是可选的任务级 planner：

- 导航 High Policy 选择局部指令、历史 profile、证据和 segment 生命周期；
- 操控 High Policy 每轮选择一个结构化工具，工具再调用 Low Policy macro 或 simulator primitive；
- 它不拥有模型 tensor、action normalization、坐标执行和 policy HTTP transport。

High Policy 的输出必须回到同一个 handler 和 canonical action plan，不能创建第二个 server 或绕过 simulator 语义。任务合同和 provider 关系先看[Agent 与高层策略](high_policy/index.md)，导航 provider 见[导航策略](high_policy/navigation/index.md)，操控 provider 见[操控策略](high_policy/manipulation/index.md)。

## 配置与生命周期

| 配置层 | 保存什么 | 生命周期 |
|---|---|---|
| model YAML | family、VLM backend、memory、state、模型结构 | 训练后进入 checkpoint config |
| train runtime YAML | loss、冻结策略、precision、Action Tokenizer 选择 | 控制训练；需要恢复的语义写入 checkpoint sidecar |
| inference runtime YAML | compute dtype 和推理数值策略 | server 启动时选择；参数 dtype 由 checkpoint 决定 |
| High Policy YAML | provider、planner、memory 和工具策略 | 可选 server 能力，不写入 Low Policy checkpoint |
| client/simulator 参数 | 场景、执行 horizon、dashboard 和原生环境连接 | episode / client 生命周期 |

训练和在线运行共享 checkpoint 合同，但配置 owner 不混用。尤其不能把 High Policy 开关写进模型 YAML，也不能让 simulator 参数改变模型结构。

## 阅读顺序

| 目标 | 下一页 |
|---|---|
| 理解全部模型 family 的公共接口、结构差异与 smoke 边界 | [模型家族](models/index.md) |
| 选择 VLM backend、memory、state、head 或 tokenizer | [通用能力与组件](components/index.md) |
| 理解 canonical action、Token、Prompt 和跨步状态 | [模型输入、动作与上下文](../action_context/index.md) |
| 理解训练输入、loss 与 runtime | [训练与评估](../training/index.md) |
| 理解 canonical HTTP、client 和环境执行 | [仿真与闭环数据](../closed_loop/index.md) |
| 开启任务级 Agent planner | [Agent 与高层策略](high_policy/index.md) |

实验编号、临时假设和失败过程不属于稳定架构文档，应保留在实验记录中。
