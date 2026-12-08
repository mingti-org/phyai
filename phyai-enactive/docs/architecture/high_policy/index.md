# Agent 与高层策略

High Policy 是运行在 checkpoint Low Policy 之上的可选任务级能力。它读取任务、观察和执行进度，决定下一段语义目标或结构化动作；模型张量、动作归一化、坐标执行和 canonical HTTP 仍由原有主链负责。

## 两类任务合同

导航和操控共享“可选高层规划”这一概念，但不共享输入输出 dataclass，也不存在一个同时承载两类语义的通用 provider。

| 任务 | Registry owner | 高层输出 | 下游执行 |
|---|---|---|---|
| 导航 | `enactive/runtime/inference/navigation/high_policy/` | 局部指令、可选 waypoint、history profile、STOP 提议、segment 信息 | 导航 handler 物化 Low Policy 输入并返回 canonical trajectory chunk |
| 操控 | `enactive/runtime/inference/manipulation/high_policy/` | 每轮一个 VLA macro、解析 primitive 或 finish | 操控 handler 调 checkpoint runtime 或 simulator primitive |

这两个合同只复用任务中立的 Responses transport 等公共设施。操控 provider 不能注册成导航 provider，导航 scheduler 也不能控制操控工具循环。

Responses 的重试资格、指数退避、`Retry-After` 以及取消控制均归属 `enactive/runtime/inference/common/openai_responses.py`。两类 provider 在执行工具前复用同一套重试循环；具体重试次数与退避时长仍由各自 provider 配置控制，其中 Harness 保留自身的延迟上限与流式进度事件。

## 在线主链

![Client Observation 经 /act Service 和 Task Handler 后，可直接进入 Low Policy，或经过 Registered Provider 形成 Task Decision，再进入 Low Policy，最终返回 Canonical Action Response。](../../assets/images/architecture/high-policy-online-chain.png)

*High Policy 只增加可选的任务级决策分支；两种路径复用同一个 Task Handler、Low Policy 与 canonical response。*

High Policy 关闭时，client 仍直接使用同一个 Low Policy handler。开启 provider 不会创建第二个 policy server，也不会改变 checkpoint ABI。

## 三个不同概念

| 概念 | 负责什么 | 不负责什么 |
|---|---|---|
| Task contract | 定义导航或操控 planner 的输入输出 | 选择具体模型供应商 |
| Provider | 实现一种规划方法，如 MRR、Codex Agent 或 Codex Harness | 决定 HTTP transport 和 simulator 坐标语义 |
| Scheduler / lifecycle | 决定何时重新规划、何时结束 segment | 生成 Low Policy 动作张量 |

配置文件顶层 `provider` 选择唯一 provider；provider 专属参数只放在同名 section。`--high-policy-config` 负责加载配置，`--high-policy off` 可以在启动时关闭同一个已配置 provider，但不能把一份 provider 配置静默切换成另一种 provider。

两套配置归属方均拒绝重复的 YAML 键、未知字段以及未激活 provider 的配置段；显式字段可覆盖 YAML merge 默认值。在 `provider: off` 的配方中应省略各 provider 配置段。Responses 客户端配置段最多接受一个端点覆盖项（`responses_url` 或 `responses_base_url`）；两者均省略时，transport 从本地 Codex 配置解析端点。

## 当前能力

| 任务 | Provider | 主要用途 | 文档 |
|---|---|---|---|
| 导航 | `mrr` | 地图重建、frontier/path rendering 和多模态候选选择 | [MRR](navigation_mrr.md) |
| 导航 | `codex_agent` | Evidence Notebook、主动回看、history profile 和 segment 生命周期 | [Codex Agent](../codex_agent_high_policy.md) |
| 操控 | `codex_harness` | 结构化工具规划、感知 grounding、VLA macro 与解析 primitive | [Codex Harness](../harness_vla.md) |

选择导航 provider 见[导航策略](navigation/index.md)，操控合同见[操控策略](manipulation/index.md)。
