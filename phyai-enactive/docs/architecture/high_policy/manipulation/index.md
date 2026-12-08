# 操控策略

操控 High Policy 使用独立的 `ManipulationHighPolicyInput / Output` 合同。它每轮只能选择一个 VLA macro、一个解析 primitive 或 finish，不返回导航 waypoint、history profile 或 segment id。

## 公共合同

输入包含任务、具名多视角 RGB/RGB-D、proprio、相机标定、task success、上一 primitive 结果和 worker 支持的 primitive 列表。输出包含：

| 字段 | 语义 |
|---|---|
| `action` | 本轮唯一动作类型 |
| `arguments` | 结构化工具参数 |
| `summary` | operator-facing 简短状态 |
| `events` | 前端 Agent 步骤时间线 |
| `debug` | 有界诊断信息 |

Provider 不直接 step LIBERO/MuJoCo。操控 handler 将 VLA macro 交给 checkpoint runtime，将解析 primitive 交给 simulator worker，并把实际执行结果带回下一轮。

## 当前 Provider

Registry 当前包含一个正式 provider：

| Provider | 作用 | 配置 |
|---|---|---|
| `codex_harness` | 工具与程序规划、SAM3/RGB-D grounding、Task/Global Memory、VLA macro 与解析 primitive | `scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml` |

`off` 是唯一关闭值，表示直接使用操控 Low Policy；YAML 与程序构造的配置遵循同一规则。导航的 `mrr`、`codex_agent` 不能出现在操控配置中。

## 生命周期

![Planner Observation 进入 One Tool Decision；VLA Macro 与 Analytic Primitive 产生下一轮 planner 输入，Finish 单独进入 Benchmark Validation。](../../../assets/images/architecture/manipulation-planner-cycle.png)

*每轮只提交一个工具决策；执行结果进入下一轮观察，只有 Finish 进入 benchmark success 校验。*

取消、断连、reset 和 response cache 由 manipulation handler 管理；Responses streaming、重试与临时输出由 provider 的 `session.py` 管理；工具 schema 只由 `prompt.py` 维护。

完整工具、Memory、坐标和 dashboard 合同见[Codex Harness](../../harness_vla.md)。
