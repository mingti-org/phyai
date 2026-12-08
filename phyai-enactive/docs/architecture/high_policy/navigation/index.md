# 导航策略

导航 High Policy 由一个公共合同、一个唯一 registry、两种 provider 和三种调度方式组成。provider 只影响任务级决策；所有模式仍调用同一个导航 handler、Low Policy checkpoint 和 canonical action response。

## 公共合同

`HighPolicyInput` 提供 episode/task、当前与近期 RGB、pose、depth、可用 history profile、已执行动作、rollout metrics 和 segment outcome。`HighPolicyOutput` 是所有 provider 的归一化出口：

| 字段 | 语义 |
|---|---|
| `route_hint` | 交给 Low Policy 的局部语言目标 |
| `local_waypoint_xyyaw` | 可选局部 waypoint；只有能产生几何候选的 provider 使用 |
| `history_profile` / `history_sampling` | 从 checkpoint 白名单选择历史采样方式 |
| `request_stop` | STOP 提议；最终仍经过本地 stop gate |
| `segment_id` | segment scheduler 的生命周期标识 |
| `evidence` / `debug` | 可审计证据和诊断，不进入模型动作合同 |

## Provider 矩阵

| Provider | 主要输入 | 主要输出 | 默认 scheduler | 特点 |
|---|---|---|---|---|
| `mrr` | RGB、depth/地图点、pose、任务指令 | frontier waypoint + route hint | `env_steps` | 显式 Mapping-Rendering-Reasoning；依赖地图与候选路径 |
| `codex_agent` | 多视角、关键帧、segment outcome、history profile catalog | route hint、profile、STOP 提议、segment | `segment` | 完整 Agent 生命周期、工具调用、Evidence Notebook 和主动回看 |

真实 provider 名单由 `registered_high_policy_modes()` 返回；文档不维护第四份启动选择表。

## Scheduler

| Scheduler | 触发条件 | 适用范围 |
|---|---|---|
| `env_steps` | 距上次规划达到 `every_n_env_steps` | MRR；也可用于 `codex_agent` 的固定频率实验 |
| `act_calls` | 距上次规划达到 `every_n_act_calls` | 环境没有可靠 step id 或实验按 policy 调用次数调度时 |
| `segment` | 首段、segment outcome 或当前没有 active segment | 只支持 `codex_agent` |

`segment` 不是“更慢的 env_steps”。它要求 provider 返回新的 `segment_id`，并通过 replan ACK 消费上一段 outcome；普通 provider 不能通过配置强行开启。

## 选择 Provider

两份 canonical 配置分别是：

```text
scripts/configs/high_policy/navigation__mrr.yaml
scripts/configs/high_policy/navigation__codex_agent.yaml
```

启动示例：

```bash
enactive online server <checkpoint> \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml
```

关闭高层策略时不传配置，或对已选择的配置显式使用 `--high-policy off`。不能把 `navigation__mrr.yaml` 用 override 切成 `codex_agent`；切换方法时应选择对应 YAML，使参数 owner 清楚可审计。

## 如何选择

| 目标 | 建议 |
|---|---|
| 需要显式地图、frontier 和局部 waypoint | [MRR](../navigation_mrr.md) |
| 需要长程记忆、主动回看、profile 选择和 segment 重规划 | [Codex Agent](../../codex_agent_high_policy.md) |
| 只评估 checkpoint 自身能力 | 关闭 High Policy |

任何 provider 的失败降级都不能伪造成功输出。`strict=true` 时错误终止请求；非严格模式只能回到 Low Policy 或最后一个仍在有效生命周期内的受控输出。

## 配置校验

YAML 与环境变量设置均经过同一套带类型校验的配置验证器。调度间隔与帧数必须为正数；重试次数与冷却时间可为零。环境变量取值不会对非法配置做静默截断（clamp）。Provider 名称严格限定为 `off`、`codex_agent` 和 `mrr`。

环境变量覆盖遵循 YAML 字段路径，例如使用 `ENACTIVE_SIM_HIGH_POLICY_CODEX_AGENT_MAX_IMAGES` 覆盖 `codex_agent.max_images`，使用 `ENACTIVE_SIM_HIGH_POLICY_MRR_LINGBOT_MODEL_PATH` 覆盖 `mrr.lingbot.model_path`。环境变量覆盖会保留其余 YAML 字段。使用 `ENACTIVE_SIM_HIGH_POLICY` 选择 provider，使用 `ENACTIVE_SIM_HIGH_POLICY_CONFIG` 指定 YAML 文件，使用 `ENACTIVE_SIM_HIGH_POLICY_API_KEY` 或 `OPENAI_API_KEY` 提供凭据。

默认 scheduler 由 provider 决定：`codex_agent` 默认为 `segment`，`mrr` 默认为 `env_steps`；如需使用其他受支持的调度节奏，请显式设置 `scheduler`。`instruction_mode` 控制替换、追加或 summary 注入。默认的 `mrr_instruction` 风格直接输出 route hint，因此请省略 `prompt_target_mode`；`mrr_subgoal` 与 `planner_hint` 风格支持 `full`、`no_target`、`hint_only` 和 `text_only`。

高层策略返回 prompt 上下文与 STOP 提议；离散动作覆盖与 warmup 动作设置已从 canonical chunk server 中移除。
