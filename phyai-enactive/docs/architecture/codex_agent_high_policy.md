# Codex Agent

本文是导航 `codex_agent` provider 的专项设计。导航公共合同、其他 provider 和 scheduler 对比见[导航策略](high_policy/navigation/index.md)。本页说明 Enactive 如何借鉴 Qwen-RoboNav 的高层 Agent 思路，构建一个由 Codex Responses API驱动、但严格受当前 Enactive checkpoint 合同约束的低频高层策略。

这不是把 Qwen-RoboNav 的高层接口原样搬过来。核心目标是保留其“长程推理、外部记忆、主动回看、分段执行”能力，同时避免远端 Agent 改变 Enactive 已训练好的视觉历史分布、动作合同和 STOP 安全语义。

## 为什么需要适配，而不是直接复刻

Qwen-RoboNav 式高层 Agent 的价值主要来自四点：

1. 低频执行长程推理，而不是每个动作步都重新做完整规划。
2. 把历史观察压缩成结构化笔记，而不是无限增长上下文。
3. 当文字记忆不足时，能够主动取回带来源索引的关键帧。
4. 把长任务拆成短导航段，并显式区分“继续导航”和“任务完成”。

但当前 Enactive 低层模型有自己的训练合同：

| 合同 | 当前训练模型口径 | 对高层 Agent 的约束 |
|---|---|---|
| 前视历史 | sidecar 指向 `cot_10img_current4view.py`，当前为 10 帧 | 高层不能任意改变帧数 |
| 当前多视角 | `front/left/right/rear`，完整提供时才启用 | 历史只存前视，多视角只属于当前时刻 |
| Visual Memory | checkpoint 定义，当前主线为 `video_vit/current_only` | 高层不能替换模型内部记忆结构 |
| 动作输出 | relative h16，valid action dim 为 4 | 高层只下发语言段，不直接生成连续轨迹 |
| 历史动作 | canonical history，当前目标路径长度 1.5 m | 高层不能伪造 action history |
| 历史采样 | `weighted_mixed` 训练混合 | 高层只能从训练过的 profile 中选择 |
| STOP | 现有 `stop_gate` 决断 | 高层只能提出 STOP，不能直接停机 |

因此，本适配的基本判断是：

> Codex 负责语义层的“下一步做什么”，本地 runtime 负责“模型到底看到什么、如何执行、是否
> 允许停止”。

## 总体架构

![Codex Agent 与 Enactive 的段级闭环架构](../assets/images/codex_agent/codex-agent-architecture.png)

*图 1：远端 Codex Agent 产生一个局部导航段；Enactive 在该段内可多次返回物理动作响应，本地`SegmentLifecycle` 判定段边界并把 `SegmentOutcome` 回传给下一轮规划。白名单、动作执行与
stop gate 始终保持最终控制权。*

架构被拆成六个职责明确的部分：

| 模块 | 职责 | 是否允许远端修改 |
|---|---|---|
| Original Task | episode 的原始任务身份和长期目标 | 否 |
| Evidence Notebook | 保存结构化语义进展和带来源的观察 | 通过受控工具更新 |
| Keyframe Store | 保存当前与历史关键帧，支持主动回看 | 只能按已知 ID 读取 |
| Codex Agent | 低频推理、选局部指令、选 profile、提出完成 | 是，但输出受 schema 限制 |
| Checkpoint Whitelist | 把 profile 名解析为本地 sampler 参数 | 否，本地权威 |
| Enactive Low Policy / Stop Gate | 物化模型输入、预测轨迹、执行安全判断 | 否，本地权威 |

这里故意没有让 Codex 输出 waypoint、原始帧索引、采样 JSON 或动作序列。远端输出只保留三类高层变量：

- `route_hint`：给 Enactive low policy 的短自然语言导航段；
- `history_profile`：checkpoint 白名单里的一个名字；
- `request_stop`：经过本地验证后生成的停止提议。

## Checkpoint 合同优先

### 从 sidecar 恢复真实 prompt 合同

旧训练工件的 `action_tokenizer_config.json` 曾以如下形式记录 prompt 与输入提示：

```json
{
  "prompt_path": "scripts/configs/prompts/cot_10img_current4view.py",
  "visual_memory": {
    "type": "video_vit",
    "history": {"num_frames": 10}
  },
  "H_fut": 16,
  "state_input_mode": "gen",
  "visual_memory_type": "video_vit"
}
```

原 runtime 在 `with_summary=false` 时没有读取这个 `prompt_path`，可能错误回退到`cot_4img.py`。适配中同步修正了 `enactive/core/checkpoint/loading.py`：优先读取 sidecar里的完整路径，路径失效时再按 basename 查找仓库内置 prompt。

这一步很重要，因为高层 Agent 的 model contract 必须来自 server 实际加载的 prompt，不能由
Agent 自己猜测。实现也没有把 10 写死：server 会把解析后的`visual_memory.history.num_frames`、visual memory、trajectory representation 和 action horizon 放入每次 planner request。上面的 sidecar 帧数是旧工件示例，只由共享 resolver 做迁移；存在 canonical history 时，不能再由
prompt 的 `NUM_UNDERSTANDER_IMAGES` 覆盖它。当前四视角布局也不改变历史时间点数。

### 把训练混合转换成命名 profile

当前模型的训练 sampler 是：

| 训练 sampler | 权重 | 参数范围 |
|---|---:|---|
| `arc_eqfar` | 45% | `k=1..5`，`recent_m=2..4` |
| `frame_ebbinghaus` | 15% | `k=1..5` |
| `temporal_decay` | 15% | `gamma=0.04..0.18` |
| `replan_sparse` | 12.5% | `stride=4..8` |
| `random_global` | 12.5% | 全局随机回忆 |

`enactive/runtime/inference/navigation/history_profiles.py` 从 checkpoint sampler 动态建立白名单：

| 高层 profile | 本地 sampler | 适用场景 |
|---|---|---|
| `checkpoint_mixed` | 原始 `weighted_mixed` | 不做语义路由，保持训练混合 |
| `route_coverage` | `arc_eqfar(k=3, recent_m=3)` | 正常长程导航，兼顾近因和路线覆盖 |
| `frame_curve` | `frame_ebbinghaus(k=3)` | 使用训练过的帧序 Ebbinghaus 曲线 |
| `recent_context` | `temporal_decay(gamma=0.11)` | 局部转向、恢复、目标验证 |
| `sparse_replan` | `replan_sparse(stride=6)` | client 提供 dense 中间历史时的稀疏重规划 |
| `global_recall` | `random_global` | 长程地标和早期场景回忆 |

参数取训练范围中点，目的是得到稳定、可复现的推理 profile，而不是让远端模型自由搜索参数。

本地解析还有两层保护：

- 未知 profile 一律回退到 server 默认 profile；
- `sparse_replan` 在本次请求没有 dense `history_samples` 时回退，避免把普通低频 client
  当成 dense 轨迹使用。

即使 API 回放文件伪造了 `history_sampling={"mode": "latest"}`，policy server 也只读取`history_profile` 名字，并通过本地 catalog 重新解析。

## Evidence Notebook 与主动回看

### 为什么不用无限视频上下文

把整个 episode 的所有图像反复发送给 Codex，会带来延迟、费用和注意力稀释。新的高层策略采用两级记忆：

1. **结构化笔记本**保存可持续使用的语义结论；
2. **关键帧仓库**保存原始视觉证据，需要时再按 ID 回看。

笔记本当前保存：

- `current_location`：当前地点的语义描述；
- `progress_summary`：任务整体进展；
- `completed_subgoals`：已经完成的局部目标；
- `landmarks`：稳定地标；
- `searched_regions`：已经搜索过的区域；
- `candidate_targets`：仍需验证的目标候选；
- `rejected_hypotheses`：被证据否定的假设；
- `records`：每个已执行 segment 的几何与语义证据。

每条观察必须写成：

```json
{
  "claim": "走廊入口已经到达",
  "keyframe_ids": ["front_000142"],
  "confidence": 0.91
}
```

不存在于本地 keyframe catalog 的 ID 会被丢弃。这样“看到了某物”不再只是不可核验的模型陈述，而是带有可回溯图像来源的 claim。

### 四个函数工具

Codex Responses API 每轮只能通过严格 schema 调用以下工具：

| 工具 | 作用 | 本地约束 |
|---|---|---|
| `write_notebook` | 写入进展、地标、候选和带来源观察 | 字段长度、数量和 keyframe ID 都有限制 |
| `recall_keyframes` | 请求重新查看历史关键帧 | 只能读取 catalog 中已有 ID |
| `navigate_enactive` | 下发一个短导航段 | task mode/profile 都是枚举 |
| `finish_navigation` | 提出任务完成 | 必须给置信度和视觉证据 ID |

工具循环有最大轮数，且每个 planner turn 必须以且仅以一个 terminal tool 结束：

- `navigate_enactive`；或
- `finish_navigation`。

如果同一响应返回多个 terminal action，本地直接判为无效响应并进入失败降级，而不是猜测采用哪一个。

### Task mode 只属于高层

高层可以标记：

- `vln`
- `objnav`
- `pointnav`
- `recovery`
- `verification`

这些 mode 用于约束 Codex 的推理和历史 profile 选择，不会作为新的离散 head 输入低层模型。
Enactive low policy 实际接收的仍然只是高层生成的短自然语言 instruction。

## Segment 生命周期与同一次 `/act` 生效

### 本地 lifecycle 决定 segment 何时结束

Codex 负责选择下一个导航段，但它不拥有上一段的终止权限。在线 runtime 在满足本地 segment完成条件后，把结构化 `segment_outcome` 放进下一次 `HighPolicyInput`：

```json
{
  "segment_id": 3,
  "status": "completed",
  "reason": "low_policy_stop",
  "source": "low_policy",
  "start_step": 12,
  "end_step": 19,
  "action_calls": 3,
  "metrics": {},
  "event_id": "opaque-replan-token"
}
```

当前本地终止条件是：

- low policy 输出局部 STOP；
- client 显式上报 blocked/collision；
- segment 内连续无位姿进展达到阈值；
- segment 已返回的物理动作响应达到 TTL。

执行完一个 h16 chunk 只表示需要新观测，不表示自然语言子目标已经完成。low policy 的局部
STOP 只结束当前 segment；只有 Codex 的 `finish_navigation` 才能提出 episode STOP，并继续受现有 stop gate 约束。segment scheduler 会关闭 stop gate 的 episode-level
`progress_force_stop`，避免上一段的停滞计数让同一 ACK observation 上的新段尚未执行就再次结束。

若终止事实（collision、显式 blocked、停滞、TTL）在 `/act` 开始时已经存在，runtime 可在同一请求内把 outcome 交给 Codex 并立即执行新段，不需要 client ACK。只有 low-policy STOP 在低层推理结束后才出现，或新段规划暂时失败时，才使用 `replan_required` / token ACK 复用当前观测。

字段职责严格分开：

| 字段 | 权威来源 | 作用 |
|---|---|---|
| `status/reason/source` | 本地 lifecycle | 说明上一段是否、为何、由谁判定结束 |
| `start_step/end_step/action_calls` | 本地 runtime | 提供可审计的执行边界和调用计数 |
| `metrics` | 本地可观察执行统计 | 保存终止时的物理事实，不要求 Codex 推断 |
| `event_id` | 本地 lifecycle | 去重和追踪同一个 completion event |
| notebook `outcome` | Codex 语义 assessment | 总结 `progress/reached/stalled/blocked` 等任务含义 |

Codex 可以根据图像和 notebook 补充语义解释，但不能覆盖或否定本地 termination。最终`SegmentEvidence` 同时保存两种信息：`outcome` 是语义判断，`termination_*` 是本地 lifecycle事实。lifecycle 对象可以直接通过 `to_dict()` 接入；旧 payload 如果把细节放在 `metadata`而不是 `metrics`，也会归一到相同 record。

一个成功的 planner turn 会先把上一 active segment 写成 record，再建立新的 `segment_id`。若`finish_navigation` 证据不足，它不会继续占用旧 segment ID，而是建立一个新的`verification` segment。若上一段已经结束但 Codex API 失败，本地不会 fallback 到已完成段的缓存指令；active segment 保持 pending，后续 scheduler 可以重试且不会丢失 completion event。只有仍在执行中的 segment 才允许短期复用缓存输出。pending 期间 server 只返回纯控制`replan_required`，不会让原始 low policy 继续移动。

### 新决策在同一次 `/act` 内生效

![Codex Agent 的 segment 生命周期和重规划握手](../assets/images/codex_agent/codex-agent-segment-timeline.png)

*图 2：active segment 可以跨多次低层 action response；只有本地 lifecycle 产生`SegmentOutcome` 后才规划下一段。已完成段在 pending 期间冻结运动，planner 暂时失败时通过`replan_required` / token ACK 复用同一 observation，绝不复活已完成段。*

输入构建分为追加观测和物化模型输入两个阶段。高层在两者之间选择 history profile，当前 `/act` 的低层输入立即采用这次决策：

```text
append_sim_history()
    -> high_policy.plan()
    -> resolve_high_policy_history_override()
    -> materialize_sim_inputs()
    -> Enactive inference
```

一次完整调用的顺序是：

1. 根据缓存高层输出或默认 scheduler 选一个初始 sampler；
2. 用**原始任务 instruction**追加本次 observation 和 dense history；
3. 从完整 `HistoryBuffer.understander_raw_frames` 和对齐 pose 中准备高层输入；
4. Codex 返回局部 instruction、task mode 和 profile name；
5. server 用 checkpoint catalog 解析最终 sampler；
6. `materialize_sim_inputs()` 按最终 sampler 选帧并构建当前 low-policy 输入；
7. Enactive 预测完整 h16 trajectory，stop gate 给出显式停止判定，统一执行计划默认选择前 8；server 序列化同一 canonical chunk，Habitat/Go2/UE client 分别映射到本地执行原语。

`HistoryBuffer.get_understander_indices()`、pose delta 和 frame gap 都在最终 profile 生效后重新读取，从而保持图像、位姿和时间间隔一致。

## 原始任务与局部指令必须分离

`HistoryBuffer.update()` 会把 instruction 变化视为新 case，并重置历史。因此不能把每次高层生成的局部指令写回 history：

```text
错误：history.update(frame, pose, instruction=local_segment)
正确：history.update(frame, pose, instruction=original_task)
```

本适配明确区分两个字段：

| 字段 | 生命周期 | 消费者 |
|---|---|---|
| Original Task | 整个 episode 不变 | HistoryBuffer、Codex 长期目标、episode identity |
| Local Segment | 每次高层规划可变化 | 当前 Enactive prompt |

默认 `instruction_mode: replace` 时，low policy 当前 prompt 使用`route_hint`；但 history update、episode reset 检测和 evidence memory key 仍使用 original task。

## STOP 是提议，不是命令

高层停止链路分为三层：

```text
finish_navigation
    -> confidence >= threshold
    -> 引用了当前 observation 的有效 keyframe
    -> HighPolicyOutput.request_stop = true
    -> policy_server 生成 STOP candidate
    -> apply_stop_gate()
    -> 最终 STOP 或 fallback action
```

当前默认本地置信度阈值是 `0.85`。视觉证据必须来自当前 planner turn，并且是：

- 最新 front frame；或
- 当前时刻的 side/rear view。

仅引用一张很早以前的目标图像不能证明“机器人现在已经站在目标处”。低于阈值或缺少当前视觉证据的 `finish_navigation` 会转换成 verification segment，要求低层继续谨慎观察。

即使 `request_stop=true`，现有 `apply_stop_gate()` 仍会检查最小步数、确认次数、trajectory
endpoint 和 progress 条件。高层不能绕过这条链路。满足 Codex 证据门槛后，runtime 也会先建立一个新的 stop-attempt verification segment；只有 stop gate 真正接受 STOP 才清空 lifecycle。若 gate 返回 fallback action，该 segment 保持 active，fallback 运动仍计入它的 TTL。

## API 故障时的行为

初始规划失败或仍在执行的 segment 可 fail-open-to-low-policy；已完成 segment 则冻结运动，直到获得下一段或确认全局结束：

| 情况 | 行为 |
|---|---|
| 首次 API 失败，无缓存 | 禁用本次高层输出，继续原始 low policy |
| API 失败，有近期有效导航段 | 在 TTL 内短期复用该**非停止** segment |
| API 失败，但上一导航段已结束 | 禁止复用已完成段；只返回控制重规划，不执行低层运动 |
| 连续失败 | 进入若干 planner call 的 cooldown |
| 缓存输出原本含 STOP | fallback 时强制清除 `request_stop` |
| strict 模式 | 抛出错误，供受控测试使用 |

网络调用使用 `asyncio.to_thread()` 执行，避免同步 HTTP 请求阻塞 FastAPI event loop。HTTP
408、409、429 和常见 5xx 支持有限次数指数退避重试。

## 高层输入与输出接口

### `HighPolicyInput`

在原有 RGB、depth、pose 和 episode metadata 之外，新增了：

| 字段 | 含义 |
|---|---|
| `recent_rgbs` | 完整、质量过滤后的 episode 前视历史 |
| `recent_states_xyzyaw` | 与上述帧一一对齐的全局 pose |
| `recent_frame_indices` | 保留原始 HistoryBuffer 索引 |
| `selected_history_indices` | 当前 low policy 的初始选帧结果 |
| `current_view_rgbs` | 当前完整多视角；不完整时仅 front |
| `current_history_sampling` | 本次规划前实际 sampler |
| `available_history_profiles` | server 构建的 checkpoint 白名单 |
| `history_is_dense` | 本次 client 是否提供 dense history |
| `last_executed_actions` | 上一批实际执行动作 |
| `segment_outcome` | 本地 lifecycle 对上一 segment 的权威终止记录；支持 lifecycle 对象的 `to_dict()` |

传给 Codex 的 rollout metrics 会做白名单过滤，不发送 GT path error、oracle goal 或其他评估真值。

### `HighPolicyOutput`

| 字段 | 含义 |
|---|---|
| `route_hint` | 当前局部自然语言指令 |
| `task_mode` | 高层任务模式 metadata |
| `history_profile` | 命名 profile |
| `history_sampling` | 本地解析后的 sampler，仅调试使用 |
| `request_stop` | 经过本地证据阈值后的停止提议 |
| `segment_id` | 当前高层导航段编号 |
| `evidence` | 本轮写入的结构化证据摘要 |
| `debug` | tool rounds、response IDs、profile 解析和 notebook 路径 |

## Episode 生命周期与持久记忆

episode ID 或 original task 变化时，Agent 会清空：

- active segment；
- episode notebook records；
- keyframe catalog；
- fallback cache；
- API replay index；
- failure cooldown。

可以通过 High Policy YAML 的 `codex_agent.persistent_notebook` 配置一个可选 JSON 文件，保存跨 episode 的 durable memory。持久 key 使用：

```text
scene_id : sha1(original_instruction)[:12]
```

持久层只保存地点、进度、地标、搜索区域和候选等语义摘要，不保存本 episode 的 segment records和原始图像。默认关闭，避免不同场景或相似指令之间产生记忆污染。

## 代码组织

| 文件 | 作用 |
|---|---|
| `enactive/runtime/inference/navigation/high_policy/codex_agent/policy.py` | Agent 生命周期、工具循环、API 重试、输出验证和降级 |
| `enactive/runtime/inference/navigation/high_policy/codex_agent/evidence.py` | Evidence Notebook、segment record、持久存储 |
| `enactive/runtime/inference/navigation/high_policy/codex_agent/prompt.py` | 系统约束、函数工具 schema、图像输入和 recall 输入 |
| `enactive/runtime/inference/common/openai_responses.py` | 导航/操控 provider 共用的 Responses API、Codex 配置和函数调用解析 |
| `enactive/runtime/inference/navigation/high_policy/contract.py` | high-policy 输入、输出与 provider 接口 |
| `enactive/runtime/inference/navigation/high_policy/config.py` | server/provider YAML 配置、严格 schema 与底层环境变量兼容入口 |
| `enactive/runtime/inference/navigation/high_policy/registry.py` | `mrr` / `codex_agent` provider 注册 |
| `enactive/runtime/inference/navigation/history_profiles.py` | checkpoint sampler 到命名 profile 的本地白名单 |
| `enactive/runtime/inference/navigation/inputs.py` | append/materialize 两阶段输入构建 |
| `enactive/runtime/inference/navigation/high_policy/schedule.py` | schedule、profile override 和 STOP proposal helper |
| `enactive/runtime/inference/navigation/segment_lifecycle.py` | active segment、动作响应计数、停滞检测、pending outcome 和 replan token |
| `enactive/runtime/inference/navigation/handler.py` | 同一次 `/act` 集成、线程调用和 stop gate 接入 |
| `enactive/core/checkpoint/loading.py` | prompt sidecar 解析修复 |

## 启动方式

### Habitat / simulator server

```bash
enactive online server output/<run>/checkpoint-XXXXX \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml \
  --port 9998 \
  --cuda 0
```

配置文件顶层 `provider: codex_agent` 选择 provider，公共调度字段与 `codex_client`、`codex_agent`
section 保存完整参数。`codex_agent` 默认选择 `segment` scheduler；示例配置显式记录每段最多返回
20 次物理动作响应、连续 3 次没有位置或 yaw 进展时提前结束。正常启动不需要再写 `--high-policy`。该参数只用于无 YAML 的默认配置，或在有 YAML 时用同名 provider 确认、用 `off` 临时关闭。

`segment` scheduler 当前与 DAgger collection 互斥，server 会在启动时直接报错。DAgger 运行请显式使用旧 `env_steps` / `act_calls`，避免 teacher override 与局部 segment STOP 产生两套终止权威。
GT/oracle low-policy mode 同样互斥，因为它不执行高层下发的自然语言 segment instruction。

### 旧固定频率模式

需要复现实验旧行为时，可以显式覆盖 scheduler；这时不会获得“段完成后再规划”的语义：

```bash
enactive online server output/<run>/checkpoint-XXXXX \
  --high-policy-config path/to/navigation__codex_agent_act_calls.yaml \
  --port 9998 \
  --cuda 0
```

其中 variant YAML 将 `scheduler` 设为 `act_calls`、`every_n_act_calls` 设为 `1`；provider section仍是同一 `codex_agent` schema，不新增启动参数。

API key 的读取顺序是：

1. `ENACTIVE_SIM_HIGH_POLICY_API_KEY`
2. `OPENAI_API_KEY`
3. `~/.codex/auth.json` 中的 `OPENAI_API_KEY`

model 和 base URL 默认读取 `~/.codex/config.toml`，也可在 YAML 的 `codex_agent.model`、`codex_client.responses_base_url` 和 `codex_client.responses_url` 显式配置。API key 不允许写入 YAML。

## 调试与确定性回放

每次调用会写入：

```text
<debug_dir>/high_policy/codex_agent/<episode>/
├── keyframes/
├── notebook.json
└── step_00020/
    ├── planner_request.json
    ├── tool_schema.json
    ├── visible_keyframes.json
    ├── response_round_0.json
    └── codex_agent_error.txt       # 仅失败时
```

在 YAML 中设置下面的字段后不会访问网络：

```yaml
codex_agent:
  response_path: /path/to/responses.json
```

回放文件支持单个 response、response 数组，或：

```json
{
  "responses": [
    {"id": "resp_1", "output": []},
    {"id": "resp_2", "output": []}
  ]
}
```

这条路径用于单测多轮 recall、非法 profile、低置信度 finish、API 失败 fallback 和 notebook
reset，不依赖网络或 GPU。

## 验证要求

高层 Agent 的合入检查分为三层：

- CPU 合同：high-policy/history、simulator/replan、request protocol 和 fallback 单测；
- 静态合同：Ruff、配置解析和 MkDocs strict build；
- 真实回归：固定 checkpoint、固定 open-loop 样本和固定 Habitat episode canary。

单次训练是否已有 checkpoint、某日通过了多少测试、临时 API smoke 结果都属于运行记录，不写入稳定架构文档。真实闭环结论必须记录 checkpoint、episode、prompt、history profile 和输出目录。

## 建议的闭环评测矩阵

| 对照组 | 高层 | history profile | 目的 |
|---|---|---|---|
| A | off | checkpoint/default scheduler | low policy 基线 |
| B | `codex_agent` | 只允许 `route_coverage` | 隔离局部指令收益 |
| C | `codex_agent` | 全 profile 白名单 | 测试语义选帧收益 |
| D | `codex_agent` | 全 profile，但禁用 notebook recall | 测试主动记忆收益 |
| E | `codex_agent` | 全功能 | 最终系统 |

除 SR/SPL/NE 外，还应记录：

- 高层 API latency 和 token/image 使用量；
- 每种 history profile 的选择比例；
- profile fallback 比例；
- notebook write/recall 次数；
- STOP proposal precision、被 stop gate 拒绝的比例；
- API retry、cooldown 和 cached segment 使用次数；
- 每个 high-level segment 的实际路径长度和净位移。

## 已知边界

1. **它不是几何规划器。** 当前 notebook 是语义证据记忆，不替代 metric map、A* 或局部避障。
2. **局部 instruction 仍可能有分布偏移。** 需要用固定 canary 对比原始整句任务和短 segment。
3. **多视角取决于 client。** side/rear 不完整时，模型和高层都回退为 front-only。
4. **API 延迟决定规划频率。** 高频调用会增加实时性压力和费用，默认应保持低频。
5. **`sparse_replan` 依赖 dense history。** 普通 Habitat 单步请求不能假装拥有 Go2 式中间帧。
6. **STOP 需要当前证据。** 历史中曾经看到目标，不等于当前位姿已经满足停止条件。
7. **跨 episode memory 默认关闭。** 启用后必须监控相似指令之间的记忆污染。

## 附录：配图维护

生成时必须要求 imagegen 保留原图的六阶段结构、白底、配色、图标和缩略图，只做保守的
in-place edit。架构图提示词的核心约束是“h16 chunk 不结束 segment；本地 lifecycle 决定段边界；
low-policy STOP 只结束当前段；全局 STOP 必须经过 stop gate”。时序图提示词的核心约束是
“active segment 内多次 `/act` 绕过高层规划；只有 `SegmentOutcome` 或 pending ACK 回到 Stage 2；
pending 禁止运动且 API fallback 不能连接 stop gate”。

修改 segment scheduler 时，必须同时核对图中的以下合同：

1. h16 chunk 完成不等于 segment 完成；
2. `action_calls` 只统计真正下发物理动作的响应；
3. 已完成段 pending 时冻结运动，不能通过 API fallback 复活；
4. low-policy STOP 只结束当前 segment，全局 STOP 仍经过本地 stop gate；
5. 新 history profile 在高层规划后的同一次 `/act` 物化。
