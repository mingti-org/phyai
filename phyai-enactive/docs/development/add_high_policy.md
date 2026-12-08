# 新增 High Policy

High Policy 在低层 VLA 之外做稀疏决策，但不拥有 checkpoint 加载、HTTP server 或 simulator 执行。Enactive 有两个不同的任务 contract：导航输出路线提示或局部 waypoint，操作输出一个 VLA macro、解析 primitive 或完成信号。新增 provider 前必须先选择其中一个，不能做同时识别两种 payload 的“通用 planner”。

## 先选任务 Contract

| 任务 | Contract | Provider 目录 | 输出 |
|---|---|---|---|
| 导航 | `navigation/high_policy/contract.py` | `navigation/high_policy/<name>/` | `HighPolicyOutput` |
| 操作 | `manipulation/high_policy/contract.py` | `manipulation/high_policy/<name>/` | `ManipulationHighPolicyOutput` |

两条链共用 `enactive/runtime/inference/common/openai_responses.py` 等中立基础设施，但配置、输入状态和调度生命周期各自由任务域拥有。不要让导航 provider import 操作 handler，反之亦然。

## 导航 Provider 示例

导航 provider 至少实现 `reset()` 和 `plan()`：

```python
from enactive.runtime.inference.navigation.high_policy.contract import (
    HighPolicy,
    HighPolicyInput,
    HighPolicyOutput,
)


class FrontierHighPolicy(HighPolicy):
    name = "frontier"

    def reset(self) -> None:
        self._segment_id = 0

    def plan(self, planner_input: HighPolicyInput) -> HighPolicyOutput:
        self._segment_id += 1
        dx, dy, dyaw = choose_local_frontier(
            planner_input.rgb,
            planner_input.state_xyzyaw,
            planner_input.depth,
        )
        return HighPolicyOutput(
            enabled=True,
            local_waypoint_xyyaw=(dx, dy, dyaw),
            route_hint="Move toward the selected visible frontier.",
            confidence=0.8,
            segment_id=self._segment_id,
            evidence={"source": "frontier_map"},
        )
```

`local_waypoint_xyyaw` 使用低层策略的模型坐标；不能在这里输出 Habitat、UE 或其他 simulator 原生坐标。`reset()` 只清理 episode-local 状态，持久 memory 应有独立存储对象和显式写入开关。

### 配置与注册

1. 在 `navigation/high_policy/config.py` 新增严格 dataclass，例如 `FrontierConfig`，并作为 `HighPolicyConfig.frontier` 的字段。
2. 在 `HighPolicyConfig.from_mapping()` 读取 `frontier:` section。未知字段和错误类型必须由 `dataclass_from_mapping()` 在启动前拒绝。
3. 在 `navigation/high_policy/registry.py` 增加一个 builder；只有 registry 知道 provider 名称。
4. 如果 provider 支持 `segment` scheduler，在 registry 的 capability 函数中声明，不要在 handler 按名称判断。
5. 新增 `scripts/configs/high_policy/navigation__frontier.yaml`。

```yaml
provider: frontier

strict: true
scheduler: env_steps
every_n_env_steps: 20
instruction_mode: replace
prompt_style: mrr_instruction

frontier:
  max_candidates: 5
  min_confidence: 0.35
```

canonical 配置文件名必须是 `navigation__<provider>.yaml`。CI 会用 registry 枚举 provider，并要求每个导航 provider 都有对应 YAML。

## 操作 Provider 示例

操作 provider 每个 planner turn 只能提交一个语义动作：

```python
import threading

from enactive.runtime.inference.manipulation.high_policy.contract import (
    ManipulationHighPolicy,
    ManipulationHighPolicyInput,
    ManipulationHighPolicyOutput,
)


class RulePlannerHighPolicy(ManipulationHighPolicy):
    name = "rule_planner"

    def reset(self) -> None:
        self._round = 0

    def plan(
        self,
        planner_input: ManipulationHighPolicyInput,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ManipulationHighPolicyOutput:
        if cancel_event is not None and cancel_event.is_set():
            return ManipulationHighPolicyOutput.disabled("cancelled")
        self._round += 1
        return ManipulationHighPolicyOutput(
            enabled=True,
            action="vla_act",
            arguments={"prompt": planner_input.instruction, "max_chunks": 1},
            confidence=0.7,
            summary=f"round {self._round}: execute one low-policy chunk",
        )
```

有效动作由操作 contract 和 handler 共同约束。解析 primitive 必须来自 `supported_primitives`；provider 不能绕过 handler 直接控制 simulator。长时间外部调用必须检查 `cancel_event`，使断开的请求可以失效。

接入步骤与导航相同：在 `manipulation/high_policy/config.py` 增加 provider dataclass 和 section，在 `registry.py` 注册 builder，再新增 `scripts/configs/high_policy/manipulation__rule_planner.yaml`。

```yaml
provider: rule_planner

rule_planner:
  max_rounds: 12
  strict: true
```

## Agent 工具的组织

只有 provider 自己拥有工具协议。若 provider 是工具调用 Agent，建议采用下列内部边界：

| 文件 | 唯一职责 |
|---|---|
| `policy.py` | 编排一次 planner turn |
| `session.py` | 模型响应生命周期、重试、取消、流输出 |
| `prompt.py` | System Prompt 和工具 schema 的唯一 owner |
| `tools.py` | 工具 dispatch 与参数校验 |
| `perception.py` | 分割、mask、相机和反投影 |
| `execution.py` | grounding、primitive 和 VLA macro |
| `memory.py` | Task/Global Memory 的加载与持久化 |

工具名称、参数 schema、Prompt 说明和 dispatcher 必须成套修改并由测试逐项比对。任务专属 recipe 不得同时硬编码在 `policy.py`、Prompt 和 memory 中；通用 provider 只保留任务无关的工具语义。

## 启动与关闭

`--high-policy-config` 同时选择并配置 provider；不传该参数且不传 `--high-policy` 时，High Policy 关闭。CLI 会读取 checkpoint 的 `online_policy_contract`，自动把配置路由到导航或操作 server：

```bash
enactive online server outputs/checkpoint \
  --compute-precision bf16 \
  --high-policy-config scripts/configs/high_policy/navigation__frontier.yaml
```

临时关闭同一个配置中的 provider：

```bash
enactive online server outputs/checkpoint \
  --high-policy off \
  --high-policy-config scripts/configs/high_policy/navigation__frontier.yaml
```

`--high-policy` 只能覆盖为配置中的同一 provider 或 `off`，不能拿一份 provider A 的 YAML 启动 provider B。API key 不得写入 YAML；由专用环境变量或认证文件注入。

## 测试清单

至少覆盖：

1. registry 可以枚举和构造 provider，`off` 返回 `None`。
2. YAML 未知字段、错误 scalar 类型、inactive provider section 和内嵌 API key 会失败。
3. `reset()` 后不残留 episode-local 状态，允许保留只读 durable memory。
4. 输出满足任务 contract；导航坐标和操作 primitive 参数都做边界验证。
5. 外部响应超时、取消、重试耗尽和 replay 输入都得到确定结果。
6. agent 工具的 schema、Prompt 文本、dispatcher 和 operator event 一致。
7. 用真实 low-policy checkpoint 完成至少一个短 closed-loop case。

```bash
.venv/bin/python -m pytest -q \
  tools/ci/test_high_policy_contract.py \
  tools/ci/test_unified_server_contract.py \
  tools/ci/test_manipulation_harness_policy.py
```

最后同步[Agent 与高层策略](../architecture/high_policy/index.md)、对应导航/操作 provider 文档和 `agents/skills/`。外部参考仓库只能用于显式 parity、论文复现或 benchmark 对齐；正式 provider 不得通过源码 import、`PYTHONPATH`、subprocess、localhost endpoint 或固定 `../reference` 路径借用其实现。所需第三方库必须在`pyproject.toml` 声明，adapter、生命周期、配置和错误处理由 Enactive provider 自己拥有。
