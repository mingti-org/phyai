# 新增仿真后端

本文面向开发者，说明如何把新的仿真器 / 在线环境接入 Enactive。稳定接口说明见 [../closed_loop/simulator.md](../closed_loop/simulator.md)。

## 目标边界

新增 simulator 时只应该改三类位置：

| 位置 | 作用 |
|---|---|
| `enactive/runtime/simulator/<name>.py` 或 `enactive/runtime/simulator/<name>/client.py` | 拥有原生 observation/执行的 `SimulatorClient`；只有 wire payload 不是 canonical 时才实现 `SimulatorAdapter` |
| `enactive/runtime/simulator/__init__.py` | 在唯一 client registry 注册 backend；需要 adapter 时也在这里注册一次 |
| 对应外部 benchmark 代码 | 需要外部环境进程时，只保留薄 bridge；不另建 policy server |

不应该把新 simulator 的私有 payload 解析写进 `enactive/data/dagger/`、模型代码或 trainer。

如果 simulator SDK、ROS 系统环境与 Enactive Python 环境冲突，参考 EVTBench/LIBERO/AGX Cobot 使用同目录的隔离 worker。worker只能拥有 native reset/render/step，`SimulatorClient` 仍拥有 canonical HTTP、episode lifecycle、指标和
artifacts；官方 submodule 保持原样。

## 新增 Client

简单后端在 `enactive/runtime/simulator/` 下新增文件。带独立 worker 或多个 profile 的后端按名称建包，将 client、worker 和 profile 放在同一目录；通过 `Path(__file__).with_name(...)` 定位同包脚本。单文件示例：

```text
enactive/runtime/simulator/isaac.py
```

实现 `SimulatorClient` 协议。它负责列出 episode、reset 原生环境、把 observation 变成 canonical wire payload，并执行 server 返回的 canonical action chunk：

```python
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClient


class IsaacSimulatorClient(SimulatorClient):
    name = "isaac"
    action_execution_semantics = ("canonical_relative_v1",)
    chunk_execute_horizon = 8

    def __init__(self, *, scene: str, **_):
        self.env = make_isaac_env(scene)
        self.spec = EpisodeSpec("", "")
        self.step_id = 0

    def episodes(self) -> list[EpisodeSpec]:
        return load_episode_specs(self.env)

    def reset(self, spec: EpisodeSpec) -> None:
        self.spec = spec
        self.step_id = 0
        self.env.reset(scene_id=spec.scene_id)

    def get_observation(self) -> dict:
        rgb = ...
        state_xyzyaw = ...
        return {
            "rgb": rgb,
            "state_xyzyaw": state_xyzyaw,
            "instruction": self.spec.instruction,
            "episode_id": self.spec.episode_id,
            "scene_id": self.spec.scene_id,
            "step_id": self.step_id,
        }

    def apply_actions(self, result: dict) -> None:
        chunk = validate_canonical_chunk(result)
        for native_action in canonical_chunk_to_isaac(
            chunk[: result["chunk_execute_horizon"]]
        ):
            self.env.step(native_action)
            self.step_id += 1

    def is_done(self) -> bool:
        return bool(self.env.is_done())

    def close(self) -> None:
        self.env.close()


def build_simulator_client(**kwargs) -> SimulatorClient:
    return IsaacSimulatorClient(**kwargs)
```

示例中的 `validate_canonical_chunk()` 和坐标转换需要由后端实现并测试；不要原样省略验证。若原生 SDK 阻塞，client 可以在自己的进程内调用它，不能阻塞 policy server 的 HTTP 事件循环。

默认 `SimulatorClientCapabilities.temporal_action_chunks=False`。只有 action chunk 的每一行都是等频、可独立提交的时间步，并且 backend 能安全执行任意连续子区间时，才把它设为 `True` 并实现/复用`commit_action_slice(...)` 与 `execute_committed_action_slice(...)`。前者必须先完成限位、裁剪和 action representation转换，并同时返回唯一的 canonical committed prefix；后者只能执行这份提交结果。空间路径采样点、一次 native
tick 内重定时的 lookahead 或离散轨迹规划不能声明该能力；否则 `--action-chunking auto` 会错误启用 RTC。
backend 不解释 `--rtc-strategy`，它只保证两种策略共享的 committed-prefix 执行合同。

## 对齐 Observation

`get_observation()` 必须输出标准字段：

| 字段 | 要求 |
|---|---|
| `rgb` | `HxWx3`、`uint8`、RGB 顺序、contiguous |
| `state_xyzyaw` | 与训练 action/state 约定一致的 `[x, y, z, yaw_deg]` |
| `instruction` | 当前导航任务文本 |
| `step_id` | 当前 episode 内步数，可用于 reset |
| `episode_id / scene_id` | 日志、样本、reset 定位 |
| `debug_output_path` | client 传入时优先使用，否则用 server fallback |
| `raw` | 保留原始 metrics，例如 collision、distance-to-goal、reference path |

不要在标准字段里塞 simulator 私有结构。私有字段放 `raw`。

## 对齐动作

新 adapter 必须使用 `action_transport="chunk"`、`supported_action_transports=("chunk",)`。policy server 核心只生成完整模型 chunk 和统一执行窗口（默认取 checkpoint Horizon 的一半），不按 simulator 名称选择动作语义；navigation client 负责 SE(2) 累积，manipulation client 负责 physical joint action 的原生执行。

所有 navigation simulator 必须执行训练时同一套 canonical relative action：累计 `dyaw` 旋转后续`dx/dy`，不能私自改成逐行位置相加。manipulation backend 则必须执行 checkpoint 声明的 physical joint
action representation，不能套用 SE(2) 规则。后端差异只应存在于 payload、坐标系转换和低层执行原语中。

adapter 还必须声明 `supports_oracle_goal: bool`。只有后端确实实现了`oracle_goal_*` 执行原语时才能设为 `True`；GT/oracle low policy 或`ENACTIVE_DAGGER_EXECUTE_CORRECTIONS=1` 遇到不支持的后端会在 server 启动时 fail-fast。不能让 client 静默忽略 oracle 字段，否则 server 相位机和真实执行会分叉。

即使 simulator 原生动作是离散的，也不能让 server adapter 把轨迹转换成原生 action id。当前 Habitat client 会在本地把 canonical chunk 重建成局部轨迹，再转换成 `0/1/2/3`。Habitat adapter 保留的 `action_transport="discrete"` 只是无 capability 旧 client 的迁移默认，并通过 `supported_action_transports=("chunk", "discrete")` 让新 client 协商 chunk；新后端不要复制这条兼容路径。

必须显式验证：

- forward 动作后 `state_xyzyaw[:2]` 的变化方向正确。
- left / right 动作和 `yaw_deg` 正负号与训练数据一致。
- 模型 yaw 正方向和可视化中的箭头一致。
- client 执行动作数受 `chunk_execute_horizon` 约束，single-step 时严格只执行一个原生 primitive。

对 Habitat 当前约定，action `2` 对应模型 yaw `+15°`。新 simulator 不要默认沿用这个符号，必须实测。

所有新 client 统一声明 `chunk` capability，并接收完整 schema-v2 action contract：`schema_version=2`、`continuous_action[action_horizon][valid_action_dim]`、`chunk_execute_horizon`、`execution_semantics` 等字段。不能把 h16/4D 的 navigation 形状硬编码到 manipulation backend。`chunk_execute_horizon` 只限制 client 本轮执行的窗口，不能截断模型 chunk。client 下一次请求还应通过 `executed_actions` 回报上一批实际执行的原生 primitive，供 DAgger、高层证据和日志使用。

`SimulatorActionPlan.wants_stop` 是 STOP 的唯一权威。连续后端不能通过空`discrete_actions` 推断 STOP，也不能让 `plan.extra` 覆盖 `stop`、chunk 或执行窗口。

navigation 连续后端的当前稳定合同固定为 `schema_version=2`、`action_horizon=16`、`valid_action_dim=4`、`execution_semantics=canonical_relative_v1`。普通闭环发送完整 `continuous_action[16][4]` 并设 `chunk_execute_horizon=8`；DAgger single-step 只把该字段设为 `1`。manipulation backend 则从 checkpoint/response 恢复 Horizon、有效关节维度和 `joint_action_v1`，不能复用 navigation 常量。`canonical_relative_v1` 用于明确固定的累计位姿语义，不是后端模式开关。

## 注册 Client 与 Adapter

只在 `enactive/runtime/simulator/__init__.py` 的 client registry 注册一次：

```python
_SIMULATOR_CLIENT_BUILDERS = {
    ...,
    "isaac": "enactive.runtime.simulator.isaac:build_simulator_client",
}
```

若 client 已发送 canonical observation，server 使用现有 `CanonicalAdapter`，不需要新增 adapter。只有旧系统必须发送 simulator-specific payload 时，才实现 `SimulatorAdapter` protocol，并在 `_SIMULATOR_ADAPTERS` 注册：

```python
_SIMULATOR_ADAPTERS = {
    ...,
    "isaac": "enactive.runtime.simulator.isaac:IsaacAdapter",
}
```

新 adapter 必须声明 `action_transport`、`supported_action_transports`、`discretizes`、`positive_yaw_action` 和 `supports_oracle_goal`，并实现 request 解析、reset 检测和 response 序列化。优先继承或组合 `CanonicalAdapter`，只覆盖确有差异的 payload 映射；不要复制整套 schema-v2 response。

运行时选择：

```bash
enactive online server <checkpoint>
enactive online client --backend isaac --server-url http://127.0.0.1:9998/act
```

默认 server 始终使用 canonical wire contract，不按 simulator 名称选择模型行为。CLI 与底层 client parser 共用 registry 导出的 `SIMULATOR_CLIENTS`，禁止再同步维护 choices。

## Client 侧约定

完整线协议（`/act` envelope、三种数组/图像编码、动作语义、响应扩展字段、`/reset`、client 职责清单）见 [../closed_loop/simulator.md](../closed_loop/simulator.md) 的「Server ↔ Simulator Client 线协议」一节，此处不重复。

当前 client 至少声明：

```json
{
  "client_capabilities": {
    "action_transports": ["chunk"],
    "execution_semantics": ["canonical_relative_v1"],
    "control_protocols": ["high_policy_replan_ack_v1"]
  }
}
```

client 必须先验证 `schema_version=2` 和固定 action contract，再用累计 yaw 旋转后续 `dx/dy` 并映射到本地控制器；不能对 `dx/dy` 做普通逐行 cumsum。执行后把实际 primitive 放进下一次 observation 的 `executed_actions`。`high_policy_replan_ack_v1` 要求 client 在纯控制响应时复用原 observation、回传非空 token，且不执行环境动作。

参考实现两份：

- Habitat：`Habitat-Navigation-Benchmark/internnav/evaluator/HTTPTrajectoryClient.py`（Python，json_numpy 编码）
- UE：`UE-Navigation-Benchmark/ue/Source/NavBenchHost/Private/NavBench/EnactiveEvalSimActionAdapter.cpp`（C++，base64 PNG 编码）

如果该 simulator 支持 DAgger correction，client 额外识别 `oracle_goal_*` 字段并用 sim 本地 planner 执行 rejoin，同时令 adapter 声明 `supports_oracle_goal=True`。不支持时保持 `False`，只运行普通推理或 collection-only DAgger；不得静默忽略 oracle。

## 冒烟测试（Smoke Test） {#smoke-test}

新增后端合入前至少做四个测试：

1. **解析测试**：构造一个最小 payload，确认 `parse_request()` 返回的 RGB/state/instruction 正确。
2. **动作合同测试**：验证完整 chunk 的 shape、坐标符号和 `chunk_execute_horizon` 前缀语义；原生离散后端还要在 client 中实测 forward/left/right 对 state/yaw 的影响。
3. **reset 测试**：切换 episode 或 step 回到 0，确认 online history 会 reset。
4. **snapshot 测试**：确认 server snapshot 写到 client output 目录。

声明 `temporal_action_chunks=True` 时还必须覆盖：子区间不重放前序 action，`policy_call_complete=False/True` 的
backend 生命周期正确，模型收到的 prefix 与 backend 实际执行值逐元素一致，`auto` 能启用 RTC，显式 `rtc` 对不支持的 backend 快速失败，`--rtc-strategy trained-prefix|training-free` 不改变 backend 的 committed prefix 内容。

另加一条通用 response 测试：构造带冲突 `extra={"stop": ...}` 的`SimulatorActionPlan`，确认 adapter 返回的 STOP 和动作仍由 plan 权威字段决定。

如果要接 DAgger，再补：

5. **GT path 测试**：确认 `gt_path_error_m` 能计算。
6. **correction 测试**：触发一次 correction 后，`gt_path_error_m` 下降，`gt_progress_index` 前进。

## 文档更新

新增 simulator 后同步更新：

- [../closed_loop/simulator.md](../closed_loop/simulator.md)：新增后端的坐标和动作约定。
- [code_map.md](./code_map.md)：如果新增稳定入口或工具，补代码入口。
- 对应 eval 文档：如果需要新的 client 启动方式，写入 `training/` 或 `closed_loop/` 下的稳定文档。

还要为 registry、坐标、capability negotiation、reset 和最小 client loop 增加 `tools/ci/` contract test。若新增模块必须进入 wheel，同步 `.github/workflows/ci.yml` 的必备文件检查。
