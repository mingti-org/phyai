# 人工接管与 Rollout 采集

Cobot 复用现有的 online client、policy server 和 robot worker，在操作员于策略控制与主臂控制之间交替切换的过程中录制完整 episode。录制器在纠偏期间保持持续开启。成功/失败标签仅用于结束当前 episode，不会重置或复位机械臂。

## 选择控制权归属

| 机器人拓扑 | 最终控制权归属 | Enactive 接口 |
| --- | --- | --- |
| 带标定主臂输入的直连 Cobot | Enactive worker | Online client dashboard 接管 |
| 现有 `cobot.sync` 部署 | 外部 sync 控制器 | RLT gateway 观测分段与转发回显 |

上述两种拓扑不能共享最终控制权。同一份机器人 YAML 不能同时启用 `intervention` 和 `controller.kind: cobot_sync`。外部控制器配置永远不会启动驱动、使能硬件、重置机械臂或发送竞争性的 hold 命令。其 RLT 工作流见 [表征学习与 Cobot 训练](../training/rlt.md#cobot-controller-ownership)。当普通 online client 使用该外部配置时，失去控制权会以 `control_cancelled` 结束当前策略会话，并丢弃待执行的 RTC 预测与重叠部分；操作员必须重新确认控制权以启动新一轮运行。连续的外部交接与最新观测恢复由 RLT 环境负责。

## 直接接管与采集

使用包含显式 `intervention` 映射的 Cobot 机器人 YAML，以下七个字段均为必填项：

| 字段 | 含义 |
| --- | --- |
| `master_state_topics` | 分别对应 `left` 和 `right` 的独立只读 ROS topic，不得与命令或从臂反馈 topic 重合。 |
| `master_scale`、`master_offset` | 14 个标定值，用于将主臂测量值映射为机器人目标值。 |
| `max_alignment_delta` | 14 个正值上限，用于校验从实测从臂位姿切入人工控制时的对齐偏差。 |
| `max_stop_velocity` | 14 个正值反馈速度上限，用于确认交接时机械臂已停止运动。 |
| `max_master_age_s` | 主臂输入允许的最大时间延迟（正值，单位：秒）。 |
| `handover_timeout_s` | 确认控制权交接的超时上限（正值，单位：秒）。 |

关节维度使用弧度（rad），夹爪使用米（m）。由于标定后的目标值已包含偏移量，`control.command_offsets` 必须为零。worker 会在运行时检查命令 topic 的实际 publisher 归属。

```bash
enactive online client --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --env-config /path/to/calibrated-robot.yaml \
  --action-chunking sync --collect-rollout --human-intervention \
  --rollout-dir outputs/cobot/raw --dashboard-port 8080
```

运动控制遵循普通 client 现有的使能与确认流程。`--disable-motion` 不能用于采集真机 rollout。开启采集会自动启用 dashboard。直接接管实现目前要求使用同步 chunk（`--action-chunking sync`），以确保每次执行都受当前控制代次（control generation）隔离。

现有 ROS worker 会调用配置的采集服务，且仅在请求采集时才导入录制器的 `data_msgs` SDK。默认服务为 `/data_tools_dataCapture/capture_service`，可通过 `--rollout-capture-service` 和 `--rollout-capture-timeout` 适配已安装的录制器。输出目录必须同时对该录制器和负责读取落盘文件的 client 可见。未指定 `--rollout-dir` 时，client 默认将原始采集数据保存在 `outputs/rollout_raw`。

接管发生时，worker 会立即吊销上一控制代次、中断待执行的动作，并确认收到最新的停止反馈后再接受新的控制源。人工输入必须新鲜、已对齐且在常规运动限位范围内。交还策略控制权时会获取新的观测，并清空模型记忆、视觉历史以及任何待执行的动作重叠。来自旧代次的迟到观测、预测结果和执行回执均无法重新打开控制权。

共享的 `/policy_context` 端点携带与 `/act` 相同的 `assignment_id`、`env_id`、`episode_id` 和 `client_session_id`，外加单调递增的 `control_epoch` 以及 `operation: invalidate` 或 `reset_for_resume`，不会创建第二个策略会话。`/episode_end` 保持现有的身份与幂等性合同。

## 原始产物与有效性

采集目录包含录制器生成的相机/关节数据流与统计信息，以及 client 拥有的 `rollout_meta.json`、`control_events.jsonl` 和 `outcome.json`。控制事件完整记录序号、epoch、控制权归属与时间戳。每个新 episode 拥有全新的运行时身份和未使用的原始目录；episode 内的纠偏沿用同一身份。

client 在保留成功/失败标签之前，要求录制器正常停止、时长统计可读，且相机与从臂反馈的时间戳覆盖完整。覆盖缺失、停止失败或产物写入失败都会使该 episode 判为无效。`--rollout-sensor-tail-tolerance` 控制最后一个传感器样本到停止请求之间允许的最大时间差，默认值为 1 秒。端点覆盖检查不能证明流内部的每个时间间隔均无缺失。

这些原始产物保留了策略与人工控制之间的边界，但不会自动写入导航 DAgger replay 或 RLT critic replay。离线转换必须将录制的观测与实际执行的命令及控制权归属对齐；模型请求的 chunk 本身不能作为已执行的证据。

CPU 测试使用脚本化的机器人输入覆盖了控制交接、取消竞态、现有 HTTP 服务、连续采集与无效录制场景；GPU 测试覆盖了 actor 更新与 checkpoint 恢复。原生 ROS、CAN、相机时序以及真机任务表现需要在配置好的实体机器人上另行验证。
