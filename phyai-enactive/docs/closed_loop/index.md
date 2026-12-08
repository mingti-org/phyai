# 仿真与闭环数据

本章描述 policy 离开离线数据后，如何通过统一 client/server 合同连接 Habitat、MuJoCo、UE 或真实机器人，以及如何把闭环失败转成 DAgger 训练数据。模型加载和动作生成仍由 canonical policy server 所有；环境只负责 observation 与原生执行。

## 在线主链

```text
SimulatorClient / real-world client
  -> canonical HTTP observation
  -> shared policy server
  -> checkpoint-selected handler
  -> canonical action response
  -> client-side environment execution
  -> episode artifacts / optional DAgger records
```

所有 backend 共用一个 canonical policy HTTP 合同和 transport 实现。批量评测可启动多个 policy replica，每个 replica 加载一份模型，服务多个独立的环境 session。`--workers-per-gpu` 与`--policy-servers-per-gpu` 分别控制环境并发和模型副本数。simulator SDK 需要独立解释器时，
worker 只执行 native reset/render/step 和 benchmark 评分，不加载模型。

HM3D 和 OVON 在 `enactive/evaluation/online/result_ledger.py` 中共享有限轮次（finite-pass）与调度尝试记账。恢复后的失败尝试作为诊断历史保留，绝不计入指标均值。每个基准各自拥有原生结果校验、策略释放异常与指标分母；OVON 的类型化无效重置仍计入覆盖率，但不计入仅限有效回合的指标均值。

同步 action chunk 与 trained RTC 也复用这条主链。`--action-chunking auto` 由 Client 根据 checkpoint 的
trained prefix capability、handler 公布的模式和 backend 的 temporal-subchunk capability 协商，不读取任务合同名；
Server 始终返回完整 chunk，RTC 只让下一次推理与上一 chunk 的未执行时间片重叠。空间 lookahead backend 未声明
temporal commit 时保持同步。

`online_policy_contract` 只选择 navigation 或 manipulation handler，不参与 RTC capability 判断。backend 对动作做安全裁剪、重定时或量化时，必须先生成唯一 committed subchunk；该数组同时用于环境执行、artifact 和下一轮模型
prefix，不能从 server raw chunk 分别重算。

## 文档分工

| 文档 | 核心职责 |
|---|---|
| [在线部署](deployment.md) | GPU Server、独立网络通道和环境/机器人 Client 的通用三终端部署 |
| [ARX X5 与 AC One](arx.md) | 双臂 ROS2 配置、Dashboard 准备流程、动作执行与 LeRobot 数据合同 |
| [仿真接入](simulator.md) | simulator registry、client、wire observation/action、坐标与执行边界 |
| [HM3D ObjectNav](hm3d.md) | 原生依赖、相机、动作预算及动态评测 |
| [DAgger 数据采集](dagger.md) | teacher 选择、失败采集、canonical JSONL、replay 和训练数据导出 |
| [人工接管与 Rollout 采集](human_intervention.md) | Cobot 控制权归属、连续原始录制与操作员标签 |

DAgger 消费 simulator observation 和 policy output，但不拥有环境实现或模型 loader；simulator 也不决定 teacher、reward 或训练策略。

当前原生导航入口覆盖 Habitat VLN（含 prepared ScaleVLN 采集）、HM3D/OVON ObjectNav、
EVTBench tracking、UE NavBench 和 INSIGHT。INSIGHT 使用独立 Isaac interpreter，当前只支持`online insight` 普通评测，要求 High Policy 关闭；不提供 DAgger 或通用 `online client --backend insight`。

快照默认关闭；公开入口用 `--save-snapshots` 启用。调度完成以 native result、episode/session收尾确认和已提交 lease 为准，模型请求成功不等于 episode 完成。

## 运行前提

- checkpoint 已通过 open-loop 验证，并自包含模型与 action sidecar。
- inference runtime 只选择计算精度；参数精度由 checkpoint 恢复，不改变模型数学。
- client 显式选择 simulator/backend、任务 profile、server URL 和输出目录。
- RTC checkpoint 只有在 handler 能编码 prefix、backend 能提交 temporal action subchunk 时才异步；显式 `rtc` 不满足任一能力会快速失败。
- High Policy 如启用，使用独立严格 YAML；关闭时仍走同一个 handler。

推荐先读[配置体系](../configuration/index.md)理解 online 配置组合，再读[在线部署](deployment.md)建立
Server/Client 链路，最后按[仿真接入](simulator.md)检查具体环境合同。
