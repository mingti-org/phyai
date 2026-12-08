# 训练与评估

本章描述一组已通过校验的 model/data/runtime 配置如何进入共享 Trainer，产出可恢复 checkpoint，并经过训练诊断、open-loop、closed-loop 和在线 RL 验证。配置如何组合应先读[配置体系](../configuration/index.md)；本章不重复各配置文件的 scope。

## 主流程

```mermaid
flowchart LR
    A["Model + Data + Runtime（可选 Accelerate）"] --> B["配置联合校验"]
    B --> C["共享 VLACoTrainer"]
    C --> D["Checkpoint + Sidecars"]
    D --> E["训练诊断"]
    E --> F["Open-Loop 评估"]
    F --> G["Closed-Loop 评估"]
    G --> H["可选在线 RL：显式选择后端"]
    D -->|冻结 RLT Stage 1 策略| I["匹配 Data + 区间标注 + 离线 Actor-Critic Runtime"]
    I --> J["冻结特征缓存"]
    J --> K["拟合：同一完整 Model 的 rlt_head + 离线 Runtime + 冻结策略"]
    K --> L["可重载的 Actor-Critic 组件"]
```

训练 loss 降低只说明优化过程可运行，不能直接证明动作语义正确；open-loop 通过也不能替代 simulator 中的闭环成功率。因此各阶段是递进门槛，不是可以互换的报告方式。

## 文档分工

| 文档 | 回答什么 |
|---|---|
| [Pi0.5 微调](pi05_finetuning.md) | 如何组合 Model/Data/Runtime/Accelerate 微调 Pi0.5，并把产物交给统一部署主链；配套实测补充见 [ManuFacet 吞吐、优化消融、JAX 对齐与 FSDP 续训](../experiments/pi05-manufacet-2026-11-28/index.md) |
| [训练运行时](runtime.md) | batch、优化器、Prompt、Context Mix、trained RTC、保存/恢复和启动组合如何配置 |
| [损失与日志](losses.md) | action/LM/auxiliary loss 与常用日志字段的语义 |
| [训练诊断](diagnostics.md) | loss spike、grad norm、数据样本和 instrumentation 问题如何分类 |
| [评估体系](evaluation.md) | open-loop 与 closed-loop 的证据边界、固定样本和产物 |
| [Habitat 闭环评估](habitat_eval.md) | Habitat 指标、client/server 运行和 canary 口径 |
| [DROID 闭环仿真](droid_sim.md) | DROID 与 IsaacSim 的独立环境边界 |
| [在线强化学习](online_rl.md) | RLinf backend、reward、rollout 和在线训练生命周期 |
| [表征学习与 Actor-Critic 训练（RLT）](rlt.md) | Stage 1 组合 Model、Data 与 SFT Runtime 训练特征策略。Stage 2 冻结该策略，在环境交互中训练 Actor-Critic，或在审核示范上离线拟合 Actor 和双 Q。原版在线实验见 [Stage 2 RLT 耗时分解（2026-11-13）](../experiments/stage2-rlt-speed-breakdown-2026-11-13/index.md) |
| [分布式训练](distributed.md) | DDP/DeepSpeed/FSDP、多节点、checkpoint 与恢复安全 |

## 三个检查点

### 训练前

- `enactive config validate` 确认 SFT 的 Model/Data/Runtime/Accelerate 组合；离线拟合前用 `enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic` 检查完整 Stage 2 Model 的头声明与离线配方。也可只检查 Runtime；两种静态检查都不读取 checkpoint 或缓存。
- `enactive train --runtime RUNTIME --init CHECKPOINT --dry-run --print-cmd` 可确认 SFT 启动路径、GPU 拓扑和输出目录。在线作业用 `enactive train plan JOB` 预览计划。
- 数据 normalization 与 canonical action contract 已生成并可审计。

### 训练中

- loss、grad norm、样本 identity 和 tokenizer/Prompt 诊断同时成立。
- checkpoint 按 manifest-last 事务完整保存，resume 只接受完整 artifact。
- 多卡只由 rank 0 写公共产物，所有 rank 走一致 forward 路径。

### 训练后

- 先用固定样本 open-loop 检查 action 分布、方向和长度。
- trained RTC checkpoint 还要用同一数据分别跑 `--action-chunking sync` 与 `rtc`，验证连续样本状态链和前缀约束。
- 再运行固定 closed-loop canary，结合 Success、SPL、NE、OS-Success gap 和视频判断行为。
- 只有两类证据一致，才能把模型变化写成稳定结论。

## 常用入口

```bash
enactive config validate --model default --data default --runtime default
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
enactive eval data output/<run>/checkpoint-XXXX --output outputs/eval/<case>
enactive online habitat output/<run>/checkpoint-XXXX --out outputs/eval/<case>_habitat
```

命令参数见[CLI 参考](../cli.md)，动作与 Prompt 的输入合同见架构设计下的[模型输入、动作与上下文](../action_context/index.md)。
