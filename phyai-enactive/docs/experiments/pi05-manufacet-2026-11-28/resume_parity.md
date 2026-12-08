# π₀.₅ 三视角 FSDP 断点续训对照

2026 年 11 月 26 日在 `H800-node14`（4 张 H800）上验证了 π₀.₅ 在 FSDP1 `FULL_SHARD` 下的断点续训一致性。Slurm 作业 `20052` 运行连续训练基线与第 3 步恢复分支，作业 `20055` 从同一份初始权重独立重复连续训练；三条路径均运行至第 6 次 optimizer 更新（工作树 `HEAD 8aacdb7f9` 含本地改动）。

## 实验条件

- **数据与视角**：`cross_transfer_drawer/batch-20261123-000001/lerobot`（50 episodes，969,312 帧），仅映射 `spacecraft_overview`、`sarm_wrist_cam` 与 `capture_wrist_cam` 三路相机，H50，保留原始 20 维绝对关节目标；Prompt 采用三视角 π₀.₅ recipe（`context_mix.none=1.0`）。
- **分布式与精度**：4 卡 FSDP `FULL_SHARD`，BF16 计算，FP32 optimizer 与梯度归约，每卡微批次 `1`、梯度累积 `2`（全局 batch `8`），相同随机种子、总步数与学习率调度。
- **初始化与三路对照**：原始权重由官方 `pi05_base` 转换；`baseline` 在保存 `checkpoint-3` 后原地继续训练至第 6 步，`resume` 另起进程从同一个 `checkpoint-3` 恢复并训练至第 6 步，`control` 从同一初始权重重新跑完 6 步。

## 逐步 Loss 与状态核对

| Optimizer step | 首次连续训练 loss | 从第 3 步恢复 loss | 重复连续训练 loss |
|---:|---:|---:|---:|
| 4 | 0.1477 | 0.1477 | 0.1481 |
| 5 | 0.1033 | 0.1035 | 0.1029 |
| 6 | 0.1068 | 0.1064 | 0.1061 |

核对结果与边界：

- **第 4 步微批次与梯度**：rank 0 两个 microbatch 的 action loss 在连续组与恢复组逐位一致（`0.08855506032705307` 与 `0.13145524263381958`），全局梯度范数分别为 `2.2386510372161865` 与 `2.238779067993164`。
- **调度器、RNG 与 Adam 状态**：第 4–6 步学习率逐步相同；第 6 步的 scheduler 状态、各 rank 的 Python / NumPy / Torch CPU / CUDA RNG 状态一致；从 DCP optimizer 分片读取的全部 **813 个** Adam `step` 在分叉点均为 `3`，三组末步后均为 `6`。[Adam 分片探针（JSON）](data/resume-drawer-adam-probe.json)
- **数据汇总与合同检查**：rank 0 的 6 个 microbatch（每批 50 项 `diag/data/` 指标）全部一致；checkpoint 训练/推理合同检查 `5 PASS / 0 FAIL`（两项导航专属项跳过）。
- **数值差异边界**：抽查导出 action 输入/输出投影权重时最大绝对差为 `0.000244140625`；两次独立连续训练在第 1 步即因 FSDP/GPU 非确定性出现梯度范数差异，第 4–6 步恢复组相对首次连续训练的 loss 差值小于或等于两次独立连续训练之间的差值。本对照验证了训练进度、学习率、RNG 与 optimizer 状态接续，同时记录了常规非确定性 FSDP 下参数不保证逐位重现的实测边界。
