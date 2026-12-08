# tools/training_eval_diagnostics 目录说明

这里放训练、checkpoint、eval 输出和闭环/开环差距诊断工具。它们不一定解释模型内部机制，重点是判断训练是否健康、指标为何退化、评估结果是否和数据/坐标约定一致。

## 文件

| 文件 | 用途 |
|---|---|
| `analyze_eval_results.py` | 早期 eval 结果统计：路径长度、成功率、误差分布 |
| `analyze_eval_compare_metrics.py` | 对比两次 detailed metrics 的 ADE/FDE/成功率 |
| `analyze_eval_compare_yaw.py` | 对比两次 eval 的 yaw 指标 |
| `analyze_eval_yaw_curvature.py` | 分析 yaw、曲率、转向错误 |
| `analyze_eval_geometry_buckets.py` | 几何失败桶分析 |
| `compare_eval_geometry_degradation.py` | 对比两个 metrics 文件的几何失败分布 |
| `analyze_open_loop_vs_habitat_gap.py` | open-loop 与 Habitat closed-loop gap 诊断 |
| `habitat_bridge_check.py` | 检查训练数据与 Habitat 运行时 pose/delta/yaw 约定 |
| `analyze_pi_loss.py` | Pi 训练 loss、grad norm、lr 曲线 |
| `check_pi_training_health.py` | Pi checkpoint 权重、gate、generator、梯度流健康检查 |
| `check_train_infer_contract.py` | 先验证 checkpoint，再按声明的在线合同检查动作维度、horizon、归一化和 prompt；必须提供 `--data-config` |
| `analyze_temporal_vit_weights.py` | video_vit checkpoint temporal 权重审计 |
| `analyze_data_audit_logs.py` | DDP data audit 日志分析 |
| `analyze_ckpt15k_deep.py` | 历史 checkpoint 深度分析工具 |

默认输出按用途写到 `outputs/data/analysis/`、`outputs/model_analysis/`、`outputs/training_analysis/` 或 `outputs/eval/analysis/`，也可以显式传入输出目录。
