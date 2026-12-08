# tools/debug 目录说明

这里放人工调试脚本。它们不一定适合自动测试，但仍有复用价值。

| 文件 | 用途 |
|---|---|
| `check_data_collator_batch.py` | 人工检查 VLA dataset + collator 输出 batch 的字段、padding 和 labels |
| `run_data_audit.sh` | 启动短训练并记录 data audit 日志，用于检查 DDP 多卡采样和图像有效性 |

如果某个调试脚本变成稳定正确性验证，应移动到 `tests/`。

