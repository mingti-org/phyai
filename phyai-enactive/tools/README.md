# tools 目录说明

`tools/` 放离线分析工具与仓库合同检查（`tools/ci/`），不放训练、评估或服务的正式入口。正式入口归 `scripts/` 与 `enactive/`（Habitat client 在 `benchmarks/Habitat-Navigation-Benchmark/scripts/eval/eval_main.py`）：

- `scripts/entrypoints/train/train_enactive.sh` / `train_enactive.py` / `watchdog_train.sh`
- `scripts/entrypoints/train/train_conditioned_generator.sh` / `train_conditioned_generator.py`
- `scripts/entrypoints/eval/eval_trained_data.py` / `policy_server_eval.sh`
- `enactive/runtime/inference/server.py`

## 放置规则

| 子目录 | 用途 |
|---|---|
| `ci/` | 提交的 pytest 仓库合同与回归测试 |
| `action_tokenizer/` | action tokenizer 资产生成与诊断工具（如 PI-FAST BPE 词表训练） |
| `analysis/` | 通用实验指标与结果分析脚本 |
| `checkpoint/` | checkpoint schema 显式迁移（如 `migrate_artifact_schema.py`） |
| `conditioned/` / `dreamzero/` / `opendm/` / `openpi/` / `psi0/` | 外部公开权重离线下载、转换与 parity 验证 |
| `dagger/` | DAgger 数据整理与回放辅助工具 |
| `data/` | 数据集、metadata、归一化统计、backend 对齐、轨迹插值等数据管线工具 |
| `debug/` / `smoke/` | 人工调试与快速 smoke 验证脚本 |
| `eval/` | 非正式评估辅助工具 |
| `model_interpretability/` | 模型可解释性和行为分析：attention、视觉依赖、因果 probe、token 信息流 |
| `profiling/` | 训练或推理性能 profiling 工具 |
| `realworld_data_collection/` | 真机数据采集与上传脚本 |
| `rl/` | RL 离线辅助与诊断脚本 |
| `training_eval_diagnostics/` | 训练/eval 诊断、开训前置检查（`check_train_infer_contract.py`、`dump_collator_fingerprint.py`） |

## 运行约定

从项目根目录运行：

```bash
cd <repo>
uv run python tools/<category>/<script>.py --help
```

输出产物统一写到 `outputs/` 下对应子目录（`data/analysis`、`data_generation`、`model_analysis`、`training_analysis`、`eval/analysis`、`realworld/analysis`、`debug`、`profiling`），不写回 `tools/`。

## 依赖边界

允许 `tools/` 调用 `enactive/`；禁止 `enactive/` 或 `scripts/` 反向依赖 `tools/`。本机临时验证放被忽略的 `yrj_tests/`，需要长期自动验证的合同测试放 `tools/ci/`。
