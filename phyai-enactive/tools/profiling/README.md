# tools/profiling 目录说明

这里放性能 profiling 工具。

| 文件 | 用途 |
|---|---|
| `bench_sft_loader.py` | 从 SFT DataLoader 连续取批，记录 worker 到 rank 的等待分布、每秒样本数、来源和样本顺序。可用 `--consumer-ms` 模拟计算间隔。见[训练诊断](../../docs/training/diagnostics.md) |
| `profile_train_enactive.py` | 包装真实 `scripts/train_enactive.py` 训练路径，打开训练 step profiling |
| `profile_enactive_speed.py` | 真实 collated batch 的推理测速/Profiler trace，也保留训练日志分析 |
| `train_infra_profile_20260502.md` | 2026-05-02 单机 8 卡 layerwise action-flow 训练 infra profiling 报告 |

输出建议写到：

```text
outputs/profiling/
```

## 推理测速

将真实、已经 collate 的 CPU batch 保存为本地产物（`.pt`，可包含
`transformers.BatchFeature`），通过 Slurm GPU 节点运行：

```bash
uv run python tools/profiling/profile_enactive_speed.py \
  --checkpoint <checkpoint> \
  --batch <collated-batch.pt> \
  --output outputs/profiling/<run> \
  --warmup 5 --iterations 30 --inference-steps 5 --profile
```

`--checkpoint` 也可省略并使用 `ENACTIVE_PROFILE_MODEL_PATH`。脚本通过模型公开的
`forward_input_names` 和 `adapt_model_inputs(..., training=False)` 准备输入，不按模型
家族写分支；结构化 batch 会保留为 `BatchFeature`。预热、Profiler trace、正式计时
严格分开，正式计时使用固定 `initial_noise`，并写出：

- `benchmark.json`：输入 shape/dtype、git revision、`SLURM_JOB_ID`、wall/CUDA p50/p95、峰值显存；
- `output.pt`：最后一次 action 输出的 CPU 副本，供不同实现做数值对照；
- `trace/`：仅在传 `--profile` 时生成的 TensorBoard/PyTorch trace。

模型保留 checkpoint 参数精度，计算精度通过与 policy server 相同的
可选的 `--inference-runtime`（省略时使用 BF16 和 eager）和可选 `--compute-precision` 选择，
由 autocast 执行。batch 中的输入精度保持不变并记录在 JSON 中。首次调用单独记录为
`cold_call_ms`，包含延迟编译成本，不进入稳态分位数；即使 `--warmup 0` 也先执行这次调用。
计时范围仅为 GPU 上的 `get_action`，不含预处理、H2D、网络及动作解码，不能冒充服务端到端延迟。

`--compile-mode <mode>` 会调用模型的统一 inference runtime hook；action-flow 再把该选项
委派给 `configure_inference_compilation(mode)`。未实现对应 hook 时脚本会明确报错，避免静默
跳过编译。`torch.load(..., weights_only=False)` 仅用于用户指定的本地 collated 产物，
不要对不可信文件使用此工具。
