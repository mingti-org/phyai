# tools/data 目录说明

这里放数据集和数据管线相关工具。它们用于构建、检查、可视化或对齐进入 dataloader 前后的数据。

## 文件说明

| 文件 | 用途 |
|---|---|
| `compute_norm_stats.py` | 单数据集 norm-stats 底层/诊断工具；正式组合配置预热使用 `enactive data warmup-trajectory-stats` |
| `save_metadata.py` | `enactive metadata rebuild --config <Data> --model <Model> --output-dir <dir>`；通过统一 builder 和显式模型历史合同导出 metadata，训练会自动保存 checkpoint-local metadata |
| `benchmark_datasets.py` | 对比 `map execution` 和 `sharded trajectory` 的吞吐 |
| `verify_trajectory_pre_dataloader_alignment.py` | 验证两种 execution 在进入 dataloader 前的 schema 是否对齐 |
| `visualize_vln_ce_pipeline.py` | 可视化 VLN-CE 数据 pipeline，辅助检查图像、动作和轨迹 |
| `plot_abs_trajectory_execution_comparison.py` | 画图比较 execution 之间 absolute trajectory 结果 |
| `plot_same_trajectory_representation_check.py` | 用同一轨迹检查 step-delta 与 chunk-anchor 重建的一致性 |
| `plot_pose_dataconfig_trajectories.py` | 根据 `sharded trajectory` data config 绘制 pose-only 数据集的 history/future 轨迹 |
| `visualize_trajectory_gif.py` | 读取 LeRobot/sharded trajectory episode，生成第一视角 + top-down 轨迹 GIF |
| `plot_vln_ce_dyaw_distribution.py` | 绘制 VLN-CE 当前 pipeline 的 yaw 分布 |
| `analyze_gt_yaw_resampling.py` | 分析 GT yaw 插值/重采样方式对分布的影响 |
| `analyze_trajectory_length_distribution.py` | 统计训练数据轨迹长度分布 |
| `analyze_closed_loop_data_distribution.py` | 按 closed-loop 理想窗口类型审计 data config，区分 pose proxy 和需要元数据的类别 |
| `curate_elite_trajectory_dataset.py` | 从大规模 mixed data config 中筛出高价值 episode 子集，物化为标准 `sharded trajectory` 目录和训练 YAML |
| `visualize_training_spike_samples.py` | 从训练 spike / low-clip hard-batch dump 反查具体样本，画出 understander 输入帧、当前多视角、目标轨迹和 action 通道 |
| `archive_training_spike_visualizations.py` | 把滚动 `training_diagnostics/spikes/step_*` 批量可视化并归档到稳定目录，避免旧 spike 被队列淘汰后图片丢失 |
| `annotate_cot_summary_progress.py` | 一次性物化 progress-style `extra.cot_summary` 标签，输出新的 LeRobot/gr00t 数据目录 |
| `annotate_cot2_qwen_style.py` | 按 Qwen-RobotNav 论文式流程为 selected navigation samples 生成四段式 reasoning 和 4 个 QA supervision；默认输出 JSONL sidecar，`--apply` 才写回 parquet |
| `materialize_cot2_column.py` | 在现有 LeRobot/Enactive 数据集里新增/清空并列 `extra.cot2` 列，或从 JSONL sidecar 导入结构化 CoT；不要用旧 `extra.cot` 初始化正式 cot2 标注 |
| `materialize_rotation_primitives.py` | 一次性抽取/物化 rotation primitive bootstrap 数据集 |
| `inject_lerobot_prompt.py` | 对单任务 LeRobot v3 数据集原子更新 prompt，并校验 `task_index` 与 episode 映射 |
| `relabel_arx_gripper_closure.py` | 为 AC One 原始位置数据的推断夹持阶段生成闭合夹爪标签，另存副本并更新统计 |

## AC One 夹爪标签重标

```bash
uv run python tools/data/relabel_arx_gripper_closure.py \
  --source datasets/ac_one_original \
  --output datasets/ac_one_closed_targets
```

此离线工具只适用于 AC One 的原始物理位置约定：14 维依次为左臂六关节、左夹爪、
右臂六关节、右夹爪，单位为弧度，负夹爪值表示张开，`0` 是闭合目标。有意义的轴名
必须把左右夹爪标在第 6、13 维；未命名导出需要先按源数据标定确认，不能据 14 维形状
推断任意机器人的闭合方向。状态和动作列支持 FP32、FP64，并保留各列原始 dtype。

工具从位置轨迹启发式识别闭合／夹持区间，仅替换 `action` 和存在时 `action_eef` 的
两个夹爪目标（`--close-target` 默认 `0`）。观测、其他动作维度和释放区间保持原值；
全局与 episode 统计只更新夹爪维度。新目录独立复制全部数据和视频，需要额外一份存储，
校验完成后才发布；源文件 SHA256、修改区间和参数记录在 `gripper_relabel_manifest.json`。

推断区间不是人工抓取标注，闭合位置目标不等于夹力。须检查修改区间并在新数据上训练，
此操作不会修改既有 checkpoint。

## enactive norm-stats cache

`sharded trajectory` norm stats 是 post-transform 产物，不能只用 action shape 判断是否可复用。
新 stats JSON 携带版本化 contract，其 hash 覆盖：

- `trajectory_representation` 和最终 `action_horizon`。
- 每个 source 的 `dataset_type` 和 `key_action_horizon`。
- canonical 是否启用、解析后的 target path length（例如 1.5 m）和 `decel_zone_m`。
- stats pipeline version、transform / algorithm 配置以及采样上限。
- 由 `meta/info.json` 和 `meta/episodes.jsonl` 内容构建的 source identity。

这些字段中任意一项改变都会生成新 contract digest。无 contract 的历史
`enactive_norm_stats.json` 仍可被底层 loader 解析，但不会通过新训练 pipeline 的
cache 校验。

不要在共享数据目录中批量覆盖 stats。按完整 data config 把所有 enactive entries
预热到独立 cache：

```bash
enactive data warmup-trajectory-stats \
  scripts/configs/data/mixed__maximal_upload_n1_dataengine_realworld_vqa_cot2__h16.yaml \
  --cache-dir datasets/.cache/enactive_norm_stats/maximal_mixed_h16_decel15 \
  --audit-dir outputs/data/norm_stats/maximal_mixed_h16_decel15/audit \
  --workers 32 \
  --max-steps 0 \
  --expected-datasets 231
```

`--max-steps 0` 表示全量扫描；有限步数适合 smoke，但会产生不同的 contract。
`--audit-dir` 中的 `manifest.json` 留存逐 source contract/count 检查，`summary.json`
汇总合并 yaw q01/q99、逐 horizon 分布和 PointNav 异常 count，
`merged_enactive_norm_stats.json` 保存审计用合并 stats。应在长训前检查数据集
数量与失败项。builder 逐 source 校验 contract/count 后，会生成 compact merged runtime
stats；训练只加载该小文件，不常驻所有 histogram。多节点只由 global rank 0 扫描 source
identity，并把 compact 文件/ready manifest 发布到共享训练 `output_dir`；4.1G source cache
不要求跨节点共享。通过 `ENACTIVE_NORM_STATS_CACHE_DIR` 指定 rank0 可读的 `--cache-dir`。

`compute_norm_stats.py` / `enactive data stats` 不解析完整 mixed config，它的单数据集输出不携带
当前 config 的版本化 contract，不能直接作为新训练的显式
`datasets[].norm_stats_path`。

如果 data config 中显式设置 `datasets[].norm_stats_path`，该文件必须已存在且 contract
与当前 source/pipeline 完全匹配。校验失败时 warmup 和训练均 fail-closed，不会覆写
显式路径。

## elite sharded trajectory 筛选

`curate_elite_trajectory_dataset.py` 用 episode 级指标从当前大混合数据配置中筛选精华子集。默认排除 DataEngine、VQA、`map execution`/N1，以及不满足 7D pose/action + `video.front` 的 enactive-incompatible 数据；输出是 symlink payload + 重写 meta 的标准 `sharded trajectory` 目录。

筛选标准综合四类信号：

| 信号 | 用途 |
|---|---|
| quality gate | 去掉太短、低运动、长期静止、状态非有限值或 step jump 明显异常的 episode |
| 轨迹丰富度 | 偏好有足够路径长度、转向、强转向、垂直变化的 episode，避免 200h 被直行段占满 |
| 指令/视觉/视角多样性 | 对重复 instruction signature、视觉统计 bucket、单一 motion bucket 加 cap；多视角 episode 得分更高 |
| 旧训练 loss prior | 读取 `training_diagnostics/metrics_rank0.jsonl` 和 spike dump，只把 FM/action hard case 作为难例先验，不直接按 total loss 选，避免 LM loss spike 误导 |

先 dry-run 看报告：

```bash
uv run python tools/data/curate_elite_trajectory_dataset.py \
  --target-hours 200 \
  --workers 16 \
  --report-dir outputs/data_generation/data_curation/elite200h_enactive
```

确认 `group_summary.csv`、`source_family_summary.csv`、`motion_summary.csv`、`selected_manifest.jsonl` 后再物化：

```bash
uv run python tools/data/curate_elite_trajectory_dataset.py \
  --target-hours 200 \
  --workers 16 \
  --apply --force
```

默认输出：

```text
datasets/curated/elite200h_enactive/
scripts/configs/data/mixed__curated_elite200h_enactive__h16.yaml
outputs/data_generation/data_curation/elite200h_enactive/
```

子集不会复制旧的 `enactive_norm_stats*.json` 或 `traj_stats.json`。长训前应对 curated
subset 运行上述 `warmup-trajectory-stats --max-steps 0`，在独立 cache 生成并审计完整
contract，避免把大规模全量统计延迟到多卡训练首次启动。

## extra.cot2 标注流程

`extra.cot2` 是并列于 `extra.cot` 的结构化 reasoning target。正式标注时不要从旧 `extra.cot` 复制；推荐流程：

```bash
# 1. 先清空/确认 extra.cot2 为空
uv run python tools/data/materialize_cot2_column.py \
  --config scripts/configs/data/enactive__upload_all_vln_ce+ovon_cot2__h16.yaml \
  --empty --overwrite --apply

# 2. 用 OpenAI-compatible 多模态 API 生成论文式看图标注，先小样本 smoke。
# --api-video-keys auto 会从 meta/info.json 自动选择单目或 front/right/rear/left 四视角。
OPENAI_API_KEY=... uv run python tools/data/annotate_cot2_qwen_style.py \
  --api-model gpt-4o-mini \
  --config scripts/configs/data/enactive__upload_all_vln_ce+ovon_cot2__h16.yaml \
  --output-jsonl outputs/data_generation/cot2/probes/cot2_qwen_style_api_smoke.jsonl \
  --qa-output-jsonl outputs/data_generation/cot2/probes/cot2_qwen_style_api_smoke_qa.jsonl \
  --max-files-per-dataset 1 --max-rows-per-file 2 --workers 1

# 3. 质量确认后再写回 extra.cot2
uv run python tools/data/annotate_cot2_qwen_style.py \
  --config scripts/configs/data/enactive__upload_all_vln_ce+ovon_cot2__h16.yaml \
  --output-jsonl outputs/data_generation/cot2/runs/cot2_qwen_style_full.jsonl \
  --qa-output-jsonl outputs/data_generation/cot2/runs/cot2_qwen_style_full_qa.jsonl \
  --overwrite --apply
```

`annotate_cot2_qwen_style.py` 的关键语义：

| 参数/输出 | 说明 |
|---|---|
| selected samples | 默认只标注论文式关键点：start、final、dominant action category 发生变化的 transition points |
| VLM 输入 | 把历史 front 帧、当前单目或四视角图、instruction、GT action label、trajectory stats 发给多模态 API |
| `--api-video-keys auto` | 默认；从 `meta/info.json.features` 自动发现视角。单目数据只用 `video.front`，四视角数据用 `video.front/right/rear/left` |
| `--trajectory-horizon 8` | 按未来 8 步计算 endpoint、path length、yaw change，并分类成 14 类 action label；比论文式 forward-with-turn 多保留 large turn，避免大转角被压成 medium |
| `--min-transition-gap 4` | dominant transition 去抖；两个 transition 间隔太近时只保留前一个 |
| strict quality | 默认严格；API 返回缺字段、action/stop 与 teacher 不一致或描述不存在视角时直接报错。`--no-strict-quality` 只会跳过坏样本，不写 rule fallback |
| `--qa-output-jsonl` | 把每个样本额外拆成 4 条 QA supervision：history、scene analysis、instruction progress、action reasoning |
| `--row-indices` | 只用于人工抽查指定 row；正式默认使用 selected samples |

`extra.cot2` 默认生成格式为：

```text
History: ...
Scene Analysis: ...
Instruction Progress: ...
Action Reasoning: ...
Action Label: ...
Stop: yes/no
```

sidecar JSONL 每条样本还包含：

- `observation_meta`：当前是 `single_view` / `four_view`、用了哪些 `video.*` key、历史帧 index。
- `trajectory_stats`：未来 horizon 的 endpoint、path length、yaw change、progress ratio。
- `quality`：API 标注是否通过质量检查，以及失败原因。
- `qa_supervision`：四个独立 QA target。这个文件目前用于抽查或后续单独接 QA 数据流，现有训练只会读取 `extra.cot2`。

论文式流程不会给每一帧都填 `extra.cot2`。未选中的普通轨迹点应继续作为 action/future-token 数据训练；如果训练配置切到 `cot_source_key: extra.cot2`，需要让空 `extra.cot2` 样本跳过 COT/QA LM loss，不能把空字符串当 reasoning 监督。

## 放置边界

`tools/data/` 可以放数据统计、数据审计、一次性物化脚本和手动回填工具。稳定训练入口不应依赖这里的脚本；训练只读取已经物化好的数据目录和 `scripts/configs/data/*.yaml`。

不要在 `scripts/` 下新增数据物化工具。`scripts/` 只保留用户会长期直接运行的稳定训练/评估入口和 YAML 配置。

## 训练 spike 图归档

`training_diagnostics/spikes/step_*` 是滚动队列，达到 `train_diagnostics_max_spike_dumps` 后新 spike 会删除最旧目录。监控训练时，如果要后续人工翻看 spike 样本图，不要只依赖 `spikes/` 原目录，应该把当前保留的 dump 归档到稳定目录：

```bash
uv run python tools/data/archive_training_spike_visualizations.py \
  --training-output-dir output/<run-name> \
  --archive-dir outputs/training_analysis/training_spike_visualizations/<run-name> \
  --model-config output/<run-name>/config.json \
  --latest 50 \
  --top-k 10 \
  --force
```

输出：

```text
outputs/training_analysis/training_spike_visualizations/<run-name>/index.md
outputs/training_analysis/training_spike_visualizations/<run-name>/manifest.json
outputs/training_analysis/training_spike_visualizations/<run-name>/spikes/step_*/sample_*.png
```

默认只保留有明确 loss-side `spike_reason` 的样本图；图标题第二行和文件名都会写出原因，例如 `AUX_ABS_SPIKE`、`AUX_ABS_DOMINANT`、`FM_REL_HIGH`。`HIGH_LATERAL`、`TURN_GT_30DEG` 这类几何标签只作为补充解释，不能单独让样本进入 spike archive。没有明确异常原因的普通候选样本会被丢弃，不应该出现在 `training_spike_visualizations/<run-name>/spikes/` 里。

`--top-k 10` 是先从 local batch 中挑最多 10 个候选，再过滤成真正有原因的 spike 样本，不表示最终一定保存 10 张。`--sort-by both` 默认优先覆盖 aux abs 和 FM rel hard samples。若旧归档目录里已经混入普通样本，用 `--reset-archive --force` 重建。正常样本对照图请输出到单独 comparison 目录，或显式使用 `--no-require-sample-reason`，不要和 spike archive 混放。长时间监控可以用 `--watch --interval-seconds 300` 周期归档，但不要在训练核心进程里同步画图。

## metadata 约定

新训练不再使用 `scripts/metadatas/`。训练脚本会把 metadata 保存到模型目录或 checkpoint 目录：

```text
<model_or_checkpoint>/vla_metadata.json
<model_or_checkpoint>/checkpoint_manifest.json
<model_or_checkpoint>/normalization.json
```

数据配置属于外部实验输入，不保存进 checkpoint。重建 metadata 时必须同时显式提供数据配置，
且只生成上述中立 sidecar，不能回填数据集 YAML 或来源路径。

Spike visualization and archive commands require `--model-config` pointing to the run’s resolved Model YAML or checkpoint `config.json`. They read `visual_memory.history` for the temporal frame count and sampler; `--understander-frames` and Data-owned history sampling are not accepted. Reconstructed images follow that recipe; stochastic sampling without recorded frame indices does not prove the exact training draw.
