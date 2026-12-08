# 训练诊断

训练 loss 抖动时，不能只盯 `total_loss`。Enactive 的 VLA 训练现在支持一组低频诊断，用来把问题拆成四类：当前 batch 是什么数据、flow matching 在哪个切片上难、哪些模块梯度异常、尖刺来自哪些样本。

## 开启方式

在 train runtime 的 `runtime:` 段打开：

```yaml
runtime:
  train_diagnostics_enabled: true
  train_diagnostics_interval: 10
  train_diagnostics_norm_interval: 100
  train_diagnostics_spike_dump: true
  train_diagnostics_spike_threshold: 50.0
  train_diagnostics_spike_mad_k: 6.0
  train_diagnostics_clip_dump_threshold: 0.0
  train_diagnostics_log_mode: minimal
  train_diagnostics_write_full_metrics: true
  train_diagnostics_ddp_rank_metrics_enabled: true
```

默认不开启，避免旧实验被额外日志和 norm 统计影响。当前 `vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml` 已开启这组诊断。

这些环境变量可以临时覆盖 YAML：

| 环境变量 | 作用 |
| --- | --- |
| `ENACTIVE_TRAIN_DIAGNOSTICS=1` | 强制开启 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_INTERVAL=10` | batch / flow 诊断 micro-batch 间隔 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_NORM_INTERVAL=100` | 模块 norm 诊断 optimizer-step 间隔 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_THRESHOLD=50` | 绝对 loss 尖刺阈值 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_MAD_K=6` | rolling median + MAD 尖刺阈值 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_CLIP_DUMP_THRESHOLD=0.1` | 当估计 `grad_clip_scale_est` 小于等于该值时也写 hard-batch dump；`<=0` 关闭 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE=minimal` | 送入 `Trainer.log()` 的诊断粒度：`minimal`、`compact`、`full`、`none` |
| `ENACTIVE_TRAIN_DIAGNOSTICS_WRITE_FULL_METRICS=1` | 即使 log 是 compact，也把全量诊断写到 JSONL |
| `ENACTIVE_TRAIN_DIAGNOSTICS_DDP_RANK_METRICS=0` | 关闭 backward 后的跨 rank loss 聚合；rank0 本地 batch、flow、loss、grad 诊断仍保留 |
| `ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_METRICS=1` | 临时打开模型内科采样；可配合 `..._LAYER_INTERVAL`、`..._LAYER_MAX_MODULES`、`..._LAYER_RANK_MAX_DIM`、`..._LAYER_RANK_MAX_PARAMS` 控制开销 |

`train_diagnostics_ddp_rank_metrics_enabled: false` 适合显存已接近上限的训练：它避免在 backward 高水位处为诊断再发起 NCCL collective，但不关闭本地诊断、spike dump 或 JSONL。默认保持 `true`。

诊断配方还可以打开“模型内科”采样，用来发现 loss 尚未明显恶化前的激活/梯度退化：

```yaml
runtime:
  train_diagnostics_layer_metrics_enabled: true
  train_diagnostics_layer_metrics_interval: 100
  train_diagnostics_layer_metrics_max_modules: 64
  train_diagnostics_layer_rank_max_dim: 256
  train_diagnostics_layer_rank_max_params: 32
```

它只给有限数量的 Linear/Norm 模块安装惰性 hook，在命中的诊断 forward 才记录输入/输出的`min/max/mean/abs_mean/zero_frac`，并对采样矩阵给出数值秩和秩占最小维度的比例；每个 norm诊断间隔还会记录梯度的 `min/max/mean_abs/zero_frac`，以及有限数量二维参数矩阵的数值秩。指标写入 `diag/layer/*`、`diag/grad_stats/*`、`diag/rank/*`，并把激活的全局 min/max/abs_mean/zero_frac和最小/平均 rank ratio 汇总为 `diag/activation_stats/*`，因此 minimal dashboard 也能看到整体变化。这些是采样诊断，不是完整张量的精确秩；应观察同一配方的趋势和突变，不能把单一绝对阈值当成模型好坏。Residual相加通常不是独立 module，因此通用 hook 只能覆盖其所在 Linear/Norm 的输入输出，不能声称已经测得每个残差加法的前后值。大模型或显存紧张时可把该开关关闭，避免矩阵秩估计带来额外同步和计算。

当模型峰值后 PyTorch cache 会挤占 Trainer 日志/保存 collective 的 NCCL workspace 时，可在 runtime 设置 `empty_cuda_cache_before_log: true`。它只在 `should_log`、`should_save` 或 `should_evaluate` 边界释放未使用的缓存块，不会每个训练 step 调用 `empty_cache()`。

`batch_memory_budget_max_padded_input_tokens` 是可选的单样本文本长度硬限制，`0` 表示关闭。若已经使用能覆盖 padding、视觉 grid 和 batch size 的 `batch_memory_budget_max_cost`，不要再设置过紧的 padded-token 上限；当最长样本受 `batch_memory_budget_min_action_samples` 保护时，硬上限会按设计 fail fast，而不是静默丢掉必要的 action 监督。

代码入口：

| 功能 | 位置 |
| --- | --- |
| 诊断汇总和 spike dump | `enactive/training/sft/diagnostics.py` |
| trainer 调用点 | `enactive/training/sft/vla_trainer.py` |
| flow matching per-sample/per-horizon/per-dim 张量 | `enactive/modeling/models/common/flow_matching_loss.py` |
| 数据来源元信息 | `enactive/data/trajectory/sharded/dataset.py`、`enactive/data/trajectory/map/dataset.py` |
| batch 保留 `sample_meta` | `enactive/training/sft/vla_collator.py` |

## 训练前窗口分布审计

如果问题是“数据是不是太单调”“h16/2m 窗口里转向是否够多”“closed-loop 直走是不是标签分布导致”，先跑离线窗口分布审计，再看训练 JSONL：

```bash
enactive data window16-distribution scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --output-dir outputs/data/analysis/training_window16_distribution/current_vln_ovon_h16_sample2048 \
  --samples-per-dataset 2048 \
  --workers 8
```

等价底层工具：

```bash
uv run python tools/data/analyze_training_window16_distribution.py \
  --config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --output-dir outputs/data/analysis/training_window16_distribution/current_vln_ovon_h16_sample2048 \
  --samples-per-dataset 2048 \
  --workers 8
```

大数据集要做更准的审计时，用 stride 降低完整扫描成本：

```bash
enactive data window16-distribution scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --output-dir outputs/data/analysis/training_window16_distribution/current_vln_ovon_h16_exhaustive_s10 \
  --exhaustive \
  --stride 10 \
  --workers 8
```

输出目录里先看：

| 文件 | 主要用途 |
| --- | --- |
| `summary.md` | 总结路径长度、straight/turn-rich、左右转、static 等核心结论 |
| `08_turn_richness_bars.png` | h16 和前 3 步的转向比例，判断是否只会直走 |
| `09_turn_sign_balance.png` | 左右转是否平衡，判断 turn sign bias |
| `04_cumulative_16point_quantiles.png` | 16 个未来点的累计 x/y/yaw 分布，判断窗口是否符合 `traj_align_length_m` |
| `05_endpoint_xy_scatter.png` | 终点云，判断 endpoint 是否集中在正前方或异常发散 |
| `12_dataset_metric_heatmap.png` | 按 dataset entry 定位特别直、特别转、static 过高的来源 |
| `dataset_summary.csv` / `source_family_summary.csv` | 机器可读的 source/family 统计 |
| `sample_metrics.csv` / `trajectory_window_samples.npz` | 进一步抽样复查或自定义画图 |

常用判断：

| 现象 | 含义 |
| --- | --- |
| `path_len_m` q50/q95 接近 `traj_align_length_m` | h16 标签长度和配置基本一致 |
| `straight_like_frac` 高于约 45%-50% | 直行偏置风险高，closed-loop 可能学成保守前进 |
| `first3_turn_gt5_frac` 低于约 10% | 起步转向监督弱，即使 h16 后面有转，在线执行第一步也可能直走 |
| 左右 peak turn 比例差很多 | turn sign bias，闭环可能偏向一侧 |
| 某个 source family 很直且有效样本数过大 | 优先降低该 source 的 `sample_fraction` 或采集 turn-rich/recovery，而不是先改优化器；`sampling_weight` 已退休 |
| `static_frac` 高 | 可能有 padding、near-goal/stop-like 或 pose 重复窗口，需要区分合理 stop 和数据问题 |

这个工具当前只分析 sharded trajectory execution，且不解码图像；它回答的是“训练前 action 标签窗口分布是否合理”，不能替代图像-动作对齐检查、open-loop eval 或 Habitat closed-loop canary。

## 该看哪些指标

不要逐项读完整 log。正常训练时按三层看：

1. 屏幕和 wandb 只看 minimal 指标：loss、grad norm、数据源、轨迹直/转、FM loss 分布、grad clip/update。
2. 出现 spike 时，打开 `training_diagnostics/spikes/step_*/sample_meta.json` 和 `top_trajectories.png`，先定位是哪批数据。
3. 需要细分 horizon、dim、t-bin 时，再查全量文件 `OUTPUT_DIR/training_diagnostics/metrics_rank0.jsonl`。

本地诊断 JSONL、grad-clip 指标转换和 spike dump 共用一个可恢复错误边界：失败不打断训练，每个诊断实例首次失败时记录一次包含路径和异常的 warning，后续记录仍会尝试写入。
rank 选择和跨 rank 指标 collective 不属于这个本地写入边界，不会被静默跳过。

minimal 模式默认只把少量核心诊断送进 `Trainer.log()`；全量指标仍会写入 JSONL。若需要更多诊断但不想刷全量，可以临时设置：

```bash
export ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE=compact
```

若需要像调试代码一样把所有 key 都发到 stdout/wandb，可以临时设置：

```bash
export ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE=full
```

如果只想保留 spike dump，不想把诊断指标混入训练 log：

```bash
export ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE=none
```

### 人眼优先级

| 优先级 | 指标 | 该问的问题 |
| --- | --- | --- |
| 1 | `loss`, `action_loss`, `lm_loss`, `total_loss`, `grad_norm` | 是整体训练不稳，还是只是某个 loss 分支尖刺？ |
| 2 | `diag/source_frac/*`, `diag/fm/loss_source/*` | 当前 batch 是哪个数据源，尖刺是否集中在某个 source？ |
| 3 | `diag/data/target_lateral_ratio_*`, `diag/data/target_max_abs_dyaw_*` | 当前 batch 是不是几乎全直行，或突然包含大转向？ |
| 4 | `diag/fm/loss_rel`, `diag/fm/loss_abs`, `diag/fm/abs_loss_scale` | action loss 是 FM 主项高，还是 relative aux absolute-trajectory 项高？ |
| 5 | `diag/fm/loss_per_sample_p95/max` | 是全 batch 都难，还是少数 outlier 样本拉高？ |
| 6 | `diag/fm/loss_last_over_first`, `diag/fm/loss_dim/dx/dy/dyaw` | 问题来自远端 horizon，还是某个动作维度？ |
| 7 | `diag/grad_clip_scale_est`, `diag/update_ratio_sample/global` | loss 尖刺有没有变成危险更新？ |
| 8 | `diag/context_mix/*`, `diag/context_loss/*` | 抖动是否来自基础模式或 `*_gen` label-conditioning 子任务？ |
| 9 | `diag/ddp/*` | rank0 是否代表全局，还是某些 rank 独立炸？ |

### Batch 和数据源

| 指标 | 含义 |
| --- | --- |
| `diag/source_frac/<source>` | 当前 batch 各数据源占比 |
| `diag/source_cumulative_frac/<source>` | 本次诊断进程从启动/当前 restart window 累积看到的 source 占比；用于发现 batch 短期正常但长期配比漂移 |
| `diag/data/action_target_rms_*` | post-transform action target 强度 |
| `diag/data/target_path_xy_*` | action x/y 累积路径长度 |
| `diag/data/target_abs_endpoint_y_*` | 终点横向偏移强度 |
| `diag/data/target_lateral_ratio_*` | 横向/前向比例，越低越像纯直行 |
| `diag/data/target_max_abs_dyaw_*` | window 内最大 yaw 变化 |
| `diag/data/lm_label_tokens` | 当前 batch 的语言监督 token 数 |

这些 action 指标是训练前、post-transform 口径；如果数据做了 norm，它们不是直接的米或度。看趋势和数据源相对差异，不要把阈值当物理阈值。

新增的 `diag/data/trajectory_flags/*` 是按当前 action 张量单位做的 batch flag，用来快速判断这一批是否偏直行、偏转向或有端点异常：

| 指标 | 含义 |
| --- | --- |
| `turn_gt_5deg_frac` / `turn_gt_15deg_frac` | window 内最大 `dyaw` 超过 5/15 度等价阈值的样本比例；若 action 已归一化，只把它当相对 proxy |
| `straight_frac` | 近似直行样本比例 |
| `lateral_ratio_gt_0p05_frac` / `0p15` | 横向比例较高的样本比例 |
| `endpoint_x_small_frac` | endpoint-x 接近 0、可能导致 lateral ratio 异常的样本比例 |
| `near_zero_action_frac` / `short_path_frac` | 近零动作或极短路径样本比例 |

`diag/data/sample_identity/*` 用来发现 sampler 问题：`max_same_episode_frac` 高说明一个 batch 被同一 source+episode/trajectory 主导，`unique_episode_ratio` 低说明样本身份重复度高。该统计同时支持 sharded execution 的 `episode_index` 和 map execution 的 `trajectory_id`。`max_same_dataset_episode_frac` 是 dataset_path+episode 口径，用来区分同名 source 下多个生成版本。

sharded execution 默认启用 sample-level batch mixing，避免一个本地 batch 长时间来自同一 source 或同一 episode。正式训练推荐在数据 YAML 中用一行开启完整混合策略：

```yaml
batch_mixing: true
```

这会同时开启 sample-level source mixing 和 local batch episode interleave。`local_batch_size` 由 VLA 训练入口根据 runtime 的 `per_device_train_batch_size` 自动补齐，默认同一 local batch 内同一 source+episode 最多一个样本。若需要恢复旧的 shard-level 行为，可设 `batch_mixing: false`。只有调试或特殊实验需要覆盖内部参数时，才展开 `active_datasets`、`samples_per_dataset`、`episode_interleave.strict` 等细节。

开启后重点看：

| 指标 | 健康口径 |
| --- | --- |
| `diag/data/sample_identity/episode_interleave_frac` | 接近 1，说明 batch 样本都经过 local batch episode interleave 标记 |
| `diag/data/sample_identity/max_same_episode_frac` | 对 `local_batch_size=10`、每 episode 最多 1 个样本，目标约为 0.1 |
| `diag/data/sample_identity/max_same_dataset_episode_frac` | 应不高于 `max_same_episode_frac`，用于判断是否还有同一具体数据目录的 episode 重复 |

### 批次显存预算（Batch Memory Budget） {#batch-memory-budget}

混合 VLA/VQA 数据训练时，不能只用 `per_device_train_batch_size` 判断显存风险。当前 4 视角 VLA 会抬高基础显存，而 VQA 后端里少数超长答案会把同一 local batch 的 token padding 顶到很高。`vla_collator` 支持按 batch 预算拦截这类 outlier：

```yaml
runtime:
  batch_memory_budget_policy: drop
  batch_memory_budget_max_cost: 110000
  batch_memory_budget_max_padded_input_tokens: 700
  batch_memory_budget_min_samples: 12
  batch_memory_budget_min_action_samples: 15
  batch_memory_budget_allow_action_drop: true
  batch_memory_budget_dump_decoded_chars: 512
```

预算 cost 近似由 `B * max_input_tokens + B * max_prompt_tokens + image_grid_tokens + visual_memory_grid_tokens + generator_frames * 64` 组成。它不是精确显存，因此可同时配置 `batch_memory_budget_max_padded_input_tokens`，直接限制会进入 attention 的最大 padding 长度，覆盖线性 cost 未建模的二次方 attention 开销。策略为 `drop` 时，长度超限只会删除当前最长样本；cost 超限仍优先删除 `vqa` / LM-only 样本。`batch_memory_budget_allow_action_drop: true` 配合 `batch_memory_budget_min_action_samples: 15` 时，只有 action 样本多于 15 个才可删除，绝不会低于该下限。如果只剩受保护 action 样本后仍超预算，会写 `decision=protected_over_budget` 并报错，要求修数据长度、分桶或模型内存，而不是随机 OOM。超预算记录写到：

```text
OUTPUT_DIR/training_diagnostics/batch_memory_budget/budget_rank_*_local_*_pid_*.jsonl
```

训练 JSONL 会在 rank0 完整诊断记录里写入：

| 指标 | 含义 |
| --- | --- |
| `diag/data/batch_memory_budget/cost` | 当前有效 batch 的预算 cost |
| `diag/data/batch_memory_budget/original_cost` | drop 前原始 batch 的 cost；仅当前 rank 触发 drop 时出现 |
| `diag/data/batch_memory_budget/max_cost` | runtime 配置的上限 |
| `diag/data/batch_memory_budget/input_tokens` | drop 后实际 batch 的最大 padding 输入长度 |
| `diag/data/batch_memory_budget/original_input_tokens` | drop 前原始 batch 的最大 padding 输入长度 |
| `diag/data/batch_memory_budget/max_padded_input_tokens` | runtime 配置的 padding 输入长度上限 |
| `diag/data/batch_memory_budget/original_batch_size` | drop 前 batch size |
| `diag/data/batch_memory_budget/effective_batch_size` | drop 后实际进入模型的 batch size |
| `diag/data/batch_memory_budget/dropped_samples` | 当前 rank 本步删除的样本数 |
| `diag/data/batch_memory_budget/dropped_action_samples` | 删除的 action/VLA 样本数；默认应为 0 |
| `diag/data/batch_memory_budget/dropped_lm_only_samples` | 删除的 VQA/LM-only 样本数 |

2026-07-07 的 `enactive_pi` mixed maximal b16 验证里，两个被拦截的 outlier 都来自 `vqa` 的 Cambrian/datikz 样本：答案是上万字符的 LaTeX/TikZ 源码，`input_tokens` 分别约 12k 和 5.7k，单批 cost 分别约 268k 和 163k；删除该单样本后 cost 回到约 80k，训练继续运行。遇到 b16/b18 训练 OOM 时，优先查这个目录和 `sample_meta.source/dataset_name/manifest`，不要只继续降低 batch。

### Context Mix 与 Und Mask

`context_mix` 会把不同训练子任务混在同一 run 中。看 loss 抖动时必须先确认当前 batch 是哪个子模式：

| 指标 | 含义 |
| --- | --- |
| `diag/context_mix/count/<mode>` / `frac/<mode>` | 当前 batch 七种 context mode 的数量和比例 |
| `diag/context_mix/has_cot_frac` | 样本实际有 CoT 标注的比例 |
| `diag/context_mix/future_token_sample_frac` | 追加 future action token 的样本比例 |
| `diag/context_mix/lm_label_sample_frac` | 参与 LM label 的样本比例 |
| `diag/context_loss/loss_rel/<mode>` | 按 context mode 聚合的 FM 主 loss |
| `diag/context_loss/loss_abs_scaled/<mode>` | 按 context mode 聚合的 relative aux abs 实际贡献 |
| `diag/source_context_count/<source>/<mode>` | source 和 context mode 的交叉计数 |

`diag/und_ar_mask/*` 检查 generator 的可见性：

| 指标 | 含义 |
| --- | --- |
| `token_frac/prompt_visible` | generator 可见的 prompt / visual / hist token 比例 |
| `token_frac/cot_or_summary_blocked` | 结合逐样本 threshold 后，generator 实际看不到的 CoT/Summary token 比例 |
| `token_frac/future_blocked` | 结合逐样本 threshold 后，generator 实际看不到的 future Token 比例 |
| `blocked_token_frac` | generator 实际看不到的 understander token 比例 |

如果 `cot_fut/fut_only` 或对应 `*_gen` 的 `loss_abs_scaled` 尖刺，而 `none` 正常，优先查 future token、逐样本 visibility threshold 和 aux abs loss 交互；如果所有 mode 同时高，才更像全局优化器或数据窗口问题。

### Flow Matching 切片

| 指标 | 含义 |
| --- | --- |
| `diag/fm/loss_rel` | flow matching 主项，即 `pred_velocity` vs `target_velocity` 的 MSE；统计范围由 checkpoint 的 `flow_matching_padding_mode` 决定 |
| `diag/fm/loss_rel_valid` | FM 主项里真实有效 action 维的 loss |
| `diag/fm/loss_rel_pad` | FM 主项里 padding action 维的 loss；`padded_denoise` 下应随训练下降，`valid_only` 下结构性为 0 |
| `diag/fm/loss_abs` | relative action 积分成 absolute trajectory 后的辅助轨迹 loss，只有 relative 训练且 `enable_relative_aux_abs_loss=true` 时有效 |
| `diag/fm/loss_abs_scaled` | `loss_abs * abs_loss_effective_scale`，这是 aux abs 实际加进 action loss 的量 |
| `diag/fm/abs_loss_scale` | aux abs 的 raw 动态缩放系数，会随 checkpoint 保存恢复 |
| `diag/fm/abs_loss_effective_scale` | 经过 warmup 后真正乘到 `loss_abs` 上的缩放系数 |
| `diag/fm/abs_loss_warmup_mult` | aux abs warmup multiplier |
| `diag/fm/abs_loss_valid_ratio` | 当前 batch 中参与 aux abs loss 的 action 元素比例 |
| `diag/fm/abs_loss_t_ge_min_ratio` | 当前 batch 中 flow time `t` 满足 aux abs gate 的样本比例 |
| `diag/fm/loss_generator_total` | generator 内部总 loss，约等于 `loss_rel + loss_abs_scaled + 其它启用的 action 辅助项` |
| `diag/fm/loss_per_sample_*` | batch 内样本 loss 分布 |
| `diag/fm/loss_source/<source>` | 按数据源聚合的 flow matching loss |
| `diag/fm/loss_abs_scaled_per_sample` | spike dump 中的 per-sample aux abs 实际贡献 |
| `diag/fm/loss_h00` ... `loss_h15` | 每个 horizon step 的 loss |
| `diag/fm/loss_dim/dx`, `dy`, `dz`, `dyaw` | 每个 action 维度的 loss |
| `diag/fm/loss_tbin_00_20` ... `80_100` | 按 flow time `t` 分桶的 loss |
| `diag/fm/target_velocity_norm_*` | FM 目标速度场强度 |
| `diag/fm/pred_velocity_norm_*` | 模型预测速度场强度 |

常见读法：

| 现象 | 判断 |
| --- | --- |
| `action_loss` 很高但 `loss_rel` / `loss_per_sample` 不高 | 优先看 `loss_abs`、`loss_abs_scaled` 和 `abs_loss_scale`，问题可能来自 relative aux absolute-trajectory 项 |
| `loss_abs` 高且 `abs_loss_valid_ratio` 低 | 少量高 `t` 样本触发 aux loss，spike dump 里查具体 episode/step |
| 某个 `loss_source` 长期高 | 先查该数据源的 norm、坐标系、动作语义、图像/轨迹对齐 |
| `loss_h15` 明显高于 `loss_h00` | 远端 horizon 更难，closed-loop 可能短视或终点漂移 |
| `loss_dim/dyaw` 长期高 | 转向/yaw 表示、yaw wrap、turn-rich 数据不足优先检查 |
| 高 t-bin 或低 t-bin 单边异常 | FM 噪声端或数据端拟合不均衡，检查 loss 权重和 target norm |
| `target_velocity_norm` 有尖刺 | 大概率是 outlier action、mask、norm stats 或数据窗口异常 |

### 梯度、参数和更新

模块 norm 在 backward 后、optimizer step 前采样。开启 gradient accumulation 时，它记录的是累积后的 pre-clip 梯度。

| 指标 | 含义 |
| --- | --- |
| `diag/grad_norm/preclip_global` | 全局 pre-clip grad norm（FSDP 下会在分片组内做跨卡归约，与有效全局梯度一致；DDP/未分片保持本地统计不重复放大） |
| `diag/grad_norm/generator` / `understander` / `bridge` / `visual_memory` | 分模块 grad norm |
| `diag/grad_present_frac/<group>` | 该模块有梯度的可训练 tensor 比例 |
| `diag/param_norm/<group>` | 分模块参数 norm |
| `diag/update_norm_sample/<group>` | 分模块近似参数更新幅度 |
| `diag/update_ratio_sample/<group>` | 近似更新幅度 / 参数幅度 |
| `diag/grad_clip_active_est` | 估计本步是否会触发 clipping |
| `diag/grad_clip_scale_est` | 估计 clipping 缩放比例 |
| `diag/grad_norm/trainer_global` | Trainer/DeepSpeed 日志中的有效 grad norm，适合 ZeRO 下判断整体梯度 |
| `diag/grad_clip_scale_est/trainer_global` | 基于 `trainer_global` grad norm 的 clipping scale 估计 |
| `diag/ddp/<loss>_rank_mean/min/max/std` | 多 rank loss 分布，避免只看 rank0 误判 |

如果 `grad_clip_active_est` 长期为 1，且 `grad_clip_scale_est` 很小，说明训练几乎每步都被 clip。优先检查 loss scale、学习率、batch outlier、某个 source 或 `dyaw` 维度，而不是只说 loss 抖动正常。

DeepSpeed ZeRO 下，参数梯度可能在诊断扫描时已经被分片或清理，导致 `diag/grad_norm/preclip_global` 为 0。此时优先看 JSONL 中单独写入的 `diag/grad_norm/trainer_global` 和 `diag/grad_clip_scale_est/trainer_global`。

`update_norm_sample` 是抽样近似值，不是全量精确 update norm。它用于看趋势：如果所有模块 update ratio 都接近 0，可能是 LR 太小或 clipping 太重；如果 understander update ratio 比 generator 高很多，VLM 表示可能在被动作 loss 过度拉动。

### 离散动作分类器（Discrete Action Classifier） {#discrete-action-classifier}

不要只看 `diag/discrete_action/accuracy`。若类别分布偏斜，overall accuracy 可能只是学会多数类。离散动作头会额外记录：

| 指标 | 含义 |
| --- | --- |
| `diag/discrete_action/target_frac/class_i` | 当前 batch 中第 i 类标签占比 |
| `diag/discrete_action/pred_frac/class_i` | 模型预测成第 i 类的占比 |
| `diag/discrete_action/recall/class_i` | 第 i 类样本被正确识别的比例 |
| `diag/discrete_action/precision/class_i` | 预测为第 i 类时的正确比例 |
| `diag/discrete_action/balanced_accuracy` | 有标签类别 recall 的平均值，比 overall accuracy 更抗类别不均衡 |
| `diag/discrete_action/majority_baseline_accuracy` | 只预测当前 batch 多数类能得到的 accuracy |
| `diag/discrete_action/accuracy_minus_majority_baseline` | overall accuracy 相对多数类 baseline 的增益 |
| `diag/discrete_action/confusion/target_i_pred_j` | 当前 batch 的混淆矩阵非零计数 |

如果 `accuracy` 高但 `balanced_accuracy` 或 `worst_class_recall` 低，说明离散头仍偏向多数类，不应把它当作真正学好了。

### 异常尖峰转储（Spike Dump） {#spike-dump}

当 `total_loss` 超过绝对阈值、超过 rolling median + `K * MAD`，或启用 `train_diagnostics_clip_dump_threshold` 后估计 `grad_clip_scale_est` 低于阈值时，会写入：

```text
OUTPUT_DIR/training_diagnostics/spikes/step_XXXXXXXX_rank_R_YYYYmmdd_HHMMSS/
```

目录内容：

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | step、rank、触发原因、主要 loss |
| `sample_meta.json` | batch 内每个样本的数据源、episode、step |
| `batch_summary.json` | action/state/image shape、FM 切片摘要 |
| `batch_summary.json.spike_diagnostics` | context、source-context、und mask、trajectory flag、per-sample loss 摘要 |
| `top_trajectories.json` | loss 最高样本的 action 轨迹 |
| `top_trajectories.png` | loss 最高样本的 x/y 累积轨迹图 |

低 clip hard-batch dump 复用同一目录结构，触发原因写在 `metrics.json.reasons`。需要注意：clip 触发使用 backward 后的本地估计 `diag/grad_clip_scale_est`，受 `train_diagnostics_norm_interval` 控制；DeepSpeed/ZeRO 下仍应结合 JSONL 里的 `diag/grad_clip_scale_est/trainer_global` 判断全局优化器健康。

`train_diagnostics_max_spike_dumps` 是保留上限，不是一次性写入上限。达到上限后，新的 dump 会删除最旧的 `spikes/step_*` 目录，再写入新目录；重启时也会按这个上限修剪历史目录。这样长时间训练会保留最近的 hard batch，而不是在早期 50 个 spike 后停止记录。

要把具体样本输入输出画出来：

```bash
.venv/bin/python tools/data/visualize_training_spike_samples.py \
  --training-output-dir output/<run-name> \
  --select-by grad_clip \
  --data-config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --model-config output/<run-name>/config.json \
  --top-k 6 \
  --num-dumps 5 \
  --sort-by both
```

`--select-by latest` 画最新 dump，`--select-by loss` 画 `total_loss` 最高的 dump，`--select-by grad_clip` 画已有 dump 里 clip scale 最低的 hard batch。`--top-k` 是每个 dump 里画几个样本，`--num-dumps` 是一次画几个 dump。脚本输出 `<spike-dir>/sample_visualizations/index.md`、`summary.json` 和每个样本的 PNG。

如果需要长期保存最近的 spike 样本图，用稳定归档工具，不要直接依赖滚动队列：

```bash
.venv/bin/python tools/data/archive_training_spike_visualizations.py \
  --training-output-dir output/<run-name> \
  --archive-dir outputs/training_analysis/training_spike_visualizations/<run-name> \
  --model-config output/<run-name>/config.json \
  --latest 50 \
  --top-k 10 \
  --force
```

归档目录 `outputs/training_analysis/training_spike_visualizations/<run-name>/spikes/` 默认只保留有 loss-side `spike_reason` 的样本图。图片标题第二行包含 `spike_reason=... | why=...`，文件名也带原因后缀，例如 `AUX_ABS_SPIKE`、`AUX_ABS_DOMINANT`、`FM_REL_HIGH`。`HIGH_LATERAL`、`TURN_GT_30DEG` 只作为补充解释，不能单独让普通样本进入稳定 spike archive。旧归档如果混入过普通样本，用 `--reset-archive --force` 重建。

默认只有 world process zero 写 spike dump。若怀疑非 0 rank 有独立 outlier，可以临时设：

```bash
export ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_DUMP_ALL_RANKS=1
```

## 开训前置契约检查

训练曲线无法暴露训练/推理口径不一致（norm stats 归约、canonical history 窗口、
embodiment_id、prompt、horizon）。新 run 或数据/prompt/配置改动后，先通过 CLI验证解析后的配置。下面两项工具都依赖已有 checkpoint 及其 processor、metadata：加载或恢复 checkpoint 时，在开训前检查；从零训练尚无 checkpoint 时，先做配置验证和下述初始梯度覆盖检查，等首个可加载 checkpoint 产生后再运行，并在评估前通过检查。

```bash
# 训练/推理口径差分断言（CPU，秒级）：任何 FAIL 都必须先修
uv run python tools/training_eval_diagnostics/check_train_infer_contract.py \
    output/<run>/checkpoint-XXXX \
    --data-config scripts/configs/data/<experiment>.yaml

# 基于 checkpoint 的 collator 指纹：与上一个好 run 对比数据/collator 漂移
uv run python tools/training_eval_diagnostics/dump_collator_fingerprint.py \
    output/<run>/checkpoint-XXXX --data-config scripts/configs/data/<experiment>.yaml \
    --num-samples 8 \
    --output outputs/training_analysis/collator_fingerprint/<run>.json \
    --reference outputs/training_analysis/collator_fingerprint/<last_good>.json
```

没有已有基准指纹时，省略 `--reference` 先保存基准；该工具不支持仅凭配置生成开训前指纹。

契约探针先验证 checkpoint 完整性，再按 manifest 的 `online_policy_contract` 选择检查路径。
manipulation 使用 checkpoint 的动作 horizon、normalization sidecar 和可选的结构化 joint contract，不会套用导航的图像尺寸、历史窗口或 embodiment 默认值；不适用的导航检查显示 `SKIP`。合法的 converted manipulation checkpoint 可以具有空 `vla_metadata.json`，但仍必须通过动作维度、数据配置与归一化往返检查。导航 checkpoint 缺少所需动作统计时显示 `FAIL`。

开训后前 `train_diagnostics_grad_coverage_steps`（默认 3）步，diagnostics 会检查每个 requires_grad 参数是否收到过非零梯度，并打印一条`[diag/grad-coverage]`、写入 `diag/grad/uncovered_params`。非零计数意味着
DDP/FSDP 接线或冻结配置静默跳过了参数，按 blocker 处理。

## 排查顺序

1. 先看 `diag/fm/loss_source/*` 和 spike 目录里的 `sample_meta.json`，确认是不是单一数据源导致尖刺。
2. 看 `diag/fm/loss_rel`、`loss_abs`、`loss_abs_scaled`、`abs_loss_scale`，先判断尖刺来自 FM 主项还是 relative aux absolute-trajectory 项。
3. 看 `diag/context_mix/*`、`diag/context_loss/*`、`diag/source_context_count/*`，判断是不是某个 context 子模式或 source×context 组合导致。
4. 再看 `loss_hXX`、`loss_dim/*`、`loss_tbin_*`，判断问题是 horizon、yaw/横向维度，还是 FM time 分布。
5. 看 `target_velocity_norm_*`、`diag/data/*dyaw*` 和 `trajectory_flags/*`，区分模型难学和数据窗口本身异常。
6. 最后看 `diag/ddp/*`、`diag/grad_norm/*`、`grad_clip_scale_est`、`update_ratio_sample/*`，判断尖刺有没有真正变成危险更新。

closed-loop 关心的不是训练 loss 是否完全平滑，而是 loss 抖动是否来自可解释的 turn / near-obstacle / recovery 样本，还是来自数据错误、source 混合失衡、norm stats 错误或某个模块梯度失控。

## DataLoader 等待探针 {#data-wait-probe}

当整步变慢但 GPU 利用率下降时，可临时记录每个 rank 在`Trainer.get_batch_samples()` 中等待下一批数据的时间：

```bash
export ENACTIVE_PROFILE_DATA_WAIT=1
export ENACTIVE_PROFILE_DATA_WAIT_INTERVAL=1
export ENACTIVE_PROFILE_DATA_WAIT_DIR=outputs/<run-id>/training_diagnostics/data_wait
```

每个 rank 独立写入 `rank_XXXX.jsonl`，不执行 `all_gather` 或 CUDA 同步。`get_batch_samples_s` 包含 DataLoader 取 batch 和 Trainer 的 batch-item 计数，适合判断慢步是否来自数据/预处理等待。完成短测后应关闭该开关；若该时间很短，再对 vision、understander、generator、backward 和 optimizer 使用 CUDA Event做分阶段采样。

分析分布式训练时，用 `(call_index, global_step)` 对齐记录，每次取所有 rank 的最大值，再对这些最大值求 P50/P95。单列首批时间，并注明稳态跳过的步数。用相同窗口的全局样本数和经过时间算训练吞吐。实际训练中 `next()` 可与上一批 GPU 计算重叠。

从仓库根目录可用下列 CPU 探针对单个消费者连续取批。它使用 SFT 的真实 DataLoader 和延迟 collator，保存逐批等待、样本身份和导入代码的哈希。`--consumer-ms` 可为每批增加固定的消费时间，用于检验预取是否足以覆盖等待。各数据类型与双卡训练的对照见[跨数据源装载实验](../experiments/sft-input-pipeline-2026-11-28.md)。

```bash
PYTHONPATH=. .venv/bin/python tools/profiling/bench_sft_loader.py \
  --data scripts/configs/data/openpi__libero__h10.yaml --workers 2 --prefetch 2 \
  --batch-size 8 --warmup 6 --batches 24 --output outputs/loader-libero.json
```

现有 `ENACTIVE_PROFILE=1` 可与该探针同时使用：

```bash
export ENACTIVE_PROFILE=1
export ENACTIVE_PROFILE_INTERVAL=10
export ENACTIVE_PROFILE_DIR=outputs/<run-id>/training_diagnostics/step_profile
```

它只在命中 interval 的 micro-batch 上执行 CUDA synchronize，并分别记录`prepare_inputs_s`、`prepare_vla_s`、`forward_s`、`backward_s`。每个 rank 独立写`rank_XXXX.jsonl`；layerwise action-flow 路径还会拆出 `model_build_context_s`、`flow_und_cache_s`、`flow_gen_core_s`、`flow_loss_s`，并记录 image/video grid规模。未命中的 step 不同步，避免“每 10 步打印、每步都同步”的探针反向拖慢训练。
