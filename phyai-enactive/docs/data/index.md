# 数据体系

Enactive 的训练数据只有一条公开主链：

![Data YAML 经 dataset adapter registry 转换为统一 canonical sample，再经 shared collator 进入模型训练运行时。](../assets/images/architecture/data-main-chain.png)

*数据配置只描述来源与物理动作语义，由唯一 adapter registry 转为 canonical sample；训练目标与损失权重统一由 runtime 决定。*

数据配置描述来源和物理动作语义；runtime 配置选择训练目标。数据来源不能选择 optimizer、attention、精度、模型 family 或 assistant loss。跨数据源装载、按视角共享内存与取数等待的实测依据见 [实测补充：SFT 跨数据源装载（2026-11-28）](../experiments/sft-input-pipeline-2026-11-28.md)。

## 最小配置

```yaml
action_horizon: 16
traj_align_length_m: 1.5

datasets:
- adapter: habitat_discrete_pose
  path: datasets/upload/VLN-CE-r2r
```

每个来源通常只需要 `adapter` 和 `path`。`trajectory_representation` 默认 `step_delta`。关节位置 adapter 必须显式填写 `chunk_anchor` 或 `absolute_target`，7D 和 20D 的 `chunk_anchor` 还需显式 `delta_action_mask`。`shuffle` 默认开启。底层 source 的 seed 默认策略并不完全相同；依赖精确样本顺序时应显式填写 `seed`。只有确实改变语义时才写 `key_action_horizon`、`traj_align_length_m`、多视角或字段映射。完整层级、字段默认值和 adapter-specific 参数见 [Data YAML 配置合同](configuration.md)。

以下字段已经退出公开 data YAML：

- `kind`
- `profile`
- `storage`
- `execution`
- `supervision`
- `valid_action_dim`
- `weight` / `interleave_weight`

这些值过去相互重复并允许非法组合。现在 registry 中的 `DatasetAdapterSpec` 一次性声明来源类型、reader、执行方式、物理 action width 和可用 target；`valid_action_dim` 由 adapter 推导。

## Adapter

Adapter 的唯一职责是把一种 raw schema 转成 canonical sample，并声明它能提供哪些 target。

| adapter | raw 数据 | action width | 可用 target |
|---|---|---:|---|
| `habitat_discrete_pose` | Habitat/VLN 离散导航 pose | 4 | `action`、`high_policy_text` |
| `continuous_pose` | 连续真实/仿真 pose | 4 | `action` |
| `isaac_matrix_pose` | Isaac raw world-from-body matrix pose | 4 | `action` |
| `point_goal_pose` | point-goal pose | 4 | `action` |
| `vln_ce_pose` | 旧 VLN-CE schema | 4 | `action` |
| `enactive_ce` / `enactive_seg_ce` / `enactive_n1*` | map-style canonical navigation | 4 | `action` |
| `libero_joint_action` | OpenPI LIBERO physical joint action | 7 | `action` |
| `joint_position` | LeRobot 双臂 joint-position control | 14 | `action` |
| `joint_position_7d` | LeRobot v3 单臂绝对关节目标，6 个弧度关节 + `[0,1]` 夹爪 | 7 | `action` |
| `joint_position_15d` | LeRobot v3 跨星操作 15 维关节位置（底臂 7D + 夹爪 + 操作臂 6D + 夹爪） | 15 | `action` |
| `joint_position_20d` | LeRobot v3 的 20 维关节位置，通道顺序来自源数据 | 20 | `action` |
| `dagger_replay` | Enactive DAgger JSONL | 4 | `action` |
| `vqa_jsonl` | VQA JSON/JSONL | 无物理 action | `language` |

完整列表由 `enactive.data.adapters.list_dataset_adapters()` 给出。新增 raw schema 时扩展这个唯一 registry，不能在 trainer、checkpoint 或 CLI 再按数据集名字分派。

## 训练目标

同一份 `habitat_discrete_pose` 数据既可训练 low policy，也可训练 high policy。选择权只在 runtime：

动作与语言联合训练：

```yaml
runtime:
  objectives:
    action: 10.0
    language:
      weight: 1.0
      target: language
```

High Policy 文本训练：

```yaml
runtime:
  objectives:
    action: 0.0
    language:
      weight: 1.0
      target: high_policy_text
```

`habitat_discrete_pose` 始终保留物理 action，并在 `training_targets.high_policy_text` 中暴露可选文本标注。它不改写原始 `cot`，也不决定 loss。collator 根据 `objectives` 选择 assistant target；`action: 0` 时显式清零 action mask。validator 会在训练前拒绝不具备 `high_policy_text` capability 的来源，例如 DAgger replay。

## Epoch 与混合

默认采样模式是：

```yaml
sampling:
  mode: exhaustive
```

该字段可以省略。默认每个启用来源的每个样本在一个全局 epoch 内恰好出现一次；若 source 设置 `sample_fraction`，则完整遍历由 data seed 固定选出的有效子集。该子集在 epoch 间不变，并在 rank 和 DataLoader worker 分片前确定。

当前只支持 `exhaustive`。需要减少某个 source 的实际用量时设置它的 `sample_fraction`；未设置时默认 `1.0`。
epoch 总长度等于所有 source effective size 之和，不会为调整比例重复较小 source。`weight`、`interleave_weight` 和`sampling_weight` 都是非法旧字段；`sampling.mode` 保留为策略选择器，其他尚未实现的值会在启动时失败。

因此：

- `num_train_epochs: 1` 且 `max_steps: -1` 会完成一次所有有效子集组成的数据 epoch；
- data YAML 不允许 `max_steps`；短跑只用 runtime `training.max_steps`；
- map、sharded、VQA 和 DAgger 混合的 `len(dataloader)` 都来自真实组件长度；
- epoch 变化会传播到 dataset、sampler、rank 和 worker 的确定性子序列。

恢复训练继续使用 runtime `training.resume_from_checkpoint` 和 Trainer 的原生 batch 跳过语义。统一 sharded mixture 会先推进已经消费过的样本引用，跳过这些样本的图片解码、payload 读取和 transform；真正续训的样本顺序、逐样本 RNG 和 worker/rank 分片保持一致。该优化自动启用，不需要 Data YAML 开关。`training.ignore_data_skip: true` 表示不恢复数据位置，也不会启用这个跳过优化。

## DAgger

DAgger replay 与普通轨迹使用同一 builder：

```yaml
action_horizon: 16
datasets:
- adapter: habitat_discrete_pose
  path: datasets/r2r
- adapter: dagger_replay
  path: outputs/dagger/replay.jsonl
  correction_only: true
```

默认混训会完整遍历 base 与 replay。需要减少某个来源时在 data YAML 为它设置 `sample_fraction`。replay-only受控实验可用 `--exclude-base-trajectory`，使 base 来源只提供训练时一致的 normalization
stats，样本不进入 epoch。未启用任务归一化时，只有 `dagger_replay` 的配置仍需提供 checkpoint-owned `premerged_norm_stats_path`；任务归一化可直接从 replay 的有效物理标签计算统计，见下文。

DAgger 的 map dataset 在统一 composer 中按 rank/worker 做无放回分片。每个训练样本还携带由 data seed、
logical epoch、source/component identity、source sample index 与 sampling cycle 构成的稳定 RNG key；
context 选择和 action-flow 的 flow noise/time 只从该 key 的独立 domain 派生，不包含 rank、worker、world size 或
local batch 位置。

Replay 的已验证 byte-offset index 自动缓存在 `${XDG_CACHE_HOME:-~/.cache}/enactive/data/dagger-index`。缓存命中会避免再次解析和验证每行 JSON，但仍读取整个源文件计算内容 SHA256；它不是恒定时间的启动缓存。修改源文件或验证合同会重建缓存。该缓存可删除，JSONL 和其引用的图片必须在训练期间保持不变；删除缓存不会改变样本、筛选规则或统计结果。

`dagger_replay` 只把 JSONL 中真实记录的前视历史和当前多视角转换为 canonical sample，不会为了满足某个
generator 的形状而重复当前帧。模型不消费的图像流由模型训练合同在 shared collator 中裁掉；模型需要但数据没有记录的时序输入必须明确失败，不能静默合成。

UE 分布式 DAgger 成功结束后，正式训练入口是 `<output>/dagger_samples/all_samples.jsonl`。该文件仍引用`dagger_samples/sessions/` 中的图片，移动数据时必须保留整个 `dagger_samples` 目录，不能只复制 JSONL。

## 规范动作表示（Canonical Action） {#canonical-action}

导航 pose 可用固定弧长重采样：

```yaml
action_horizon: 16
traj_align_length_m: 1.5
datasets:
- adapter: habitat_discrete_pose
  path: datasets/r2r
```

`traj_align_length_m < 0` 关闭，`0` 自动选择，正数指定米制目标。canonical action、坐标轴、yaw 符号、padding 和 horizon 都在 post-transform 统计之前确定。

数据构建完成后，实际 canonical 距离会写入 `checkpoint_manifest.json` 的`runtime.canonical_history_target_path_length_m`。自动模式保存估计出的正数，关闭时显式保存`null`；在线推理只相信这个 checkpoint-local 合同，不从当前 data YAML 或默认 fixed-key
history 猜测。

canonical alignment 一旦启用，builder 必须先解析出一个正的有限目标长度，transform 和 norm-stats合同不再用内部 `1.5` fallback 补缺失值。也就是说，`1.5` 只会来自显式 YAML；`0` 只会得到数据估计值，解析失败会在训练前报错。

Map transform、post-transform stats 与离线 canonical 分析工具共用`enactive/core/common/trajectory_ops.py` 的采样和相对动作计算；不再维护单独的 action adapter registry。未来采样保留 yaw unwrap、边界旋转和可选减速，history 采样不减速。

LeRobot parquet 中 `observation.state=[x,y,z,yaw_deg]` 的离线对比使用：

```bash
python tools/data/plot_canonical_action_alignment.py \
  --seg-ce-config <first-data.yaml> --minti-config <second-data.yaml> \
  --horizon 16 --target-path-length-m 1.5
```

`analyze_canonical_action_step_distribution.py` 和 `plot_canonical_trajectory_examples.py`接受相同的输入、Horizon 和目标长度参数。三个工具均要求显式提供正的有限`--target-path-length-m`；`--horizon` 决定动作数，原先无效的 `--keypoints` 已删除。这些工具执行统一弧长分析（`decel_zone_m=0`），Data YAML 仅提供来源路径，不覆盖训练配置或估计目标长度；它们不能代替带减速或其他 transform 的训练分布评估。alignment 的 path length 是各步位移长度之和，
endpoint distance 则先按各步 yaw 积分到同一坐标系再求距离。

canonical sharded source 可设置 `step_selection: stop`，只把每个 episode 的最后一步加入
exhaustive epoch。该样本仍走同一个 adapter、extractor 和 transform；未来 action 在轨迹末端自然
padding 为 STOP。同一路径可以同时声明默认 `all` source 和一个 `stop` source，从而额外加入一次末步样本，但不能用 weight 改变比例。STOP-only source 不单独计算 normalization，必须复用同配置中 full source生成的 post-transform stats。

## Normalization

动作和状态统计必须来自最终 physical/post-transform target，并在训练前跨 worker、跨所有 trajectory
source 合并。checkpoint 保存：

- `normalization.json`
- `vla_metadata.json`
- `reduce_action_horizon_stats`
- `canonical_history_target_path_length_m`
- source/transform fingerprint

默认推理读取 checkpoint-local 合同；任务归一化的显式覆盖见下文。不能从 adapter 名、当前仓库默认配置或路径猜测。`habitat_discrete_pose` 的 horizon-reduced stats 由实际 `NormalizeTransform` 记录，避免训练按 `[4]`、checkpoint 却错误写成 `[H,4]`。

导航来源可用 `datasets[].navigation_task` 显式选择 `vln`、`tracking` 或 `objectnav`，以 `navigation_normalization_v1` 在同一 checkpoint 内保存各任务的完整 state/action 统计对。它适用于 H16、4D、`step_delta` 的 canonical sharded 导航和 DAgger replay，与模型 family 无关。同一 task 的 raw/replay 共同生成统计；训练标签、历史动作 token、在线反归一化和 RTC prefix 使用同一组边界。

新 run 按“显式 `navigation_normalization.stats_paths` → checkpoint 同名 task → 当前数据统计”解析。准确 resume 只使用实际恢复 checkpoint 的统计快照和 `navigation_training_tasks`，不读取修改后的 YAML 统计路径。评测默认匹配当前任务；只有一个统计 task 时可用于其他导航任务，并记录真实任务与所用统计任务。多任务表缺少匹配项时必须显式选择 `--normalization-task`；`--normalization-path` 可指定完整任务统计表，包括对普通 checkpoint 的显式选择。选择结果会进入评测产物，不能把不同统计源当作相同实验。配置示例和限制见 [任务归一化配置](configuration.md#navigation-task-normalization)。

sharded `step_delta` 训练仅在启用 relative auxiliary absolute-trajectory loss 时，才会在 run 启动时扫描每个全步导航 source 的同一套 post-transform action，积分后生成：

```text
$OUTPUT_DIR/traj_stats.json
```

单个文件同时记录 source identity、各 source 的 count 与 `[H,4]` min/max/q01/q99/mean/std，以及按真实样本数合并的 global 统计。VQA 和 `step_selection: stop` 的附加 source 不参与这份轨迹尺度统计；`sample_fraction`会使用与训练相同的 data seed 和原始 step 序号选出固定子集，统计扫描只遍历该子集且不加入 DDP 尾部填充。
artifact 的 source identity 同时记录 raw count、比例、选择 seed 和实际 count。旧数据目录中的`meta/traj_stats.json` 不属于 sharded 训练合同，也不会被读取。关闭该 auxiliary loss 时不会扫描轨迹，也不会创建或读取 run-local `traj_stats.json`。

## VQA 与跨合同混训

```yaml
action_horizon: 16
datasets:
- adapter: habitat_discrete_pose
  path: datasets/r2r
- adapter: vqa_jsonl
  path: datasets/VQA/processed
  include:
  - "**/*.jsonl"
```

VQA 产生 LM-only canonical sample，action mask 为零。shared collator 会通过同一个 `PromptAdapter` 使用独立的中性问答合同：manifest 中实际存在的一张或多张图像和原始问题进入 user turn，原始答案进入 assistant
turn；它不会继承当前 trajectory recipe 的导航 system prompt、动作要求、context mode 或 memory marker。图片数量受 `vqa.max_images` 和 understander frame 数共同限制，padding 帧不进入 prompt。顶层 route 由
adapter capability 自动推导为 trajectory、VQA 或 mixed；用户不声明 `kind: mixed`。

## 检查命令

```bash
enactive config validate --model default --data default --runtime default
enactive data inspect default --check-paths
enactive data warmup-trajectory-stats scripts/configs/data/<name>.yaml
```

原始 episode 可视化使用：

```bash
enactive data studio <data-preset-or-yaml>
```

Studio source 只读取 raw 数据；剪辑与标注保存在独立 workspace，显式物化才生成新的 LeRobot v3 目录。它不构建训练 DataLoader，也不拥有 adapter 的训练语义。

## 扩展规则

新增数据 adapter 时必须同时完成：

1. 在 `enactive/data/adapters.py` 注册 reader owner、implementation key、action width 和 target capability。
2. 在对应 trajectory/VQA owner 实现 raw 到 canonical sample 的变换。
3. 验证 stats 与 train transform 的 action 口径一致。
4. 验证 rank、worker、epoch 的确定性且无系统性重复。
5. 用真实 fixture 构建 DataLoader，并至少完成一次 optimizer step。
6. 更新本文、开发指南和结构 CI。

不要为 assistant label 新建 adapter；给已有 adapter 增加可选 target capability，并由 runtime objective 选择。不要为 storage 或数据集品牌复制第二套 facade、trainer 或 collator。

### 显式轨迹锚点（Explicit Trajectory Anchors）

Canonical sharded 数据源支持 `datasets[].step_index_path`：指向包含有序且唯一整数 `anchors[N,2]`（episode 序号、frame 索引）以及与数据加载器匹配的 `episode_lengths` 的 NPZ 文件。使用该索引时需配合 `step_selection: all` 与 `sample_fraction: 1.0`。该设置只改变调度采样点，extractor 仍可访问完整 episode 以提取历史与未来动作；导航归一化与轨迹统计共用同一组锚点，缓存合同会纳入索引内容摘要。省略该字段时保持默认行为。

### 整条 Episode 序列调度（Episode Sequences）

具备序列训练能力的模型可通过 `sequence: {mode: full_episode}` 在同一套 sharded reader 与 collator 上按完整 episode 调度。每个有效帧保留其 canonical target 与 RNG 身份，尾部 padding 被掩码，且不可与稀疏 `step_index_path` 混用。TBPTT 分段长度与可选冻结教师蒸馏由 Runtime 拥有；完整数据与 Runtime 边界见 [完整 Episode 与序列窗口](configuration.md#complete-episodes-and-sequence-windows)。
