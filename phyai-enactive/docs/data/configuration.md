# Data YAML 配置合同

本页描述 `scripts/configs/data/*.yaml` 当前稳定的公开结构。它回答三个问题：训练读取哪些 raw source、每种 source 怎样解释成 canonical sample、一个 epoch 怎样遍历这些 sample。模型结构、loss、optimizer、精度和训练步数属于其他配置 scope。

## 文件层级

仓库里的 data YAML 是**扁平文件**，不写顶层 `data:` 包装：

```yaml
action_horizon: 16
trajectory_representation: step_delta
sampling:
  mode: exhaustive

understander_image_resolution: 480
traj_align_length_m: 1.5

datasets:
- adapter: habitat_discrete_pose
  path: datasets/upload/VLN-CE-r2r
  key_action_horizon: 8
```

CLI 中的 `--set data.action_horizon=16` 使用 `data.` 表示配置作用域，不表示文件里还要嵌套一层 `data:`。

配置分两层：

| 层级 | 内容 | 原则 |
|---|---|---|
| 顶层 | 所有 source 共享的 horizon、动作/图像语义、epoch 与组合策略 | 只写确实需要统一的值 |
| `datasets[]` | 一个 raw source 的 `adapter`、`path` 和少量 source-specific 映射 | 通常只有 `adapter + path` |

## 图像加载与设备边界 { #image-loading-and-device-boundary }

数据配置继续拥有目标尺寸、相机顺序和采样规则。reader 保留原始解码图像；变换链可以返回`DecodedImageSequence` / `DeferredImageTensor`，记录尺寸、布局、裁剪和已采样的增强参数。这些载体不是模型输入张量，不应在 worker 中调用 `np.asarray` 强制展开；公共 collator 在模型设备调用 `materialize` 后，才生成原有 canonical 图像张量与 processor 输入。独立数据诊断可以显式选择 CPU。

导航 Map 和 Sharded 数据在评估模式关闭随机色彩增强，按各自配置的裁剪尺寸取中心。训练中的随机色彩和随机裁剪由数据变换链执行。
VQA、DAgger 和视频 source 的异构原始分辨率也在此边界对齐，不能先为 `stack` 在 CPU 缩放一遍。

JPEG/视频解码、EXIF 方向恢复、采集端传输编码与数据集导出仍属于读写职责。Go2 的采集端历史降采样加 JPEG 编码继续保持既有网络载荷合同；模型服务接收到的图像再按目标设备处理。训练 rank、在线推理和评测的处理顺序见[图像预处理设备](../training/runtime.md#image-preprocessing-device)。

## 最小必填字段

| 字段 | 类型 | 必填 | 含义 |
|---|---|---:|---|
| `action_horizon` | 正整数 | 是 | 每个 canonical action target 的未来步数，也是训练时唯一的 Horizon 输入；model exporter/load hook 会把它固化进 checkpoint |
| `datasets` | 非空列表 | 是 | raw source 列表 |
| `datasets[].adapter` | 字符串 | 是 | 注册过的 raw-to-canonical adapter |
| `datasets[].path` | 字符串 | 是 | 数据目录或 manifest 路径；仓库配置使用相对路径，不提交机器专属绝对路径 |

必须位于仓库外的数据使用环境变量，例如 `path: "${ENACTIVE_VLN_CE_R2R_DATASET}"`；有稳定仓库内默认位置时可写 `"${ENACTIVE_DAGGER_REPLAY_PATH:-datasets/dagger/replay.jsonl}"`。data 和 RL loader使用同一个递归展开规则；未设置且没有默认值的变量不会被猜测成机器路径，路径校验会明确报告缺失。

跨星操作、单臂仿真和浮动采集的 H16/H50 关节位置预设共用 `ENACTIVE_SIM_DATA_ROOT`。若 `DATA_ROOT` 指向数据盘的 dataset 根目录（例如 H800 的共享数据目录），在校验配置或提交训练前运行 `export ENACTIVE_SIM_DATA_ROOT="$DATA_ROOT/sim"`。该变量应指向保存这些数据源的 `sim` 目录。

最小导航配置：

```yaml
action_horizon: 16
datasets:
- adapter: habitat_discrete_pose
  path: datasets/upload/VLN-CE-r2r
```

`adapter` 不是训练目标。它只固定 raw schema、reader、物理 action width 和可提供的 target capability。同一个 `habitat_discrete_pose` source 可由 runtime 选择训练 action、普通 assistant 文本或 `high_policy_text`。

## 顶层字段

### 动作与输入语义

| 字段 | 默认值 | 适用范围 | 含义 |
|---|---|---|---|
| `trajectory_representation` | `step_delta` | 全部 trajectory；joint-position 系列必须显式填写 | `step_delta`、`chunk_anchor` 或 `absolute_target`，具体可用值由 adapter 决定；不接受旧别名 |
| `key_action_horizon` | adapter 默认值 | 支持关键动作插值的导航 adapter | raw 数据中参与构造 H 步 target 的关键动作数；`datasets[]` 可覆盖 |
| `canonical_sampling_rule` | `arc_length_v1` | 导航 pose | `arc_length_v1` 按 XY 弧长插值；`event_spatial_v1` 为原地转向、方向反转和垂直运动分配动作槽位。只用于启用 canonical alignment 的原始 pose 数据；完整规则写入统计与 checkpoint |
| `traj_align_length_m` | 不启用 | 导航 pose | `<0` 关闭，`0` 由数据自动估计目标弧长，`>0` 按指定米数做 canonical 弧长重采样；`datasets[]` 可覆盖；构建后的实际值会进入 checkpoint runtime |
| `decel_zone_m` | `1.5` | 启用 canonical action 的 sharded pose | 距终点多近时开始减速；`0` 表示不减速；`datasets[]` 可覆盖 |
| `cot_source_key` | `extra.cot` | sharded navigation | assistant 文本的 raw LeRobot 字段；`datasets[]` 可覆盖，例如 `extra.cot2` |
| `understander_image_resolution` | `480` | trajectory / VQA | 标量 `480` 表示 `270x480`；也可写 `{height, width}` 或 `[height, width]` |
| `understander_multiview` | 关闭 | 支持多视角的 navigation adapter | 当前帧多视角映射；包含 `view_keys`、`view_order`、`missing_view_strategy` |

Prompt recipe 提供图片槽位。导航轨迹必须显式提供 Model `visual_memory.history`，reader 使用`history.num_frames` 作为历史时间点数。训练解析后保存内部 `understander_memory_size`。
Data `understander_sampling` 已删除且会被拒绝；视觉历史采样统一通过 `model.visual_memory.history` 配置，详见[视觉记忆](../architecture/visual_memory.md)。

导航 Model `visual_memory.history.sampling.mode` 支持 `frame_ebbinghaus`、`frame_uniform`（显式 `window_frames` 固定记录跨度）、`arc_ebbinghaus`、`arc_eqfar`、`latest`、`random_global`、`temporal_decay`、`replan_sparse` 和 `weighted_mixed`。`weighted_mixed` 的每个 `choices[]` 都必须提供非负 `weight`，所有权重之和必须大于零；采样器按归一化权重逐样本选择一种历史布局。它不读取 task/source/instruction，不能解释为按任务路由。当前 pose/gap 合同要求 `include_current: true`。复杂策略应写在 Model YAML 的 history 分组，不在每个 source 复制。

多视角示例：

```yaml
understander_multiview:
  view_keys:
    front: video.front
    left: video.left
    right: video.right
    rear: video.rear
  view_order: [front, left, right, rear]
  missing_view_strategy: omit
```

`missing_view_strategy` 可选 `omit`、`front`、`zero`、`error`。混合数据通常用 `omit`，让没有侧后相机的 sample 回退到单前视图。迁移旧配置时，将仅由 `fallback` 指定的策略写入 `missing_view_strategy`，然后删除 `fallback`。若 `require_all_views` 为 `true`，将策略设为 `error` 后删除该字段。若为 `false`，直接删除。这份映射拥有可用的当前图像，Model `visual_memory.history.views` 从中选择历史相机，二者不互相覆盖。目前导航历史只接入 front，侧后图仍为当前帧；显式请求未支持的侧后历史会报错。`history.num_frames`表示时间点数，不由当前视角数量或旧 prompt 常量重新计算。

### 关节动作坐标 {#joint-action-coordinates}

用于离线 Actor-Critic 的 joint-position Data 可以在**顶层**声明 `joint_action_coordinates`。它按实际动作轴的顺序描述 Actor 的物理坐标，不是执行设备配置，也不改变录制动作。Stage 1 将解析后的声明保存到 checkpoint 的 `vla_metadata.json` 中，字段为 `joint_position.action_coordinates`；Data 与 checkpoint 同时声明时必须一致。

| 字段 | 含义 |
| --- | --- |
| `delta_mask` | 逐轴布尔值：`true` 用相对块起始状态的位移，`false` 用绝对目标。不要与 `datasets[].delta_action_mask` 混淆，后者用于把原始轨迹转换为 Data 选定的训练表示。 |
| `lower`、`upper` | 各轴的上下界须有限、严格递增；位移轴须关于零对称。列表长度与有效动作宽度一致，不是模型的填充宽度。它们用于动作编码，不是机器人的运动限位。 |
| `axis_units` | 可选的逐轴单位列表，与 `delta_mask` 顺序和长度相同；每项为 `rad`、`m` 或 `normalized`。 |
| `gripper_unit` | 可选的夹爪单位：`rad`、`m` 或 `normalized`。例如 ARX X5 的原始夹爪坐标为 `rad`。 |
| `source_to_robot_scale`、`source_to_robot_offset` | 先按 `源目标 × scale + offset` 转为机器人坐标，再使用对应轴的掩码和编码范围。`master` 参考系必须显式提供两者，不能从数据统计推断；`robot` 参考系不能再套一层非恒等变换。 |

例如 `joint_position__arx_x5_bimanual__h50.yaml` 沿用原有关节增量和左右夹爪标定；把它们放在 Data 中，不会改变该示例的编码数值：

```yaml
joint_action_coordinates:
  axis_units: [rad, rad, rad, rad, rad, rad, rad, rad, rad, rad, rad, rad, rad, rad]
  delta_mask: [true, true, true, true, true, true, false, true, true, true, true, true, true, false]
  lower: [-0.3, -0.3, -0.3, -0.3, -0.3, -0.3, -2.8, -0.3, -0.3, -0.3, -0.3, -0.3, -0.3, -2.8]
  upper: [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.1, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.1]
  gripper_unit: rad
```

若没有显式坐标，只有受支持的 `robot` 参考系和可信的 checkpoint 动作统计（`q01`、`q99`）才能用于推导；统计缺失或某轴范围退化时，需提供显式坐标，不用默认机型或运动限位补值。已有 Stage 1 checkpoint 若缺少这项元数据，可用动作合同匹配、带显式坐标的 Data 重新准备缓存，不需要改写 checkpoint。见[离线 Actor-Critic 的准备与拟合](../training/rlt.md#offline-stage2-actor-critic)。

这条统计回退只适用于离线准备。[在线 episode 作业](../training/rlt.md#episode-action-config)仍须显式声明后端的物理动作转换，并与 checkpoint 已声明的坐标核对；Data 不提供网关、执行能力或现场标定报告。

### Epoch、顺序与装载

| 字段 | 默认值 | 适用范围 | 含义 |
|---|---|---|---|
| `sampling.mode` | `exhaustive` | 全部 | 采样策略选择器；当前只支持 `exhaustive`，完整遍历每个 source 的有效子集 |
| `shuffle` | `true` | trajectory | 是否按 epoch 确定性打乱 |
| `datasets[].shuffle_block_frames` | 省略时沿用原采样器 | 支持按帧索引的 physical / canonical map 来源 | 按指定数量的逻辑帧划块，每轮打乱块序，块内顺序读取。所有共用该采样器的来源须指定相同的正整数 |
| `seed` | 见下文 | 全部 | 数据顺序 seed；建议需要跨入口严格复现时显式填写 |
| `shard_size` | `2048` | sharded trajectory | episode scheduler 的 shard 大小，须为正整数 |
| `group_by_length` | `false` | sharded trajectory | 是否按长度分桶，降低 batch padding |
| `length_group_bucket_count` | `64` | sharded trajectory | 长度桶数量，显式填写时要求 `group_by_length: true` |
| `batch_mixing` | `true` | sharded trajectory | 在不改变 epoch 样本集合的前提下交错 source，并尽量避免 local batch 重复同一 episode |
| `distributed_sampler_seed` | `0` | `libero_joint_action` / `joint_position` | physical map 数据的多 rank sampler seed |

seed 默认值因底层 dataset 类型而异：sharded source 固定为 `42`；mixed、VQA 和 physical map 在可用时继承 runtime training seed，否则回退 `42`；physical distributed sampler 默认 `0`。因此依赖精确样本顺序的实验应在 data YAML 显式写 `seed`，physical 数据还应显式写 `distributed_sampler_seed`。

`shard_size`、`group_by_length`、`length_group_bucket_count` 和 `batch_mixing` 要求至少一个 canonical sharded 来源。纯 map、physical 或 VQA 配置省略这些字段。

`batch_mixing: true` 启用 sharded trajectory 的 episode interleave，保持 epoch 的样本集合和 source 比例。高级 mapping 可设置 `enabled`、`active_datasets`、`samples_per_dataset`、`annotate_sample_meta` 和`episode_interleave`。后者可写布尔值或通过 `enabled`、`max_samples_per_episode_per_batch`、`buffer_size`、`max_fill_attempts`、`strict`、`identity_fields` 调整 episode 分组和缓冲。`identity_fields` 接受字符串列表。迁移旧配置时删除 `mode`、`block_size` 和`episode_interleave.local_batch_size`。本地 batch 大小来自实际训练 batch。

仅包含 sharded trajectory 来源时，训练调度器逐 source 填充 rank 尾部，使所有 rank 的样本数相同。按实际训练 batch 大小给 worker 分配整批，source 的余数集中到 worker 0，因此每个 rank 最多产生一个不完整 batch。episode interleave 开启或关闭均使用同一分片规则。`training.dataloader_drop_last: true` 只丢弃这个不完整 batch，`false` 保留它。`episode_interleave.strict: false` 允许在无法满足 episode 限额时继续装批，尾部仍由 DataLoader 处理。开启或关闭构建时的样本检查，训练样本顺序与批次均一致。

顺序访问能减少视频 seek 或反复加载 episode 时，可在各个 `datasets[]` 条目试 `shuffle_block_frames: 16`。帧块按逻辑索引划分，可能跨 episode。固定 `sample_fraction` 或切出验证集时，两条相邻逻辑记录可能对应不相邻的原始帧。每个 rank 取等长区段，`dataloader_drop_last` 决定尾部截断或补齐。切换块大小会改变批次组成和梯度更新顺序，精确续跑应保留原配置，包括字段是否省略。显式 `1` 也会选中帧块采样器。

canonical map 的 `group_by_vla_length` 与帧块采样互斥。sharded、VQA、混合流与 DAgger 回放由各自的调度器维护顺序。共享解码缓存和 worker 图像传输按输入能力启用。各路径的实测见[跨数据源装载实验](../experiments/sft-input-pipeline-2026-11-28.md)。

### 任务归一化 {#navigation-task-normalization}

`navigation_task` 是来源的语义字段，可选 `vln`、`tracking`、`objectnav`。任一来源声明该字段，或顶层声明 `navigation_normalization`，就启用任务统计合同；所有提供 action 的来源都必须填写任务，纯 VQA 来源不填写。当前支持 canonical sharded navigation 和 `dagger_replay`，要求 H16、4D、`trajectory_representation: step_delta`，不能同时启用 relative auxiliary absolute loss 或 generator relative-pose injection。

```yaml
action_horizon: 16
trajectory_representation: step_delta
traj_align_length_m: 1.5
navigation_normalization:
  stats_paths:
    vln: datasets/statistics/vln_normalization.json

datasets:
- adapter: habitat_discrete_pose
  navigation_task: vln
  path: datasets/upload/VLN-CE-r2r
- adapter: continuous_pose
  navigation_task: tracking
  path: datasets/tracking/raw
- adapter: dagger_replay
  navigation_task: tracking
  path: datasets/dagger/tracking/replay.jsonl
```

`navigation_normalization` 只接受 `stats_paths`，其 task 必须实际参与本次训练；该分组可整体省略。每个路径提供完整的 state min/max 与 action q01/q99，接受 `navigation_normalization_v1` task 表或对应 H16/4D 的 `DRONE` 数据统计。未显式指定的 task 先继承 checkpoint 同名统计，否则扫描该 task 的有效
post-transform targets；同任务的 raw/replay 合并统计，mask 和 padding 不计入。任务统计不能同时使用
source `norm_stats_path` 或顶层 `premerged_norm_stats_path`。

准确 resume 固定为实际 checkpoint 快照，要求本次任务集合与 `navigation_training_tasks` 一致。初始化权重没有任务统计时只提供权重，不会从文件名或全局统计推断任务。训练历史 token、action 标签和推理 decode 共用选定统计；评测的 `--normalization-path` 和 `--normalization-task` 是显式实验覆盖，不会改写 checkpoint。

任务统计表、统计来源和评测选择在训练或评测时解析。源 YAML 使用 `navigation_normalization.stats_paths`引用统计文件，`_navigation_normalization`、`_navigation_normalization_sources` 和 `_navigation_selections`仅用于已解析的内部配置。

### VQA 公共选项

使用 `vqa_jsonl` 时，可在顶层 `vqa:` 中声明所有 VQA source 共用的解析参数：

```yaml
vqa:
  image_roots:
  - datasets/VQA
  index_cache_dir: output/cache/vqa_dataset
  max_images: 10
  allow_missing_images: false
  max_question_chars: 8192
  max_answer_chars: 8192
  max_text_chars: 9000
  max_text_retries: 32
```

`image_roots` 补充 manifest 中相对图像路径的搜索根目录。`index_cache_dir` 保存可重建的 manifest 索引。`max_images` 限制每条问答的附件数，并受已解析的 reader 图片槽位限制。Prompt 使用实际附件，`allow_missing_images: true` 时允许用黑图替代缺失附件。额外对齐帧只用于张量布局。字符上限和重试次数用于过滤异常文本。

迁移旧配置时删除 `understander_frames`、`generator_frames`、`max_state_dim` 和 `max_action_dim`。其余 VQA 选项集中在 `vqa` 下，缓存目录统一写 `vqa.index_cache_dir`。

## `datasets[]` 条目

### 公共字段

所有 source 公开且通用的字段只有：

```yaml
- adapter: <registered-name>
  path: <directory-or-manifest>
  sample_fraction: <number-in-(0,1]>  # 可选；固定子集比例，默认 1.0
```

只有当 raw source 的语义确实不同，才增加 adapter-specific option。不要把相同顶层值机械复制到每个 entry。

### Adapter 清单

| adapter | builder 类别 | raw / 用途 | action width | target capability |
|---|---|---|---:|---|
| `habitat_discrete_pose` | canonical sharded | R2R/RxR/ScaleVLN、GOAT、OVON、Habitat-Web 等离散导航 pose | 4 | `action`、`high_policy_text` |
| `continuous_pose` | canonical sharded | Aria、Recon、SACSoN、Sekai、Tartan、Go2 等连续 pose 轨迹 | 4 | `action` |
| `isaac_matrix_pose` | canonical sharded | Isaac raw 4x4 world-from-body matrix pose | 4 | `action` |
| `point_goal_pose` | canonical sharded | DataEngine/Unreal point-goal pose；由当前位置和 episode 终点生成局部目标文本 | 4 | `action` |
| `vln_ce_pose` | canonical sharded | 旧 VLN-CE 固定 schema 兼容入口 | 4 | `action` |
| `enactive_dit_n1` | canonical map | DiT N1 LeRobot schema | 4 | `action` |
| `enactive_n1` | canonical map | N1 navigation schema | 4 | `action` |
| `enactive_n1_minti` | canonical map | N1 Minti navigation schema | 4 | `action` |
| `enactive_ce` | canonical map | CE navigation schema | 4 | `action` |
| `enactive_seg_ce` | canonical map | segmentation CE navigation schema | 4 | `action` |
| `enactive_g1` | canonical map | G1 whole-body schema | 35 | `action` |
| `droid` | canonical map | DROID trajectory schema | 8 | `action` |
| `libero_joint_action` | physical map | OpenPI LIBERO joint action | 7 | `action` |
| `joint_position` | physical map | LeRobot 双臂 joint-position control | 14 | `action` |
| `joint_position_7d` | physical map | LeRobot v3 单臂绝对关节目标 | 7 | `action` |
| `joint_position_20d` | physical map | LeRobot v3 的 20 维绝对关节目标，维度顺序见源数据 | 20 | `action` |
| `joint_position_15d` | physical map | 跨星操作，捕获臂 8 维 + 操作臂 7 维 | 15 | `action` |
| `dagger_replay` | replay | Enactive DAgger JSONL | 4 | `action` |
| `vqa_jsonl` | VQA map | JSON/JSONL 问答 manifest | 无 | `language` |
| `smoke_navigation` | test fixture | CI/烟雾测试样本 | 4 | `action` |

实际分派由 registry 中的 adapter 决定。`smoke_navigation` 用于 CI 和快速验证，CLI 从该 adapter 推导 `smoke` 标记。

允许的动作参考系同样由 adapter registry 声明，配置校验和训练解析共享该声明：

| adapter 范围 | 允许的 `trajectory_representation` |
|---|---|
| navigation pose、`dagger_replay`、`smoke_navigation` | `step_delta`、`chunk_anchor` |
| `libero_joint_action` | `step_delta`；手臂是 OpenPI LIBERO control delta，夹爪维度保持其原始绝对语义 |
| `joint_position` | `chunk_anchor`、`absolute_target` |
| `joint_position_7d`、`joint_position_15d`、`joint_position_20d` | `absolute_target` 或 `chunk_anchor`。后者要求显式提供与动作等宽的 `delta_action_mask` |
| `droid` | `chunk_anchor` |
| `enactive_g1` | `absolute_target` |

混合配置中所有 trajectory source 必须有至少一个共同允许值，否则启动前直接报错。

### Adapter-specific 字段

| adapter 范围 | 可选字段 | 说明 |
|---|---|---|
| canonical sharded navigation / `dagger_replay` | `navigation_task` | 显式任务名；启用任务归一化，见上文 |
| canonical sharded navigation | `norm_stats_path` | 显式动作统计路径；省略时尝试 `<path>/meta/enactive_norm_stats.json` |
| canonical sharded navigation | `key_action_horizon`、`traj_align_length_m`、`default_instruction`、`cot_source_key`、`decel_zone_m`、`step_selection` | 覆盖对应顶层语义；`default_instruction` 强制替换没有目标文本的数据指令；`step_selection: stop` 仅额外遍历每个 episode 末步并复用 full source stats |
| canonical sharded navigation | `step_index_path` | 显式 NPZ 采样索引。使用 `step_selection: all` 和 `sample_fraction: 1.0` |
| `dagger_replay` | `correction_only` | `true` 时只读取 correction 样本 |
| `libero_joint_action` | `norm_stats_path`、`require_all_episodes`、`episode_cache_size` | OpenPI LIBERO stats 和 episode 装载策略；当前一个配置只能有一个 physical source |
| joint-position 系列 | `image_views`、`instruction_override`、`delta_action_mask`、`require_all_episodes`、`data_file_cache_size`、`video_file_cache_size`、`video_decode_threads` | `image_views` 必填。`instruction_override` 仅替换 episode/user instruction。14D `chunk_anchor` 默认采用双臂合同 `[6 arm delta, 1 gripper absolute] x 2`。7D 和 20D 需要显式等宽布尔 mask 且至少一项为 `true`。`absolute_target` 的 mask 可省略或全为 `false`。`video_decode_threads` 默认 `1`。多个 source 必须使用相同 adapter 并共享物理合同。 |
| `vqa_jsonl` | `include`、`exclude`、`image_roots`、`name` | 目录内的 manifest 发现规则、source-local 图像根和日志名称。旧 `glob` 改为 `include` |
| canonical map navigation | `key_action_horizon`、`traj_align_length_m` | 覆盖关键动作数和 canonical 弧长 |

`default_instruction`、`cot_source_key`、`decel_zone_m`、`step_selection` 和 `step_index_path`的 source override 仅由 canonical sharded adapter 消费。顶层 `cot_source_key` 也要求至少一个 canonical sharded 来源。`require_all_episodes` 属于支持部分 episode 数据的 reader。ManuFacet reader 固定要求完整数据。

`joint_position` 示例：

多相机时间历史由 Model 的 `visual_memory.history` 选择，不在每个 Data source 复制采样配置。默认
timestamp 策略依据 episode 原始 `timestamp` 选择目标时间之前最近的观测；按记录采样的策略使用
episode 内的数据行。多路 RGB 与可选 proprio 使用同一组行索引，最末一项为当前观测；时间差始终由原始时间戳计算。原始相机可以有不同分辨率，图像预处理仍由 model feature adapter 拥有。`views: all` 选择当前数据实际提供的标准相机；显式相机列表缺失时拒绝启动，不用其他相机替代。历史选择与导航复用同一个底层 selector。唯一入口是 `model.visual_memory.history`；操控还支持`frame_ebbinghaus`（`k: 0` 为均匀选择）、`frame_uniform`（显式 `window_frames` 固定记录跨度）、`latest`、`replan_sparse`、`random_global`、`temporal_decay`及由这些模式组成的 `weighted_mixed`，详见[操控历史采样](../architecture/visual_memory.md#manipulation-history-sampling)。缺少 XY 轨迹的操控输入拒绝 arc 模式；所有模式必须保留当前观测。Data 和 checkpoint runtime 中的`understander_sampling` 不再被接受；训练、checkpoint 写入和推理统一读取 Model history。该选项不改变 action horizon、动作参考系、样本顺序或 normalization 统计。

`libero_joint_action` 通过同一 Model history 配置读取 LeRobot v2 episode 内的历史图像和状态；相机为`base`、`left_wrist`。启用历史时 episode parquet 必须包含真实 `timestamp`，不会用 `frame_index / fps`伪造观测时间；未启用历史时仍只读取当前相机、状态和动作所需列。

```yaml
action_horizon: 10
trajectory_representation: chunk_anchor
understander_image_resolution: 224
distributed_sampler_seed: 0

datasets:
- adapter: joint_position
  path: datasets/red_cube_on_green_20260813
  instruction_override: Place the red cube on the green cube.
  image_views:
    base: observation.images.front
    left_wrist: observation.images.left
    right_wrist: observation.images.right
  require_all_episodes: true
  data_file_cache_size: 1
  video_file_cache_size: 3
  video_decode_threads: 1
```

`joint_position` 的 `chunk_anchor` 不是 horizon 内逐点增量。对每个样本，mask 为`true` 的未来关节目标统一减去该样本当前 `observation.state`；mask 为 `false` 的夹爪维度保持绝对值。

在读取样本和计算统计前，reader 校验每个参与相减的轴。`observation.state` 和 `action` 在对应位置须提供相同、唯一的物理轴名，已声明的单位和夹爪约定须一致。缺失名称或 `d0`、`d1` 等位置占位符不能标识关节。mask 为 `false` 的目标可以有独立的轴名。若使用 `absolute_target` 读取主臂目标，可在源上设置 `action_reference_frame: master`，并保留主臂 action 和从臂 state 各自的轴序。

joint-position 归一化统计使用各 source 保留的完整 episode。`sample_fraction` 选择每个 epoch 遍历的固定锚点子集。状态和 `absolute_target` 动作每帧统计一次。`chunk_anchor` 动作按锚点统计 horizon 内的有效目标，排除 episode 尾部的重复 padding。跨 source 按各字段的统计行数合并均值和总体标准差。`q01` 取各 source 分位数的最小值，`q99` 取最大值。

adapter 还会把 LeRobot 帧级 `task_index` 通过 `meta/tasks.parquet`（或 v3 分片 tasks parquet）解析为
canonical `cot`。`cot` 是共享 sample ABI 的字段名，不限定为 chain-of-thought；在 Pi0.5 subtask
recipe 中，它明确承载当前 semantic subtask。episode metadata 的首个 `tasks` 文本仍作为总体`instruction`。有效的 subtask 数据应包含多个 `task_index -> subtask` label，并让 data frame 的`task_index` 随阶段变化。若数据只含一个 task label，例如 `fold the cloth`，则样本会退化成`instruction == "fold the cloth"` 且 `cot == "fold the cloth"`；这表示缺少分阶段 subtask 标注，不应被解读为已经包含有效 subtask 或 CoT。Pi0.5 action-only runtime 使用 `context_mix: {none: 1.0}`，因此在 tasks metadata 缺失时仍可读取 episode instruction；`cot_fut_gen` 等需要 subtask label 的 runtime会拒绝这类 fallback，避免静默训练错误 label。默认 14 维双臂 mask 为：

```yaml
# 默认值，仅在非标准布局时才需要显式写出
delta_action_mask:
- true
- true
- true
- true
- true
- true
- false
- true
- true
- true
- true
- true
- true
- false
```

归一化统计必须由转换后的有效 H-step target 生成，episode 尾部 padding 不进入统计。checkpoint 的`vla_metadata.json` 会同时保存 `representation`、`delta_mask` 和相对锚点；在线 policy decode 再用当前
state 把 mask 指定维度的 delta 还原为 `absolute_target`；默认双臂 mask 的夹爪不做加法。旧的 `relative` / `absolute` checkpoint 继续按其自身 metadata解码，不能用新配置重新解释。

### ManuFacet-1K 电子装配 {#manufacet-1k}

`enactive train pi05 manufacet-h16` 的 Data preset 读取 `Facet0-1` 至 `Facet0-20`，每个 epoch 覆盖 25,153 个 episode、34,663,189 帧。`ENACTIVE_MANUFACET_ROOT` 可以指向这批发布数据的本地副本。三路当前帧按发布视频中的帧序号读取，依次是 `view1`、`hand`、`view2`。指令取自各 episode 的 `language_instruction`。

`manufacet_eef_action` 保留 13 维状态（末端位姿、夹爪、六维力与力矩）和 7 维绝对动作目标（末端位姿、夹爪）。H16 窗口从当前帧开始，末端重复填充的位置由 `action_is_pad` 屏蔽。配置使用全量发布数据的逐轴 q01/q99。`shuffle_block_frames: 16` 按短块打乱每轮顺序，块内连续解码以减少三路 H.264 随机 seek。设为 `1` 即逐帧打乱。分布式采样按各 rank 等长所需补齐或截断轮末尾数。

预计算统计保存在 `enactive/data/trajectory/assets/manufacet_1k.json`。`tools/data/compute_manufacet_1k_stats.py`也默认使用该输出位置。

在 8 张 H800 上从官方 base 训练两轮的完整命令、数据加载对照和 GPU 吞吐见[ManuFacet H16 训练记录](../experiments/pi05-manufacet-2026-11-28/throughput.md#launch-h16)。

### ManiSkill 9D 状态 / 8D 关节控制器命令

`maniskill_joint_action` 读取原始 LeRobot v2.1 内嵌图像 schema：`image`、`wrist_image`、`state: [9]`、`actions: [8]` 以及 episode/task 元数据。它按 `step_delta` 原样保留录制的 `pd_joint_delta_pos` 控制器命令，不会减去 state、不会将命令转换为绝对关节位置、不会裁剪坐标，也不要求 state 与 action 宽度一致。数据通过 `control_action_physical_v1` 进入现有的 physical-map registry、model feature adapter、collator 与 trainer。

使用 `scripts/configs/data/maniskill__joint_delta__h10.yaml`，并将 `ENACTIVE_MANISKILL_DATASET` 指向经过验证的数据集根目录。`norm_stats_path` 可指定其既有统计文件，默认使用根目录下的 `norm_stats.json`。统计值直接读取，不重新计算。物理维度宽度与算术合同会保存在 checkpoint 元数据中。当 `require_all_episodes: true` 时，reader 会检查 episode 覆盖是否完整。

该 adapter 暴露两个显式数据源选项：

- `normalization_arithmetic: float64`（默认；也接受 `float32` 和 `float32_input_float64_stats`）：在模型输入进行类型转换之前，将原始统计运算精度一直保持到状态离散化阶段。该声明随 state/action 统计以及样本元数据一并保存；若与统计文件中的声明冲突则直接拒绝。显式混合选项将输入保持在 FP32 而统计保持在 FP64：归一化在减法处提升精度；反归一化先在 FP32 中计算 `(x+1)/2`，再在乘法处提升至 FP64。现有的 `float32`/`float64` 行为与 adapter 默认值保持不变。checkpoint `normalization.json` 中的同一逐条目声明决定推理时的归一化算术，独立于模型参数与激活精度。
- `supervise_repeated_action_tail: true`（默认）：与原始配方一致，对用于填满 chunk 而重复的末端动作施加监督。这些合成尾部位置的 `action_is_pad` 仍保持 `true`；该独立能力只控制监督范围，绝不将其标注为额外的实测物理步。显式设为 `false` 可保留共享的仅监督有效步行为。

数据集同时保留两路相机图像与原始 FP32 物理向量；模型预处理负责缩放、tokenization、归一化 padding 与 loss mask。这些选项并不代表模型数据增强、随机采样、优化器或闭环环境行为与另一实现完全一致，后者需要另行实测对比。

### 20D LeRobot v3

`joint_position_20d` 读取等宽的 20D `observation.state` 和 `action`。源数据声明各通道的名称与顺序。
registry 未指定归一化夹爪索引。统计中的 `valid_dim` 和 checkpoint `modalities.action.joint_position.shape`分别保存 `20` 和 `[20]`。共享 checkpoint 加载器会检查 manifest 中显式声明的 `runtime.valid_action_dim`是否与该 shape 一致。模型内部 padding 不改变物理动作宽度。

### 单臂 7D LeRobot v3

`joint_position_7d` 复用 `joint_position` reader、`joint_position_physical_v1` sample 和`joint_position` checkpoint metadata 合同。它不新增 trainer、模型或 checkpoint 格式。
Registry 显式声明 joint-position 合同、7D width 和第 7 维归一化夹爪；配置校验依据合同，不依赖数据集名称。`joint_position` 的 14D width 和双臂 chunk-anchor 默认 mask 保持原样。

输入合同是 `observation.state: [7]`、`action: [7]`，顺序均为六个关节角（弧度）和一个`[0,1]` 夹爪开度。`action` 是绝对目标，不是速度、力矩或每步增量；不会从 state 重建目标，不会缩放关节角，也不会裁剪越界夹爪。宽度不匹配、非有限值和越界夹爪会报错。共享动作合同对绝对目标也要求 state/action 宽度相等，不能把 force/wrench 追加到 state。`observation.wrist_wrench`、valid/timestamp 和其他平台 telemetry 保留在原始数据中，当前不进入模型输入或 normalization。两路相机通过 `image_views.base` 和 `image_views.left_wrist` 显式映射；
reader 支持 export 的 HWC 视频 metadata 和既有 CHW layout，checkpoint 的分辨率统一为 `[width,height]`。

训练目标可选 `absolute_target` 或 `chunk_anchor`，原始数据在两种模式下都必须是绝对关节目标。
7D 的 `chunk_anchor` 必须显式设置 `datasets[].delta_action_mask`，例如`[true, true, true, true, true, true, false]` 表示六个关节相对当前 state、夹爪保持绝对开度。若显式将夹爪设为 delta，转换后允许负值；`[0,1]` 范围检查针对原始 state/action，不能施加于 delta。统计只覆盖实际选中的完整 episode；chunk-anchor 统计来自转换后的有效未来目标，尾部 padding 不计入。训练 feature adapter、checkpoint metadata 和在线 decode 共用同一 mask，在线输出会恢复为平台需要的绝对目标。

单臂 SIM 训练配置位于 `scripts/configs/data/`，可选 `joint_position_7d__sim_single_arm__h16.yaml`或 `joint_position_7d__sim_single_arm__h50.yaml`。两份配置均使用 `chunk_anchor`，分别预测 16 步和 50 步。单臂数据输出形状为 `[H,7]`。
episode 尾部重复末个目标，并通过 `action_is_pad` 屏蔽无效步。共享 feature adapter 可将 state/action补齐到模型宽度，物理有效维度仍是 7，padding 不参与 loss。Checkpoint 保存 7D action/state metadata、维度名、所选动作参考系与 mask、normalization 和 data-owned `action_horizon`；初始化 checkpoint 的 horizon必须通过既有配置兼容检查；Windows 绝对路径和展开后的环境变量路径同样参与校验。7D 数据配置不会把现有 14D checkpoint 自动转换为单臂 checkpoint，实际模型支持、完整训练和平台执行仍需在对应集成中验证。

Windows 缓存和 scheduler sidecar 使用 `enactive.core.common.file_lock.FileLock` 的真实进程锁，
POSIX 使用 `flock`，Windows 使用 `msvcrt.locking`；阻塞获取会等待释放，非阻塞竞争会抛出`BlockingIOError`。异常退出会关闭句柄并释放锁。锁文件是持久协调点，参与进程不能删除或截断它们；这些核验针对本机文件系统，不构成跨主机网络文件系统的锁保证。

Windows 客户端环境与训练环境分别管理。数据读取、CLI help/config/dry-run 成功仅证明这些路径可用，不代表已加载真实 VLA 权重或支持完整 Windows CUDA/DDP/FSDP 训练；训练仍需匹配的模型权重、Torch 与对应运行时依赖。单臂 physical reader 使用 PyAV，不要求加载其他 map reader的 Decord。通用 online evaluation worker pool 仍读取 Linux `/proc/self/cgroup`，当前不作为
Windows 支持范围；客户端通信和本地数据验证不依赖该 worker pool。不要为客户端或文档检查同步整套训练依赖，也不要修改仿真器的 BSK Python 环境。

通用 normalization 只拥有 action/state 统计。仅当 runtime 显式启用 relative auxiliary absolute loss 时，训练启动才会从同一份最终 step-delta action 积分得到 trajectory，并用 `RunningStats` 跨 worker、跨所有全步 trajectory source 合并 q01/q99。该统计写入本次输出目录的 `traj_stats.json`，不会读取第一个数据集的原始 sidecar，也不会改写用于在线推理反归一化的 checkpoint normalization metadata。

三个规范值只描述参考点，不描述机器人类型：

| 值 | 第 `i` 个 action 的参考点 | 典型用途 |
|---|---|---|
| `step_delta` | 第 `i-1` 个轨迹点 | 导航局部增量、OpenPI LIBERO 手臂控制增量 |
| `chunk_anchor` | 本次 sample 的当前 observation/state | 导航 ego waypoint、绝对关节数据转换后的 OpenPI-style chunk delta |
| `absolute_target` | 环境坐标原点或机器人关节零位 | 原生绝对 pose / joint target |

`absolute_target` 不表示“相对 episode 第一个采样点”。若某个数据源真以 episode 起点为锚，必须先在 adapter 中转换并声明新合同，不能借用这三个名字猜测。底层 `action.delta_pose`、`action.abs_pose` 是历史存储键，不是可写入新 YAML 的表示别名。

## R2R、DAgger 与 High Policy

原始 R2R expert 和 DAgger 混训时，R2R 应使用 `habitat_discrete_pose`，DAgger JSONL 使用 `dagger_replay`。默认完整遍历：

```yaml
action_horizon: 16
traj_align_length_m: 1.5
datasets:
- adapter: habitat_discrete_pose
  path: datasets/upload/60cm_15deg/VLN-CE-r2r
  key_action_horizon: 8
- adapter: dagger_replay
  path: datasets/dagger/corrections_only.jsonl
  correction_only: true
```

这里不需要 `HIGH_POLICY_VLN_CE` 或 `profile`。是否训练 High Policy 由 runtime objective 决定，同一份 data YAML 不变：

```yaml
runtime:
  objectives:
    action: 0.0
    language:
      weight: 1.0
      target: high_policy_text
```

未启用任务归一化时，只含 `dagger_replay` 的配置须提供顶层 `premerged_norm_stats_path`，让 replay 使用 policy checkpoint 或 base 数据的归一化统计。启用任务归一化时可从 replay 计算统计，或通过 `navigation_normalization.stats_paths` 显式提供。

DAgger 采集将训练标签的表示写入 `teacher_action_contract.trajectory_representation`。`step_delta` 逐步记录当前朝向下的平移和转角。`chunk_anchor` 将这串运动积分为相对采集起点的姿态，例如 16 个直行步共前进 1.5 m 时，最后一个标签的前向坐标为 1.5 m。训练回放要求标签、记录和 Data 选定的表示一致。旧 `step_delta` 记录可继续读取。旧 `chunk_anchor` 记录若只有顶层表示，须依据可验证的原始 teacher 轨迹迁移，或重新采集。

同时配置 base 轨迹和 `dagger_replay` 时，可用 `dagger_exclude_base_trajectory: true` 让 base 仅提供归一化统计，训练批次排除 base 轨迹样本。旧 YAML 的 `dagger_base_weight: 0` 迁移到这个布尔字段。旧正值可删除该项，恢复完整遍历 base 样本。每个来源的用量可单独用 `sample_fraction` 调整。

DAgger offset cache 自动使用 `${XDG_CACHE_HOME:-~/.cache}/enactive/data/dagger-index`。命中缓存仍校验完整源内容。JSONL 与引用图片在训练期间应保持不变。VQA reader 使用自己的 `index_cache_dir`。

通过 `enactive train --resume` 恢复训练时，Trainer 默认跳过已消费的 batch。含 DAgger replay 的新 SFT checkpoint 在 `checkpoint_manifest.json` 写入 `dagger_replay_identity` v2。摘要覆盖实际使用的 replay JSONL 内容、纠偏过滤、Map 训练子集的有序索引，以及混合数据的组件顺序、有效样本数、固定子集和混合调度参数。原样迁移 replay 目录后可以更新 Data YAML 中的路径并继续恢复。调用方需保留引用图片与 base/VQA 数据、来源对应关系、采样器设置和训练拓扑（包括 batch size、梯度累积、rank 和 DataLoader worker 数）。

身份不符时，默认恢复会拒绝跳到旧 batch 位置。v1 身份以及当前使用 replay 但没有身份字段的旧 checkpoint 也会拒绝默认恢复，因为它们无法校验混合调度。若要保留训练步数和优化器状态，启动时设置 `IGNORE_DATA_SKIP=true`，Trainer 从本次起始 epoch 的第一个 batch 读取。随后写出的 v2 身份记录 `batch_offset_reset: true`。从带 replay 身份的 checkpoint 改用全 base 数据时，该字段只保留版本和重置标记。后续仍需显式设置 `IGNORE_DATA_SKIP=true`，因为旧步数无法推回实际消费位置。使用 `--init` 可以从已有策略权重开始一条新的训练进度。

多 rank 的 Iterable 混合如果在 iterable 组件后接 map 组件，v2 摘要还绑定 map 分片的排列算法。该算法更新前写出的这类 v2 checkpoint 会触发身份不符，可以用同一个 `IGNORE_DATA_SKIP=true` 恢复流程重置数据位置。单 rank 和纯 map 来源的分片继续沿用原算法与摘要。

若只想使用某个 source 的部分数据，直接为该 source 配置 `sample_fraction`。例如固定使用 10% R2R，同时完整使用 DAgger replay：

```yaml
action_horizon: 16
sampling:
  mode: exhaustive
datasets:
- adapter: habitat_discrete_pose
  path: datasets/upload/60cm_15deg/VLN-CE-r2r
  sample_fraction: 0.1
- adapter: dagger_replay
  path: datasets/dagger/corrections_only.jsonl
  correction_only: true
```

## Trajectory 与 VQA 混训

不同 canonical target 可以出现在同一 `datasets` 列表，route 会从 adapter capability 自动推导：

```yaml
action_horizon: 16
vqa:
  image_roots: [datasets/VQA]
  index_cache_dir: output/cache/vqa_dataset
  max_images: 10

datasets:
- adapter: habitat_discrete_pose
  path: datasets/r2r
- adapter: vqa_jsonl
  path: datasets/VQA/processed
  include:
  - "**/*.jsonl"
```

VQA reader 生成 LM-only sample。共享 collator 在混合 batch 使用轨迹 tensor 的布局来填充 VQA 行。纯 VQA batch 使用 Model 的 state/action 宽度与 Data 的 `action_horizon`。两种情形的 VQA action mask 都为零。
builder 根据 adapter 自动选择混合执行，每个 source 都按自己的有效样本数进入 exhaustive epoch。

## Epoch 采样合同

`sampling.mode: exhaustive` 可以省略。每个 source 先按 `sample_fraction` 形成固定子集，再构造 global epoch：

```text
effective_source_size = max(1, floor(source_size * sample_fraction))
global epoch sample set = 所有 source 的 effective subset 之和
```

`sample_fraction` 默认为 `1.0`，必须位于 `(0, 1]`。子集由 data seed 确定，在 epoch 之间保持不变，并且在 DDP rank / DataLoader worker 分片之前选出；它控制一个 source 本轮训练多少不同样本，不表示该 source 在混合数据中的目标占比。composer 按 effective size 生成有限 schedule，再按 epoch 确定性重排并分给 rank/worker。`batch_mixing` 和长度分桶只改变顺序，不改变 sample set。由此得到：

- runtime `num_train_epochs: 1` 且 `max_steps: -1` 完成一个由数据真实长度决定的 epoch；
- data YAML 不保存 `max_steps`，短跑只在 runtime 写 `training.max_steps`；
- `sampling_weight` 已退休，出现时启动校验会失败；
- Data YAML 已移除 `forward_keep_rate`。Exhaustive epoch 会完整遍历有效子集；
- 除 sharded 训练的 rank 尾部填充外，rank 与 worker 按无放回分片。每个样本的稳定 RNG key 不包含 rank、worker、world size 或 local
  batch 位置，因此改变拓扑不会改变同一逻辑样本的 context 与 action-flow 的 flow noise/time；epoch 和重复采样 cycle仍会有意改变该 key。

多 rank 的 Iterable 混合用全局组件顺序确定 map 来源的排列。各 rank 和 worker 从同一排列取各自的位置。一个 rank 没有某个 iterable 组件的样本时，后续 map 组件仍保留原来的排列槽位。

RNG 使用固定结构标签、组件序号和组件内逻辑位置，不使用数据路径、JSONL 文件名或数据集显示名称，也不要求额外填写 `dataset_id`。map 子数据集继续使用 composer 的 sample-index 身份；iterable 子数据集通过已有 child key 参与外层身份计算，保留各层组件序号，避免不同源的相同 episode/step 相互碰撞。路径和名称仍可出现在诊断 metadata。

固定内容、记录顺序、筛选/子集、组件排列、seed、epoch/cycle、shape/dtype 和运行环境时，搬迁目录或改名不改变 context 与 action-flow 的 flow noise/time。去掉路径后的具体随机值不保证等于旧版本；Gaussian/Beta 分布与随机消费者算法不变。纯训练与混合训练、数据或组件重排不承诺相同 key，也不承诺 dropout、augmentation 或整条优化轨迹确定性。

`sampling.mode` 作为公共策略选择器继续保留，默认值为 `exhaustive`，便于未来增加新的明确模式。当前任何其他值（包括已退休的 `weighted`）都会在启动校验时失败。resolved config、dataset 日志和 `sampling_contract()` 会显示 source size、sample fraction、effective size 与 epoch samples。

## Canonical history 与 checkpoint

`traj_align_length_m` 是训练数据请求，在线推理真正读取的是训练结束后写入`checkpoint_manifest.json` 的已解析事实：

```json
{
  "runtime": {
    "canonical_history_target_path_length_m": 1.5,
    "canonical_sampling_rule": {"version": "arc_length_v1"}
  }
}
```

- 正数配置原样成为已解析值；
- `0` 会先从实际数据估计，再把最终正数写入 manifest，不能写 `0`；
- canonical alignment 已启用但 builder 没有解析出正数时直接失败，不使用隐藏的 `1.5` fallback；
- 关闭 canonical alignment 时显式写 `null`；
- 混合 trajectory builder 必须得到同一个值，`1.5`、`2.0` 或关闭状态不能混成一个 policy artifact；
- writer 只读取 dataset builder 的结果，不从 model/runtime 参数或 adapter 名推断。

Map 数据先解析每个 source 的覆盖值，再由实际启用的 transform 提供 normalization statistics。关闭 canonical alignment 的 source 使用自身动作统计，不读取以前实验留下的 canonical 缓存；启用时缓存按 horizon、目标弧长、采样规则、减速区间和有效动作维度隔离。聚合和 open-loop 一致性检查读取构建后的统计，使用显式 evaluation dataset override 时仍保留 checkpoint 的 normalization 合同。

navigation 训练 checkpoint 缺少该字段或保存非法数值时，`enactive ckpt validate` 会失败，避免在线推理静默退回固定 key window。

`canonical_sampling_rule` 的默认选择保留 XY 弧长算法；只有显式设置 `event_spatial_v1` 才采用事件采样。事件模式的原始窗口最多包含 128 次状态转移，H 个动作表示几何路径而非 H 个模拟器 tick。每段转向小于 180°；事件多于 H 时，future 保留最早的 H 段，history 保留最近的 H 段。静止等待没有持续时间标签。规则中的这些参数固定并完整写入统计合同，不是额外可调参数。

训练、统计、服务历史 token、RL rollout history 与 open-loop 使用同一规则。混合 builder 的规则必须相同；open-loop 从 checkpoint 固定目标距离与规则，不从 q99 猜目标，也不接受 source 覆盖距离。缺少采样规则的 canonical checkpoint 必须先核实原训练算法；`enactive ckpt repair-canonical-history <checkpoint> --target-path-length-m 1.5 --sampling-rule arc_length_v1` 会显式记录已确认的合同，不能把未知样本自动解释为事件采样。

DAgger replay 已保存 teacher 动作，无法重新恢复原始运动事件；因此事件模式不能与 DAgger replay 混合。EVTBench 的 PID nominal teacher 标签继续使用其原合同。该数据选项不声明 simulator 能按顺序执行所有事件，原生执行能力限制见 [Simulator](../closed_loop/simulator.md)。

## 运行时内部补全

用户 YAML 只保存稳定语义。`normalize_dataset_config()` 会从 adapter registry 内部补全：

```text
kind + storage + execution + implementation key + action width + target capabilities
```

这些字段用于选择 canonical map、canonical sharded、physical、DAgger 或 VQA builder。`valid_action_dim` 从提供动作目标的 adapter 推导并写入 checkpoint runtime metadata。纯 VQA 没有有效动作宽度。

以下字段禁止出现在公开 data YAML：

- 路由和实现字段 `kind`、`profile`、`storage`、`execution`、`supervision`、`type`、`metadata`。
- 退休采样字段 `weight`、`interleave_weight`、`sampling_weight`、`hist_action_horizon`。
- 已解析动作宽度 `valid_action_dim`、`effective_action_dim`、`policy_action_dim`、`actual_action_dim`。
- 模型和训练字段 `max_steps`、`vla_loss_weight`、attention、precision、optimizer、EMA 等。

## 校验与排查

先校验组合，再构建样本：

```bash
enactive config inspect --model default --data <preset-or-yaml> --runtime default
enactive config validate --model default --data <preset-or-yaml> --runtime default
enactive data inspect <preset-or-yaml> --check-paths
enactive data warmup-trajectory-stats <preset-or-yaml>
```

`config validate` 检查 scope、adapter、horizon 和路径；`data inspect` 解析真实 source；`warmup-trajectory-stats` 只用于需要预计算 sharded trajectory stats 的配置。长训练前再用统一训练入口做 `--dry-run --print-cmd`。

新增 adapter 或公开字段时，必须同步 adapter registry、validator、真实 DataLoader/optimizer-step 测试、本页和[新增数据 Adapter](../development/add_data.md)。

## Isaac 原始矩阵位姿

当 LeRobot episode 的 `action` 列以米为单位存储刚体 `4x4` **world-from-body** 变换矩阵时，使用 `adapter: isaac_matrix_pose`。显式源坐标系约定为机体 **+x 向前、+y 向左、+z 向上**，正 yaw 为绕 +z 逆时针旋转。adapter 在进入共享的相对位姿、规范弧长和归一化变换之前提取位置与 `atan2(R[1,0], R[0,0])` 航向角，并丢弃 pitch 与 roll。这保留了世界坐标下的竖直高度并生成标准的 4 维导航动作，不用于训练六自由度飞行控制器。

```yaml
action_horizon: 16
traj_align_length_m: 1.5
datasets:
- adapter: isaac_matrix_pose
  navigation_task: tracking
  path: "${ENACTIVE_ISAAC_DATASET}"
```

默认图像字段为 `video.front`。当原始视频使用其他字段名时，通过现有映射显式声明，例如 `understander_multiview.view_keys.front: observation.images.front`。可选的左、右、后相机沿用与其他导航 adapter 相同的显式视角映射和缺失视图策略，不会自动重命名或镜像任何相机。原始内参/外参列仍可供 loader 读取，但不会追加到 4 维导航状态中，也不会被解释为独立动作布局。adapter 直接读取原始 parquet 与视频文件，不重写源数据。

CI 覆盖了刚体矩阵校验、带符号机体坐标轴、yaw 缠绕、pitch/roll 投影、真实 parquet 与四视角 MP4 加载、任务统计、collation 以及 CPU optimizer step。源矩阵约定是显式声明的；集成验证时暂未获取真实 Isaac episode，接入新导出数据前请先核实录制器的坐标系约定。单帧数据集无法自行估计方差，必须显式提供统计文件。

## 完整 Episode 与序列窗口 { #complete-episodes-and-sequence-windows }

`sequence` 改变跨 rank 和 worker 调度的基本单元；省略时保持常规的独立单步训练。声明支持序列训练的模型可使用：

```yaml
sequence:
  mode: full_episode
```

此时每个样本包含一个完整的非空 episode（从第 0 帧开始），每个真实时间步均参与监督。一个 batch 保持稳定的 episode 行，仅在尾部对较短 episode 做 padding；非活跃承载槽位不能更新记忆或贡献 loss。`length`、`stride` 和 `pad_tail` 不适用于 `full_episode`。通用数据合同也支持显式指定正值 `length` 和 `stride`（以及可选 `pad_tail: true`）的固定窗口；具体可训练的模式由所选模型决定。

序列数据要求使用 canonical sharded adapter 且 `step_selection: all`，不能使用 `step_index_path`、单步 DAgger replay、VQA 或 physical map 来源。`sample_fraction` 按完整 episode/窗口筛选，而不是筛选序列内部帧。归一化统计仍消费规范物理目标；序列 padding 与重复尾部承载槽位绝不会产生额外统计样本。无 payload 续训会跳过已完整消费的序列样本，并保留剩余每个物理时间步的 RNG 身份。

多源采样为序列中的每个时间步生成训练随机键，由外层采样键与该步的物理位置共同确定。采样 epoch、来源或重复采样轮次变化时，逐步随机键也随之更新。

Runtime 拥有 `sequence_tbptt_segment_length`，即每个反向传播分段包含的正整数时间步数；它不会截断数据 episode，对固定窗口模式而言不得超过 `sequence.length`。此时 `per_device_train_batch_size` 按序列数计数；`action_horizon` 仍表示每个时间步的未来目标步数，保持独立字段。序列 collation 拒绝底层 collator 丢弃或重排样本行。

`enactive__vln_full_episode__h16` 是最小数据 preset；`enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt` 模型 preset 与 `vla__action_flow_memory_ttt_episode` runtime preset 演示了循环 action-flow 训练。将 `model.source_checkpoint` 指向待扩展的策略；初始化导出会保留其视觉架构、添加循环记忆，并在 checkpoint generator 配置中记录 `flow_matching_padding_mode: valid_only`。模型的 `generator_memory` 映射原样保存为 checkpoint 自有的记忆配置。

如需联合训练 generator，可覆盖 `runtime.train_architecture=full` 和 `runtime.tune_dit=true`。可选的速度蒸馏需显式配置 `runtime.policy_teacher_checkpoint`、`runtime.policy_teacher_prompt_path` 以及正值 `runtime.policy_distillation_weight`；权重为零时不加载 teacher。teacher 保留自身的视觉历史；student 与 teacher 共享 episode 身份、动作、mask、归一化以及 flow noise/time，由所选模型校验两者的物理动作合同。循环 action-flow 当前仅支持完整 episode、action 和/或表征目标（不含 language loss）、不启用 RTC，且关闭 gradient checkpointing 与 FSDP。
