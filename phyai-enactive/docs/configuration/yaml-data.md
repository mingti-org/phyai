# 数据 YAML 逐文件索引

`scripts/configs/data/` 中的 68 份配置供训练或数据检查时选择。表中的 **H** 是顶层 `action_horizon`，与文件名末尾的 `__hN` 对应。**来源数**按 YAML 锚点展开后的 `datasets[]` 条目计数。同一路径若分别用于全轨迹和末步采样，算两个来源。

## 数据合同与组合规则

- **Data YAML** 采用扁平结构，直接写正整数 `action_horizon` 和非空 `datasets` 列表。每个来源用 `adapter` 和 `path` 指定读取方式与目录或清单。`enactive/data/vla.py` 的 `read_dataset_config()` 读入 YAML 并展开环境变量，`normalize_dataset_config()` 按 `enactive/data/adapters.py` 的注册信息分派轨迹、问答或混合数据。`${VAR:-默认路径}` 有回退值，`${VAR}` 需要在数据所在机器设置。[字段与读取合同](../data/configuration.md)
- **训练的预测步数 H** 只由 Data 指定。固定关键动作窗口中的 `key_action_horizon` 计原始动作数，例如同样取 8 个关键动作可构造 H16 或 H32。`step_delta` 表示逐步增量，`chunk_anchor` 以当前观测为锚，`absolute_target` 为绝对目标。导航当前视图用 `understander_multiview` 映射，关节数据用 `image_views` 映射。历史帧数和采样方式由 Model 的 `visual_memory.history` 选择。[视觉记忆](../architecture/visual_memory.md)
- **同一次训练的动作来源**须共享有效动作宽度和支持的 `trajectory_representation`。兼容的分片轨迹（sharded）和按索引读取的轨迹（map）可组合。物理操作数据走独立读取方，多源关节数据还须使用同一适配器并匹配动作合同、状态宽度、相机映射和帧率。`vqa_jsonl` 只提供语言监督，其动作掩码为零。Model 定义结构，Runtime 的 `objectives` 选择动作或文本监督，Accelerate 选择分布式拓扑。[训练组合](index.md) · [数据与训练目标](../data/index.md)
- **每个 epoch** 按 `sampling.mode: exhaustive` 遍历，省略时相同。各源先按 `sample_fraction`（默认 `1.0`，范围 `(0, 1]`）选出固定子集。各子集的有效样本数决定混合占比，`batch_mixing` 和长度分桶调整顺序。核算注释中的预计占比时，以当次读取到的有效样本数为准。[采样合同](../data/configuration.md)
- **导航轨迹的目标弧长**由 `traj_align_length_m` 指定。正值以米为单位，`0` 由数据估计，负值关闭对齐。启用对齐的分片位姿源按弧长重采样，混合轨迹读取方需要得到一致的规范距离与采样规则。来源声明 `navigation_task` 时，所有动作来源都要标明 `vln`、`tracking` 或 `objectnav`，使用 H16、4 维、`step_delta` 的分片导航或回放合同。新训练按显式任务统计、checkpoint 同任务统计、当前数据统计的顺序取值。推理使用 checkpoint 保存的 H 和归一化，客户端单次执行步数另行设置。[任务归一化](../data/configuration.md#navigation-task-normalization)

## 分片导航与相机视角

Upload 的 `125cm_30deg` 等目录区分采集高度和角度。`pose_only` 描述原始状态与动作的位姿格式，样本同时读取相机图像。下表的“四视图”指当前时刻按前、左、右、后排列。`missing_view_strategy: omit` 允许缺少侧后相机的样本使用前视图，`error` 要求所列视图齐全。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `enactive__ce_r2r__h32.yaml` | 32 | 1 | 单独读取 `ENACTIVE_VLN_CE_R2R_DATASET` 指定的 R2R。使用旧 VLN-CE 分片适配器 `vln_ce_pose`，每个样本取 8 个关键动作，`shard_size: 1024`。 |
| `enactive__upload_125cm_30deg_vln_ce_pose_only__h16.yaml` | 16 | 3 | 只取 `125cm_30deg` 的 R2R、RxR、ScaleVLN。`habitat_discrete_pose` 读取平移与四元数，每源 `key_action_horizon: 8`，分片大小为 256。 |
| `enactive__upload_camera_vln_ce_pose_only__h16.yaml` | 16 | 6 | 在 `125cm_30deg` 三源之外加入 `60cm_30deg` 的同三套 VLN-CE 数据。两种高度均取 8 个关键动作。 |
| `enactive__upload_all_vln_ce__h16.yaml` | 16 | 13 | 汇合五种相机设置下的 VLN-CE，含 5 份 R2R、5 份 RxR 和 3 份 ScaleVLN。全部标为 `vln`，按 `1.5` 米对齐。 |
| `enactive__upload_all_vln_ce+ovon__h16.yaml` | 16 | 14 | 在 13 份 VLN-CE 上加入 OVON，后者单列为 `objectnav`。两类任务共用 `1.5` 米对齐，文本字段沿用默认 `extra.cot`。 |
| `enactive__upload_all_vln_ce+ovon_cot2__h16.yaml` | 16 | 14 | 来源与上一行相同，改用 `cot_source_key: extra.cot2`。R2R、RxR 和继承顶层值的 OVON 使用该字段，3 份 ScaleVLN 显式读取 `extra.cot`。 |
| `enactive__upload_all_pose_canonical__h16.yaml` | 16 | 211 | Data 的 `default`。13 份 VLN-CE 加入 GOAT-Bench、Habitat-Web、OVON 共 193 份目标导航，以及 Aria、Recon、SACSoN、Sekai、Tartan 五份带探索指令的连续轨迹。按 `1.5` 米对齐。 |
| `enactive__upload_all_pose_canonical_plus_unreal_4cam__h16.yaml` | 16 | 212 | 在 211 源上加入 `converted5.29/unreal_saved_4cam` 的 `point_goal_pose`。全组改为 `2.0` 米对齐，`understander_image_resolution: 480`。`4cam` 是采集目录，读取仍用默认前视图。 |
| `enactive__upload_all_pose_canonical_plus_unreal_4cam_current4view__h16.yaml` | 16 | 212 | 保留相同来源与 `2.0` 米对齐，显式启用当前四视图及 `omit`，把 `understander_image_resolution` 改为 `240`。 |
| `enactive__dataengine_filtered614_point_nav__h16.yaml` | 16 | 19 | DataEngine `filtered6.14` 点目标导航，10 fps 有 8 个场景条目，30 fps 有 11 个。`point_goal_pose` 根据当前位置与终点生成指令。预设名含 `4view`，实际配置只用前视图。 |
| `enactive__unreal_fps10_480x640_point_nav_pose_only_4view__h16.yaml` | 16 | 11 | 只取 Unreal 转换后的 `fps10_480x640` 目录下 11 个场景，生成点目标指令。四视图设为 `error`，任一必需相机缺失即报错。 |
| `enactive__dataengine_astar_test709_pointnav+objectnav+vln_current4view__h16.yaml` | 16 | 3 | `astar_test7.09` 有三个独立目录。PointNav 用 `point_goal_pose` 生成坐标目标，ObjectNav 与 VLN 用 `habitat_discrete_pose` 读取指令。三源均设 `key_action_horizon: 8`，按 `1.5` 米对齐，当前四视图用 `omit`。 |
| `enactive__go2_realworld_upload__h16.yaml` | 16 | 1 | 单独读取 `realworld_upload_datasets/go2-realworld`。这一配方选 `habitat_discrete_pose`，任务为 `vln`，文本取 `extra.cot2`，按 `1.5` 米对齐。 |

## 导航任务、回放与整条轨迹

`dagger_replay` 使用 JSONL 已记录的教师动作。`correction_only: true` 只选纠偏记录，`false` 接受清单中的全部记录。纯回放配方可通过 `navigation_task` 使用任务统计，或通过 `premerged_norm_stats_path` 提供基础策略的归一化统计。原始轨迹以同一路径再声明 `step_selection: stop`，会给每条 episode 额外加入一次末步，并复用全轨迹统计。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `enactive__high_policy_vln_ce_r2r__h16.yaml` | 16 | 1 | `60cm_15deg` 的 R2R 专家轨迹，按 `1.5` 米对齐。`habitat_discrete_pose` 可提供动作和 `high_policy_text`，选择高层文本训练时由 Runtime 指定后者。 |
| `enactive__habitat_r2r_dagger_only__h16.yaml` | 16 | 1 | 只遍历 R2R 回放清单，路径可用 `ENACTIVE_DAGGER_REPLAY_PATH` 指定。`correction_only: false`，通过 `navigation_task: vln` 解析任务统计。 |
| `enactive__vln_ce_r2r_plus_dagger_all__h16.yaml` | 16 | 3 | `60cm_15deg` R2R 专家全轨迹和同源末步，加上 `habitat/r2r/replay/dagger_replay.jsonl`。回放用 `correction_only: false`。 |
| `enactive__vln_ce_r2r_plus_dagger_unseen__h16.yaml` | 16 | 3 | 保留相同专家全轨迹和末步，回放换为 `hard_failure_unseen_full_corrections/corrections_only.jsonl`，显式 `correction_only: true`。 |
| `enactive__tracking_raw__h16.yaml` | 16 | 1 | 从 `ENACTIVE_TRACKING_RAW_PATH`（默认 `datasets/tracking/raw`）读取 `continuous_pose` 跟踪轨迹，按 `1.5` 米对齐，统计归 `tracking`。 |
| `enactive__tracking_raw_plus_dagger__h16.yaml` | 16 | 2 | 在同一跟踪源上加入 `ENACTIVE_TRACKING_REPLAY_PATH` 的完整回放。两源共享 `tracking` 统计，回放沿用已记录的空间目标。 |
| `enactive__vln_tracking__h16.yaml` | 16 | 2 | 混合 R2R 专家 `habitat_discrete_pose` 和跟踪 `continuous_pose`，分别标为 `vln`、`tracking`。两源都按实际样本数遍历。 |
| `enactive__vln_full_episode__h16.yaml` | 16 | 1 | 将 `ENACTIVE_VLN_DATASET` 指定的 VLN 轨迹按 `sequence.mode: full_episode` 交给支持序列训练的模型，`shard_size: 1`，当前四视图要求齐全。H16 是每一帧的未来动作数。 |

## 按帧索引的导航轨迹

这组 `gr00t__` 文件用 map 读取方。`enactive_ce` 读取普通 CE 指令，`enactive_seg_ce` 按当前帧在重标注轨迹中选择分段指令。`exp_progress_v1`、`seg_progress_v1`、`rotation_primitives_v1` 是不同的数据目录，训练目标仍由 Runtime 选择。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `gr00t__ce_r2r__h32.yaml` | 32 | 1 | `enactive_ce` 只读 `InternData-N1/exp/VLN-CE-r2r`，从 8 个关键动作构造 H32。适合需要 map 版 R2R 的组合。 |
| `gr00t__ce_r2r_rxr__h16.yaml` | 16 | 2 | `exp` 下的普通 R2R 和 RxR，各取 8 个关键动作，输出 H16。 |
| `gr00t__ce_r2r_rxr__h32.yaml` | 32 | 2 | 同两份 `exp` 来源及关键动作数，输出改为 H32。Data 别名 `ce` 选这一份。 |
| `gr00t__ce_r2r_rxr_scalevln__h16.yaml` | 16 | 3 | 在普通 R2R、RxR 上加入 `VLN-CE-scalevln`，三个 `enactive_ce` 源均取 8 个关键动作。 |
| `gr00t__ce_r2r_rxr_scalevln__h32.yaml` | 32 | 3 | 相同 R2R、RxR、ScaleVLN 三源和 8 个关键动作，输出 H32。 |
| `gr00t__ce_r2r_rxr_seg_r2r_rxr__h32.yaml` | 32 | 4 | 合并 R2R、RxR 的两份普通 `exp` 和两份 `seg-reannotated` 分段指令，四源均用 `key_action_horizon: 8`。 |
| `gr00t__seg_ce_r2r_rxr__h16.yaml` | 16 | 2 | 只读 `seg-reannotated/r2r`、`rxr`，设 `traj_align_length_m: 0` 由数据估计目标弧长。Data 别名 `seg`。 |
| `gr00t__seg_ce_r2r_rxr__h32.yaml` | 32 | 2 | 同两份分段数据，显式 `key_action_horizon: 8`，采用固定关键动作窗口。 |
| `gr00t__seg_ce_r2r_rxr_dagger__h16.yaml` | 16 | 3 | 两份 `seg-reannotated` 各取 8 个关键动作，加一个 `dagger_replay`，只读纠偏记录。Data 别名 `dagger` 选这份混训配置。 |
| `gr00t__minti_scenes__h16.yaml` | 16 | 2 | `enactive_n1_minti` 读取 DataEngine 的 `minti-yrj_scene_0002` 和 `0003`，从 episode 终点补全空的点目标指令，自动估算对齐弧长。 |
| `gr00t__seg_ce_r2r_rxr_plus_minti_all__h16.yaml` | 16 | 4 | 将 R2R、RxR 的两份分段指令与两个 Minti 点目标场景合并，四源共用 `traj_align_length_m: 0`。 |
| `gr00t__n1_all__h32.yaml` | 32 | 12 | `enactive_n1` 读取 `InternData-N1/exp` 中 HSSD、Matterport3D、Replica、3D-FRONT、HM3D、Gibson 各自的 D435i 和 ZED 两种相机数据。 |
| `gr00t__n1_all_ce_r2r_rxr_scalevln__h32.yaml` | 32 | 15 | 保留 12 份 N1，再加普通 R2R、RxR、ScaleVLN 三个 `enactive_ce` 源，新增三源各取 8 个关键动作。 |
| `gr00t__progress_v1_exp_r2r_rxr__h16.yaml` | 16 | 2 | `enactive_ce` 只读 `exp_progress_v1` 版 R2R、RxR，分别取 8 个关键动作。 |
| `gr00t__seg_progress_v1_r2r_rxr__h16.yaml` | 16 | 2 | `enactive_seg_ce` 只读 `seg_progress_v1` 版 R2R、RxR，用分段指令和 8 个关键动作。 |
| `gr00t__progress_v1_exp_seg_r2r_rxr__h16.yaml` | 16 | 4 | 同时读取 `exp_progress_v1` 和 `seg_progress_v1`，各含 R2R、RxR，保留普通与分段两种指令。 |
| `gr00t__rotation_primitives_v1_r2r_rxr__h16.yaml` | 16 | 2 | `enactive_ce` 单独读取 `rotation_primitives_v1` 的 R2R、RxR 转向片段，各取 8 个关键动作。 |
| `gr00t__progress_v1_exp_seg_rotation_r2r_rxr__h16.yaml` | 16 | 6 | 在四份普通与分段进度数据上再加 `rotation_primitives_v1` 的 R2R、RxR。三组数据均构造 H16。 |

## 跨来源混合

下表中同时出现轨迹与 VQA 的配置，用轨迹提供动作监督、问答清单提供语言监督。A* 配方可以把同一个 `vln` 目录列为两个来源，用各条目的适配器和文本字段决定如何读取。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `mixed__upload_camera_plus_seg_ce__h16.yaml` | 16 | 8 | 将 6 个 Upload 相机分片源与 2 个 `seg-reannotated` 的 map 源合并，全部为导航动作数据，按 `1.5` 米对齐。 |
| `mixed__upload_camera_plus_seg_ce_plus_vqa__h16.yaml` | 16 | 9 | 在上述 8 个轨迹源上加入 `VQA/processed` 的 JSON、JSONL 问答，递归发现清单，`max_images: 10`、`allow_missing_images: false`。 |
| `mixed__curated_elite200h_enactive__h16.yaml` | 16 | 177 | `curated/elite200h_enactive` 下 176 个分片轨迹条目覆盖 VLN-CE、OVON、GOAT-Bench、Habitat-Web、Go2 及连续采集，另有 1 个 VQA 源。当前四视图用 `omit`，VQA 允许缺图。 |
| `mixed__elite200h_astar709__h16.yaml` | 16 | 180 | Elite200h 与 VQA 之外，加入 `astar_7.09` 的三个 `point_goal_pose` 条目。`vln` 路径列两次，分别继承 `extra.cot2` 和指定 `extra.cot`，`objectnav` 条目也读 `extra.cot`。 |
| `mixed__elite200h_astar_m7n__h16.yaml` | 16 | 180 | 保留 Elite200h 与 VQA，将 A* 部分换为 `astarM7_n`。`vln` 由 `point_goal_pose` 和 `continuous_pose` 各读一次，`objectnav` 用 `continuous_pose`，两个连续源都取 `extra.cot`。 |
| `mixed__astar_m7n__h16.yaml` | 16 | 4 | 单独使用这三个 M7n 轨迹条目并加入 `VQA/processed`。点目标从 `vln` 目录生成，另两个连续源读取 VLN 和 ObjectNav 指令，VQA 允许缺图。 |
| `mixed__maximal_upload_n1_dataengine_realworld_vqa_cot2__h16.yaml` | 16 | 250 | 合并 Upload、`InternData-N1/exp_all`、M7n、`tracking/train`、DataEngine 点目标（含 `filtered6.14`）、Go2 与 VQA。顶层读 `extra.cot2`，220 个来源指定 `extra.cot`。Go2 用 `continuous_pose`，VQA 只匹配 `*/*.json` 和 `*/*.jsonl`。 |

## LeRobot 关节位置数据

本组都从绝对关节记录构造 `chunk_anchor`，图像分辨率参数均为 `224`。`delta_action_mask` 为 `true` 的维度减去当前关节位置，`false` 的维度保留原始目标。因此 7 维单臂保留第 7 维夹爪，14 维双臂保留第 7、14 维夹爪，15 维跨星双臂保留第 8、15 维夹爪（均从 1 计数）。单臂、跨星与浮动捕获配置从 `ENACTIVE_SIM_DATA_ROOT` 读取仿真数据。

这些文件都读取**录好的轨迹**。文件名中的 `arx` 或 `sim` 不选择执行器。即使都是 H50、14 维双臂，也要核对关节顺序、夹爪单位、参考系与归一化；例如不能用 Cobot 的夹爪开度解释 ARX 原始弧度。能用 Data 做 SFT 不等于它支持[离线 Actor-Critic 或在线 RLT](../training/rlt.md#rlt-config-ownership)。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `joint_position_7d__sim_single_arm__h16.yaml` | 16 | 20 | `joint_position_7d` 汇合插接、抽屉、锁杆三类任务的 20 批数据。相机为航天器总览和操作臂腕部，前 6 个关节相对当前状态。 |
| `joint_position_7d__sim_single_arm__h50.yaml` | 50 | 20 | 使用相同 20 批单臂数据、双视图和 7 维掩码，将每次预测延长至 50 步。 |
| `joint_position_15d__sim_cross_transfer__h16.yaml` | 16 | 2 | `joint_position_15d` 读取跨星航空螺栓与抽屉两个原始批次。相机为总览、捕获腕、操作腕，`shuffle_block_frames: 16`。 |
| `joint_position_15d__sim_cross_transfer__h50.yaml` | 50 | 2 | 同两个原始批次、15 维掩码与三相机，目标延长至 50 步，帧块大小仍为 16。 |
| `joint_position_15d__sim_cross_transfer_six_batches__h50.yaml` | 50 | 6 | 原始两批加 `cross_transfer_15d_relabeled_20261130` 下的抽屉、航空插头、导向插头、圆柱插头四个重标注批次。 |
| `joint_position_15d__sim_cross_transfer_six_batches_wait_aug__h50.yaml` | 50 | 7 | 所有路径改到 `cross_transfer_15d_wait_aug_20261202` 的等待增强数据。除对应六批外还列有航空插头 `batch-20261201-000001`，因此实际读取七批。 |
| `joint_position__sim_floating_capture__h16.yaml` | 16 | 1 | `joint_position` 读取 `floating_capture/2026-11-22_only_daylight_1000` 的双臂日照捕获数据，14 维掩码配总览和左右操作臂腕部图像。 |
| `joint_position__sim_floating_capture__h50.yaml` | 50 | 1 | 同一日照捕获数据、三相机和 14 维掩码，每个观测对应 50 步目标。 |
| `joint_position__arx_x5_bimanual__h50.yaml` | 50 | 1 | `ENACTIVE_ARX_DATASET` 指向 ARX X5 双臂 LeRobot v3 录制，左、右各 6 关节加原始夹爪，三路相机。顶层 `joint_action_coordinates` 保留原有 12 轴关节增量和两轴绝对夹爪的弧度标定；随 Stage 1 元数据保存，不是执行器限位。`distributed_sampler_seed: 42`。 |
| `joint_position__coffee_new__h50.yaml` | 50 | 1 | 只读双臂咖啡任务 `coffee_new_20260823_lerobot_v3`，前视与左右腕三相机，要求所有 episode 到齐。 |
| `joint_position__red_cube_on_green__h10.yaml` | 10 | 1 | 红块放绿块任务 `red_cube_on_green_20260813`，前视与左右腕三相机，以 10 步双臂关节块为目标。 |
| `joint_position__red_cube_on_green__h50.yaml` | 50 | 1 | 与 H10 版使用同一红绿方块数据、相机及缓存设置，仅将预测步数改为 50。 |
| `joint_position__vla_lerobot_5sets__h50.yaml` | 50 | 5 | 混合蓝放绿、绿放红、`pull_the_water`、白放绿及合并的方块抓放五份 `vla_lerobot` 数据，共用三相机 14 维合同。 |
| `joint_position__xvla_soft_fold_v3__h50.yaml` | 50 | 20 | 汇合 `XVLA-Soft-Fold` 的 20 个折布录制目录，含抓角、无袖等批次，通过 `xvla_views` 锚点复用前视与左右腕映射。 |

## 操作基准与控制指令

下表的 `step_delta` 可能表示模拟器的原生控制指令。不要仅凭此字段把它当作物理关节目标；[离线 Actor-Critic](../training/rlt.md#offline-stage2-actor-critic) 的区间审核使用受支持的 joint-position reader 和动作合同。

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `openpi__libero__h10.yaml` | 10 | 1 | `libero_joint_action` 读取 `datasets/openpi/libero` 的 7 维控制动作和 `meta/openpi_norm_stats.json`。正式版要求全部 episode，缓存 2 条，`distributed_sampler_seed: 0`。 |
| `openpi__libero_demo__h10.yaml` | 10 | 1 | 同一 LIBERO 根目录、统计与动作合同，只读取本地已安装的 episode（`require_all_episodes: false`），`shuffle: false`，缓存 1 条，适合顺序回放与对照。 |
| `maniskill__joint_delta__h10.yaml` | 10 | 1 | `maniskill_joint_action` 读取侧向插销演示的 9 维状态与 8 维 `pd_joint_delta_pos` 原始指令。`step_delta` 直接使用记录值，归一化用 `float64`，重复的末尾动作也参与监督。 |
| `manufacet__electronics_assembly__h16.yaml` | 16 | 1 | `manufacet_eef_action` 读取 ManuFacet 电子装配的三路当前图像、13 维状态和 7 维绝对末端位姿与夹爪目标。用仓库内 `manufacet_1k.json` 归一化，按 16 帧分块。 |
| `gr00t__droid__h24.yaml` | 24 | 1 | `droid` 从 `DROID_DATA_ROOT` 读取两路外部相机和一路腕部相机，视频每隔 3 帧取样。8 维动作中关节位置按 `chunk_anchor` 处理，供 DROID 视频与动作生成训练。 |
| `gr00t__g1_pnp_apple_to_plate__h30.yaml` | 30 | 1 | `enactive_g1` 读取 Unitree G1 把苹果放到盘中的全身控制演示。35 维 `absolute_target` 涵盖双臂、手、腰和底座控制。 |

## 纯问答与自检

| 文件名 | H | 来源数 | 读取内容与选择依据 |
|---|---:|---:|---|
| `vqa__processed__h16.yaml` | 16 | 1 | `vqa_jsonl` 递归读取 `datasets/VQA/processed` 下的 JSON、JSONL，图像根为 `datasets/VQA`，每条最多 10 图且要求图片存在。只有语言监督，H16 用于共享批次的张量形状。 |
| `smoke__tiny_navigation__h4.yaml` | 4 | 1 | `smoke_navigation` 读取仓库自带的 `episodes.jsonl`。三个状态与目标样例分别覆盖前进、左移转向和非零起点，供 CPU 安装自检。 |

## 预设与配对验证

`cli/presets/data.yaml` 将 `default`、`upload`、`upload-all` 指向 `upload-all-h16`，将 `vqa` 指向 `vqa-processed-h16`。`mixed-upload-seg` 和 `mixed-upload-seg-vqa` 分别选 8 源轨迹组合与 9 源轨迹问答组合。直接传 `scripts/configs/data/` 下的文件路径也可选中表中任意一行。[配置解析顺序](index.md)

```bash
enactive config resolve data default
enactive data inspect mixed-upload-seg-vqa --check-paths
enactive config validate --model pi05-openpi --data openpi-libero --runtime openpi-pi05-libero
enactive config validate --model smoke-tiny --data smoke-tiny --runtime smoke-tiny --strict-paths
```

LIBERO 组合使用与 H10 及其归一化合同匹配的初始化权重。R2R 高层文本配方可配 `vla__high_policy_qwen_native_lm_only.yaml`，由 Runtime 选 `high_policy_text`。整条 VLN 轨迹可配 `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml` 和 `vla__action_flow_memory_ttt_episode.yaml`，由 Runtime 的 `sequence_tbptt_segment_length` 决定反向传播分段长度。[π₀.₅ 微调](../training/pi05_finetuning.md) · [整条轨迹与序列窗口](../data/configuration.md#complete-episodes-and-sequence-windows)
