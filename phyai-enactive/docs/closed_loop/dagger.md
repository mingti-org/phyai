# DAgger 数据采集

本文记录当前 DAgger 代码的稳定设计口径。实验过程、具体 run 结果和失败分析放在 `experiment_log_pi.md`，本文只写可复用架构和扩展方式。仿真接入是独立模块，见[仿真接入](./simulator.md)。

## 设计目标

DAgger 采集要解决的是 open-loop teacher 数据覆盖不到的闭环状态：

- 机器人偏离 teacher 轨迹后进入门框、墙边、转角等分布外状态。
- 模型继续输出前进、错误转向或接近目标后不停。
- 普通 teacher 数据里没有这些失败状态，因此不能只靠离线行为克隆学到恢复策略。

当前实现把 DAgger 分成四层：

| 层 | 位置 | 职责 |
|---|---|---|
| simulator adapter | `enactive/runtime/simulator/` | 把仿真器 payload 解析成统一 `SimulatorObservation` |
| navigation policy handler | `enactive/runtime/inference/navigation/handler.py` | 加载模型，执行推理，组装标准 DAgger 输入 |
| DAgger core | `enactive/data/dagger/` | 判断是否采样、生成 teacher label、保存 canonical JSONL |
| dataset adapter / training | `enactive/data/dagger/dataset.py`、`enactive/data/vla.py` | 把 DAgger JSONL 混入正常 VLA 训练 |

`enactive.data.dagger` 不直接依赖 Habitat 环境对象，也不直接加载模型。它只消费标准对象。触发判据读取 `SimulatorObservation.raw["metrics"]` 的标准键（collision / distance_to_goal / reference_path_gps，见 [simulator.md](../closed_loop/simulator.md) 的 DAgger 一节）。adapter 必须先把 observation 转成 Enactive 训练坐标（`+y/+yaw` 为物理左侧），不要把 Habitat 原生 GPS/yaw 或 UE 世界坐标直接当模型坐标。三个当前 client 的正常 student transport 都是 canonical `h16×4` action chunk；Habitat client 再本地转换成离散 `0/1/2/3`。记录中的 `*_actions_discrete` 是派生标签/诊断字段，实际执行 primitive 由 client 在下一次 observation 的 `executed_actions` 回报。

DAgger 对停止使用显式 `wants_stop`，不能再通过“离散动作列表为空”推断 STOP。这样 UE 的`student_actions_discrete=[]` 表示“server 没有生成 simulator-native 离散动作”，而不是“student 请求停止”；在当前 Habitat chunk 路径上这同样成立。

## 核心接口

`enactive/runtime/inference/navigation/handler.py` 调用：

```python
collector.observe(
    simulator_obs=sim_obs,
    policy_output=policy_output,
    model_features=model_features,
    rollout_metrics=rollout_metrics,
)
```

四个输入的语义：

| 对象 | 来源 | 内容 |
|---|---|---|
| `SimulatorObservation` | simulator adapter | RGB、state、instruction、episode/scene、raw metrics |
| `DaggerPolicyOutput` | policy / model | 离散动作、连续 action chunk、raw text、stop reason |
| `DaggerModelFeatures` | online server | 当前四视角、understander 前视历史帧及其对齐 pose、state、hist actions、summary context |
| `DaggerRolloutMetrics` | online server / simulator metrics | 位移、停滞计数、GT path error、progress index、stop gate debug |

这样以后换模型时，只需要适配 `DaggerPolicyOutput` 和 `DaggerModelFeatures`；换仿真器时，只需要适配 `SimulatorObservation` 和 `DaggerRolloutMetrics`。

## 输出数据

DAgger canonical record 使用 JSONL：

```text
<dagger_dir>/
├── all_samples.jsonl
├── records/all_samples.jsonl
└── <episode_id>/
    ├── samples.jsonl
    └── images/
```

图片资源路径相对于包含该记录的 JSONL 父目录保存，由`enactive.data.dagger.record_io` 解析；训练和 merge 不依赖当前工作目录，也不搜索旧机器根路径。搬迁完整采集目录时保持 JSONL 与图片布局，再在 data config 中更新入口；只复制 JSONL 不包含它引用的图片。

每条记录至少包含：

- episode / scene / instruction / step。
- `current_view_image_paths`：按 `front/left/right/rear` 保存当前时刻四张 RGB；`image_path` 与其中的
  `front` 指向同一文件。`understander_image_paths` 继续保存前视历史帧序列。
- `understander_states_xyzyaw` 与 `understander_indices`：和 `understander_image_paths` 等长、逐项对齐；
  replay 使用共享 `compute_understander_pose_delta_local()` 重建 `visual_memory_pose_delta`，并从 indices重建 `visual_memory_frame_gaps`。不足 memory size 时三者一起复制最早历史项做 boundary padding。
- 当前 state、hist action、summary context。
- student action chunk，以及可选的派生 discrete actions（离线标签/诊断；正常执行以 client chunk follower 为准）。
- teacher action chunk，以及可选的派生 teacher discrete actions（训练标签/诊断使用；正常执行不读取该字段）。
- `correction_weight` / intervention flags：分别按记录和 action horizon 标记是否发生了实际 teacher 纠偏。
- loss weights：按 action horizon 标记 expert label 是否参与训练，与是否实际执行纠偏相互独立。
- label source / dagger mode / beta：记录样本来自 heuristic、oracle、teacher model 或 beta mixing 的哪种策略。
- failure type、correction weight、stop label。
- `correction_cycle_id`：每次纠偏事件（触发进入 post_error/rejoin/escort，或 gt_dense 的 official_goal 块）一个 id，事件内样本共享——离线策展可按"每周期最多取 K 条"过滤而无需重采；0 = 本集尚无纠偏。
- simulator metrics、GT reference path、GT path error / progress。

训练入口通过 `DaggerVLADataset` 读取 JSONL，按固定 `front/left/right/rear` 顺序构造`understander_current_view_images`，再按 base source 的 execution 混入原始轨迹数据。设计原则是：DAgger correction 不单独替代原始 teacher 数据，默认应该小比例混合，避免破坏 open-loop 局部几何。

DAgger replay 只暴露记录中真实存在的图像流：前视 `understander_images` 历史和可选的四个当前视角。它不构造 `generator_images`，也不允许用当前帧重复填充 generator 历史。layerwise action-flow 训练声明不消费该流；
conditioned 等真正需要 generator 历史的模型必须由数据 adapter 提供真实时序，缺失时明确失败。

`DaggerVLADataset` 会把 `loss_weights` 乘进 action mask。`correction_only=true` 只保留`correction_weight>0` 且至少一个 loss weight 为正的记录；`correction_only=false` 保留所有至少一个
loss weight 为正的记录，不要求实际发生纠偏。`correction_weight/intervene_flags` 不再决定 action loss。

历史 JSONL 如果缺少 `understander_states_xyzyaw`，不能用全零 pose 冒充新格式 replay。训练构建会明确拒绝这类 legacy artifact；原文件仍可 inspect/归档，但要参与严格 VideoViT DAgger 混训必须重新采集。
collector 同样会在落盘前拒绝历史图像、indices 与 pose 数量不一致的记录。

## Habitat 专家回轨（Habitat Oracle Rejoin） {#habitat-oracle-rejoin}

Habitat 当前支持一种闭环 teacher：当检测到模型偏离 GT path 后，server 不在本地硬编码几何动作，而是返回：

```json
{
  "control_mode": "continuous",
  "stop": false,
  "oracle_goal_gps": [x, y],
  "oracle_goal_progress_index": 12,
  "oracle_goal_radius": 0.35,
  "oracle_max_steps": 80
}
```

Habitat client 收到后，用 Habitat `ShortestPathFollower` 从当前真实 sim state 走向 GT 前向 waypoint。这样纠错动作由 Habitat navmesh 和真实碰撞逻辑决定，而不是由 server 的简化几何 planner 决定。

关键点：

- `oracle_goal_gps` 是 episode-local GPS 坐标。
- client 用 episode `start_position/start_rotation` 把 GPS 转回 world coordinate。
- `oracle_goal_progress_index` 只用于记录和调试；真正执行依赖 `oracle_goal_gps`。
- oracle rejoin 是采集 / 纠错机制，不是普通 eval 默认行为。

### Habitat 回放教师（Habitat replay teacher） {#habitat-replay-teacher}

Habitat 的 `dagger collect` 在 `hard_failure`、`classic` 和 `hg` 模式下默认使用 `habitat_replay` teacher label。CLI 会为 Habitat worker 设置`ENACTIVE_DAGGER_TEACHER_LABEL_MODE=habitat_replay` 和 `HABITAT_DAGGER_TEACHER_MODE=habitat_replay`；`gt_dense` 保持 reference-path dense teacher；EVTBench、UE 和普通闭环 eval 也保持各自已有的 teacher 路径，不会加载这条逻辑。

该模式由 Habitat evaluator 为当前场景复用一个无传感器的 shadow `habitat_sim.Simulator`：它复制 student在真实 simulator 中的精确 world pose，在剩余 reference path 和 official goal 上运行同一类 greedy follower，再把 shadow 的 primitive 执行轨迹转换成 canonical action chunk。shadow simulator 从不渲染、也不推进 student环境；payload 还会严格校验起始 pose、navmesh、primitive/action id、轨迹长度和主环境未被改动，任一不变量失败就拒绝该 label，不回退为可能错误的几何动作。STOP 仍由 server 的显式 stop label 负责。

`habitat_replay` 只改变 teacher label 的构造来源，不改变 DAgger 的 post-error/rejoin/hold 编排、JSONL schema或训练数据入口。`ENACTIVE_DAGGER_REPLAY_TEACHER_DECEL_ZONE_M`（默认 `1.5`）控制 canonical replay chunk的减速区；底层调试入口还可用 `HABITAT_DAGGER_TEACHER_WAYPOINT_RADIUS_M` 和`HABITAT_DAGGER_TEACHER_MAX_STEPS` 调整 shadow follower 的局部 rollout，但正式采集应先保持默认值。

## 原生恢复策略配置

`DaggerConfig` 拥有冻结的恢复策略。现有的摘要绑定 JSON 工件会将这些策略序列化到 `config` 下，因此每次运行都会记录实际生效的恢复阈值。修改该工件时需通过 `DaggerConfig.from_dict()` / `canonical_bytes()` 重新生成，重新计算 SHA-256，并将现有的 `ENACTIVE_DAGGER_CONFIG_PATH` 与 `ENACTIVE_DAGGER_CONFIG_SHA256` 一同传入；不存在独立的单阈值 CLI 参数或环境变量。当前默认值为：

```json
{
  "tracking_recovery": {
    "invisible_ticks": 10,
    "far_observation_ticks": 10,
    "far_extended_ticks": 15,
    "far_progress_m": 0.5
  },
  "objectnav_recovery": {
    "student_window": 5.0,
    "student_min_progress_m": 0.1,
    "progress_grace": 5.0,
    "teacher_min_progress_m": 0.01,
    "handoff_progress_m": 0.25,
    "max_corrections": 3,
    "wrong_stop_as_correction": false,
    "stationary_max_travel_m": 0.1
  },
  "ovon_recovery": {
    "student_window": 5.0,
    "student_min_progress_m": 0.1,
    "progress_grace": 5.0,
    "teacher_min_progress_m": 0.01,
    "handoff_progress_m": 0.25,
    "max_corrections": 5,
    "wrong_stop_as_correction": true,
    "stationary_max_travel_m": 0.1
  }
}
```

跟踪窗口按原生仿真器 tick 计数（包括策略请求之间的 tick 跳变）；同一 tick 上的重复观测不消耗预算。距离过远的 student 只有在观察窗口内取得至少 `far_progress_m` 的接近进展后，才能获得延长预算；延长预算为自首个过远 tick 起算的绝对上限。所有 tick 预算必须为正整数，延长上限必须不少于观察窗口，进展阈值必须为有限非负数。可见性窗口与距离窗口各自独立重置。无论这些窗口状态如何，只要当前或预测距离低于原生 1 m 安全边界，即刻触发恢复。交还控制权仍需满足目标可见、处于原生 1–3 m 跟踪带内且预测动作安全。这些设置用于控制采集行为，并不表明默认试点参数对其他环境或 checkpoint 最优。

ObjectNav 共用同一个 `ObjectNavOrchestrator`。已注册的原生 teacher 为 HM3D 选择 `objectnav_recovery`，为 OVON 选择 `ovon_recovery`，并拥有原生动作比较逻辑及其执行时钟：OVON 按原生离散动作计数，而 HM3D 按原生 tick 时长累计秒数。`student_window` 和 `progress_grace` 使用该声明单位；进展阈值单位均为米。窗口时长必须为正数，宽限/进展必须为有限非负数，纠偏次数必须为正整数。原生恢复时钟保持 OVON 的 6 动作纠偏窗口与 18 动作停滞预算，以及 HM3D 的 3 秒纠偏窗口与按原生速度推导的停滞预算。所有原生转向、OVON 前进一致以及 OVON 原地前进/转向不匹配共享同一个 `progress_grace` 截止时间：在它们之间切换不会重置该截止时间。原地（stationary）指窗口内 student 实际移动的路径长度（而非净位移）低于 `stationary_max_travel_m`。宽限期内每次请求执行一个原生动作，同时保留完整策略规划 horizon。实际朝目标推进或 teacher 交接会重置窗口。

Teacher STOP 始终具有最高优先级。HM3D 的错误 STOP 会立即进入 escort；OVON 的错误 STOP 会启动一次有界纠偏。在完成一个完整纠偏窗口并取得足够 teacher 进展后，OVON 可以交还控制权；若 student 仍请求 STOP，则进入下一轮纠偏。每一轮纠偏同时使纠偏计数器与 cycle ID 各递增一次；在默认策略下，完成第 5 轮后会进入 escort。Teacher 停滞仍在达到原生预算时中止。这些策略属于采集控制项，不构成某个模型必然受益的证据。采集记录包含实际生效的原生单位、进展/移动预算以及纠偏次数。

## 编排归属（orchestration）

采集/eval 的统一入口是 `scripts/entrypoints/eval/policy_server_eval.sh`（CLI 为 `enactive online closed-loop --simulator <name>`；Habitat shortcut 是 `enactive online habitat`）。本机有 client 的 sim 才在 `scripts/entrypoints/eval/clients/<name>.sh` 放钩子；无钩子的 sim（如 UE，client 在 Windows）则 server 前台运行等远端接入。旧入口 `run_habitat_eval.sh` 已删除，CLI 也不再注册 `eval closed-loop/habitat` 别名。

Habitat pool 为每个 worker 输出目录持久化一份不可变 `episode_plan.json`。同一次采集中的 server/client自动重启只从该 plan 排除本 worker 已经写入 `result.json` 的 episode；其他 worker 的计划和进度不变。整批采集停止后重新执行 pool（或传 `--resume-from`）会先汇总全局完成结果，创建新的 `workers/run_*`，再按当前 worker 数重新分配全局剩余 episode。显式 target/ids 未达到全局唯一完成数时，run 不得标记为`complete`。

correction 的**编排逻辑**（post-error 预算、rejoin 何时发、hold 多久、样本权重、stop-at-final）统一归 server，由 `enactive/data/dagger/orchestrator.py` 的 `OracleRejoinOrchestrator` 驱动；client 只实现一个原语："响应带 oracle goal → 用 sim 原生 planner 走过去"，benchmark 中不含任何编排逻辑。该执行路径只对声明 `supports_oracle_goal=True` 的 Habitat 和正式 UE/NavBench canonical client 生效。UE 直连在线调试和 Go2 不实现 oracle planner，因此不能执行 correction；server 启动时必须 fail-fast，不能继续执行 student 而让 server 相位机误以为正在 rejoin。

历史上存在 `ENACTIVE_DAGGER_ORCHESTRATION=client` 逃生舱（Habitat client 自己的 queue/rejoin/hold/stop 状态机），2026-06-12 已删除：它无 official_goal 衔接、无 escort 兜底、无米制预算，回退即能力降级。server 收到带 `dagger_force_teacher_label` 的请求会告警——这说明对端 benchmark checkout 过旧、还在跑已删除的 client 状态机。

server 模式的四阶段（每个 /act 请求推进一次）：

```text
normal ─teacher 触发─▶ post_error（student 继续开一段米制预算（默认 2.0m），偏离状态强制打 teacher label，
        oracle 字段被扣下不发）
  ─预算耗尽─▶ rejoin（每个请求都发 oracle goal，直到 gt_path_error < 阈值或请求预算耗尽）
  ─回轨─▶ hold（oracle 沿 reference 继续拉 M 个请求，样本 correction_weight=0；若当前请求保存了
        有效 reference expert，则可在 correction_only=false 时参与训练）
  ─▶ normal
```

server 模式的 gt_dense 路径还有 **official_goal 衔接**：reference 走尽但官方 goal 未达时（teacher 想停而 `distance_to_goal` > 半径），server 改发 `goal_gps` 目标牵引 oracle 走完最后一段（对应默认 client 的 official_goal 相位；样本 weight=0）。已在真实 Habitat episode 端到端验证：无此衔接时 gt_dense 停在 reference 终点 success=0/ne=2.84，有此衔接时 success=1.0/ne=0.88 且以 server 签发的 stop 样本收尾。

server 模式还实现了 **finish-escort 兜底**：执行纠偏的采集 episode 以 success 收尾为目标——纠偏循环超过 `ENACTIVE_DAGGER_MAX_CORRECTION_CYCLES`（默认 3）、student 在远离 goal 处错误 STOP（错停拦截）、或 student 连续停滞卡死（`ENACTIVE_DAGGER_STUCK_ESCORT_STEPS`，默认 6；专治确定性策略顶墙时 gt_path_error 恒定、增量触发器永不触发的盲区）时，进入 escort 相位：oracle 沿 reference 一路开到 stop-at-final 触发。escort 样本零权重；`ENACTIVE_DAGGER_FINISH_ESCORT=0` 可关。escort 卡死时有 **waypoint 跳跃**（连续 4 个停滞请求把发射 anchor 前移一位，瞄过物理不可达的稀疏关键点）。跨楼层修复：oracle goal 的 gps 是 2D 的，Habitat client 旧转换把目标压在起点高度（楼上目标变成楼下投影点，follower 走到目标正下方卡死）；现 client 在 `_dagger_goal_world_from_response` 里用 episode 自带 3D reference path + goal position 解析正确高度（gps 投影最近候选点的世界高度）。楼梯 episode 实测 success 0→1.0/SPL 1.0。

server 模式还实现了 **stop-at-final**：oracle 驱动期间（rejoin/hold 或 gt_dense）`distance_to_goal` 进入阈值半径时，server 写一条 `oracle_stop_label=1` 的 teacher 样本并下发 `[0]`——停止决定和停止标签出自同一处，不会错位（client 侧实现的固有缺陷）。reference 走尽但未到 goal 时，emit 目标切换为标准 metrics 键 `goal_gps`（官方 goal 的模型系坐标，adapter 提供）。**护栏**：仅在 `ENACTIVE_DAGGER_COLLECT=1` 且 `execute_corrections` 开启的 oracle 驱动相位生效，普通 eval 永远不会替模型停车。

server 模式的相位预算是**米制**（按物理位移累计，同一配置在 Habitat/UE 上含义一致），另有 60 请求/相位的卡死兜底：`ENACTIVE_DAGGER_HOLD_DISTANCE_M`（默认 1.5）、`ENACTIVE_DAGGER_REJOIN_MAX_DISTANCE_M`（默认 20.0）、`ENACTIVE_DAGGER_ORACLE_STOP_AT_FINAL`（默认 1）、`ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M`（默认 1.0）；回轨判定复用 `ENACTIVE_DAGGER_GT_DIVERGENCE_ABS_M`。

正式 UE/NavBench DAgger 的 GT 来自三个 train artifact 中已经真实执行过的轨迹：实轨首点是 start、完整 XYZ 序列是 reference、末点是 goal。NavBench canonical client 在 reset 时把 reference/goal 转成 episode-local 模型坐标，随后只发送动态的距离和碰撞；server 缓存静态事实并在每步补成标准 `metrics`。A* 不再定义 GT，只由 NavBench Python `OracleRejoinExecutor` 用 traversability grid 规划“当前位置怎样安全回到实轨前向点”。队列、计数和相位仍全部归 server。`enactive/runtime/simulator/ue.py` 与直连 C++ adapter 只保留普通 student 在线调试；收到 oracle response 会明确失败并提示改用 `enactive dagger collect --simulator ue`。

## 环境变量

默认 DAgger 关闭。普通闭环 sim eval（Habitat、UE 等任一后端）不会采集样本，也不会执行 correction。

| 变量 | 默认 | 说明 |
|---|---|---|
| `ENACTIVE_DAGGER_COLLECT` | `0` | 是否开启 DAgger 采集 |
| `ENACTIVE_DAGGER_EXECUTE_CORRECTIONS` | `0` | 是否执行 teacher / oracle correction |
| `ENACTIVE_DAGGER_DIR` | `_dagger` | 输出目录；相对路径会放在 server debug dir 下 |
| `ENACTIVE_DAGGER_EVERY_N` | `1` | 每 N 步落盘一次样本；teacher label、post-error/rejoin/hold 编排和 correction execution 仍在每个 `/act` 请求运行，不能用该变量降低 oracle 控制频率 |
| `ENACTIVE_DAGGER_SINGLE_STEP_STUDENT` | `0` | 缩短每次 student 执行后重新观测的间隔。三个 client 都保留完整 `continuous_action[16][4]`，仅设置 `chunk_execute_horizon=1`；Habitat client 最多执行 1 个离散 primitive |
| `ENACTIVE_DAGGER_MODE` | `hard_failure` | 支持 `hard_failure`、`classic`、`hg`、`gt_dense`；`hard_failure` 只挖失败状态，`gt_dense` 每次请求都按 GT reference path 写 dense teacher label；不接受模式别名 |
| `ENACTIVE_DAGGER_GT_DIVERGENCE_DELTA_M` | `0.08` | GT path error 单步增加阈值 |
| `ENACTIVE_DAGGER_GT_DIVERGENCE_ABS_M` | `0.35` | GT path error 绝对阈值 |
| `ENACTIVE_DAGGER_ORACLE_GOAL_RADIUS` | `0.35` | Habitat/正式 UE oracle rejoin 到点半径 |
| `ENACTIVE_DAGGER_ORACLE_MAX_STEPS` | `80` | 单次 oracle rejoin 最多步数。Habitat 每个 0.25m 前进或 15° 转向都算一步；正式 UE 每个 Python A* 路径点算一步，通常为一个 10cm grid cell。UE 是否调整 80 留到 Phase 07 canary |
| `ENACTIVE_DAGGER_ORACLE_REJOIN_MIN_FORWARD_M` | `0.75` | 选择 GT 前向 waypoint 的最小前进弧长 |
| `ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M` | `1.5` | `gt_dense` 或 `habitat_replay` teacher chunk 覆盖的未来路径长度 |
| `ENACTIVE_DAGGER_TEACHER_LABEL_MODE` | `reference_path` | teacher label 来源；非 `gt_dense` 的 Habitat `dagger collect` 自动覆盖为 `habitat_replay`，其他模式保持 `reference_path` |
| `ENACTIVE_DAGGER_REPLAY_TEACHER_DECEL_ZONE_M` | `1.5` | Habitat replay teacher canonical chunk 的减速区 |
| `HABITAT_DAGGER_TEACHER_MODE` | unset | Habitat evaluator 的 shadow replay 开关；只接受空值或 `habitat_replay` |
| `ENACTIVE_DAGGER_POST_ERROR_DISTANCE_M` | `2.0` | 失败触发后 student 继续开的**米数**（漂移状态全部强制打 teacher label，是 DAgger 最有价值的样本）。米制使跨 sim 物理含义一致（Habitat 0.25m/步≈8 步，UE ~0.65m/步≈3 步）；2.0m 是经验甜点位（pe8 vs pe16 对比：预算加倍漂移反而变浅，student 倾向冻住）。另有 16 请求 + 10 停滞请求兜底 |
| `HABITAT_QUERY_SERVER_DURING_ORACLE` | `0` | Habitat oracle 执行动作期间是否继续请求 policy server；采 GT dense 数据时应设为 `1` |
| `ENACTIVE_DAGGER_ORACLE_STOP_AT_FINAL` | `1` | 到 reference final 后如未满足 Habitat official goal success radius，继续走 official goal 并 STOP |
| `ENACTIVE_DAGGER_DATASET_FORMAT` | `jsonl` | 在线采集 sidecar；默认只写 canonical JSONL。`map/sharded/both` 只写轻量 JSONL view，不是原始训练数据格式 |
| `ENACTIVE_DAGGER_BETA` | unset | 可选 beta mixing 记录字段；当前用于样本追踪，不改变采样逻辑 |

### Single-step student 的跨后端语义

`ENACTIVE_DAGGER_SINGLE_STEP_STUDENT=1` 控制的是“执行多少再重新观测”，不改变模型 action horizon，也不把连续后端改造成离散后端：

| 后端 | 模型输出 | server 响应 | client 本轮执行 |
|---|---|---|---|
| Habitat | h16 连续 chunk | 完整 canonical h16 action chunk，`chunk_execute_horizon=1` | client 重建第一行对应轨迹，最多执行 1 个 Habitat 离散 primitive，然后重新请求 `/act` |
| Go2 | h16 连续 chunk | 始终发送完整 canonical `continuous_action[16][4]`，同时发送 `chunk_execute_horizon=1` | client 重建并执行 chunk 第一行对应的连续位移，然后重新请求 `/act` |
| UE/NavBench | h16 连续 chunk | 与 Go2 完全相同的 canonical h16 response | continuous follower 执行 chunk 第一行对应的位移，然后重新请求 `/act` |
| EVTBench | h16 连续 chunk | 不支持 single-step student；完整 canonical h16 action chunk，`chunk_execute_horizon=8` | h8 是空间 lookahead；client 将可达前缀重定时成一个 native tick 后重新请求 `/act` |

UE 路径有三条不可混淆的约束：

- 不调用 Habitat 的 `trajectory_to_actions()`。
- 不对 UE 响应执行 `actions_list[:1]`。
- 不截断 `continuous_action` 为 `[1][4]`；`chunk_execute_horizon=1` 才是执行前缀长度。

`single-step` 只约束 student。显式非 oracle teacher correction 仍发送完整 teacher h16，并用`teacher_execute_horizon` 控制 client 前缀；STOP 保持显式 `stop=true`。三个 client 的
student/teacher chunk 都保持训练 canonical relative action 原样下发，client follower 按同一规则累计 yaw、旋转后续 `dx/dy`，server 不做 simulator 私有重编码。legacy `actions` 路径也受同一个默认半 Horizon 或 client 显式覆盖窗口约束。

这些 navigation/DAgger chunk 是空间轨迹，而且 teacher/correction 可重写 student chunk，因此 DAgger collector当前不公布 RTC handler capability。普通 navigation handler 已支持 prefix conditioning；只有 backend 也能提交真实 temporal subchunk 时才可在线启用。trained RTC 的关节 open-loop 与 online Client 验证分别使用`enactive eval data --action-chunking ...` 和 `enactive online client --action-chunking ...`，不能用 single-step
DAgger 代替。

Habitat DAgger 的默认 correction 执行不是“发现偏离后立刻完全交给 teacher”。当前顺序（全部由 server 相位机驱动，client 仅执行）是：

1. server 检测到 GT divergence，进入 post_error：扣下 oracle 字段，student 继续开（默认 2.0m，米制跨 sim 同义），这些偏离状态在 server 侧强制写 teacher label——label 是「当前（漂移）位姿 → 回到 reference → 沿 reference 前向约 1.5m」的局部轨迹，与 gt_dense 同一构造器；绝不是零 chunk（零 chunk + weight 1 会教模型冻住，首批 pe8 采集 72/96 条 teacher 样本曾带此毒 label，已修复并有回归测试）。
2. 预算耗尽后进入 rejoin：每个响应都带 oracle goal，client 用 Habitat `ShortestPathFollower` 走过去。
3. 回轨后进入 hold：oracle 沿 reference 继续拉约 1.5m（样本零权重，防 student/oracle 拉锯）。
4. reference final 与 Habitat official goal success radius 不一致时，server 把目标切到 `goal_gps` 牵引走完最后一段，由 stop-at-final 签发 STOP 样本。

## 真值稠密采集（GT Dense Collection） {#gt-dense-collection}

`gt_dense` 用来采集“Habitat 环境当前观测 + GT/oracle 未来动作”的训练样本。它和 hard-failure DAgger 的区别是：不是等模型撞墙或偏离后才写 correction，而是每次请求都根据当前真实 sim state 和 episode `reference_path` 生成一段 teacher action chunk。

当前实现的 teacher label 是：

- `action_horizon` 使用 checkpoint metadata 里的训练 horizon，例如 h16 checkpoint 写 16 步。
- `teacher_action_chunk` 是当前 pose 到未来约 `ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M` 米 reference path 的局部相对轨迹，默认 1.5m。
- `teacher_actions_discrete` 是同一段 teacher 轨迹离散化后的参考/诊断字段；当前 Habitat/UE/Go2 client 都不把它当正常执行命令。
- `execute_teacher_actions=[]` 且返回 `oracle_goal_gps`，表示训练 label 使用 dense chunk，但真正闭环执行交给 simulator 原生 planner：Habitat 使用 `ShortestPathFollower`，UE/NavBench 使用连续 A*/LOS rejoin follower。
- `post_error_student_steps=0`，避免 GT dense 采集时混入额外 student drift。

如果目标是“用 GT/oracle 走完整 episode，并保存每一步的模型输入和 dense teacher label”，推荐先采 canonical DAgger JSONL：

```bash
ENACTIVE_DAGGER_COLLECT=1 \
ENACTIVE_DAGGER_MODE=gt_dense \
ENACTIVE_DAGGER_EXECUTE_CORRECTIONS=1 \
ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M=1.5 \
ENACTIVE_DAGGER_EVERY_N=1 \
ENACTIVE_DAGGER_DATASET_FORMAT=jsonl \
HABITAT_QUERY_SERVER_DURING_ORACLE=1 \
OUT=outputs/eval/canary/<run> \
PORT=9998 \
GPU=0 \
TARGET=3 \
IDS=70,76,89 \
MODEL=output/<train>/checkpoint-XXXX \
PROMPT=scripts/configs/prompts/cot_10img.py \
bash scripts/entrypoints/eval/policy_server_eval.sh
```

对应 CLI：

```bash
enactive dagger collect output/<train>/checkpoint-XXXX \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/dagger/<stage>/gt_dense_collect \
  --target 3 \
  --ids 70,76,89 \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --mode gt_dense \
  --execute-corrections \
  --target-path-length-m 1.5 \
  --query-server-during-oracle
```

这一步输出的 `dagger_samples/all_samples.jsonl` 是 DAgger replay 格式，可通过 `dagger_replay` adapter 加入训练；它不是 LeRobot 原始训练目录。

hard_failure 数据**不导出为 LeRobot 目录**：它混着 student 的错误轨迹，普通 pose-only parquet 的动作监督取自未来位姿，无法表达「这一帧该不该学」的掩码（漂移帧的未来位姿含残余漂移惯性，会被当成示范）。hard_failure 的归宿是 DAgger JSONL：每个 server 可见并落盘的观测保存 `student_action_chunk`、从当前真实位姿/reference path 计算的 `teacher_action_chunk`，以及独立的 `correction_weight/intervene_flags` 和 `loss_weights`。混训时用 `correction_only: true` 只取实际发生纠偏且 loss 大于零的记录：

```yaml
- adapter: dagger_replay
  path: ./datasets/dagger/<name>/corrections_only.jsonl
  correction_only: true
```

`correction_only: false` 会读取所有 loss 大于零的已保存记录，包括没有实际纠偏、但拥有合法 reference-path expert 的 student/rejoin/hold/escort 状态。本地 oracle 在没有查询 server 的细粒度中间步不会产生记录，replay 也不会补造这些状态。`correction_weight` 只表示是否发生纠偏；真正参与优化的 horizon 位置始终由 `loss_weights` 决定。

仓库内的稳定全量 replay 配置是`scripts/configs/data/enactive__vln_ce_r2r_plus_dagger_all__h16.yaml`。它使用相对路径并保留 full R2R
source 提供 normalization；具体初始化 checkpoint 由 model config 或训练 CLI 选择，不写入 data YAML。

下面的 LeRobot 目录导出仅用于 **gt_dense / oracle 连续 rollout**（每帧未来位姿就是专家轨迹，无需掩码）。

如果要把 GT-dense rollout 转成 sharded execution 直接读取的原始训练格式，使用后处理导出：

```bash
enactive dagger export-sharded-dataset \
  outputs/dagger/<stage>/gt_dense_collect/server/dagger_samples \
  --output datasets/dagger/<stage>_enactive_pose_only
```

导出的目录是 LeRobot v2.1 pose-only 结构：

```text
data/chunk-000/episode_000000.parquet
videos/chunk-000/video.front/episode_000000.mp4
meta/info.json
meta/episodes.jsonl
meta/tasks.jsonl
```

这种 raw export 只适合 `gt_dense` / oracle 连续 rollout：parquet 里 `observation.state` 是连续 7D pose，`action` 按当前 DataEngine pose 约定复制同一份 pose，训练时使用 `adapter: habitat_discrete_pose` 从未来 `observation.state` 窗口构造 target。普通 hard-failure DAgger 的 `loss_weights/intervene_flags` 无法用普通 pose parquet 表达，继续走 `dagger_replay`。

这种数据主要用于补 closed-loop 退化问题：stuck 后 history 真实位姿增量变成 0、门框/近障碍状态、turn/recovery/near-goal stop 等。它不应该完全替代离线 teacher 数据，通常先小比例混入，再用固定 open-loop bucket 和 Habitat canary 检查是否改善闭环。

replay 采样是 distributed-aware 的：同一 seed 下每个 epoch 可复现，但每个 GPU rank 和 DataLoader worker获得不同的确定性切片；切片中的记录无放回遍历，全部读过后才开始下一轮。这样标称 global batch 不会因为
replay wrapper 使用相同随机流而被系统性缩小。

训练打开 replay JSONL 时按源顺序流式过滤记录，并立即校验每条可用记录的图像/位姿历史对齐合同；即使后续 `sample_fraction` 不会抽到错误记录，也会在启动时失败。Dataset 常驻内存只保存每条可用记录的
8 字节文件偏移，取样时才读取对应行，不把整份 JSON 对象复制到各 rank/worker。过滤、样本顺序、分布式切片、归一化和 loss mask 保持一致；相对资源路径继续相对于 JSONL 解析。训练期间须保持该 replay 文件不变，新的采集或合并结果应使用另一个文件，再重新构造 Dataset。

导出目录加入 data YAML 后，norm stats 由训练启动时的统一 VLA 数据流程自动重算（与所有 upload pose-only 数据集相同的口径）；不要用 `tools/data/compute_norm_stats.py` 手动生成。

## DAgger 阶段命令（DAgger Stage CLI） {#dagger-stage-cli}

`enactive dagger` 提供文件式 post-SFT DAgger stage。它不会改变默认 `enactive train` 行为；只有显式调用 `enactive dagger train` 时，才会临时生成包含 `dagger_replay` adapter 的 data config。基础配置可以同时包含轨迹和 VQA 来源：新增 replay 进入现有轨迹分支，VQA 来源及其配置保留，继续通过统一 mixed builder 训练。仅含 VQA 的基础配置仍会拒绝，因为它没有可沿用的轨迹训练合同。`enactive dagger collect` 默认从 Habitat `train` split 采集；R2R/RxR 由 `--habitat-config` 选择。省略 `--ids` 且传入 `--target 0` 会采集完整 split；不指定 IDs 且 target 为正数时按 split采集对应数量。`--simulator evtbench` 复用同一 collector、schema 和 replay loader，并且只允许显式选择 EVTBench
`train` split。当前支持 STT dynamic tracking：模型仍输出 h16，h8 仅作为空间 lookahead；client 将
h8 内单个 native tick 可达的最远前缀转换成一个速度命令，然后重新请求 `/act`。EVTBench 不接受`--single-step-student`，因为截断到 row 0 会丢失空间控制器需要的 lookahead。worker 从官方 simulator只读提取主人上一 native tick 的真实位移、controller 当前计划步长，并用完整路线只初始化 reset/停步时的运动方向；随后先沿机器人→主人预测位置的径向在当前侧放置精确 `2m` 候选，再在同一圆周放置 16 个绕障候选。候选 `snap_point` 后必须仍在官方`[1, 3]m` 距离带，并由官方 pathfinder 给出 robot→candidate NavMesh 路径。collector 对每条路径构造最大覆盖 `1.5m`、逐 row 朝向主人预测位置的 canonical h16 teacher chunk，再用与 eval 相同的空间控制器预演一个 native tick。前方、侧方和后方不再有额外成功条件；最短安全 NavMesh 路径会自然优先保持机器人当前侧。每个有效请求都同时保存 student h16 和 teacher h16。student h8 经 EVTBench 单 tick 空间控制器预演后，并与主人当前→下一 tick 的线性运动按同一时间比例检查全过程距离；当前或预测距离越过官方 `[1, 3]m`，或目标连续两次不可见时，teacher 接管一个 native tick。机器人位于主人前方本身不触发接管。安全范围内的
student STOP、停滞和 h8 总平移不超过 `0.25m` 的微调继续按模型已有 HOLD 语义处理。teacher 只有在当前和预测距离都在 `[1, 3]m`、目标可见且动态最小距离安全时才能 HOLD；否则从全圆候选中选择 NavMesh 路径最短、动态净空次优的动作。接管持续到实际距离位于 `[1, 3]m`、目标可见且当前 student native tick 安全；满足条件的当前请求立即提交 cycle 并交还 student，不用 HOLD 等待重复确认，因为下一次 `/act` 会基于新观测重新预演。一个纠正周期在满足交还条件后整体提交；collision、lost、episode 结束时丢弃 pending cycle。若机器人已经低于 `1m`，且主人在一个 native tick 内逼近得比机器人可移动范围更快，teacher 不要求本 tick 立即回到安全带或超过上一帧距离；它选择同步预演中动态最小距离最大、结束距离最大的可行候选，执行一个 tick 后重新观测并继续
recovery。只有没有可执行路径且也不能安全 HOLD 时，才不执行 student、丢弃 pending cycle 并只终止当前
EVTBench DAgger episode；普通 eval、Habitat 和其他 benchmark 不受影响。

已保存的 STT pose replay 记录使用有效的 H16 teacher target，`loss_weights` 的 16 项均为 `1.0`。正常 student 和 handoff 记录的
`correction_weight` 为 `0.0`，已提交的 recovery 记录为 `1.0`。`correction_only: true` 只读取 recovery 样本，`correction_only: false` 允许三类记录都参与训练。

采集 worker 按场景管理 main/shadow 的资源：同场景复用，跨场景确认旧 native 进程退出后重建，模型副本保持驻留。main/shadow 首次加载都以当前目标 episode 为准；重建传递采集的 Python/NumPy RNG 状态，不改为逐 episode 重新设 seed。该生命周期规则与普通 EVTBench 评测共用，详见 [Simulator](simulator.md)。

Habitat 默认使用 R2R 配置；采集 RxR English guide 时传`--habitat-config scripts/eval/configs/vln_rxr_en_no_oracle.yaml`。该文件属于保留 glx 版本的 Habitat
submodule，主仓库不复制或改写 benchmark 配置。

UE 采集使用同一 Enactive DAgger 入口，但把生命周期调度交给 NavBench：

```bash
enactive dagger collect output/<train>/checkpoint-XXXX \
  --simulator ue \
  --navbench-config configs/benchmark/runs/enactive_vln_dagger.yaml \
  --navbench-cluster <machine-cluster.yaml> \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/dagger/<stage>/round_000/ue_vln \
  --target 16 \
  --execute-corrections \
  --single-step-student
```

三份 `enactive_{pointnav,vln,objectnav}_dagger.yaml` 各自只包含一个 `train` job，并持有模型副本、
Windows worker、UE 进程和槽位数量。cluster 文件持有机器地址和启动方式。CLI 根据 checkpoint、prompt、输出和采集参数生成完整 DAgger JSON 与 SHA，再填入模板占位符；用户不手工维护 payload 路径或 SHA。传 `--ids` 时省略 `--target`；不传 IDs 时 `--target 0` 表示完整 train split。正式 UE evaluation 使用`enactive benchmark run --simulator ue`，该入口会拒绝 DAgger 模板。

正式 UE 默认只在首次收到 oracle 指令时请求 server，随后缓存 selector 并用 Python A* 继续走；到达`goal_radius_cm` 或用完 `max_steps` 后，下一 observation 才再次请求。显式传入`--query-server-during-oracle` 才逐 observation 请求 server、运行模型并记录 oracle 中间帧。两种模式下
oracle 都优先，NavBench 不解析或执行响应中陪伴的 student chunk，A* 失败也不会回退到 student。
Python A* 的每个输出点保持约一个 grid cell 的间距；长的 LOS 可见直线只返回当前 `max_points`能够覆盖的前缀。正式 10cm grid、16 点上限下，一次局部 chunk 最多约 1.6m，下一 observation 再从
UE 的实际位置重新规划。A* 使用高度图判断路线，但 position-only 动作固定输出 `[dx, dy, 0, 0]`，真实 Z 由 UE 地面与角色移动控制器决定。

每条 canonical record 保存 `assignment_id/env_id/episode_id/request_id`。NavBench 成功返回后，Enactive自动发现 `<output>/dagger_samples/sessions/*/all_samples.jsonl`，按这组请求身份去重并保留最新记录，过滤`loss_weights` 全零项，最终写出 `<output>/dagger_samples/all_samples.jsonl` 及其 summary。失败或中断只保留已有 session 原始数据，不发布新的正式 replay。根 JSONL 仍引用 session 内图片，因此不能只复制根文件或在合并后删除 session 目录。正式 UE `hard_failure` 只写 canonical JSONL；`map/sharded/both/auto` 不作为该模式的输出选项。

### 从已有 checkpoint 开始

已有一个 SFT / BC 预训练 checkpoint 时，先用小规模 DAgger 验证链路，再扩大 episode 数。下面命令里的变量按实际路径替换：

```bash
CKPT=output/<train_name>/checkpoint-XXXX
PROMPT=scripts/configs/prompts/nothink.py
STAGE=outputs/dagger/<stage_name>
```

第一步只做 dry-run，确认会同时启动 policy server 和 Habitat client，不实际采集：

```bash
enactive --dry-run dagger collect "$CKPT" \
  --prompt "$PROMPT" \
  --output "$STAGE/round_000/collect" \
  --target 1 \
  --ids 0 \
  --gpus 0 \
  --base-port 12000 \
  --single-step-student
```

确认脚本和 GPU/端口无误后，先采 1 个 episode：

```bash
enactive dagger collect "$CKPT" \
  --prompt "$PROMPT" \
  --output "$STAGE/round_000/collect" \
  --target 1 \
  --ids 0 \
  --gpus 0 \
  --base-port 12000 \
  --single-step-student
```

EVTBench STT canary 使用 train episode 的 dataset index；不要传 `--single-step-student`：

```bash
enactive dagger collect "$CKPT" \
  --simulator evtbench \
  --suite stt \
  --dataset-split train \
  --ids 6295,6296,6297 \
  --prompt "$PROMPT" \
  --output "$STAGE/round_000/evtbench_collect" \
  --target 3 \
  --gpus 0 \
  --workers-per-gpu 1 \
  --action-execute-horizon 8 \
  --execute-corrections \
  --target-path-length-m 1.5
```

采集目录结构：

```text
$STAGE/round_000/collect/
├── dagger_samples/all_samples.jsonl
├── result.json
├── summary.json
└── workers/run_<timestamp>/gpu_<id>/worker_<id>/
    ├── dagger_samples/
    ├── enactive_server_snapshots/
    ├── result.json
    └── vis/
```

检查 JSONL、图片路径和 correction 数量：

```bash
enactive dagger inspect "$STAGE/round_000/collect/dagger_samples"

enactive dagger inspect "$STAGE/round_000/collect/dagger_samples" \
  --min-corrections 1 \
  --fail-on-missing-images
```

要浏览 DAgger collect 同时产生的闭环 episode 视频、轨迹和 inference snapshot，把对应 worker 目录交给浏览器工具：

```bash
enactive tool run eval/serve_debug_artifacts.py -- \
  <collect>/workers/run_<timestamp>/gpu_<id>/worker_<id> --host 127.0.0.1 --port 18081
```

不要把 `dagger_samples/` 传给该浏览器；它仍由 `enactive dagger inspect` 检查。

如果 `corrections=0`，说明这批 episode 没触发 DAgger correction；可以扩大 `--target/--ids`，或调整 DAgger 阈值后重采。不要把全零权重样本当成有效 correction 数据继续训练。

合并为训练用 replay JSONL：

```bash
enactive dagger merge "$STAGE/round_000/collect/dagger_samples" \
  --output "$STAGE/round_000/replay/dagger_replay.jsonl" \
  --correction-only \
  --balance-by-failure-type \
  --min-corrections 1
```

当输入是采集目录时，`merge` 查找源 JSONL 会跳过本次输出路径。采集新增样本后，可以用同一条命令重新生成回放。也可以直接传入已有 replay 的 JSONL 路径，将它作为输入。

训练前先 dry-run，确认生成的临时 data config 和输出目录正确：

```bash
enactive --dry-run dagger train "$CKPT" \
  "$STAGE/round_000/replay/dagger_replay.jsonl" \
  --output "$STAGE/round_000/train_stage" \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --model-config scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
  --runtime-config scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml
```

dry-run 输出里应出现：

```text
RESUME_CHECKPOINT=$CKPT
DATASET_CONFIG_FILE=$STAGE/round_000/train_stage/configs/data_with_dagger.yaml
OUTPUT_DIR=$STAGE/round_000/train_stage/train
```

确认无误后启动 DAgger 训练：

```bash
enactive dagger train "$CKPT" \
  "$STAGE/round_000/replay/dagger_replay.jsonl" \
  --output "$STAGE/round_000/train_stage" \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --model-config scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
  --runtime-config scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml
```

默认 `sampling.mode: exhaustive` 时，base 和 replay 都在每个 global epoch 中完整遍历。需要减少某个 source的实际用量时，为它配置 `sample_fraction`；未配置时默认 `1.0`，epoch 中不会为凑比例重复较小 source。需要做 replay-only batch 的受控实验时，仍建议保留
base data config 作为归一化统计来源，并加 `--exclude-base-trajectory`。

新一轮 `enactive dagger train` 若使用上轮 checkpoint 的优化器状态并换入新 replay，请以 `IGNORE_DATA_SKIP=true` 启动。按原 batch 位置恢复时，保持 replay JSONL 内容、来源顺序和选择一致。参见 [DAgger 数据恢复](../data/configuration.md#r2rdagger-high-policy)。

`dagger_replay` 当前只提供 action target。R2R base 使用 `adapter: habitat_discrete_pose`；runtime objectives必须选择 action。若选择 `high_policy_text`，validator 会拒绝不具备该 target capability 的 replay 来源。

```bash
enactive dagger train "$CKPT" \
  "$STAGE/round_000/replay/dagger_replay.jsonl" \
  --output "$STAGE/round_000/replay_only_stage" \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --model-config scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
  --runtime-config scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml \
  --exclude-base-trajectory
```

也可手写只有 `dagger_replay` 的 data YAML，但必须提供顶层 `premerged_norm_stats_path`，通常指向起始
checkpoint 的 `normalization.json`。该模式不会从 DAgger records 自行计算归一化统计。replay-only 是诊断或恢复实验能力，不是默认建议：它会增加遗忘原始 BC/SFT 行为的风险，必须同时跑固定 open-loop 与 Habitat canary。仓库保留的最小参考配置是`scripts/configs/data/enactive__habitat_r2r_dagger_only__h16.yaml`；它只引用路径，不创建 `datasets/`。

训练输出在：

```text
$STAGE/round_000/train_stage/train/
```

训练结束后选择实际新 checkpoint，例如：

```bash
NEW_CKPT=$STAGE/round_000/train_stage/train/checkpoint-XXXX
```

先启动新 checkpoint 的 policy server：

```bash
enactive online server "$NEW_CKPT" \
  --port 9998 \
  --prompt "$PROMPT" \
  --debug-dir "$STAGE/round_000/eval/server" \
  --context-mix none=1.0 \
  --snapshot-every 1
```

另一个终端启动 Habitat eval：

```bash
enactive online habitat "$NEW_CKPT" \
  --prompt "$PROMPT" \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --target 38 \
  --ids 0-37 \
  --out "$STAGE/round_000/eval/habitat"
```

建议从小规模开始：

| round | collect 规模 |
|---|---:|
| 0 | `--target 1` 或 `--target 5` |
| 1 | `--target 38` |
| 2+ | `--target 100+` |

当前实现是文件式 hard-failure DAgger 数据回流。`--mode classic --beta 0.5` 会写入样本追踪字段，但 policy server 还没有常驻第二个 teacher policy，所以不会真正执行 online beta acting / teacher-model relabel。

常用入口：

```bash
enactive dagger inspect outputs/eval/<run>/dagger_samples --min-corrections 1

enactive dagger merge outputs/eval/<run>/dagger_samples \
  --output outputs/dagger/<stage>/replay/dagger_replay.jsonl \
  --correction-only \
  --balance-by-failure-type

enactive dagger build-data-config \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --dagger-jsonl outputs/dagger/<stage>/replay/dagger_replay.jsonl \
  --output outputs/dagger/<stage>/configs/data_with_dagger.yaml

enactive --dry-run dagger train output/<train>/checkpoint-XXXX \
  outputs/eval/<run>/dagger_samples \
  --output outputs/dagger/<stage> \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --model-config scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
  --runtime-config scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml
```

`enactive dagger collect` 与对应 simulator 的 eval 共用多 GPU worker pool。每个 worker启动一对 policy
server 和 client；结果与 replay 在结束时汇总到采集根目录。先用 dry-run 检查：

```bash
enactive --dry-run dagger collect output/<train>/checkpoint-XXXX \
  --prompt scripts/configs/prompts/nothink.py \
  --output outputs/dagger/<stage>/round_000/collect \
  --target 38 \
  --ids 0-37 \
  --gpus 0 1 \
  --workers-per-gpu 8
```

`enactive dagger iterate` 生成 collect、train、eval 各轮的工作目录。计划 YAML 只接收 `rounds` 和 `output`，也可以在命令行覆盖。阶段参数由各阶段命令接收。

```bash
enactive dagger iterate output/<train>/checkpoint-XXXX \
  --config scripts/configs/dagger/enactive_dagger_stage.yaml \
  --rounds 3 \
  --plan-only
```

全量采集 Habitat R2R train 时，给 `dagger collect` 的 `--ids` 传实际 episode ID 闭区间 `1-1136,1140-2836,2840-3340,3344-7870,7874-9163,9167-9613,9617-10837`，并按采集预算设置 `--target`。
EVTBench 的 `--evtbench-replay-teacher-config` 引用固定版本的 teacher 工件，加载器校验固定值并记录文件摘要。

### EVTBench 后退受阻标签恢复

`evtbench_pose_replay` 采集默认启用后退受阻标签恢复。用 `ENACTIVE_DAGGER_EVTBENCH_BACKWARD_RECOVERY=false`
关闭，或在摘要绑定的 `enactive_dagger_config` 工件中设置 `evtbench_backward_recovery: false`。新工件写入
schema version `4`，严格校验字段。读取 version `3` 工件时保留原行为，恢复开关为关闭。

启用时，`--evtbench-root` 须指向包含 [EVTBench `993b2cea`](https://github.com/mingti-org/EVTBench/commit/993b2ceaf972f9b4ae79fefd38f94bb7f608d1d2)
或兼容实现的源码目录，并配置对应的 `--evtbench-python` 与数据资源。使用旧版 `32b4cd6e` 采集时须关闭恢复。
恢复旧采集时使用关闭开关的设置，启用恢复时使用新的采集目录。

原始 PID 强后退且首步水平位移小于 `2 cm` 时，worker 在独立 shadow 环境复核受阻。客户端用服务实际选中的 action quantile、
标签减速区和执行前缀（默认 H8）进行 H16 转换、归一化裁剪、反归一化和原生速度转换。shadow 比较左右转 `1` 或 `2` 步后接续 PID 的四个候选，
通过距离、位移和末态朝向条件后才替换完整 `dagger_teacher_rollout`，否则保留原标签。恢复仅改变监督 payload，接管决策、
主环境动作与普通评测仍使用原有流程。

当前 CLI 已覆盖 inspect、merge、data config 注入、collect 脚本生成、train dry-run/启动和 iterate 计划。真正的在线 beta acting / teacher-model relabel 需要 policy server 常驻第二 policy 或 oracle client，目前只记录 `dagger_mode/beta` 字段，不改变 action 选择逻辑。

## 与 Simulator 的关系

DAgger 不定义 simulator 接入方式。新增 simulator 应先按 [../closed_loop/simulator.md](../closed_loop/simulator.md) 实现 `SimulatorAdapter`，再决定是否向 DAgger 提供 metrics、GT reference path 或在线 correction 支持。

如果新 simulator 不支持 oracle / teacher correction，也可以只采集 JSONL 样本，不执行在线 correction。

## 推荐验证

每次改 teacher / adapter 后先做小规模 hard-failure probe：

- correction 后 `gt_path_error_m` 是否下降。
- `gt_progress_index` 是否前进。
- 是否出现 oracle 转圈、停滞、超长 rejoin。
- correction 后 student 是否立刻再次偏离。
- 轨迹图中蓝线是否能回到黑色 GT path 附近。

只有这些闭环证据成立，才应把采集数据混入训练。
