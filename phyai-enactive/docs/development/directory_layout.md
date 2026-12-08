# 目录规范

本文定义 Enactive 项目中每个目录应该放什么文件。新增文件前先看本文；如果找不到合适位置，优先补充目录设计，再新增目录。

## 总原则

- `enactive/` 放可被训练、评估、推理复用的 Python 包代码。
- `scripts/` 放稳定命令入口和稳定 YAML 配置。
- `tools/` 放离线工具和仓库合同检查；允许 `tools` 调 `enactive`，不允许 `enactive/` 或 `scripts/` 反向依赖 `tools`。
- `docs/` 放可转成网站的 Markdown 文档，按读者目标组织，不按代码路径机械堆放。
- `output/`、`outputs/`、`datasets/` 放运行产物和本地数据，不提交大文件。
- `.github/workflows/` 只放仓库级 CI；PR smoke、GPU 手动检查和定期 canary 分开维护。
- 不在源码目录放设计文档、实验报告、一次性 notebook 或临时脚本。

## 顶层目录

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `README.md` | 项目入口、文档网站入口、最短说明 | 长篇实现细节、实验日志 |
| `pyproject.toml` / `uv.lock` | Python 依赖、工具配置 | 训练参数、数据路径 |
| `cli/` | 已安装的 `enactive` console script、子命令和 CLI 展示层；`cli/main.py` 是 `pyproject.toml` 声明的入口 | 模型数学、数据构建、训练 loop |
| `experiment_log*.md` | 当前实验记录；长期应迁入 docs 或实验管理系统 | 代码设计规范、API 文档 |
| `docs/assets/` | 文档网站需要引用的小图片、样式等静态资源 | 数据集、模型权重、评估输出 |
| `.github/workflows/` | CPU/static PR 检查、受控 GPU smoke、定期 canary | 私钥、机器绝对路径、实验临时命令 |
| `datasets/` | 本机数据软链或小占位说明 | 可提交训练数据 |
| `output/` | 训练 checkpoint、训练输出 | 源码、文档 |
| `outputs/` | eval、analysis、profiling 等运行输出 | 源码、长期文档 |
| `yrj_tests/` | 本机临时验证，目录整体忽略 | 任何需要提交、CI 调用或长期保存的文件 |
| `tools/ci/` | 需要提交的 pytest 仓库合同检查 | 训练/评估运行时实现、测试 fixture |
| `.venv/` | 本地虚拟环境 | 提交内容 |
| `.git/`、`.vscode/`、`.claude/` | 工具状态 | 项目代码 |

`yrj_tests/` 是本机临时目录，不能成为 CI、文档或源码的依赖。需要长期保存的仓库合同放`tools/ci/`；运行时 smoke fixture 放 `enactive/evaluation/diagnostics/fixtures/`。

顶层 `xnav/` 是项目更名以前的旧 Python package，现已完全由 `enactive/` 取代，不得重新创建源码、兼容 re-export 或残留 bytecode/cache 目录。根目录占位 `main.py` 同样不得恢复；命令行入口唯一归`cli/main.py`。产品名、CLI 命令和数据资产名称中出现 `xnav` 不等于该 package。

## `enactive/`

`enactive/` 是项目 Python 包，放训练、评估、推理都可能复用的代码。这里的代码可以被 `scripts/` 调用，但不能依赖某个具体 shell 脚本。

顶层采用六个架构域。它们是 owner 分组，不要求每个目录拥有相同文件数量，也不表示运行时互斥：

| 架构域 | 子包 | owner |
|---|---|---|
| `core/` | `common/`、`config/`、`checkpoint/`、`geometry/`、`prompt/` | 跨子系统合同、持久化、几何和输入语义 |
| `modeling/` | `models/`、`components/`、`ops/` | 完整模型、复用组件和独立算子 |
| `data/` | `dataset/`、`dagger/` | 离线数据和示教采集 |
| `training/` | `trainer/`、`rl/` | 普通训练和强化学习 |
| `runtime/` | `inference/`、`client/`、`simulator/` | 策略执行、部署协议和环境 I/O |
| `evaluation/` | `eval/`、`diagnostics/` | 质量评测和安装/加载健康检查 |

新代码先选择架构域，再选择具体 owner。只有没有业务语义、同时被多个域复用的基础设施才能进入`core/common/`；不能因为目录较小就把 `geometry/`、`prompt/` 或 `diagnostics/` 塞进 `common/`。

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `enactive/core/common/` | 全项目通用基础设施，如 logging、wire、artifact、轨迹几何与历史采样 | 数据、模型、训练专属逻辑 |
| `enactive/runtime/client/` | canonical policy HTTP client、外部协议 bridge、operator dashboard | 模型加载、policy handler、benchmark 专属模型逻辑 |
| `enactive/data/` | 数据读取、转换、VLA sample 构建 | 训练 loop、模型结构、实验脚本 |
| `enactive/data/dagger/` | simulator-neutral DAgger 采集、teacher label、JSONL/export、训练数据 adapter | 具体仿真器 client、某次实验分析 |
| `enactive/core/geometry/` | 与模型无关的坐标、轨迹、action，以及跨数据/在线链路复用的可追溯机器人运动学 | eval 专属统计、数据源私有 transform、simulator 私有协议 |
| `enactive/runtime/inference/` | 在线推理、server 运行时复用逻辑 | 离线评估报告脚本、训练逻辑、simulator 私有 adapter |
| `enactive/modeling/ops/` | 张量算子、独立内核文件、算子注册和版本化数值声明 | 模型结构、持久化模型配置、训练精度策略 |
| `enactive/modeling/models/` | 模型 family 结构、family config、generator/runtime 和模型专属 init checkpoint 导出 | 跨模型组件、训练 runtime 参数、数据路径、外部工具脚本 |
| `enactive/modeling/components/` | 跨模型可复用的 VLM、memory、action head、action tokenizer 和唯一组件 catalog | 模型 family 主 forward、trainer、simulator 协议 |
| `enactive/core/config/` | 跨 model/data/runtime 的配置组合与静态校验 | CLI 输出格式、模型私有 config 字段 |
| `enactive/evaluation/diagnostics/` | 安装/runtime 诊断及其固定小型 fixture | 真实 checkpoint、公开 benchmark 或训练数据 |
| `enactive/core/checkpoint/` | checkpoint ensure/lock/校验、sidecar 发布和通用保存/恢复生命周期 | 模型 forward、数据 payload 构造、模型专属权重映射、外部模型转换工具 |
| `enactive/runtime/simulator/` | simulator adapter/client 与 EVTBench/Habitat/Go2/MuJoCo/UE/AGX Cobot 后端；`*_worker.py` 只隔离不兼容 SDK 或系统机器人中间件 | DAgger teacher、模型推理、训练逻辑 |
| `enactive/core/prompt/` | prompt 配置解析、context mix、layout 公共逻辑 | 单个实验的 prompt 文本文件 |
| `enactive/training/sft/` | Trainer、训练 runtime dataclass、训练过程复用代码 | 具体 shell 参数、数据 YAML |

### `enactive/core/common/`

| 路径 | 应该放 |
|------|--------|
| `json_utils.py` | 跨子系统通用 JSON 对象读取、映射校验与 JSON-safe 转换 |
| `rank_logging.py` | 分布式 rank0 日志、rank-aware print/logger |
| `wire_io.py` | simulator、inference、eval、RL 共用 JSON 图片/NumPy wire 编解码 |
| `artifacts.py` | client/server 共用回合 artifact 路径和上下文命名 |
| `trajectory_ops.py` | 数据、推理、RL 共用轨迹几何与重采样 |
| `understander_sampling.py` | 训练、推理、RL 共用 understander 历史帧采样 |
| `action_chunking.py` | open-loop、online client 与 handler 共用的 action-chunk/RTC strategy 解析和 capability gate |

只有跨子系统通用、且不反向 import 产品子系统的基础设施才能放这里。

navigation policy 的请求状态机、输入 materialization、high-policy schedule 和 segment lifecycle 统一放在 `enactive/runtime/inference/navigation/`；`enactive/evaluation/online/` 只保留闭环结果后处理，不承载在线 policy runtime。

`enactive/runtime/inference/` 根目录只允许 `__init__.py`、`server.py`、`service.py`，分别表示包边界、统一入口和唯一 HTTP host。跨任务且不含 navigation/manipulation 语义的能力放 `enactive/runtime/inference/common/`；任务 helper 必须进入对应任务目录，禁止用根目录兼容转发保留旧入口。

所有远端/本地 policy client 都统一放 `enactive/runtime/client/`；不得再在 `inference/`、具体模型或 benchmark 目录下建立另一套 client/transport。

模型专属 component checkpoint schema、自动导出和 Trainer callback 也归相应 `enactive/modeling/models/<model>/`；通用 `checkpoint/`、`trainer/` 只能通过模型 hook 或 registry 发现能力，不能 import 具体 family。通用 checkpoint 发布只能消费调用方传入的 metadata/normalization payload，禁止反向 import `enactive.data`。数据层在 `dataset/common/metadata.py` 生成 modality/statistics payload；训练编排将其与已解析的数据事实交给`checkpoint/metadata.py` 构造 manifest。数据层不 import checkpoint owner，也不拥有 runtime precision 或 online policy contract。本机 IP、HCA、绝对路径、tmux session 和单次 run name 不进入 `.launch/` 或另一套启动脚本；多机启动统一走`cli -> scripts/entrypoints/train/watchdog_train.sh`，机器差异由显式参数、环境变量和不入库的部署配置提供。

### `enactive/data/`

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `adapters.py` | raw schema、reader owner、action width 和 target capability 的唯一 registry | 采样循环、loss 选择、模型输入逻辑 |
| `vla.py` | 公开 data YAML 规范化；轨迹/VQA/混合样本统一编排 | adapter 私有 transform、模型输入逻辑 |
| `trajectory/builder.py` | 统一编排 map/sharded/LIBERO 轨迹读取实现 | 字符串数据源 registry、模型输入逻辑 |
| `trajectory/map/builder.py`、`trajectory/sharded/builder.py`、`trajectory/libero.py` | 各 execution/physical contract 的边界构建 | 第二套公共数据主链 |
| `vqa.py` | 非轨迹 LM-only sample 构建 | 轨迹 transform、独立 trainer |
| `common/` | builder 共享件：mixture/采样器、DataLoader 组装、`VLADataBuildResult`、canonical action 配置、metadata 辅助 | 某个数据源的读取/转换细节、通用数据源 registry |
| `common/understander_multiview.py`、`common/norm_stats.py`、`common/data_inspect.py` | 相机字段、跨数据集统计和样本检查 | 数据源私有读取逻辑 |
| `trajectory/post_transform_stats.py` | 轨迹变换后的统计聚合 | 模型输入逻辑 |
| `trajectory/map/` | 可随机索引的 LeRobot reader、transform 与 adapter 实现 | sharded scheduler |
| `trajectory/sharded/` | episode loader、FieldSpec、scheduler、prefetch 与 adapter 实现 | 独立公共数据 registry |
| `trajectory/studio/` | map/sharded 无关的只读 source 映射、统一可视化/标注合同、外部 workspace、显式 LeRobot v3 物化和网页 | 训练 transform、第二套数据 registry、policy runtime、源数据原地修改 |

#### `enactive/data/trajectory/map/`

| 路径 | 应该放 |
|------|--------|
| `dataset.py` | `LeRobotSingleDataset`、mixture dataset、modality 读取 |
| `schema.py` | modality、statistics、metadata schema |
| `data_configs/` | `enactive_ce`、`enactive_seg_ce`、`enactive_n1` 等 map adapter 实现 |
| `transform/` | map execution 的 state/action/video transform |
| `video.py` | 按时间戳解码源视频 |
| `norm_stats.py`、`traj_stats.py`、`relative_pose_stats.py` | map execution 的统计构建 |

#### `enactive/data/trajectory/sharded/`

| 路径 | 应该放 |
|------|--------|
| `episode_loader.py` | 原始 episode 读取和 `EpisodeData` 抽象 |
| `step_extractor.py` | `StepExtractor`、`FieldSpec`、FieldExtractor |
| `transforms/` | sharded execution 的 dict -> dict transform |
| `scheduler.py` | shard 规划、DDP/worker 分片、prefetch |
| `dataset.py` | `ShardedEpisodeDataset`、`MixtureDataset` |
| `registry.py` | sharded 实现到中央 dataset adapter registry 的薄接口 |
| `data_types/` | sharded raw schema 与 transform 实现 |
| `factory.py` | 从 YAML/dict 构建 dataset |
| `traj_stats.py` | run-local post-transform absolute-trajectory 统计、严格 artifact 校验与跨节点广播 |

设计说明不放在这里，应写入 `docs/data/index.md`。

#### `enactive/data/trajectory/studio/`

| 路径 | 应该放 |
|------|--------|
| `contract.py` | 相机、三维位置、时序信号和原始字段的来源中立页面合同 |
| `annotation.py` | crop、子任务片段、标签、备注、框选与 provenance 的来源中立标注合同 |
| `formatting.py` | 元数据驱动的字段识别、显式 format spec 和重复轨迹收敛 |
| `source.py` | 只读 LeRobot/演示 source adapter 与同步帧读取 |
| `workspace.py` | 标注 JSON 的 revision 校验、原子保存和路径所有权 |
| `materialize.py` | 从规范标注生成新的 LeRobot v3 数据集，不覆盖 source |
| `server.py` | 只读媒体/episode API、标注写 API、物化入口和静态文件 host |
| `static/` | 唯一轨迹工作台前端与 vendored 浏览器模块 |

#### `enactive/data/vqa.py`

读取 LLaVA/VQA JSON/JSONL manifest，输出 LM-only VLA-compatible sample。当前实现没有复杂的私有数据类型/transform 层；如果后续 VQA 体系膨胀，再拆出专门目录。

### `enactive/core/geometry/`

放和数据 adapter、模型结构、simulator 都无关的几何逻辑，例如通用坐标转换、action 表示、yaw
wrap/unwrap，以及由 Trajectory Studio 与 live client 共同消费的已验证机器人运动学。`robot_kinematics.py` 是 Cobot Magic 双 PiPER 数值几何和共享 FK 的唯一 owner；`robot_description.py` 负责数据集内声明式 YAML + URDF 机器人描述加载；Studio 负责字段绑定和轨迹派生，
simulator 只把当前 state 投影成 dashboard articulation 合同。Habitat 的四元数和 episode 坐标约定属于 `enactive/runtime/simulator/habitat.py`；如果某个函数只服务 eval 的指标分桶，应保留在评估分析入口，而不是放进通用 geometry。

### `enactive/runtime/inference/`

| 路径 | 应该放 |
|------|--------|
| `server.py` | 统一 policy server 入口和 handler registry 选择；根目录不得新增第二入口 |
| `service.py` | 所有任务共用的唯一 HTTP host 与生命周期 |
| `runtime/precision.py` | 跨任务推理计算精度合同；参数 dtype 由 checkpoint 决定 |
| `runtime/checkpoint.py` | 跨任务 checkpoint manifest/sidecar、prompt 和 model runtime 解析 |
| `runtime/{action_noise,image_utils,model_modes}.py` | 不含任务语义的 rollout 噪声、图像转换和 visual-memory 输入模式辅助 |
| `manipulation/handler.py` | 操作任务的 canonical observation、模型 hook 调用和连续 joint action 响应编排 |
| `manipulation/server_config.py` | 操作任务 server 的显式配置和环境变量解析 |
| `manipulation/high_policy/` | 操控高层策略 contract/config/registry；Codex Harness provider 内按 policy/session/tools/perception/memory/execution/prompt 分责，工具 schema 只由 prompt 持有 |
| `navigation/handler.py` / `session_state.py` | 导航任务的模型执行、episode/session 状态容器、history/high-policy/DAgger/stop gate 和响应编排 |
| `navigation/checkpoint_runtime.py` | checkpoint 中 action horizon、trajectory、history、embodiment 等导航合同解析 |
| `navigation/{inputs,observation_runtime,request_protocol,prompting,debug,history,history_bounds,history_profiles,normalization,visual}.py` | navigation handler 的输入、观测状态、协议、prompt、request 记录、history、action 归一化和视觉辅助 |
| `navigation/segment_lifecycle.py` | navigation segment 的开始、结束和 replanning 生命周期 |
| `navigation/high_policy/` | 高层导航策略 contract、显式配置、provider registry、调度和内置 provider；不得在仓库顶层建立第二套运行时包 |
| `navigation/{action_execution,action_history_tokens,goal_text,stop_gate,summary_memory,summary_generation}.py` | 导航 action 执行、历史 token、局部目标、停止和 summary 语义 |

外部 client、执行循环和 operator UI 统一放 `enactive/runtime/client/`，不在 inference 下复制。离线 eval 的汇总分析不放这里。模型加载、family 专属 observation/action 处理和推理调用放`enactive/modeling/models/<family>/runtime.py`；不得在 inference 下创建模型专属 policy wrapper 或注册表。

### `enactive/evaluation/`

| 路径 | 应该放 |
|------|--------|
| `common/` | open-loop 与 online eval 共享的 checkpoint/runtime helper，例如 history action bounds |
| `open_loop/config.py` | `eval_trained_data.py` 的 `EVAL_*` 环境变量解析 |
| `open_loop/batch.py` | open-loop batch 模式的 worker 模型加载、dataloader、prompt 和 batched inference 阶段 |
| `open_loop/single/settings.py` | open-loop single 模式的 settings 解析 |
| `open_loop/single/runtime.py` | open-loop single 模式的模型、normalizer、dataset、collator、指标容器初始化 |
| `open_loop/single/inputs.py` | open-loop single 模式的 sample 准备和 prompt/processor 输入构建 |
| `open_loop/single/inference.py` | open-loop single 模式的模型推理和 summary 质量评估 |
| `open_loop/metrics.py` | batch/single 共用的单样本轨迹与 text 指标合同、geometry bucket |
| `open_loop/single/metrics.py` | single 模式的反归一化适配、逐样本日志和最终汇总 |
| `open_loop/single/plotting.py` | open-loop single 模式的样本 plot |
| `open_loop/action_space.py` | 从 checkpoint/data metadata 解析导航 pose 或物理 joint-position 评测合同 |
| `open_loop/joint_position.py` | 物理关节动作的逐维指标、汇总和曲线图 |
| `open_loop/physical.py` | 复用在线 model-owned hooks 的物理动作 open-loop 执行路径 |
| `open_loop/types.py` | open-loop eval batch/single 共享 dataclass |
| `open_loop/runtime.py`、`input_building.py`、`inference.py`、`metrics_plot.py` | open-loop eval 的 runtime、输入构造、推理结果抽取、指标/文本格式化辅助 |
| `online/birdview_snapshots.py` | 闭环完成后的 Habitat birdview/snapshot 合成；稳定脚本调用的实现必须在包内 |

`scripts/entrypoints/eval/*.py` 只做入口编排和结果落盘；可复用 eval 逻辑放这里。

### `enactive/data/dagger/`

| 文件 | 应该放 |
|------|--------|
| `schema.py` | `DaggerConfig`、`DaggerPolicyOutput`、`DaggerModelFeatures`、`DaggerRolloutMetrics`、sample label schema |
| `collector.py` | `DaggerCollector.observe(...)`、teacher 选择、canonical JSONL 写盘 |
| `replay_teacher.py` | 可选的 Habitat sensor-free shadow rollout、pose/坐标转换和严格 payload canonicalization；不拥有 student simulator 生命周期 |
| `dataset.py` | DAgger JSONL 到 VLA feature dict 的训练数据 adapter |
| `export.py`、`utils.py` | backend view 写盘、JSON-safe metrics、episode id 规范化 |

DAgger core 不加载模型，也不持有 student Habitat env。`replay_teacher.py` 是一个只接收场景、reference 和当前 pose 的可选 shadow-teacher owner；它的 Habitat-Sim import 在真正启用该模式时才发生，且 shadow 生命周期与 student simulator 隔离。模型输出由 online server 标准化成 `DaggerPolicyOutput`，仿真器 observation 由`enactive/runtime/simulator/` 标准化成 `SimulatorObservation`。

### `enactive/runtime/simulator/`

| 文件 | 应该放 |
|------|--------|
| `base.py` | `SimulatorObservation`、`ResetDecision`、`SimulatorAdapter` protocol、client capability 与 temporal action-slice 合同 |
| `habitat.py` | Habitat/VLN-CE observation/wire adapter 与内置 client；原生执行由 client 所有 |
| `habitat_utils.py` | Habitat client/env action discretization、snapshot/video 辅助；policy server 主路径不调用离散化 |
| `mujoco/client.py` | MuJoCo 多视角 RGB、proprioception、连续 joint action 合同与通用 environment-profile 委派；不包含 LIBERO task/session 字段 |
| `mujoco/libero_profile.py` | LIBERO profile 的 worker 生命周期、episode metadata、场景/回合控制和部署诊断 |
| `mujoco/libero_worker.py` | 隔离旧版 LIBERO SDK 的 native reset/render/step 与 base/wrist RGB-D 标定；不加载模型、不拥有 HTTP client/server |
| `agx_cobot/client.py` | Cobot Magic canonical observation、14 维 joint chunk 校验、安全门与 ROS worker 生命周期 |
| `agx_cobot/worker.py` | 机器人侧 ROS 2 image/joint topic 和双臂绝对目标发布；不连接 policy server、不加载模型 |
| `arx.py` / `arx_worker.py` | ARX X5 / AC One canonical client、准备姿态与独立 ROS 2 位置命令；复用公共动作提交和本地帧协议 |

`behavior/` 集中维护 client、解析几何和 schema。新增后端时，简单 client 放在 `<name>.py`，有独立 worker、profile 或多个控制模块的后端放在 `<name>/`。

### `enactive/training/rl/`

`enactive/training/rl/` 只放在线 RL 训练 runtime，不放 closed-loop eval client、真实世界部署 client，也不复制 simulator 协议。闭环 payload、坐标系、client/env 离散动作转换属于 `enactive/runtime/simulator/`；在线 RL 通过 backend/worker 复用这些 simulator client。

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `config.py`、`launcher.py`、`run.py`、`entrypoint.py` | RL YAML 校验、生成 RLinf config、launch/run 编排 | backend 私有 URL、simulator payload、模型结构 |
| `backends/` | `env.backend` registry 和每个在线 RL backend 的配置校验/计划/readiness/build env contract | 具体 env step 实现、worker HTTP 协议细节、坐标/action 转换 |
| `env_workers/` | RLinf env worker 类；`simulator.py` 是使用本地或远端 `SimulatorClient` 的公共环境基类 | CLI 分支、训练算法逻辑、远端服务 supervisor 通用入口 |
| `common/` | backend-neutral 奖励、metrics、审计、调度、status endpoint helper | `UE`/`Habitat` 专属字段和协议 |
| `remote_workers/` | 远端 worker 协议包，例如 UE gateway/task/worker HTTP client、Habitat farm HTTP client | 本机 simulator backend、RLinf actor/rollout 逻辑 |
| `rlinf/` | 对固定 `third_party/RLinf` runtime 的 adapter：runner、actor、rollout/env worker glue | Enactive 模型结构、backend 专属协议 |
| `policies/` | Enactive 模型接入 RLinf policy 的 wrapper | RL 之外的主模型 forward 改造 |
| `rollout/` | RL-only stochastic rollout/logprob adapter | 普通训练/推理 generator 逻辑 |

新增在线 RL backend 时，优先新增 `backends/<name>.py` 和一个很薄的`env_workers/<name>.py`。如果通过本地或远端 `SimulatorClient` 执行环境，复用 `env_workers/simulator.py`和 `enactive/runtime/simulator/<name>.py`；如果是远端服务，像 UE 一样把专属协议收在`remote_workers/<name>/`。`run.py`、`launcher.py`、`cli/commands/rl.py` 不写 backend 名称分支。

### `enactive/modeling/models/` {#model-python-naming}

模型目录必须为未来新增模型保留清晰边界。

目录以 `model_type` 表达架构，组件子目录以结构或职责命名。目录内的共同角色统一使用 `config.py`、`model.py`、`runtime.py`、`init_export.py`；专用文件使用职责名，例如 `sequence_packer.py`。同一层需要区分多个组件时使用 `<component>_<role>.py`（如 `generator_config.py`），组件拥有独立目录时使用 `<component>/config.py`。文件名不重复添加已由路径表达的模型架构前缀，也不使用 `config_<component>.py`这样的反向词序。这个规则只规范已有职责的命名，不要求每个目录都创建一整套文件。完整模型 YAML 和 CLI preset 的命名统一见[配置命名合同](../configuration/index.md#config-naming-contract)。

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `common/` | 模型公共基类、公共 config、registry、共享 flow matching loss/config | layerwise/conditioned 专属结构参数、可插拔组件实现 |
| `layerwise/` | 唯一 `LayerwiseModel`、配置 codec、执行组件接口与注册表 | 来源专属 tensor 数学或第二套 policy |
| `layerwise/action_flow/` | `ActionFlowCore`、`ActionFlowConfig`、动作 generator/head、init export | 其他架构模型 |
| `layerwise/video_action_flow/` | `VideoActionFlowCore`、`VideoActionFlowConfig`、packed MoT runtime、init export | 离线 demo-only 工具代码 |
| `conditioned/` | `ConditionedModel`、`ConditionedConfig`、动作核心、encoder/projector、init export | 逐层 MoT generator specialization |
| `understander/` | `UnderstanderModel`、`UnderstanderConfig`、动作 Token CE / decode 与 init export | 独立 generator、Trainer、policy server |
| `generator/` | `GeneratorModel`、`GeneratorConfig`、init export、internal Wan generator | 离线 parity/demo 工具脚本 |

新增模型应新增 `enactive/modeling/models/<model_name>/`，配置类和 `init_export.py` 都放在该模型目录，不把子类字段塞进父类 config，也不把模型专属导出逻辑塞进 `enactive/core/checkpoint/ensure.py`。

#### `enactive/modeling/models/common/`

| 文件 | 应该放 |
|------|--------|
| `enactive_base.py` | `EnactiveBase` 类本体：stream module contract、understander 初始化、训练、`get_action()` 推理流程和 save public facade |
| `enactive_base_save.py` | `EnactiveBase.save_pretrained` 的 checkpoint config 清理、processor 保存、HF save 调用 |
| `training_policy.py` | runtime 到模型训练接线之间的稳定策略 DTO；不保存模型结构或实验路径 |
| `mot_attention.py` | 两个 layerwise core 共享的 MoT Q/K/V 拼接、visibility mask 和 attention backend dispatch |
| `stream_capabilities.py` | 模型 stream capability dataclass |
| `action_input.py` | 共享 generator `action_input` 契约、相对位姿注入和一致性检查 |

需要把外部 batch/observation 适配成模型 tensor 时，模型 family 的专属组装放在自己的 `runtime.py`，由 `model.py` 提供薄 hook；不得在 `enactive/runtime/inference/` 为单个模型建立第二套 input adapter 父类或
registry。generator 内部 normalizer/latent preparation 仍属于相应组件，不为目录对称强行搬家。

### `enactive/modeling/components/`

`enactive/modeling/components/catalog.py` 是唯一发现入口，`spec.py` 定义 `ComponentSpec`。组件实现仍由对应子目录拥有；catalog 只聚合 runtime registry、scope 和 compatibility metadata，不实例化大模型。

| 子目录 | 应该放 | Config scope |
|---|---|---|
| `vlm/` | VLM backend、processor/vision/decoder adapter 和唯一 backend registry | model |
| `visual_memory/` | `native / video_vit` 跨 VLM 视觉记忆策略 | model |
| `geometry_memory/` | geometry encoder、projection、factory | model |
| `cognitive_map/` | causal history slot 到 map tokens 的 encoder | model |
| `action_heads/` | 可插拔 action auxiliary heads | model |
| `fast_tokenizer/` | FAST/action tokenizer backend 和 portable BPE assets | runtime |

完整 scope 和兼容矩阵见[通用能力与组件](../architecture/components/index.md)。

#### `enactive/modeling/components/vlm/`、`visual_memory/` 与 `action_heads/`

这两个目录容易混淆，边界如下：

| 目录 / 文件 | 应该放 |
|------|--------|
| `enactive/modeling/components/vlm/base.py` | VLM backend 基类、backend registry、HF model/processor 加载、backend-owned LoRA target/injection |
| `enactive/modeling/components/vlm/context.py` | 共享 understanding stream runtime、context builder、image-placeholder builder |
| `enactive/modeling/components/vlm/decoder.py` | 逐层 decoder adapter 基类和 Q/K/V、attention、MLP 访问约定 |
| `enactive/modeling/components/vlm/utils.py` | VLM backend 的 dtype/path/HF class/unwrap 小工具 |
| `enactive/modeling/components/vlm/backend.py` | 公开 re-export facade；不要把长期实现继续写回这里 |
| `enactive/modeling/components/vlm/qwen3_vl.py` | Qwen3-VL 专有逻辑：mRoPE、DeepStack、packed `grid_thw` visual forward、Qwen decoder path |
| `enactive/modeling/components/vlm/qwen3_5.py` | Qwen3.5 checkpoint-compatible config/model、hybrid linear/full decoder、逐层 decoder adapter、ViT 与 source-weight loader |
| `enactive/modeling/components/vlm/paligemma2.py` | PaliGemma2 专有逻辑：image token、SigLIP vision tower、projector、Gemma decoder path |
| `enactive/modeling/components/visual_memory/native.py` | VLM-native 视觉路径的通用 adapter |
| `enactive/modeling/components/visual_memory/video_vit.py` | 通用 video_vit adapter，不写具体 VLM 的 ViT forward |
| `enactive/modeling/components/visual_memory/temporal_vit.py` | 最底层 temporal attention primitive 和 module 注册 |
| `enactive/modeling/components/visual_memory/sequence_video_vit.py` | SigLIP/CLIP/PaliGemma 这类 `[B*T, patches, dim]` vision tower 的 video_vit 复用逻辑 |
| `enactive/modeling/components/discrete_action_head.py` | 可插拔 next-action classifier 辅助监督 head |

新增 VLM 时，优先在 `enactive/modeling/components/vlm/` 写一个薄 backend adapter。只有当新增的是一种跨 VLM 可复用的 visual memory 策略，才改 `enactive/modeling/components/visual_memory/`。

### `enactive/core/prompt/`

放 prompt 系统的公共解析和组合逻辑：

| 文件 | 应该放 |
|------|--------|
| `config.py` | prompt 文件加载，并从模块字段构造统一 `PromptAdapter` |
| `adapters.py` | 唯一的 render/tokenize/inference recipe 引擎和 processor 执行层 |
| `context_mix.py` | context mix 策略 |
| `layout.py` | prompt layout / message 构造公共逻辑 |

具体 prompt 模板文件放 `scripts/configs/prompts/`，因为它们是实验可选择配置。

### `enactive/training/sft/`

| 文件 | 应该放 |
|------|--------|
| `vla_trainer.py` | 所有主模型共用的具体 Trainer；可选 action-loss 加权、梯度路由、诊断和 profiling |
| `runtime_config.py` | train runtime YAML 解析后的结构 |
| `train_builder.py` | 统一训练入口的高层组装：model/data/collator/trainer 编排 |
| `model_wiring.py` | runtime 训练策略投影、可训练参数报告，以及 checkpoint/processor/visual/geometry/action contract 接线；不实现模型 LoRA/冻结 |
| `action_tokenizer_wiring.py` | action tokenizer 创建、token embedding resize、metadata 持久化 |
| `vla_collator.py` | `VLACoTrainDataCollator` 编排：sample tensor、goal text、context mix、VLM batch 组装 |
| `collator_helpers.py` | collator 通用 tensor/text/dtype/context helper 与纯 batch-budget 选择策略 |
| `collator_model_ready.py` | generator/video-action-flow 等已完成模型专属预处理的 batch collate |
| `collator_visual.py` | understander 图像张量到 processor frame 的转换 |
| `collator_token_sequences.py` | action-token / history-token / label / und_ar_mask 序列构建 |

模型结构参数不放 trainer；数据路径不放 trainer；trainer 应通过 batch 字段和模型 forward contract 与模型交互。模型专属组件训练 callback 放对应模型目录，不在通用 trainer 中增加 family 文件。

## `scripts/`

`scripts/` 放稳定的底层入口、shell wrapper 和 YAML 配置资产。CLI 是推荐正门；`scripts/` 是 CLI 调用的 backend，也是 tmux/watchdog/多机训练可以直接使用的兼容入口。所有配置文件与 preset 的完整命名合同以[配置体系：配置命名合同](../configuration/index.md#config-naming-contract)为唯一说明；本节只规定目录 owner。

| 路径 | 应该放 | 不应该放 |
|------|--------|----------|
| `entrypoints/{train,eval,serve}/*.py` | 按用途分类的稳定 Python 入口（train / eval / serve） | 模型/backend 私有实现细节 |
| `entrypoints/{train,eval}/*.sh` | 配套的单机/多机 launch、watchdog、Habitat 包装脚本（原 `wrappers/`，已并入对应子目录） | 具体模型结构参数 |
| `configs/models/*.yaml` | 模型结构、组件和算子选择 | 初始化权重路径、prompt、batch size、loss 权重、数据路径 |
| `configs/data/*.yaml` | `adapter + path`、action horizon 和语义化 source options | reader/execution、loss、Python transform、metadata 输出 |
| `configs/runtime/*.yaml` | SFT 目标、prompt、batch、lr、context mix、保存/eval 策略；离线 Actor-Critic 的特征提取、Actor 目标与 Critic 标签 | 模型 forward 结构、数据 reader |
| 可选 `--inference-runtime <path>` | 推理计算精度 | 参数 dtype、模型数学、训练优化器设置 |
| `configs/high_policy/*.yaml` | navigation/manipulation High Policy provider 与 provider 专属参数 | checkpoint 模型结构、simulator 配置、API key |
| `configs/robots/*.yaml` | 真机 ROS overlay/driver bring-up、topic、关节顺序、控制频率、显式 offset 和安全限位 | checkpoint、server 地址、密钥、是否允许运动 |
| `configs/simulators/*.yaml` | simulator 环境侧传感器和相机合同 | checkpoint、训练参数、policy server 行为 |
| `configs/runtime/accelerate/*.yaml` | accelerate/deepspeed/fsdp launch 拓扑 | 数据或模型语义 |
| `configs/prompts/*.py` | 可被 YAML 选择的 prompt 模板 | 公共 prompt 解析逻辑 |
| `configs/dagger/*.yaml` | DAgger collect/train/eval 的阶段编排 | 被引用 model/data/runtime 的字段副本 |
| `configs/rl/*.yaml` | 完整 online RL job 和自身 worker 拓扑 | 普通 SFT 或离线 Actor-Critic Runtime |

新文档和新配置只写 `scripts/entrypoints/`、`scripts/configs/`。旧的平铺路径和 `scripts/wrappers/`（已并入 `entrypoints/{train,eval}/`）不再保留。

### `scripts/configs/data/`

放训练/评估可选择的数据 YAML。文件名必须采用 `<source>__<dataset_or_mix>__hN.yaml`，并让 `N` 与`action_horizon` 一致；不使用含义不明的历史缩写或临时实验编号。

示例：

```text
gr00t__ce_r2r_rxr__h32.yaml
gr00t__ce_r2r_rxr__h16.yaml
gr00t__seg_ce_r2r_rxr__h16.yaml
enactive__ce_r2r__h32.yaml
vqa__processed__h16.yaml
mixed__upload_camera_plus_seg_ce_plus_vqa__h16.yaml
```

所有 data YAML 使用统一 schema：顶层至少有 `action_horizon/datasets`，且不声明 `kind`、`max_steps` 或 `valid_action_dim`。每个来源只用 `adapter + path` 选择 raw schema；storage、execution 和 target capability 由 registry 推导。训练 action/language target 及权重只由 runtime `objectives` 选择。构建器自动组合 trajectory、VQA 和 DAgger；epoch 长度由所有启用 source 的真实样本规模推导。

这里不放 Python transform、数据物化脚本，也不放生成出来的 metadata。物化后的数据目录再由这里的 YAML 引用。

### `scripts/configs/models/`

存放带 `model_type` 的完整 Model。文件名按固定顺序列出组件和布局，必要时追加算子数值标记；算子选择见 `model.operators`。SFT 新训练通过 `--init` 指定权重，训练和部署读取 checkpoint 内的 tokenizer 和归一化 sidecar。即使只拟合子图，仍传完整 Model：RLT Stage 1 用仅含 `model.rlt` 的模型，Stage 2 离线拟合与在线 episode 共用带 `model.rlt_head` 的完整 Stage 2 Model，此时 `--init` / `model.model_path` 指定冻结特征策略而不是头权重。不把内部组件规格注册为独立 Model。[Model 文件命名规则](../configuration/index.md#config-naming-contract)

### `scripts/configs/runtime/`

文件名采用 `<paradigm>__<training_recipe>.yaml`，不携带 Horizon、GPU 数、batch 或 gradient accumulation 标量。例如 `rlt__offline_actor_critic.yaml` 位于本目录，`runtime.recipe` 选择离线配方，`runtime.objectives.behavior_cloning` 与 `runtime.objectives.monte_carlo_return` 指定 Actor 和 Q 头所用的监督与权重；特征提取设置直属 `runtime`，拟合预算在 `training`。普通 SFT 继续在 `runtime:` / `training:` 中放训练策略和本次组合选择的 `prompt_path`，`artifact:` 放训练产物的服务元数据，当前唯一字段是 `online_policy_contract`。训练组装后的有效 prompt 和 artifact contract 会进入 checkpoint 各自的 owner，但不反向污染源码 model YAML。

| 子目录 | 应该放 |
|--------|--------|
| `accelerate/` | accelerate/deepspeed/fsdp launch 配置 |

accelerate 文件名只描述 backend、机器规模、sharding 和非模型 FSDP 行为变体，例如 `ds_zero2_g8.yaml`、`fsdp_full_shard_g8.yaml` 或 `fsdp_full_shard_g8_limit_all_gathers.yaml`。per-device batch、global batch、
gradient accumulation、clip 和 precision 属于 runtime；FSDP auto-wrap class 由 Model config 派生并只写入
resolved accelerate 配置；DeepSpeed launch 文件中的对应占位值必须为 `auto`。

### 可选的部署 YAML（路径自定）

可选部署文件接受 `compile_mode` 和 `compute_precision`。`compute_precision` 控制 autocast，参数 dtype 由 checkpoint 恢复。不得在这里选择 simulator、benchmark、client transport 或模型输入。外部协议由`enactive/runtime/client/` 转成 canonical HTTP observation；模型输入实现由 checkpoint 选择的`enactive/modeling/models/<family>/runtime.py` 持有。checkpoint manifest 的 `online_policy_contract` 声明 handler业务合同；precision YAML 的存在与否不得切换 handler。推理计算字段不复用带 FSDP/optimizer 语义的训练字段。

### `scripts/configs/robots/`

只放真实机器人 client 的机器无关硬件合同。ROS 环境、topic、关节轴顺序、模型/发布频率、单位和真实支持的控制限制由 backend 明确声明；不接受未应用的配置字段。AGX Cobot 实现绝对限位、步长限制和跟踪检查，ARX 直接发送物理位置目标，不能给后者填写无效的 `safety` 字段。本机 ROS overlay 路径由部署者填写；server URL、SSH 地址、账号、密钥和运动开关不进入仓库配置。
AGX Cobot / ARX Client 默认允许运动；只观测时显式传 `--disable-motion`。

### `scripts/configs/simulators/`

放 simulator client 可复用的环境侧 profile。配置只拥有真实传感器视角、安装位置和渲染参数；不能选择
checkpoint、模型输入实现、训练数据、Prompt 或 policy server。EVTBench camera profile 由`enactive online evtbench --camera-profile` 选择，并把解析后的有效值写入评测 manifest。单 client 透传同名参数；不要借用通用 `--env-profile`，后者只选择 backend 的环境/task provider。

### `scripts/configs/high_policy/`

放 policy server 可选择的 High Policy YAML。顶层统一使用 `provider`；navigation 与 manipulation分别由各自 `enactive/runtime/inference/<task>/high_policy/config.py` 严格解析公共字段和对应 provider section。同一文件不能混入其他 provider section，未知字段或错误字段类型直接报错；布尔值和数字必须使用原生
YAML 类型，不能写成 `"false"`、`"24"`。API key 不进入 YAML，继续从环境变量或 Codex auth 读取。每个 registry provider 必须有 `navigation__<provider>.yaml` 或对应 task 的 canonical配置，仓库合同测试保证不会漏配。CLI 只提供统一 `--high-policy-config`，不增加 task/provider 专属参数集。

### `scripts/configs/prompts/`

放可被 YAML 选择的 prompt recipe 文件。每个文件只声明 message format、layout 和文本 formatter。禁止在这里声明 tokenizer、媒体采样、模型要求或能力开关，也禁止实例化自定义 adapter。VLM 特有的精确序列化合约放在 `enactive/modeling/components/vlm/<backend>.py`，由加载后的 processor 暴露给公共 adapter。

## `docs/`

`docs/` 按未来文档网站组织。

| 路径 | 应该放 |
|------|--------|
| `mkdocs.yml` | 文档网站配置、导航、主题和构建输出路径 |
| `docs/index.md` | 文档首页，解释阅读路径 |
| `docs/quickstart.md` | 陌生人从零准备数据、训练、评估的最短路径 |
| `docs/configuration/` | 配置 scope、组合、解析优先级和 checkpoint 固化关系 |
| `docs/serve.py` | 本地预览和构建文档网站的 Python 入口 |
| `docs/experiments/` | 有日期的实验报告、用于阅读的原图、汇总数据和核验清单。领域页链接到对应结果。[文档组织与视觉规范](documentation.md) |
| `docs/architecture/` 与 `docs/action_context/` | 架构总览、模型结构、组件，以及模型输入、动作与上下文；`action_context/` 在网站导航中属于架构子章节 |
| `docs/data/`、`docs/training/`、`docs/closed_loop/` | 数据、训练评估和闭环机制详解 |
| `docs/data/index.md` | 数据 adapter、target capability、全遍历采样和统计量的统一合同 |
| `docs/architecture/models/` | 各模型结构详解 |
| `docs/development/` | 贡献代码、目录规范、新增模型/数据指南 |

设计文档应该进入 `docs/configuration/`、`docs/architecture/`、`docs/data/`、`docs/action_context/`、`docs/training/`、`docs/closed_loop/` 或 `docs/development/`，不放源码目录。`docs/action_context/` 保留稳定路径，但信息架构归属“架构设计”。一次实验报告如果会长期保留，应提炼成稳定设计后放入合适章节；临时记录留在实验日志。

## 输出、数据和缓存目录

| 路径 | 说明 |
|------|------|
| `datasets/` | 本机数据或数据软链，不提交真实大数据 |
| `output/` | 训练输出、checkpoint、checkpoint-local metadata |
| `outputs/eval/` | 离线评估输出 |
| `outputs/eval/canary/` | 按训练 run 和 checkpoint 组织的固定 open-loop / closed-loop canary |
| `outputs/data/analysis/` | 数据分布、轨迹统计和采样分析 |
| `outputs/data_generation/` | CoT2、数据筛选和指令标注产物 |
| `outputs/model_analysis/` | attention、可解释性和模型结构分析 |
| `outputs/training_analysis/` | loss spike、collator 指纹和训练诊断 |
| `outputs/eval/analysis/` | 开环/闭环差距、动作桥接和评测诊断 |
| `outputs/realworld/analysis/` | 真机运行复盘和视觉域分析 |
| `outputs/misc_assets/` | 与 Enactive 主流程无关但仍需保留的零散资产 |
| `outputs/profiling/` | profiling 运行产物 |
| `wandb/` | wandb 本地离线日志 |
| `__pycache__/` | Python 缓存，应由 `.gitignore` 忽略 |

新代码不应读取固定的个人临时输出目录；需要路径时通过 YAML、CLI 参数或环境变量传入。

## 新增文件放置决策

新增文件前按这个顺序判断：

1. 会被训练/评估/推理复用的库代码：放 `enactive/` 对应子包。
2. 用户直接运行的稳定入口：放 `scripts/`。
3. 训练、模型、数据和 High Policy 的可选配置：放 `scripts/configs/` 对应子目录。
4. 机制说明或贡献规范：放 `docs/`。
5. 需要提交的仓库合同：放 `tools/ci/`；本机临时验证可以放整体忽略的 `yrj_tests/`。

如果一个文件同时像两个目录都能放，优先选择依赖更少、职责更稳定的位置。例如 map 与 sharded 共用的轨迹插值和 yaw 处理放在 `enactive/core/common/trajectory_ops.py`。
