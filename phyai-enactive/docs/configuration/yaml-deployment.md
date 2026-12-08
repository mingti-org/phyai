# 部署、采集与项目工具 YAML 逐文件索引

查运行命令和训练产物怎样接到这些配置，见 [YAML 选用与组合](yaml-guide.md)。下表的文件名均相对于各表标明的目录。

## 高层策略

`scripts/configs/high_policy/` 有 4 份文件。启动 `enactive online server CHECKPOINT --high-policy-config FILE` 时，服务端从 `provider` 选择规划器，低层动作模型仍从 checkpoint 加载。也可将文件交给支持高层策略的托管评测命令。按任务选择导航或操控策略。[高层策略合同](../architecture/high_policy/index.md)

| 文件 | 选择它的场景 |
|---|---|
| `navigation__mrr.yaml` | 导航 MRR。用 LingBot 几何记忆、候选路径和真实 RGB 证据周期性生成局部指令，配置渲染、候选数和选择器。 |
| `navigation__codex_agent.yaml` | 导航分段规划。按段更新低层指令，可配置每段调用上限、停滞重规划、图像数和停止置信度。 |
| `manipulation__codex_harness_libero_pro.yaml` | LIBERO-Pro 的多步操控规划。配置 `grasp_only` 抓取工具合同、SAM3 权重、记忆与审计产物目录，默认关闭记忆学习。 |
| `manipulation__codex_harness_single_chunk.yaml` | 操控规划器每次调用低层 VLA 执行一个动作块，再看环境决定下一步。使用视觉完成判断、环境评分和无记忆模式。 |

## 机器人与驱动

`scripts/configs/robots/` 有 9 份文件。前 7 份是**执行端**配置，供对应客户端或已接入的在线后端使用；最后 2 份由厂商 ROS 2 驱动读取。按现场机型、标定和话题填写本地副本。它们不是 RLT 训练配方：Stage 1 和离线 Stage 2 的特征准备从 Data 读取记录的动作与相机，不启动这些驱动。[ARX 配置与驱动](../closed_loop/arx.md) · [Cobot 网关与标定](../closed_loop/deployment.md)

| 文件 | 谁读取、有什么区别 |
|---|---|
| `agx_cobot__cobot_magic_2.yaml` | `agx_cobot` 双臂直控基线。指定三路相机、反馈与命令话题、30 Hz 模型和 200 Hz 发布，对关节和夹爪启用限位与跟踪检查。 |
| `agx_cobot__cobot_magic_2_cobot_sync.yaml` | Cobot RLT 环境接入已经运行的 `cobot-dagger`。外部控制器掌管硬件和控制权，Enactive 发送策略目标并核对转发回显。 |
| `agx_cobot__cobot_magic_2_gripper_tracking.yaml` | 30 Hz 发布的夹爪跟踪配置。绝对限位与跟踪检查选择两侧夹爪，等待反馈收敛。 |
| `agx_cobot__cobot_magic_2_mingti_compat.yaml` | 复现 Mingti 双臂客户端时序。30 Hz 发布，夹爪限位到 `[0, 0.1]`，跟踪误差检查选择臂关节，关闭等待收敛。 |
| `arx__x5_2023_bimanual.yaml` | ARX 双 X5 2023 的 `joint_control_v1` 客户端，接收三视图和双臂状态，以原始弧度表达关节及夹爪。 |
| `arx__x5_2025_bimanual.yaml` | ARX 双 X5 2025 的 `joint_control_v1` 客户端，配同年份末端驱动和夹爪语义。 |
| `arx__ac_one.yaml` | AC One 使用 `remote_slave`、压缩图像和主从 `RobotStatus` 话题，还声明准备位、策略起始位及过渡时间。 |
| `arx_driver__x5_2023_bimanual.yaml` | 官方 `X5Controller` 的 ROS 参数。为双臂分配 CAN 和命令/反馈话题，2023 末端选择 `arm_end_type: 0`。 |
| `arx_driver__x5_2025_bimanual.yaml` | 同一官方驱动的 2025 版，末端选择 `arm_end_type: 2`。客户端 `--env-config` 使用上面的 `arx__x5_2025_bimanual.yaml`。 |

## 仿真与传感器

`scripts/configs/simulators/` 有 6 份文件。先看接收参数。同一轮实验可以同时使用任务 YAML、相机 YAML 和服务端 Prompt，它们分别选择任务、可供采集的传感器、模型本次请求的视角。[仿真接入](../closed_loop/simulator.md) · [HM3D 与 OVON](../closed_loop/hm3d.md)

支持某个评测客户端或有该模拟器的离线示范，不表示支持在该模拟器上训练 RLT。在线 RLT 只使用已实现的后端与相应动作合同，见[后端对照](../training/rlt.md#rlt-config-ownership)。

| 文件 | 接入位置与用途 |
|---|---|
| `evtbench__habitat_camera_aligned_current4view.yaml` | `online evtbench` 或 `dagger collect --simulator evtbench` 的 `--camera-profile`。把 EVTBench 相机对齐到 1.5 m、120° HFOV，四路当前视图与相应 Prompt 配套。 |
| `hm3d__habitat_aligned.yaml` | HM3D / OVON 默认的相机配置。640×480、120°、高 1.5 m，提供前左右后四个朝向。动态池使用 `--hm3d-profile` 或 `--ovon-profile`。 |
| `hm3d__official_stretch.yaml` | 同一相机入口，改用官方 Stretch 的 480×640、42°、高 1.31 m 和 0.5–5 m 深度范围，适合固定其他条件对比相机。 |
| `ovon__stretch.yaml` | OVON 的 Habitat/Hydra 任务配置。选 `objectnav` 和 HM3D 数据，并规定 Stretch 尺寸、倾角、动作空间和 sliding。动态池用 `--ovon-config`，相机另选 `--ovon-profile`。 |
| `insight__current4view.yaml` | `online insight --insight-config`。在本地副本填写 `episodes_path` 和 `scene_root`，文件同时声明四相机、控制步长和回合预算。用于 INSIGHT 普通评测。 |
| `spacesim__remote.yaml` | `online client --backend spacesim --env-config`。连接已运行的平台，选择任务、机器人、超时和录制选项。凭据取自文件指定的环境变量。 |

## DAgger 采集

`scripts/configs/dagger/` 有 2 份文件。一次迭代的训练数据由原始 Data 和实际采集的纠偏 JSONL 生成。[DAgger 采集、训练与评估](../closed_loop/dagger.md)

| 文件 | 接入位置与用途 |
|---|---|
| `enactive_dagger_stage.yaml` | `dagger iterate CHECKPOINT --config FILE --plan-only` 使用 `rounds` 和 `output` 生成 3 轮采集、训练、评估目录计划。每轮的操作由 `collect`、`train`、`eval` 分别执行。 |
| `evtbench_pose_replay_teacher.yaml` | EVTBench DAgger 的 `--evtbench-replay-teacher-config` 默认值。固定上游版本、H16、PID 与重放参数，加载器按 JSON 兼容格式读取并验证固定值和摘要。普通 EVTBench 评测只需自己的任务与相机配置。 |

## CLI 预设索引

`cli/presets/` 有 5 份文件。`entries` 给出稳定名称到实际文件的映射，`aliases` 给出简称，有些条目还带推荐用的显存或拓扑元数据。`enactive config list` 枚举已登记的名称，未登记的配方也可以直接传路径。[预设规则](index.md)

| 文件 | 解析内容与用法 |
|---|---|
| `models.yaml` | `default` 指向 Qwen3-VL VideoViT；`pi05-rlt` 在两个阶段都指向同一份 `layerwise/action_flow` 完整 Model，离线配方只拟合其中的 `rlt_head`。用 `enactive config resolve model 名称` 核对。 |
| `data.yaml` | Data 短名，如 `enactive config resolve data default` 得到 `upload-all-h16` 对应文件。 |
| `runtime.yaml` | 训练 Runtime 短名。`mix-vlnbpe` 解析为导航训练 Runtime；`rlt-offline-actor-critic` 解析为 `rlt__offline_actor_critic.yaml`。 |
| `accelerate.yaml` | 拓扑短名。如 `ddp-g2`、`g8`。显式指定 `default` 解析为 `ds-zero2-g8`，省略训练的 `--accelerate` 则按拓扑选择规则处理。 |
| `eval.yaml` | 固定评测预设的预留索引，当前 `entries` 和 `aliases` 均为空。实际评测通过 checkpoint、Data 或环境参数指定。 |

## 文档、持续集成与技能

这 16 份按仓库根目录给出完整路径。MkDocs 读取站点配置，GitHub Actions 读取工作流，技能系统读取技能评测和界面说明。[持续集成与触发方式](../development/ci.md)

| 路径 | 用途 |
|---|---|
| `mkdocs.yml` | 文档站的导航、主题、搜索和 Markdown 扩展。用 `python docs/serve.py build --strict` 构建。 |
| `.github/actionlint.yaml` | 为 Actions 工作流静态检查声明自托管 runner 的 `gpu`、`habitat` 标签。 |
| `.github/workflows/ci.yml` | push / PR 的通用 CI，覆盖架构合同、CPU smoke、RLinf CPU 和静态检查。 |
| `.github/workflows/branch-core-performance.yml` | 定时或手动的模型核心 GPU 性能对照，选择设备和 attention 等运行条件。 |
| `.github/workflows/camera-native.yml` | 核验 Habitat 与 EVTBench 的原生相机几何，按相关变更或手动触发。 |
| `.github/workflows/canary.yml` | 用指定 checkpoint 做导航开环与 Habitat 闭环 canary。 |
| `.github/workflows/diagnose-checkpoint-abort.yml` | 手动重放 CPU checkpoint 中止问题，保留诊断材料。 |
| `.github/workflows/golden-path.yml` | 手动运行公开 Cosmos3-Nano 视频模型的导入、生成和验证流程。 |
| `.github/workflows/gpu-smoke.yml` | 手动选择真实 checkpoint 合同检查或 π₀.₅ 训练、恢复和 LIBERO 端到端 smoke。 |
| `.github/workflows/openpi-pi05-lockstep.yml` | 在 GPU 上固定条件逐步比对 OpenPI π₀.₅ 更新。 |
| `.github/workflows/rlt-upstream.yml` | 读取运行端提供的 JSON 实验规范，对齐或执行 RLT 上游工作流。 |
| `.github/workflows/stage1-alignment.yml` | 手动验证 Stage 1 实验回执与逐步张量摘要。推送至 master 时仅记录该验证的手动入口。 |
| `agents/skills/analyze-memory-snapshot/evals/eval.yaml` | 用样例快照、OOM、泄漏等任务评测显存快照分析技能。 |
| `agents/skills/debug-graph-breaks/evals/eval.yaml` | 用 `torch.compile` 的图断点案例评测定位和修复建议。 |
| `agents/skills/profile-model/evals/eval.yaml` | 用 profiler trace、缓存及分析工具选择等任务评测性能分析技能。 |
| `agents/skills/enactive-eval/agents/openai.yaml` | 配置评测技能在客户端中的显示名、简介和默认提示。 |
