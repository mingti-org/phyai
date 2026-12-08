# 代码地图

`enactive/` 的源码按六个架构域组织：`core/`（公共合同、配置、checkpoint、几何、prompt）、`modeling/`（完整模型、复用组件、算子）、`data/`（dataset 和 DAgger）、`training/`（trainer 和 RL）、`runtime/`（inference、client、simulator）以及 `evaluation/`（eval 和 diagnostics）。域目录用于确定
owner，具体职责仍由其下的子包决定；新增代码不应因为文件较小就绕过 owner 放入 `core/common/`。

## 训练

| 文件 | 作用 |
|------|------|
| `scripts/entrypoints/train/train_enactive.py` | `layerwise` / `conditioned` / `generator` / `understander` 统一训练入口 |
| `scripts/entrypoints/train/train_conditioned_generator.py` | conditioned generator 独立训练入口 |
| `scripts/entrypoints/train/train_enactive.sh` | 所有主模型统一训练 launch |
| `scripts/entrypoints/train/train_conditioned_generator.sh` | conditioned generator 训练 launch |
| `scripts/configs/runtime/*.yaml` | 训练 runtime 参数 |
| 自定义 `--inference-runtime <path>` | 推理计算精度 runtime 参数；参数 dtype 由 checkpoint 决定 |
| `scripts/configs/high_policy/*.yaml` | server High Policy provider 与 provider 专属运行参数 |
| `scripts/configs/simulators/*.yaml` | simulator client 的环境侧传感器与相机 profile |
| `scripts/configs/models/*.yaml` | 模型结构、组件和算子选择 |
| `scripts/configs/data/*.yaml` | `adapter + path`、action horizon 和 source 语义选项 |
| `enactive/modeling/models/common/training_policy.py` | runtime 训练选择传给模型的稳定策略合同 |
| `enactive/training/sft/model_wiring.py` | 训练策略投影、可训练参数报告和非模型私有接线 |
| `enactive/modeling/models/*/model.py::configure_training()` | 模型拥有的 stream 冻结、结构不变量和 gradient checkpointing |

## 数据

| 目录 | 作用 |
|------|------|
| `enactive/data/` | adapter registry、transforms、canonical sample 与统一混合构建 |
| `enactive/core/common/trajectory_ops.py`、`enactive/data/common/` | 轨迹插值和 yaw 处理；数据集统计、相机和 metadata 工具 |
| `enactive/data/trajectory/studio/` | 导航、操作、全身控制共用的只读 source 映射、标注 workspace、LeRobot v3 物化与 Three.js 工作台 |

## 配置与诊断

| 路径 | 作用 |
|------|------|
| `enactive/core/config/composition.py` | 将 `ComponentSpec` 选择映射回原生 model YAML，并解释现有模型组件栈 |
| `enactive/modeling/components/spec.py` / `catalog.py` | 组件 metadata、`family/model/runtime` scope 和唯一组件发现入口 |
| `enactive/core/config/validation.py` | 跨 model/data/runtime/accelerate 的静态合同校验 |
| `enactive/evaluation/diagnostics/smoke.py` | 安装、wheel、checkpoint load 和 `get_action` 的 CPU smoke 诊断 |
| `enactive/evaluation/diagnostics/fixtures/smoke/` | 随 wheel 发布的固定 tiny smoke 输入，不是公开 benchmark |
| `cli/core/model_scaffold.py` | `enactive model create` 使用的仓库源码/YAML/文档生成器 |

## 模型

| 目录 | 作用 |
|------|------|
| `enactive/modeling/models/understander/` | VLM 自回归动作模型、配置、初始化导出及模型运行时 |
| `enactive/modeling/models/common/` | 模型公共基类、registry、公共配置 |
| `enactive/modeling/models/layerwise/` | 两个 layerwise core 共用的 `LayerwiseModel`、配置 codec 与 `action_flow/video_action_flow` 执行组件注册表 |
| `enactive/core/common/json_utils.py` | 跨子系统共用 JSON 对象读取、映射校验、原子写盘与 JSON-safe 转换 |
| `enactive/core/common/precision_names.py` | 与 Torch 解耦的精度与参数 dtype 名称规范化 |
| `enactive/core/common/episode_scheduler_protocol.py` | 跨客户端与在线评估复用的 episode 调度协议 |
| `enactive/core/config/presets.py` | 仓库级 model/data/runtime/accelerate preset 解析器 |
| `enactive/core/config/visual_memory.py` | 与模型实现解耦的 visual-memory 配置校验 schema |
| `enactive/core/common/wire_io.py` | simulator、inference、eval、RL 共用 wire 编解码 |
| `enactive/core/common/ros.py` | 机器人 worker 共用 ROS setup 环境构造与 raw Image 到 RGB 解码；模块不导入 ROS |
| `enactive/core/common/action_chunking.py` | open-loop、online client 和 navigation/manipulation handler 共用的 `auto/sync/rtc`、`rtc_strategy` 能力协商与 canonical prefix 校验 |
| `enactive/core/common/artifacts.py` | client/server 共用回合 artifact 路径与命名 |
| `enactive/core/common/trajectory_ops.py` | 数据、推理、RL 共用轨迹几何与重采样 |
| `enactive/core/common/understander_sampling.py` | 训练、推理、RL 共用 understander 历史帧采样 |
| `enactive/core/geometry/robot_description.py` | 数据集内声明式 YAML + URDF 机器人描述加载器 |
| `enactive/modeling/components/discrete_action_head.py` | 模型共享 next-action classifier 辅助监督 head |
| `enactive/modeling/components/cognitive_map/` | slot-aware causal history map token encoder、config 和 factory |
| `enactive/modeling/models/common/action_input.py` | 模型共享 generator `action_input` 契约 helper |
| `enactive/modeling/models/common/state_input.py` | 模型共享 `gen/und/both` state stream 放置合同 |
| `enactive/core/prompt/state.py` | und-state 离散文本序列化 |
| `enactive/modeling/models/layerwise/action_flow/` | `action_flow` 执行组件、配置和生成器实现 |
| `enactive/modeling/models/conditioned/` | `ConditionedModel` / `ConditionedConfig` 与显式条件动作核心 |
| `enactive/modeling/models/conditioned/joint_attention_dit.py` | 来源中立的 joint observation/action transformer 与统一 flow-matching generator contract |
| `enactive/training/sft/precision.py` | 全局与可选顶层组件参数 dtype 的解析、cast 和严格校验 |
| `enactive/modeling/models/conditioned/{component_schema,generator_checkpoint,training_checkpoint}.py` | conditioned generator 组件工件的 schema、初始化与内容校验；复用共享 Trainer checkpoint hooks 和保存回调生命周期，保持组件 manifest 独立 |
| `enactive/core/checkpoint/export_coordination.py` | model-owned exporter 共用的文件锁、config 等待与必填参数校验 |
| `enactive/modeling/models/generator/` | `GeneratorModel` / `GeneratorConfig` 与当前 Wan 生成器实现 |
| `enactive/modeling/models/layerwise/video_action_flow/` | `video_action_flow` 执行组件、配置和 MoT 实现 |
| `enactive/core/checkpoint/` | init checkpoint 自动导出、sidecar 原子发布、Trainer 保存回调、训练恢复生命周期和统一校验；只消费数据层提供的 payload，不反向 import dataset |
| `enactive/core/checkpoint/metadata.py` | checkpoint-local metadata 路径发现，以及从数据 payload 和已解析 runtime 事实构造 manifest；数据层不构造 checkpoint ABI |
| `enactive/core/checkpoint/saving.py` | 便携 safetensors 暂存与原子发布（`save_pretrained_safetensors`） |
| `enactive/core/checkpoint/hygiene.py` | checkpoint 品牌词/字节流合规扫描、非便携工件清理与原子发布 |
| `enactive/core/checkpoint/resume_validation.py` | DCP、PyTorch archive 与 DeepSpeed 恢复状态校验 |
| `enactive/core/checkpoint/weight_layout.py` | safetensors 分片布局与策略权重完整性校验 |
| `enactive/core/checkpoint/consolidate.py` | FSDP DCP checkpoint 合并成 HF 单目录的稳定实现 |
| `enactive/core/checkpoint/sidecars.py` | `config.json` 就绪后的 metadata/normalization/tokenizer sidecar manifest-last 原子事务 |
| `enactive/core/checkpoint/policy_contract.py` | checkpoint manifest 在线任务合同的规范取值与默认；模型 config 不拥有服务路由 |
| `enactive/core/checkpoint/loading.py` | 所有模型共享 tensor restore 校验与 checkpoint Prompt 路径解析；不转译退休命名、不猜测缺失 recipe |
| `enactive/core/checkpoint/policy_tokenizer.py` | 只解析 checkpoint-local 文本 tokenizer；外部来源由显式 checkpoint 转换命令打包 |
| `enactive/core/checkpoint/training_callbacks.py` | DDP/FSDP 保存 ownership、config 补写、一致性 marker 和周期 checkpoint finalizer |
| `enactive/core/checkpoint/publication.py` | checkpoint JSON 原子替换、目录同步与 completion record 撤销；业务 owner 决定 schema 和发布顺序 |
| `enactive/core/checkpoint/training_lifecycle.py` | resumable checkpoint、节点本地 FSDP 候选、跨节点 resume fingerprint 与 training completion 合同 |
| `enactive/modeling/models/common/flow_matching_config.py` | layerwise/conditioned 共享 flow matching generator 配置 |
| `enactive/modeling/models/common/flow_matching_loss.py` | layerwise/conditioned 共享 flow matching action loss |
| `enactive/modeling/models/common/flow_matching_state.py` | layerwise/conditioned 共享 auxiliary absolute-loss buffer、旧 checkpoint backfill 与 norm stats 安装 |
| `enactive/modeling/models/common/action_encoding.py` | conditioned/generator 共享 timestep sinusoidal encoding 与 swish |
| `enactive/modeling/models/common/attention.py` | 不依赖 diffusers 的 stream visibility、mask 和 layerwise SDPA 工具 |
| `enactive/modeling/models/common/mot_attention.py` | 两个 layerwise core 共享的 MoT Q/K/V 拼接、visibility mask、变长序列打包和算子调用 |
| `enactive/modeling/ops/` | 可复用张量算术及按算子族划分的实现注册表，参见[算子实现](#operator-implementations) |
| `enactive/modeling/models/common/operator_config.py` | 统一算子命名、退役字段拒绝及 MLP 持久化语义版本校验；旧合同经离线迁移 |
| `enactive/modeling/models/layerwise/video_action_flow/{init_export,video_generation}.py` | 可安装的 video-action-flow checkpoint 导出（含 Cosmos3-Nano 视频/动作子路径导入）与 canonical/实验视频生成实现；Golden Path 不依赖 `tools/` |
| `enactive/modeling/models/layerwise/video_action_flow/runtime.py` / `mot_forward_loop.py` | video-action-flow packed MoT 训练/推理及逐样本前向累加循环；action/latent-action/mobility/manipulation 共用表驱动 stream contract |
| `enactive/modeling/components/vlm/` | VLM backend adapters：加载 HF 或 Enactive-owned Qwen3.5 VLM、构造共享 understanding stream、适配 hybrid decoder/视觉塔 |
| `enactive/modeling/components/visual_memory/` | `native` / `video_vit` 视觉记忆 adapter、temporal core、sequence-shaped ViT 复用层 |
| `enactive/modeling/components/fast_tokenizer/` | FAST/action token tokenizer |
| `enactive/training/sft/action_tokenizer_wiring.py` | runtime-scope action tokenizer 到 processor/model/collator 的接线和 sidecar 写入 |

## 算子实现 {#operator-implementations}

`enactive/modeling/ops/` 接收张量和计算所需的参数，模型及组件负责选择实现、组织输入并拥有权重。`enactive/modeling/ops/` 声明每个算子允许的版本化数值约定与后端组合，CLI 和 checkpoint 校验可直接读取，无需加载 Torch。`enactive/modeling/ops/config.py` 校验 `operators.<算子>.{numerics, backend}`，规范化后直接传给执行 owner；不再生成单段“实现名”作为第二套调度身份。`enactive/modeling/ops/registry.py` 提供到实际实现的只读注册表。`models/layerwise/components.py` 声明每个 generator core 的默认值和适用范围，`models/common/operator_config.py` 校验模型与 checkpoint 的算子配置。

投影后的定长 attention 使用 `enactive/modeling/ops/attention/contract.py` 定义的 `ProjectedAttentionOperator`。
Q/K/V 的形状为 `[B, H, S, D]`，传入的布尔可见性 mask 为 `[B, Q, K]`，`True` 表示可见。接口显式接收 GQA 分组数和可选的 Q 缩放系数，输出为连续的 `[B, Q, H, D]`。返回值包含请求的实现、实际执行的实现和回退原因。`sdpa` 表示已调用 PyTorch SDPA 接口，内部 kernel 由 PyTorch 决定。变长 FlashAttention 使用单独的 packed Q/K/V 入口。模型负责序列打包与可见性规则，算子负责调用后端。
SigLIP 的 `input_dtype_softmax / torch_eager` 通过 HF adapter 调用返回权重的 `ops/attention/siglip.py`。视觉组件在投影前决定整块 `packed_qkv / torch_mha` 是否可用，可用时将 hidden states 和打包权重传给`ops/attention/packed_qkv.py`。

GELU、门控乘积、RoPE、门控残差、缩放和 uint8 像素归一化各有独立模块。
Gemma 适配器保留原生 GLU、RMSNorm 的默认执行路径，由 `ops/` 提供编译 GLU 和共享 FP32 RMS 计算。接入外部实现时，在对应算子目录内为后端新增文件，按该算子的签名写适配器并注册。在 `specs/` 声明其验证过的 `numerics` 与 `backend` 组合。重用现有约定时须保持其精度和 mask 行为。适配器应处理张量布局、mask、dtype 与梯度约定，保持已保存 `{numerics, backend}` 组合的数值语义。验证应覆盖完整模型构建和 checkpoint 重载后实际调用的实现，以及对应的前向、梯度或显式回退。

## 评估与分析

| 路径 | 作用 |
|------|------|
| `scripts/entrypoints/eval/eval_trained_data.py` | 离线数据评估入口，只做 CLI/env 解析、worker 编排和结果落盘 |
| `enactive/runtime/client/openpi.py` | 官方 OpenPI msgpack/websocket 到 canonical HTTP `/act` 的无模型 client bridge；包含 LIBERO runner 字段映射 |
| `enactive/core/checkpoint/policy_normalization.py` | checkpoint-local q01/q99 state/action policy normalization，不读取 benchmark 名称 |
| `enactive/modeling/models/layerwise/action_flow/runtime.py` | action-flow 专属训练/推理输入、condition 和 action runtime；包含 Pi0.5 三路图像、token/state policy 合同 |
| `enactive/modeling/models/generator/runtime.py` | generator 模型加载、DROID observation 组装、q99 归一化和 action 解码 |
| `enactive/runtime/inference/manipulation/handler.py` | 操作任务 handler：通过 canonical HTTP 调用模型自有 observation/action runtime hooks |
| `enactive/runtime/inference/manipulation/server_config.py` | manipulation server 的显式配置与唯一环境变量解析入口 |
| `enactive/runtime/inference/manipulation/high_policy/{contract,config,registry}.py` | 操控 high-policy 公共合同、严格 YAML 配置和唯一 provider registry；不继承导航状态合同 |
| `enactive/runtime/inference/manipulation/high_policy/codex_harness/policy.py` | Codex Harness 单轮 planner 编排，不拥有 Responses transport、Memory、感知或 primitive 物理执行 |
| `enactive/runtime/inference/manipulation/high_policy/codex_harness/{session,tools,sam3,perception,memory,execution,program,prompt}.py` | Responses 生命周期、本地工具执行、进程内 SAM3、RGB-D、Memory、VLA/grounding 状态、有界程序规划和能力驱动的工具 schema；`prompt.py` 是 schema 唯一 owner |
| `enactive/runtime/inference/common/openai_responses.py` | 导航/操控 Codex provider 共用的任务中立 Responses API、认证配置和图像编码 helper |
| `enactive/runtime/inference/common/{precision,checkpoint,action_noise,image_utils,model_modes}.py` | 跨任务推理合同：精度、checkpoint sidecar、rollout 噪声、图像转换与 visual-memory 输入模式；不得含具体任务语义 |
| `scripts/entrypoints/eval/openpi_libero_suite.py` | 托管单个 policy server worker，运行所分配的官方 LIBERO suites，汇总指标和视频 |
| `scripts/entrypoints/eval/openpi_libero_paired_eval.py` | 顺序运行 Enactive/官方阶段，可在显式 GPU 间并行分配 suites，并输出同一 2000 episodes paired comparison |
| `tools/psi0/` | 官方 Psi0 下载、逐 tensor remap/report 和隔离 reference training lockstep；不被正式 model/train runtime import |
| `enactive/runtime/inference/server.py` | 统一在线 policy server 入口；选择 handler 后使用 canonical HTTP `/act` |
| `enactive/runtime/inference/service.py` | 所有 handler 共用的唯一 FastAPI 路由与 uvicorn 生命周期 |
| `enactive/runtime/protocol.py` | 推理、客户端与仿真器共享的观测/动作计划 dataclass、连续动作 wire 合同与 `CanonicalAdapter` |
| `enactive/runtime/inference/navigation/handler.py` / `session_state.py` / `replan_control.py` / `act_pipeline.py` / `act_stages.py` / `snapshots.py` | 导航 online handler、episode/session 状态容器、replan/GT/summary 协作者、`_act_impl` 四阶段管道与推理快照保存 |
| `enactive/runtime/simulator/mujoco/_worker_common.py` | LIBERO / RoboCasa / RoboTwin 隔离原生 worker 共享的 Python 3.8 兼容 RPC、四元数与参数校验工具 |
| `enactive/runtime/simulator/objectnav_native.py` | HM3D / OVON 共享原生 ObjectNav 仿真客户端基类 |
| `enactive/runtime/simulator/robot_client_utils.py` | ARX 与 AGX Cobot 真机客户端共享配置校验与指令轮询工具 |
| `enactive/evaluation/online/results_registry.py` | 在线仿真后端名到结果汇总 finalizer 的评估侧注册表 |
| `enactive/runtime/client/deploy.py` / `deploy_media.py` | 统一部署客户端循环与视频/帧捕获/dashboard 展示辅助 |
| `enactive/runtime/client/dashboard.py` / `dashboard_ui.py` | 在线部署 operator dashboard 服务与前端模板 |
| `enactive/training/sft/vla_trainer.py` / `vla_trainer_io.py` | 共享训练循环与 checkpoint I/O、步级诊断混入 |
| `enactive/training/rl/rlinf/{runtime,losses,rollout_worker,env_worker,actor,runners}.py` | RLinf 适配门面与按职责拆分的 loss/advantage、rollout、env worker、FSDP actor 和 runner |
| `enactive/training/rl/env_workers/ue.py` / `{ue_support,ue_dispatch,ue_outcomes}.py` | UE 远端 RL 环境编排与槽位、生命周期/调度、outcome/batch 协作者 |
| `enactive/data/dagger/` | simulator-neutral DAgger 采集、teacher label、JSONL/export、训练数据 adapter |
| `enactive/runtime/inference/navigation/action_history_tokens.py` | 导航在线 hist action token 插值与 debug 文本 |
| `enactive/runtime/inference/navigation/summary_memory.py` | 导航 summary/progress 解析和 completion 判断 |
| `enactive/runtime/inference/navigation/summary_generation.py` | 导航 VLM summary 生成（`understander.generate`）与 `<summary>` tag 提取 |
| `enactive/core/prompt/markers.py` | geometry/cognitive-map prompt marker 的 token ID 与 span 定位 |
| `enactive/runtime/inference/navigation/stop_gate.py` | 导航在线 stop gate / verifier ablation |
| `enactive/runtime/inference/navigation/goal_text.py` | 导航在线模型输出的宽松局部 goal parser，保持 forward/left/up 正号约定 |
| `enactive/evaluation/open_loop/goal_parsing.py` | Understander goal 坐标文本解析与 understander→generator 坐标变换（开环 eval 指标用） |
| `enactive/evaluation/open_loop/config.py` | `eval_trained_data.py` 的 `EVAL_*` 环境变量解析（frozen `OpenLoopEvalConfig.from_env`） |
| `enactive/evaluation/open_loop/batch.py` | `eval_trained_data.py` batch 模式的模型加载、dataloader、prompt 和 batched inference 阶段 |
| `enactive/evaluation/open_loop/single/settings.py` | `eval_trained_data.py` single 模式的 settings 解析 |
| `enactive/evaluation/open_loop/single/{runtime,inputs,inference,metrics,plotting}.py` | `eval_trained_data.py` single 模式的模型/dataloader、输入、推理、指标和可视化阶段 |
| `enactive/evaluation/open_loop/types.py` | open-loop eval batch/single 共享 dataclass |
| `enactive/evaluation/open_loop/action_space.py` / `joint_position.py` / `physical.py` | metadata 驱动的动作空间分派、物理逐维指标/图和部署同路的机械臂开环执行 |
| `enactive/evaluation/open_loop/runtime.py` / `input_building.py` / `inference.py` / `metrics_plot.py` | open-loop eval 的 runtime、输入构造、推理结果抽取、指标/文本格式化辅助 |
| `enactive/runtime/inference/navigation/server_config.py` | navigation handler 的 `ENACTIVE_SIM_*` 环境变量解析（frozen `NavigationServerConfig.from_env`） |
| `enactive/runtime/inference/navigation/{inputs,observation_runtime,request_protocol,prompting,debug,history,history_bounds,history_profiles,normalization,visual}.py` | navigation handler 的输入/观测/协议/prompt 阶段、request 记录、history、归一化和 visual helper |
| `enactive/runtime/inference/navigation/high_policy/{contract,config,registry,schedule}.py` | high-policy 合同、严格 YAML 配置、provider 注册和调度；provider 实现在同目录的 `providers/` 下 |
| `enactive/evaluation/online/birdview_snapshots.py` | 闭环完成后把 Habitat 视频鸟视图合入 inference snapshot 的可安装实现；`tools/eval/` 只保留兼容包装 |
| `enactive/evaluation/online/{dynamic_evaluation,dynamic_pool,episode_scheduler,worker_resources}.py` | Habitat/EVTBench 持久化 episode lease、固定 worker pool、OOM 证据和进程组恢复 |
| `enactive/evaluation/online/evtbench_pool.py` / `evtbench_results.py` | EVTBench server+client 调度、按 dataset index 恢复和官方 SR/TR/CR 归并 |
| `enactive/runtime/simulator/habitat.py` | Habitat adapter/client、XYZW 四元数旋转和 local XYZ 到 Enactive forward/left 坐标约定 |
| `enactive/runtime/simulator/mujoco/client.py` / `libero_profile.py` / `libero_worker.py` | 通用 MuJoCo client 合同、LIBERO task/session profile、隔离 native RGB-D/primitive 执行三层边界 |
| `enactive/runtime/simulator/evtbench.py` / `evtbench_worker.py` | EVTBench canonical client、连续速度换算和隔离 TrackVLA `TrackEnv` worker |
| `enactive/runtime/simulator/agx_cobot/client.py` / `agx_cobot/worker.py` | Cobot Magic canonical client、安全门与隔离 ROS 2 双臂/三相机 I/O |
| `enactive/runtime/simulator/arx.py` / `arx_worker.py` | ARX X5 / AC One canonical client、准备流程、temporal commit 与厂商 ROS 2 位置命令 |
| `enactive/runtime/client/deploy.py` / `enactive online client` | 真实世界/仿真 live client loop；驱动所有注册 backend 通过统一 `--server-url` 连接 policy server，并拥有 RTC 推理/执行 overlap；SSH/VPN/端口转发属于外部部署环境 |
| `scripts/entrypoints/eval/policy_server_eval.sh` | 通用 closed-loop eval/DAgger launcher；无本机 client hook 时只启动 server 等远端连接 |
| `scripts/entrypoints/eval/clients/` | 可选本机 simulator client hook；只给能脚本化本机启动的 eval client 添加 |
| `tools/ci/` | 干净 clone 必须可运行的仓库合同检查；仅由 CI/维护者调用，不进入 Enactive runtime |
| `outputs/eval/` | 评估输出 |
| `outputs/data/analysis/`、`outputs/model_analysis/`、`outputs/training_analysis/`、`outputs/eval/analysis/`、`outputs/realworld/analysis/` | 按数据、模型、训练、评测和真机分类的分析输出 |

## 扩展教程

| 扩展 | 教程 |
|---|---|
| 模型家族 | [新增模型](./add_model.md) |
| VLM、memory、动作头或 tokenizer | [新增通用组件](./add_component.md) |
| 数据 raw schema 或 adapter | [新增数据 Adapter](./add_data.md) |
| Prompt recipe | [新增 Prompt](./add_prompt.md) |
| 导航或操作 planner provider | [新增 High Policy](./add_high_policy.md) |
| simulator/client | [新增仿真后端](./add_simulator.md) |
| 用户命令 | [新增 CLI 命令](./add_cli.md) |

## 在线 RL

| 路径 | 作用 |
|------|------|
| `enactive/training/rl/config.py` | 在线 RL YAML 解析、默认值和跨字段校验 |
| `enactive/training/rl/launcher.py` | 生成 RLinf Hydra 配置、run-scoped 输出目录和 Ray runtime 目录 |
| `enactive/training/rl/run.py` / `entrypoint.py` | CLI/launcher 到 RLinf 训练入口的编排 |
| `enactive/training/rl/backends/` | `env.backend` registry；UE/Habitat backend 的 validate/build/plan/readiness contract |
| `enactive/training/rl/env_workers/` | RLinf env worker 实现；`simulator.py` 通过本地或远端 `SimulatorClient` 共享 rollout、reset 和槽位记账 |
| `enactive/training/rl/common/` | backend-neutral reward、metrics、audit、scheduling、status endpoint helper |
| `enactive/runtime/simulator/remote/` | UE、Habitat farm 等远端 worker/gateway/task/outcome/HTTP service 协议 |
| `enactive/training/rl/rlinf/` | Enactive 对固定 `third_party/RLinf` 的 runner/actor/worker adapter |
| `enactive/training/rl/policies/` | Enactive 模型的 RLinf policy wrapper |
| `enactive/training/rl/` | RL-only stochastic action rollout/logprob adapter |

在线 RL 通过 `enactive train --config JOB` 启动，作业 YAML 的 `algorithm.name` 选择算法，`env.backend` 选择环境。管理命令直接接在 `train` 后面，例如 `enactive train plan JOB`。[新增环境后端](../training/online_rl.md#add-online-rl-backend)
