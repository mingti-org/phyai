# YAML 选用与组合

做一次普通训练，先选 **Model**（训练哪种结构）、**Data**（从哪些样本学习）、**Runtime**（学什么、怎样更新），再按机器选择 **Accelerate**（多少进程、怎样分片），并提供初始权重或续训点。学习率、batch 等 `training:` 字段放在同一份训练 Runtime 里。部署已训练的策略时，入口换成 checkpoint，服务端和客户端各自选择需要的运行配置。

## 逐文件目录

截至 2026-12-06，当前主仓工作树有 **224 份**源 YAML/YML，其中 **203 份**在 `scripts/configs/`，**5 份**是 CLI 预设索引，**16 份**用于文档、CI 和技能。统计包括尚未提交的新配方，按实际存在的文件计数。每个分册均逐行列出文件名和选择它的理由。

| 目录（仓库相对路径） | 份数 | 由谁读取 |
|---|---:|---|
| `scripts/configs/models/` | 42 | 选择模型架构、组件与算子。RLT Stage 1 选仅含特征的 Model，Stage 2 离线与在线 episode 共用带 `model.rlt_head` 的完整 Model。[模型逐文件索引](yaml-models.md) |
| `scripts/configs/data/` | 68 | `train MODEL DATA`、`data`、评测与离线特征准备读取数据源、adapter、动作语义和 horizon。[数据逐文件索引](yaml-data.md) |
| `scripts/configs/runtime/` 直属 | 39 | 训练 Runtime，包含 SFT 目标与执行、离线 Actor-Critic 配方或作业引用的共享设置。[训练逐文件索引](yaml-training.md) |
| `scripts/configs/runtime/accelerate/` | 23 | `train --accelerate` 选择 DDP、FSDP 或 DeepSpeed 的进程拓扑。[训练逐文件索引](yaml-training.md) |
| `scripts/configs/rl/` | 10 | `train --config JOB` 读取在线算法、策略权重、环境、采集与训练调度。[训练逐文件索引](yaml-training.md) |
| `scripts/configs/high_policy/` | 4 | policy server 选择导航或操控高层规划器。[部署逐文件索引](yaml-deployment.md) |
| `scripts/configs/robots/` | 9 | 7 份机器人接入配置供客户端或 RLT 环境使用，2 份 ROS 参数供 ARX 厂商驱动使用。[机器人逐文件索引](yaml-deployment.md) |
| `scripts/configs/simulators/` | 6 | 环境或评测 worker 读取任务、相机、场景或远程平台参数。[仿真逐文件索引](yaml-deployment.md) |
| `scripts/configs/dagger/` | 2 | `dagger iterate` 读取轮次计划，EVTBench 采集读取固定版本的重放教师。[采集逐文件索引](yaml-deployment.md) |
| `cli/presets/` | 5 | CLI 把短名解析为实际文件，`eval` 命名空间当前为空。[预设逐文件索引](yaml-deployment.md) |
| `.github/`、`agents/skills/`、`mkdocs.yml` | 11 + 4 + 1 | GitHub Actions 和 actionlint、技能系统、文档构建使用。[项目工具逐文件索引](yaml-deployment.md) |

命令示例从仓库根目录运行，使用仓库 `.venv` 中的 `enactive`。`$...` 表示要先设置的本机路径或部署参数。用 `config list` 查已登记的短名，用 `resolve` 找文件，用 `inspect` 看实际字段。`train --config` 接受 YAML 路径，相对路径以 `--repo`（默认项目根）为基准。`train --runtime` 接受 Runtime 短名或路径。在线作业内 `runtime: ../runtime/xxx.yaml` 相对于**作业文件所在目录**解析。

```bash
source .venv/bin/activate
enactive config list model
enactive config resolve model pi05-rlt
enactive model explain pi05-rlt
enactive config inspect --model default --data default --runtime default
```

## 同一个训练入口怎样选配方

`enactive train` 先读配方内容再选择处理方式。具体配方支持的参数可用 `enactive train --config 文件路径 --help` 查看。

| 要做的事 | 传给 `train` 的配置 | 还要提供什么 | 得到什么 |
|---|---|---|---|
| 普通 SFT | `MODEL DATA --runtime RUNTIME`，或 `MODEL DATA --config RUNTIME文件` | `--init` 完整兼容策略或 `--resume` 训练 checkpoint，可选 Accelerate | 训练 checkpoint 及模型、归一化等推理所需资产 |
| RLT Stage 1 | 同一 SFT 入口，Model 的 `model.rlt` 建表征分支，Runtime 的 `runtime.objectives` 选表征重建和动作损失 | 匹配的示范 Data、初始策略或续训点；可选 Accelerate 拓扑 | 含已训练表征编码器/解码器的 Stage 1 checkpoint |
| RLT Stage 2 离线 Actor-Critic | `train prepare --runtime RUNTIME`，再 `train --model pi05-rlt-actor-critic --runtime RUNTIME` | `runtime.recipe: offline_actor_critic`，`--init` 提供冻结特征。准备读 Data 与标注，拟合读特征缓存 | 特征缓存和 v2 组件。组件含完整 Stage 2 Model 声明和 `rlt_head` 权重 |
| Stage 2 在线 RLT | `--config JOB` 且 `algorithm.name: rlt_ac` | episode 作业用 `model.config` 选 Stage 2 Model，`model.model_path` 选冻结特征，`env.backend` 选后端。可用 `training.component_init_dir` 载入离线组件 | 在线优化器、回放和训练快照 |
| 导航在线 PPO / GRPO | `--config JOB` 且 `algorithm.name: ppo` 或 `grpo` | 作业内选策略、reward、环境、rollout、资源与更新方式 | 在线更新的策略及训练状态 |
| 旧式离线 Actor 模仿 | `--config JOB`，文件中有 `features`、`output_dir`、`validation_episodes` | 已准备的冻结特征缓存及完整留出回合 | 带留出验证的 Actor 初始化组件。[示例](../training/rlt.md) |

普通 SFT 从 Data 取样，可用 Accelerate 启动训练进程。在线 RL 从环境取样，用作业里的 `cluster`、`env`、`rollout` 安排资源。离线 Actor-Critic 从示范缓存取样，不选在线算法或环境。训练入口由 YAML 内容决定，不靠文件名推断。

## 导航 SFT、分布式与恢复

默认组合是 `qwen3-vl-video-vit` + `upload-all-h16` + `mix-vlnbpe`。这里显式选 `g8`，对应单机 8 进程 ZeRO-2。先准备该 Data 指向的轨迹和匹配的 Qwen 策略 `NAV_INIT`。从 VLM 组件开始时，用 `enactive ckpt export-init MODEL DATA --runtime RUNTIME --vlm-path VLM --output INIT` 组装起点，再将 `--init` 指向这个目录。特定架构需要的附加组件见[模型逐文件索引](yaml-models.md)。

```bash
enactive config validate --model qwen3-vl-video-vit --data upload-all-h16 \
  --runtime mix-vlnbpe --accelerate g8
enactive distributed plan --runtime mix-vlnbpe --nodes 1 --gpus-per-node 8
enactive train qwen3-vl-video-vit upload-all-h16 --runtime mix-vlnbpe \
  --init "$NAV_INIT" --accelerate g8 --output outputs/train/nav --dry-run --print-cmd
```

确认后去掉 `--dry-run --print-cmd` 启动。临时改变学习率可在本次命令追加 `--set training.learning_rate=2e-5`。续训时保持原先有效的配置，`NAV_RESUME` 指向含优化器等训练状态的 `checkpoint-N`。新训练输出目录下的 `resolved_configs/` 保存生效的 `model.yaml`、`data.yaml`、`runtime.yaml`、使用拓扑时的 `accelerate.yaml`，以及来源记录 `sources.yaml`。排查旧 run 的参数时先读这一份。

```bash
enactive train qwen3-vl-video-vit upload-all-h16 --runtime mix-vlnbpe \
  --resume "$NAV_RESUME" --accelerate g8 --output outputs/train/nav
```

其他模型仍由各自的 Model、Data 和 Runtime 组成。π₀.₅ 操控微调用 `pi05` + 匹配关节 Data + `pi05-joint-position`。Understander 的动作 Token 训练用 `pi0-fast` + 匹配 Horizon 的数据 + `autoregressive-action-fast`，官方 FAST 权重需选对应的动作后缀 Prompt。Conditioned 的联合注意力动作头可配 `joint-attention-dit-posttrain`。视频/动作 Generator 的 DROID 配方可选 `dreamzero-5b-train` + `droid-h24` + `wam-droid` 或 `wam-droid-lora`。[π₀.₅ 微调](../training/pi05_finetuning.md) · [FAST 导入与训练](../architecture/models/understander.md#official-fast-import) · [Conditioned](../architecture/models/conditioned.md) · [Generator](../architecture/models/generator.md)

## RLT 两阶段：以 ARX X5 示范为例

**Stage 1** 选 `pi05-rlt`、ARX 双臂 H50 Data 和 `vla__representation_action.yaml`。Model 里的 `model.rlt` 决定两层编码器、两层解码器和 2048 维表征，Runtime 决定同时训练动作预测和表征重建。此处 ARX 是数据来源，不是训练后端；双卡 DDP 也只是本例的拓扑选择。`ENACTIVE_ARX_DATASET` 指向转换好的 ARX LeRobot 数据，`ARX_INIT` 指向兼容的初始策略。从 OpenPI `pi05_base` 开始时，先转换 H50 权重并归档对应的策略文本 tokenizer。

```bash
ARX_DATA=scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml
STAGE1_RUNTIME=scripts/configs/runtime/vla__representation_action.yaml
enactive config validate --model pi05-rlt --data "$ARX_DATA" \
  --runtime "$STAGE1_RUNTIME" --accelerate ddp-g2
# 已有兼容初始化目录时可跳过转换。首次转换请让 ARX_INIT 指向新目录。
enactive openpi convert --openpi-checkpoint "$PI05_BASE_CHECKPOINT" \
  --policy-tokenizer "$POLICY_TOKENIZER" --action-horizon 50 --dtype float32 --output-dir "$ARX_INIT"
enactive train pi05-rlt "$ARX_DATA" --runtime "$STAGE1_RUNTIME" \
  --init "$ARX_INIT" --accelerate ddp-g2 --output outputs/rlt/arx-stage1
```

**Stage 2 离线**先准备特征：`ARX_STAGE1` 指向训练后的冻结 checkpoint；`ARX_DATA` 必须匹配动作轴、单位、参考系和 horizon；`ARX_INTERVALS` 提供 `source_index`、`episode_index`、起止帧和成功/失败结果。此步不构建 Actor 或 Critic，不需要 Model。本例由 Data 的 `joint_action_coordinates` 提供物理标定，不需要执行器。[坐标来源与旧 checkpoint](../data/configuration.md#joint-action-coordinates)

拟合显式选择完整 Stage 2 Model `pi05-rlt-actor-critic`。它与 `pi05-rlt` 的冻结特征和算子匹配，并在 `model.rlt_head` 声明 Actor 和 Q 头。`--init` 提供冻结策略，缓存约束特征身份、输入形状和坐标。本例用 25 步动作块，Actor 从参考动作、`z_rl` 和关节状态预测示范动作。两个 Q 头用 MSE 回归按 `gamma: 0.99` 算出的回报标签，每两次 Critic 更新拟合一次 Actor。[Model 字段](yaml-models.md#rlt-head)

```bash
CACHE=outputs/rlt/arx-offline-actor-critic/features
RUN=outputs/rlt/arx-offline-actor-critic/fit
enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic
enactive train prepare --runtime rlt-offline-actor-critic --init "$ARX_STAGE1" \
  --data "$ARX_DATA" --annotations "$ARX_INTERVALS" --output "$CACHE"
enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$ARX_STAGE1" --features "$CACHE" --output "$RUN"
```

**Stage 2 在线**沿用同一冻结 checkpoint 和完整 Stage 2 Model。ARX mock 作业选择 `model.config: pi05-rlt-actor-critic`、`algorithm.name: rlt_ac` 和 `env.backend: arx`，通过 `env.arx.action_encoding` 声明关节和夹爪的物理标度。要用上一步的 Actor 与 Critic 开始新的在线 run，复制该作业，在已有 `training` 段加入 `component_init_dir`，填入 `$RUN/model` 的绝对路径。将 `output_dir` 指向新的在线输出目录，随后在副本上校验并启动。[逐步示例与真机准入条件](../training/rlt.md#episode-component-initialization)

```bash
export ENACTIVE_RLT_FEATURE_CHECKPOINT="$(realpath "$ARX_STAGE1")"
ARX_JOB="$RUN/arx-mock-online.yaml"
cp scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml "$ARX_JOB"
${EDITOR:-vi} "$ARX_JOB"
enactive train validate "$ARX_JOB"
enactive train plan "$ARX_JOB"
enactive train --config "$ARX_JOB"
```

优化版两阶段共享 Torch GELU 和 SDPA 组合，`pi05-rlt-actor-critic` 增加 `identity` Actor 与带投影的双 Q。Cobot 的 eager 配对使用显式 FP32 QK/softmax，其 Stage 2 Model 选有界 `tanh` Actor 与无投影双 Q。作业还须满足后端的动作范围与现场标定合同。[模型逐文件索引](yaml-models.md) · [吞吐实验的任务与硬件](../experiments/pi05-manufacet-2026-11-28/throughput.md)

## 用 Habitat 和 UE 进行在线强化学习

以 Habitat PPO 和 UE GRPO 为例。用 `python scripts/fetch_deps.py rlinf` 下载 RLinf，再安装仓库 `rl` 依赖组，设置 `ENACTIVE_RL_MODEL_PATH` 及所选作业引用的环境变量。实际运行需要对应的 Habitat farm 或 UE worker。`validate` 查配置，`plan` 查部署与进程安排，`readiness` 查启动条件。`validate`、`plan` 及相应管理命令接受作业路径作为位置参数。[在线 RL 环境准备](../training/online_rl.md)

```bash
PPO_JOB=scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml
GRPO_JOB=scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
enactive train validate "$PPO_JOB"
enactive train plan "$GRPO_JOB"
enactive train --config "$GRPO_JOB" --dry-run
```

正式运行时传 `enactive train --config "$PPO_JOB"` 或 `enactive train --config "$GRPO_JOB"`。作业评测、导出、worker 管理和 Ray 操作同属 `enactive train`。原生批量 ManiSkill RLT 使用 `maniskill` 依赖组和对应工作流生成的作业。旧 Actor 模仿先用 `train prepare --config OBSERVE_JOB` 提取特征，训练后通过 `train evaluate-actor` 检查留出回合。[RLT 工作流](../training/rlt.md) · [CLI 在线管理命令](../cli.md)

## 用工作台检查和标注数据

先用 Data 检查动作 horizon、来源和路径，再在 Studio 查看样本的相机、状态、动作及标注。`--strict-paths` 可在本机数据已经就位时检查磁盘路径。Studio 的 `--format-spec` 接受自行编写的 YAML/JSON 字段映射。配置编辑器另存到 `outputs/config_studio/<kind>/`，保存的配方可以用路径传回相应 CLI。离线 Actor-Critic 的准备步骤直接读取已审核的区间标注。[数据合同](../data/configuration.md) · [轨迹与配置工作台](../data/studio.md)

```bash
enactive data inspect "$ARX_DATA" --check-paths
enactive data validate "$ARX_DATA" --strict-paths
enactive data studio "$ARX_DATA"
```

`data warmup-trajectory-stats` 用 Data 预计算分片轨迹统计，`data window16-distribution` 用 H16 数据分析采样窗口。重建 metadata 时还需从 Model 读取视觉历史合同。动作 BPE 可以从 Data 或动作数组训练，生成的 tokenizer 再供兼容模型与 Runtime 选择。

```bash
enactive metadata rebuild --config upload-all-h16 --model qwen3-vl-video-vit \
  --output-dir outputs/metadata/nav
enactive tokenizer train-bpe --data-config upload-all-h16 --output-dir outputs/tokenizers/nav
```

## 从开环评测到闭环与部署

`NAV_POLICY` 选已发布的导航 checkpoint，`ARM_POLICY` 选与部署机器人匹配的操控 checkpoint。checkpoint 提供结构、训练后的动作 horizon、Prompt 身份和归一化。开环用录制数据计算误差，闭环用环境实际执行并计分。`--metadata-config` 可显式选 Data YAML。

```bash
enactive eval data "$NAV_POLICY" --batch --gpus 1 --samples 32 \
  --metadata-config scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
  --output outputs/eval/nav-open
enactive eval data "$ARM_POLICY" --metadata-config "$ARX_DATA" --samples 8 \
  --output outputs/eval/arx-open
enactive online habitat "$NAV_POLICY" --prompt scripts/configs/prompts/cot_10img.py \
  --gpus 0 --target 3 --out outputs/eval/nav-habitat
```

单独起服务时，可以直接用 checkpoint 和 CLI 参数。需要保存部署设置时，由使用者提供 `--inference-runtime` 文件。下面是文件的完整示例。推理计算精度和编译模式由它选择，模型参数存储精度从 checkpoint 恢复。物理关节开环也支持该选项。[推理运行时](index.md) · [开环指标与参数](../training/evaluation.md)

```yaml
inference:
  compute_precision: bf16
  compile_mode: none
```

以下命令分两类使用。导航服务可选择高层分段规划。ARX 示例是另一项部署，在服务机启动操控策略后，在机器人端通过对应机型的本地配置只读观测。`POLICY_URL` 指向服务器的 `/act` 端点。

```bash
enactive online server "$NAV_POLICY" --inference-runtime "$INFERENCE_YAML" \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml
```

```bash
enactive online server "$ARM_POLICY" --port 9998
# 在 ARX 客户端终端，用按现场 ROS 接线填写的 arx__*.yaml 副本。
enactive online client --backend arx --env-config "$ARX_ROBOT_YAML" \
  --server-url "$POLICY_URL" --instruction "$TASK" --episodes 1 --dashboard \
  --disable-motion --action-chunking sync --output outputs/deploy/arx-observe
```

| 其他闭环或部署任务 | 具体选什么 |
|---|---|
| EVTBench 跟踪 | `online evtbench` 选 checkpoint、任务套件（如 `--suite stt`）、Prompt 和 GPU。可加 `--camera-profile` 复用列表中的相机。 |
| HM3D / OVON 目标导航 | `online hm3d` 选 `--hm3d-config` 任务与 `--hm3d-profile` 相机。`online ovon` 分别用 `--ovon-config`、`--ovon-profile`。两者还需对应场景数据和 native worker。[动态池命令](../closed_loop/hm3d.md) |
| INSIGHT 原生导航评测 | `online insight` 选本机填好数据路径的 `--insight-config`、`--insight-python`、`--prompt` 和 `--out`。[仿真环境](../closed_loop/simulator.md) |
| LIBERO / SpaceSim 操控 | `online client --backend mujoco --env-profile libero --env-config libero_10` 选 suite。SpaceSim 用 `--backend spacesim --env-config scripts/configs/simulators/spacesim__remote.yaml`。两者都连接匹配的操控服务。[操控环境与完整示例](../closed_loop/manipulation_environments.md) |
| Go2 / Cobot / ARX 与人工接管 | `online client --backend go2` 通过客户端参数接入导航服务。Cobot / ARX 通过 `--env-config` 选机器人配置。具备相应能力的后端可用 `--collect-rollout` 和 `--human-intervention` 采集并标记纠偏。[部署](../closed_loop/deployment.md) · [人工接管](../closed_loop/human_intervention.md) |
| DROID 仿真 | `enactive eval droid "$DROID_POLICY"` 启动策略服务与 WebSocket 桥，外部仿真评测器连接，读取该策略的动作合同。[DROID 闭环](../training/droid_sim.md) |
| UE / NavBench 正式评测 | `benchmark run --simulator ue` 选择 NavBench run 和现场 cluster。run 管任务、split 和记录，cluster 管机器、端口与资源。直连调试另用 `online client --backend ue`。[UE 配置与部署](../closed_loop/simulator.md) |

UE 例子中的 run 路径相对于 `benchmarks/UE-Navigation-Benchmark/`，cluster 路径相对于 **Enactive** 或使用绝对路径。先运行 `python scripts/fetch_deps.py navbench`，再配置对应解释器和机器连接，为模板提供 `ENACTIVE_CHECKPOINT_PATH` 与 `NAVBENCH_OUTPUT_ROOT`。`--preflight` 让 NavBench 检查资源。改用 `configs/benchmark/runs/enactive_vln.yaml` 或 `enactive_objectnav.yaml` 可切换评测任务。

```bash
enactive benchmark run --simulator ue --config configs/benchmark/runs/enactive_pointnav.yaml \
  --navbench-cluster "$NAVBENCH_CLUSTER_CONFIG" --dataset-root "$NAVBENCH_DATA" --preflight
```

## 用 DAgger 将闭环纠偏样本用于训练

从导航策略出发，建轮次计划、采集带教师标签的窗口、把纠偏 JSONL 加进基础 Data，再把生成的 Data 当作普通训练输入。`dagger iterate` 输出计划。下面的 Habitat 例子显式选采集数量、Prompt 和数据集。训练时选的 `mix-vlnbpe-dagger` Runtime 与原始采集环境是两个独立的输入。[每轮采集、训练与评估](../closed_loop/dagger.md)

```bash
enactive dagger iterate "$NAV_POLICY" --config scripts/configs/dagger/enactive_dagger_stage.yaml --plan-only
enactive dagger collect "$NAV_POLICY" --simulator habitat --gpus 0 --target 16 \
  --prompt scripts/configs/prompts/cot_10img.py --execute-corrections \
  --output outputs/dagger/demo/collect
enactive dagger build-data-config \
  --base-data-config scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
  --dagger-jsonl outputs/dagger/demo/collect/dagger_samples/all_samples.jsonl \
  --output outputs/dagger/demo/data_with_dagger.yaml
enactive train qwen3-vl-video-vit outputs/dagger/demo/data_with_dagger.yaml \
  --runtime mix-vlnbpe-dagger --accelerate g8 --init "$NAV_POLICY" --output outputs/train/nav-dagger
```

多分片采集可用 `dagger inspect`、`dagger merge` 先得到合并的 `all_samples.jsonl`。`dagger train` 也提供合并、生成 Data 和从训练 checkpoint 续训的一体化入口。UE 采集选择 `dagger collect --simulator ue --navbench-config configs/benchmark/runs/enactive_vln_dagger.yaml` 及 cluster，并传 Prompt、输出等采集参数。EVTBench 采集则使用 `--evtbench-replay-teacher-config`，与相机 `--camera-profile` 独立。

## 其他功能读取哪些文件

| 工作流 | 例子和输入 |
|---|---|
| 安装与训练前自检 | `enactive doctor smoke` 用仓库自带的 `smoke-tiny` 组合在 CPU 上验证加载与动作预测。`enactive doctor --train-default`、`enactive gpu --model default --profile safe` 检查训练环境和 GPU 配置。[安装自检](../model_composition.md) |
| 模型结构发现与导出 | `enactive model components --model-type layerwise` 列出组件，`enactive model compose BASE --output MODEL.yaml` 从 Model 生成新 Model。`model create` 用于创建实现骨架，`ckpt export-init` 用于组装权重。[模型架构](../architecture/models/index.md) |
| checkpoint / metadata 维护 | `enactive ckpt inspect "$NAV_POLICY"`、`enactive ckpt validate "$NAV_POLICY"`、`enactive metadata verify "$NAV_POLICY"` 读取 checkpoint 目录。`ckpt consolidate` 合并分片，迁移与修复命令使用目标工件和显式参数。[CLI 参考](../cli.md) |
| 公开权重和数值对照 | `enactive model golden-path list` 枚举可复现流程。`openpi convert/convert-fast` 和 `psi0 convert` 接收源权重及转换参数，`train-lockstep` 使用相应参考侧和 Enactive 侧资产。[公开模型与验证](../golden_path.md) |
| 性能分析 | `profile train` 用 `--init`、`--model`、`--data`、`--runtime` 重建训练组合。`profile speed` 用 `--checkpoint`、已 collate 的 `--batch` 和 `--output` 测推理，可附推理 Runtime。 |
| 工具与回放 | `enactive tool list --category model_interpretability` 查解释工具。`tool run` 将 `--` 之后的参数交给具体工具，`online render-videos --output RUN` 从已有闭环产物重绘。[分析与评测工具](../cli.md) |

## 主仓配置、外部模板与运行产物

`scripts/configs/prompts/` 放的是可执行的 `.py` Prompt recipe。区间标注用 JSON，DAgger 样本索引用 JSONL，checkpoint 的 `config.json`、manifest、归一化与 tokenizer sidecar 各有自己的格式。运行时生成的 `resolved_configs/`、DAgger 合并后的 Data 和 Studio 草稿都可以作为输入复用，各次实验的副本独立于上表的源文件数量。

外部 benchmark 仓库有各自版本的任务配置。例如 Habitat 采集的 `--habitat-config scripts/eval/configs/vln_r2r_no_oracle.yaml` 相对于 Habitat benchmark 根目录，HM3D 可以选官方 `objectnav_v2_hm3d_stretch_challenge.yaml`，UE 使用 NavBench 的 `configs/benchmark/runs/` 和 `clusters/`。查看当前 checkout 的第一方清单及已初始化依赖的完整 YAML 清单，可分别运行下列命令。

```bash
git ls-files --cached --others --exclude-standard -- '*.yaml' '*.yml' |
  while IFS= read -r path; do if test -f "$path"; then printf '%s\n' "$path"; fi; done
for repo in benchmarks/* third_party/RLinf; do
  if test -e "$repo/.git"; then git -C "$repo" ls-files --recurse-submodules -- '*.yaml' '*.yml'; fi
done
```
