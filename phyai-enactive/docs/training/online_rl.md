# 在线强化学习

`enactive train --config JOB` 启动 Enactive + RLinf 在线训练。`JOB` 使用绝对路径或相对于 `--repo`（默认项目根目录）的路径，作业内的 `runtime:` 引用则以作业文件所在目录为基准。作业 YAML 的 `algorithm.name` 选择 `grpo`、`ppo` 或 `rlt_ac`，`env.backend` 选择环境。训练入口通过 `enactive/training/rl/backends/base.py` 的接口访问所选后端。

从仓库根目录可运行以下 UE 和 Habitat 配方。

| Backend | 算法 | 配置 | 启动方式 |
| --- | --- | --- | --- |
| UE | GRPO | `ue_validation_grpo_2ue_8slot.yaml` | `enactive train --config scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml` |
| UE | PPO | `ue_validation_ppo_2ue_8slot.yaml` | `enactive train --config scripts/configs/rl/ue_validation_ppo_2ue_8slot.yaml` |
| Habitat farm | PPO | `habitat_stable_ppo_8habitat_1slot.yaml` | `enactive train --config scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml` |
| Habitat farm | GRPO | `habitat_validation_grpo_8habitat_1slot.yaml` | `enactive train --config scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml` |

UE backend 对接 Windows worker/gateway/supervisor；Habitat backend 的推荐入口是
Habitat farm。farm 可以跑在本机 `127.0.0.1`，也可以跑在远端机器；训练侧始终通过`enactive/runtime/simulator/remote/habitat/` 的 HTTP service 协议访问真实 Habitat simulator。
UE 和 Habitat 使用同一套 Enactive 导航 RL rollout/replay/actor 逻辑。在线 RLT 选 `algorithm.name: rlt_ac`：ARX、Cobot 和 MuJoCo/LIBERO 通过各自的 episode 后端接入，匹配的 ManiSkill 作业用原生批量环境。它们不是导航后端的别名。作业须显式选择后端，核对动作合同、所需标定与执行能力；Stage 1 和离线 Actor-Critic 不需要这些服务。[RLT 阶段与后端对照](rlt.md#rlt-config-ownership)

在线 RLT episode 作业通过 `model.config` 选择完整 Stage 2 Model（如 `pi05-rlt-actor-critic` 或 `pi05-rlt-actor-critic-eager`）。该 Model 的 `model.rlt_head` 定义 Actor 的动作标准差、归一化输出激活，以及 Actor/Critic 隐藏层和 Critic 输入投影；可选 `training.component_init_dir` 从离线拟合产出的 v2 组件热启动 Actor 与完整 Critic（与 `training.actor_init_dir` 互斥，ManiSkill 原生批量配方不支持该选项）。作业还须在 `env.<backend>.action_encoding` 显式提供现场使用的物理动作转换。若冻结 checkpoint 已声明物理坐标，后端会核对两者是否一致。旧作业中的 `algorithm.action_std`、`algorithm.output_activation`、`algorithm.critic_input_projection` 和 `algorithm.action_encoding` 均需迁移。[在线 episode 动作配置](rlt.md#episode-action-config)

Habitat 的 `enactive train evaluate JOB` 默认启动 `policy_server_eval.sh`。Policy server 和 Habitat benchmark client 运行闭环 canary，输出 `result.json`、`metrics_summary.json`、`vis/` 和 `enactive_server_snapshots/`。需要检查 RLinf 内部的 reward/rollout 时，使用 `--engine rlinf` 运行其 rollout-only 评测。

## 准备 Linux 环境

从 PhyAI 仓库进入 Enactive 目录执行：

```bash
cd phyai-enactive
python scripts/fetch_deps.py rlinf
uv run python -m cli train setup
```

`enactive train setup` 同步 `pyproject.toml` 的 `rl` 依赖组。RLinf 来自`dependencies.toml` 固定的 `third_party/RLinf` 源码。后续命令使用同一 uv 环境并显式启用 `rl` 组。

```bash
uv run --group rl python -m cli train doctor
```

在运行原生环境的机器上，按所选 backend 的准备步骤初始化对应的 benchmark 子仓库。

训练前设置本机相关变量：

```bash
export ENACTIVE_RL_MODEL_PATH=/path/to/layerwise-action-flow-checkpoint
export ENACTIVE_UE_LINUX_HOST=<linux-lan-ip>
export ENACTIVE_UE_WINDOWS_HOST=<windows-lan-ip>
export ENACTIVE_HABITAT_ROOT=benchmarks/Habitat-Navigation-Benchmark
export ENACTIVE_HABITAT_CONFIG=scripts/eval/configs/vln_r2r_no_oracle.yaml
# 可选。默认都是 127.0.0.1，用于本机 Habitat farm；远端 farm 时再覆盖。
export ENACTIVE_HABITAT_SUPERVISOR_HOST=<habitat-farm-host>
export ENACTIVE_HABITAT_WORKER0_HOST=<habitat-worker-host-0>
export ENACTIVE_HABITAT_WORKER1_HOST=<habitat-worker-host-1>

# 可选。默认由 launcher 启动本轮 isolated Ray，并设为 <run_output_dir>/ray_runtime，
# Ray 进程临时目录默认是 <run_output_dir>/ray_runtime/process_tmp。
# 只有需要指定本地高速盘/隔离目录时才设置。
export ENACTIVE_RAY_TMPDIR=/path/to/enactive-ray-runtime
```

说明：

| 变量 | 用途 |
| --- | --- |
| `ENACTIVE_RL_MODEL_PATH` | Enactive checkpoint 目录；默认 metadata 使用 `${ENACTIVE_RL_MODEL_PATH}/vla_metadata.json` |
| `ENACTIVE_UE_LINUX_HOST` | Windows/UE 可访问的 Linux 地址，供 Enactive gateway 使用 |
| `ENACTIVE_UE_WINDOWS_HOST` | Linux 可访问的 Windows 地址，供 worker/supervisor URL 使用 |
| `ENACTIVE_HABITAT_ROOT` | Habitat benchmark root，供 `env.backend=habitat` 使用 |
| `ENACTIVE_HABITAT_CONFIG` | Habitat task config，供 `env.backend=habitat` 使用 |
| `ENACTIVE_HABITAT_SUPERVISOR_HOST` | Habitat farm supervisor host；未设置时配置默认 `127.0.0.1` |
| `ENACTIVE_HABITAT_WORKER*_HOST` | Habitat worker service host；未设置时配置默认 `127.0.0.1` |
| `ENACTIVE_RAY_TMPDIR` | 覆盖 Ray runtime 临时目录；未设置时默认 `<run_output_dir>/ray_runtime`，不要依赖全局 `RAY_TMPDIR` 覆盖 Enactive RL |
| `ENACTIVE_RAY_PROCESS_TMPDIR` | 覆盖 Ray head/session/spill 临时目录；未设置时默认 `<run_output_dir>/ray_runtime/process_tmp` |
| `ENACTIVE_RAY_LOCAL_TMP_ROOT` | 只指定本机 Ray process tmp 根目录，实际目录会自动加 `enactive-ray-<hash>`；适合临时切到高速盘 |
| `ENACTIVE_RAY_INCLUDE_DASHBOARD` | 默认 `1`，用于 Ray State API / RLinf 失败清理；需要禁用时显式设 `0` |
| `ENACTIVE_RL_PRESTART_RAY` | 默认 `0`，由 Enactive RL entrypoint 启动本轮 isolated Ray；只有需要显式 prestart/attach Ray 时设为 `1` |

Ray 的 metrics、dashboard、dashboard agent gRPC/HTTP 和 runtime-env agent 端口默认均为 `0`，由操作系统在绑定时分配，允许同一节点并行运行独立任务。需要固定端口时分别设置 `ENACTIVE_RAY_METRICS_EXPORT_PORT`、`ENACTIVE_RAY_DASHBOARD_PORT`、`ENACTIVE_RAY_DASHBOARD_AGENT_GRPC_PORT`、`ENACTIVE_RAY_DASHBOARD_AGENT_LISTEN_PORT`、`ENACTIVE_RAY_RUNTIME_ENV_AGENT_PORT`；显式值同时用于默认启动和 prestart 路径。

YAML 中的 `${VAR}` 和 `${VAR:-default}` 由 Enactive RL config loader 在读取时展开。缺少值和默认值的变量会保留原字符串，可用 `enactive train plan JOB` 检查。

## Backend 准备

### UE

UE backend 需要先在 Windows 侧启动 supervisor：

```powershell
python .\benchmarks\UE-Navigation-Benchmark\scripts\rl\serve_supervisor.py --host 0.0.0.0 --port 5799
```

训练流程会通过 `env.ue.worker_supervisor` 调用 supervisor，按 YAML 中的 `workers` 列表启动/关闭 worker service 和 UE persistent worker。正常训练不需要手动运行 `run_ue_test.ps1`。

端口关系：

| 字段 | 说明 |
| --- | --- |
| `env.ue.worker_supervisor.url` | Linux 调用 Windows supervisor，例如 `http://<windows-lan-ip>:5799` |
| `workers[].url` | Linux 调用某个 Windows worker service，例如 `http://<windows-lan-ip>:5851` |
| `workers[].ue_worker_url` | UE 进程访问本机 worker service，通常是 `http://127.0.0.1:<service_port>` |
| `env.ue.gateway_url` | Windows/UE 访问 Linux Enactive gateway，例如 `http://<linux-lan-ip>:{port}` |

### Habitat

Habitat 推荐使用 farm/service 形态。farm 可以在本机运行，也可以在远端运行；本机 farm 等价于 worker URL 指向 `127.0.0.1`。这样 Habitat-sim、OpenGL/EGL和 Python 版本约束被隔离在 worker 进程里，RLinf actor/rollout/env worker只通过 HTTP 协议交互。
worker service 为每个已启动的槽位分配独立子进程。同一槽位的请求依次执行，不同槽位可以同时完成观测、动作和重置。关闭或重新配置一个槽位时，其他槽位的 Habitat 渲染上下文仍有效。

配置形态：

```yaml
env:
  backend: habitat
  habitat:
    mode: remote
    worker_supervisor:
      url: http://<supervisor-host>:5899
      start_services: true
workers:
- env_id: habitat_0
  url: http://<worker-host-0>:5901
  slots_per_worker: 1
- env_id: habitat_1
  url: http://<worker-host-1>:5902
  slots_per_worker: 1
```

worker service 需要实现 `enactive/runtime/simulator/remote/habitat/worker_client.py`定义的最小 HTTP contract：

| Endpoint | 方向 | 作用 |
| --- | --- | --- |
| `GET /v1/health` | Enactive -> worker | 返回 `ok`，可选 `running` |
| `POST /v1/start` / `POST /v1/stop` | Enactive -> worker | 启停当前 worker 内的 Habitat runtime |
| `POST /v1/episodes` | Enactive -> worker | 可选枚举 episodes；返回 `episodes` list |
| `POST /v1/reset` | Enactive -> worker | 重置 `slot_index` 上的 `episode`，可通过 `client` 覆盖该槽位本次使用的配置。指定的回合与场景必须匹配当前数据集 |
| `POST /v1/observation` | Enactive -> worker | 读取当前 observation，payload 形状与 Habitat online client 相同 |
| `POST /v1/actions` | Enactive -> worker | 执行 policy server 风格 `{actions: [...]}` result |
| `POST /v1/done` | Enactive -> worker | 返回当前 slot 是否结束 |
| `POST /v1/metrics` | Enactive -> worker | 返回 Habitat metrics dict |
| `POST /v1/close` | Enactive -> worker | 释放 slot/client 资源 |
| `POST /v1/debug_status` | Enactive -> worker | 可选接收 actor/env runtime 状态 |

如果使用 supervisor，supervisor 暴露 `POST /v1/start_services` 和`POST /v1/stop_services`。payload 由 `HabitatBackend.worker_supervisor_payload`生成，包含 worker URL、port、slot 数和 Habitat client 配置。

Enactive 自带一个阻塞式 Habitat farm supervisor/worker 服务，适合 Linux 机器直接托管真实 Habitat env。先在 farm 主机启动 supervisor；本机 smoke 时 farm 主机就是训练机：

```bash
uv run --group rl python -m cli train habitat-farm-supervisor \
  --host 0.0.0.0 \
  --port 5899 \
  --project-root <repo> \
  --log-dir outputs/rl/habitat_farm/logs
```

训练侧运行 `enactive train readiness JOB` 或 `enactive train --config JOB` 时，supervisor 根据 `workers[].service_port` 启动 `habitat-farm-worker`。每个 worker 持有自己的 `HabitatSimulatorClient` slot，观测、动作与指标复用 `enactive.runtime.simulator.habitat` 的坐标和离散动作协议。

## 配置语义

`enactive train validate JOB`、`enactive train plan JOB` 和 `enactive train --config JOB` 共用 RL YAML 校验。重复键和未知字段会报错，YAML merge 可用于共享默认值。`plan` 生成的 Hydra YAML 由 RLinf 消费，源配置使用 `scripts/configs/rl/` 中的结构。ManiSkill `native_batched` 使用原生 RLinf 配方，并校验 Enactive 所拥有的字段。

### 模型

```yaml
model:
  model_path: ${ENACTIVE_RL_MODEL_PATH}
  trainable_scope: expert
rollout:
  noise_method: flow_sde
```

RL 先验证 `model.model_path` 指定的 checkpoint。从模型配置读取 action horizon 和 padded action width，从 manifest 读取 Enactive family、`valid_action_dim` 和轨迹表示。当前 PPO/GRPO 接受支持 rollout 和 replay 的 layerwise `action_flow`，由此派生 `flow_matching` adapter。省略源 YAML 中重复的宽度、horizon、表示和 adapter 字段。RLinf 生成的 Hydra 配置使用`model.model_type=policy_model` 表示 RL 框架模型协议，并在边界字段 `enactive_model_type` 中携带已解析的 Enactive family 身份。

Prompt 和统计量默认从所选 checkpoint 解析。`model.prompt_path` 和 `model.metadata_path` 用于显式更换 recipe 或兼容的 legacy 统计量。Habitat 使用 `normalization.json` 中 `navigation_normalization_v1` 的 VLN 选择规则，使用 4D `step_delta` 和 `q99`。UE PointNav 使用兼容的 legacy 统计量。`model.encoder_seq_length` 是 Enactive token 预算，旧 `max_prompt_length` 已退休。`trainable_scope=expert` 训练 action generator 和 RL 相关模块，`trainable_scope=all` 也允许训练 VLM。

对 legacy 统计量，`model.action_norm_mode` 可以显式选择 `q99` 或 `min_max`。省略时读取 metadata 的 `navigation_action_norm_mode`，旧 metadata 缺省为 `q99`。`min_max` 在物理转换前将归一化动作裁剪到 `[-1, 1]`，`q99` 按分位数线性外推。

用普通基座新建 VLM LoRA 时，设置 `model.is_lora: true` 和 `model.trainable_scope: all`。Enactive 先完整加载基座权重，再按作业的 LoRA 配置挂载 adapter。已有 LoRA 的 checkpoint 按自身记录的结构和权重重载，包括训练过的 adapter 参数。

`rollout.num_inference_steps` 可显式覆盖 checkpoint 的 solver 步数。Actor 和 rollout worker 使用同一份解析的 policy config，`--engine rlinf` 独立评测也读取该配置并使用配置中的步数和 action 宽度。评测走确定性生成，训练采样和 log-prob replay 使用所选随机 solver。固定 `noise_level` 用于 `flow_sde` 或 `flow_ode_noise`。`flow_sde` 可用 `noise_anneal: true` 与 `noise_params: [start, end, steps]` 按全局步数退火。`flow_noise` 使用 `noise_std_range: [min_std, max_std]`，替代旧 `noise_logvar_range`。

RL policy 输入默认对齐 online policy server / Habitat canary 合同：使用`HistoryBuffer` 维护图像、pose delta 和历史动作；当 prompt 使用`full_cot_hist_act` 时，RL 会从 checkpoint 的 `action_tokenizer_config.json`加载 action tokenizer，并按 checkpoint-local `hist_key_action_horizon`、`hist_token_horizon`、`canonical_action.target_path_length_m` 构造`past_actions` token。历史时间点数、采样和历史相机从 checkpoint 的 `visual_memory.history` 统一恢复，不能用当前相机数量或 prompt 常量覆盖 `history.num_frames`。`history_buffer_len` 是 online history buffer的低层窗口，当前 Habitat canary 口径是 8，不拥有模型时间点数。默认不做实验覆盖；有明确对照需求时使用：

```yaml
model:
  visual_memory_history_override:
    sampling: {mode: arc_eqfar, k: 2.5, recent_m: 3.0}
```

该字段与 server 的 `ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE` 使用同一解析器。省略字段保持 checkpoint 值，提供 `sampling` 时替换完整策略。RL 在生成配置和加载时校验前视相机与采样方式。可修改 `num_frames`、`views`、`interval_seconds`、`sampling`，不创建新模型参数；没有 baseline history 时必须完整提供帧数、视角和策略。有效配置及覆盖来源进入状态与运行产物，训练使用的源 checkpoint 不被改写。RL runner 导出的新 `policy_checkpoint` 会把 effective `visual_memory.history` 同时写入模型 `config.json` 和 `checkpoint_manifest.json`；`resumable_checkpoint.json` 保留历史合同与覆盖诊断。之后手动重新导出时会优先恢复该 provenance，避免回退到源模型的旧采样策略。

旧 `max_history_frames`、`online_history_sampling`、`history_scheduler_mode`、`history_scheduler_arc_k`、`history_scheduler_recent_m` 已退休，配置后会提示迁移到 `model.visual_memory_history_override`；旧 checkpoint
runtime sampler/count 仍由共享 resolver 集中迁移。RL 不另建历史采样或 Token 路径。

### 环境 Backend

```yaml
env:
  backend: ue
  max_steps_per_rollout_epoch: 512
  max_episode_steps: 512
  ue:
    dataset_id: navbench_navigation
    split: val_seen
    chunk_execute_horizon: 16
    gateway_url: "http://${ENACTIVE_UE_LINUX_HOST}:{port}"
```

UE RL 与 benchmark 共用 NavBench canonical dataset API。Backend 派生 `pointnav`，`dataset_id` 和 `split` 必须对应`data/datasets/eval/navbench/dataset.json` 中的声明；validation 配置使用仓库已有的`val_seen`，正式训练直接选择同一目录中的 `train`。每个 split 是一个自包含的`<task>/<split>.json.gz`，不再读取 NavBench 仓库内的 manifest/shard 或环境变量数据根。
RL 启动时只解析一次 split，并在 run output 写入 `runtime_assignment.json`；后续
reset、GT reward 和 outcome enrichment 都使用 assignment 内的同一 reference。不要再直接传旧 `train_set/<task_id>/task.json` 目录；那会形成第二套任务解析和
worker 协议。

`env.backend` 选择 RL backend。当前可用 backend 是 `ue` 和 `habitat`，实现分别位于 `enactive/training/rl/backends/ue.py`、`enactive/training/rl/backends/habitat.py`；公共训练入口只依赖 `enactive/training/rl/backends/base.py` 定义的接口，run orchestration在 `enactive/training/rl/run.py`。以后接其他在线 RL 环境时新增 RL backend 并注册到`enactive/training/rl/backends/registry.py`，不要在 trainer、launcher 或 CLI 里写`if env_type == ...` 分支。

`enactive/training/rl/backends` 不是 simulator 协议层。Habitat/UE/Go2 的闭环 payload、坐标转换、离散动作转换仍属于 `enactive/runtime/simulator/`。Habitat 在线 RL backend通过 farm worker 复用 `enactive.runtime.simulator.habitat`，不复制坐标/action 协议。

RL 目录分层：

| 路径 | 职责 |
| --- | --- |
| `enactive/training/rl/backends/` | `env.backend` registry、配置校验、RLinf env config 构建、plan/readiness |
| `enactive/training/rl/env_workers/` | RLinf env worker 类；通过 backend config 接入真实环境 |
| `enactive/training/rl/common/` | backend-neutral reward、metrics、audit、scheduling、status endpoint helper |
| `enactive/runtime/simulator/remote/` | UE、Habitat farm 等远端 worker/gateway/task/outcome 私有协议 |
| `enactive/training/rl/rlinf/` | Enactive 对固定 `third_party/RLinf` 的 runner/actor/worker adapter |
| `enactive/training/rl/policies/`、`enactive/training/rl/` | Enactive 模型接入 RLinf policy 与 RL-only stochastic rollout |

`max_steps_per_rollout_epoch` 是一个 rollout 窗口允许的 low-level step 上限；`max_episode_steps` 是单条 assignment/episode 的 truncation 上限。`max_steps_per_rollout_epoch` 必须能被模型 action horizon 整除。UE backend 还要求它们和 `env.ue.chunk_execute_horizon` 对齐；Habitat backend 允许 `max_episode_steps=500` 这类闭环 evaluator 口径。

`chunk_execute_horizon` 表示环境每次最多执行 action chunk 中多少个 low-level action。碰撞、成功或超时会提前终止，Enactive 会用 valid mask 标记最后一个 chunk 的实际有效步数。

这里的 RL env worker 不经过 `enactive.runtime.inference.server` 的 HTTP host，而是作为训练侧消费者直接复用模型 registry、simulator adapter 和 action contract，因此该 YAML 字段可以为训练实验单独设成 16。benchmark / 普通闭环 inference / realworld deploy 的统一 policy server 保留完整模型输出，并默认使用 checkpoint action Horizon 的一半作为执行窗口；online client 只有显式传 `--action-execute-horizon` 才覆盖该值。`--action-chunking auto|sync|rtc` 属于 HTTP Online Client/Eval，不会隐式改变这个进程内 RL env worker；若未来为 RL rollout 增加 overlap，必须在 RL contract 中单独实现和验证状态链。RL env worker 内部调用 `trajectory_to_actions()` 也是 client/env execution，不代表 policy server 会离散化。

Habitat farm backend 示例见`scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml`、`scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml` 和`scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml`。farm 模式下容量从 `workers[].slots_per_worker` 求和，本地模式按 env rank 各提供一个 slot。每个 RLinf
env rank 分到不重叠的 slot。worker 的 observation 仍走`enactive/runtime/simulator/habitat.py` 的坐标/action adapter，不把 Habitat 坐标转换复制进 RL。
Habitat 的 `chunk_execute_horizon` 同时决定 RL 执行前缀和 STOP gating 使用的前缀。在线 canary 使用 policy server 从 checkpoint 派生的执行前缀。验证配置可显式写 `eval_split: val_unseen`、`success_distance: 1.0`、`max_act_calls: 500`。如果多个 env process 跑在同一台训练机上，`cluster.component_placement.env` 使用
RLinf 的 `resource_ranks:process_ranks` 写法，例如 `node_group: node` 配`placement: 0:0-1` 表示在 node 0 上启动两个 env process；不要写成 `0-1`，那表示需要 node rank 0 和 1 两台节点。

Habitat backend 的 `validate/plan` 不要求当前 shell 已安装 Habitat；真正
import `habitat` / `habitat_sim` 发生在 Habitat farm worker 创建 simulator
client 时。若 YAML 显式提供 `env.habitat.tasks`，RL env 会按这些 episode
spec reset；未提供时由 Habitat client 从 `config_path` 枚举 episodes。训练配置可以用 `env.habitat.episode_pool_size` 控制 worker 枚举的候选 episode数量，再用 `task_limit`、`task_offset`、`shuffle_tasks` 和 `task_seed` 在 Enactive
RL backend 内切训练题池。将旧 `num_episodes` 迁移到控制枚举的 `episode_pool_size` 或控制选择数量的 `task_limit`。正式结论必须继续使用固定 paired validation /
heldout episode ids，不能只看训练题池指标。如果要验证真正的 heldout 泛化，把验证 episode 从训练题池里显式排除：

```yaml
env:
  habitat:
    episode_pool_size: 512
    task_limit: 256
    shuffle_tasks: true
    task_seed: 20260709
    exclude_episode_ids_path: outputs/rl/habitat/paired_validation/manifests/heldout128_128ids.txt
```

`exclude_episode_ids` / `exclude_episode_ids_path` 会在 shuffle 和 `task_limit`之前生效，所以 `task_limit` 表示“排除验证集后取多少训练 episode”。manifest可以一行一个 id，也可以用逗号分隔。
Habitat-sim 的 EGL/OpenGL context 不适合在一个 Python 进程内堆多个可渲染
simulator，因此推荐通过多个 worker process 扩展。Habitat GRPO 要求切给每个 actor 的 env chunk 都是完整 group；当前模板用 8 个 worker 并行采一个`group_size=8` 的完整 group。

### GRPO

UE 当前推荐：

```yaml
algorithm:
  name: grpo
  group_size: 8
env:
  auto_reset: false
data:
  rollout_batch_size: 4
```

Habitat farm 要求 `auto_reset=true`，但仍保持同一 GRPO group 内的`task_id/reset_state_id/scene_key/group_key` 一致：

```yaml
algorithm:
  name: grpo
  group_size: 8
env:
  auto_reset: true
data:
  rollout_batch_size: 1
```

GRPO 的 `group_size=8` 表示同一个 task/reset state 采 8 条轨迹并计算组内相对优势。`data.rollout_batch_size` 表示每个 update 的 group 数。`rollout_epoch` 由这两个数的乘积除以 Habitat 总 slot 数或 UE 每个 env rank 的 slot 数得到，要求整除。移除源 GRPO YAML 的 `rollout_epoch`。GRPO 固定使用组内优势归一化和未折扣的组分数，算法注册项派生 `adv_type` 与 `loss_type`。

### PPO

当前推荐：

```yaml
algorithm:
  name: ppo
  group_size: 1
  policy_advantage_filter: none
  advantage_clip: 2.0
  kl_penalty_type: low_var_kl
env:
  auto_reset: true
data:
  rollout_batch_size: 16
```

PPO 没有 GRPO 的组内相对优势约束，`group_size=1`。`auto_reset=true` 时，slot 完成后可以在本 update 预算内继续 refill 新 assignment；预算发满后等待本轮已发 assignment 完成，再进入 actor update。
PPO 使用 GAE 和 actor–critic loss。可设置正整数 `algorithm.rollout_epoch` 覆盖默认公式，并分别设置 `gamma`、`gae_lambda`、优势归一化和 reward、log-prob、entropy 粒度。Value head 的输出粒度来自 reward 粒度。默认不要打开 `policy_advantage_filter: positive` 作为正式训练口径；它会丢掉负
advantage 的“别这样走”信号，容易优化训练固定集但伤 heldout。保守 PPO配置还支持 `policy_skip_max_abs_kl`、`policy_skip_max_clip_fraction` 和`policy_skip_max_ratio_abs`，当某个 microbatch 的策略漂移过大时跳过策略梯度，保留 critic/value 与 KL anchor 的稳定更新。

### GPU 分配策略（GPU Placement） {#gpu-placement}

当前验证模板使用：

```yaml
cluster:
  component_placement:
    actor: 0-3
    rollout: 4-7
    env:
      node_group: node
      placement: 0-0
```

这表示 actor/update 使用 GPU 0-3，rollout/model inference 使用 GPU 4-7，env 组件放在 node placement。Windows UE 渲染不占用 Linux GPU。

调整 worker 数、slot 数或 actor GPU 数时需要满足 validator 约束：

- logical env slot 总数必须能被 env world size 整除。
- UE 每个 env rank 的 worker slots 必须能被 actor world size 整除。
- Habitat 的 rollout world size 必须等于 env world size。
- GRPO 下 `data.rollout_batch_size` 必须能被 actor world size 整除，避免 actor rank 拆开完整 GRPO group。
- 派生 GRPO 或 PPO 的默认 rollout epoch 时，`algorithm.group_size * data.rollout_batch_size` 必须能被相应 backend 的 slot 除数整除。

## 新增在线 RL Backend {#add-online-rl-backend}

新增 backend 时先判断它属于哪一类：

| 类型 | 应该复用/新增的位置 | 例子 |
| --- | --- | --- |
| SimulatorClient 驱动的环境 | 复用 `enactive/training/rl/env_workers/simulator.py`，新增很薄的 `enactive/training/rl/env_workers/<name>.py` | Habitat 本地调试或远端 farm |
| RLT episode 环境 | 复用 `EnactiveRLTEnvWorker`；backend 的 `build_environment()` 提供 reset、执行回执、结果标签和快照状态 | ARX、Cobot、MuJoCo/LIBERO |
| 远端 worker/service | 新增 `enactive/runtime/simulator/remote/<name>/` 协议包，封装 readiness、worker start/stop、gateway 或 farm client 协议 | UE、Habitat farm |

推荐流程：

1. 如果还没有 simulator 协议，先在 `enactive/runtime/simulator/<name>.py` 实现 `SimulatorAdapter` / `SimulatorClient`，把 observation 解析、坐标转换、trajectory-to-action 和 metrics 读写放在这里。
2. 在 `enactive/training/rl/backends/<name>.py` 新增 `RLEnvBackend` 实现，负责 `validate_config()`、`build_rlinf_envs()`、`env_worker_class()`、`plan_metadata()`、`describe_plan()` 和 readiness/stop 行为。
3. 通过 `SimulatorClient` 执行环境的 backend 复用 `SimulatorRLEnv`：本地实现 `_build_client()`，按槽位连接远端环境时实现 `_build_client_for_slot()`；如果可以从环境枚举 episode，再实现 `_default_reset_state_table()`。本地与远端共享 rollout、reset、奖励和槽位记账。
4. 远端 worker 型 backend 把 supervisor、worker URL、service lifecycle、timeout、健康检查和协议 helper 收在远端 worker 协议包里；例如 UE 使用 `enactive/runtime/simulator/remote/ue/`，Habitat farm 使用 `enactive/runtime/simulator/remote/habitat/`。

   UE 的 supervisor/start payload 由该目录的 `worker_client.py` 统一构造，预检和 rollout 环境共用。调用方负责选择物理 worker 集合、gateway 路由和生命周期；协议层不复制这些调度决策。
5. 在 `enactive/training/rl/backends/registry.py` 注册 backend，让 YAML 通过 `env.backend: <name>` 选择它。
6. 新增 `scripts/configs/rl/<name>_*.yaml`，backend 专属字段放在 `env.<name>:` 下；通用字段继续放在 `algorithm`、`model`、`rollout`、`env.max_*`、`training` 和 `data`。
7. 同步 `docs/training/online_rl.md`、`docs/cli.md`、`cli/README.md`。如果新增了 simulator 协议，也同步 `docs/closed_loop/` 或 `docs/development/add_simulator.md`。
8. 将 `JOB` 设为新增配置的 YAML 路径，运行以下检查。

```bash
uv run ruff check enactive/training/rl enactive/runtime/simulator/<name>.py cli/commands/rl.py scripts/configs/rl docs
uv run --only-group docs python docs/serve.py build --strict
uv run --group rl python -m cli train validate "$JOB"
uv run --group rl python -m cli train plan "$JOB"
```

边界要求：

- `enactive/runtime/simulator/` 不 import RLinf，不理解 GRPO/PPO、actor world size、rollout batch size。
- `enactive/training/rl/backends/` 不复制 simulator payload、坐标系或离散动作转换；这些能力从 `enactive/runtime/simulator/` 复用。
- `enactive/training/rl/common/` 保持 backend-neutral，不放 UE/Habitat 专属字段；远端 worker 专属协议放 `enactive/runtime/simulator/remote/<name>/`。
- `enactive/training/rl/run.py`、`enactive/training/rl/launcher.py`、`cli/commands/rl.py` 不写 backend 专属分支；backend 差异走 `RLEnvBackend` contract。
- `tools/` 只能单向引用 `enactive`，不能成为在线 RL 主路径依赖。

## 启动训练

先打印解析后的计划：

```bash
uv run --group rl python -m cli train plan \
  scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
```

计划中重点检查：

- `ray_tmpdir` 是否默认落在 `<run_output_dir>/ray_runtime`，或是否已按显式环境变量覆盖。
- `model_path`、`dataset_id/task_type/split`、worker/supervisor URL 是否正确，并确认 `data/datasets/eval/navbench` 指向预期数据。
- `workers` 数量、`slots_per_worker`、`rollout_batch_size` 和 `group_size` 是否符合预期。
- `reward.type` 默认应使用 `navigation_progress` 做训练；`navigation_outcome` 只适合作为终局成功 smoke 或诊断配置。

Reward 口径：

| 类型 | 训练信号 | 适用场景 |
| --- | --- | --- |
| `navigation_progress` | UE 使用 GT/reference path 的每动作进度；Habitat 使用每个 rollout chunk 前后的 `distance_to_goal`/reference-path progress，并可加 final-distance、off-path、terminal 项 | PPO/GRPO 默认训练 reward |
| `navigation_outcome` | episode 结束时把 success/outcome 分数放到最后一个有效 action | 终局成功 smoke、诊断稀疏 reward |

启动 GRPO：

```bash
bash scripts/entrypoints/train/rl/run_grpo_2ue_8slot.sh
```

启动 PPO：

```bash
bash scripts/entrypoints/train/rl/run_ppo_2ue_8slot.sh
```

UE wrapper 脚本会：

1. 设置本地 Ray 隔离环境。
2. 打印 resolved plan。
3. 调用 readiness check，通过 Windows supervisor 启动 worker service/UE。
4. 启动 RLinf 训练。
5. 训练结束或 Ctrl+C 后尝试关闭本轮 worker service/UE。

Habitat farm PPO 8 并行：

```bash
uv run --group rl python -m cli train plan \
  scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml
uv run --group rl python -m cli train readiness \
  scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml --service-only
uv run --group rl python -m cli train --config \
  scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml
```

Habitat validation 默认走 closed-loop canary 合同。`--checkpoint` 覆盖 `validation.canary.checkpoint` 或 `model.model_path`。所选 checkpoint 提供默认 prompt，可用 `--prompt`、`validation.canary.prompt` 或 `model.prompt_path` 覆盖。`--target` 的默认值依次来自 `validation.canary.target`、ID 数量和 `env.habitat.task_limit`。未指定这三项时运行完整 split。

```bash
uv run --group rl python -m cli train plan-evaluate \
  scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml \
  --ids 1,2,3 --target 3 --gpu 0 --port 9998

uv run --group rl python -m cli train evaluate \
  scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml \
  --ids 1,2,3 --target 3 --gpu 0 --port 9998 \
  --habitat-python <enactive-habitat-python>
```

如果需要跑 RLinf 内部 rollout/eval 调试，显式写：

```bash
uv run --group rl python -m cli train evaluate \
  scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml \
  --engine rlinf
```

Habitat farm GRPO 8 并行：

```bash
uv run --group rl python -m cli train --config \
  scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml
```

常用覆盖变量：

| 变量 | 说明 |
| --- | --- |
| `ENACTIVE_RL_CONFIG` | 使用非默认 YAML |
| `ENACTIVE_RL_PYTHON` | 调试时指定 Python executable；默认通过 `uv run --group rl python` 启动 |
| `ENACTIVE_RAY_TMPDIR` | 覆盖 Ray runtime 临时目录；默认无需设置 |
| `ENACTIVE_RAY_PROCESS_TMPDIR` | 覆盖 Ray head/session/spill 临时目录；默认无需设置 |
| `ENACTIVE_RAY_LOCAL_TMP_ROOT` | 指定本机 Ray process tmp 根目录；默认无需设置 |
| `ENACTIVE_RAY_INCLUDE_DASHBOARD` | 默认打开 Ray State API；一般无需设置 |
| `ENACTIVE_RL_PRESTART_RAY` | 默认 `0`；设为 `1` 时 launcher 会预启动 Ray 并使用 `RAY_ADDRESS=auto` |
| `ENACTIVE_RL_LOG_DIR` | 指定 shell stdout 日志目录，默认 `<repo>/logs/rl` |
| `ENACTIVE_RL_SKIP_READINESS=1` | 跳过独立 readiness check |
| `ENACTIVE_RL_NO_STOP_SERVICES=1` | UE backend 下训练结束只停 UE，不停 worker service |

## 输出位置

训练输出由 YAML 中 `training.output_dir` 和 `training.experiment_name` 决定。launcher 会再按日期和 run stamp 生成 run-scoped 目录：

```text
<training.output_dir>/<YYYYMMDD>/<config_name>_<HHMMSS>/
```

常见输出：

| 路径 | 内容 |
| --- | --- |
| `<run_output_dir>/metrics.log` | RLinf/Enactive 训练指标 |
| `<run_output_dir>/ue_outcomes/` | UE outcome、reward 审计、assignment metadata |
| `<run_output_dir>/habitat_outcomes/` | Habitat outcome、reward 审计、assignment metadata |
| `<run_output_dir>/video/train/` | `env.video_cfg.save_video=true` 时的训练视频 |
| `<run_output_dir>/video/eval/vis/<scene>/<episode>.mp4` | `env.eval_video_cfg.save_video=true` 时的 Habitat evaluator-style 证据视频 |
| `<run_output_dir>/processor_lengths/` | `training.log_processor_lengths=true` 时的 prompt/processor 长度统计 |
| `<run_output_dir>/run_manifests/` | launcher manifest、cleanup 结果、实际命令 |
| `<run_output_dir>/ray_runtime/` | 本轮 Ray runtime/socket 文件；除非设置 `ENACTIVE_RAY_TMPDIR` 覆盖 |
| `<run_output_dir>/ray_runtime/process_tmp/` | 本轮 Ray head/session/spill 临时文件；除非设置 `ENACTIVE_RAY_PROCESS_TMPDIR` 或 `ENACTIVE_RAY_LOCAL_TMP_ROOT` 覆盖。路径过长时，launcher 会自动给 Ray 传一个 `/tmp/xnr-*` 短 symlink，真实文件仍写到该目录 |
| `<training.output_dir>/generated/train/<config>_<stamp>/policy_<backend>.yaml` | 生成给 RLinf 的 Hydra 配置；如 `policy_ue.yaml` / `policy_habitat.yaml` |
| `<training.output_dir>/validation_canary/<config>_<stamp>/` | `enactive train evaluate JOB` 的 Habitat closed-loop canary 输出，含 `result.json` / `metrics_summary.json` / `vis/` / `enactive_server_snapshots/` |
| `logs/rl/*.log` | shell 启动脚本保存的 stdout/stderr |

验证配置默认 `training.save_interval: -1`，用于 smoke/validation，不保存大 checkpoint。需要保留 checkpoint 时设置正数保存间隔。

PPO/GRPO 每次保存时，`global_step_<N>/actor/policy_inputs.json` 携带 Actor 启动时选定的 prompt 源码及其依赖、归一化统计和 LoRA 定义。`actor/resumable_checkpoint.json` 记录该文件的 SHA-256。Runner 将可用于推理的策略导出到同级 `policy_checkpoint/`。移动整个 `actor/` 和原基座后，可用新路径手动重导出。

```bash
enactive train export /new/run/actor /new/run/policy_checkpoint --base-model /new/base
```

两种导出都使用已记录的输入，`rl_export.json` 中的 `policy_inputs_source` 为 `recorded_actor`。只有旧 raw actor 权重时，导出会采用所给基座的输入并标记 `unverified_base`。评测前请用原作业记录核对 prompt、统计量和归一化模式。

## 最小验收

一次端到端训练至少确认：

- `enactive train doctor`、`enactive train plan JOB` 和启动脚本均能运行。
- UE：Windows supervisor 可达，训练开始后 worker service 和 UE 能自动启动。
- Habitat：训练环境可 import `habitat` / `habitat_sim`，并能 reset 配置中的 episodes。
- Linux stdout 中 rollout、advantage、actor update 阶段按 epoch 推进。
- GRPO 无 `reward_group_mismatch`，每个 group 的 task/reset/scene metadata 一致。
- PPO 每个 update 的 sample budget 与 `data.rollout_batch_size` 对齐，invalid/padding 样本被 mask。
- actor loss、grad norm、entropy/KL/value 相关指标是 finite。
- `metrics.log`、`ue_outcomes`、video、manifest 都落在同一个 run-scoped 目录下。
- Habitat validation 结论只读 canary 输出的 `metrics_summary.json` / `result.json`；
  RLinf rollout-only evaluate 的 `eval/success` 只能说明 RL 环境内部链路可运行。
- 训练正常结束或 Ctrl+C 后，UE backend 的本轮 UE/worker service 被 cleanup 流程关闭。
