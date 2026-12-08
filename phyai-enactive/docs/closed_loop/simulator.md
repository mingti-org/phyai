# 仿真接入

本文记录 `enactive/runtime/simulator/` 的稳定接口。它是独立模块，不属于 DAgger；DAgger、闭环 sim eval（Habitat、UE/NavBench、MuJoCo 等）、在线推理都只是它的消费者。

## 设计边界

`enactive/runtime/simulator/` 负责把不同仿真器或在线环境适配成统一 observation / action response：

| 模块 | 负责 | 不负责 |
|---|---|---|
| `enactive/runtime/simulator/` | payload 解析、reset 判断、把统一执行计划转换为后端 response | 模型推理、DAgger teacher、训练数据采样 |
| `enactive/runtime/inference/server.py` + `service.py` | 选择 policy handler，并以统一 HTTP 路由提供服务 | 仿真器私有线协议和执行原语 |
| `enactive/runtime/inference/navigation/handler.py` | 导航 policy handler：加载模型并生成完整 action chunk + 执行前缀 | HTTP host、仿真器选择和原生执行 |
| `enactive/data/dagger/` | 消费标准 observation / rollout metrics | 定义 simulator 接入方式 |

新后端应放在 `enactive/runtime/simulator/`。

EVTBench、AGX Cobot 和 ARX 的原生 worker 共用仅依赖标准库的 `enactive/core/common/framed_pickle.py` 编解码器处理受信任的本地管道通信。编解码器只负责帧边界与完整读写；进程生命周期、超时配置、诊断以及安全错误映射仍由各 simulator 自行负责。AGX Cobot 和 ARX 还共用 `enactive/core/common/ros.py` 完成 ROS 环境初始化与原始相机解码，同时各自拥有消息类型和运动行为。

## 核心接口

`enactive/runtime/simulator/base.py` 定义 observation、reset、action plan 和 adapter 四个核心接口：

```python
@dataclass
class SimulatorObservation:
    rgb: np.ndarray
    state_xyzyaw: np.ndarray
    instruction: str
    step_id: int | None = None
    episode_id: str = ""
    scene_id: str = ""
    depth: np.ndarray | None = None
    debug_output_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    rgb_views: dict[str, np.ndarray] = field(default_factory=dict)
    proprio_state: np.ndarray | None = None
```

```python
@dataclass
class ResetDecision:
    should_reset: bool
    reason: str = ""
```

```python
@dataclass
class SimulatorActionPlan:
    wants_stop: bool
    discrete_actions: list[int] = field(default_factory=list)
    action_chunk: np.ndarray | None = None
    trajectory_representation: str = "step_delta"
    execute_horizon: int | None = None
    replan_required: bool = False
    action_transport: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
```

```python
class SimulatorAdapter(Protocol):
    name: str
    action_transport: str  # 进程内 adapter 的默认 transport
    supported_action_transports: tuple[str, ...]
    discretizes: bool
    positive_yaw_action: int | None
    supports_oracle_goal: bool

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation: ...
    def detect_reset(...) -> ResetDecision: ...
    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]: ...
    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]: ...
```

`SimulatorActionPlan.wants_stop` 是唯一 STOP 权威，`replan_required` 是唯一纯控制重规划权威。`extra` 只能携带元数据，不能覆盖`stop/actions/replan_required/continuous_action/chunk_execute_horizon` 等执行字段；空的`discrete_actions` 也绝不隐式表示 STOP。adapter 只把这份结构化计划翻译成后端线协议。自由文本 `raw_text`/CoT 只用于诊断、结构化 high-policy 字段解析和实验产物，不能派生或覆盖 STOP；需要由文本模型发出 STOP 时，必须先进入显式的结构化 `wants_stop` 决策。

### 统一动作计划 {#action-plan}

benchmark、闭环 inference 和 realworld deploy 共用同一个 policy server 动作语义：

1. checkpoint 一次预测完整 `action_horizon=H` chunk，不在核心层截断。
2. server 默认执行 checkpoint action Horizon 的前一半：h10/h16/h50 分别执行 5/8/25；client 可用 `--action-execute-horizon` 显式覆盖。EVTBench 的 h16 默认取 h8 作为空间 lookahead，并把一个 native tick 可达的安全前缀重定时为单条速度命令。
3. `ENACTIVE_DAGGER_SINGLE_STEP_STUDENT=1` 只把 navigation student 本轮执行前缀临时改为 1；完整 H-step 预测和训练标签形状不变。
4. navigation 后端服从训练时的 canonical relative action：累计 yaw 会旋转后续 `dx/dy`。server 不把模型 chunk 改写成 simulator-native 动作；Habitat client 本地离散化，Go2/UE client 本地生成 waypoint/follower 输入。manipulation 则按 checkpoint 声明的 physical joint action 合同执行。

上述完整 Horizon / 默认半 Horizon 是普通 model student 路径的默认合同。显式 STOP 不执行 chunk；
DAgger single-step student 把 student 前缀改成 1；非 oracle teacher correction 可以用完整
teacher chunk 替换 student chunk；oracle 则由声明 `supports_oracle_goal=True` 的后端原语执行。

RTC 复用同一完整 chunk 合同，不引入第二套 server/client。`--action-chunking auto|sync|rtc` 只决定是否重叠执行：第一次预测按普通路径执行；之后 backend 先把上一 chunk 的未执行 `d` 行提交成唯一的 committed subchunk，
client loop 再用同一数组并行执行并作为 `rtc_action_prefix` 发给 server。模型输出返回后，client 跳过该前缀，只执行本周期剩余的 `s-d` 行。AGX 的 position limit、initial envelope 和 max-step delta 都在 commit 阶段完成，因此模型不会看到未经安全处理的 raw prefix。

`--rtc-strategy auto|trained-prefix|training-free` 决定模型如何利用 overlap prefix。`trained-prefix` 使用
checkpoint-local `rtc_training_max_delay_steps` 训练过的 action prefix conditioning；实际 overlap 上限为`d_max=min(D, s-1, H-s)`，其中 `D` 来自 checkpoint、`s` 来自执行窗口、`H` 是完整 action Horizon。每次策略请求还会按 `ceil(policy_latency_ms * model_hz / 1000)` 计算测量延迟，并将本轮 overlap 裁到 `d=min(d_measured, d_max)`；零延迟不会提交空 subchunk。`training-free`不要求 checkpoint 学过 prefix；handler 仍把同一 committed prefix 编码到模型 action space，action-flow generator 再把它当
endpoint guidance target。两种策略共享同一 client/backend/handler prefix 协议，不传 raw `previous_action_chunk`，也不从 client 传 `rtc_action_mask`。

<a id="rtc-diagnostic-artifacts"></a>

每个回合的 `client_result.json` 在 `steps` 中保存完整 `continuous_action`、`action_chunking`、`rtc_strategy`、`rtc_prefix_length`、实际送入模型的 `rtc_action_prefix`，以及 `rtc_inference_ms`、`rtc_model_hz`、`rtc_measured_delay_steps` 和 `rtc_scheduled_delay_steps`。该 prefix 已经过 backend commit，记录值、并行执行值和模型条件值是同一数组，可直接用于离线复核 chunk overlap，不需要从 raw prediction 重新推导。每步 `action_execution_status` 为 `not_started`、`completed`、`failed` 或 `not_requested`，描述本轮 apply调用状态；`completed` 不证明原始预测的全部行均已发布，只观测模式下也可能正常返回。

AGX Cobot worker 在同步执行、RTC 首段和 temporal subchunk 中记录执行前、边界和最终 joint feedback；
client 将经过维度与时间戳校验的样本保存为 episode-level `rtc_feedback_trace`。episode-level
`action_dimensions` 由 backend 的 `deployment_diagnostics()` 提供，每项包含 `index`、`name`、`unit`、`group` 和 `feedback_timestamp_key`。Cobot 的关节单位为 `rad`、夹爪单位为 `m`，时间戳映射显式指定左右臂；这些诊断字段不进入 policy observation，也不改变动作协议。

Dashboard 的 `rtc_action_chunks` 视图复用 `--dashboard`，展示相邻有效请求的完整预测和记录的 committed
prefix；离线工具通过 `enactive tool run eval/plot_rtc_diagnostics.py -- --input <client-result-or-run>`导出同类预测图及反馈位置/速度图，使用方法见[在线部署](deployment.md#rtc-diagnostics)。预测图横轴为相对模型步，反馈图横轴为相对反馈时间；速度由位置差分估算并保留正负号。原始预测、请求窗口和 worker 最终发布命令不能等同，因此图表不提供真实 tracking error。缺失或非递增时间戳会切断反馈曲线与差分；无运动、失败和旧产物可能缺反馈。旧产物缺少维度 metadata 时使用通用标签；反馈位置按采样序号展示，省略无法计算的速度，不根据 14 维宽度猜测左右臂时间戳。

RTC 资格不由任务名决定，而是 client 选择、backend temporal commit、handler prefix 编码、model hook 和 checkpoint
metadata 的 capability 交集。handler status 同时暴露 `action_chunking_modes` 与 `rtc_strategies`。navigation handler已能按 checkpoint normalization 编码 action-flow prefix；但当前 Habitat/Go2/UE/EVTBench 的 h16 是空间 lookahead，尚未提供等频 temporal commit，因此这些 backend 的 `--action-chunking auto` 仍回退同步。未来 navigation backend 只有在能返回“实际执行的 canonical committed prefix”后才应声明该 capability。

| 能力轴 | 唯一 Owner / 信号 | 缺失时行为 |
|---|---|---|
| checkpoint 学过 prefix | checkpoint-local `rtc_training_max_delay_steps > 0`，只用于 `trained-prefix` | `auto` 可改选 `training-free`；显式 `trained-prefix` 报错 |
| 当前 handler 可编码 prefix | status `action_chunking_modes` 包含 `rtc`，且 `rtc_strategies` 暴露可用策略 | `auto -> sync`，显式 `rtc` 报错 |
| 当前模型可做 training-free guidance | model hook `supports_policy_action_prefix_guidance`，对外能力名 `supports_action_prefix_guidance` | `auto` 可改选 `trained-prefix`；显式 `training-free` 报错 |
| backend 可提交时间子段 | `temporal_action_chunks=True`，并实现 committed subchunk 合同 | `auto -> sync`，显式 `rtc` 报错 |
| 用户选择 | Client/Eval `--action-chunking auto|sync|rtc` 与 `--rtc-strategy auto|trained-prefix|training-free` | `sync` 始终关闭；`auto` 从 capability 交集中选策略 |

`online_policy_contract` 只选择 handler，simulator/backend 名只选择 client owner；二者都不是上表的能力信号。
CI 对 mode、strategy 与能力轴运行完整组合矩阵，并对身份字段做不变性和 AST 禁读检查。

## Server ↔ Simulator Client 线协议

`enactive/runtime/inference/server.py` 是唯一公开 server 入口，`enactive/runtime/inference/service.py` 是唯一 HTTP host。默认 canonical transport 是 HTTP（默认端口
9998，`ENACTIVE_SIM_PORT` 或 `enactive online server --port`）。simulator 一侧（Habitat client、UE C++
adapter、或任何新 sim 的 driver）按步请求动作；外部协议先在 client 边界转换成 canonical HTTP
observation，server 主体不写 backend 或 benchmark 名称分支。

共享 HTTP host 不在事件循环线程直接执行同步 handler callback；status、reset 和其他同步业务调用统一进入
worker thread，业务锁等待不能阻塞 `/health`。manipulation `/act` 还监测 client disconnect，并通过请求取消令牌与 generation 校验使断连、reset 或 episode end 之前启动的推理失效。底层 Python/CUDA 线程即使不能立即终止，其迟到结果也不能提交动作响应或写入幂等 cache。

LIBERO 官方 runner 的字段映射和 OpenPI msgpack/websocket 兼容位于 `enactive/runtime/client/openpi.py`；该 bridge只用于官方 runner/parity，不加载模型，只转发到统一 `/act`。本机评测由注册的`ManipulationSimulatorClient` 走同一 `enactive.runtime.client.deploy.run_episodes` 主循环，并只调用注册 profile 的
episode/reset/step/primitive/scene 合同。`env_profile=libero` 的 `libero_profile.py` 拥有 task/session
metadata 和隔离进程生命周期，worker 只拥有旧版 LIBERO SDK 的 native reset/render/step，不发
HTTP/websocket 请求，也不加载 policy。LIBERO profile 的首次 reset 复用已用于读取 episode catalogue 的新 worker；每次后续 episode reset 都先关闭旧 worker，再用原 seed、suite/variant、task/trial、init-state 和稳定步配置创建新 worker。这样同一固定初态不受前一 episode 的 SDK 随机 fixture placement 影响；仅恢复 flat
simulator state 不会恢复 SDK 写入 model body pose 的全部 fixture 状态。调用方可保持同一个 client，训练环境已有的外层 fresh-client 恢复逻辑仍保留。worker 重建后 catalogue 若改变则拒绝 reset。这会增加每 episode 的 SDK 初始化成本，不改变动作或 episode 步数预算。LIBERO worker 的一次性配置只写入仓库`outputs/tmp/enactive-libero-config-*`，正常关闭时自动清理；不得在仓库根目录创建 `enactive-libero-config-*`、`tmp*` 或 pytest 临时目录。
SDK 固定在独立的 `benchmarks/LIBERO` submodule；native 路径不依赖官方 OpenPI checkout，也不把 benchmark 代码复制到`enactive/runtime/inference/`。checkpoint-local q01/q99 由`enactive/core/checkpoint/policy_normalization.py` 应用，Pi0.5 tensor 由`enactive/modeling/models/layerwise/action_flow/runtime.py` 构造。inference 层不存在 benchmark/transport registry、模型专属 input
adapter 或第二个 server。

启用 Harness VLA 时，manipulation handler 可以返回`control_event.type=manipulation_primitive`。事件只包含固定 primitive 名和结构化参数；`ManipulationSimulatorClient` 将其转给拥有物理语义的 LIBERO worker 执行，下一次请求回传`last_primitive_result`。其中 `sequence` 是 episode 内单调递增的执行结果编号，即使 primitive 无需推进环境步也必须递增；累计环境步数单独放在 `action_steps`。`vla_act` 仍走 checkpoint-selected model hook和原有 action chunk transport。完整职责、运行命令和官方 RPent 对照协议见[Codex Harness](../architecture/harness_vla.md)。

LIBERO worker 在内部保留原始 RGB-D 标定帧，canonical observation 对官方 Pi0 180 度`rgb_views.base` 和 `rgb_views.left_wrist` 分别发布配对的 `depth_views` 与`camera_to_world_views`。传 `--env-perception-resolution 1024` 时还会发布配对的`agentview_high` / `wrist_high` RGB-D 与 transform。worker 同步镜像 depth 并把像素镜像矩阵预乘进每个 transform，因此 High Policy、
Low Policy、dashboard、视频和 `back_project` 共享同一左右方向；方向不同的 calibration RGB 不进入线协议。
client 的 `--env-max-steps` 可显式覆盖 LIBERO suite episode 预算；标准 suite 不传时采用原预算，`--env-variant pro` 不传时采用 RPent 的 10000-step budget。PRO 变体从 BDDL 的 `:language` 读取实际
perturbation 指令，并保持基础 suite task 顺序与 seed 对 init-state 的映射。
worker 创建环境时把 robosuite 原生 horizon 设为“可执行 action 预算 + reset 稳定步”，因为稳定步不计入
canonical `step_id`。每次原生 step 前后还会锁存底层 `done/_terminated`；即使 LIBERO task wrapper 用成功谓词覆盖了 horizon `done`，也不会在底层 episode 已终止后再次调用 `env.step()`。

LIBERO profile 还声明 `native_action_receipts` 能力，供共享 RLT environment worker 使用。每个 action chunk 的 native `step` 响应携带 `execution`：`kind=native_action_input_v1`、`episode_id`、`action_semantics=native_action_input`、实际完成 `env.step()` 的 `actions` 前缀、`action_steps_before`、`action_steps_after`、`done` 和 `success`。共享 client 原样保存这份回执，RLT collector 校验步数、episode 和结束状态后才将前缀写入 replay。LIBERO 的七维动作是 EEF delta/gripper 控制输入，八维状态是 EEF pose 与两指位置；既有 `joint_action_v1` transport 名称不把它们变成关节角或测得的物理位移。控制器内部的缩放、裁剪属于环境动力学。动作请求、回执和 measured proprio 分开保存，成功奖励来自原生任务谓词。配置、恢复和训练流程见 [RLT](../training/rlt.md#stage-2-native-libero-episodes)。

交互 dashboard 仍由共享 client loop 托管。MuJoCo client 通过 instruction provider 把网页输入投影到
canonical observation，并用 instruction revision 建立新的 High Policy episode 边界；同时从已有`EpisodeSpec` 暴露 LIBERO task 选择和 trial reset。worker 不读取 dashboard、HTTP 或模型状态，BDDL
success predicate 也不会被用户 instruction 覆盖。worker 在发布 episode catalog 前加载并验证每个 task 的
init states，只暴露实际存在的 trial。PyTorch 的 `weights_only` 加载会为官方 NumPy 初态文件临时允许所需的数组类型。空或损坏的 init-state task 不进入场景下拉框。场景切换 RPC 失败时
MuJoCo client 会重建隔离 worker 并恢复原 task，共享 dashboard loop 将错误留在控制状态中展示，不会让
18080 client 随环境异常退出。

EVTBench 同样使用 canonical server。`EVTBenchSimulatorClient` 在 Enactive 主进程中管理 episode、HTTP请求和 artifacts，仓库 `.venv` 中的 worker 调用官方 TrackVLA checkout 的 `TrackEnv.reset/step`。环境准备见 [EVTBench 安装与诊断](evtbench.md)。DAgger train采集还从官方 simulator 只读提取主人上一 native tick 的真实位移、controller 的计划 tick 位移，以及相对主人预测下一位置的当前侧精确 `2m` 径向候选及同圆周绕障 NavMesh 候选。canonical h16 teacher label、单 tick 时空安全筛选和候选选择由 Enactive DAgger collector 完成；官方 oracle action 的 `dist_thresh=0.5m`不作为 DAgger 的跟随目标或安全下界。worker 只提供官方仿真状态，不加载模型，也不修改 benchmark
action。TrackVLA 固定在`benchmarks/EVTBench` submodule。
EVTBench worker 绑定一个场景与人物资产组合：HELLO 只枚举 CPU episode metadata，首次 reset 才加载环境。只有 scene、主人物与按顺序排列的其他人物、目标 semantic ID 全部相同的 episode 才复用环境；任一变化都必须先关闭旧 worker 并确认退出，再创建新 worker。每次 reset 校验 `dataset_index`、scene、official episode id、
instruction 和人物资产身份，并在发布观测前验证实际加载的 URDF、目标 semantic ID 与 detector 目标一致。非调度 worker 重建时传递 Python/NumPy RNG state，避免重建把采集随机流重置到初始 seed；调度运行继续使用各 episode 的 seed。普通评测不加载 replay teacher，也不依赖 benchmark 的 glx 分支。批量入口 `enactive online evtbench` 通过共享 episode scheduler 管理 lease、结果确认和有限重试。`--workers-per-gpu` 控制环境并发，`--policy-servers-per-gpu` 控制模型副本；多个环境 session 可共享同一服务。`dataset_index` 是选择和恢复的稳定身份，官方 `episode_id` 保留为 benchmark 元数据。
worker 在复用场景前完成 native episode 和 policy session 收尾；切换不兼容资产时关闭旧进程并重新创建。只有 ledger 当前 lease 的结果能提交，完成的 episode 在恢复时不会再次执行。运行失败按任务最多尝试四次；已完成且有正式结果的导航失败按原生指标记分。CPU OOM 停止继续创建 worker，显式恢复保留已提交结果。每次尝试写入 `attempts/<task-digest>/<lease>/`，进程与 replica 产物在 `topology/`。

调度的 EVTBench worker 启动原生子进程时，将其身份写入当前 generation 的 `native_process.json`。恢复清理时，即使该进程禁止读取 `/proc/<pid>/environ`，调度器也可以通过登记的父进程和子进程身份确认归属。
worker RPC 诊断记录 command、dataset index、native step、PID 和退出状态。

HM3D 与 OVON 同样通过 simulator registry、隔离 native worker 和共享 policy transport 接入。其 `scheduled_episode_evaluation` capability 选择既有调度循环，原生 result/episode 身份由各自的
backend contract 校验。两者 DAgger 的 `native_step_student` 是一个原生动作预算，仍消费完整空间规划前缀；训练 H16 label 与本次执行的 teacher 原生动作分开存储。具体环境与相机见 [HM3D](hm3d.md)。

INSIGHT 使用 `enactive online insight` 和独立 Isaac interpreter，由 benchmark worker 创建 mesh/neural场景、执行动作并保存原生指标，共享 scheduler 负责阶段依赖、lease 和进程生命周期。当前仅支持
ordinary evaluation，要求 `high=off`、`low=model`，不声明 DAgger 或通用 SimulatorClient backend。在 `insight__current4view.yaml` 的本机副本中填写 `episodes_path` 和 `scene_root`。runner 固定使用`insight-bench-v1@1.0.0`，并把该标识写入展开配置。已有配置或产物中的 `benchmark` 若存在，必须匹配该标识。

导航 prompt 的当前图像布局声明 `CURRENT_VIEW_NAMES=("front", "left", "right", "rear")` 时，simulator adapter 必须在`SimulatorObservation.rgb_views` 中提供同名完整映射；共享推理层不再从 raw payload 猜测字段，也不在缺少侧视图时退回单张 front。NavBench 直接发布四路 UE 相机，Habitat client 从同一 agent pose 渲染前/左/右/后四路 RGB，EVTBench worker 从 Spot 的 jaw/left/right/back sensors 发布四路 RGB。历史帧仍是
agent 前视单视角序列，`rgb_views` 只表示当前时刻的四视角。Model 的 `visual_memory.history.views`选择历史相机，当前导航消费者只支持 `[front]`；请求侧后相机历史会明确拒绝。`history.num_frames`拥有时间点数，当前四路槽位数量不能覆盖它。操控消费者可为选中的 base/wrist 相机提供同步历史；相机是否存在由实际输入映射校验，未选中的相机仍只输入当前图像。进入模型与 DAgger 落盘前，四张当前图统一缩放到 checkpoint 的 `understander_image_size`，保证
native current-view processor 与 VideoViT 当前帧使用相同空间 token 网格。

### POST `/act`（动作决策）

请求是一个 JSON envelope。当前 client 必须在 observation 中声明 chunk capability，并在下一次请求回报上一批实际执行的 simulator-native action：

```json
{
  "observation": {
    "assignment_id": "run-identity",
    "env_id": "worker-identity",
    "episode_id": "episode-identity",
    "request_id": "stable-request-identity",
    "request_sequence": 0,
    "reset": true,
    "client_capabilities": {
      "action_transports": ["chunk"],
      "execution_semantics": ["canonical_relative_v1"],
      "control_protocols": ["high_policy_replan_ack_v1"]
    },
    "executed_actions": [2, 1],
    "...": "字段由各 simulator adapter 定义"
  },
  "debug_output_path": "/abs/path" // 可选；server 把 snapshot/episode artifact 写到这里
}
```

`executed_actions` 是上一次 `/act` 后真实成功执行的 primitive；Habitat 用它恢复 DAgger inverse-tail、高层证据和执行日志。首次请求可省略。replan ACK 重试必须复用原 observation，不能重复执行或清空这批反馈。

`request_sequence` 是 policy session 内每次**逻辑请求**的严格递增序号，和环境物理`step_id` 分属两个时钟。首个 reset 请求固定为 `0`；透明 replan ACK 即使复用同一帧、同一 `step_id`，也使用下一个 `request_sequence`。HTTP transport 重试则必须复用完全相同的`request_id`、`request_sequence` 和请求体，server 才能安全重放幂等结果。Habitat 需要这两个独立时钟；NavBench 当前每个环境 observation 只发一次 policy 请求，因此两者数值相同，但仍分别发送。

导航与操控使用同一请求摘要规则：JSON 对象字段顺序和空白不影响重试身份；字段值、数组顺序、
NumPy 数组的 dtype、shape 或数据变化仍是不同请求。非有限 JSON 数值被拒绝。

`/act` 只拥有决策，不拥有 episode 生命周期。无论响应是 motion、结构化 STOP 还是 runtime
failure，它都不会关闭 policy session，也不会触发 episode 视频编码。环境执行响应后，只有环境侧确定的 terminal event 才能结束 episode。

启用 `high_policy_scheduler=segment` 时，client 还可以上报以下本地执行事实。它们只描述上一批动作的真实结果，不允许 client 替 Codex 判断语义任务是否完成：

| observation 字段 | 触发语义 |
|---|---|
| `segment_event={terminal, segment_id?, status?, reason?, source?, ...}` | 显式结束当前 segment；若提供 `segment_id`，必须与 server active segment 一致 |
| `execution_event={type: "blocked" | "collision_blocked", ...}` | 把当前 segment 记为 blocked |
| `metrics.collisions` 或 `metrics.collisions.is_collision=true` | 把当前 segment 记为 simulator collision |
| `control_event={type: "high_policy_replan_ack", token}` | ACK 纯控制重规划；必须复用 server token 和同一 observation |

`observation` 内的数组/图像字段支持三种编码，各 simulator client、RL worker 与 server 统一使用 `enactive/core/common/wire_io.py` 的 `parse_numpy_field` / `decode_image` 解析：

| 编码 | 形式 | 适用 |
|---|---|---|
| 普通 JSON 数组 | `[1.0, 2.0, 3.0]` | 小向量（pose、goal） |
| json_numpy dict | `{"__numpy__": "<b64 raw bytes>", "dtype": "uint8", "shape": [H,W,3]}` | numpy 数组直传（Habitat client 用 `json_numpy.dumps` 自动生成） |
| base64 图像字符串 | `"iVBORw0KGgo..."`（PNG/JPEG 编码后 b64） | RGB / depth 图（UE client 用这种，体积小） |

Go2 / UE/NavBench / Habitat 当前响应统一使用 schema-v2 canonical h16 action contract：

```text
{
  "schema_version": 2,
  "control_mode": "continuous",
  "stop": false,
  "action_horizon": 16,
  "valid_action_dim": 4,
  "execution_semantics": "canonical_relative_v1",
  "chunk_execute_horizon": 8,
  "continuous_action": [
    [dx_0,  dy_0,  dz_0,  dyaw_0],
    ... 共 16 行 ...,
    [dx_15, dy_15, dz_15, dyaw_15]
  ]
}
```

- `continuous_action` 必须始终是本轮选中的完整 `[16][4]` 连续 action chunk；普通路径是 student/model chunk，显式非 oracle DAgger correction 可以替换为完整 teacher chunk。server adapter 不调用 Habitat 的轨迹离散化器，也不把它转换成 `0/1/2/3`。
- `schema_version=2` 是稳定 response envelope 的版本保护；capability 协商不会替代该字段。client 必须拒绝缺失或不匹配的 canonical response schema。
- `chunk_execute_horizon=N` 选择本轮执行的前 N 行。`continuous_action` 始终保留完整 chunk。导航 client 可在 `client_capabilities` 中用 `1` 至 `16` 的 JSON 整数覆盖默认值 `8`。DAgger single-step student 执行 `1` 行。请求仍需声明 `client_capabilities` 和执行语义。
- `execution_semantics=canonical_relative_v1` 是固定的连续动作执行语义标识，不是可选执行模式。第 `t` 行的 `dx/dy` 位于第 `t-1` 个 pose 的 body frame，累计 yaw 旋转后续位移；`dyaw` 同时进入后续位移方向和 waypoint yaw 控制。
- server 的 endpoint STOP、debug trajectory、DAgger label/teacher execution 与三个 client follower 共用同一定义，不允许针对 simulator 改写模型 chunk。
- `chunk_execute_horizon=1` 的语义是：client 只从 chunk 第一行重建本轮局部轨迹。Habitat 再把该轨迹限制为最多一个离散 primitive，执行后重新采集 observation；它不是 server 侧 `actions_list[:1]`。
- STOP 响应不得携带 `continuous_action` 或 oracle 字段。DAgger oracle rejoin 优先于随响应携带的 student chunk：Habitat 使用 `oracle_goal_gps`，正式 UE/NavBench 使用 external selector；client 不解析、不执行 companion chunk，planner 失败时明确结束当前 episode，不回退到 student。
- 三个当前 client 的 STOP 线格式统一为 `{"schema_version": 2, "control_mode": "continuous", "stop": true}`，不携带 `actions` 或 `continuous_action`。

三个当前 client 的 server response 已统一。差异只存在于 client 如何把同一 canonical chunk 映射到 Habitat `0/1/2/3`、Go2 控制器或 UE waypoint follower。

可选的逐请求 STOP 距离覆盖字段为 `observation.stop_endpoint_threshold_m`，须为有限数值并裁剪到 0.05–1.0 米范围内；格式错误的值会在修改 episode 状态前被拒绝。

原生执行器支持原地转向的 client 会在 observation 中发布 `motion_yaw_tolerance_deg`。server 在判定 endpoint STOP 时直接使用该声明容差，不区分后端名称。Habitat、HM3D 和 INSIGHT 发布 7.5°；OVON 使用其原生转向增量的一半；UE 使用其 follower profile；EVTBench 使用其数值零容差。未声明该字段时，endpoint STOP 仅按距离判定。

规范导航使用 chunk transport。仿真器原生的离散化属于 client 职责，server 不再保留历史离散响应分支。

在线请求不得省略 `client_capabilities.action_transports` 或 chunk 的 `execution_semantics`。所有动作 transport 的响应必须包含布尔 `stop`；`actions=[0]` 不能替代该字段。Simulator registry 只接受登记的名称，通用 adapter 名为 `canonical`。

capability 或 observation 解析失败时，server 返回 HTTP 422；client 必须把它当作协议错误终止当前 rollout，不能把错误伪装成正常 STOP。

操控 `/act` 在 episode 和 stateless 两种作用域下都要求 `client_capabilities.action_transports` 包含 `chunk`，
`execution_semantics` 包含 `joint_action_v1`。显式 `chunk_execute_horizon=K` 必须是 `1` 到模型 `action_horizon` 的整数。
服务端在占用会话、推进请求序号或调用策略之前返回能力错误（HTTP 422）。

操控 client 在执行或提交 RTC 切片前校验完整 `continuous_action`。矩阵须有限且与声明的
`[action_horizon, valid_action_dim]` 完全一致，列数须等于当前环境的动作维度。同步执行取前 `K` 行，
RTC 执行已提交的连续行段。独立的 STOP 响应无需动作矩阵。

### Episode 与无状态请求作用域

同一个 `/act` 端点与操控推理路径支持两种显式生命周期作用域。普通 client 使用 `request_scope="episode"`（默认）：必须提供 `client_session_id`、`request_id`、`assignment_id`、`env_id`、`episode_id`、整数 `request_sequence` 以及布尔值 `reset`。新 episode 从序号 0 且 `reset=true` 开始；`/episode_end` 要求携带同一组身份以及 `event_id`。缺失身份字段不再自动落入隐式会话。

在独立部署场景下，当后端提供 `episode_id` 但未提供 `assignment_id` 和 `env_id` 时，`EnactiveServerClient` 会自动补充本地 assignment 与 environment 身份，负责请求序号管理，并通过 `/episode_end` 释放该身份；重启已完成的本地 episode 会创建新的 assignment。由 scheduler 提供的身份保持不变。只提供部分身份字段属于非法请求，无状态请求也绝不会附加 episode 字段。server 始终接收并校验完整的规范身份。在操控服务中，当 server 没有活跃会话或请求时，释放一个曾尝试过的身份也会记录结束确认（涵盖在会话创建前被拒绝或投递前丢失的请求）。随后针对该已结束身份的迟到请求会被拒绝；尝试释放其他 client 的活跃会话仍会报错。该确认仅表示会话清理完成，不代表环境任务成功。

OpenPI LIBERO/DROID 桥接声明 `request_scope="stateless"`，并复用共享的 `EnactiveServerClient` HTTP transport。由于官方 runner 不发送 episode reset 协议，每次推理都会生成新的 request ID，而不会根据连接、指令或图像臆造 episode 边界。无状态请求携带 `client_session_id` 和 `request_id`，且不得携带 episode 身份、sequence/reset、历史或 planner 反馈。使用相同 payload 复用 request ID 会重放缓存响应；修改 payload 则报错。普通无状态推理与请求取消均不会重置随机数生成器。

无状态请求要求采用当前观测策略，不能启用 High Policy、视觉历史或有状态模型记忆，且使用不带 RTC 的同步动作。不支持的组合会在模型执行前直接失败。无状态请求不能打断活跃的 episode。server status 会声明所支持的 `request_scopes`；有状态评测必须使用具备完整 episode 协议的 client。

### 纯控制重规划握手

若 blocked/collision、停滞或 TTL 在新 `/act` 一开始已经可知，server 会直接在该请求内完成上一段记账、规划下一段并生成新动作，不需要额外握手。若 low-policy STOP 在本次低层推理后才被发现，或下一段暂时规划失败，server 需要在**不执行动作、不增加环境步**的情况下再进入一次高层，此时返回纯控制响应：

```json
{
  "schema_version": 2,
  "control_mode": "continuous",
  "replan_required": true,
  "stop": false,
  "control_event": {
    "type": "high_policy_replan",
    "token": "opaque-server-token"
  }
}
```

当前 chunk client 的控制响应保留 `schema_version=2` 和 `control_mode=continuous`，但不得携带 `continuous_action`、执行 horizon、oracle goal 或 STOP。client 不应把控制响应传给运动执行器。

声明 `control_protocols=["high_policy_replan_ack_v1"]` 的 Python 通用 client 和 Habitat benchmark client 会复用同一 observation，并追加：

```json
{
  "control_event": {
    "type": "high_policy_replan_ack",
    "token": "opaque-server-token"
  }
}
```

![Segment 生命周期和 replan ACK](../assets/images/codex_agent/codex-agent-segment-timeline.png)

图中 `Awaiting Replan` 是纯控制状态：已完成段不会继续产生机器人动作，只有新段规划成功或全局 STOP 被确认后才离开该状态。

然后立即重试 `/act`。透明重试最多 4 轮；最终正常结果附带 `replan_rounds`。Python client复用原 observation payload。UE C++ client 使用专用 `Replan` 命令，保持同一个物理状态和`step_id`，回传 server token 后重新采集；server 不把该帧追加进 history，也不增加 UE 的`model_max_chunks` / result steps。Python 和 UE 默认都把连续纯控制重规划限制为 4 轮；UE 超限以 `high_policy_replan_limit` 结束，避免 planner 故障形成无限无运动循环。token 用于去重迟到或重复 ACK，不能由 client 自行生成。只有环境尚未推进时的最新响应允许幂等重放；下一次普通物理 observation 或新的 segment handoff 会使旧动作 cache 失效。未知、过期或缺少 token 的
ACK 会分别返回 HTTP 409/422，绝不会降级成普通 `/act`。UE agent 会把待发送 execution/replan
event 保留到收到有效 2xx response；capture 或 HTTP 失败时使用同一 token 重试。Python 通用
client 和 Habitat benchmark client 也只对 ACK POST 做最多 3 次同 payload transport/5xx 重试；普通动作请求不自动重试，避免在响应状态未知时重复执行运动。

Server 端 visual history 默认由 checkpoint-local `visual_memory.history` 决定，使用与训练和 RL 相同的共享 resolver。config 与 sidecar 冲突时拒绝加载；旧 runtime 的 sampler/count 只在该边界集中迁移一次。单次闭环实验使用唯一的 JSON 覆盖入口：

```bash
ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE='{"sampling":{"mode":"replan_sparse","stride":8,"include_start":false}}' \
  enactive online server <checkpoint>
```

省略环境变量就不覆盖。JSON 可以局部更新 `num_frames`、`views`、`interval_seconds` 或 `sampling`；`sampling` 整块替换，其他省略字段保留 checkpoint 值。历史覆盖不创建新模型参数。没有 baseline history 时必须同时给出 `num_frames`、`views`、`sampling`。相机和策略仍需满足实际输入能力。

状态与产物同时记录 `checkpoint_history`、`history_override`、`effective_history`、`source`；覆盖不会改写
checkpoint，也不会让权重学会新的采样分布。paired comparison 应记录相同输入时序及有效配置。

旧 `ENACTIVE_SIM_UNDERSTANDER_SAMPLING_MODE` / `CONFIG`、`ENACTIVE_SIM_HISTORY_SCHEDULER*`已退休，不能与新入口并存；设置后会明确提示迁移。例如旧 `arc_eqfar` 加 `k=2.5`、`recent_m=3.0`对应 `{"sampling":{"mode":"arc_eqfar","k":2.5,"recent_m":3.0}}`。原在线独有的 `visual_diverse`不属于共享训练采样合同，不再提供独立 scheduler 入口。完整字段与跨任务支持范围见[视觉记忆](../architecture/visual_memory.md)。

### Codex agent 高层策略 {#codex-agent-high-policy}

server 参数 `--high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml` 启用
Qwen-RobotNav 风格、但按当前 Enactive checkpoint合同重写的高层 agent。它使用 Codex Responses API 维护带关键帧引用的结构化笔记本，必要时主动回看历史图像，再给低层模型下发一个短的自然语言导航段。

```bash
enactive online server <checkpoint> \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml \
  --port 9998 --cuda 0
```

CLI 读取 checkpoint manifest 的 `runtime.online_policy_contract`，把同一个 YAML 路径交给 navigation 或 manipulation
owner；因此没有并行的 task-specific selector 或参数集。YAML 顶层 `provider` 是常规选择入口；`--high-policy` 只保留为无 YAML 时的默认选择，以及同名确认或 `off` 临时关闭。

适配边界：

- 高层只能选择 checkpoint 训练分布导出的命名 profile，不能指定原始帧索引或任意 sampling JSON。
- 当前模型仍固定使用 10 个前视历史帧；当前时刻只有在 client 提供完整多视角时才补
  `front/left/right/rear`。高层选择的新 profile 在同一次 `/act` 物化低层输入。
- `sparse_replan` 只在 client 本次提供 dense `history_samples` 时可用；否则 server 回退到
  checkpoint 默认 profile。
- 高层局部指令只替换低层 prompt，不会写回 `HistoryBuffer.update()`；history 始终由原始任务
  instruction 持有，避免每次 replan 清空历史。
- Codex Agent 默认使用 `segment` scheduler。当前段执行期间不再调用 Codex；low-policy STOP、
  blocked/collision、连续无进展或动作响应 TTL 才结束该段并触发下一次规划。单个 h16 chunk执行完不算 segment 完成。
- 示例 YAML 默认 `segment_max_action_calls: 20`、`segment_stagnation_action_calls: 3`；可用配置
  variant 显式设回 `scheduler: env_steps` / `act_calls`复现旧固定频率行为。
- `finish_navigation` 只是 STOP proposal：必须同时满足本地置信度、当前视觉证据和已有
  `stop_gate`。API 失败不会触发 STOP，只允许短期复用上一次非停止段。

API key 读取优先级为 `ENACTIVE_SIM_HIGH_POLICY_API_KEY`、`OPENAI_API_KEY`、`~/.codex/auth.json`，且不允许写入 YAML。可用 `codex_agent.response_path` 做无网络确定性回放。设计原理、同一次 `/act` 时序和完整安全边界见[Codex Agent](../architecture/codex_agent_high_policy.md)；导航的其他 provider 与 scheduler 对比见[导航策略](../architecture/high_policy/navigation/index.md)。环境变量速查也保留在仓库内 `enactive/runtime/inference/navigation/high_policy/codex_agent/README.md`。

按 server 配置不同，响应可能附加扩展字段，client **必须忽略不认识的字段**（向前兼容）：

| 字段组 | 出现条件 | 说明 |
|---|---|---|
| `dagger_failure_type` / `dagger_correction_weight` / `dagger_student_actions_discrete` / `dagger_teacher_actions_discrete` / `dagger_final_actions_discrete` / `dagger_correction_applied` | `ENACTIVE_DAGGER_COLLECT=1` | DAgger 采集元数据，仅记录用，client 不需要执行 |
| `dagger_abort_episode` | EVTBench DAgger 执行纠正但既无安全 teacher tick、也不能安全 HOLD | EVTBench client 不执行 student，直接结束当前采集 episode；普通 eval 和其他 benchmark 不产生该字段 |
| `oracle_goal_gps` / `oracle_goal_progress_index` / `oracle_goal_radius` / `oracle_max_steps` / `post_error_student_steps` | DAgger oracle rejoin 触发 | 要求 client 用 sim 本地 planner 走到 waypoint，契约详见 [dagger.md](./dagger.md) 的 Oracle Rejoin 节 |
| `eval_gt_low_policy*` | `ENACTIVE_SIM_LOW_POLICY_MODE=gt` | GT low-policy 评测模式的调试输出 |
| `high_policy_segment_id` / `high_policy_segment_action_call` / `high_policy_plan_id` / `high_policy_segment_runtime` | `high_policy_scheduler=segment` | 当前动作响应属于哪个 segment/第几次物理动作调用；仅用于执行幂等、日志和调试 |
| `replan_required` / `control_event` / `segment_outcome` | segment 已结束但下一段尚未产生 | 纯控制响应；client 不得执行动作，必须按 token ACK 协议重试 |
| `replan_rounds` | 支持透明 replan ACK 的 client 完成重试后 | 本次物理动作结果前经历的纯控制重规划轮数 |

### POST `/episode_end`（canonical client 必须实现）

环境确认 episode 已结束后发送一次 terminal event：

```json
{
  "assignment_id": "run-identity",
  "env_id": "worker-identity",
  "episode_id": "episode-identity",
  "event_id": "stable-terminal-event-identity",
  "termination_kind": "model_stop",
  "termination_reason": "model_stop",
  "steps": 12,
  "success": false,
  "client_trajectory_xyyaw_m": [[0.0, 0.0, 0.0], [1.0, 0.2, 15.0]]
}
```

`event_id` 在 transport 重试中必须稳定。server 按`(assignment_id, env_id, episode_id, event_id)` 幂等终结 session，接收环境最终轨迹和终止事实，并把不可变 episode snapshot 放入有界后台 artifact writer；HTTP 响应不等待 MP4/H.264 编码。`/health` 的 `artifact_pending/artifact_completed/artifact_failed` 用于观察写入状态，server 关闭时会排空队列。编码失败只计入 artifact failure，不得改写 benchmark 原生 success/result。

身份也可完整放在 `observation` 对象内；校验与终结必须读取同一组身份。操控服务不允许以缺失身份、其他 episode 或其他 client 的 terminal event 清空当前 canonical session。

三个 benchmark 的 terminal owner 不同，但使用同一合同：

| benchmark | policy STOP 的环境语义 | 何时发送 `/episode_end` |
|---|---|---|
| Habitat | 执行 Habitat STOP，原生环境随即结束 | 原生指标与视频准备后，收到 ACK 才追加 `result.json` |
| UE/NavBench | UE 执行 STOP 并形成正式 episode end | UE 将正式 `EpisodeEnd` 发送给 gateway 时 |
| EVTBench | 一次 native HOLD，不结束 tracking episode | 仅官方 collision/lost/budget 等环境终止后 |

通用 `online client --backend habitat` 也会先执行原生 STOP，再用 Habitat 的 success 计分并发送 `/episode_end`。

因此 server 侧每个 episode 只在 `/episode_end` 保存一次完整 artifact。Habitat 的 `vis/` 原生视频、
NavBench 下载的 UE artifacts 和 Enactive server debug 视频各自归所属组件管理，不互相替代或重复触发。若 client 在没有 terminal event 的情况下 reset 或 server shutdown，server 只能保存`complete=false` 的 aborted 调试快照，不能伪造正常 benchmark 结果。

### 会话初始化

导航服务不提供 `/reset` 端点或无身份运行时。会话通过 `/act` 搭配 `observation.reset=true` 和 `observation.request_sequence=0` 初始化，并通过 `/episode_end` 结束。`/act` 的所有身份与序号字段均位于 `observation` 内；`/episode_end` 将身份字段与 `event_id` 放在顶层。`task_id` 不能作为 `episode_id` 的别名。

`observation.state_xyzyaw` 为必填字段：必须是由四个有限数值组成的向量 `[x, y, z, yaw_deg]`。缺失、格式错误或包含非有限值的向量无法通过校验，也不接受标量位姿字段作为替代。坐标转换由 simulator client 在发送请求前完成。

导航 handler 需使用不可变配置显式构造。每个会话独立持有其 episode 状态、canonical adapter、collector、planner 和 reference cache。导入模块本身不会解析 checkpoint、加载模型或启动服务。操控服务保留独立的显式 `/reset` 能力，用于空闲会话维护。

### Episode 边界与身份

canonical episode 身份是`(assignment_id, env_id, episode_id)`，三个字段都必填且在 episode 内稳定。首个`request_sequence=0` 请求显式建立边界；adapter 的 `detect_reset()` 只负责初始化该 session 内的
simulator-specific state。server 主流程绝不使用 instruction 文本推断身份。server 端调试产物目录按 `<episode_id>_<instruction前缀>` 命名。

### Client 侧职责清单

- 声明 `client_capabilities`；当前新 client 必须支持 `chunk` transport、`canonical_relative_v1` 执行语义和 `high_policy_replan_ack_v1` 控制握手。
- client 本地完成 SE(2) 重建与原生执行，并在下一请求用 `executed_actions` 回报成功执行的 primitive。
- 每个 episode 提供稳定且唯一的 `(assignment_id, env_id, episode_id)`；首个请求使用
  `reset=true, request_sequence=0`，后续每个逻辑 policy 请求递增 `request_sequence`。
- `step_id` 只记录环境物理进度；透明控制请求不得为了满足顺序检查而伪造环境步。
- 串行请求：执行完上一批动作、拿到新 observation 后再发下一次 `/act`（server 端 episode 状态有锁，但乱序请求语义上无意义）。
- 环境结束后用稳定 `event_id` 调用 `/episode_end`；STOP response 本身不是 terminal event。
- 超时设长（模型推理 + 可选 summary 生成，Habitat client 用 300 s）。
- 想拿到 server 端 snapshot 调试产物时传绝对路径的 `debug_output_path`。
- 参考实现：Habitat `HabitatTrajectoryClient`（Habitat-Navigation-Benchmark `internnav/evaluator/HTTPTrajectoryClient.py`）、UE `FEnactiveEvalSimActionAdapter`（UE-Navigation-Benchmark `ue/Source/NavBenchHost/Private/NavBench/EnactiveEvalSimActionAdapter.cpp`）。

## 当前 Habitat 后端

`enactive/runtime/simulator/habitat.py` 实现 Habitat/VLN-CE HTTP payload adapter：

- 解析 RGB / depth / GPS / compass / camera height。
- 基于 benchmark 的前视 RGB sensor 增加左、右、后三路同位置相机，并把当前四视角作为
  `rgb_views.front/left/right/rear` 发送；普通 Habitat eval 与 Habitat DAgger 共用该客户端路径。名称表示物理方向：Habitat 相机朝向 `-Z`，绕 `+Y` 的正 yaw 向左转，因此左、右、后相机相对前相机的 yaw 分别为 `+90°`、`-90°`、`180°`。benchmark 使用相同约定；请求、prompt和 DAgger 存取均保持这些名称，不额外交换图像。修正相机方向不会自动修复已经保存的历史数据。
- 把 Habitat GPS/compass 转成训练使用的坐标约定：
  `state_xyzyaw = [gps_x, -gps_y, camera_height, compass_deg]`。这里
  Habitat GPS 第二维是 physical-right，Enactive 训练坐标的 `+y/+yaw` 是
  physical-left，所以必须翻 lateral 轴，不能直接把 Habitat GPS 当模型`y` 使用。
- 协商 canonical h16 chunk；Habitat native 离散执行由 client 负责。
- 构造 server 返回给 Habitat client 的 canonical response；SE(2) 重建和 Habitat 离散化由 client 完成。
- `HabitatSimulatorClient` 在每次 episode/scene reset 后默认执行两次
  Habitat `look_down` 初始化动作，再把该帧作为第一张 policy/dashboard FPV；`ENACTIVE_HABITAT_INIT_LOOK_DOWN_STEPS=0` 可关闭，其他非负整数可调整步数。
  client 同时在 observation 中带上 `camera_pitch_deg`，dashboard 用该值把模型 8 点轨迹投影到低头后的 FPV；否则地面点会按水平相机投影到画面外。
  dashboard 上的 `0/15/30` pitch 下拉框会执行 Habitat `look_up/look_down`来调整真实相机 pitch，并用同一个 pitch 投影轨迹。

关键约定：

| 项 | 约定 |
|---|---|
| `state_xyzyaw` | `[gps_x, -gps_y, camera_height, compass_deg]`，模型 `+y/+yaw` 为物理左侧 |
| 前进动作 | Habitat action `1` |
| 左转 / 右转 | Habitat action `2 / 3` |
| 模型 yaw 正方向 | Habitat action `2` 表现为模型 yaw `+15°`；模型 `y<0/-yaw` 必须转成 action `3`（物理右转） |
| 当前动作协议 | `continuous_action[16][4]` + `chunk_execute_horizon`；client 本地 SE(2) 重建并转换为 `0/1/2/3` |
| 迁移兼容 | 无 `client_capabilities` 的旧 client 暂时接收 server-side `actions`，但不得启用 segment replan；新接入不得依赖该路径 |
| debug 输出 | client 传 `debug_output_path` 时，server snapshot 写到 client output 目录 |

## 正式 UE/NavBench runner

正式 evaluation 与 DAgger 使用 NavBench 分布式 runner：UE 回传世界位姿、四视图和执行事件，`CanonicalHTTPAgent` 在 client 边界统一转成训练坐标，再请求 Enactive policy server。普通 evaluation 从 `enactive benchmark run --simulator ue` 进入；DAgger 从 `enactive dagger collect --simulator ue` 进入，但 server 相位机仍是唯一的纠偏编排者。

DAgger reset 请求发送一次 train episode 的实轨 reference 和实轨末点 goal；后续请求不重复发送长路径。canonical client 每步提供：

| 标准 metrics | UE 来源 |
|---|---|
| `reference_path_gps` | train `source_executed_path_xyzyaw_cm_deg` 的 XYZ，经起点坐标变换；仅 reset 过网络，server 每步从 episode cache 补回 |
| `goal_gps` | 同一实轨末点；仅 reset 过网络，server 每步补回 |
| `distance_to_goal` | 当前真实 pose 到该 goal 的平面 XY 距离，米 |
| `collisions.is_collision` | 本次 `execution_event.type == "collision_blocked"` |

运行中的请求不伪造 `success`；正式 success 仍由 episode 结束时的 NavBench evaluation 判定。Enactive server 根据同一 canonical reference 唯一计算 GT path error/progress，NavBench 只校验 server 返回的 oracle reference index 未越界并执行。A* 只用于从偏离位置规划回到实轨 waypoint，不再作为 DAgger GT。

正式 UE 收到 `oracle_rejoin` 后直接转为内部 directive，不要求响应中存在合法 student chunk。默认情况下
NavBench 缓存这个目标并在后续 observation 继续 Python A*，到点或达到步数上限后才再次请求 server；显式传入 `--query-server-during-oracle` 才在 oracle 期间逐帧请求。client 只缓存一个执行目标，不判断
rejoin/hold/escort，也不推进 phase；相位机仍唯一存在于 Enactive server。
Python A* 保持约一个 grid cell 的输出间距，长直线只返回当前 `max_points` 能覆盖的前缀；正式
10cm grid、16 点上限时一次最多约 1.6m，下一 observation 按 UE 实际位置重新规划。高度图参与可通行性判断，但 position-only 动作固定为 `[dx, dy, 0, 0]`，实际 Z 由 UE 地面和角色移动控制器决定。

## UE 直连调试后端（非正式 NavBench runner）

`enactive/runtime/simulator/ue.py` 保留直接 UE 在线联调能力（C++ `FXNavEvalSimActionAdapter`，UE 启动参数 `-Protocol=evalsim`），不承担正式分布式 benchmark/DAgger 生命周期。启动方式：

```bash
enactive online server <checkpoint> --port 9998
enactive online client --backend ue --server-url http://127.0.0.1:9998/act
```

直连 client 先通过 `/reset` 清理桥接服务中排队的操作，收到成功确认后才读取初始观测。Dashboard 的
`/episode_reset` 会请求 UE 原生回合重置。

payload 契约（base64 PNG 图像 + 原始 UE 世界位姿，详见 `ue.py` docstring）：

| 字段 | 说明 |
|---|---|
| `observation.image` | base64 PNG，RGB uint8 |
| `observation.depth` | base64 PNG，uint16，值为 depth_mm（可选） |
| `observation.pos_xyz_cm` | UE 世界坐标，厘米 |
| `observation.yaw_deg` | UE 世界 yaw，度 |
| `observation.goal_xyz_cm` | pointnav 目标，UE 世界厘米 |
| `observation.instruction` | 任务文本，client 生成，episode 内必须保持不变 |
| `observation.episode_id` | episode 身份证，**必填**，episode 内稳定且全局唯一 |
| `observation.step_id` | episode 内步数，0 起 |
| `observation.execution_event` | 可选；上一批动作的物理执行事件，`type=="collision_blocked"` 由 adapter 翻译为标准 collision 键 |

关键约定（与曾部署的 NavBench bridge `ue_pose_cm_to_model_state` 保持 parity）：

| 项 | 约定 |
|---|---|
| `state_xyzyaw` | episode 起点相对：`[(x-ox)/100, -(y-oy)/100, (z-oz)/100, -yaw_deg]`（UE 左手系 → 模型 +y 左 / +yaw 左转） |
| 动作格式 | canonical `continuous_action[16][4]`；正常 student 导航不返回 Habitat `actions`，不经过离散化 |
| 连续执行语义 | `canonical_relative_v1`：与训练 canonical action 相同，累计 yaw 旋转后续 `dx/dy`，并执行对应 waypoint yaw |
| 执行长度 | 普通闭环 `chunk_execute_horizon=8`；它只选择完整 h16 chunk 的执行前缀，不得改变 `continuous_action` 的 16 行形状 |
| follower 参数 | 只由 NavBench `configs/benchmark/profiles/navbench-standard.json` 持有；当前目标速度 `150 cm/s`。模型 profile、DAgger action 和单次 HTTP response 均不能覆盖速度、加速度、制动、容差或等待逻辑 |
| waypoint 转换 | UE 对选中的累计 action anchor 逐段线性稠密化（间距不超过 `5 cm`），不做会切角的 Bezier 平滑；只使用冻结的 observation pose 做一次 body→world 投影 |
| 动作/观测边界 | chunk 完成、timeout 或碰撞重规划后立即清输入和速度；连续 3 个稳定物理 tick 后禁用 `CharacterMovement`、冻结完整 pose 并采图（最多等待 3 秒）。response 返回后先校验应用位置与 observation pose 完全一致，再恢复 `Walking` 执行动作；不一致则以 `observation_origin_drift` 结束 |
| 到达判定 | 中间稠密 waypoint 允许一帧跨过；最终 waypoint 必须实际进入 `2 cm` 位置和 `3°` yaw 容差，随后清零速度。约 `2 cm` 的终点误差属于显式容差，持续惯性漂移不属于容差 |
| student 单步调试 | 响应仍携带完整 `continuous_action[16][4]`，将 `chunk_execute_horizon=1` 时 UE 只执行一个连续低层位移后重新观测和推理 |
| instruction | **client 所有**（与 Habitat 对齐）：UE C++ adapter 按 episode 首帧 pose+goal 生成一次并全程复用（task.json literal 文本优先）；server 侧 adapter 只透传，缺失时回退默认文案并告警 |
| reset 检测 | episode_id 变化 / step_id 归零；**不**使用 instruction 变化（与 Habitat 不同） |
| oracle rejoin | **不支持**。Python adapter、online client 和 C++ adapter 收到 oracle 字段都会明确失败，并提示改用 `enactive dagger collect --simulator ue`；正式 UE DAgger 的唯一执行器是 NavBench Python `OracleRejoinExecutor` |

NavBench 标准导航仍不启用 RTC，也不会因为可视化而启用运行时 A*。可视化读取的是
UE 已用于虚拟地面支撑的 `traversability/go2_32x100/graph.json`：新 run 在启动模型和 UE 前由 supervisor 归档到 run 内，旧 run 可事后回填并带`posthoc_backfill` provenance。它只回答“记录位姿是否仍在同一 support graph 的可支撑 cell 上”，不改变动作执行、collision、episode termination 或指标判定。离线 renderer 使用同一 graph extent 分别生成 `trajectory_reference.webp` 和`trajectory_executed.webp`，前端并排显示，避免 GT 与执行轨迹重合时互相遮挡。

### UE 资源拓扑 { #ue-resource-topology }

`enactive benchmark run --simulator ue --config <run.yaml> --navbench-cluster <cluster.yaml>`委托 NavBench 解析并运行。两个文件均要求 `schema_version: 2`：run 拥有 agent、evaluation、recording、
output 和可选 DAgger 语义；cluster 的 `execution` 拥有 adapter/router 地址和 policy replicas，
Windows 资源项拥有 supervisor、scene library、service ports、UE process 与 slot 数以及可选 engine 路径。

本地 policy launch 的 replicas 按可见 GPU 展开并验证 UUID。Enactive 模板把 `max_batch_size`映射到 `ENACTIVE_POLICY_INFERENCE_CONCURRENCY`，当前实现是 session 推理并发门控。external launch 则显式列出每个 replica 的`id`、`port`、`max_batch_size`、`session_capacity`，不需要本机 CUDA 或预留本机模型端口。`gateway_advertise_host` 与 inference host 分别配置；资源来源优先级为显式 CLI、`--env`、`--env-file`、父进程环境。`--preflight` 做资源验证；父仓库不解析或复制 child 的 worker 管理代码。模板位于 NavBench 的 `configs/benchmark/clusters/enactive_external.template.yaml`。

NavBench human replay exporter 保留源 episode、scene mapping、帧时间和坐标转换 provenance，输出`training_overlap_diagnostic` 数据身份。人工轨迹长度不作为最短路 oracle；该数据不用于声称独立泛化得分。

## 当前 Go2 后端

`enactive/runtime/simulator/go2.py` 实现两部分：

- `Go2Adapter`：server 侧 observation/wire adapter。它声明 `action_transport="chunk"`，解析 Go2 live observation，返回统一 canonical h16 response。
- `Go2SimulatorClient`：client 侧真实机器人 driver，采集 RealSense RGBD + Unitree odom，在本地重建并执行连续 waypoint。

关键约定：

| 项 | 约定 |
|---|---|
| `state_xyzyaw` | Go2 client 直接发模型系 `[x_forward, y_left, camera_height, yaw_deg]`，没有 Habitat GPS y-flip |
| 动作格式 | canonical `continuous_action[16][4]`；client 按 `chunk_execute_horizon` 重建执行前缀并映射到 Go2 控制器 |
| STOP | `response.stop == true` 结束本条指令；不是依赖 `actions == [0]` |
| episode 边界 | `episode_id` 变化 / instruction 变化 / `step_id` 回到 0 |

## EVTBench 连续速度执行

EVTBench 的 Enactive bridge 每个 native step 从 Habitat-Sim 原始 sensor suite 读取独立的`front/left/right/rear` RGB，并写入 canonical `rgb_views`；`rgb` 保留为同一时刻的 front view。`scripts/configs/prompts/cot_10img_current4view.py` 会严格消费这四个命名视角，不用前视帧复制填充。

需要与 Habitat 相机合同对齐时，使用`scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml`。该 profile 通过`enactive online evtbench --camera-profile` 同时固定四路真实离地高度、渲染 HFOV 和发给 policy 的
state 高度；单 client 也使用独立的 `--camera-profile`，不占用通用 `--env-profile`。pool 把解析值写入`run_manifest.json`，续跑时拒绝混入不同相机合同的结果。改变相机后的
SR/TR/CR 属于 camera-aligned ablation，不等同于 EVTBench 官方默认相机口径。`enactive_evtbench_camera_v1` 由适配器确定 `front,left,right,rear` 的固定顺序。已有 YAML 若声明`camera.views`，该列表必须匹配。展开后的相机配置仍记录这四个视角与安装高度、HFOV。

`EVTBenchSimulatorClient` 接收完整 canonical h16 chunk。模型输出仍是 body-frame 几何增量`[dx_forward, dy_left, dz, dyaw_deg]`，不是速度；h8 表示空间 lookahead，不能解释成 8 个 40 Hz tick。
client 从官方 config 读取 `ctrl_freq`、前向/侧向/角速度上限，先把目标 yaw 独立限制到一个 native tick可实现的转角，再用这个实际转角重新计算 SE(2) constant-twist 平移；随后在 h8 路径上选择前向/侧向速度可达的最远位置，得到一个归一化命令：

```text
[body_dx, body_dy] = SE2_log(target_pose).translation
forward = body_dx / (longitudinal_lin_speed / ctrl_freq)
lateral = body_dy / (lateral_lin_speed / ctrl_freq)
turn = radians(target_yaw) / (ang_speed / ctrl_freq)
```

角速度限幅不会同步缩短平移。若目标位置超过前向或侧向速度边界，client 才在相邻空间位置之间插值到平移边界；`target_pose` 记录实际可达的位置和限幅后的实际 yaw，而不是无法在本 tick 实现的原始朝向。因此一次 `/act` 恰好对应一次 `env.step()`，eval 与 DAgger 使用同一个空间控制器。h8 总平移不超过`0.25m` 时按模型既有语义执行 HOLD。EVTBench CLI 拒绝 `--single-step-student`；该选项会在控制器读取 h8之前把规划截断成 row 0。
EVTBench 的模型 STOP 不是 episode终止：client 执行一次 `[0, 0, 0]`，让人类和仿真继续推进。episode 只按官方 collision、连续 20 步距离过远或 300 native steps 规则结束，成功率和 following rate 也由 worker 按官方 runner 口径汇总。
dynamic tracking DAgger 在安全范围内也把这种 STOP 当作一 tick HOLD。当前或预测距离低于 `1m`立即接管；过远与不可见观察窗口由 DAgger 配置中的 `tracking_recovery` 拥有。默认不可见上限为 10 个
native tick，过远观察 10 tick，若接近进展至少 `0.5m` 可延长至绝对上限 15 tick；同一步重试不重置窗口。这些是采集策略参数，不改变官方评分。配置字段、单位和 digest 见 [DAgger](dagger.md)。worker 先沿机器人→主人预测位置的径向在当前侧生成精确 `2m` 候选，再补充同圆周绕障候选，并统一 `snap_point`；collector 用同一个 h8→native-tick 控制器预演机器人路径，与主人当前→下一 tick 的线性运动同步检查最小距离，然后按 NavMesh 路径最短、动态净空次优先选择。前方、侧方和后方没有额外成败条件。只有当前和预测距离都在 `[1, 3]m`、目标可见且主人不会在本 tick 撞入静止机器人时才允许 HOLD。recovery 中只要当前 student native tick 通过同一动态安全预演，当前请求就立即交还 student；下一次请求会用执行后的新观测重新检查，不通过连续 HOLD 做重复确认。机器人已经低于 `1m` 且主人单 tick 逼近速度超过机器人可移动范围时，teacher 选择同步预演中动态最小距离最大、结束距离最大的可行候选，执行一个 tick 后重新观测，而不要求本 tick 立即恢复安全距离。只有没有可执行路径且 HOLD 也不安全时，client 才不执行 student、丢弃 pending cycle 并结束当前 DAgger episode；普通 EVTBench eval 不受影响。

## AGX Cobot 真机后端

`enactive/runtime/simulator/agx_cobot/client.py` 把 Cobot Magic 2.0 接入同一个 `SimulatorClient` 主链。GPU 机器只运行
canonical policy server；机器人运行 `enactive online client --backend agx_cobot`。ROS 2 被限制在`enactive/runtime/simulator/agx_cobot/worker.py`：worker 只订阅三路 RGB 与双臂 joint state，并发布双臂 joint target，不加载模型、不发 HTTP，也不依赖旧推理仓库。

当前显式合同：

| 项 | 约定 |
|---|---|
| 模型视角 | `base / left_wrist / right_wrist`，分别来自头部、左腕、右腕 RGB topic |
| proprioception | `[left joint1..joint6, left gripper, right joint1..joint6, right gripper]`，共 14 维 |
| 模型动作 | checkpoint 可按 `chunk_anchor` joint contract 训练；model-owned decoder 先用当前 proprioception 还原 `absolute_target` |
| 线协议 | 完整 `[action_horizon, 14]`、`joint_action_v1`；client 只执行 `chunk_execute_horizon` 前缀 |
| 默认执行前缀 | 不传 `--action-execute-horizon` 时由 server 取 checkpoint Horizon 的一半；显式参数覆盖该值 |
| 原生执行 | 目标点按数据 `model_hz` 排布，worker 在 `publish_hz` 下线性插值后发布 `JointState` |
| 安全 | 默认使能机械臂运动；`--disable-motion` 切换为 observation-only。`control.enabled_arms` 显式限制实际控制侧，禁用侧保持实时反馈且不创建 command publisher；运动模式只对 `position_limit_mask` 启用的维度应用 `position_min/max`；`chunk_envelope_clip` 裁剪整个执行前缀，`first_target_clip` 只裁剪首目标，二者都不会因 initial delta 超限直接拒绝；随后按 `max_step_delta` 限速。ROS worker 只检查 `tracking_error_mask` 启用的维度；`wait_for_tracking_convergence` 决定等待收敛还是在第一帧新反馈仍超限时立即 hold |
| 回合重置 | 默认运动模式启用 dashboard“重置回合”；传入 `--disable-motion` 后禁用。目标是 client 第一次成功观测锁定的 startup pose，不会在后续 episode 覆盖；启用臂按 `max_step_delta` 分段回位，禁用臂保持实时反馈 |
| 默认任务文本 | `Place the red cube on the green cube.`；dashboard 直接显示 backend 已解析值，其他任务用 CLI 显式覆盖 |
| 三维骨架 | 当前 14 维 state 通过与 Trajectory Studio 共用的双 PiPER FK 生成 15 个节点、14 条边和左右末端历史；只进入 dashboard，不发送给 policy server。tracking、反馈过期或位置越界等结构化安全异常会把对应关节点临时标红，后续动作或回合重置成功后恢复默认颜色 |

标准部署配置是 `scripts/configs/robots/agx_cobot__cobot_magic_2.yaml`。topic、关节顺序、频率、offset 与限位都由该 YAML 拥有；ROS `setup_script`、硬件 driver overlay、system `worker_python`、domain id、localhost
discovery 和可选 bring-up 命令也由这份机器人部署 YAML 声明，因此干净 shell 不需要手工 source ROS 或另开相机/PiPER 终端。worker 先探测现有数据；只有某个传感器组全部缺失且对应 topic 没有 publisher 时才启动该组，部分掉线直接报错而不重复拉起驱动。client 退出时只回收本次自动启动的进程，预先存在的驱动不受影响。单臂任务还必须用`control.enabled_arms: [left]` 或 `[right]` 声明真实执行侧，不能根据 checkpoint 名或 14 维输出猜测。
server URL、SSH target 和是否允许运动属于本次部署参数，不能写进 YAML。旧`mingti_inference` 只可用于核对机器人 topic，不是运行依赖。`ros.joint_names` 按每臂六个关节和夹爪的物理顺序填写七个不同名称。直连配置通过 `ros.joint_command_topics`指定现场命令 topic。`controller.kind: cobot_sync` 从控制器合同取得 `/policy_left_states` 和`/policy_right_states`，旧 YAML 若显式指定命令 topic，必须匹配。两侧关节反馈 topic 按现场填写，须彼此独立，并与 sync 的命令、转发和录制 topic 分开。worker 会检查实际 ROS 图上的订阅及发布归属。

默认配置 `agx_cobot__cobot_magic_2.yaml` 是完整安全模式：所有 14 维启用绝对位置限位和 tracking-error，并在 `tracking_timeout_s` 内等待新反馈收敛。以完整 14 维双臂合同复现旧 `mingti_inference` 执行语义时，显式选择 `scripts/configs/robots/agx_cobot__cobot_magic_2_mingti_compat.yaml`。兼容配置同时发布左右臂、以 30 Hz 直接发布每个模型目标，不对左右 J1-J6 做绝对位置裁剪，只对两个夹爪应用 `[0, 0.1]` 绝对裁剪，不检查夹爪 tracking；机械臂在首帧新反馈仍超限时立即 hold，不额外等待收敛。两份配置都保留 fresh-feedback、最终目标验证和逐步限速。执行前缀仍服从统一 server 合同，默认是 checkpoint Horizon 的一半：

```bash
.venv/bin/enactive online client --backend agx_cobot \
  --env-config scripts/configs/robots/agx_cobot__cobot_magic_2_mingti_compat.yaml \
  --server-url http://127.0.0.1:9998/act \
  --dashboard --dashboard-port 8080 \
  --max-act-calls 10000 --episodes 1
```

只关闭左右 J1-J6 tracking、保留两个夹爪 tracking 时，使用`scripts/configs/robots/agx_cobot__cobot_magic_2_gripper_tracking.yaml`。该配置保留 Mingti profile 的 30 Hz直接发布与机械臂无绝对限位行为，但夹爪使用默认 profile 的 `[-0.01, 0.12]` 校准安全区间，允许零位附近的微小反馈噪声；两个夹爪仍在 `tracking_timeout_s` 内等待反馈收敛。默认配置和旧 Mingti 兼容配置的合同不变：

```bash
.venv/bin/enactive online client --backend agx_cobot \
  --env-config scripts/configs/robots/agx_cobot__cobot_magic_2_gripper_tracking.yaml \
  --server-url http://127.0.0.1:9998/act \
  --action-execute-horizon 15 \
  --dashboard --dashboard-port 8080 \
  --max-act-calls 10000 --episodes 1 \
  --output outputs/deploy/agx_cobot_merge_cube_1
```

PiPER bring-up 的 `auto_enable` 与 Client 运动状态使用同一个真相源：默认以 `auto_enable:=true` 启动
controller；显式传入 `--disable-motion` 时使用 `false`。启动 ROS driver 不构成绕过只观测模式的第二条路径。

Cobot Magic 2.0 当前三相机与双 PiPER bring-up 的实测 ROS 合同是`ROS_DOMAIN_ID=0`、`ROS_LOCALHOST_ONLY=0`。部署 YAML 必须与驱动进程保持一致；不一致时 worker 只能看到自己的 `/rosout`，五路传感器会全部超时，dashboard 随 Client 退出而关闭。

Cobot Magic 2.0 的出厂双 PiPER bring-up 合同是：头部、左腕、右腕图像分别来自`/camera_f/color/image_raw`、`/camera_l/color/image_raw`、`/camera_r/color/image_raw`；左右反馈来自`/puppet/joint_left`、`/puppet/joint_right`；左右绝对目标发布到 `/joint_left_states`、`/joint_right_states`。七维顺序是 `joint0..joint5 + joint6(gripper)`。采集管线中的`joint_states_single_gripper_*` 不是真机 policy client 的驱动反馈入口，不能混用。

限速不改变动作表示：server 已把 `chunk_anchor` checkpoint 输出还原为 `absolute_target`；绝对目标 `0` 仍会让关节向零位移动。client 先在 `position_limit_mask` 启用的维度把每个目标裁到 `position_min/max`，再按`initial_delta_mode` 裁剪整个前缀或只裁剪首目标，最后用 `max_step_delta` 逐点逼近。两份 Cobot Magic 2 配置中，左右夹爪的 initial、step 和 tracking 阈值分别为 `0.04`、`0.01` 和`0.05`；夹爪绝对位置范围由各配置独立声明。由于策略推理期间关节反馈仍可能变化，ROS worker 会在发布前用最新反馈重新应用同一 `max_step_delta`：超出的目标被裁到本步允许的上下界，而不是令整个 client 因观测到执行之间的正常漂移而暂停。每个目标发布后，worker 必须先收到启用臂上晚于该命令的新 joint feedback。第一帧仍超出`max_tracking_error` 时，`wait_for_tracking_convergence: true` 会在从命令发布时开始的`safety.tracking_timeout_s` 窗口内持续消费后续新反馈；任一帧进入范围就立即继续。配置为 `false` 时第一帧新反馈仍超限就立即 hold，但不会使用命令之前的缓存。topic 在`ros.max_sensor_age_s` 内未更新会明确报告`joint feedback stale`，不会把旧缓存或正常控制响应延迟误判成机械臂未跟随。到跟随窗口结束仍超限时，错误包含 step、最严重超限的 left/right、joint name、feedback、target、error、limit、feedback age、实际等待时间、反馈样本数和全部超限关节列表。最后一个目标也经过同一收敛确认。非有限值、当前反馈越界、无 controller subscriber、command offset 越界和 tracking error 仍是硬失败。

真机执行或动作后观测异常属于可恢复的 `execution_error`：共享 client 立即调用 backend hold，在 dashboard保留具体错误并暂停当前 episode，但不退出进程。操作员排除硬件或合同问题后可点击继续，client 会从最新真实观测重新请求策略；预期的 stale/tracking safety stop 直接显示一行诊断，不展示 worker traceback；未知 worker异常仍保留 traceback。worker 同时返回安全原因和受影响的 14 维关节索引；Cobot client 将其映射到共享三维骨架的节点状态，错误保留期间只把受影响节点标红，不改变骨架几何或动作执行。一次动作或回合重置成功会清除该瞬时状态。不得通过自动重试绕过限位、tracking-error 或 controller 连接检查。

dashboard 的“重置回合”不请求模型动作。按钮先暂停当前闭环并 hold，随后从最新关节反馈生成返回 startup
pose 的绝对目标序列；该序列仍由同一个 ROS worker 校验 position limit、`max_step_delta`、controller
subscriber 和 `max_tracking_error`；命令发布完还会用最新 joint feedback 验证启用臂确实回到 startup
pose 的 tracking-error 范围内。回位失败时保持暂停并显示原始安全错误，不会自动重试。只观测 client 不声明该能力，因此按钮保持禁用。

通用的 GPU Server、独立 SSH 通道、Client 三终端启动顺序和 dashboard 地址见[在线部署](deployment.md)。
AGX Cobot 在网络通道已经可用后，仍使用与其他 backend 相同的 Client 接口：

```bash
enactive online client --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --dashboard --dashboard-port 8080
```

`online client` 不包含 SSH 参数或网络通道管理，只消费可达的 canonical HTTP URL。默认 Cobot Magic YAML 还会在同一条命令内按需启动三 Orbbec 与双 PiPER ROS bring-up，并等待三路图像和双臂 feedback 同步后才进入 dashboard；这两个硬件 driver 来自机器人本机安装的 ROS overlay，不依赖旧推理工程。

## ARX 真机后端

`arx` 为双臂 X5 / AC One 提供三相机与 14 维原始关节反馈，复用公共 client、Dashboard 和 temporal commit。
ROS2 worker 使用厂商 `JointControl` 或 `RobotStatus` 位置命令，夹爪单位为原始弧度。它直接发布目标，不继承 Cobot 的位置裁剪、步长限制、跟踪检查或几何模型。
AC One 的准备姿态由共享 `robot_enable` capability 和 `prepare_episode()` 生命周期驱动；只观测模式关闭该 capability，命令发送完成不表示硬件到位。完整配置与执行边界见 [ARX X5 与 AC One](arx.md)。

## Client 侧统一父类

live/deploy 入口使用 `enactive.runtime.simulator.base.SimulatorClient` 驱动环境：

```text
AgxCobotSimulatorClient / ArxSimulatorClient / EVTBenchSimulatorClient / HabitatSimulatorClient / Go2SimulatorClient / ManipulationSimulatorClient / UESimulatorClient
```

它们共用 `episodes() -> reset() -> get_observation() -> /act -> apply_actions()` 的循环。推荐入口是 `enactive online client --backend <agx_cobot|arx|evtbench|go2|habitat|mujoco|ue>`；`scripts/entrypoints/realworld/deploy_client.py` 只是底层兼容入口，不拥有 backend 实现。内置 `HabitatSimulatorClient` 收到 oracle goal 后用 episode 起点姿态还原 world goal（并从 3D reference/official goal 恢复楼层高度），再用 `ShortestPathFollower` 每个响应执行 1 个原生动作并重新请求 server；client 不拥有 correction 相位机。MuJoCo client 通过 registry 组合 task profile；LIBERO 的 suite/task/trial 字段和交互控制全部留在 `libero_profile.py`。profile 的基础合同只有 episode/reset/step/observation/termination 生命周期；解析 primitive、场景列表/切换和下一 trial 是按方法检测的可选能力，client 不再把 LIBERO 控制面强加给所有 MuJoCo profile，也只在 profile 实现 `next_episode` 时声明 `episode_reset`。profile 声明 `joint_action_v1` 和 5-step execute horizon，server 仍返回完整模型 chunk，并在 response 中明确记录执行前缀，不允许 client 暗中截断。
dashboard 额外通过可选的 `scene_reset()` 控制切换场景并重置当前回合；默认实现返回 unsupported，避免对 Go2 这类真实硬件误触通用 `reset()`。Habitat/UE 在各自 `SimulatorClient` 中实现该能力。
operator dashboard 对所有模型和 navigation/manipulation backend 使用同一套控制台布局：统一显示视觉输入、任务命令、环境步数预算和 simulator/client 遥测。桌面端用同一条可拖拽分隔线调整视觉区和文字区宽度，本地保存比例并支持双击恢复默认；移动端仍使用上下布局。High Policy 是其中固定位置的可选状态模块；标题右侧固定状态点仅表示是否启用（绿色/灰色），下面唯一的醒目活动灯仅区分 Agent 规划、工具执行、VLA 执行、环境观测和异常；当前步骤摘要与耗时只在这一个状态行展示，已完成的历史细节进入有界的结构化事件时间线；工具调用与结果合并为一条记录，primitive 决策、VLA chunk 进度和 simulator 结果按 server 提供的 `semantic_step` 聚合成同一行，不把每个 chunk 误算为新的 Agent 步骤，也不重复当前动作或结果字段。规划临时窗口只显示 provider 清洗并去重后的最新语义摘要，channel/final response 等 Responses 协议元话语不会进入 UI。不为 Harness 或某个模型复制前端。时间线通过 server health 与 `/act` 响应读取同一份 `high_policy_events`，规划中的临时 LLM 窗口沿用同一 health 轮询，只展示公开文本、reasoning summary 和工具参数增量；它不写入时间线，并在规划轮次结束或 `/act` 返回时清空。原始 reasoning/隐藏思维链不会投影到 dashboard。

空间视图由 server health 的 `online_policy_contract` 选择，不根据 checkpoint 名、backend 名或是否启用
High Policy 猜测。`navigation` 保留二维地面轨迹与可选 overhead 图；`manipulation` 在同一面板显示可旋转、缩放的三维骨架和当前 episode 的末端历史轨迹。骨架不是前端写死的 Panda 模型：LIBERO worker 从当前
MuJoCo robot/gripper body tree 发布 dashboard-only 的 `enactive_live_articulation_v1`，包含世界坐标关节点、父子边和真实 EEF 位置；client 只验证该通用合同并按 `episode_id` 累积历史，发 `/act` 前移除它，切
task/trial 或新指令时清空。三维视图与
Trajectory Studio 共用本地 Three.js/OrbitControls 资产以及 `x_forward_y_left_z_up`、米制坐标语义；
Cobot backend 还与 Studio 共用 `enactive/core/geometry/robot_kinematics.py` 中经官方模型追溯的双 PiPER 几何和 FK，因此真机页面与数据工作台显示同一套固定基座、左右臂和末端定义。不需要外网资源。其他 manipulation profile 要获得同一视图，只需在 canonical observation 发布同一合同，不应增加 profile 专属 dashboard 或 renderer。

相机帧和轨迹覆盖只通过原子 `/frame_bundle` 长轮询传输，不同时维护 MJPEG/JPEG 平行路由。只展示规划阶段、工具调用/结果、动作选择和执行结果，不展示隐藏推理，也不拥有动作或完成判定。

## 本机 eval client hook

`scripts/entrypoints/eval/policy_server_eval.sh` 是通用 closed-loop launcher。它总是先启动 `enactive.runtime.inference.server`；如果存在本机 hook：

```text
scripts/entrypoints/eval/clients/<simulator>.sh
```

launcher 会自动拉起该 simulator 的本机 client，在最多 `--max-attempts` 次尝试内等待`OUT/result.json` 达到 `TARGET`；默认上限为 3，未达到时命令失败，不会无限重启。如果 hook 不存在，
launcher 只在前台启动 server，等待远端 client 连接。这是 UE/NavBench 这类 Windows/UE 进程 client的正常模式，不要为了“补齐后端”添加空 wrapper。

只有当 eval client 能在同一台机器由 shell 稳定启动时才加 hook。当前有 `clients/habitat.sh` 和`clients/evtbench.sh`；Go2 live control 走 realworld/deploy 入口，不走这个 eval hook loop。

## 新增 Simulator

新增 simulator 的 online 接入发生在 client 边界：client 把原生 observation 转成 canonical wire payload，并把 canonical action chunk 转成原生执行。统一 server 不按 simulator 名称选 adapter。只有 RL/local-sim 等进程内消费者确实需要解析原生 payload 时，才额外实现 `SimulatorAdapter`。推荐步骤：

1. 新增 adapter 文件，例如：

```text
enactive/runtime/simulator/isaac.py
```

2. 实现 `SimulatorClient`；它必须输出 canonical observation，并拥有原生动作执行：

```python
class IsaacSimulatorClient(SimulatorClient):
    def get_observation(self):
        ...

    def apply_actions(self, result):
        ...
```

3. 在 `parse_request()` 里统一输出：

- `rgb`: `HxWx3 uint8`。
- `state_xyzyaw`: 与训练 / action token 一致的 `[x, y, z, yaw_deg]`。
- `instruction`: 当前导航指令。
- `episode_id / scene_id / step_id`: reset 和日志定位。
- `raw`: 保留原始 metrics，例如 collision、distance-to-goal、reference path、success。

4. 在 `enactive/runtime/simulator/__init__.py` 的 `_SIMULATOR_CLIENT_BUILDERS` 注册一次。CLI 和底层 client parser 都从 `SIMULATOR_CLIENTS` 读取 choices，不维护第二份名单。不要修改 `enactive/runtime/inference/server.py`、`service.py` 或 policy handler。

5. 如果 client 能在本机脚本化启动，可新增 `scripts/entrypoints/eval/clients/<name>.sh`；否则使用远端 client 模式，不新增空 hook。

6. 写一个最小 smoke：

- 固定 episode / 固定动作。
- 验证前进动作在 `state_xyzyaw` 中产生正确位移。
- 验证 client 按 `canonical_relative_v1` 重建 SE(2)，并且 `chunk_execute_horizon=1/8` 只执行对应前缀。
- 验证左转 / 右转 yaw 符号与训练 action 表示一致。
- 验证 reset 时 `detect_reset()` 会清空 online history。

## 与 DAgger 的关系

DAgger 不定义 simulator 接入方式。新增 simulator 应先实现本页的 `SimulatorAdapter`，再决定是否向 DAgger 提供额外闭环指标。

如果希望支持 DAgger：

- 把 sim 原生事实翻译成 `raw["metrics"]` 的**标准键**（用 `enactive/runtime/simulator/base.py` 的 `merge_standard_metrics()`，client 已发的值优先）。DAgger 触发逻辑只认标准键，sim 无关：

| 标准键 | 类型 | 触发器 |
|---|---|---|
| `collisions.is_collision` | bool | 碰撞/滑墙（`is_sliding_forward`） |
| `distance_to_goal` | float，米 | 近目标不停（`near_goal_no_stop`） |
| `success` | float 0/1 | 同上 |
| `reference_path_gps` | [[x,y],...] | GT 偏航 / `gt_dense` |
| `goal_gps` | [x,y]，模型系 | stop-at-final 的官方 goal 指向 |

  事实归 sim client，翻译归 adapter，判断归 `enactive/data/dagger/`（例：正式 UE/NavBench 的 canonical client 把 `execution_event.type=="collision_blocked"` 翻成碰撞；Habitat client 发来的 `reference_path_gps/goal_gps` 是 Habitat 原生 `[forward, right]`，adapter 会翻成模型 `[forward, left]`；server 返回 `oracle_goal_gps` 时再由各 client 翻回原生坐标执行）。
- adapter 的 `positive_yaw_action` 类属性会被注入 `DaggerConfig`（policy server 构造 collector 时），teacher label 的转向符号自动跟随 simulator 约定——新 sim 只要定义这个类属性，不要硬编码。
- 如果有 GT / reference path，提供 episode-local path 或能被 collector 恢复的 episode id。
- 如果支持在线 correction，client 需要解释 server response 中的 correction 字段。
- 如果不支持在线 correction，也可以只采集 JSONL 样本，不执行 teacher 动作。

## 推荐检查

新 simulator adapter 合入前至少确认：

- RGB 非空、通道顺序正确、dtype 为 `uint8`。
- `state_xyzyaw` 与训练坐标一致。
- 前进 / 左转 / 右转动作和可视化轨迹一致。
- episode reset 不串 history。
- `debug_output_path` 能让 server snapshot 写进 eval 输出目录。
- metrics 放在 `raw` 中，不污染标准字段。

### 空间采样与原生执行

规范 checkpoint 同时记录 `runtime.canonical_sampling_rule` 与其历史目标距离；在线服务和 RL 历史重建均严格使用该规则。`event_spatial_v1` 在空间动作槽位中保留转向、反向与垂直运动，但不引入仿真器时间或事件执行器。现有的原生 follower 可能会对预测路径重新定时或简化，因此本集成不宣称 Habitat、UE、EVTBench 或其他原生 client 能按事件顺序逐一执行。在比较新事件训练策略的闭环得分之前，请先将原始事件顺序与实际执行轨迹进行核对。

Habitat 速度命令遵循仿真器在起始机体系中先做欧拉平移再旋转的规则；有界跟踪命令与碰撞探测均采用同一原生积分规则。这一几何修正不会把 EVTBench 录制的 PID 名义 teacher 目标改为实测位姿标签。

## SpaceSim 远程环境

SpaceSim 通过带认证的 HTTP 接入共享操控客户端。平台负责物理仿真、场景、配对采集和任务判定。客户端按会话声明转换关节状态与同步图像、校验实际执行目标，并在关闭时释放会话。接口、配置和录制目标回放见[SpaceSim 远程平台](manipulation_environments.md#spacesim-remote-platform)。
