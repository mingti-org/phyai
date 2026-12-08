# 在线部署

本文说明如何把一个已完成的 Enactive checkpoint 部署为统一 policy server，并让另一台环境机或机器人通过`enactive online client` 使用它。流程不绑定具体 checkpoint、IP、机器人或任务指令。

ARX X5 / AC One 的 ROS2 配置、准备流程、动作单位和训练数据合同见 [ARX 接入](arx.md)。

部署由三个独立生命周期组成：

| 进程 | 运行位置 | 职责 |
|---|---|---|
| Policy Server | GPU 机器 | 加载 checkpoint，接收 canonical observation，返回完整 action chunk |
| 网络通道 | 环境机/机器人或网络层 | 让 client 访问 policy 端口；可选反向转发 dashboard |
| Online Client | 环境机/机器人 | 采集 observation、调用 `/act`、执行动作前缀并保存运行产物 |

SSH/VPN/端口转发不属于 Client 参数，也不写入 robot YAML。可以直连时不需要 SSH 终端。

有限批次评估可通过 Python API `run_episodes(..., episode_ids=[...])` 按指定顺序选择环境目录中的唯一 episode ID，例如将训练初始状态与 held-out 评估初始状态分开。空、重复或不存在的 ID 会报错；这一选择不能同时交给交互 dashboard 或 benchmark scheduler，避免出现两个 episode 调度者。

## 部署前检查

- GPU 机器和环境机使用兼容的 Enactive 版本；长期部署应固定 commit，而不是依赖未提交工作树。
- checkpoint 是完成发布的自包含目录，至少能通过 `enactive ckpt validate`。
- checkpoint-local `config.json`、`checkpoint_manifest.json`、normalization、动作 tokenizer/metadata sidecar
  是推理真相源；部署时不重新选择 Model/Data/Runtime。
- 自定义 `--inference-runtime <path>` 保存可复用的部署设置，只接受 `compute_precision` 和 `compile_mode`。计算精度可以针对服务硬件单独选择，训练时的计算精度由 `runtime.compute_precision` 决定。
- `inference.compute_precision: fp32` 要求 checkpoint 的浮点参数为 FP32，且不能含 BF16/FP16 浮点 buffer。
  导航和操控 server 都会在启动时检查；不满足时报告 `requires FP32 model parameters` 并列出冲突 tensor，不会把低精度参数的原生计算标为 FP32，也不会自动转换 checkpoint。需要 FP32 推理时使用显式导出的
  FP32 checkpoint；保留低精度 checkpoint 时选择与模型能力匹配的 `bf16` 或 `fp16` 计算。整数索引和专用 FP64 数值 buffer 不受此低精度检查影响。
- `inference.compile_mode` 默认是 `none`。固定形状的模型可在目标 GPU 上显式选择 `default` 或
  `reduce-overhead`，由模型 hook 延迟编译纯 tensor 推理 block。新的 batch 或 prefix KV 序列长度可能触发再次编译；固定配置、健康检查或一个样本预热不覆盖所有形状。当前 server 没有形状预编译参数，应通过真实请求预热目标形状，并单独验证输出误差与闭环结果。该编译路径只用于推理，拒绝 RTC-trained checkpoint 和动态 action prefix；checkpoint 身份不变。
- AGX Cobot Client 默认使能机械臂 controller，并发布通过安全检查的策略动作。只观测联调必须在本次 Client
  显式传 `--disable-motion`；运动开关不能写进 checkpoint、server 或机器人 YAML。

## 终端一：GPU 机器启动 Server

```bash
cd <gpu-repo>

CKPT=${CKPT:?set CKPT to a complete checkpoint or final policy directory}

.venv/bin/enactive ckpt validate "$CKPT"

.venv/bin/enactive online server "$CKPT" \
  --port 9998 \
  --cuda 0 \
  --compute-precision bf16
```

临时调整部署参数时，可以直接在 `online server` 命令中指定。以下命令在支持 BF16 的设备上使用 BF16 计算，并对模型支持的推理 block 启用默认编译模式。

```bash
.venv/bin/enactive online server "$CKPT" --cuda 0 --compute-precision bf16 --compile-mode default
```

若同时传入 `--inference-runtime`，显式指定的参数优先，另一项沿用 YAML 的设置。

快照默认关闭。Server 的 `--save-snapshots` 保存推理诊断；Client 的同名参数保存客户端帧和 episode 视频，两端独立控制，必要的结果与错误仍会保存。需要指定服务端产物目录时使用 `--debug-dir`，或让 Client通过 `--server-debug-output` 提供服务端可写的绝对路径。

每个 `client_result.json` 保留后端提供的 `termination_info`，包括请求次数耗尽、策略请求失败或动作执行中断时已确认的执行记录。结束状态仍由 `end_reason` 描述；保存执行记录不代表任务成功。若读取后端结束信息本身失败，`termination_info_error` 单独记录该错误，保留原始执行失败原因。

Server 启动后，先从 GPU 机器确认 health/preflight 可用，再启动会执行真实动作的 Client。

导航 server 的 `ENACTIVE_SIM_ACTION_NOISE_MODE=auto` 根据模型公共采样能力生成请求稳定的初始动作噪声。`action_flow`、`video_action_flow` 和两种 conditioned 动作核心均声明并消费`initial_noise`；其形状取自 checkpoint 的完整动作维度和 horizon。`stable` 在模型未声明能力时报错，`random` 使用模型自身随机采样。该开关控制初始动作噪声，不保证模型内其他随机分支也固定。

## 物理输入、视觉历史和策略记忆

声明 `config.policy_input` 的 checkpoint 使用公共物理输入流程：`image_view_order` 固定相机顺序，`state_dim` 是真实观测维度，`model_state_dim` 是训练时的归一化、补零后宽度，`valid_action_dim`是输出的真实动作宽度。当前图像和历史图像都经过 checkpoint-local VLM image processor；Qwen 的
packed patches、PaliGemma 和 Gemma3 的图像 tensor 由各自 processor 生成。原生 Pi 导入的固定 OpenPI 预处理仍由它自己的 checkpoint 输入合同决定。

模型服务先将解码图像移至实际模型设备，再执行输入裁剪、缩放与归一化；导航、操作策略、视觉历史和 RL rollout 共用该设备边界。CPU 侧的历史缓存保留原始帧，绘图与视频导出使用独立副本。
Open-loop 单样本与批量评测也在各自模型 rank 解析延迟图像，模型输入不借道绘图用 PIL 副本。采集端 JPEG 载荷处理与模型预处理的区别见[数据设备边界](../data/configuration.md#image-loading-and-device-boundary)。
GPU image/video processor 必须支持张量设备执行并保留 checkpoint 预处理配置；不支持时明确报错。通用 HF fast 插值与原 slow/PIL 路径存在实现舍入差异，不能据此自动声明严格数值对齐。

`video_action_flow` 在线生成还需要为 VAE 指定训练时使用的相机。例如：

```json
{
  "image_view_count": 2,
  "image_view_order": ["base", "right_wrist"],
  "generator_image_view": "base",
  "image_resize_hw": [224, 224],
  "state_dim": 14,
  "model_state_dim": 64,
  "valid_action_dim": 14,
  "normalization_required": true
}
```

`policy_input.generator_image_view` 必须属于 `image_view_order`。它选择当前时刻的一张图像作为
generator 的视觉条件，由 checkpoint 内 VAE 的 posterior mode 编码。多相机不会被拼成时间序列；相机名和图像缩放必须与该 checkpoint 的训练输入一致。直接 tensor API 也可提供已编码的`vision_latents`。其他不消费 generator 图像的模型无需配置这个字段。

配置 `visual_memory.history` 后，manipulation handler 按其 `sampling` 选择历史，默认按时间戳取样。各模式均用真实时间戳计算时间差，优先使用观测源的单调`timestamp_s` 或共享时钟的 `sensor_timestamps`；两者都没有时使用服务器单调到达时钟，同一
episode 不能切换时钟来源。历史最后一帧必须是当前图像。历史缓存只提供视觉历史；当前 state 按模型的当前状态输入合同单独传入，不构造历史 state 序列。每个物理时间点在视觉记忆中占一个槽；Qwen 的 temporal patch packing 不会把两个观测时间点合并。离线训练的数据源必须提供采样所需的时间戳，不能用数据行号替代物理时间。
Ebbinghaus、固定 stride 等模式按成功提交的观测条数选择记录，保留完整 episode 历史；它们的缓存会随 episode 增长。训练数据行与在线观测频率需要部署方匹配，`stride` 不表示秒数。支持模式和输入限制见[操控历史采样](../architecture/visual_memory.md#manipulation-history-sampling)。

`enactive online server` 从 checkpoint 恢复视觉记忆类型、temporal attention 的插入间隔、因果性和输出模式。
`ENACTIVE_SIM_VISUAL_MEMORY_TYPE` 和 `ENACTIVE_SIM_VIDEO_VIT_*` 由显式的结构实验入口读取。要对照历史采样，可设置
`ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE='{"num_frames":2}'`（此例要求 checkpoint 已声明历史）。操控服务在
`visual_memory_history_resolution` 中报告 checkpoint 原始历史、请求的覆盖和最终历史。结构实验的显式调用见 [Habitat 评测](../training/habitat_eval.md#visual-memory-experiment)。

带 generator memory 的 manipulation 请求使用 episode scope。策略返回新的 state 候选，handler仅在动作解码、响应构造和取消检查成功后提交；同 request ID 的重试返回缓存，不重复更新记忆。
reset 和 episode end 清空记忆；取消当前 episode 的请求会丢弃候选并释放该 episode。视觉历史与策略记忆在同一成功响应边界提交。关节 chunk-anchor metadata 同时约束动作解码和 RTC prefix 编码。

操控 episode 的首个 canonical 请求必须携带 `reset=true` 和 `request_sequence=0`；该请求清空策略状态并恢复配置的随机种子，包括此前仅执行过 stateless/open-loop 请求的情况。后续 `reset=false` 请求继续使用当前随机序列；相同 request ID 的重试返回缓存，不重复重置或采样。

## 批量环境与策略副本

`online habitat`、`online hm3d`、`online ovon`、`online evtbench` 和 `online insight` 使用共享 scheduler。`--workers-per-gpu` 设置环境并发数，`--policy-servers-per-gpu` 设置加载 checkpoint 的独立进程数；多个环境 session 可共享一个 policy replica。`--policy-inference-concurrency` 设置该 replica 的跨 session推理并发上限，由 `ENACTIVE_POLICY_INFERENCE_CONCURRENCY` 传给服务。环境 worker 不加载模型。`--save-snapshots` 同时启用本次托管运行的 server/client 诊断产物。

所有托管评测的续跑合同都记录实际生效的归一化任务、文件绝对路径和内容摘要。
CLI 显式设置优先于环境变量；相对归一化路径从仓库目录解析。更改任务、路径或文件内容后，共享 scheduler 会拒绝复用原结果目录中的旧评测结果，应使用新输出目录。

UE 使用 `enactive benchmark run --simulator ue`，其运行配置和资源拓扑由 NavBench 拥有；参见[仿真接入](simulator.md#ue-resource-topology)。

## 终端二：建立网络通道

环境机能直接访问 GPU 机器的 policy 端口时，跳过本节，在 Client 中使用：

```text
--server-url http://<gpu-host>:9998/act
```

不能直连时，在环境机或机器人上建立独立 SSH 通道：

```bash
ssh -N -T -o ExitOnForwardFailure=yes \
  -L 9998:127.0.0.1:9998 \
  -R 18080:127.0.0.1:8080 \
  <gpu-user>@<gpu-host>
```

- `-L 9998:127.0.0.1:9998`：环境机的 `127.0.0.1:9998` 转发到 GPU policy server。
- `-R 18080:127.0.0.1:8080`：GPU 机器的 `127.0.0.1:18080` 转发到环境机 dashboard。
- 不需要从 GPU 机器查看 dashboard 时，可以删除 `-R`。
- `ExitOnForwardFailure=yes` 使端口占用、认证或转发失败立即退出，避免 Client 连接到错误的本地服务。

保持该终端运行。生产环境可以用受管理的网络服务替代手工 SSH，但仍应与 Client 生命周期解耦。

仓库内提供各 backend 共用的前台入口。SSH 目标必须由部署者显式提供，并转发本地 `9998`：

```bash
ENACTIVE_POLICY_SSH_TARGET=<gpu-user>@<gpu-host> \
  scripts/entrypoints/realworld/start_policy_tunnel.sh
```

目标、绑定地址和端口可通过 `ENACTIVE_POLICY_SSH_TARGET`、`ENACTIVE_POLICY_LOCAL_BIND`、`ENACTIVE_POLICY_REMOTE_BIND`、`ENACTIVE_POLICY_LOCAL_PORT`、`ENACTIVE_POLICY_REMOTE_PORT` 覆盖。脚本按本地端口持有独立 tunnel lock；同一端口重复启动会立即失败，但不会清理或接管手工建立的其他 SSH 进程。本地端口已被未知进程监听时，脚本会打印 listener/PID 并退出，不会自动覆盖。

## 终端三：环境机或机器人启动 Client

以下 AGX Cobot 命令默认会使能双 PiPER controller，并在收到 policy response 后发布机械臂运动命令。只需要观测联调时，必须在命令中增加 `--disable-motion`。

```bash
cd <client-repo>
git pull --ff-only

DEPLOY_OUTPUT=${DEPLOY_OUTPUT:?set DEPLOY_OUTPUT to a new deployment artifact directory}

.venv/bin/enactive online client \
  --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" \
  --dashboard \
  --dashboard-port 8080 \
  --max-act-calls 10000 \
  --episodes 1 \
  --output "$DEPLOY_OUTPUT"
```

启动前设置 `DEPLOY_OUTPUT`，例如 `export DEPLOY_OUTPUT=outputs/deploy/pi05-live-check`。每次部署使用独立目录，不要让两个 Client 进程同时写同一输出路径。

AGX Cobot 的 robot YAML 会按需管理 ROS overlay、三相机和双 PiPER bring-up；不需要在父 shell 复制三条旧推理工程命令。只观测联调时，在同一 Client 命令增加：

```text
--disable-motion
```

运行默认运动模式前必须确认三路图像方向和时间同步、左右臂 joint 顺序/单位/offset/gripper 语义、当前状态绝对限位、controller subscriber、fresh feedback、逐步限速、tracking safety 以及 dashboard instruction 均正确。

不同环境只替换 `--backend` 及其环境参数，不复制 policy server。支持的 backend 以`enactive online client --help` 为准。

AGX Cobot 也可通过第二个前台入口启动：

```bash
scripts/entrypoints/realworld/start_agx_cobot_client.sh
```

该脚本默认使用 `.client-env/bin/enactive`、`http://127.0.0.1:9998/act`、dashboard `8080`、单回合、`action_execute_horizon=22` 和 `outputs/deploy/agx_cobot`。统一 Client 本身默认允许运动，launcher 不注入运动参数；只观测和联调时在脚本命令末尾显式追加 `--disable-motion`，并原样转发给统一 Client。需要调整执行窗口、
RTC 策略、输出目录或回合数时，分别使用 `ENACTIVE_ACTION_EXECUTE_HORIZON`、`ENACTIVE_ACTION_CHUNKING`、`ENACTIVE_RTC_STRATEGY`、`ENACTIVE_RTC_MAX_PREFIX_STEPS`、`ENACTIVE_AGX_COBOT_OUTPUT` 或 `ENACTIVE_EPISODES`。启动硬件 backend 前会读取并显示 policy server 返回的`checkpoint`、`checkpoint_id` 或 `checkpoint_sha256`；设置 `ENACTIVE_EXPECTED_CHECKPOINT=<exact-server-checkpoint>` 后，不匹配会在使能运动前退出。脚本的非阻塞 lock 只防止通过该入口重复启动；不可绕过的机器人独占应由`AgxCobotSimulatorClient` 在创建 ROS worker 前获取，并在 client 关闭后释放。

直接运行 `enactive online client --backend agx_cobot` 与使用 launcher 一样默认使能并执行机械臂动作；两种入口都只用`--disable-motion` 切换到 observation-only。launcher 额外把 cobot 验证过的执行窗口默认设为 22；直接 CLI不传 `--action-execute-horizon` 时仍按 checkpoint 半 Horizon 自动选择。

## Action Horizon 与执行前缀

Server 始终返回 checkpoint 的完整 `action_horizon`。未传 `--action-execute-horizon` 时使用半 Horizon执行窗口，例如 h10/h16/h50 分别为 5/8/25。同步模式在窗口完成后重新观测和请求策略；RTC 模式仍使用同一窗口，但会重叠下一次推理。

需要显式诊断或改变控制频率时，在 Client 命令增加：

```text
--action-execute-horizon <N>
```

该参数只改变本轮执行前缀，不改变模型输出 Horizon、训练标签或 checkpoint metadata。显式值必须不大于
checkpoint Horizon。

RTC 由同一个 client 入口选择：

```text
--action-chunking auto|sync|rtc
--rtc-strategy auto|trained-prefix|training-free
```

| 模式 | 行为 |
|---|---|
| `--action-chunking auto`（默认） | backend、handler、model 和 checkpoint/status capability 可安全交集时启用 RTC；否则回退 `sync` |
| `--action-chunking sync` | 即使 checkpoint 训练过 RTC，也等待本轮完整执行后再请求策略，用作基线和诊断 |
| `--action-chunking rtc` | 强制要求 RTC；任一必要 capability 不满足即在启动/首个请求前报错 |
| `--rtc-strategy auto`（默认） | 优先选择 `trained-prefix`，不可用时选择 `training-free`，仍不可用则由 `action-chunking` 决定回退或报错 |
| `--rtc-strategy trained-prefix` | 使用训练过的 action prefix conditioning，要求 checkpoint `rtc_training_max_delay_steps > 0` |
| `--rtc-strategy training-free` | 使用推理期 guidance，不要求 checkpoint 学过 prefix，但要求模型/handler status 暴露 `training_free` |

对 Pi0.5 joint-position checkpoint，推荐训练时写入 `runtime.rtc_training_max_delay_steps`，部署时显式选择`trained-prefix`。例如 H50、`D=10` 使用默认 25 步执行窗口时，Client 命令增加：

```bash
.venv/bin/enactive online client \
  --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --disable-motion \
  --output outputs/deploy/pi05_trained_rtc
```

第一次运行保留 `--disable-motion` 检查策略输出和 RTC timing，再按机器人安全流程移除它。RTC 参数只放在
Client；Server、Inference YAML、Model/Data YAML 和 Robot YAML 不重复声明。没有训练 prefix 的 checkpoint可以改用 `--rtc-strategy training-free --rtc-max-prefix-steps 5`，但这应作为独立对照路径记录。

当前 AGX Cobot 和 MuJoCo 支持该流水线；navigation handler 也能编码 prefix，但 Habitat/Go2/UE/EVTBench 的现有 chunk 是空间 lookahead，不是等频 controller tick，因此 backend 尚未声明 temporal commit，保持 `sync`。第一次预测仍按同步路径执行；后续周期由 backend 先产生唯一的安全 committed subchunk，再把同一数组用于物理执行和模型条件。给 trained-prefix 训练最大前缀 `D`、完整 Horizon `H` 和执行窗口 `s`，在线实际 overlap 上限为 `d_max=min(D, s-1, H-s)`，并按每次策略请求的 measured latency 取`d=min(ceil(latency_ms * model_hz / 1000), d_max)`；零延迟跳过空 subchunk。H50、`D=10`、默认 `s=25`得到 `d_max=10`。training-free 默认最多使用 5 个 prefix step，可用 `--rtc-max-prefix-steps` 覆盖。这个模式只传给
Client/Eval；Server、Inference YAML、Model/Data YAML 和 Robot YAML 都不增加 RTC 开关。每步结果会记录 `rtc_inference_ms`、`rtc_model_hz`、`rtc_measured_delay_steps` 和`rtc_scheduled_delay_steps`，便于复核实际调度延迟与训练 prefix 上限的关系。

<a id="rtc-diagnostics"></a>

### RTC 诊断图

Client 启用 `--dashboard` 后，RTC 面板按动作维度叠加上一轮与当前完整预测、实际送入模型的
committed prefix，并标出请求执行窗口和延迟。横轴是相对当前 chunk 的模型步；预测和窗口不代表 worker最终发布的命令。面板中的执行状态只说明本轮 apply 调用是否返回，不能据此认定整个预测 chunk 已执行。

运行后可从单个 `client_result.json` 或包含多个回合的输出目录导出 PNG/PDF：

```bash
uv sync --group eval
enactive tool run eval/plot_rtc_diagnostics.py -- \
  --input outputs/deploy/pi05_trained_rtc \
  --output outputs/deploy/pi05_trained_rtc/rtc_diagnostics
```

输出包括完整预测衔接图、逐关节反馈位置与带符号的差分估算速度图，以及记录缺失数据和限制的`summary.json`。反馈图使用独立的相对反馈时间轴；没有最终发布目标记录时不计算真实 tracking error。当前 Cobot 同步执行和 RTC 首段也采集反馈，但只观测模式、执行失败或旧产物可能缺失反馈。字段与旧产物处理见[仿真接入](simulator.md#rtc-diagnostic-artifacts)。

<a id="request-timing"></a>

## 跨机器请求耗时

在 `enactive online server` 和 `enactive online client` 的启动环境中分别设置 `ENACTIVE_PROFILE=1`（默认关闭）。
只开启 Client 时也能看到客户端计时。Server 开启后，`POST /act` 的 `X-Enactive-Profile` 响应头提供 HTTP 聚合计时，
JSON 对象响应的 `_profile.server_events` 提供请求内 span。`X-Enactive-Profile-Id` 将一次 HTTP 尝试与服务端计时关联。
重试使用新 attempt ID，沿用 canonical request ID、请求序号与原始 payload。跨步或跨 Client 查找记录时，可使用已有的
`client_session_id`、`assignment_id`、`env_id` 和 `episode_id`。

`client_result.json` 的 `steps[*].profile` 记录首轮观察采集、请求准备、完整策略调用（含透明重规划和重试）、动作分支执行、
以及可选的动作后快照和观察耗时。`http_attempts` 按发生顺序保存各次 HTTP 尝试的 ID、序列化与响应解码耗时、可用的 body 字节数、
HTTP 状态或错误类型。复用序列化 body 的重试记录 `serialize_ms=0`。`http_wall_ms` 从客户端发起 HTTP 到读完响应，
序列化和 JSON 解码分别计时。连接失败或断连时可能只有一端的记录。Server 在 INFO 级别以 `PROFILE_HTTP_ERROR` 记录请求 ID、错误类型和已完成的 span。

`server_to_headers_ms` 覆盖从进入 ASGI 中间件到输出响应头的时间。`server_body_receive_ms` 累计等待 ASGI request body 消息的耗时，
会受服务端缓冲与调度影响。`response_encode_dispatch_ms` 覆盖 handler 返回后的框架编码和调度。两端都使用本机单调时钟，
只比较持续时间。以下差值保留符号，混合了传输、缓冲与客户端开销，适合排查延迟来源。

```text
non_server_residual_ms = http_wall_ms - server_to_headers_ms
server_processing_ms = server_to_headers_ms - server_body_receive_ms
transport_and_client_residual_ms = http_wall_ms - server_processing_ms
```

操控 handler 还记录模型推理、planner API 尝试与重试等待、本地工具及 SAM3 等 span。
`elapsed_s` 是包含子 span 的 host wall time，GPU 操作按现有同步边界计时。关联后的报告应分别查看各层耗时，避免重复计入子 span。

## Dashboard 地址

使用上面的 SSH 反向转发时：

- 环境机/机器人本机：`http://127.0.0.1:8080/`
- 与环境机同网段的电脑：`http://<client-lan-ip>:8080/`
- GPU 机器本机：`http://127.0.0.1:18080/`

Dashboard 端口是否对局域网可见仍取决于 Client bind 地址、主机防火墙和网络策略；反向 SSH 只保证 GPU机器本地的 `18080` 入口。

## 重启与停止

干净重启时按 Server、网络通道、Client 的顺序启动。停止时先暂停/hold 真机并退出 Client，再关闭 SSH 通道，最后关闭 Server。Client 因安全错误暂停时，应保留进程和 dashboard，排除真实原因后从最新 observation 继续；不能通过循环重启绕过限位、tracking error 或 controller 连接检查。

AGX Cobot 的 ROS topic、双臂 action contract、安全裁剪和回合重置细节见[仿真接入](simulator.md#agx-cobot)。

## Cobot RLT 操作员网关

如需连续原始录制与回合内主臂接管，同一个 online client 提供 `--collect-rollout --human-intervention --action-chunking sync`。标定后的机器人配置、采集服务与控制代次合同见[人工接管与 Rollout 采集](human_intervention.md)。这种直连控制工作流独立于外部拥有的 `cobot.sync` 控制器；两者均复用现有的 Cobot worker 与策略接口。

Cobot 真机的**在线** RLT 作业通过常驻网关与现有 ROS worker 交互。离线 Actor-Critic 不连接此网关，其他在线后端也不继承它的标定。使用 Cobot 网关时，在机器人主机上提供实测的主臂到机器人标定报告：

```bash
.venv/bin/python scripts/entrypoints/realworld/agx_cobot_rlt_gateway.py \
  --config scripts/configs/robots/agx_cobot__cobot_magic_2.yaml \
  --calibration <master_to_puppet_report.json>
```

网关默认绑定 `127.0.0.1:18081`，启动时关闭运动。真机训练还必须同时满足：传入 `--enable-motion`、已声明操作员会话、驱动使能确认成功以及存在活跃 episode。机器人 YAML 负责控制器 topic、关节限位、速率限制和跟踪检查；其 `joint_confirm_enable_service_topics` 将每条启用臂映射到对应的驱动确认服务，确认失败会保持运动吊销状态。标定执行要求 `command_offsets` 为零，以确保偏移量只应用一次；当配置了 `control.master_calibration` 时，共享机器人配置校验会在网关或标准 client 启动 worker 前强制执行该检查。

RL worker 在采集转移数据前会核对网关协议、机器人配置摘要和标定摘要。网关同一时刻只允许一个会话拥有者，利用 episode ID 与 request ID 拒绝过期命令，并对重复的已接受动作返回缓存回执。回执记录实际发布的机器人目标以及转换回主臂动作空间的实测反馈。执行反馈缺失或格式错误会使当前 episode 报错，绝不写入 replay 转移；不明确的传输故障会停止采集，不再发送新的物理命令。

Dashboard 通过同一网关生命周期暴露操作员成功、失败、丢弃、hold 和重置操作。丢失会话心跳会自动 hold 机器人并吊销运动权限；释放会话前必须处于 hold 状态。重置过程通过现有的关节执行器及其限位插值回位；无论是重置还是训练都不会绕过 ROS worker 的执行检查。actor、replay 与重启合同见[在线 RL](../training/online_rl.md)。

每个 dashboard 进程都会发布一个流实例 ID（stream-instance ID）。当该 ID 变化时，浏览器帧游标会自动重置，因此重启后重新连接无需等待新进程追上旧帧号。观察者可以观看画面，但不能调用操作员控制接口。

### 显式关节动作坐标系

规范操控响应根据 checkpoint 动作元数据声明 `action_reference_frame`。常规机器人坐标系策略使用 `robot`；导入的 RLT actor 可保留 `master`。Cobot client 仅在机器人 YAML 中配置了 `control.master_calibration`（采用与 RLT 网关相同的标定报告 schema）时才接受 `master` 目标；相对标定路径相对于机器人 YAML 所在目录解析。坐标转换在现有的启用臂、位置与运动限位检查之前执行一次。坐标系缺失/非法或缺少必需标定都会阻止执行；`robot` 目标绝不会被重复标定。`master` 坐标系策略使用同步 chunk。详见[RLT 部署](../training/rlt.md#deploying-an-exported-actor)。
