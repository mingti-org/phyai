# 原生操控环境

所有环境均使用 `enactive online client` 与规范的 Enactive HTTP policy server。图像顺序、本体感知编码和动作解码由 checkpoint 负责；原生环境适配器不加载外部学习策略，也不启动第二个模型服务。

`enactive/runtime/simulator/manipulation.py` 负责共享的 episode、action-prefix、primitive 和渲染生命周期。后端工厂通过各自的名称与 profile 注册表组合出一个具体的 `ManipulationSimulatorClient`。`mujoco` 通过其 profile 注册表选择 `libero` 或 `robocasa`；`robotwin`、`behavior` 和 `spacesim` 各自声明其 profile。原生 LIBERO、RoboCasa 和 RoboTwin worker 共用 `NativeWorkerProcess`，并使用显式隔离的 Python 解释器。它们的仿真器 SDK 与资产需要单独安装；选择对应 profile 不会自动安装或修改这些环境。

| 后端 / profile | 原生动作 | 必需的环境选择参数 | 几何坐标系 |
| --- | --- | --- | --- |
| `mujoco` / `libero` | 7D 原生机械臂/控制器动作 | `--env-config`（suite）、`--env-variant standard` 或 `pro` | 已标定 MuJoCo 世界坐标系 |
| `mujoco` / `robocasa` | 按下文顺序排列的 12D Gym 动作 | `--env-config`（task）、`--env-variant pretrain`、`target`、`all` 或 `none` | 已标定 MuJoCo 世界坐标系 |
| `robotwin` | 14D：左臂关节 0–5、左归一化夹爪、右臂关节 0–5、右归一化夹爪 | `--env-config`（task）、`--env-variant`（原生任务配置） | SAPIEN 世界坐标系 |
| `behavior` | 23D：底盘速度、躯干关节、左臂/夹爪、右臂/夹爪 | `--env-config`（评测桥接 YAML） | 观测局部机器人基座坐标系 |
| `spacesim` | 会话声明的绝对关节目标、伸缩轴与归一化夹爪 | `--env-config`（远程 JSON/YAML） | SpaceSim 机器人坐标系与配对相机 |

RoboCasa 的扁平化动作包含末端位置（3）、旋转（3）、夹爪闭合（1）、底盘运动（4）和控制模式（1）。原生 worker 将这些字段映射到已安装的 Gym 动作空间，并在执行前校验每一步动作。这是一项环境合同；面向其他动作布局的现有 checkpoint 不能通过重新打标来复用它。原生解析原语包括机械臂、夹爪、`move_base` 和 `navigate_to` 控制。

RoboTwin 需要已安装的 `robotwin.envs.vector_env.VectorEnv` API 以及匹配的 `task_config/<variant>.yml`。命名视角为 `head`、`left_wrist` 和 `right_wrist`；RGB 保持原样，原生毫米深度转换为米，OpenGL 相机位姿转换为像素深度反投影约定。其夹爪反馈显式采用归一化值，不按米解释。

```bash
enactive online client --backend mujoco --env-profile robocasa \
  --env-config PickPlaceCounterToCabinet --env-variant target \
  --env-root /path/to/robocasa --env-python /path/to/robocasa-env/bin/python \
  --server-url http://127.0.0.1:9998/act --episodes 1 --output outputs/robocasa

enactive online client --backend robotwin \
  --env-config click_bell --env-variant demo_clean \
  --env-root /path/to/RoboTwin --env-python /path/to/robotwin-env/bin/python \
  --server-url http://127.0.0.1:9998/act --episodes 1 --output outputs/robotwin
```

新增的 RoboCasa、RoboTwin 和 BEHAVIOR profile 当前均声明采用同步 chunk 执行。它们执行 server 选定的前缀并保留原生完成回执。由于原生环境可能提前终止并打断执行前缀，这些 profile 暂不对外声明 RTC 能力。LIBERO 保留其现有的 RTC 能力。

## BEHAVIOR 评测桥接

官方评测器负责发起 WebSocket 观测/动作交互。已注册的 `behavior` 后端将该传输协议转换为同一套规范 client 生命周期。重置标记用于划定 episode 边界；在执行前缀期间收到重置标记会立即中断当前前缀，避免将下一个 episode 的状态误读为旧反馈。特权任务评分归官方评测器所有。策略仅接收 RGB-D、标定参数、机器人本体感知和配置的指令文本；桥接层无法获取仿真器成功判定，且不得从 planner STOP 推断任务成功。

```yaml
# behavior.yaml
host: 127.0.0.1
port: 8000
instruction: "Move the object to the requested location."
robot_name: robot_r1
# Optional arm IK: paths are relative to --env-root. Link names must match URDF.
urdf: models/r1pro/urdf/r1pro.urdf
eef_links:
  left: left_eef_link
  right: right_eef_link
```

```bash
enactive online client --backend behavior --env-config behavior.yaml \
  --env-root /path/to/omnigibson-robot-assets --episodes 1 \
  --server-url http://127.0.0.1:9998/act --output outputs/behavior
```

将官方评测器连接到上述配置的 WebSocket 端点。仅当显式指定的 URDF 与末端执行器 link 成功加载时，才会声明机械臂 IK 能力；夹爪原语使用原生公开的手指反馈。23D 原生动作保留了底盘速度，但 BEHAVIOR 不声明绝对底盘导航能力，因为其观测不提供全局底盘里程计。每一帧机器人基座坐标系下的深度图都带有观测身份，底盘一旦移动即令此前的几何信息失效。

## 显式机器人状态与 Cobot 笛卡尔控制

Planner 输入使用 `eef_poses[arm]`，包含 `position_xyz`、`quaternion_xyzw`、`frame`，以及在可测量时提供的 `gripper_opening_m`。`geometry_frame`、有序的 `proprio_schema` 和 `manipulation_capabilities.arms` 共同声明原生合同。关节本体感知绝不会被解释为末端执行器 XYZ 向量。`primitive_parameters` 列出对通用工具加以约束时的精确可接受原生参数。不支持的参数会在运动前直接报错；多臂原语必须显式指定机械臂。Grounding ID 仅作为结果上下文保留。

`gripper_command` 显式声明原生开合符号：LIBERO 和 RoboCasa 使用开=-1、合=+1；BEHAVIOR 使用开=+1、合=-1。RoboTwin 和 Cobot 不声明独立的夹爪原语。`grasp_macros` 仅对 LIBERO 经过验证的 7D OSC 动作合同为 true。RoboCasa 的 12D 动作及其他原生布局在不使用 7D 抓取变换的前提下支持各自声明的原语和 checkpoint 动作。

Cobot 在固定的 `cobot_base` 坐标系下，为显式启用的机械臂支持 `move_to`、`move_pose`、`rotate_wrist` 和 `rotate_pitch`。共享的 `robot_kinematics.py` 提供与实时几何及相机安装链一致的标定 FK 和有界 IK。现有的 ROS 关节执行器仍是唯一的运动发布者：硬件授权、实时反馈、禁用臂保持、位置/偏移限位、速率限制和跟踪检查均适用于每一个增量目标。执行回执同时保留请求目标与实际执行目标。原语拥有有限步数预算；不可达目标或耗尽预算均报告失败，不会误报为收敛。

2026-10-10 的集成检查验证了数学 FK/IK、原生几何转换、本地真实 BEHAVIOR WebSocket 交互、前缀/重置合同以及共享 client 回归测试。这些检查不能证明 RoboTwin/RoboCasa/OmniGibson 的原生基准成功率或真机 Cobot 笛卡尔控制表现，后者分别需要对应的 SDK/资产或受监护的实体机器人硬件来验证。

## SpaceSim 远程平台 { #spacesim-remote-platform }

`--backend spacesim` 将 `SpaceSimEnvironmentProfile` 组合进其他操控 profile 共用的 `ManipulationSimulatorClient`。它通过带认证的 HTTP 与内存 cookie jar 连接到现有平台。平台拥有物理仿真、配对采集、录制和物理任务成功判定；client 使用规范的 Enactive `/act` 服务进行策略推理。

复制 `scripts/configs/simulators/spacesim__remote.yaml` 并将 `base_url` 设为运行中的平台地址。`--env-config` 接受 JSON/YAML 文件或内联 JSON 对象。启动前在进程环境变量中设置 `SPACESIM_USERNAME` 和 `SPACESIM_PASSWORD`；也可通过 `username_env` 和 `password_env` 指定其他变量名。凭据不得写入配置文件、CLI 参数或报告中。

```bash
enactive online client --backend spacesim \
  --env-config scripts/configs/simulators/spacesim__remote.yaml \
  --server-url http://127.0.0.1:9998/act \
  --episodes 1 --action-chunking sync --action-execute-horizon 1 \
  --env-max-steps 100 --output outputs/spacesim
```

SpaceSim 按当前场景声明策略控制合同。选择支持策略会话的场景后，使用匹配的 checkpoint。

| 操作星 | 状态与动作 | 同步相机 |
| --- | --- | --- |
| `sarm_service`（SARM 单操作臂） | 7D，单臂关节与夹爪 | 全景、操作臂腕部 |
| `dual_service`（双操作臂） | 14D，依次为左臂、右臂的关节与夹爪 | 全景、左腕、右腕 |
| `capture26_service`（Capture26 双臂） | 15D，捕获臂关节、`axial_m`、捕获夹爪、操作臂关节、操作夹爪 | 全景、捕获臂腕部、操作臂腕部 |

首次推理前，策略服务用 checkpoint 的 `vla_metadata.json` 校验状态与动作轴序、单位，以及同步相机视角和采集周期。轴名中的 `_rad`、`_m` 和 `_normalized` 分别表示弧度、米和归一化量。会话创建或重置返回 HTTP 409 时，检查当前场景是否启用了策略控制，以及是否已有脚本或录制持有控制权。

| 配置字段 | 含义 |
| --- | --- |
| `base_url` | 现有平台的 HTTP(S) 源地址；不得包含内嵌凭据、查询参数或片段 |
| `instruction` | 必填，最多 4096 字符，传递给平台及规范观测 |
| `task_name` | 默认 `drawer_cycle`。填写当前场景支持的任务标识，例如 `benchmark/aviation_bolt_insert`，由平台校验。无需指定物理成功判据时可留空 |
| `robot_id` | 可选的预期操作星资产 ID。示例配置使用 `sarm_service`，切换构型时设置对应值 |
| `username_env`、`password_env` | 凭据环境变量名，默认为 `SPACESIM_USERNAME` / `SPACESIM_PASSWORD` |
| `timeout_s` | 有限的环境 HTTP 超时（秒），默认 120（包含原生场景重置）；与策略 `/act` 的 CLI `--timeout` 分开 |
| `idle_timeout_s` | 等待动作请求之间的最大墙钟时间，范围 10–3600 秒，默认 180；等待期间物理仿真保持暂停 |
| `finalization_timeout_s` | DELETE/录制收尾超时，默认 720 秒；reset 会将该预算叠加到 `timeout_s` 上，因为它同时需要完成上一次录制 |
| `max_steps` | 物理动作行预算，范围 1–100000，默认 10000。`--env-max-steps` 可覆盖该值 |
| `record` | 布尔值，默认 false；设为 true 时请求平台侧执行 episode 录制 |

多个 episode 在同一控制会话内对**当前场景**重复执行确定性重置。平台必须事先选中目标场景。平台不支持随机种子随机化：`--env-seed` 不生效，且诊断信息会显式报告 `seed_randomization_supported=false`。`--episodes -1` 按 `--trials-per-task` 重复执行；否则 episode 数量以该试次数为上限。Dashboard 的回合重置使用相同的远程重置合同，并在配置的试次间循环（包括单试次运行）。在已完成的 episode 之后输入新指令时，会先重置环境再更新指令与 episode 身份；重置失败时会报错且不接受该变更。`--env-root` 和 `--env-python` 不会启动本地仿真器。由于原生配对相机分辨率保持原样，非零的 `--env-perception-resolution` 和 `--env-variant` 会被拒绝。

### 远程环境协议

所有环境端点均使用 `POST /api/auth/login`（请求体 `{username, password}`）返回的 cookie。客户端从 `base_url` 生成 `Origin` 请求头。SpaceSim 启用 Origin 白名单时，把 `base_url` 设为白名单允许的源地址。登录与写操作请求遵循单次发送规则，并禁用重定向。

- `POST /api/policy/sessions`：`{instruction, task_name, reset: true, record, max_steps, idle_timeout_s}`。
- `POST /api/policy/sessions/{id}/step`：`{request_id, expected_observation, actions}`。`request_id` 为全新 UUID。`expected_observation` 原样回传上一帧的三个字符串身份字段。`render_frame_id` 和 `sim_time_ns` 使用十进制数字字符串。每个请求最多执行 100 行，`--action-execute-horizon` 也受此上限约束。绝对动作目标按会话声明的顺序排列，归一化夹爪开度范围为 `[0, 1]`。
- `POST /api/policy/sessions/{id}/reset`：`{}`；重置当前场景并保留同一会话的所有权。
- `DELETE /api/policy/sessions/{id}`：释放控制权及采集/录制租约。需在 `finally` 中调用 `client.close()`，共享部署循环已自动执行该操作。服务端最多保留 64 条自有会话关闭回执，防止重试误停新会话。

创建、重置与步进响应均包含 `session_id`、`observation`、`success`、`done`、累计整数 `action_steps`、整数 `period_ns`，以及 `joint_contract`。合同版本为 `1`，包含 `robot_id`、有序的 `state_axes` 和 `action_axes`（每轴含 `name` 与 `unit`）、`cameras`（标准视角到原生相机 ID 的映射）和 `period_ns`。客户端校验会话中的合同一致，动作元数据为 `joint_position` / `absolute_target`，`action_dim` 与 `action_axes` 的长度一致。创建和重置返回零动作步数，且 `success=false`、`done=false`。步进响应包含执行回执。

```json
{
  "execution": {
    "executed_steps": 1,
    "requested_actions": [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
    "applied_actions": [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
    "action_limited": true
  }
}
```

`requested_actions` 原样回显提交的完整 chunk。`applied_actions` 为每个已执行行记录一条实际伺服目标。回执可明确声明只执行了前缀。客户端校验两个数组、夹爪范围、步数计数和仿真耗时。执行目标变化时须返回 `action_limited=true`。累计步数增加 `executed_steps`，仿真时间增加该步数乘以 `period_ns`。运行时直接执行关节目标，并在等待下一次请求期间暂停物理仿真。该 profile 使用同步执行。

观测包含按 `state_axes` 排列的 `state`、`instruction`、`task_success`、显式 `success_available` 以及三个字符串身份字段。合同声明的每路 `images` 包含 `camera_id`、`encoding`（`jpeg` 或 `png`）、base64 `data`、整数 `width` 和整数 `height`。服务端提供来自同一配对快照的图像，可选的逐图身份字段必须与外层观测匹配。

各视角转换为连续的 `uint8` RGB `rgb_views`，`rgb` 使用基座视角。`state` 转为连续的 `float32` `proprio_state`，`proprio_schema` 保留原有轴序，标准操控字段 `state_xyzyaw` 为零。`observation.applied_action` 与回执中最终的实际伺服目标一致，缺省时从已确认的回执获取。实际目标和实测状态各自记录。规范的 `timestamp_s` 由 `sim_time_ns` 换算，供视觉历史按物理时间采样。精确的纳秒字符串身份贯穿观测与后续 `expected_observation` 请求。

下一条规范观测包含上一次的 `execution` 回执和 `applied_action`。调试回执与保存的 `client_result.json` → `termination_info.execution` 分别保留请求值与实际应用值。共享的逐次策略动作日志仍记录原始模型输出；实际执行结果必须从回执中读取。每次响应提供一帧最终配对基座图像，该端点不承诺为 chunk 中的每一行单独渲染图像。

客户端按会话轴单位将超界的归一化策略目标限制到 `[0, 1]`。发生限幅时，回执另外记录 `policy_requested_actions`。`requested_actions` 记录实际提交的目标，`applied_actions` 记录环境施加的目标。

只有物理环境能够确认任务成功。不可用的成功谓词显式保持为 `success_available=false` 与 `environment_success_available=false`，不得生成为 true 的成功标志。策略 STOP 不能制造成功。超时、过期快照、格式错误的回执和 HTTP 错误会使当前 episode 失败并尝试发送 `DELETE`，且不重放状态不确定的步进。若释放会话同样失败，原始异常会将该失败保留为 cause，释放状态保持未确认；调用 `close()` 可重试释放。若会话创建本身在收到 ID 前超时，client 无法寻址该未知会话，需由平台所有权/租约过期机制回收。

### 无头录制目标回放

在没有 checkpoint 的情况下，可使用诊断工具测试环境合同：

```bash
python tools/smoke/replay_spacesim.py \
  --env-config scripts/configs/simulators/spacesim__remote.yaml \
  --dataset-root /path/to/existing/lerobot-dataset --episode-index 0 \
  --max-steps 100 --chunk-size 1 --episodes 2 \
  --output outputs/spacesim-smoke/replay.json
```

工具从 LeRobot `meta/info.json` 与 Parquet `data/` 读取 50 Hz 录制目标、连续帧索引和有序动作轴。第一步执行前将动作轴名、单位和周期与会话声明逐项匹配。每次重复都复用同一会话重置。使用与录制匹配的场景和初态。JSON 报告记录 `requested_steps`、`executed_steps`、`all_targets_applied`、实际回执及物理成功可用性。执行或收尾失败时保留已确认回执，分别标记 `execution_complete` 和 `close_complete`，并以退出码 1 退出。

Windows 上的 SpaceSim client 可使用独立环境，安装 `navigation-client` 依赖组外加 `msgpack` 和 `av==12.3.0`；录制目标回放工具还需额外安装 `pyarrow`。本地启动方式为 `.venv/Scripts/python.exe -m cli online client ...`。该客户端环境不安装 CUDA 模型运行时，请与平台/Basilisk 解释器保持分离。即使运行时控制权已成功释放，录制收尾失败仍会由 `close()` 报告。
