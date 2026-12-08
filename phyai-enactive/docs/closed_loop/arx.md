# ARX X5 与 AC One

`arx` backend 通过现有 `enactive online client` 接入双臂 X5 / AC One，复用 canonical observation、统一 `/act` 服务、Dashboard、动作分片和训练数据 adapter。机器人侧独立 ROS2 worker 只执行环境 I/O，不加载模型；GPU 环境不需要安装 ROS 或厂商 SDK。

## 硬件与配置

支持两台 X5 执行臂，每臂六关节和原厂夹爪，三路 RGB 相机。物理向量固定为：

```text
[left joint1..joint6, left gripper, right joint1..joint6, right gripper]
```

全部 14 维保留官方反馈和命令中的原始弧度，包括夹爪电机位置；不转换成夹爪宽度，不添加隐式 offset。两侧反馈始终都需要，`control.enabled_arms` 只选择允许发布命令的执行臂。适配器从 `RobotStatus` 接口确定每臂关节顺序。`enactive_arx_v1` 旧配置中的 `ros.joint_names` 若存在，必须匹配该顺序。

| Enactive robot YAML | ROS 命令接口 | 夹爪版本 | 模型时步 |
|---|---|---|---|
| `arx__x5_2023_bimanual.yaml` | `joint_control_v1` | `arm_end_type=0` | 30 Hz |
| `arx__x5_2025_bimanual.yaml` | `joint_control_v1` | `arm_end_type=2` | 30 Hz |
| `arx__ac_one.yaml` | `remote_slave` | `arm_end_type=2`，位置控制 | 默认 30 Hz，按数据设置 |

配置位于 `scripts/configs/robots/`。AC One 官方 `v2_joint_control.launch.py` 实际选择 `remote_slave`，不要根据 launch 文件名使用 X5 的 `joint_control_v1` 配置。将模板复制为本机 robot YAML 后，按训练数据的真实 FPS 将 `control.model_hz` 设为 15 或 30；不复制仅频率不同的仓库配置，也不能只为提高推理频率改变模型时步。R5、X7、A5、底盘、升降平台、灵巧手和 ARX5_beta Python SDK 不在此接口范围。

复制所选模板到本机配置，例如 `outputs/deploy/arx_robot.yaml`，按安装填写：

- `ros.setup_script`、`ros.overlay_setup_scripts`、`ros.worker_python`：ROS 环境、厂商 workspace 的
  `install/setup.bash` 和可导入 ROS 消息的 Python。模板不假定厂商源码安装在用户主目录。
- `ros.image_topics`、左右臂反馈/命令 topics、ROS domain：与运行中的驱动一致；各组 topic 必须不同。
- `control.model_hz`、`control.publish_hz`、`control.enabled_arms`：动作时步、插值发布上限和执行臂。
- AC One 的 `startup.ready_position`、`startup.policy_position`：本机准备姿态与策略起始姿态。
  模板来自官方示例，是否适合当前安装由实际机器人布局决定。

驱动和相机独立启动；Enactive 不 bring-up ARX 控制器。通用 X5 可将`arx_driver__x5_2023_bimanual.yaml` 或 `arx_driver__x5_2025_bimanual.yaml` 传给官方 `X5Controller`，分别使用 `/arm_l` 和 `/arm_r` 节点，并核对 `can1/can3` 与实际接线。这些 `arx_driver__...` 文件是厂商 ROS 参数，不能传给 Enactive 的 `--env-config`。部署前可离线调用 `validate_arx_driver_wiring(load_arx_config(robot_yaml), driver_yaml)`，两个函数均来自`enactive.runtime.simulator.arx`。它按厂商文件中的全限定节点名解析反馈和命令 topic，并校验两侧的`arm_control_type` 和 `arm_end_type`。检查使用 ROS remap 前的名称，适用于命名节点的 X5 `joint_control_v1` 参数文件。
AC One 使用已安装官方包的 `v2_joint_control.launch.py`，配置为 `remote_slave`、`arm_end_type=2`、`catch_control_mode=0`；相机单独运行，不同时启动官方 ACT 策略或遥操作命令发布器。

## 统一部署入口

GPU 机器启动匹配该机器人数据的自包含 checkpoint：

```bash
enactive ckpt validate /path/to/arx_checkpoint
enactive online server /path/to/arx_checkpoint --port 9998 --cuda 0
```

服务器、网络通道、客户端各自拥有独立生命周期，完整说明见[在线部署](deployment.md)。需要 SSH 转发时在机器人终端运行所有 backend 共用的入口：

```bash
ENACTIVE_POLICY_SSH_TARGET=<gpu-user>@<gpu-host> \
  scripts/entrypoints/realworld/start_policy_tunnel.sh
```

客户端默认允许运动。以下命令用 `--disable-motion` 只观测三路图像、14 维反馈和策略输出：

```bash
enactive online client --backend arx \
  --env-config outputs/deploy/arx_robot.yaml \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" \
  --episodes 1 --max-act-calls 10000 --dashboard \
  --disable-motion --action-chunking sync \
  --output outputs/deploy/arx_observe
```

运行策略时移除 `--disable-motion`，并换用新的输出目录。运动开关只属于本次 Client，不写入 robot YAML 或 checkpoint。只观测模式不发送准备姿态，也不要求点击使能按钮；外部厂商驱动的硬件初始化仍由该驱动负责。

AC One 在 Dashboard 中的准备流程为：

1. 点击“机械臂使能”，发送 `startup.ready_position`，完成后保持等待。
2. 输入指令并点击“发送并开始”（RUN），发送 `startup.policy_position`，刷新观测后开始策略请求。
3. 暂停/继续不重复准备；再次点击“重新进入使能位姿”会暂停策略，下一次 RUN 重新发送起始姿态。

无 Dashboard 时，首次策略请求前依次发送准备和起始姿态；无 `startup` 配置的通用 X5 不增加这两段动作。每段从最新反馈开始，按 `startup.transition_s` 线性插值。**界面的“已发送”只表示命令发送完成，不证明机械臂已经到位**；该适配层不检查跟踪收敛。准备失败进入共享错误处理和线程收尾流程。

切换 Cobot 时只改变 backend、robot YAML 和对应 checkpoint。即使两者都输出 14 维，夹爪单位、关节顺序及 normalization 也不同，不能据此互换权重。

## 动作执行与 RTC

ARX 直接发送物理位置目标；适配层校验消息协议、维度、有限数值和时间步，不裁剪关节/夹爪范围，不设置首步幅度、每步增量或跟踪误差阈值。`safety`、`ros.max_sensor_age_s`、`ros.max_sensor_skew_s`均不是有效配置字段，传入会报错，不接受忽略字段的兼容模式。

- 观测读取已接收到的最新三相机和双臂反馈；`observation_timeout_s` 用于等待首次所需输入，
  不保证不同传感器同步或后续反馈新鲜度。
- `publish_hz` 必须不低于 `model_hz`。每个模型时步均匀插入 `floor(publish_hz/model_hz)` 个子步；
  200/30 对应实际 180 次发布/秒，保留 1/30 秒模型时步。执行不等待关节追上目标。
- STOP、正常关闭和策略错误处理会请求保持最新已收到的反馈位置。保持命令发送失败会报告错误；
  发送成功也不证明反馈新鲜或机器人实际保持到位。
- Dashboard 复位按 `startup.transition_s` 返回保存的起始反馈姿态：通用 X5 使用首次观测，
  AC One 完成准备流程后更新为当时的反馈姿态；不调用厂商 `GO_HOME`。
- 未启用臂不发布目标，其 committed action 使用反馈位置，避免给模型反馈未执行的臂目标。

RTC 复用 `commit_action_slice()` / `execute_committed_action_slice()`：同一份已提交动作同时用于执行、产物记录和下一次模型 prefix。可用当前统一参数显式选择：

```text
--action-chunking rtc --rtc-strategy trained-prefix
--action-chunking rtc --rtc-strategy training-free --rtc-max-prefix-steps 5
```

第一种需要训练过 prefix 的 checkpoint，第二种需要模型与 handler 支持推理期 guidance。默认 `auto/auto` 根据能力交集协商；同步基线使用 `--action-chunking sync`。完整协商与执行窗口见[统一动作计划](simulator.md#action-plan)。RTC 反馈记录明确左右臂时间戳与全部关节的 `rad` 单位。
ARX 不提供三维骨架，Dashboard 保留相机、动作和关节反馈展示。

## 在线 RLT 的 ARX 执行器 {#stage-2-executor}

本节只适用于需要 ARX 真机执行的在线作业。用录制轨迹做 Stage 1 或离线 Actor-Critic 都不需要这项服务。离线准备用冻结特征策略、匹配的 Data、区间标注和 Runtime；拟合时复用 Stage 1 的完整 Model，只用缓存训练其中的 `rlt_head`。[训练分工](../training/rlt.md#rlt-config-ownership)

ARX 在线作业用 `model.model_path` 指向冻结的 Stage 1 checkpoint，用 `model.config` 指向对应的完整 Model。仓库的两份 ARX 作业都选 `pi05-rlt`。Actor 的输出激活和探索标准差由 `model.rlt_head.actor` 决定。`env.arx.action_encoding` 提供关节增量标度和夹爪弧度范围，执行器据此核对物理动作合同。[在线 episode 配置与旧作业迁移](../training/rlt.md#episode-action-config)

在现有 `enactive online client --backend arx` 上配置 `--dashboard`、
`--rlt-executor-token-file <token-file>` 和明确的 `--action-execute-horizon`。
启用后 Dashboard 监听本机回环地址，RLT 环境使用同一进程内的 ARX 客户端和 ROS worker。
训练机通过受信任的转发访问回环端口，训练配置的执行长度、机器人 profile 和运动模式须与执行器一致。
令牌文件使用 32–256 个 URL 安全字符，由部署方在工作区外配置。

普通推理暂停并退到动作边界后，训练会话才可租用执行器。机械臂沿用工作台已有的使能流程。
Stage 2 交接先获取当前位置和新鲜观测。控制权变化、租约过期或操作员停止都会关闭后续发布。
结束回执必须与实际执行回执和新鲜的五路传感器观测配对。
分阶段采集还使用执行器返回的已提交前缀、中间观测和插入结束回执。人工接管时，执行器撤销旧的前缀，
接回后使用新的控制代数；保留的拖动数据由训练机在独立录制服务完成转换后读取。

启用独立纠偏录制时，站点 robot YAML 需在顶层 `teaching` 段声明与现有驱动相符的 `interface`。
`joy` 使用驱动的教学控制接口，`controller_services` 使用 `controller_nodes.left` 和 `controller_nodes.right`
中配置的控制器。配方需要双臂反馈、启用的双臂和 30 Hz 模型时步。
训练配置、模拟验证与回放合同见 [RLT 训练](../training/rlt.md#stage-2-arx-operator-episodes)。

## 数据与训练

复用 `scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml`，不新增模型家族或 Trainer。设置 `ENACTIVE_ARX_DATASET` 指向转换后的 LeRobot v3 数据；模板本身不包含采集数据，也不是原始 ARX 转换器。图像 feature 映射按实际数据填写，canonical 名称保持 `base / left_wrist / right_wrist`。

`observation.state` 是当前反馈，`action` 是发送给执行臂的绝对位置目标。`meta/info.json` 应记录准确的
FPS、shape、维度名称和机器人版本。模板的 `chunk_anchor` 仅将十二个手臂关节相对当前状态编码，两个夹爪保持绝对目标；写入原始 action 时不要提前再做一次差分。重新计算本数据统计，不复用 Cobot normalization，也不混用不同夹爪版本的原始位置分布。

训练使用现有 layerwise/action-flow model 与 joint-position runtime。例如：

```bash
export ENACTIVE_ARX_DATASET=/path/to/arx_lerobot_v3

enactive train \
  --model-config pi05 \
  --data-config scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml \
  --runtime scripts/configs/runtime/vla__pi05_joint_position.yaml \
  --accelerate fsdp-limit-all-gathers-g2 \
  --init /path/to/compatible_h50_initialization \
  --output outputs/train/arx_joint_position \
  --dry-run --print-cmd
```

初始化 checkpoint 必须与 H50、动作语义和输入 recipe 匹配；上述两卡 topology 仅为示例，按实际资源选择。先核对 dry-run 再移除参数启动；全局 batch、训练轮数和 trained-prefix RTC 都用现有 Runtime/CLI override，不复制按机器、日期或实验轮次命名的配置。完整合同见[Pi0.5 微调](../training/pi05_finetuning.md)。

### 可选 AC One 夹爪重标

对于负弧度张开、0 闭合的 AC One 双臂数据，可生成独立重标副本：

```bash
enactive tool run data/relabel_arx_gripper_closure.py -- \
  --source /path/to/ac_one_lerobot_v3 \
  --output /path/to/ac_one_gripper_relabelled
```

工具根据夹爪位置曲线推断持握区间，将动作的第 6、13 维改为闭合目标；保留观测、非夹爪动作及释放阶段，并更新数据统计。它修改位置标签，不估计夹力，也不证明抓握成功。使用重标数据需重新训练并评估；不能把该启发式直接用于符号、单位或布局不同的机器人。

## 来源与验证范围

ROS 字段依据固定版本的 [ARX_X5](https://github.com/ARXroboticsX/ARX_X5/tree/c78328785ea23a81d908e1dcc551eca992f2f1e9)及 [ROS2_AC-one_Play](https://github.com/ARXroboticsX/ROS2_AC-one_Play/tree/aa8da649cb37d00d206e740a9b12352382eb9807)。`JointControl.joint_pos` 长度为 8，X5 使用前七个物理值并补零；`RobotStatus.joint_pos` 为七维。
AC One 的 `remote_slave` 命令和反馈都用七维 `RobotStatus`；不调用厂商 SDK 安装脚本。

软件回归覆盖 fake worker、模拟 ROS 消息、当前 client 生命周期、RTC 提交与执行、数据往返和重标。**尚未完成 ARX / AC One 实机验收**，不能将软件测试通过解释为控制性能、抓握成功率或硬件到位验证。
