# SpaceSim 双臂自由漂浮环境指南

SpaceSim 后端面向零重力双臂空间站抓捕场景（`configs/envs/spacesim_dual_floating.yaml`），通过 HTTP 会话驱动远端仿真器并以 50 Hz 发送 14D 双臂绝对末端目标位姿。

## 1. 坐标系与方向词约定

所有动作、位姿与相机外参均统一在 `cubesat_bus` 坐标系下，并与固定视角 `scene`（`spacecraft_overview`）对齐：

| 语义方向词 | `cubesat_bus` 向量 | 画面含义（`scene` 视角） |
|---|---|---|
| `forward` / `backward` | `[0, -1, 0]` / `[0, +1, 0]` | 远离相机向深空 / 靠近相机回船体 |
| `left` / `right` | `[+1, 0, 0]` / `[-1, 0, 0]` | 画面左侧（左臂侧）/ 画面右侧（右臂侧） |
| `up` / `down` | `[0, 0, +1]` / `[0, 0, -1]` | 上升 / 下降 |

方向词向量与 `camera_legend` 同处于 `configs/envs/spacesim_dual_floating.yaml`，确保文本说明与数值轴不会漂移。

## 2. 核心设计要点

- **双臂切换与状态隔离**：规划器在多臂模式下必须为每个子目标填写 `arm: left | right`；`Mission` 按臂维护 `_carry_by_arm`、`_since_grasp_by_arm` 与 `_holding_arms`，避免空闲臂开爪被误拦。
- **自由空间 RGB-D 深度定位**：无桌面平面（`has_table: false`），但在线策略观测由 SpaceSim 同源 MuJoCo EGL 实时附带 3 视角 16-bit 米制深度图（`has_depth: true`、`depth_png16`）。`locate()` 仅查询固定视角 `scene` 与当前激活臂腕部相机，直接从目标框内前景近表面深度反投影得到精确 3D 坐标（无深度图时自动回退至多视角三角化）。
- **单步捕获与标定地标搬运**：规划器将逼近与闭合合并为 `capture_<object>` 子目标，避免到位后重定位诱发贴脸跳变；回撤搬运不再对大背景工作台做 bbox 三角定位，而是通过 `configs/envs/spacesim_dual_floating.yaml` 中的 `landmarks`（`workbench_above_left/right`）向执行器提供当前激活臂到工作台安全上方的精确 3D 偏移。
- **50 Hz 轨迹插值与夹爪状态优化**：`SpaceSimDualAdapter` 将每个 `Step` 沿 `interpolate_poses(before, step.goal)` 插值为 50 Hz 14D 动作（默认每块 `max_chunk_steps=15`）；对有效位移/转角块（`>= 5 mm` 或 `>= 1.5°`）监测连续停滞早停；对已处于张开目标附近的 `gripper open` 直接跳过零步消耗，若开爪提前卡阻未达标则返回 `LIMITED` 供上层感知。
- **薄板抓握标定**：V3 无黄球双臂夹爪最大开度 `72.5 mm`，`gripper_empty_band_m=0.0025`（2.5 mm），支持识别薄型太阳翼/面板（如 4 mm）为已抓稳状态。

## 3. 快速运行

配置凭据与模型端点（参见 `configs/env.example`）：

```bash
export SARM_USERNAME="<spacesim-user>"
export SARM_PASSWORD="<spacesim-password>"
export QWEN_PLANNER_URL="http://127.0.0.1:8081/v1"
export QWEN_EXECUTOR_URL="http://127.0.0.1:8082/v1"
```

执行单次双臂任务并录制多视角回放：

```bash
python evals/run_mission.py \
  --env spacesim_dual_floating \
  --action-mode midlevel_ik \
  --spacesim-url http://127.0.0.1:8000 \
  --spacesim-episode <SOURCE_EPISODE_ID> \
  --max-control-steps 2500 \
  --record-dir evals/runs/spacesim-smoke/ep1 \
  --continuous-video \
  --out evals/runs/spacesim-smoke/ep1.json
```

任务结束后可使用回放服务检查输入图像、规划与多视角同步视频（参见 [docs/replay.md](replay.md)）。

## 4. 多 UE 并行评测（优先 4 路）

- **仿真侧多实例隔离**：在 SpaceSim 主机上使用 `server/tools/policy/runtime_worker.py` 为每个 worker 指定独立 `--root` 与 `--port-base`（如 `38000 / 38100 / 38200 / 38300`，每路占 5 个连续端口），自动隔离认证库、运行态与 UE overlay，并共享只读模型资产与 `DerivedDataCache`。
- **SGLang 会话天然隔离**：SpaceMind 通过无状态 OpenAI `/v1/chat/completions` 请求调用同一个 SGLang 端点；每个 episode 运行在独立的 `evals/run_mission.py` 子进程中维护各自上下文，SGLang 按请求隔离 KV cache 并通过 RadixAttention 复用公共系统提示词前缀。
- **并发目录写保护与 OOM 自动暂停**：
  - `evals/run_mission.py` 的 `_upsert_spacesim_catalog` 已采用 `fcntl.flock` + 原子写保护共享 `evaluation.json`，并在 `SPACEMIND_BATCH_STATUS_MANAGED=1` 下由批调度器统一维护 `evaluation-status.json`。
  - `evals/run_spacesim_parallel.py` 将任务队列分发到 `N` 个独立 UE 槽位，持续监测 SGLang 日志中的 OOM 特征；一旦触发 OOM，立即终止在跑子进程并以 `state="interrupted"` 暂停退出。
  - 多 UE 并行评测建议按显存规模设置并发 worker 数与 SGLang `max-running-requests` / `cuda-graph-max-bs`；如遇到 OOM，可降低 worker 并发并配合 `--skip-completed` 断点续跑。

## 5. 单臂插入控制器断点调试

单臂工作台可在 `evals/run_mission.py` 的原有运行参数后增加
`--contact-checkpoint <path>/contact.json`。首次进入孔口纠偏时，执行器保存控制器滤波器、
力传感器零点、视觉几何估计、搜索阶段、参考关节目标、夹爪监测基准和配置，然后结束本次 VLM 运行，
保留 SpaceSim 会话暂停。录制中的 `policy-steps.jsonl` 保存每批完整请求和实际执行回执。

继续下插使用同一个控制循环，不创建 VLM 客户端：

```bash
python evals/debug_controller.py <path>/contact.json \
  --credentials <credentials.json> \
  --out <new-output-directory> --max-steps 2000
```

调试目录中的 `controller-state.jsonl` 保存每个控制边界及结束时的完整控制器状态，
可逐项核对放行条件；`result.json` 保存终态和实际推进步数。
接触阶段变化时，还会保存 `phase-<累计步数>-<阶段>.json`，其中控制器状态与服务端物理断点对应
同一个控制边界。后续调试可直接恢复这些文件，从受阻附近继续，不必重复抓取和前段下插。
需要比较同一受载状态时，可加 `--pause-at-axial-load-n 8`：推进中的公共力传感器达到该值后，
保存 `load-ready.json` 并暂停。这是调试断点条件，不是插入控制器的力设定或成功阈值。
`evals/probe_contact_moment.py <load-ready.json> --credentials <credentials.json> --out <新目录>`
从同一断点分别执行基线、沿公共弯矩方向的 `+0.05°` 和 `-0.05°` 探针；各例先保持受载一秒，
再观察一秒，轴向力保持断点的实测值，弯矩换点和旋转补偿使用同一个公开孔口点。
探针只记录公开力、编码器和视觉反馈，不判成功；比较时应使用实际编码器转角，而非名义角度。

SpaceSim 负责保存和恢复物理、传感器、轨道、时钟与判定状态；SpaceMind 只保存自身控制上下文和
服务端返回的不透明 `checkpoint_id`。插头真值、孔位真值和 expert 轨迹不会进入控制器。
物理断点要求同一个运行中的 SpaceSim 工作台实例。更换资产后，可在相同布局的新场景中使用
`--replay-policy <原录制目录>/policy-steps.jsonl --replay-steps <安全入口步数>` 复放原始动作，再继续下插。
入口步数取自 `controls.jsonl` 中当前接触控制器首次出现之前的 `tick`；分段 DOWN 的循环编号会重置，不能用它反推首次入口。
这会产生一条新的物理轨迹：先检查动作数、末端位姿及夹持状态，复放止于原下插循环入口。
机器人位姿相同不代表夹持中的插头位姿相同，因此只保留原先公共观测得到的孔位、键槽方向和下插目标，
丢弃旧抓取标定，直线上抬到观察高度，重新用 RGB-D 测量轴线、尖端和凸耳，再运行正式的对准与下插路径。
接触滤波、入孔判断和搜索状态从当前反馈重新建立。
`warmup.json` 保存复放边界的位置、姿态差异；原来的服务端断点不会跨模型恢复。
已保存新场景物理断点时，可用 `--reobserve-checkpoint <physics-receipt.json>` 代替动作复放；
该文件包含 `checkpoint_id` 和 `action_steps`，仍要求断点所属实例正在运行。
`reobservation.json` 保存重新测量结果，进入接触控制时另存完整的 `contact-ready.json`，后续可直接恢复它调试。
自由空间键向保留三维轴向信息，拟合跨越两侧凸耳的共同纵向侧面，排除端面与短边混合点；
只有单侧证据时只能跟踪已有键位记录，不能建立新的对称键位。
接触恢复后，`progress_z` 从当前高度重新记录局部下降；`best_z` 和 `key_blocked_z` 保留历史深度，
用于区分持续运动与真正越过先前受阻位置。
每次恢复产生新的会话和渲染身份，旧指令失效；调试输出标记 `debug_continuation`，与完整 VLM episode 分开。

导向插头下插时持续使用公共 RGB-D 校正轴倾。圆柱段可见时，先建立头部平面法向与轴线的关系；
圆柱段被孔壁遮挡后，用仍可见的头部平面跟踪俯仰和横滚。平面中心只用于识别和覆盖检查，
不作为横向位移测量，避免局部遮挡造成虚假的横向偏移；键向保持先前的可见几何估计。
头部平面按照 `depth_scale` 为每条像素射线建立深度量化区间，拟合与这些区间相交的平面，
并检查移除各侧边缘后的可行法向范围，避免少量坏深度制造虚假的精度。单个深度台阶中的大量像素
不会被当作大量独立精确测量。较精确的头部角度标定会保留，已接受的最新轴线位置仍独立更新。
修改这套拟合后，断点中已有的头部标定也必须由保留的公共 RGB-D 重新建立。
已确认圆柱入孔且凸耳通过孔口后，受力推进持续保持已接受的腕部姿态，角速度与角加速度分别限制为
`0.75°/s` 和 `1.5°/s²`，同时补偿绕孔口转动所需的末端平移；未过键位时仍为 `0.25°/s` 和 `0.5°/s²`。
头部跟踪仅接入已确认入孔且键位通过的阶段：
对头部轴倾估计 `θ` 与累加角度范围 `ε`，大幅偏斜保护使用下界 `max(0, θ−ε)`；
已捕获阶段由编码器持续保持最后接受的姿态，视觉观测暂时变宽或被遮挡不单独中断增力。
新视觉仅在观测新鲜且已卸至低载时更新姿态目标；有限但不确定的上界不作为已发生偏斜的证据。
受载时继续观测夹持变化和轴倾；姿态微调由孔口处公共 FT 弯矩驱动。
轴向载荷达到 `2 N` 后，对俯仰／横滚弯矩使用 `0.01 N·m` 死区、`1 N·m·s/rad` 阻尼，
以不超过 `0.75°/s` 的速度更新保留目标，键位朝向保持不变。
接受的目标增量同时提供角速度前馈，避免仅靠姿态误差驱动时被 `0.1°` 超前量限制成约 `0.2°/s`，
无法跟上受载夹持中的持续转动；被拒绝的目标没有前馈。
力矩换点和旋转补偿共用预扫得到的孔口点。候选目标若扩大超过 `0.1°` 的跟随误差，
或关节参考已限幅，就暂停目标累积并同时暂停增力；编码器姿态修正持续工作。
弯矩达到 `0.02 N·m` 时也暂停增力，先完成纠偏；未捕获阶段保留原有 `0.2 N·m` 门槛。
仍有姿态跟随限制，或最近一秒内弯矩达到 `0.02 N·m`、实际腕部转速达到 `0.03°/s` 时，暂时没有下降不会触发
`axial_stall`；整个动作仍受原有接触时间预算限制。
已捕获且键位通过后，不用精对准的 `0.15°` 门槛单独阻止增力或判卡死；
由实际载荷、下降量和姿态跟随判断推进，孔口及未过键位阶段继续保留精对准要求。
低载重新对准以点估计轴线趋近零为目标，连续稳定窗口内观测轴倾须低于 `0.1°`；
角度不确定范围仍用于置信和保护，不作为允许残留的姿态误差，避免在约 `0.3°` 偏斜处停止纠正。
明确偏斜、夹持变化、侧向力／弯矩、关节跟随和过载仍限制推进。非有限的轴线估计直接退出。
较大的偏斜保护仍使用最后一次夹持标定与当前编码器预测：头部轴倾下界达到 `0.7°` 时卸力。
孔口搜索和卸力后的重新对准仍要求新鲜视觉；已捕获的推进才允许沿编码器预测继续。
已捕获阶段检查实际腕部相对保留目标的俯仰／横滚姿态误差：超过 `0.1°` 时暂停增加轴向力，
继续姿态修正，跟随恢复后自动继续增力。执行器位置参考的补偿速度不等于实际腕速，
不再以两者速度差判断跟随；发送出去的关节目标未限幅也不代表实际姿态已经跟上。
低载对准后的姿态目标持续保留，仅由上述受限的弯矩反馈更新，编码器对目标误差持续闭环修正。
此时的恢复先卸力、静止检查，再原位摆正；
尚未确认入孔或仍需找键位时，继续执行退让以获得调整空间。

当前导向插头的 `13 mm` 键槽复测尚未通过：同一低载断点的三轮推进均停在约 `62 mm` 深度、
剩余约 `8 mm`；提高可维持载荷没有带来插头本体的继续下降。
受载断点的原生短时隔离对照中，只提高夹爪接触的 `solimp`、保留摩擦系数、孔壁参数与轴向保持段，
半秒内夹持相对转动从 `0.2551°` 降至 `0.0120°`。这定位了软接触允许的持续夹持转动，
不作为正式物理参数选择或插入成功的证明。
控制侧还存在反馈缺口：本轮弯矩约 `0.011 N·m` 时，真实轴倾仍约 `0.38°`；
腕部姿态跟随和小弯矩不能替代插头本体姿态。当前停止参数迭代，先核实夹持模型与本体姿态反馈。
