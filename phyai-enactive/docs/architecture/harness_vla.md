# Codex Harness

本文是操控 `codex_harness` provider 的专项设计。操控公共输入输出和生命周期见[操控策略](high_policy/manipulation/index.md)。Enactive 复刻 Harness VLA 的职责分解，而不复制 RPent 的第二套 environment/VLA 执行主链：Codex每轮从固定 primitive 集合选择一个动作，冻结 VLA 只负责接触丰富的局部行为，解析 primitive 负责定位、搬运、姿态调整和释放。论文与官方实现分别见[Harness VLA](https://arxiv.org/abs/2607.08448) 和[RLinf/RPent](https://github.com/RLinf/RPent)。

## Owner 与主链

![Codex Planner 生成结构化 primitive，Manipulation Handler 将其分为 VLA Macro 或 Analytic Primitive，再经统一 /act Service、MuJoCo Client 进入 LIBERO Worker。](../assets/images/architecture/harness-vla-chain.png)

*Planner 只选择结构化动作；checkpoint 推理、canonical service、client 与隔离 worker 仍由 Enactive 主链拥有。*

`enactive/runtime/inference/manipulation/high_policy/` 是操控高层策略的唯一 owner。它不是导航`high_policy` 的子类：导航合同输出 history profile、局部 waypoint 和 STOP，操控合同输出固定 primitive，两者没有可替换的状态或动作语义。二者只复用任务中立的`enactive/runtime/inference/common/openai_responses.py`。

Codex Harness provider 内部按职责拆分：`policy.py` 只编排一次 planner turn；`session.py` 管理
Responses 会话、重试、流输出和事件；`tools.py` 执行本地工具；`sam3.py` 按需加载本地 SAM3；`perception.py` 管理观察历史、mask 与
RGB-D 反投影；`memory.py` 管理 Task/Global/reference Memory；`execution.py` 管理 grounding、夹爪保持和
VLA macro。`prompt.py` 是工具名称、描述和 JSON schema 的唯一 owner；`tools.py` 根据环境公布的机械臂、原生参数和动作能力绑定 schema，不重复声明执行接口。解析 primitive 的物理公式仍只属于 simulator worker，provider 不得加载 VLA/policy checkpoint 或 step环境；可选感知 checkpoint 只由同目录 `sam3.py` 按需加载。

普通调用与 `execute_program` 调用在分发前使用同一份已绑定的工具 schema。缺少必填参数、存在未知字段、类型不合法或包含非有限数值时，会直接向 planner 返回工具错误，而不分发该被拒绝的调用。当环境只公布单条机械臂时，`arm` 为可选参数并默认选中该机械臂；存在多条机械臂时必须显式指定已公布的机械臂。后端动作限幅仍归属 simulator。

Enactive runtime 不得导入、启动或通过 RPC 借用 RPent 的实现，也不把 RPent 声明为 Python 依赖。
RPent checkout 只允许在显式官方对照流程中运行；可选 reference Memory 只是只读对照数据，不提供运行能力。
SAM3 的 adapter、生命周期和推理由 `codex_harness/sam3.py` 在本项目内拥有，第三方仅限 `pyproject.toml`声明的 `sam3` 发行包和显式 checkpoint 文件。

## 与 RPent 的对应关系

默认 LIBERO 宏模式的工具集合包括：`read_text_file`、`write_text_file`、`list_dir`、`finish`、`view_driver_state`、`move_to`、`vla_pick`、`vla_doubled`、`release`、`set_gripper`、`rotate_wrist`、`rotate_pitch`、`move_pose`、`view_camera_meta`、`segment`、`back_project`。工具集合按环境能力和 `vla_tool_contract` 选择；原生参数约束由环境公布。点投影和区域投影属于同一个 `back_project`，文本和点提示属于同一个 `segment`，不提供兼容别名或重复 dispatcher。

### 程序规划

`execute_program` 在 `codex_harness` 内部组合调用同一批工具，复用现有的 High Policy YAML、`enactive online server/client`、canonical action response 以及执行回执，不引入额外的 provider、策略服务或环境循环。

程序支持变量赋值、数值算术、索引访问、比较运算、`if/else`、对 list/dict 的 `for` 循环，以及 `abs/min/max/sum/len/round`。工具调用使用当前客户端所公布的名称与关键字参数。`observation` 提供经过现有完成态 oracle 过滤后的当前 `step_id`、`proprio_state`、`eef_poses` 和 `last_primitive_result`。在编写运动程序前，请先用常规感知工具查看图像与分割叠加图；返回图像的工具（`segment`、`view_driver_state`）必须直接调用，程序内部不可调用它们。

```python
pose = observation["eef_poses"]["left"]["position_xyz"]
if "converged" in observation["last_primitive_result"] and not observation["last_primitive_result"]["converged"]:
    move_to(arm="left", xyz=[pose[0], pose[1], pose[2] + 0.02])
else:
    set_gripper(arm="left", gripper=-1.0)
```

请使用环境实际公布的机械臂、坐标系与夹爪约定。首个动作调用或 `finish` 会立即结束程序执行并经过常规动作校验，随后由客户端执行；下一轮规划会收到真实执行结果与最新观测。程序内的局部变量不会自动持久化或续跑，可复用的配方仍通过既有记忆与文件工具保存。重置、取消、请求缓存、VLA 宏续执行和完成度评分均保留各自原有归属方。

程序以数据与工具调用的形式解释执行，不使用 Python `exec`，也不允许 import、属性访问、任意函数或环境对象。执行上限为 16000 源码字符、1024 个求值节点、单次循环最多 256 项以及单值不超过 64 KiB。非法程序会向现有规划会话返回结构化工具错误。

`execute_program` 的设计参考为 [CaP-X 的固定提交](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed)。Enactive 在 `codex_harness` 中独立实现有界的 code-as-policy 工具组合，每轮通过现有动作合同执行一次运动决策。

| Harness VLA 机制 | Enactive owner |
|---|---|
| `vla_pick` / `vla_doubled` | high policy 续执行宏；handler 每轮调 checkpoint 自有 build/infer/decode hooks |
| `move_to` / `move_pose` | LIBERO worker 中的 world-frame OSC 执行 |
| `rotate_wrist` / `rotate_pitch` | LIBERO worker 中的末端姿态执行 |
| `set_gripper` / `release` | LIBERO worker 中的 gripper primitive |
| 1024px 双视角 RGB-D | worker 同步发布 `agentview_high` / `wrist_high` 及各自 depth/transform |
| RGB-D 像素反投影 | planner 本地统一 `back_project` 的点/区域模式，输入由 worker 标定 |
| SAM3 分割 | `codex_harness/sam3.py` 进程内按需加载；mask 使用当前 canonical RGB-D 转成世界坐标 |
| Task-Specific Memory | 按 suite/task 固定读取 RPent seed-0 audit + recipe，并叠加 Enactive learned trace |
| Global Memory | RPent 只读 `MEMORY.md`/相关 leaf 与 append-only learned JSONL |
| 完成判断 | `environment` 使用环境结果；`planner_visual_environment_scored` 由规划器停止、环境独立评分 |

解析式末端控制区分位置与姿态。`move_to` 用于自由空间 XYZ staging；`target_yaw` 为空时保持当前末端朝向。`rotate_wrist` 绕 world Z 调整 yaw，`rotate_pitch` 绕 world X 调整 pitch；`move_pose` 在每个 simulator step 同时收敛 XYZ、pitch 和 yaw，用于微波炉、抽屉、柜体、侧边盘等固定朝向平移容易进入 OSC 奇异位形的目标。该接口与 RPent 一样不提供任意 roll 目标，roll 在解析式动作中保持。worker 返回起始/最终 quaternion、pitch/yaw、位置与姿态误差和收敛状态；High Policy 必须根据实际反馈判断是否可以释放，不能只根据请求的 XYZ 假定完整末端位姿已经到达。两个旋转 primitive默认最多执行 40 步；旋转期间 XYZ action 保持为零，实际位置漂移只作为诊断返回，不附加第二套位置收敛门槛。

Responses tool schema 暴露解析 primitive 的稳定控制参数：`tol`、`step_clip`、`action_scale`、`yaw_step_clip`，以及 `move_pose` 的 `pitch_step`、`yaw_step`、`ori_tol`。可选参数不传时使用 worker 默认值；显式可空的姿态 target 可以用 `null`。`move_pose` 的 pitch/yaw可以同时为空，此时保持当前朝向。`rotate_wrist` / `rotate_pitch` 至少需要 absolute target 或 relative delta；
LIBERO 两者同时给出时 absolute target 优先；其他环境遵循公布的原生参数合同。

`vla_pick` 与参考 `pi0_pick` 一样，在一个 Codex 决策后保持同一低层 prompt，逐 chunk 回到统一`/act` 主链执行；high policy 用 EEF 先下降至少 0.10 m、随后抬升达到 `lift_thresh` 且夹爪开度低于`gripper_closed_thresh` 的组合条件结束宏。`vla_doubled` 对应 task-success-terminated 的连续 VLA driver：默认用于按钮、旋钮、抽屉、门和短推，但经过验证的 Task Memory 可以像参考 recipe 一样用它执行 insertion、
carry、place 或完整多物体任务。worker 把逐 chunk 的 EEF 高度与夹爪开度返回给 planner，避免仅凭 RGB假定“已经抓住”。

冻结 VLA 默认从简短、正向、target-local prompt 开始；通用 prompt ladder 依次尝试短目标指令、完整任务原文、当前空间限定和改变后的几何条件。但这些是 planner 建议，不是工具 validator：参考工具本身不限制词数、字符数、颜色词或放置动词，经过验证的 Task Memory 可以要求第一次就使用完整任务、带排除条件的描述或 delivery prompt。`vla_pick` 默认执行 24 个 chunk，`vla_doubled` 默认执行 20 个；两者的正整数 `max_chunks` 都不是硬上限，Task Memory 中经过验证的 25/28/40/50/80 chunk recipe 可以原样表达。`lift_thresh` 和 `gripper_closed_thresh` 同样只要求有限且非负，从而兼容 RPent 用高 `lift_thresh` 加零夹爪阈值运行固定预算 contact/delivery driver 的既有 recipe。没有任务特例时，抓取成功后仍默认由 high policy 调`set_gripper(+1)`、解析式 `move_to` / `move_pose`、`release` 和垂直撤离完成搬运与放置；fragile package可能被 `set_gripper(+1)` 挤出、VLA delivery 可能绕过 OSC wall，这些对象级例外由完整 Task/Global Memory 决定。

当 1024 双视角可用时，默认 `vla_pick` 流程先用`agentview_high` 做粗定位，移动到目标上方 15-20 cm，再用 `wrist_high` 精定位；腕部点必须在粗定位
anchor 的 5 cm 内，随后完成一次保持目标上方 5-20 cm 的 XY 纠偏。四阶段状态用于审计和失败恢复，不作为 `vla_pick` 的硬前置条件：Task Memory 如果说明某个物体必须从 untouched home 直接调用 Pi0，
provider 会允许该 recipe，避免预定位反而破坏抓取。粗接近和精纠偏只认 simulator 返回的实际 `final_eef_pos`，且执行结果必须带回当前`grounding_id` 与阶段；planner 请求的 `target_xyz` 不能作为完成证据，旧 grounding 的结果也不能推进状态。同一观察轮允许先定位抓取物、目的地和 fixture：provider 为每个高分辨率 agentview 定位保留独立候选，再按动作目标与候选之间的 XY 距离和 15-20 cm 高度关系绑定 coarse approach。后定位的微波炉、篮子或盘子不会覆盖先定位的抓取物，无关的搬运 waypoint 也不会被误记为 coarse-to-fine 进度。失败抓取会记录 recovery context，prompt 默认要求下一阶同时改变感知/几何条件，而不是在同一姿态下只改写越来越长的文本；它不会把该建议升级成 runtime 拒绝，从而仍可执行 memory 中已经验证的直接重试。

provider 固定暴露只读 `segment` 工具，文本提示和单个正点是同一 schema 内互斥的两种调用方式。配置 High
Policy YAML 的 `codex_harness.sam3_checkpoint` 后，provider 在第一次调用时由 `sam3.py` 进程内按需加载模型，对既有 agentview 或 wrist 的 high/low 图像分割，再用同视角的 depth / pixel-to-world 矩阵计算 mask 世界坐标。`min_score` 默认 `0.2`，调用者可以按同一工具合同显式覆盖；checkpoint 或可选依赖不可用时返回结构化错误并回退到人工图像判断和 `back_project`。模型跨 episode 复用，不存在第二个 HTTP 服务或额外端口。成功分割的红色 mask overlay 会作为下一轮 Responses 的图像输入返回给 planner，要求先确认遮罩确实覆盖目标语义实体再移动；overlay 不进入 simulator observation，也不成为新的坐标来源。对篮筐、抽屉、微波炉等开口，`back_project` 的区域模式接受同一相机/分辨率下的矩形区域与可选 world-z 带，返回世界 XY 包围范围中点和
median Z，避免单像素或分割质心落到边缘/门板。它与单像素模式共用所选历史 observation 的 RGB-D 标定，不读取环境物体 pose。

planner prompt 明确执行 perception-isolated 合同：任务文字是唯一权威目标；第一次机器人运动前先定位全部可动物、目的地、fixture 和关系 landmark；agentview 负责语义身份，wrist 只细化同一候选的几何，容器内部是允许 wrist确认开口中心的特例；目的地必须先按 RGB 区分 plate/burner/lid/cavity，而不能只按深度选一个平面。抓取宏的下降/抬升/夹爪启发式只提供候选证据，搬运前还要结合腕部 RGB 确认目标被抬起且原位置为空。Task/Global Memory提供对象专属 offset、prompt ladder 和失败模式，但不得覆盖上述实时定位，也不得把 seed-0 字面坐标当成当前场景。
Global Memory 的 `MEMORY.md` index 和按当前任务选出的叶子全文进入 planner，不按固定字符数截掉叶子后半段；
Task-Specific reference 始终标记为 seed-0，并完整注入对应 audit/recipe。只有本地持续增长的 learned memory/episode
trace 使用有界窗口，防止调试日志无限膨胀。叶子选择先结构化解析 YAML frontmatter：当前任务与 `name` / `aliases`精确匹配时具有最高优先级，再使用关键词排序补充交叉引用和通用 failure memory，避免相似的双罐、罐+盒、双杯任务互相覆盖。具体任务的抓取顺序、fixture 阶段、释放门控和 VLA budget 只由选中的 Task/Global Memory 表达；通用 provider 和固定 System Prompt 不按任务名建立状态机，也不会缩减 memory 请求的正整数预算。

`codex_harness.vla_pick_contract` 显式选择 VLA 抓取边界。`memory_guided` 保留 Enactive 的连续宏能力：经过验证的
Task/Global Memory 可以用完整任务 prompt 和关闭抓取早停的阈值，把 `vla_pick` 作为连续接触 driver。`grasp_only` 对齐当前官方 RPent strict-hybrid：`vla_pick` 只能完成接近、闭合和抬起，后续搬运、放置、释放由解析 primitive 完成；旧的 end-to-end seed-0 recipe 仍作为失败经验提供给 planner，但当前合同优先，不能执行。除了 Prompt 约束，执行器也拒绝 `lift_thresh > 0.20` 或 `gripper_closed_thresh <= 0` 的 grasp-only 调用，防止偶发 planner 偏航实际下发完整任务宏。canonical LIBERO-Pro High Policy YAML 使用 `grasp_only`；需要复现
Enactive 连续 VLA 宏时，使用单独配置显式选择 `memory_guided`，两者复用同一个 provider、工具 schema 和执行主链。

Prompt 生命周期与 RPent planner contract 保持同一组织方式。固定的 role、runtime、goal、rules、localization、
workflow、hyperparameters 和 output discipline 在 episode 第一次规划时生成一次，并通过 Responses 顶层`instructions` 发送；它不会混入 `role=user`，也不会在每个环境动作后重新渲染。初始用户消息使用`CELL / MODE / BEGIN` 组织任务、scene、感知分辨率、可用 primitive、环境空间语义以及本轮只读的
Task/Global Memory，整个 episode 只追加一次。每个后续环境动作都沿用同一份本地对话历史：provider 保留模型的`function_call`，在 simulator 返回真实执行结果后用相同 `call_id` 追加 `function_call_output`，再追加新的`OBSERVATION` 用户消息与当前图像。VLA 多 chunk 在 provider 内仍是一个语义工具调用，只有宏结束后才回填一次聚合结果。这样当前状态不再靠每轮重拼 `Episode Trace` 冒充工具历史，memory 也不会重复占用上下文。

provider 使用 `store:false`，因此 episode history 由本地 owner 持有，不依赖代理保存`previous_response_id`。历史图像按 RPent API loop 的策略有界：总预算 4 MiB，同时无条件保留最近两张图；更老图像替换为省略标记，文本、函数调用和函数结果继续保留。新的 `episode_id`、显式 `/reset` 或`/episode_end` 会同时清空 instructions cache、初始上下文、工具历史和待回填调用。episode 内 instruction 或工具 schema 发生变化会被拒绝，调用方必须使用新的 `episode_id`，避免两个任务串进同一个 Agent 会话。

解析 primitive 的参数名和默认值与参考工具保持一致。严格 Responses schema 用 `null` 表示省略可选参数并采用
worker 默认值；LIBERO 的 `max_steps` / `steps` 只要求为正数，最终受统一 episode 环境步数预算约束。其他环境的 primitive 使用各自有限的控制预算；例如 Cobot 的增量 IK 最多 200 步。这样 seed-0 recipe 中的 `move_to max_steps=250/300/350` 和 `set_gripper steps=60` 可以直接表达。`move_pose` 允许 pitch/yaw 同时为空并保持当前朝向；旋转工具同时收到 absolute target 和 delta 时优先 absolute
target，与参考调用语义一致。Enactive 额外返回更完整的收敛/姿态诊断，但不改变动作公式。

LIBERO profile 还把 RPent 的稳定环境校准规则作为 observation metadata 注入 prompt。planner 先用初始 EEF z区分 living-room（约 0.68）、kitchen（约 1.17）和 object low-table（约 0.26）坐标框架；对应 table/floor高度只用于检查 RGB-D 反投影和目标 z 是否合理，不替代实时定位。`move_to` / `move_pose` 与官方 RPent
primitive 一样，不额外裁剪 world x/y，也不因短时远离目标提前中断；官方 task 5 的 back-compartment目标本身会到达 x=-0.423 m。primitive 只在进入目标容差、耗尽调用方 `max_steps` 或环境终止时结束。`final_dist_m > 0.02` 或 `converged=false` 会作为诊断返回给 planner；接触下降允许在容器边沿形成的 OSC
contact wall 处停止，但释放仍必须通过实时视觉门控。

抓取对象与放置目标分别拥有独立 grounding。grasp-only 模式下，`vla_pick` prompt 只能描述目标局部的接近、闭合与抬升，不能携带 transport/place/release、约束、排除项或失败恢复文本；这些状态由 High Policy的 episode history 和 memory 维护。夹爪持物期间执行 `release` 前，执行器要求当前 agentview 同时重新分割被持物体和放置目标，并验证两者的 world x/y 重合及物体没有悬在目标上方过高。空抓恢复可以张开夹爪，但持物状态不能绕过该门控在错误位置释放。

### RPent 对齐边界

对照运行必须同时显式配置 `env_variant=pro`、RPent 使用的 perturbation suite、seed 0、10000-step budget、
1024 perception resolution、同一 SAM3 checkpoint 和 `RLinf/RPent-memory` 的 `libero/` 根目录。server status分别报告 learned memory、reference Task/Global Memory 和本地 SAM3 是否 configured/available/loaded；只有
Enactive 进程已成功加载 checkpoint，SAM3 才算 loaded。冻结 VLA 继续消费训练合同的 256px `base/left_wrist`，1024px视图只供 High Policy/SAM3 几何定位，这与 RPent 中 policy input 和 agent perception 的职责分离一致。

LIBERO 原始 OpenGL RGB-D 先在 worker 内进入标定帧；worker 随后把 RGB、depth 和 pixel-to-world矩阵一起水平镜像到官方 Pi0 的 180 度 policy frame。线上 observation 对低分辨率`rgb_views.base` / `rgb_views.left_wrist` 和高分辨率 `agentview_high` / `wrist_high` 分别暴露配对的`depth_views` / `camera_to_world_views`，Codex、冻结 VLA、dashboard、视频和 `back_project` 因而使用完全相同的左右方向。标定帧不会作为第二张语义图像穿过 canonical HTTP；Pi0 policy RGB 的字节与官方 OpenPI 预处理保持不变。
LIBERO 指令中的 `left/right` 以 benchmark 命名的 workspace region 为准，不是镜像后画面的标签：`task-left = -world-y = canonical agentview image-right`，`task-right = +world-y = canonical agentview image-left`。这条固定的画面对应关系只适用于静态`agentview`；腕部相机会随末端姿态旋转，必须在当前腕部图像上重新定位，不能套用固定左右映射。当前 `libero_10_task` 的 task 4 是黄白杯放到 task-left（画面右盘）、纯白瓷杯放到 task-right
（画面左盘）。通用 Harness prompt 从 LIBERO profile 的 observation metadata 读取坐标语义；task 4 的杯子/盘子对应关系属于 Task-Specific Memory，不写死在 provider 全局 prompt。

当前固定对照 canary 是 `libero_10_task` task 5、seed 0：官方 RPent 与 Enactive 使用同一个发布 VLA
checkpoint、SAM3 checkpoint、5 次 denoise、10-step action horizon 和 5-step execute horizon。冻结 Low Policy在相同模型输入与固定噪声下按 `atol=rtol=1e-5` 比较最终动作；High Policy 不要求随机模型生成逐 token 或逐坐标完全相同，而要求相同的语义阶段和安全合同：纯抓取 VLA、持物确认、解析式高位搬运、目标重定位、分段下降、释放和张开夹爪撤离。对照产物及结论保存在对应 eval 目录的 `alignment_report.json`。

## OpenPI / RPent checkpoint

RPent 发布的 Pi0.5 safetensors 使用现有 OpenPI PyTorch key contract。导入 LIBERO checkpoint 时必须选择
10-step horizon、连续 state prompt，并把 tokenizer 和 q01/q99 归一化发布到 checkpoint manifest：

```bash
enactive openpi convert \
  --openpi-checkpoint ../reference/RPent/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --output-dir output/policy-pi05-libero-rpent \
  --action-horizon 10 \
  --no-discrete-state-input \
  --normalization-json ../reference/RPent/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT/physical-intelligence/libero/norm_stats.json \
  --policy-tokenizer datasets/openpi/paligemma_tokenizer.model
```

转换器会从 checkpoint 内检测 `physical-intelligence/libero/norm_stats.json` 或根目录 sidecar；仓库中的
LIBERO normalization/tokenizer 不会被任意连续 state checkpoint 静默选中。checkpoint 本身缺少 tokenizer 时，必须像上面一样显式传 `--policy-tokenizer`；在线推理只读取转换后 checkpoint-local sidecar。

## 运行

先安装本项目声明的可选 SAM3 依赖并准备 checkpoint；不需要 clone 或启动 RPent：

```bash
uv sync --group inference --group sam3
mkdir -p checkpoints/sam3
hf download facebook/sam3 sam3.pt --local-dir checkpoints/sam3
```

模型仓库可能要求先在 Hugging Face 页面取得访问权限。随后启动唯一 canonical policy server：

```bash
enactive online server output/policy-pi05-libero-rpent \
  --compute-precision bf16 \
  --cuda 0 --port 9998 --inference-steps 5 \
  --high-policy-config scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml
```

这里模型 action horizon 仍为 10，client 仍执行每次预测的前 5 个动作；`--inference-steps 5` 单独对齐
RPent Harness VLA server 的去噪步数。不要把 action horizon、执行前缀和去噪步数混为一个参数。

配置文件顶层 `provider: codex_harness` 选择 provider，`client` 和 `codex_harness` section 保存该
provider 的完整参数。统一 server CLI 不暴露 `--manipulation-high-policy-*` 参数。正常启动无需再写`--high-policy`；该参数只保留为可选覆盖，有 YAML 时仅允许写同名 provider 做显式确认，或写 `off`临时关闭，不能用另一 provider 静默套用错误配置。认证 key 不允许进入 YAML，仍从环境变量或 Codex auth 读取。

canonical YAML 使用 `codex_harness.sam3_checkpoint: checkpoints/sam3/sam3.pt` 和`codex_harness.sam3_device: cuda`。路径不存在或 `sam3` 可选依赖未安装时，status 会报告 unavailable，`segment` 返回结构化错误并回退 `back_project`；配置不接受旧 `sam3_endpoint` 字段。同一 YAML 的 `codex_harness.vla_pick_contract: grasp_only` 固定当前官方 strict-hybrid 规划边界；该字段不是
task 5 特例，也不改变 Low Policy checkpoint 或 16 个工具合同。

planner 的 model、Responses base URL 和认证默认读取现有 Codex `config.toml` / `auth.json`；仓库不保存
API key。使用 `--high-policy-config` 时，通用 shell `OPENAI_API_KEY` 不会覆盖 Codex auth，避免 server 与 Codex会话静默使用不同账号；确需覆盖时只设置专用 `ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY`。再由统一 client 主链执行 LIBERO：

```bash
enactive online client --backend mujoco \
  --server-url http://127.0.0.1:9998/act \
  --env-profile libero --env-variant pro --env-config libero_10_task \
  --env-root ../reference/LIBERO-PRO \
  --env-python .libero-eval-venv/bin/python \
  --episodes 1 --trials-per-task 50 --env-seed 0 \
  --env-max-steps 10000 --env-perception-resolution 1024 \
  --timeout 0 \
  --output outputs/eval/harness-vla/enactive
```

交互调试复用统一 dashboard，不另建 Harness 前端。为了看到更能体现任务分解的多阶段任务，可启动`libero_10`，在网页下拉框选择 benchmark task，再输入本轮给 High Policy 的细化指令：

```bash
enactive online client --backend mujoco \
  --server-url http://127.0.0.1:9998/act \
  --env-profile libero --env-config libero_10 \
  --env-root benchmarks/LIBERO \
  --env-python .libero-eval-venv/bin/python \
  --episodes -1 --trials-per-task 5 \
  --action-execute-horizon 5 \
  --env-seed 0 \
  --env-max-steps 1200 \
  --timeout 0 \
  --dashboard --dashboard-port 18080 \
  --output outputs/eval/harness-vla/interactive-libero-10
```

浏览器打开 `http://127.0.0.1:18080/`。dashboard 同步显示 base/wrist 图像、用户指令、所选环境目标、环境 success、环境 `step_id / max_steps` 进度和 High Policy 传给 Low Policy 的当前局部指令。带独立边框的视觉区与文字控制区之间使用可拖拽分隔线，默认比例保持视觉区较窄、文字区较宽。左上角 CAM-01/CAM-02作为一个固定宽高比的相机集合：拖动左右分隔线时高度同步变化，拖动 `NAV-01` 上方横线时宽度同步变化。两条线共享一份浏览器本地布局状态，均支持触摸、方向键和双击复位。移动端继续使用上下布局，不显示分隔线。`High Policy / handoff` 标题右侧在 `codex_harness` 前固定显示启用状态点：绿色表示已启用，灰色表示关闭；它不闪烁，也不表示当前是否繁忙。下面唯一的醒目活动灯只表示当前活动：Agent 规划、工具执行、VLA 执行、环境观测、结束或异常分别使用不同颜色；进行中的状态会脉冲提示，并显示当前步骤摘要与阶段耗时。环境步数和策略调用预算只显示数字，不重复当前执行阶段、primitive 或结果。同一区域按 `semantic_step` 显示有界的已完成历史：每轮 Responses 强制只允许一个工具调用，感知/记忆工具从运行到成功/错误都原位更新同一行；一个 primitive 的决策、
simulator 执行反馈、VLA chunk 进度和宏结果绑定到同一行原位更新，chunk 不新增 Agent 步骤。`execute_program` 内部工具与其最终动作共享外层正整数 `semantic_step`；没有该字段的规划诊断不进入历史，页面不按工具名或轮次重建旧事件的步骤。正在执行的语义动作只出现在活动灯状态行，完成后才进入历史。事件只包含工具名、参数/结果摘要、状态与轮次，不暴露模型隐藏推理。Agent 等待 Responses 流时，步骤记录底部显示一个有界的临时小字窗口；provider从公开的 reasoning summary 和 output text 中清除 channel、final response、single-tool-per-turn 等协议元话语，去重后只投影最新一条有语义的摘要。工具名和参数由语义步骤时间线负责，不在临时窗口重复；原始 reasoning事件不进入状态。每轮 `response.completed`、工具开始执行、异常或 `/act` 返回时立即清空，且不写入语义步骤历史；
client 在阻塞 `/act` 期间只读轮询 canonical server health，因此多轮工具调用完成后可即时进入时间线。
dashboard 只保留最近 80 条 server 原始事件，页面聚合后显示最近 40 个语义步骤；新 episode 会清空旧记录。这些状态只投影 simulator observation 和共享 client loop 的事实，不让 dashboard 拥有规划或执行语义。新网页指令会生成新的 canonical episode id，从而清空 High Policy 的 episode-local 状态；task 下拉和“重置回合”仍由同一个`ManipulationSimulatorClient` 控制隔离 worker。环境 success 始终对应所选 LIBERO BDDL task，用户输入不能覆盖或伪造 benchmark 判据。

`xhigh` planner turn 没有累计墙钟上限。Harness client 使用 `--timeout 0`：TCP 连接仍限时 10 秒，连接建立后`/act` 响应读取不设总时长。client 为同一环境观测生成稳定 `request_id`，server 完成后缓存完整响应；连接中断后重试同一请求不会再次规划或重复下发 primitive。操控 handler 同时只接受一个`client_session_id`，第二个 client 会收到 409；原 client 通过身份匹配的 `/episode_end` 释放回合后才能接管。同一回合内的 reset 使用带完整身份的 `/act`，并声明 `reset=true`、`request_sequence=0`。`/act` 为每个请求建立取消令牌并监测 ASGI disconnect；client 断开或身份匹配的 `/episode_end` 会让当前
generation 立即失效，并主动关闭正在等待的 Responses SSE。Python/CUDA worker thread 不能被异步强杀，因此 handler 在提交 cache 和动作响应前还会再次核对 generation：迟到结果不得写 cache、占用 session 或污染下一 episode。无身份的手动 `/reset` 拒绝活动回合。同步 status/reset callback 统一在线程池执行；即使旧推理尚在释放业务锁，FastAPI 事件循环仍能响应 `/health`，不会再出现端口监听但健康检查和所有控制请求一起冻结的状态。取消期间 health 会清空旧
High Policy 事件并报告 `request_cancel_pending=true`，dashboard 不再把上一条请求的步骤误当作新任务进度。
Harness provider 通过 Responses SSE (`stream=true`) 等待完整 tool call，长推理期间不再依赖一次同步
JSON 响应；transport 把 typed SSE event 交给 provider 做安全的临时进度投影，但只在`response.completed` 后把完整 Response 交给 planner。`codex_harness.progress_timeout_s`（默认 300 秒）限制的是没有新语义进展的空闲时长，不是 planner round 的总时长；新的、非重复且非协议元话语的
reasoning/output 会续期，所以持续产生有效进展的规划可以无限延长。只有超过该时长仍无新语义进展且没有开始
function call 才中断并重试。只产生 channel/final/response block/single-tool-per-turn 等协议元摘要时，`codex_harness.summary_stall_timeout_s`（默认 120 秒）会更早中断并重试。planner 不设固定工具轮数上限；它保留最近
64 个工具参数与结果指纹，连续 3 轮只复用已有指纹时才由`codex_harness.max_stalled_tool_rounds` 判定无新证据。完成响应只有文本、没有必需
function call 也按协议异常处理。以上异常和 `stream_read_error`、上游连接中断会在剩余 turn 预算内、执行任何新 primitive 前自动重试，默认由`codex_harness.response_retries: 2` 控制。共享 Responses transport 把 HTTP 408、409、429 和 5xx 连同截断的上游响应体、`x-request-id` 和 `Retry-After` 转换为可重试错误。transport 把 provider `base_url` 视为精确 API 前缀，只追加 `/responses`；官方地址需要在 `base_url` 中显式保留 `/v1`，自定义 Codex 代理不会被擅自插入 `/v1`。
Harness 默认按 5、10 秒退避，并受 `response_retry_max_delay_s: 30` 限制；上游 `Retry-After` 更长时在该上限内优先采用。重试等待可由取消令牌立即中断。重试耗尽后 `/act` 返回带原始上游状态详情的 504 并让 client 安全暂停，而不是丢失原因的
500。其他上游 4xx 不重试，并以带详情的 502 暴露配置或认证错误。官方 background polling仍要求 provider 返回可检索的 response id，当前配置的兼容代理不支持该路径，因此不作为默认 transport。

## 官方对照协议

官方 RPent 与 Enactive 必须使用同一 VLA checkpoint、LIBERO variant、suite/task、initial state/seed 和最大环境步数。seed 0 只用于生成 Task-Specific Memory；比较使用未见 seed，并按`suite/task_index/trial_index` 联接 episode。至少报告 success rate、环境步数、planner turns、VLA chunks、解析 primitive 次数、wall time 和失败类型。RPent 的 `states.json` / transcript 与 Enactive 的`client_result.json` / high-policy trace 都保留逐 primitive 审计，禁止只比较聚合成功率。

持久化 memory 默认只读，防止未见 seed 污染 seed-0 先验。仓库内 canonical LIBERO-Pro 配置固定使用`codex_harness.learn_memory: false`。只在独立 seed-0 探索 server 的仓库外部署配置中改为 `true`；provider 还会检查 observation 中显式的`benchmark_seed == 0`，缺少 seed 或非零 seed 时即使设置 flag 也拒绝写 Task/Global Memory。关闭该
server 后，再用 canonical 只读配置启动评测 server。
reference loader 不使用当前评测 seed 拼文件名；无论当前 episode 是哪个未见 seed，都只读取匹配 suite/task 的`*_s0.json` 与 `recipe_*_s0.jsonl`，并继续把其中字面坐标标记为过期、要求从当前 RGB-D 重定位。`--env-max-steps` 是 client 侧显式 episode 预算覆盖，不改变 suite 的默认评测口径。多物体交互调试可用
1200；正式对照必须在 Enactive 与 RPent 两侧使用相同预算并报告该值。

标准 LIBERO 可以先验证 checkpoint 与执行主链；论文 LIBERO-Pro 数字只有在两侧都安装同一 Pro assets、任务定义和 seed protocol 后才是可比结果。缺少相同 SAM3 checkpoint 或 Pro assets 时，不能把 Enactive标准 LIBERO smoke 宣称为论文结果复现。

## 跨环境运行时合同

同一套 provider 同时服务于[原生操控环境](../closed_loop/manipulation_environments.md)。环境拥有机器人状态、原生控制、标定相机与任务评分。planner 消费 `eef_poses`、`geometry_frame`、`geometry_frame_id`、`proprio_schema` 与 `manipulation_capabilities`；关节本体感知绝不会被解释为 XYZ 位姿。双臂 primitive 必须显式指定 `arm`。工具参数会与原生 `primitive_parameters`（包含夹爪开合约定）取交集。当坐标系标识发生变化时，planner 会清空空间 grounding。BEHAVIOR 为每次观测上报机器人基座几何信息，Cobot 则使用固定的基座坐标系。

`codex_harness.vla_tool_contract` 有两个取值：

- `macros`：`vla_pick` 与 `vla_doubled` 使用 LIBERO 显式的单末端遥测与 7 维动作合同；其他环境不公布这两个宏。
- `single_chunk`：`vla_act(prompt)` 向 checkpoint 拥有的低层策略委托恰好一个动作块；action horizon 与客户端执行前缀仍由 checkpoint 和客户端各自负责。当存在单个已标定末端与深度观测时，面向抓取的调用要求具备最新的预抓取（pregrasp）证据；绝不从关节数据猜测笛卡尔位姿或物理夹爪宽度。

开箱即用的配置为 `scripts/configs/high_policy/manipulation__codex_harness_single_chunk.yaml`，通过现有 server 的 `--high-policy-config` 选项传入。该配置使用独立环境评分并关闭持久化记忆，以便提供可复现的基线。

`codex_harness.memory_mode` 同时控制内联上下文与文件工具：

| 模式 | 任务记忆与参考任务记忆 | 全局记忆与参考全局记忆 |
|---|---|---|
| `full` | 读取 | 读取 |
| `no_task_memory` | 禁用 | 读取 |
| `none` | 禁用 | 禁用 |

文件工具仅允许写入当前 episode 的产物目录内。已启用的持久化记忆对工具为只读；路径解析会检查符号链接目标，并在配置的记忆目录位于产物目录之下时依然遵守消融限制。自动学习要求同时满足 `learn_memory: true`、seed 为 0 以及存在最终独立评分。成功的 episode 可生成任务配方；带评分的失败 episode 可生成标注实际结果的全局教训。Planner 的自我置信度或中间成功声明绝不会直接准入成功配方。

`completion_mode: environment` 使用原生 `task_success`。在没有自动任务判定谓词的真机环境中，可声明 `completion_authority: high_policy_visual`。`completion_mode: planner_visual_environment_scored` 会从 planner 观测与工具回执中隐藏完成态、终止态与奖励 oracle：planner 的 `finish` 结束执行，而 simulator 独立的成功判定仍作为最终评估结果；primitive 自身的执行成功状态仍保持可见。归属原因字段（`reason`、`interruption_reason`、`stop_reason`、`termination_reason`）会过滤掉 `task_success`、`environment_success`、`terminated`、`truncated`、`episode_already_terminated` 等完成态值，包括嵌套回执与保留的对话历史；`safety_abort`、`action_validation_failed`、`max_steps` 等运行诊断则继续可见。canonical `/episode_end` 回执携带最终 primitive 结果与独立评分；现有的会话身份与 event-id 缓存保证重复的结束请求在重置前仅对 planner 执行一次收尾。

`max_planner_turns` 限制单个 episode 内的 Responses 调用总次数。预算耗尽或反复出现语义工具停滞时会返回 `finish(status='failure')`，两者均不会生成成功配方。`reasoning_effort: null` 与 `reasoning_summary: null` 会省略这些可选请求字段。`complete_high_policy_trace.jsonl` 记录本地对话生命周期与最终独立结果。端点、认证、重试与流式传输仍由共享 Responses 客户端负责，不引入额外的模型 transport 或 checkpoint 加载器。

原生 SDK 执行与真机表现需要各自独立的环境验证；合同测试夹具与本地 WebSocket 交互不能证明基准评测成功。

### 命名相机像素帧

`segment`、`back_project`、`view_camera_meta` 以及可选的 `view_driver_state.camera` 均从观测的 `rgb_views` 中选择精确名称，工具 schema 会直接列出这些名称。头部、左腕与右腕相机各自独立保留其 RGB、深度与外参标定，与所选机械臂无关。高分辨率 LIBERO 帧通过 `agentview_high` 与 `wrist_high` 选择，不设独立的分辨率参数或合成相机别名。图像均以其像素帧名称标注。`view_driver_state(camera=...)` 可用于查看因图像数量上限而未自动附带的视角。
