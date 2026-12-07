# SpaceMind

面向零重力空间操作（**SpaceSim**）与多环境具身控制的层次化 VLM 推理与执行框架。SpaceMind 通过 **规划—定位—执行—监控—校验—记忆** 的闭环架构，坚持 **零特权信息泄露**、**纯客观传感器遥测** 与 **5 个显式通用力控机制技能（`MechanismSkill`）**，将通用视觉语言模型（VLM）的语义推理与确定性底层力/位控严格分层解耦。

## 核心架构原则（L0–L6 单向 DAG）

1. **零特权信息与纯客观遥测**：在线运行期间 VLM 只接收多视角图像 + 客观物理传感器读数（`TelemetrySnapshot`）+ 动作/技能物理回执（`ExecutionReceipt`），绝不注入仿真评分、milestone 或作弊提示；基准评分仅在会话关闭后由评测层 `adapter.collect_evaluation()` 离线读取。
2. **统一 VLM 裁判（Unified Verifier）**：所有子目标与任务完成判定统一由 `src/core/mission/verifier.py` 结合图像与物理回执完成，无任何特权短路。
3. **显式 5 技能 + 5 原语动作空间**：
   - **5 原语**：`move`、`rotate`、`gripper`、`wait`、`home`（经 `src/core/execution/primitives.py` 纯运动学执行，无隐式技能接管）。
   - **5 通用力控技能**（`src/skills/`）：`capture_handoff`、`alignment_move`、`linear_pull_push`、`keyed_insertion`、`fastener_actuation`（纯 200 Hz 腕部力/力矩与本体觉闭环，无单件 CAD 硬编码与 `<0.1°` 深度姿态跟踪）。
4. **`target_panel` 无特权外参标定**：在 Scene 2 捕获交接完成后，先基于公开 `handoff_goal` 先验 `W0` 将操作臂停靠至面板正上方，再利用 `operating_wrist` RGB-D 做 3-DoF RANSAC+SVD 平面拟合（高度 + 二维法向倾角），异常时自动回退 `W0` 并递增 `frame_epoch` 触发缓存失效与重规划。

## 目录结构（L0–L6）

| 层级 | 目录 | 职责 |
| --- | --- | --- |
| **L0 契约层** | `src/contracts/` | 纯数据与 Protocol 契约（`pose`、`robot`、`observation`、`actions`、`skill_spec`、`deliberation`、`evidence`、`profiles`、`recording`） |
| **L1 数学与录制** | `src/kinematics/`、`src/recording/`、`src/gpu_probe.py` | 刚体变换、解析/DLS 串行链 FK/IK、五次多项式插值、相机投影与 3-DoF 平面拟合、无全局状态的录制器与 GPU/EGL 探针 |
| **L2 通用技能层** | `src/skills/` | `MechanismSkill` 基类、注册表、纯力柔顺原语及 5 个通用力控技能实现 |
| **L3 模型与提示词** | `src/vlm/`、`src/prompts/` | 无全局状态的 `QwenClient`、DAgger 路由与 4 层严格合成 `PromptComposer`（`base` / `envs` / `skills` / 动态 Schema） |
| **L4 核心智能体** | `src/core/{grounding,execution,mission}/` | RGB-D/三角化视觉定位、安全门控、原语/技能统一分发、纯单子目标 `SubgoalRunner`、统一 VLM `Planner`/`Verifier`/`SceneMonitor`/`MemorySummarizer`/`MissionRunner` |
| **L5 硬件/仿真适配** | `adapters/{spacesim,libero,xarm6}/`、`adapters/registry.py` | 5 个标准适配器（`libero`、`xarm6`、`spacesim_workbench`、`spacesim_dual`、`spacesim_capture_service`）与声明式插件注册表 |
| **L6 应用与评测** | `evals/`、`web/`、`tools/`、`training/` | 统一任务入口（`evals/run_mission.py`）、技能调试器（`evals/debug_skill.py`）、耗时分析（`evals/timing_report.py`）、并行批跑、回放与实机操作台、纯标准库数据导出 |

## 静态架构门禁与测试

仓库内置三道自动化门禁（CI 见 [.github/workflows/ci.yml](.github/workflows/ci.yml)）：

```bash
python scripts/check_architecture_deps.py       # 校验 L0-L6 分层依赖、0 循环依赖、零特权/环境泄漏
python scripts/check_module_hygiene.py          # 校验文件/函数行数上限、0 跨对象私有访问、0 静默吞异常
python -m unittest discover -s tests -t . -v    # 全量分层单元测试（含零特权泄露与提示词 Schema 契约测试）
```

## 快速开始

```bash
# 运行 SpaceSim 任务
python evals/run_mission.py \
  --env spacesim_capture_service \
  --action-mode midlevel_ik \
  --spacesim-url http://127.0.0.1:38000 \
  --spacesim-task drawer_cycle \
  --record-dir evals/runs/demo/ep1 \
  --out evals/runs/demo/ep1.json

# 独立调试单个 MechanismSkill（可配合公开 checkpoint 恢复）
python evals/debug_skill.py --env spacesim_single_workbench --skill keyed_insertion \
  --params '{"push_direction":"down","max_depth_mm":35}'

# 启动只读回放与实时监控墙
python web/replay.py --root evals/runs --port 3039
```

详细文档：[系统架构](docs/architecture.md) · [SpaceSim 指南](docs/spacesim.md) · [DAgger 与数据](docs/dagger_and_data.md) · [回放界面](docs/replay.md)
