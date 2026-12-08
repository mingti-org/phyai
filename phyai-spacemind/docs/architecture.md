# SpaceMind 分层系统架构与扩展指南

SpaceMind 采用严格的 **L0–L6 单向 DAG 分层架构**，所有依赖方向均由 `scripts/check_architecture_deps.py` 与 `scripts/check_module_hygiene.py` 静态强制执行。

## 1. 分层依赖图（L0 → L6）

```text
L6 Apps        evals/  web/  tools/  training/      (彼此隔离，禁止跨 L6 导入)
                 │        │
                 ▼        ▼
L5 Adapters    adapters/{registry,spacesim,libero,xarm6}/  ──▶ L0, L1
L4c Mission    src/core/mission/{planner,verifier,monitor,memory,runner} ──▶ L0, L3, L4a, L4b
L4b Execution  src/core/execution/{telemetry,safety_gates,primitives,dispatcher,proposer,supervisor,subgoal_runner} ──▶ L0, L1, L2, L3, L4a
L4a Grounding  src/core/grounding/{box_matching,locator,workspace_tracker} ──▶ L0, L1, L3
L3 VLM/Prompts src/vlm/  src/prompts/               ──▶ L0
L2 Skills      src/skills/ (5 个通用力控 MechanismSkill) ──▶ L0, L1
L1 Math/Infra  src/kinematics/  src/recording/  src/gpu_probe.py ──▶ L0
L0 Contracts   src/contracts/                       ──▶ 仅 stdlib / numpy / pydantic / pyyaml
```

## 2. 控制与技能边界

| 后端 | 适配器类 | 坐标系 | 底层控制模式 |
| --- | --- | --- | --- |
| **LIBERO** | `adapters/libero/adapter.py::LiberoAdapter` | `base` | `midlevel_osc`（20 Hz `OSC_POSE`） |
| **xArm6** | `adapters/xarm6/adapter.py::XArm6Adapter` | `base` | `midlevel_osc`（HTTP Bridge） |
| **SpaceSim 单臂工作台** | `adapters/spacesim/workbench_adapter.py::SpaceSimWorkbenchAdapter` | `cubesat_bus` | `midlevel_ik`（50 Hz 7D EEF / 关节伺服） |
| **SpaceSim 双臂漂浮** | `adapters/spacesim/dual_floating_adapter.py::SpaceSimDualFloatingAdapter` | `cubesat_bus` | `midlevel_ik`（50 Hz 14D 双臂 EEF） |
| **SpaceSim 捕获维修** | `adapters/spacesim/capture_service_adapter.py::SpaceSimCaptureServiceAdapter` | `cubesat_bus` → `target_panel` | 捕获阶段 8D+7D 关节伺服；操作阶段 15D 混合控制（capture hold + operating 7D） |

### 5 个通用力控技能（`src/skills/`）

1. `capture_handoff`：依赖公开 `handoff_goal` 与本体觉抓取/拉稳，完成后交由 `CaptureCapablePort.complete_handoff_and_calibrate_panel()` 完成停靠与 3-DoF 面板标定。
2. `alignment_move`：基于当前坐标系位姿与腕部力控防撞逼近并卸载残余接触力。
3. `linear_pull_push`：沿单轴带轴向力限与横向柔顺卸力的推拉原语（抽屉、拉杆、拔出）。
4. `keyed_insertion`：接触后纯力控螺旋/小幅横移搜索 + 渐进轴向压入（无 `<0.1°` 深度姿态跟踪与单件 CAD 参数）。
5. `fastener_actuation`：支持轴向旋拧（含关节限位自动倒手）与铰链圆弧扳动，按力矩止点收敛。

## 3. 新增后端或技能（最小改动面）

- **新增后端**：在 `adapters/<new_backend>/` 实现 `src/contracts/robot.py::RobotAdapter`，在 `adapters/registry.py` 注册 `AdapterPluginSpec`，并在 `configs/envs/<new_env>.yaml` 与 `src/prompts/envs/<new_env>.yaml` 声明配置与提示词叠加层。
- **新增技能**：在 `src/skills/` 实现 `MechanismSkill` 子类并在 `src/skills/registry.py` 注册，补充 `src/prompts/skills/<skill>.yaml` 卡片；动作 Schema 与提示词卡片由 `PromptComposer` 自动合成。
- **验证**：运行 `scripts/check_architecture_deps.py`、`scripts/check_module_hygiene.py` 与 `python -m unittest discover -s tests -t . -v`。
