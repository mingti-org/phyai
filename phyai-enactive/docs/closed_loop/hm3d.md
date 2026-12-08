# HM3D ObjectNav v2：单环境与动态并行评测

提供单环境有限评测与单节点动态 pool 入口，复用统一 policy server、canonical 协议和 client 循环。当前观察视角由实际加载的 prompt 决定，相机参数独立选择；任务、机器人机体和评分使用官方 ObjectNav v2，episode 预算仅按原生环境步计数。

## 环境和数据

在 Enactive 目录运行 `python scripts/fetch_deps.py hm3d` 下载评测代码。

| 依赖 | 固定版本 |
|---|---|
| `benchmarks/HM3D-ObjectNav` | HM3D-v2-Benchmark，版本由 `dependencies.toml` 的 `hm3d.commit` 固定 |
| Habitat-Lab | `challenge-2023`，commit `7a96559b09abfa060e063b4afa248aa7229c8a2d` |
| Home Robot | `habitat-challenge-2023`，commit `9b9b33158a348ad309f9fe78845ab5d4c9dbbecf` |
| Habitat-Sim | conda `aihabitat::habitat-sim-challenge-2023=0.2.3`，headless，build `py3.9_headless_linux_bc7e273926654aac007b421819a305061cc72510` |
| native Python / NumPy | 3.9 / 1.23.5 |

模型侧复用项目 `.venv`。native 环境独立安装上述 Sim、Lab 和 Home Robot 及它们的依赖；只需要 Habitat-Lab，不需要训练 baseline 包。官方 Lab requirements 中 Home Robot 使用 SSH 地址，可先安装固定 commit 的 Home Robot、其余 requirements，再以 `--no-deps` 安装 Lab；不修改上游文件。场景加载和模型前向是后续实际闭环的验收内容，依赖安装成功不代表闭环已通过。

OVON 可使用的通用 Habitat 0.2.4 环境不能直接用于 HM3D-v2：它缺少 Challenge 2023 的速度、相机俯仰和 STOP 接口。HM3D worker 会在构造环境前检查该接口并提示选择专用解释器；使用 `--hm3d-python`（pool）或 `--env-python`（client）指定上述 native 环境，不修改模型推理环境或 OVON 环境。

OVON 命名 RGB 配置沿用实际 Habitat 父类的结构化机制：`attrs` 父类使用 `attrs`，`dataclass` 父类使用 `dataclass`，确保继承图像尺寸、视场角及位姿字段。不要按机器名选择实现。

动态评测的推理文件契约和双机合并不比较 `trainer_state.json`：它包含各训练 rank 的日志状态，不参与推理。权重、normalization 及其他推理配置仍参与一致性检查；合并时忽略文件时间戳。

数据根目录直接包含：

```text
hm3d-v2/
  train/
  val/
  val_mini/
  hm3d -> 已有 HM3D 场景目录
```

`--env-root` 指向这一平铺数据根目录。worker 正常读取所选 split，通过官方 loader 建立 episode 身份，仅在内存映射场景路径。加载后按索引选择前 N 项；显式子集使用 JSON 整数列表 `--episode-indices-file`。不扫描场景完整性、不修改原始 episodes 或场景文件。

## 启动

以下命令从仓库根目录执行，模型环境与 native simulator 环境分别指定。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

# 终端一：checkpoint、统计文件和 prompt 必须是本次实际使用的输入。
.venv/bin/python -m cli online server /absolute/checkpoint \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --normalization-path /absolute/run/normalization.json --normalization-task vln

# 终端二：默认 server /act 端口为 9998；与服务实际端口一致。
.venv/bin/python -m cli online client --backend hm3d \
  --server-url http://127.0.0.1:9998/act \
  --env-root /absolute/datasets/eval/hm3d-v2 \
  --env-python /absolute/native-env/bin/python \
  --eval-split val_mini --episodes 3 --output /absolute/run \
  --action-execute-horizon 8 --action-chunking sync
```

也可由一次性托管入口启动同一 server/client：

```bash
.venv/bin/python -m cli online closed-loop /absolute/checkpoint \
  --simulator hm3d --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --normalization-path /absolute/run/normalization.json --normalization-task vln \
  --env-root /absolute/datasets/eval/hm3d-v2 \
  --env-python /absolute/native-env/bin/python \
  --eval-split val_mini --num-episodes 3 --target 0 \
  --out /absolute/run --port 9998 --gpu 0
```

默认 `--env-config` 使用 该版本中的官方 Stretch task；真实 request 任务固定为 `objectnav`，与显式选用的 `normalization_task=vln` 分开。

### Prompt 与相机

`--prompt` 由 server 加载，client 从服务状态读取 `CURRENT_VIEW_NAMES`，不检查模板文件名或视角数量。未声明具名当前视角时使用 front；声明时按名称和顺序提供真实图像。front 始终保留供历史记忆和 depth 使用，不补造侧后图。

| 使用方式 | `--prompt`（位于 `scripts/configs/prompts/`） | `--env-profile`（位于 `scripts/configs/simulators/`） |
|---|---|---|
| 四视角 + Habitat 对齐 | `cot_10img_current4view.py` | `hm3d__habitat_aligned.yaml`（默认） |
| 单视角 + Habitat 对齐 | `cot_10img.py` | `hm3d__habitat_aligned.yaml`（默认） |
| 单视角 + 官方相机 | `cot_10img.py` | `hm3d__official_stretch.yaml` |

Habitat 对齐相机为宽 640、高 480、HFOV 120°、高度 1.5 m、depth 0–10 m；官方 Stretch 相机为宽 480、高 640、HFOV 42°、高度 1.31 m、depth 0.5–5 m。profile 提供相机参数和可用朝向，worker 只创建实际需要的视角。切换模板不自动改变内参、高度或前视历史配置；缺少所需相机时报配置错误。

具名视角必须来自实际传感器；canonical 顺序为 `front,left,right,rear`，左右由物理朝向测试约束。
HM3D 和 OVON 使用同一相机 profile 校验。宽高为正整数，HFOV 为 `[1, 180)` 度并按 Habitat 接口取整数度。安装高度为有限正数，深度范围满足 `0 <= min_depth < max_depth`。各视角朝向包含三个有限弧度值，pitch 和 roll为零，yaw 可按安装标定。profile 必须包含 front 和 prompt 请求的视角，可用 `name` 标注配置。

OVON 的 `ovon__stretch.yaml` 负责原生任务、机体尺寸、tilt、action space 和 sliding。Enactive worker 使用
500 个原生步的 episode 预算、30° 转角和 0.25 m 前进步长，并按 `--env-profile` 的相机标定构造 RGB 和前视深度。旧原生任务文件仍可加载，这些运行值以 worker 展开后的配置为准。评测输出的 `effective_benchmark_config.json`在 `native` 中记录实际预算、动作几何和 sensor 配置。调度续跑会校验原始任务 YAML 的摘要。恢复已有 OVON run 时，通过 `--ovon-config` 指定该 run 使用的原始文件。

指定历史 checkpoint 的 `DRONE` 统计需要显式的现行格式配置：保留 state min/max，action q01/q99 沿原 16 行分别取 min/max，写入 `schema=navigation_normalization_v1`、`tasks.vln`。配置随该次运行保留，不改 checkpoint，也不在 inference 增加旧格式导入逻辑。

## 动作、预算和结果

- 完整接收 schema-v2 的 `[16,4]` chunk；默认前 8 行积分为局部空间轨迹，由路径跟踪器转换为原生速度动作。H8 是空间规划前缀，不是 8 个环境步。
- HM3D 使用最大线速度 `0.25m/s`、最大角速度 `π/6rad/s`、每 tick `1秒`；student 路径朝向误差不超过 `15°` 时允许前进。普通评测按路径长度和转向需求执行多个 tick；DAgger 每次请求只执行一个原生 tick，再从真实观察重新规划。纯旋转首 tick 使用终点 yaw，短平移采用固定 `1mm` 空间完成容差。
- 固定相机 action 只覆盖原生 pitch 更新，保持各 RGB/depth sensor 的外参；拒绝非零 pitch。零动作至少执行一个零速度 tick；只有模型显式 STOP 调用原生 `velocity_stop`。
- 原生 `max_episode_seconds=0` 关闭 episode 计时；默认 `500` 个环境动作，可通过两种入口的 `--env-max-steps` 覆盖为正整数。共享循环的调用次数上限从环境步预算派生，不额外截断；HM3D 不接受 `--max-act-calls`。RPC/HTTP 故障超时和外层作业时限继续保留。
- 关闭 500 秒限制属于自定义评测预算，使用官方相机也不等同于完全官方配置。使用新的输出目录，不与旧预算的结果混合。
- `client_result.json` 保存逐 episode 结果；`hm3d_execution.jsonl` 按 assignment/dataset_index 记录预测 chunk、选定 waypoint、实际速度与位移；`effective_benchmark_config.json` 保存 prompt 声明的视角、实际 RGB 视角、展开配置、预算和 episode 身份，`policy_server_runtime.json` 保存实际 prompt 路径。
- `result.json` 为 NDJSON，只收录 native 已结束且 `/episode_end` 已确认的结果；`benchmark_summary.json` 保存原生 success/SPL/SoftSPL 均值及完成、错误、部分计数。导航失败 `success=0` 正常记分；服务、执行、缺失结果或协议收尾错误非零退出，保留已取得的 native metrics。

Finite passes and scheduled evaluation use the same native result validator:
`dataset_index`, `scene_id`, and `episode_id` must all match, and every scored
metric must be finite. Malformed JSON objects remain error diagnostics and cannot
complete an episode or enter metric averages.
- 托管入口要求 `TARGET=0`；服务就绪失败后清理自身进程并退出，client hook 不重试。每次有限 pass 使用独立输出目录。

HM3D/OVON 请求通过既有局部 STOP gate 指定 `stop_endpoint_threshold_m=0.1`，其他 client 的默认值不受影响。该阈值约束模型预测轨迹的终点距，不是官方目标成功距离。

DAgger 使用完整四视角，通过 `dagger collect --simulator hm3d` 和显式训练子集接入。固定 viewpoint 的无传感器 shadow teacher 生成 H16 实测轨迹标签，接管执行首个原生动作并核对位姿。固定目标测地距离控制接管进展，官方目标集合距离 `<0.1m` 决定 teacher STOP。单视角表格仅适用于普通评测。暂不提供动态俯仰、dashboard 或 RTC。

### 动态并行入口

动态入口复用共享 scheduler、worker lease、policy replica、有限重试和 resume ledger：

```bash
.venv/bin/python -m cli online hm3d /absolute/checkpoint \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --normalization-path /absolute/run/normalization.json --normalization-task vln \
  --hm3d-root /absolute/datasets/eval/hm3d-v2 \
  --hm3d-python /absolute/native-env/bin/python \
  --hm3d-config benchmarks/HM3D-ObjectNav/configs/benchmark/nav/objectnav/objectnav_v2_hm3d_stretch_challenge.yaml \
  --eval-split val --gpus 0 1 --workers-per-gpu 2 \
  --policy-servers-per-gpu 1 --policy-inference-concurrency 2 --out /absolute/run
```

`--workers-per-gpu` 控制 native 环境并发，`--policy-servers-per-gpu` 控制模型副本数；同卡多个环境可共享一个 replica。`--policy-inference-concurrency` 是每副本的推理并发上限。快照默认关闭，增加 `--save-snapshots` 保存诊断帧和视频。

动态入口按 native dataset index 传递完整 selected population；结果只有在 native terminal result 和 `/episode_end` ACK 都确认后才计入 coverage。

动态 pool 在 metadata probe 中使用与 native worker 相同的官方配置加载及 Hydra 搜索路径。恢复身份涵盖 native loader 实际读入的 episode / goal 元数据、selected population、checkpoint、prompt、显式 normalization、默认或显式 camera profile 的内容摘要、有效环境步预算、action execution horizon 和 seed。`--hm3d-config` / `--hm3d-profile` 的相对路径以仓库根目录为基准。同一任务每次 reset 使用 scheduler 派生的固定 seed；切换上述配置应使用新的输出目录。

`result.json` 仅包含 scheduler 确认完成且通过 native result / ACK 校验的唯一结果。`benchmark_summary.json` 以 `dataset_index`、`scene_id`、`episode_id` 记录 completed / missing coverage；`partial`、`protocol_failures`、`errors` 来自本 Run ledger 指向的失败 attempt，重试成功的历史诊断标记 `recovered=true`，不会重复计入指标。`duplicates` 记录重复完成结果。取消、清理失败或未覆盖全部任务时，summary 不会标记 complete，命令也不会返回成功。完整 ledger 与配置身份位于 `scheduler_state.json`。

2026-10-10 集成验证覆盖 client/worker/policy 合同、原生时钟与 teacher recovery 边界，并使用 Habitat-Sim 0.2.4 对实际 SensorFactory 完成两种相机 profile、三个机身朝向的物理四视角测试。该相机测试没有构造 Challenge-2023 完整任务；HM3D/OVON 真实场景中的模型导航、完整任务评分和多 GPU运行仍需在各自要求的 native 环境执行，不能从这些合同测试推断导航效果。
