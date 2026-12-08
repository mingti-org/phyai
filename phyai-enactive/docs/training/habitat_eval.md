# Habitat 闭环评估

本文记录当前 layerwise action-flow 接入 `benchmarks/Habitat-Navigation-Benchmark` 的在线闭环评测方式。离线 open-loop 评估见 [evaluation.md](./evaluation.md)。

## 评测结构

Habitat 闭环评测由两个进程组成：

| 进程 | 位置 | 职责 |
|---|---|---|
| Enactive server | `<repo>/enactive/runtime/inference/server.py` | 加载模型，接收 canonical observation，返回 schema-v2 canonical h16 action chunk |
| Habitat client | `<repo>/benchmarks/Habitat-Navigation-Benchmark/scripts/eval/eval_main.py` | 运行 Habitat 环境，在本地重建 SE(2)、离散化并执行；逐次调用 `/act`，并在原生 episode 结束后调用 `/episode_end` |

server 不直接跑 Habitat；client 不加载 Enactive 模型。两者通过 `host:port` 连接。Simulator adapter 抽象见 [../closed_loop/simulator.md](../closed_loop/simulator.md)。

DAgger 闭环采集复用同一套 server/client 结构，但默认关闭。只有设置 `ENACTIVE_DAGGER_COLLECT=1` 时 server 才会写 DAgger JSONL；只有额外设置 `ENACTIVE_DAGGER_EXECUTE_CORRECTIONS=1` 时才会把 teacher / oracle correction 返回给 client 执行。详细设计见 [../closed_loop/dagger.md](../closed_loop/dagger.md)。

## 评估解释口径

- Habitat Success/SPL 不能单独证明结构有效；必须和 open-loop 几何、yaw/dy 分布、Oracle Success 与 snapshot 一起看。
- 多帧视觉、Horizon16 和结构化 state 可以提供局部几何线索；free-form generated summary 只能作为消融变量，不能作为可靠 progress/stop state。
- 旧 `video_vit current_only` same-patch residual 变体可能在短直线/局部门洞子任务上拿到高 Success；如果 open-loop yaw/dy 同时坍缩，这类闭环高分只能说明评测集被局部策略覆盖，不能作为结构有效的证据。
- `joint_causal_replace + current_only` 能提高局部接近目标能力时，常见表现是 Oracle Success 高而 Success 低；这说明短期几何有效，但 stop/progress/闭环稳定性还没闭合。

## 数据与环境

在 Enactive 根目录运行 `git submodule update --init -- benchmarks/Habitat-Navigation-Benchmark`。
R2R/RxR preset 从 Enactive 根目录读取以下数据布局。

```text
<repo>/datasets/habitat/
├── r2r/{split}.json.gz
├── rxr/{split}_guide_en.json.gz
└── mp3d/...
```

可以通过软链接挂载 `datasets/habitat`。场景路径以 manifest 里的 `scene_id` 为准。
R2R 对应 `vln_r2r_no_oracle.yaml`，RxR 对应 `vln_rxr_en_no_oracle.yaml`。缺少 R2R manifest 时会出现以下报错。

```text
FileNotFoundError: ../../datasets/habitat/r2r/val_unseen.json.gz
```

当前统一 VLN dataset loader 同时接受 R2R manifest 和 RxR guide manifest。RxR train应使用 `train_guide_en.json.gz`，不使用 follower trajectory 或 `*_gt.json.gz` sidecar。导航必需字段（episode/trajectory/scene/start/goal/reference path/instruction text）仍然严格；顶层 `instruction_vocab` 和 episode 内的 `instruction_tokens` 可以缺失，RxR 的`instruction_id`、`language`、`annotator_id`、`edit_distance`、`timed_instruction`等额外 instruction metadata 会在 loader 边界被忽略。当前 Enactive Habitat
evaluation/DAgger 直接消费 `instruction_text`，不消费预分词 token 或 dataset vocabulary。

Prepared ScaleVLN 使用子仓库的 `scripts/eval/configs/vln_scalevln_no_oracle.yaml`，设置 `SCALEVLN_ROOT` 后，通过既有 `dagger collect --simulator habitat --eval-split train` 及 `--habitat-config` 选择。托管的 `online habitat` 和 `dagger collect` 都以 Enactive 项目根目录（可用 `--repo` 指定）解析相对 `SCALEVLN_ROOT`，并将绝对路径原样传给 catalog 与 evaluator。该 loader 只接受 prepared train manifest，校验 shard 路线/指令计数，将每条 instruction 展开为独立 episode，并把路线内容摘要写入 catalog 身份。它不下载或生成原始数据，也不把这批训练路线当作 R2R/RxR 独立测试集。

Habitat client 使用 Enactive 根目录的 `.venv`。将与该环境匹配的无头 Habitat-Sim
0.2.4 构建、子仓库自带的 Habitat-Lab fork 和精简后的 benchmark 包装入该环境。
安装和导入检查见子仓库 `README.md`。

使用 NumPy 2 时，Habitat-Sim、Magnum 和 Corrade 的 Python 绑定需要用兼容的 pybind11 一起构建。
已用 CPython 3.10、Habitat-Sim `v0.2.4` 和 pybind11 `v2.13.6` 验证相机姿态和固定场景渲染。
以下命令检查当前 `.venv` 的绑定：

```bash
.venv/bin/python -X faulthandler - <<'PY'
import habitat_sim, numpy

print(f"Habitat-Sim {habitat_sim.__version__}, NumPy {numpy.__version__}", flush=True)
sensor = habitat_sim.CameraSensorSpec()
sensor.orientation = [0.0, 0.25, 0.0]
assert list(sensor.orientation) == [0.0, 0.25, 0.0]
PY
```

`enactive online client --backend habitat` 省略 `--env-config` 时使用子仓库的
`scripts/eval/configs/vln_r2r_no_oracle.yaml`。直连客户端执行原生 STOP 后，将 Habitat 的
成功标记、SPL 和距目标的距离保存到回合结果，并通过结束回执同步成功标记。
`enactive online closed-loop` 的
`--habitat-python` 可使用相对 Enactive 根目录的路径，例如 `.venv/bin/python`。

## 两终端运行

### 终端 1：启动 Enactive server

Horizon16 主线示例：

```bash
cd <repo>

CUDA_VISIBLE_DEVICES=0 \
ENACTIVE_SIM_CONTEXT_MIX=none=1.0 \
.venv/bin/enactive online server <repo>/output/<train_name>/checkpoint-XXXX \
  --save-snapshots
```

常用环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `ENACTIVE_SIM_MODEL_PATH` | 必填 | 要评测的模型或 checkpoint |
| `ENACTIVE_SIM_CONTEXT_MIX` | `none=1.0` | 在线推理通常固定为纯 action 模式 |
| `ENACTIVE_SIM_SUMMARY_MODE` | `generated` | `generated`、`empty`、`no_completion` |
| `ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE` | checkpoint `visual_memory.history` | 显式 JSON 采样覆盖，可指定 `num_frames`、`sampling`、`interval_seconds` 或 `views` |
| `ENACTIVE_SIM_PROMPT_PATH` | 自动从 checkpoint / tokenizer 推断 | 手动指定 prompt |
| `ENACTIVE_SIM_METADATA_PATH` | checkpoint-local metadata | 手动指定 `vla_metadata.json` |
| `ENACTIVE_SIM_PORT` | `9998` | server 监听端口 |
| `ENACTIVE_SIM_DEBUG_DIR` | `./output/enactive_sim_debug` | client 未传 debug path 时的 fallback |
| `ENACTIVE_SIM_SAVE_SNAPSHOTS` | `0` | 是否保存 server 侧推理 snapshot |
| `ENACTIVE_SIM_SNAPSHOT_EVERY_N` | `1` | 每隔多少步保存一次 server snapshot；`1` 表示每步保存 |
| `ENACTIVE_SIM_ACTION_NOISE_SEED` | `0` | request-stable action generator 的基础 seed；paired comparison 必须一致 |
| `ENACTIVE_SIM_ACTION_NOISE_NAMESPACE` | `enactive` | 路径无关的噪声流 namespace；baseline/candidate 必须一致，不从 checkpoint 目录名推导 |
| `ENACTIVE_SIM_DISABLE_PAST_ACTIONS` | `0` | 诊断用开关；设为 `1` 时仍保存 history 轨迹调试信息，但不向模型注入 FAST/history action tokens，用来判断闭环左右摆是否由 history token 反馈放大 |

client 会把 `debug_output_path` 放进 HTTP payload，因此正常闭环评测时 server snapshot 会写到 client 的 `--output_path/enactive_server_snapshots/`，而不是 `ENACTIVE_SIM_DEBUG_DIR`。服务端快照和 client 视频分别由各自的 `--save-snapshots` 启用；省略时仍保存必要结果。

stable Gaussian noise 的默认 namespace 固定为 `enactive`，因此仅改变 checkpoint 路径不会改变初始噪声。做 baseline/candidate 对照时两边应省略 namespace，或显式设置同一个`ENACTIVE_SIM_ACTION_NOISE_NAMESPACE=<comparison-name>`。如果需要逐位复现旧版本按目录 basename 生成噪声的历史结果，应把该旧 basename 显式设为 namespace；不能让模型路径隐式进入新评测的 seed identity。

要在浏览器查看 `result.json`、episode 视频、轨迹和 inference snapshot，运行：

```bash
enactive tool run eval/serve_debug_artifacts.py -- \
  <output_path> --host 127.0.0.1 --port 18081
```

工具会在启动前自动把浏览器不兼容的 episode MP4 原地转换为 H.264。

#### 视觉记忆结构实验 {#visual-memory-experiment}

常规 Habitat 评测随 checkpoint 加载视觉结构。在单独的 Python smoke 中，可以对已加载的 VideoViT 模型显式改变因果性，例如使用同一组权重做对照。

```python
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config

experiment = resolve_visual_memory_config(
    checkpoint, use_environment=False,
    experimental_structure_env={"ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_CAUSAL": "false"},
)
model.set_visual_memory_config(experiment)
```

`experimental_structure_env` 也接受 `ENACTIVE_SIM_VISUAL_MEMORY_TYPE`、`ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY` 和 `ENACTIVE_SIM_VIDEO_VIT_OUTPUT_MODE`。仅在实验代码中显式传入的值生效。记录 `experiment` 以复现实验。闭环部署使用保存了目标结构和相应权重的 checkpoint。

### 终端 2：启动 Habitat client

```bash
cd <repo>/benchmarks/Habitat-Navigation-Benchmark

EGL_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONPATH=<repo>:<repo>/benchmarks/Habitat-Navigation-Benchmark \
HABITAT_RGB_REPAIR_ATTEMPTS=50 \
../../.venv/bin/python scripts/eval/eval_main.py \
  --habitat_config_path scripts/eval/configs/vln_r2r_no_oracle.yaml \
  --eval_split val_unseen \
  --policy-host 127.0.0.1 \
  --policy-port 9998 \
  --output_path <repo>/outputs/eval/runXXX_habitat_r2r_enactive_eval \
  --sim_gpu 0 \
  --init_look_down_steps 2 \
  --save-snapshots
```

固定少量 episode 做 apples-to-apples 调试：

```bash
  --eval_episode_ids 70,76,89
```

限制最多 episode 数：

```bash
  --max_eval_episodes 10
```

`--init_look_down_steps` 控制 reset 后先执行几次 `LOOK_DOWN`。sub-R2R 当前默认用 `2`，对应约低头 30 度；如果要保留 Habitat 默认相机俯仰，显式设为 `0`。也可以用环境变量 `HABITAT_INIT_LOOK_DOWN_STEPS` 覆盖默认值。

## 多 GPU worker pool

批量评测统一使用 `enactive online habitat`。`--gpus` 指定物理卡，`--workers-per-gpu`指定每张卡的 Habitat 环境并发；`--policy-servers-per-gpu` 指定模型副本数。多个 worker 可共享一个
policy replica，每个环境有独立 session；`--policy-inference-concurrency` 限制每副本的推理并发：

```bash
cd <repo>

enactive online habitat output/<model_dir>/checkpoint-34300 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --out outputs/eval/runXXX_r2r_val_seen \
  --habitat-config scripts/eval/configs/vln_r2r_no_oracle.yaml \
  --eval-split val_seen \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --policy-servers-per-gpu 1 --policy-inference-concurrency 8 \
  --base-port 12000
```

固定 canary 使用 `--target` 和 `--ids`。`--target 0` 且不传 `--ids` 表示完整 split。默认只保存必要结果；需要 client 视频与 server snapshot 时传 `--save-snapshots`。

普通评测续跑时把同一个动态 Run 目录同时作为输出和 `--resume-from`。launcher 从`scheduler_state.json` 恢复 episode lease 与尝试次数，只认可当前已提交 lease 的结果；worker 可以按本次指定的 GPU/并发数重建。不能把多个独立 Run 的散落 `result.json` 当作同一次续跑：

```bash
enactive online habitat output/<model_dir>/checkpoint-34300 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --out outputs/eval/runXXX_r2r_val_seen \
  --resume-from outputs/eval/runXXX_r2r_val_seen \
  --eval-split val_seen \
  --gpus 0 1 4 5 \
  --workers-per-gpu 8 \
  --policy-servers-per-gpu 1 --policy-inference-concurrency 8 \
  --base-port 12000
```

### 跨节点合并完整 split { #merge-full-split }

各节点完成互不重叠的 episode 子集后，使用完整原生 catalog 验证并汇总：

```bash
uv run python -m scripts.entrypoints.eval.merge_habitat_split \
  --catalog outputs/eval/node_a/catalog_probes/<full-probe>.json \
  --source outputs/eval/node_a \
  --source outputs/eval/node_b \
  --output outputs/eval/merged_val_unseen
```

`--catalog` 必须包含目标 split 的全部 episode。动态 Run 的 `catalog_probes/` 同时保存完整探测结果和`*-selected.json` 子集，合并时使用完整探测结果。每个 `--source` 必须是已完成的动态 Run 目录，并保留`scheduler_state.json`、`run_manifest.json` 和 `attempts/`。节点结果可整目录复制到汇总机器；提交指针中的原始绝对路径用于校验，实际读取复制后目录内当前 lease 的 `result.json`。输出目录必须不存在或为空，且不得与任何 source 相同、位于 source 内或包含 source。重复汇总须选择新目录，不会覆盖已有产物或删除旧完成标记，也不会改写已提交的原生结果。

合并逐条校验 `(scene_id, episode_id)` 与完整 catalog、ledger/manifest、当前 lease 的 `completion.json`、原生终止状态和有限 metrics，并要求节点之间无重叠、合起来无缺失或额外 episode。只读当前已提交的
attempt，不递归收集陈旧或未提交结果。checkpoint 路径、model file 集合/大小/内容 SHA-256、prompt/runtime摘要、执行合同、native config 与成功阈值必须一致。model file 必须包含合法内容 SHA-256；复制导致的 `mtime_ns` 差异不影响身份，缺少内容摘要的记录不能证明推理文件相同。共享 `inference_contract` 流式计算权重和配置摘要，不为历史结果补写内容证明。

通过后写出 `result.json`、summary、`coverage.json`、`run_manifest.json` 与`EVALUATION_COMPLETE_<split>`；失败不发布新的汇总或完成标记。旧 `--expected`、`--split` 和`--success-distance` 合并参数已移除：计数不能代替成员校验，split 与阈值分别由 catalog 和已验证的运行合同拥有。静态评测或没有完整 ledger 的旧产物不支持此严格合并入口。

## 输出目录

Canary 评测统一先按训练输出目录归档，再按 checkpoint 归档：

```text
outputs/eval/canary/
└── <output_dir_name>/
    └── ckptXXXXX/
        ├── open_loop/
        └── closed_loop/
```

其中 `<output_dir_name>` 是训练输出目录 basename，例如 `output/enactive_ovon_h16_mix_b10_discrete_frominit_fixedtraj_20260611` 对应 `enactive_ovon_h16_mix_b10_discrete_frominit_fixedtraj_20260611`；`ckptXXXXX` 来自 `checkpoint-XXXXX`。开环 `eval data` 直接写入 `open_loop/`，Habitat/sim 闭环直接写入 `closed_loop/`，不要再在其下套一层测试名目录。若同一 ckpt 同一类型需要重跑，先归档或删除旧目录，再把新结果写入对应目录。

以 `--output_path <repo>/outputs/eval/runXXX_habitat_r2r_enactive_eval` 为例：

```text
outputs/eval/runXXX_habitat_r2r_enactive_eval/
├── result.json
├── summary.json
├── metrics_summary.json
├── run_manifest.json
├── scheduler_state.json
├── catalog_probes/
├── topology/gpu_<id>/          # policy replica / worker 进程产物
└── attempts/<task>/<lease>/    # 以 scheduler journal 中的实际路径为准
    ├── result.json
    ├── completion.json
    ├── vis/                   # 启用快照时的视频
    └── enactive_server_snapshots/
```

server 侧每步 inference snapshot、episode 原始 RGB 帧、episode 结束时保存的视频/整段轨迹都使用 `<episode_id>_<instruction>` 目录名，例如 `70_Go_through_living_room_through_the_door`。Habitat evaluator 先执行 STOP 或等待环境终止，再计算原生指标并生成启用的 `vis/` 视频。收到 `/episode_end` ACK 后，直接运行会把回合追加到 `result.json`。动态调度会先原子写入当前 lease 的 `result.json`，再写入 `completion.json`。协调器验证两份文件后接收该回合。连接中断后，同一 lease 重报时必须复用已经发布的结果。若协调器明确拒绝无效结果，仍可更正再提交。续跑会重新执行尚未确认结束的回合。server 在后台写入完整快照，同一个 `/episode_end` 的重试复用回执。

Habitat 原生 `vis/` 视频与 `enactive_server_snapshots/` 下的 server debug artifact 是两个不同 owner：前者用于 benchmark 报告，后者用于模型输入/轨迹诊断。server artifact 写入失败只出现在 `/health` 的 `artifact_failed` 和 server log 中，不改写已经生成的 Habitat 原生指标。

默认不再额外保存 `_client_observations/` 和 `infer_*_frames/`，避免闭环 canary 产生大量重复小文件。需要排查 Habitat client 发给 server 的原始 RGB 时，可以临时设置 `HABITAT_SAVE_CLIENT_OBSERVATIONS=1`。

`result.json` 是 JSONL，每行一个 episode。直接启动原生 evaluator 续跑时，完整记录会保留，被中断的最后一行会在追加前丢弃，相关 episode 会重跑。常用字段如下。

| 字段 | 说明 |
|---|---|
| `episode_id` | Habitat episode id |
| `success` | 是否成功 |
| `spl` | SPL |
| `ne` | navigation error |
| `min_distance` | 本条轨迹执行过程中离目标最近距离 |
| `path_length` | 本条轨迹实际走过的物理路径长度 |
| `shortest_path_length` | episode 标注的 shortest/geodesic path length，用于离线重算 SPL |
| `stopped` | episode 结束前最后一个模型动作是否为 STOP |
| `success_distance` | 本次 Habitat 原生 Success/SPL 使用的成功阈值 |
| `steps` | episode 执行动作步数 |
| `episode_instruction` | 原始指令 |
| `ndtw` / `ndtw_contract` | 启用密集轨迹评测时的逐 episode 分数和 GT 身份 |

闭环 evaluator 还会写 `metrics_summary.json`，这是后续读指标的稳定入口：

| 字段 | 说明 |
|---|---|
| `metrics_by_threshold.1m` | `sr/spl/os/ne/count/threshold_m` 的 1m 口径 |
| `metrics_by_threshold.3m` | `sr/spl/os/ne/count/threshold_m` 的 3m 口径 |
| `native_success_distance_m` | 本次 Habitat config 真正传给原生 `success/spl` measure 的阈值 |
| `legacy` | 原生阈值的 `sucs_all/spls_all/oss_all/nes_all/length/success_distance` aggregate |
| `completed_total` / `teacher_unavailable_total` | 已完成 episode / 已接受的 teacher unavailable 数量 |
| `ndtw` / `ndtw_valid_count` / `ndtw_contract` | 已完成 episode 的 nDTW 均值、计分数和 GT 身份 |

带有明确 `termination_kind` 的记录，如果某个阈值等于本次 Habitat 原生 `success_distance`，`metrics_by_threshold` 会直接使用 Habitat 原生 `success/spl/os/ne` 字段；其他阈值以及没有 terminal status 的历史记录，会根据 `stopped`、`ne`、`min_distance`、`path_length` 和 `shortest_path_length` 离线重算。离线 SR 要求模型 STOP 且最终距离 ≤ 阈值，OS 要求最小距离 ≤ 阈值。

指标只统计已完成 episode，`accepted_teacher_unavailable` 单独计数，不进入成功率分母；未知 terminal status 会报错。非有限距离或无效路径长度会列入 `invalid_episode_ids`，此时 aggregate `spl/ne` 为 `null`，不能当作有效零分。合并按 `(scene_id, episode_id)` 去重，resume 不会重复计分。

### 启用密集轨迹 nDTW

在所用 Habitat YAML 的 `defaults` 中，于 `_self_` 前加入 `ndtw` 测量项。

```yaml
- /habitat/task/measurements:
  - ndtw
```

在 `habitat.task.measurements` 下配置对应 split 的 dense VLN-CE GT 绝对路径。

```yaml
ndtw:
  gt_path: /datasets/vln/val_unseen_gt.json.gz
```

GT 文件以 episode ID 为键，每个 episode 含有 `locations`，值为非空的有限 XYZ 坐标列表。评测用 Habitat 原生坐标，跳过连续相同的位置，以半径 1、三维欧氏距离执行 FastDTW。归一化固定使用 3 米，与 `success_distance` 独立。

静态续跑、托管续跑和分片合并都绑定 GT 压缩文件的 SHA-256。切换 GT 后使用新的输出目录。默认配置关闭 nDTW，缺少 dense GT 的旧 RxR 配置也默认关闭。未启用时新记录写入 `null`，历史未绑定 GT 的 `ndtw` 值不进入汇总。

### 历史汇总兼容性

旧 paired validation curve 报告保留这些 `null`；任一比较值缺失时，其差值也为 `null`，Markdown 显示 `N/A`。
watcher 的 failure bucket 报告也只分类已完成 episode，并单独报告 teacher unavailable 数量和原因；空 bucket 的统计保留 `null`，Markdown 显示 `N/A`。

历史 `tools/eval/consolidate_closed_loop_8shard.py` 和 subset 工具使用同一个 result/metrics owner；为兼容旧报告，8-shard 输出继续使用大写 `SR/SPL/OS/NE` 字段并额外保留 `2m` 口径和 shard diagnostics。`shard_counts` 统计去重前的完整记录数，`duplicate_episode_ids` 包含 shard 内和跨 shard 重复项；未写完的 JSONL 尾部不计数。

server snapshot 中重点看：

| 字段 / 段落 | 说明 |
|---|---|
| `[summary_used]` | 当前 step 进入 prompt 的 summary |
| `[summary_generated]` | 当前 step 模型新生成的 summary |
| `[summary_active_after_step]` | carry-forward 后的缓存 summary |
| `continuous_action` / `chunk_execute_horizon` | server 返回的完整 canonical chunk 与本轮 client 执行前缀 |
| 下一请求的 `observation.executed_actions` / client log | Habitat client 实际离散化并成功执行的 primitive；server 的 `*_actions_discrete` 在 chunk 路径可为空 |
| `[predicted_full_traj_xyzyaw]` | 模型连续轨迹输出 |
| `[hist_tokens]` / `[hist_abs_xyzyaw]` | 历史动作 token 与可视化轨迹 |

Habitat h16 chunk 是空间 lookahead，不是等频 controller action。虽然 navigation handler 能消费 trained RTC
prefix，当前 Habitat backend 没有可返回实际 committed canonical prefix 的 temporal commit，因此`enactive online habitat` 使用同步 chunk follower；不要把 `chunk_execute_horizon=8` 解释成 8 个可与推理并行的固定周期。

## Horizon 与历史动作

训练数据 YAML 的两个 horizon 需要区分：

| 配置 | 例子 | 语义 |
|---|---:|---|
| `key_action_horizon` | 8 | CE/R2R 先取的关键动作数量 |
| `action_horizon` | 16 或 32 | 插值后进入模型和 generator 的目标长度 |

旧 32-horizon checkpoint 使用 `action_horizon=32`。当前 Horizon16 配置使用：

```text
scripts/configs/data/gr00t__ce_r2r_rxr__h16.yaml
```

在线 Habitat server 会从 checkpoint 的 `action_tokenizer_config.json` 和 `config.json` 自动恢复：

| server 内部量 | 来源 | 作用 |
|---|---|---|
| `HIST_KEY_ACTION_HORIZON` | `K_hist` / `hist_action_horizon` | 从在线 history cache 中取多少个 raw past action |
| `HIST_TOKEN_HORIZON` | `H_fut` / `action_horizon` | 将 raw past action 平滑插值成多少个 hist token 输入 |

Horizon16 checkpoint 必须保留 16 个动作历史。图像历史仍可以是 8 帧，但 action history cache 不能被 `num_history=8` 截断，否则前 8 个 past action 会变成 padding zero，和训练不一致。

## Summary 模式

`ENACTIVE_SIM_SUMMARY_MODE` 用于 summary ablation：

| 模式 | 行为 | 用途 |
|---|---|---|
| `generated` | 在线生成 `<summary>` 并 carry-forward | 默认闭环；测试真实在线记忆 |
| `empty` | prompt 不带 summary | 判断模型没有记忆时是否游走 |
| `no_completion` | 过滤 `reached/stopped/waiting` 等完成态 summary | 判断 completion summary 是否导致早停 |

当前实验结论：summary 是强控制信号，但自由文本 completion summary 会污染 stop。`empty` 通常不早停但会游走，`no_completion` 能减少早停但不能提供稳定 remaining-goal。

## 常见问题

| 现象 | 优先检查 |
|---|---|
| `ModuleNotFoundError: habitat_sim` | 仓库 `.venv` 是否已装入匹配的 Habitat-Sim 构建 |
| 设置相机姿态时进程退出 `139` | 在当前 `.venv` 执行上面的绑定检查。NumPy 2 环境使用同一版兼容 pybind11 重编三套绑定 |
| 找不到 `val_unseen.json.gz` | `datasets/habitat/r2r/val_unseen.json.gz` 是否指向真实数据 |
| server snapshot 未写入本次输出 | client 是否传了 `--output_path`，以及 `HTTPTrajectoryClient` 是否带 `debug_output_path` |
| understander frame 黑屏或花屏 | 临时设置 `HABITAT_SAVE_CLIENT_OBSERVATIONS=1` 后重跑，检查 client 发送 RGB 是否 contiguous uint8；必要时调大 `HABITAT_RGB_REPAIR_ATTEMPTS` |
| 很快 STOP 但 NE 很大 | 看 `[summary_used]` 是否提前出现 completion 语义，以及 `pred_endpoint_dist_m` / stop gate 是否允许了短轨迹停止 |
| `empty/no_completion` 跑满 500 步 | 说明 stop 被拦住但 remaining-goal 不足，需要 structured progress，而不是继续调 stop 阈值 |

## 推荐调试顺序

1. 先固定 `--eval_episode_ids 70,76,89`，保证不同模式 apples-to-apples。
2. 跑 `generated`，记录 NE、steps、completion summary 使用情况。
3. 跑 `empty` 和 `no_completion`，判断 failure 是早停还是游走。
4. 只在固定 episode 上确认收益后，再扩大到 stopped subset 或完整 `val_unseen`。
