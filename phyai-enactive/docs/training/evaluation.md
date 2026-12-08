# 评估体系

评估入口应复用训练保存的 checkpoint config 和 `vla_metadata.json`。数据加载、prompt、tokenizer、action norm、action reference frame 都不能在 eval 脚本里另写一套。

checkpoint sidecar 的解析由 `enactive/core/checkpoint/loading.py` 统一拥有；评估和在线推理直接使用该模块。离线评估从所选 checkpoint 内读取 `normalization.json` 和动作 tokenizer，不从父目录继承其他运行的文件。导航评估和部署使用同一套 `state_input_mode` 解析规则。带版本的 manifest 与 `config.json` 声明冲突时，加载失败并列出冲突来源。部署诊断仍可用 `ENACTIVE_SIM_STATE_INPUT_MODE` 显式覆盖该值。单样本和 batch evaluator 均直接调用公共模型注册器；注册失败会终止初始化并保留原始错误。导航单样本、batch 和操控 evaluator 都保留 checkpoint 的参数 dtype，并复用在线推理的精度检查。选择 FP32 计算时，浮点参数必须为 FP32，且不能有 BF16/FP16 浮点 buffer；否则在加载阶段报告`requires FP32 model parameters`，列出冲突 tensor。评估不会按计算精度或 CPU 设备自动转换参数：需要 FP32 计算时使用显式导出的 FP32 checkpoint，低精度计算则选择模型支持的 BF16/FP16。

## 离线评估

入口：

```bash
uv run python -m cli eval data output/<train_name>/checkpoint-xxxx \
  --dataset-path ./datasets/InternData-N1/exp/VLN-CE-r2r \
  --samples 5 \
  --device cpu
```

实际参数见 `uv run python -m cli eval data --help`。导航单进程的默认目录名包含数据集、checkpoint、context、轨迹口径和推理步数。batch 评估根据 checkpoint 和 Data YAML 的绝对路径以及数据源选择生成 `outputs/eval/eval_trained_data_<id>_batch`，并在启动时记录路径。指定 `--output` 可直接选定最终目录。重复运行会复用选定目录并更新同名产物。

导航单进程汇总只统计有动作标签的样本。空选择或全部样本缺少可评动作时，ADE、FDE 和轨迹成功率显示为 `N/A`。报告列出所选样本中跳过动作评分的索引。导航的轨迹汇总以可评样本为单位。

导航单进程和 batch 均逐样本独立推理，接受 `--action-chunking auto` 或 `sync`。`--inference-runtime` 和 RTC 参数需要关节位置 checkpoint，导航评估会在加载模型权重前拒绝这些参数。

启用文本目标评分时，单进程和 batch 都用具备可解析参考目标的样本计算目标相关成功率。三轴坐标均有限才视为可解析。参考有效而预测无法解析时计为预测失败。数值目标误差使用预测和参考都可解析的样本，缺少可评数据时显示 `N/A`。

终点到参考目标的距离在 Generator 坐标系中计算。评估保留数据提供的两路相机世界位姿精度，把 Understander 文本参考目标投影到轨迹所在的坐标系。终点到达率和与教师的对比只统计可投影的参考目标，报告同时列出可解析和可投影的样本数。

导航评估以 FP32 保留参考动作，物理单位的反归一化使用至少 FP32 精度，轨迹位置和距离使用 FP64 评分。预测或参考动作含有非有限值时，评估停止并报告样本索引及出错一侧。

导航评估核对已读取的样本数和选样数。若数据加载提前结束，命令返回失败并报告计数。使用 `--workers` 启动依赖本地 Unix socket 的 DataLoader 时，评分前会检查 socket 能否创建。若当前 `TMPDIR` 太长，改用短的可写路径，或传 `--workers 0`。

单进程和 batch 的导航数据均使用评估图像变换。随机色彩增强关闭，已配置的裁剪使用中心位置。

原生 sharded 导航数据先选定有序样本引用，再交给 DataLoader 读取。在固定数据配置和 seed 下，改变 `--workers` 或 batch 推理批大小时，逻辑前缀使用同一批样本和顺序。带 DAgger 或 VQA 的外层混合流按其交付顺序选样。

同一输出目录的导航单进程、`--batch` 和关节评估共用 `.open_loop.lock`。开始评分前统一清除旧报告、`eval_indices.json`、`partial_<rank>.json` 和数字样本编号命名的评估 PNG、GIF。导航单进程在输出目录内暂存报告和 PNG，待汇总写完且 PNG 就位后，再原子发布 `inference_metrics_detailed.txt`。报告头记录 checkpoint、数据配置和 seed，`Visualization (Sample …)` 行列出本次成功生成的 PNG。中断可能留下本次尝试的隐藏暂存目录。

导航 `--batch` 在数据预检和 worker 中使用同一套 checkpoint 视觉历史解析。没有可评值的汇总指标和进度中的 ADE、FDE 显示为 `N/A`，实测零值仍显示为零。启动器清理后发布本次 `eval_indices.json`。各 worker 每次原子更新进度分片，写盘中断时保留上一份完整进度。所有 worker 完成本次分片并通过合并后，启动器一次性发布 `inference_metrics_detailed.txt`。中断后可能留下本次索引、部分分片和 PNG。

批量启动器使用 `--seed` 选择样本，并将相同的 seed 传给预检和各 worker 的数据构建。`eval_indices.json` 保留按分片前的选择顺序记录的索引，包括显式 `--sample-indices` 的传入顺序。`--context-mix` 由各 worker 使用当前 prompt adapter 解析。

导航推理使用 `--seed` 初始化 PyTorch 随机流。单进程使用原始 seed，批量评估按 rank 偏移。回放高斯采样时保持设备、分片、批大小和样本顺序一致。

`--dataset-path` 在导航和关节评估中都只选择指定数据源。可以用 `--dataset-config` 同时选择 adapter 或数据 profile。批量导航的预检与 worker 使用同一份解析后的数据配置。

离线评估和在线部署默认使用 checkpoint 声明的推理步数，未声明时使用 4 步。两条命令都可用 `--inference-steps` 为本次运行指定正整数。

离线评估按 checkpoint 的结构化 action metadata 自动选择口径：

| 内容 | 说明 |
|------|------|
| 导航 pose | pred / gt 的 XY 轨迹；ADE、FDE、长度比例、heading 等 |
| 机械臂 joint position | 每个样本只保存一个 GIF。上半区显示可用相机和逐动作维度 Pred/GT 曲线。注册机器人 FK 可用时，下半区播放 GT/预测双骨架。报告记录 MAE、RMSE、final-step MAE 和逐维误差 |
| 文本输出 | CoT / summary，如当前 context 需要生成 |
| metadata | 从 checkpoint-local `vla_metadata.json` 读取 |

ManuFacet 的机械臂实例对 8 个固定 H50 窗口分别计算对数据动作的 MAE 和对官方策略的 RMSE。实测页提供逐窗口、逐步和逐动作维度的图，以及固定噪声复跑与更换噪声种子的结果。[固定窗口动作与噪声复测](../experiments/pi05-manufacet-2026-11-28/open_loop.md) · [训练前后对同步官方策略的 RMSE](../experiments/pi05-manufacet-2026-11-28/alignment.md)

`enactive eval data` 只有一个任务入口。它先交叉校验`checkpoint_manifest.json.runtime.online_policy_contract` 与 `vla_metadata.json` 的结构化 action
metadata，再选择评测合同，不按模型名、数据集名或配置文件名猜测：navigation checkpoint 使用
pose 轨迹指标和 XY 可视化，manipulation checkpoint 使用逐关节指标和 Trajectory Studio 注册 FK 可视化。导航接受 `step_delta` 和 `chunk_anchor`。关节位置接受 `chunk_anchor` 和 `absolute_target`。可视化使用各自已还原的物理坐标。`--batch` 多 GPU evaluator 用于导航 pose 评估，关节位置评估使用默认入口。

机械臂示例：

```bash
enactive eval data output/<train_name> \
  --metadata-config scripts/configs/data/joint_position__<dataset>__h10.yaml \
  --samples 8 \
  --seed 42 \
  --inference-steps 10 \
  --cuda 4 \
  --device cuda:0 \
  --output outputs/eval/canary/<train_name>/ckptXXXX/open_loop
```

`joint_position` 评测复用在线 manipulation policy 的 model-owned input/infer/decode
hooks。`absolute_target` checkpoint 直接使用物理 action；`chunk_anchor` checkpoint 先在训练 model space 中构造
state-anchor delta，再依据 checkpoint 的 `delta_mask` 将预测和 GT 都还原到绝对关节位置后计算指标、绘图和执行 FK。`action_is_pad` 标记的 episode 尾部补齐步不计入误差。MAE 和 RMSE 在全部有效动作步上计算，final-step MAE 按样本等权。逐条报告保留数据源、episode 和帧标识，可用它们另行计算 episode 等权的统计。未显式指定 `--sample-indices` 时，关节评估要求正整数 `--samples`。

误差使用 FP64 累计，评分值和 JSON 报告均要求数值有限。

物理评估在加载模型前核对 checkpoint 与评估 Data 的动作表示、delta mask、机器人、动作参考系、state/action 轴序及单位和夹爪约定。Data 须提供具名的 state 和 action 轴。旧 checkpoint 缺失的轴名可从 Data 补充，已有轴名须逐轴吻合。`robot` 与 `master` 参考系相异时拒绝评分。两端同为 `master` 时，指标使用主臂绝对目标，报告在 `action_space.reference_frame` 中标明该帧。若 checkpoint 声明了主臂到机器人坐标的标定，评估 Data 须声明相同的标定。主臂目标只绘制关节曲线，机器人 FK 使用 `robot` 帧的目标。

输出包含 `eval_indices.json`、`open_loop_metrics.json`、逐维文本汇总，以及每个样本一个 `sample_XXXXXX.gif`。GIF 上半区显示可用相机和逐维绝对关节曲线。注册 FK 可用时，下半区帧数为有效动作步数加一，首帧是当前状态，后续帧各显示一个有效 action target。画面中的源时间偏移按数据集的名义 FPS 计算，GIF 使用独立的播放帧率。`open_loop_metrics.json` 同时保存 absolute-target 和 model-space 数组，便于检查转换合同。GT 和模型预测的左右末端轨迹均从首帧的当前末端位置开始，以固定视角和固定空间尺度叠加当前状态、GT 与模型预测骨架。

关节评估清理输出目录后发布本次 `eval_indices.json`，在结果写完后发布 `open_loop_metrics.json`。中断的尝试可能仅留下索引和部分可视化。读取完成结果时，以 `open_loop_metrics.json` 中 `samples[].visualization` 列出的文件为准。
GIF 使用 Trajectory Studio 的同一套 FK，坐标为注册机器人支撑系的 FLU 米制坐标；它不会把关节向量前三维当作 XYZ。

### 关节 RTC open-loop

`enactive eval data` 的 `--action-chunking` 默认是 `auto`：checkpoint 的`rtc_training_max_delay_steps>0` 时可使用 `trained-prefix` RTC；PI 模型即使没有该训练字段，也可通过`--rtc-strategy training-free` 使用推理期 guidance。旧 checkpoint、无可用 `rtc_strategies` 或显式 `sync`保持逐样本独立推理。需要明确做 A/B 时分别运行：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking sync \
  --samples 50 \
  --output outputs/eval/<case>_sync

enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/<case>_rtc

enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy training-free \
  --rtc-max-prefix-steps 5 \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/<case>_rtc_tf
```

RTC evaluator 按数据源、episode 和原始帧顺序取样，通过数据层映射回现有混合数据集下标；训练用的确定性重排不会改变评估中的时间顺序。`--sample-indices` 仍指这些混合数据集下标，显式提供时保留传入顺序。默认按执行窗口 `s` 选择同一 episode 内相隔 `s` 帧的样本，按`d=min(D,s-1,H-s)` 把上一预测的未执行 `[s:s+d]` 后缀作为下一次模型前缀；training-free 的 `D` 默认是 5，也可由 `--rtc-max-prefix-steps` 覆盖。它不读取当前样本的 GT action 充当前缀。跨数据源、跨 episode、frame 不连续或第一条样本都会清空状态。配置 `sample_fraction` 时只取已选入子集的帧；若下一目标帧不在子集中，跳到后续可用帧并断开衔接。当前只支持默认 physical joint-position evaluator，不支持 navigation `--batch`。显式 `rtc`要求选定策略可用且 `d>0`；`sync` 是无异步状态链的基线。该 overlap 公式与 online Client 共用同一实现，不维护 evaluator 专属约束；online Client 还会按实际策略 latency 对本轮 `d` 做上限内裁剪。

骨架动图只在 `robot_type`、完整 state/action 轴名和 Studio 注册模型精确匹配时生成。未知机器人需要在数据集内提供 `meta/studio_robot.yaml` 和 URDF，不能在评测代码里按数据集名称猜几何。无法匹配时仍保存包含可用相机和逐维曲线的单帧 GIF 与数值指标，`open_loop_metrics.json.kinematic_animation`会记录跳过原因。维度名称优先来自 data build metadata；新 checkpoint 会把
LeRobot `features.action.names` 写入 `vla_metadata.json`，旧 checkpoint 则在提供显式 data
config 时从数据 metadata 补齐。机械臂指标不使用导航的米制 ADE/FDE，也不读取 `drone`
normalization。

## Habitat 闭环评估

Habitat 闭环评估现在使用 server/client 两进程：

| 进程 | 入口 | 说明 |
|---|---|---|
| Enactive server | `enactive/runtime/inference/server.py` | 加载 checkpoint，通过 HTTP `/act` 接收 canonical observation 并返回 canonical h16 chunk；不感知 Habitat |
| Habitat client | `benchmarks/Habitat-Navigation-Benchmark/scripts/eval/eval_main.py` | 跑 VLN-CE Habitat 环境，连接 server |

最短命令和排查见 [habitat_eval.md](./habitat_eval.md)。这里强调评估一致性：

当前评估口径：不要只看 Habitat Success/SPL。对导航模型必须同时检查 open-loop 几何、yaw/dy 分布、OS-Success gap 和 snapshot。旧 `video_vit current_only` 变体可能在短段闭环上拿到高分，但 open-loop yaw/dy 已坍缩；这种结果不能作为结构有效的证据。

- server 从 `ENACTIVE_SIM_MODEL_PATH` 读取 checkpoint-local `config.json`、`vla_metadata.json`、`action_tokenizer_config.json`。
- und-state / video_vit checkpoint 会从 config 自动恢复 `state_input_mode` 和 `visual_memory`；具体输入约定见 [state_input.md](../architecture/state_input.md) 和 [visual_memory.md](../architecture/visual_memory.md)。
- client 输出目录的 `enactive_server_snapshots/` 保存每步推理输入、summary、hist token 和连续轨迹；Habitat 原生离散动作以 client log 及下一请求的 `executed_actions` 为准。
- `--save-snapshots` 会把 Habitat episode 视频写到 client `--output_path/vis/`。
- client 使用 Enactive 根目录的 `.venv` 和已安装的 Habitat-Sim。
- stochastic action generator 的 paired comparison 必须使用相同 action-noise seed 与 namespace；默认 namespace 为路径无关的 `enactive`，checkpoint/output 目录名不得成为噪声变量。

### Horizon16 注意点

Horizon16 checkpoint 的局部轨迹更短，但在线输入必须和训练对齐：

| 量 | 来源 | 在线要求 |
|---|---|---|
| `action_horizon` / `H_fut` | checkpoint `config.json` / `action_tokenizer_config.json` | generator 输出长度、hist token 插值长度 |
| `K_hist` / `hist_action_horizon` | `action_tokenizer_config.json` | 在线 action history cache 至少保留这么多 raw delta |

图像和动作历史由 server 按 checkpoint 的运行契约维护。

### 摘要消融（Summary ablation） {#summary-ablation}

`ENACTIVE_SIM_SUMMARY_MODE` 支持：

| 模式 | 用途 |
|---|---|
| `generated` | 真实在线 carry-forward summary |
| `empty` | 关闭 summary，验证没有记忆时是否游走 |
| `no_completion` | 过滤完成态 summary，验证 premature stop 是否由 summary 放大 |

评估时不要只看 success/SPL。调试阶段至少同时看 `NE`、`steps`、`actions=[0]`、completion summary 使用率和 snapshot 图像质量。

## 数据配置与测试集

训练使用的 data config 必须在评估时作为外部实验输入显式指定；norm stats 和 tokenizer metadata则应来自该训练 checkpoint。可以在 eval 时只选某个测试数据根目录，例如训练用`gr00t__ce_r2r_rxr__h32.yaml`，测试只读取 `VLN-CE-r2r`，但不能从 checkpoint 或仓库默认值猜测训练数据配置。

## 常见排查

| 现象 | 优先检查 |
|------|----------|
| 轨迹尺度明显不对 | action norm stats、q01/q99、`step_delta` / `chunk_anchor` / `absolute_target` 表示 |
| yaw 抖动或方向反 | yaw wrap/unwrap、circular yaw loss、插值函数 |
| 训练 loss 正常但 eval 很差 | `vlm_und_causal`、prompt、hist action token 来源 |
| 不同 backend 输出不一致 | pre-DataLoader 字段对齐测试 |
| 找不到 metadata | checkpoint 是否包含 `vla_metadata.json`，并显式传入外部 `--metadata-config` |
| 机械臂图仍是 XY 平面 | `vla_metadata.json` 是否包含结构化 `joint_position.modalities.action` |
| Habitat 很快 stop 但 NE 很大 | summary 是否提前 completion，planner 是否把短轨迹转成 `[0]` |
| Habitat 不早停但 500 步游走 | remaining-goal / progress state 不足，不是单纯 stop 阈值问题 |

旧的集中式 metadata 目录已经不作为默认依赖。如确需重建，应按 checkpoint-local metadata schema 重新生成。

## 开环输入一致性（Open-loop input parity） {#open-loop-input-parity}

Single-sample and batched evaluation share prompt rendering and the model-call builder. Each sample retains its summary context, optional state prompt, visual/geometry memory inputs, and action history. When an action tokenizer is attached, the same history is supplied for top-level history-token injection. Evaluation always uses end-to-end inference; teacher-forced goal and sanity-filter modes are removed. Missing ground-truth actions still skip action metrics.
