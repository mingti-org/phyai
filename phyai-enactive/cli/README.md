# Enactive CLI

SFT 和 RLT Stage 1 使用 `enactive train [MODEL DATA] --runtime RUNTIME --init CHECKPOINT`。Stage 1 用 Model 选择表征结构，用 Data 选择示范与动作合同，用 SFT Runtime 选择损失与更新；`--accelerate` 可另选分布式拓扑。`--init` 从完整策略开始新训练，`--resume CHECKPOINT` 恢复训练状态。有组件权重时可用 `enactive ckpt export-init --help` 查看如何组装初始策略。

`enactive train` 按文件内容分发。用 `--runtime` 指定普通 SFT Runtime，或声明 `runtime.recipe: offline_actor_critic` 的离线 Runtime。离线准备按 checkpoint 提取特征，拟合用 `--model` 显式指定带 `rlt_head` 的完整 Stage 2 Model。在线作业用 `--config JOB` 和 `algorithm.name` 选择算法。旧 Actor 拟合作业在文件中声明特征缓存和留出 episode。`--config YAML` 也接受 Runtime 文件。未提供配置时仅普通 SFT 使用原有默认值。旧分组拼写仅用于兼容已有脚本。[训练命令索引](../docs/cli.md)

与 Model 和 Runtime 配置路径一样，`--config` 接受绝对路径或相对于 `--repo`（默认项目根目录）的 YAML 路径。在线作业内的 `runtime:` 文件引用以作业 YAML 所在目录为基准。

`train validate JOB`、`train plan JOB` 和 `train --config JOB` 均接受相对于 `--repo` 的作业路径。使用 wheel 运行时，Model preset、RLinf 子模块和相对输出目录也从所选仓库解析。

模型运行时按四种架构选择：`layerwise`、`conditioned`、`generator`、`understander`。
普通 PaliGemma 初始化和官方 π₀-FAST 导入共用 `understander-paligemma-native-und` 与 `autoregressive-action-fast` Runtime。
使用官方权重时，可用别名 `pi0-fast` 并显式选择 FAST Prompt。其他系列可查[模型别名表](../docs/configuration/index.md#model-preset-aliases)。
动作 Token CE 由 `runtime.objectives.action` 控制，模型通过统一 train/eval/online 入口运行。
`layerwise` 配置使用 `enactive_layerwise__<understander>_action_*.yaml` 或 `enactive_layerwise__<understander>_video_action_*.yaml`，
正式 CLI 入口对应 `layerwise-<understander>-action-*` 或 `layerwise-<understander>-video-action-*`。π₀.₅ 常规训练用 `pi05`，RLT 表征训练用 `pi05-rlt`，对应的 Stage 2 Actor-Critic 用 `pi05-rlt-actor-critic`。多帧视觉历史用 `pi05-video-vit`，OpenPI 和 RLinf 数值对照分别用 `pi05-openpi` 和 `pi05-rlinf`。
两个 layerwise core 使用同一个 `LayerwiseModel`，通过 `generator_core=action_flow|video_action_flow`
选择生成器执行组件。对[支持的旧模型身份](../docs/architecture/models/index.md)使用 `enactive ckpt migrate-model-type <checkpoint>` 显式迁移。
该命令同步 `config.json` 和已有 `checkpoint_manifest.json`，保留所有权重。
`action_flow` 可组合 `generator_memory: {type: ttt}`；`model compose --generator-memory none|ttt`
使用同一个组合入口，checkpoint 与训练 YAML 都保存这份 memory 配置。

`cli/` 是 Enactive 项目的统一命令行入口。它不重写训练、评测和数据处理逻辑，而是把现有 `scripts/`、`tools/` 入口包装成一套稳定命令，负责：

- 解析常用配置短名，例如 `layerwise-qwen3-vl-action-video-vit-gen`、`seg-ce-h16`、`upload`。
- 统一 `--dry-run`、`--print-cmd`、`--json`、`--env`、`--env-file`。
- 统一训练/评测脚本需要的环境变量。
- 提供数据配置、checkpoint、分布式环境的轻量校验。

## 安装

项目已经在 `pyproject.toml` 里注册了 console script：

```toml
[project.scripts]
enactive = "cli.main:main"
```

推荐在项目根目录同步环境，然后激活虚拟环境：

```bash
cd Enactive
uv sync
source .venv/bin/activate
```

训练另外安装训练依赖：

```bash
uv sync --group train
```

真实 GPU 推理使用 `uv sync --group inference`，完整评测使用 `uv sync --group eval`；两者都会通过共享
`gpu-model` group 安装默认 Qwen3-VL 所需的 FlashAttention 2。

`uv sync` 已经会 editable 安装根项目并生成 `.venv/bin/enactive`，正常情况下不需要再执行
`uv pip install .`。

激活后可以直接使用：

```bash
enactive --help
```

如果 `uv sync` 后 `enactive` 入口没有出现，再显式安装 editable 包：

```bash
uv pip install -e .
```

如果当前 shell 没有激活虚拟环境，用 `uv run` 调用：

```bash
uv run enactive --help
```

如果暂时不想安装，也可以直接用模块入口：

```bash
.venv/bin/python -m cli --help
```

这三种方式等价，后续示例统一写成 `enactive ...`。

## 全局参数

全局参数可以写在子命令前，也可以写在子命令后：

```bash
enactive --dry-run train --init "$INIT_CHECKPOINT"
enactive train --init "$INIT_CHECKPOINT" --dry-run
```

`--` 是子工具参数边界，后面的参数全部原样传给子工具。例如
`enactive tool run <tool> -- --dry-run --json` 的两个选项由子工具处理；
CLI 自身的全局选项必须放在 `--` 之前。

命令只接受 `--help` 中列出的名称；历史命令 alias 已移除。

常用全局参数：

```bash
--repo PATH          指定项目根目录；默认从当前目录向上查找
--dry-run           只打印将执行的命令，不真正运行
--print-cmd         运行前打印命令和关键环境变量
--json              用 JSON 输出 CLI 自身结果
--env KEY=VALUE     给子进程追加环境变量，可重复传入
--env-file FILE     从 .env 风格文件读取环境变量
--verbose           输出更多诊断信息
--quiet             减少非必要输出
```

命令预览用 `<redacted>` 显示常见凭据环境变量。实际运行时，子进程通过环境变量接收原值。

例如：

```bash
enactive train --init "$INIT_CHECKPOINT" --dry-run --print-cmd --env WANDB_MODE=offline
enactive --json doctor
```

## 命令分层

使用 CLI 时先按问题类型选入口：

| 问题类型 | 推荐入口 | 说明 |
|---|---|---|
| 环境/配置/GPU 检查 | `enactive doctor` / `enactive config` / `enactive gpu` | 训练前先看项目环境、preset/YAML 和显存推荐 |
| 训练主线 | `enactive train` | 按 YAML 选择 SFT、在线算法或离线拟合，SFT 可选 Accelerate、watchdog 和多机拓扑 |
| open-loop 评测 | `enactive eval data` | 在训练数据/metadata 分布上检查 action 预测 |
| 闭环/真机/远端 client | `enactive online` | Habitat canary、policy server、Go2/AGX Cobot/Habitat/MuJoCo/UE client 都从这里进 |
| 资产和 sidecar | `enactive data` / `enactive ckpt` / `enactive metadata` | 数据配置、checkpoint、metadata 检查与维护 |
| 专项流程 | `enactive dagger` / `enactive tokenizer` / `enactive distributed` / `enactive profile` / `enactive openpi` / `enactive psi0` | DAgger、action tokenizer、多卡规划、性能分析、官方权重转换与 parity |
| 高级工具 | `enactive tool` | 发现人工分析脚本 |

闭环和部署统一使用 `enactive online`：Habitat canary 用 `enactive online habitat`，ObjectNav 用 `enactive online hm3d` / `enactive online ovon`，INSIGHT 用 `enactive online insight`，远端/真实世界用两端式 `enactive online server` + `enactive online client`。`eval` 负责离线/open-loop 评测和 DROID bridge；Enactive 闭环、server 和 client 由 `online` 统一注册。

## Preset 短名

CLI 常用短名放在：

```text
cli/presets/models.yaml
cli/presets/data.yaml
cli/presets/runtime.yaml
cli/presets/accelerate.yaml
```

使用 `config list` 查看各类正式 preset。常用 Model 短名及其用途见[模型别名表](../docs/configuration/index.md#model-preset-aliases)。

```bash
enactive config list
enactive config list model
enactive config list data
enactive config list runtime
enactive config list accelerate
```

把短名解析成真实路径：

```bash
enactive config resolve model qwen3-vl-video-vit
enactive config resolve data upload-all
enactive config resolve runtime upload
```

快速查看配置关键字段：

```bash
enactive config inspect --model default --data default --runtime default
```

SFT 可在加载权重前验证训练参数、组件兼容性、context mix、action 维度和路径。离线 Actor-Critic 可校验完整 Model 的 `rlt_head` 声明与离线 Runtime，也可单独检查 Runtime；这两种静态检查都不传 Data 或 Accelerate。

```bash
enactive config validate --model default --data default --runtime default
enactive config validate --model default --data default --runtime default --strict-paths
```

模型产品层：

```bash
enactive model components --model-type layerwise
enactive model components --kind vlm_backend --model-type layerwise
enactive model components --scope runtime
enactive model explain layerwise-qwen3-vl-action-video-vit-gen
enactive model compose layerwise-qwen3-vl-action-native-gen \
  --vlm-backend qwen3_vl \
  --visual-memory video-vit \
  --output outputs/tmp/model.yaml
enactive model create my_policy --dry-run
```

公开权重入口：

```bash
enactive model golden-path list
enactive model golden-path setup --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path run --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path verify --workspace outputs/golden-path/cosmos3-nano
```

当前 ready profile 使用固定 revision 的 Cosmos3-Nano，复现 49 帧、720x480 的 canonical
`enactive_demo.mp4`，并校验解码帧指纹；不是 policy benchmark。完整状态和 OpenPI 边界见
[`公开模型`](../docs/golden_path.md)。

安装异常时运行无需网络/GPU/私有数据的诊断：

```bash
enactive doctor smoke
```

CI 会把它展开为 setup、config validate、run 三步，详见[`安装自检`](../docs/model_composition.md)。组件的
`family/model/runtime` scope 和兼容矩阵见 `docs/architecture/components/index.md`；
`model compose` 只写 model scope，Action Tokenizer 等 runtime scope 组件由 train runtime 选择。

`enactive config inspect` 与 `enactive ckpt inspect` 在 `operators` 中显示每个算子的数值约定与后端。
训练可覆盖一个完整条目，例如 `--set 'model.operators.gelu={numerics: erf, backend: torch_gelu}'`。
省略条目时沿用 checkpoint，运行时的权重 dtype 与 autocast 独立选择。详见[算子配置](../docs/configuration/index.md#operator-field-naming)。

两种 layerwise core、conditioned 与 understander 共享 `enactive/modeling/components/vlm/` registry，支持
`qwen3_vl/qwen3_5/paligemma/paligemma2/gemma3`；`auto` 从实际来源配置推断。原生 Cosmos snapshot
通过显式导入边界接入。模型名称与配置文件的关系统一见
[外部模型对应表](../docs/architecture/models/index.md#external-model-correspondence)。

`video_vit` 使用 `model.visual_memory` 下的 `temporal_attn_mode`、`temporal_weight_sharing`、
`temporal_placement` 和 `pose_dim` 分别选择 attention 范围、参数共享、执行顺序和 pose projection。
例如 `--set model.visual_memory.pose_dim=0` 关闭 pose projection。可独立设置
`--set 'model.visual_memory.history={num_frames: 6, interval_seconds: 1.0, sampling: {mode: timestamp}, views: all}'`。
history 写入 checkpoint `visual_memory.history` 并由部署默认恢复；时间点数 `num_frames` 与当前相机槽位数独立，
`views` 只选择历史相机。单次在线实验使用 `ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE` JSON，RL 使用同形状的
`model.visual_memory_history_override` mapping；旧 sampling/scheduler 覆盖入口不再接受。Pi metadata 统一保存
`visual_memory`。省略 history 时保留已有行为。完整命令见 [CLI 参考](../docs/cli.md)，结构、参数共享和实际
在线观测频率的限制见 [视觉记忆](../docs/architecture/visual_memory.md)。

短名和完整 YAML 路径都可以传：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen seg-ce-h16 --runtime mix-vlnbpe
enactive train --init "$INIT_CHECKPOINT" scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml --runtime scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml
```

## 推荐实验流程

新实验推荐按这个闭环走：**训练前检查 → 训练 → eval trained data → policy server / Habitat closed-loop → 模型可解释性分析 → 写结论**。不要只看一个 loss 或一个 open-loop 指标就下结论；Enactive 的失败经常出现在 open-loop 看起来还行、closed-loop 一跑就漂。

### 训练前检查

先让 CLI 把路径、GPU 和命令都摊开看清楚，再真正启动：

```bash
# 1. 检查环境和常用目录
enactive doctor

# 2. 查看当前机器 GPU，并按默认训练模型推荐 accelerate 配置
enactive gpu --model default

# 3. 检查要用的 preset 是否指向正确 YAML
enactive config inspect \
  --model layerwise-qwen3-vl-action-video-vit-gen \
  --data default \
  --runtime mix-vlnbpe

# 4. 训练前抽样检查 h16 轨迹窗口分布
enactive data window16-distribution default \
  --output-dir outputs/data/analysis/training_window16_distribution/default_h16_sample2048 \
  --samples-per-dataset 2048 \
  --workers 8

# 5. 先 dry-run，看最终会调用哪个 train_enactive.sh 命令
enactive train --init "$INIT_CHECKPOINT" \
  --runtime mix-vlnbpe \
  --dry-run \
  --print-cmd

# 6. 确认无误后启动真实训练
enactive train --init "$INIT_CHECKPOINT" \
  --runtime mix-vlnbpe \
  --print-cmd
```

未传 `--accelerate` 时，CLI 会按检测到的 GPU 数自动选择 topology。
模型 preset 中的 `accelerate_prefer_backend` 只影响 CLI 推荐的 topology family，不写入 Model/Runtime YAML 或
checkpoint。
若要完全固定 topology，可显式传：

```bash
enactive train --init "$INIT_CHECKPOINT" \
  --runtime mix-vlnbpe \
  --accelerate ds-zero2-g8 \
  --print-cmd
```

复现历史 π₀.₅ H50 action-only、`D=5` 的 trained-prefix 运行时，使用 `pi05-openpi` 的原生 Flax GELU + SDPA 配方，
在命令中覆盖 MoT 为 eager，并选择 `split` 训练执行方式。GPU 数由 Accelerate 选择。

```bash
RUNTIME_CONFIG=scripts/configs/runtime/vla__pi05_joint_position.yaml
DATA_CONFIG=scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml
ACCELERATE=${ACCELERATE:?set ACCELERATE to a matching topology preset}
OUTPUT=${OUTPUT:?set OUTPUT to a new run directory}
```

若从 PaliGemma 组件导出 H50 权重，且希望初始化 checkpoint 记录 eager 和 `split`，将 `INIT_CHECKPOINT` 设为新的目录，
`VLM_PATH` 指向组件权重。`ckpt export-init` 和 `train` 使用相同的 `--set` 语法。

```bash
enactive ckpt export-init pi05-openpi "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" --vlm-path "$VLM_PATH" \
  --set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' \
  --set model.training_attention_execution=split \
  --output "$INIT_CHECKPOINT"
```

训练可直接使用已有的兼容 H50 权重。在同一基础配方上再次传入两个 Model 覆盖。同步训练对照只去掉最后的 RTC 覆盖。

```bash
enactive train --init "$INIT_CHECKPOINT" pi05-openpi "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE" \
  --output "$OUTPUT" \
  --set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' \
  --set model.training_attention_execution=split \
  --set runtime.rtc_training_max_delay_steps=5
```

该 runtime 显式使用 `context_mix: {none: 1.0}`，固定全局 batch 48，G2/G3/G4/G8 自动物化单卡 batch 24/16/12/6。实验变体使用
`--set training.num_train_epochs=4`、`--set runtime.parameter_precision=fp32` 或
`--set runtime.optimizer_precision=fp32`。后者控制 Adam master/m/v 精度，默认即为 FP32。CLI 会把最终解析后的四份配置
保存到 `OUTPUT_DIR/resolved_configs/` 并让训练/watchdog 直接消费它们；恢复时配置不一致会立即失败。
`config inspect` 和 `config validate` 只读取所选的原始 preset 或 YAML。这里的 `--set` 用于 `ckpt export-init` 和 `train`，
用 `train --dry-run` 检查带覆盖的组合。完整配置检查见 [π₀.₅ 微调](../docs/training/pi05_finetuning.md)。

需要让 action generator 在训练和推理都读取 Pi semantic subtask 与 FAST future Token 时，使用
`pi05-joint-position-cot-fut-gen`（全局 batch 48、auto local batch）或
`pi05-joint-position-cot-fut-gen-diagnostics`。action-only diagnostics 使用
`pi05-joint-position-diagnostics`。

H50 的 `cot_fut_gen` trained RTC 继续使用 `pi05-joint-position-cot-fut-gen-diagnostics`，在训练命令增加
`--set runtime.rtc_training_max_delay_steps=10`。常规训练使用 `pi05`，当前 Data 使用
`joint_position__vla_lerobot_5sets__h50.yaml`，Accelerate 使用 `fsdp-limit-all-gathers-g8`，Inference YAML
不增加 RTC 字段。`rtc_training_max_delay_steps` 是唯一训练入口并使用 uniform 长度分布。早期 action-flow checkpoint 的
`pi0_use_training_rtc`、`rtc_train_max_delay`、`rtc_train_delay_sampling=uniform` 只由显式 artifact migration
迁移为该共享字段，模型加载不做兼容回退。`training-free` RTC 由
`--rtc-strategy training-free` 在 eval/client 推理期选择。

Pi0.5 训练完成后，在 Eval/Client 显式启用 trained-prefix：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/pi05_trained_rtc
```

在线推理把同样的 `--action-chunking rtc --rtc-strategy trained-prefix` 放在
`enactive online client`；Server 不增加 RTC 参数。完整训练、open-loop 和 AGX Cobot 示例见
[`docs/training/pi05_finetuning.md`](../docs/training/pi05_finetuning.md#pi05-rtc-workflow)。

自动 topology 选择读取应用 `--set` 后的 Runtime，默认使用 `--gpu-profile balanced`。显式 `--accelerate` 优先。
`--dry-run --json` 将拓扑提示写入标准错误，标准输出保留给 JSON 计划。第一次跑新结构时可先用 `safe` 档位。

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
```

如果确认不会 OOM、想探吞吐上限，再试：

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile aggressive --dry-run --print-cmd
```

`enactive data window16-distribution` 是 `tools/data/analyze_training_window16_distribution.py`
的 CLI 包装，用来回答“训练前的 h16/2m 轨迹标签是不是太直、转向是不是太少、左右转是否失衡”。输出目录里先看：

```text
summary.md
08_turn_richness_bars.png
09_turn_sign_balance.png
04_cumulative_16point_quantiles.png
05_endpoint_xy_scatter.png
12_dataset_metric_heatmap.png
```

常用读法：`path_len_m` 的 q50/q95 应接近 `traj_align_length_m`；`straight_like_frac`
太高说明直行偏置风险；`first3_turn_gt5_frac` 太低说明起步转向监督弱；
左右 peak turn 明显失衡说明 turn sign 有偏；某个 source family 在 heatmap 里特别直或特别异常时，
先查该 source 的轨迹生成和采样权重。这个工具看的是 NormalizeTransform 之前的物理 action
窗口，不解码视频，因此不能判断图像-动作是否对齐。

### 训练完成后：open-loop eval trained data

`eval trained data` 是第一道门槛，用来检查模型在训练/metadata 数据分布上的 action 预测是否合理。它主要回答：

- 模型是否欠冲 / 过冲；
- endpoint 是否能到目标附近；
- yaw / turn sign 是否经常反；
- canonical action 的长度分布是否被模型学歪。

推荐先跑 batch eval：

```bash
enactive eval data output/my_run/checkpoint-34300 \
  --batch \
  --gpus 8 \
  --samples 200 \
  --batch-size 4 \
  --workers 8 \
  --context-mix none=1.0 \
  --output outputs/eval/my_run_eval_trained_data
```

如果要固定样本做对比：

```bash
enactive eval data output/my_run/checkpoint-34300 \
  --sample-indices 6798 9459 14907 \
  --context-mix none=1.0 \
  --output outputs/eval/my_run_fixed_ids
```

layerwise action-flow / flow-matching generator 评测时要记录采样口径。默认推理从 Gaussian
noise 初始化，和训练的 `x_t = t * noise + (1 - t) * action` 合同一致。先读取 checkpoint-local
`dit_config.generator_cfg.flow_matching_padding_mode`：`padded_denoise` 对完整 padded action width 去噪，
`valid_only` 则在每个 generator step 前 mask 无效维；评测、画图和闭环执行都只消费有效动作维。如果
open-loop 出现单侧弯曲、`yaw_large` 高或 endpoint-y 明显偏一边，可以额外跑
诊断 ablation：

```bash
enactive eval data output/my_run/checkpoint-34300 \
  --samples 100 \
  --context-mix none=1.0 \
  --inference-steps 4 \
  --pi-init-mode zero \
  --output outputs/eval/my_run_fixed_ids_zero_init

enactive eval data output/my_run/checkpoint-34300 \
  --samples 100 \
  --context-mix none=1.0 \
  --inference-steps 4 \
  --pi-init-mode gaussian \
  --pi-num-samples 8 \
  --output outputs/eval/my_run_fixed_ids_gaussian_avg8
```

`zero` 不是默认训练一致采样，只用于判断问题是不是 FM 低步数采样不稳；若要把
它提升为默认闭环口径，需要重新跑 closed-loop canary 并写进实验记录。

open-loop 指标口径：

| 指标 | 含义 | 主要用途 |
|---|---|---|
| `ADE` | 预测轨迹与 GT 每步平均距离 | 看整体轨迹贴合度 |
| `FDE` | 最后一步 endpoint 距离 | 看终点是否到位 |
| `Endpoint<20cm` | FDE 小于 20cm 的比例 | Minti / DataEngine open-loop 主要成功口径 |
| `Mid<20cm` | 中间点附近是否贴合 | 区分“前半段会走”和“终点不会收敛” |
| `median length ratio` | 预测路径长度 / GT 路径长度中位数 | 判断欠冲 / 过冲 |
| `sign_mismatch` | yaw / 横向方向符号错误比例 | 判断左右转、侧向方向 grounding |

经验阈值：`Endpoint<20cm` 可以说明离线动作可学，但**不能等价 closed-loop success**；`median length ratio < 0.8` 多半欠冲，`> 1.2` 多半过冲；`sign_mismatch` 高说明方向理解不稳，通常会在 Habitat 里放大。

### Online / Habitat Closed-Loop

open-loop 通过后再看闭环。`enactive online habitat` 会托管启动 Enactive `/act` 服务和 Habitat client，能暴露 stop、撞墙、滑墙、重复绕圈、转向后漂移等问题。

当前 `/act` 对 Habitat、Go2、UE 统一返回 canonical h16 action chunk。Habitat client 在本地完成 SE(2) 累积和离散化，并在下一次 observation 回报实际执行的 primitive；旧 `actions` 响应只作为双向滚动升级兼容。

```bash
enactive online habitat output/my_run/checkpoint-34300 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --target 38 \
  --ids 0,1,2,3 \
  --out outputs/eval/my_run_habitat_38eps
```

closed-loop 指标口径：

| 指标 | 含义 | 当前推荐口径 |
|---|---|---|
| `Success / SR@1m` | final navigation error ≤ 1m | 主要成功率 |
| `SPL@1m` | 成功率加路径效率惩罚 | 判断是否绕路成功 |
| `OS@1m` | Oracle success，轨迹中任一点到目标 ≤ 1m | 判断“靠近过但没停好” |
| `NE` | final navigation error | 最终距离 |
| `Oracle Success - Success` | 靠近但没成功停止的 gap | progress / stop 问题强信号 |

当前实验日志统一采用 `success_distance=1.0m`。旧 `3m` 成功率只作为历史宽口径记录，不应和新结果直接比较。

### 模型可解释性分析

如果 open-loop 或 closed-loop 没过，下一步不要盲目加 loss，先分析模型到底用了什么输入。推荐从三类证据下手：

| 分析类型 | 目的 | CLI 示例 |
|---|---|---|
| attention weight | 看 PI / VLM / video_vit 是否关注当前帧、历史帧、VGGT token、hist action token | `enactive tool run enactive_visualize_generator_attention -- --help` |
| gradient / saliency | 看 action loss 对哪些输入 token / 图像区域敏感 | `enactive tool run enactive_action_flow_analyze_attention -- --help` |
| ablation / occlusion | 置零、遮挡、shuffle 历史帧或 geometry token，看指标是否变差 | `enactive tool run enactive_analyze_vggt_geometry_usage -- --help` |

常用入口：

```bash
# generator attention / gradient / occlusion
enactive tool run enactive_visualize_generator_attention -- --help

# PI joint attention 中 und 各部分占比
enactive tool run enactive_action_flow_analyze_attention -- --help

# video_vit frame-to-frame attention
enactive tool run enactive_visualize_video_vit_attention -- --help

# VGGT geometry token 的 zero/mask/shuffle/gradient 使用情况
enactive tool run enactive_analyze_vggt_geometry_usage -- --help

# 直接看 VGGT-Omega depth / pose / point cloud / token 统计
enactive tool run enactive_inspect_vggt_omega_outputs -- --help
```

可解释性分析的目标不是“画漂亮图”，而是给出可行动结论，例如：

- 模型几乎不看视觉，只靠 hist action token；
- 模型看当前帧，但不看历史帧；
- VGGT token zero/mask 后指标不变，说明 geometry memory 被忽略；
- attention 看到了历史，但 gradient 不流向历史，说明只是表面注意；
- endpoint 好但 `OS-SR` gap 大，说明 progress/stop 失败，不是低层轨迹失败。

### 写结论

每次实验至少记录：

- 训练目录、checkpoint、model/data/runtime/accelerate 配置；
- open-loop eval 结果目录和核心指标；
- closed-loop eval 结果目录和 `SR@1m / SPL@1m / OS@1m / NE`；
- 可解释性分析结果目录；
- 结论：模型弱点到底是 action 尺度、yaw/sign、视觉依赖、历史记忆、stop/progress，还是 closed-loop OOD。

一个实验只有在 **open-loop、closed-loop、可解释性证据** 三者能互相解释时，才算有可信结论。

## GPU 推荐

`enactive gpu` 会读取本机 `nvidia-smi`，结合 `cli/presets/models.yaml` 里的显存估计和
`cli/presets/accelerate.yaml` 里的 topology preset，给出单卡容量估计和匹配当前 GPU 数的 launch topology。

`enactive gpu` 省略 `--model` 时列出所有 Model preset。普通 SFT 默认选择 `layerwise-qwen3-vl-action-video-vit-gen`，可用别名 `default` 查看。

```bash
enactive gpu --model default
```

查看全部 model preset 的推荐：

```bash
enactive gpu
```

只看某个模型：

```bash
enactive gpu --model layerwise-qwen3-vl-action-video-vit-gen
```

`enactive gpu` 支持三档 profile：

```bash
enactive gpu --model default --profile safe
enactive gpu --model default --profile balanced
enactive gpu --model default --profile aggressive
```

输出中的 `BEST B` 是按显存估算出的每卡容量上限，`RECOMMEND` 是匹配当前 GPU 数的 topology。
它不修改 runtime 的 global batch/GA，也不是 OOM 保证：真实峰值还会受 sequence length、
VGGT/video_vit 分支、gradient checkpointing 重算、DeepSpeed 临时 buffer 和 collator 影响。
若 runtime 自动物化出的单卡 batch 超过 `BEST B`，应增加 GPU、调整 runtime 的 global batch/GA，
而不是复制一个带 `bN` 后缀的 accelerate 配置。

## 推理性能 profiling

`enactive profile speed` 将参数透传给真实推理测速器。测速器读取 checkpoint 和已经
collate 的本地 CPU `.pt` batch，在 GPU 上分离预热、可选 trace 和正式计时，并输出
wall/CUDA p50/p95、峰值显存及固定噪声下的 `output.pt` 数值产物：

```bash
enactive profile speed \
  --checkpoint <checkpoint> --batch <collated-batch.pt> \
  --output outputs/profiling/<run> \
  --warmup 5 --iterations 30 --inference-steps 5 --profile
```

编译对照可附加 `--compile-mode <mode>`；详细参数由
`python tools/profiling/profile_enactive_speed.py --help` 显示。计算精度复用服务端的
可选的 `--inference-runtime`（省略时使用 BF16 和 eager），可用 `--compute-precision` 覆盖；
参数精度保留 checkpoint 值。首次调用（含延迟编译）与稳态延迟单独记录，计时不含
预处理、H2D、网络及动作解码。`--batch` 只接受可信的本地产物，测速器会保留
其中的 `BatchFeature` 结构并调用模型自己的输入适配接口。

## 训练

只提供初始 checkpoint 时，以下命令按普通 SFT 的默认配置训练。

```bash
enactive train --init "$INIT_CHECKPOINT"
```

等价于使用默认 preset：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all-h16 --runtime mix-vlnbpe
```

先预览，不实际启动：

```bash
enactive train --init "$INIT_CHECKPOINT" --dry-run --print-cmd
```

训练 upload canonical 数据：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all --runtime upload
```

多机训练预览：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --nodes 2 \
  --node-rank 0 \
  --gpus-per-node 8 \
  --main-ip trainer-head.cluster \
  --master-port 29500 \
  --output /local-nvme/enactive/run-001 \
  --dry-run \
  --print-cmd
```

每个节点都显式传 `--node-rank`、`--gpus-per-node`、`--main-ip`、`--master-port` 和
本机的 `--output`。hostname、IPv4、IPv6 都可用于 `--main-ip`；各节点输出路径和网络设备名可以不同，
但当前 Accelerate/FSDP 拓扑要求每节点 GPU 进程数相同。物理 GPU 数不同时，以较小节点为准，在较大节点
通过 `--cuda` 选择相同数量的参与设备。还需放行 `MASTER_PORT + 1`，供 NCCL 初始化前的合同 preflight；
需要改端口时在所有节点设置相同的 `ENACTIVE_PREFLIGHT_PORT`。

显式选择 3 节点 × 8 卡的 ZeRO-2 配置：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --accelerate ds-zero2-g24-multinode \
  --set runtime.expected_global_batch_size=144 \
  --nodes 3 --node-rank 0 --gpus-per-node 8 \
  --main-ip trainer-head.cluster --master-port 29500 \
  --output /local-nvme/enactive/run-001 \
  --dry-run --print-cmd
```

每个节点分别设置自己的 `--node-rank` 和 `--output`。该 preset 可简写为 `g24`，
与 `ds-zero2-g16-multinode` 使用相同的 ZeRO-2 策略，只改变节点数和总进程数。
示例将 global batch 从该 runtime 的 128 显式覆盖为 144，使 24 卡、累积 1 时每卡 batch 为 6；
global batch 必须能被总进程数与梯度累积步数的乘积整除，该值仍由 Runtime 拥有。
`--output` 指定完整运行目录；单机省略时使用 `<repo>/output/<model>_<runtime>_<timestamp>`。
直接运行 shell 时使用 `OUTPUT_DIR` 设置同一个值。

恢复训练：

```bash
enactive train layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --resume output/some_run/checkpoint-1000
```

watchdog 首次启动允许没有 checkpoint；首个完整 checkpoint 前只允许自动从零重试 1 次，第二次仍失败就熔断。一旦出现完整 checkpoint，后续只恢复最新的完整 checkpoint；通用保护仍限制 6 小时内最多自动重启 3 次：

```bash
enactive train layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --watchdog \
  --resume output/some_run/checkpoint-1000
```

watchdog 会把 CLI `--env-file` / `--env` 提供的 W&B 凭据、cache 目录和分布式环境变量转发到它管理的
tmux 训练 window。`--print-cmd` 遮蔽 `WANDB_API_KEY` 的值，训练启动时从一次性私有文件读取并删除该文件。

指定输出目录和 wandb 名称：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --output output/my_run \
  --wandb-name my_run
```

临时覆盖 YAML 字段：

```bash
enactive train --init "$INIT_CHECKPOINT" layerwise-qwen3-vl-action-video-vit-gen upload-all \
  --runtime upload \
  --set training.max_steps=100 \
  --set training.learning_rate=5e-6 \
  --set data.action_horizon=16 \
  --dry-run \
  --print-cmd
```

`--set` 支持的作用域：

```text
training.*   写入 runtime YAML 的 training 段
runtime.*    写入 runtime YAML 的 runtime 段
data.*       写入 data YAML
model.*      写入 model YAML
```

`--set` 会生成临时 YAML，再把临时路径传给 `scripts/entrypoints/train/train_enactive.sh`。原始配置文件不会被修改。

## 配置查看

`config inspect` 的 Runtime 摘要分别显示 YAML 声明的 `compute_precision`、`parameter_precision`、
`parameter_precision_overrides` 和 `optimizer_precision`；未声明值显示为空，不推测运行时默认精度。
模型的 VLM backend 和视觉记忆摘要复用正式组件解析器，包含 nested backend 与 Video-ViT 参数。
`training_attention_execution` 同样是模型字段。`enactive train` 可用 `--set model.training_attention_execution=joint`
为 Layerwise 的 `action_flow` 或 `video_action_flow` 选择联合训练 attention。Model 省略该字段时沿用初始化 checkpoint 的值，
缺记录时使用 `split`。缓存推理使用 `split`。
`action_flow` 的 `joint` 根据 rotary adapter 声明的旋转规则和 Q/K 布局能力，自动在兼容时拼接后旋转；
两流投影、参数和模块边界保持独立，不改变所选 RoPE 算术或精度。支持 `reference`；
`compiled` 仅在实际 Q/K 为 BF16 且关闭梯度 checkpoint 时合并，包含 FP32 权重配 BF16 autocast。
FP32 的 compiled、`compiled_static`、不兼容布局和其他未支持组合保持所选算子的逐流旋转。
旧配置或 checkpoint 的 `joint_rotary` 值兼容读取为 `joint`，重新保存只写 `joint`，无需第三种执行选项。

`--set model.rlt.sdpa_backend=math` 仅为 RLT 表征注意力选择 math SDPA；默认 `auto` 保留
PyTorch 调度。该值随 `model.rlt` 保存，省略覆盖时沿用 checkpoint，并不改变各精度轴。

旧 checkpoint 可通过显式迁移发布到新目录：

```bash
python -m tools.checkpoint.migrate_artifact_schema SOURCE OUTPUT --model-family layerwise --split-operator-selection
```

`--set model.vision_qkv_layout=packed` 显式选择 action-flow PaliGemma/SigLIP 的联合 Q/K/V
线性投影；默认 `separate`。训练参数省略时保留 checkpoint 的选择，旧 checkpoint 缺字段时使用
`separate`；模型与 checkpoint 摘要显示该字段。它不改变参数/计算/优化器/归约/导出精度、
RMSNorm 或训练 attention 执行选择。packed 的 FSDP owner 必须包含完整 vision attention，
不能单独包装 Q/K/V 投影；matched Stage-1 入口自动遵守此规则。

视觉 attention 在 `operators.vision_attention` 选择。融合 `torch_mha` 需要 packed QKV 和 Python 标量缩放。
内核支持条件和已记录的回退见[算子配置](../docs/configuration/index.md#operator-value-naming)。

专用 `python -m tools.ci.pi05_maniskill_stage1 --policy-contract-source <directory>`
为导出的 `policy/` 选择带哈希的推理元数据，不改训练模型、输入或恢复状态。
`--actor-placement` 可显式选择原版 scheduler 设备；详见 `docs/training/rlt.md`。
专用 Stage1 工具的 `--paired-rng` 默认关闭；开启后分别按初始化凭据种子构造模型、
按 `actor.seed + rank` 开始首次训练（可用 `--actor-seed` 覆盖基种子），后续不重置。
精确恢复保留检查点 RNG，并核对配对协议/world size；不改变通用 Trainer、模型精度或推理导出。
原版独立对照使用 `tools.ci.rlt_upstream_control stage1 --paired-rng --initialization-seed 0 --actor-seed 2026`，
两个种子均须显式提供；该模式的 `--resume-dir` 只接受带相同 RNG 合同的原生检查点。
省略配对标志继续直接执行原版入口；隔离子进程始终禁止导入 Enactive。
该工具的 `--fsdp-wrap-strategy grouped_preserve_clip` 可减少安全模块的 FSDP 包装开销，
同时保留原逻辑梯度分组的 norm/裁剪算术；默认 `precision_leaf` 不变。
该策略只支持 FSDP1 `NO_SHARD` 与原精度合同，训练恢复必须使用相同策略；
进入长期训练前应在目标 rank 数验证完整多步更新。
`--fsdp-wrap-strategy decoder_grouped_preserve_clip` 进一步合并现有 PaliGemma
解码层调用边界内的同精度投影，保留 FP32 归一化及末层无梯度参数的独立包装；
要求 joint attention、split-per-norm AdaRMS 和 `operators.glu.backend: torch_compile`（GELU 三值均可）。
它不改变模型算术或旧策略，不能跨策略直接恢复优化器状态。
`--fsdp-wrap-strategy decoder_grouped_include_unused` 将末层 prefix 的未使用输出投影和
MLP 也纳入活跃投影 flat，使 FSDP 提供零梯度切片，原 Adam 随 flat 更新计数并执行
weight decay。它复用 decoder 策略的算子与裁剪合同，保留 norm 和 unused state 投影
边界；与独立 `None` 梯度的旧策略有不同优化器语义，不能跨策略直接恢复训练。
零梯度也可能改变默认 norm 向量的归约舍入；严格参考对齐须同时验证捕获的
`--clip-layout-contract` 和 `--reduction-layout-contract`。
`--fsdp-wrap-strategy flow_grouped_preserve_clip` 在 decoder 策略上，将同为 FP32 的
时间条件及 AdaRMS 投影交给已有 flow 父模块包装，保留两流结构、归一化精度和未使用
state 投影的独立边界。原逻辑梯度组及注册顺序写入新合同；旧策略不变，不能跨策略
直接恢复优化器状态。搭配 `--fsdp-reduction-strategy logical_groups` 保留原通信分组。
`--fsdp-reduction-strategy logical_groups` 配合上述 grouped 策略，按原逻辑 flat 分组
通信，保留原 dtype 和平均算术；默认 `flat` 保持原有通信方式。只减少包装可能改变
collective 长度并产生归约舍入差异；此选项保留 Enactive 原逻辑边界，不保证与其他实现的分组相同。
归约策略写入包装合同，不允许跨归约策略直接恢复训练；不改模型精度或推理导出。
两侧专用 Stage1 入口可显式加 `--deterministic-compute`，并在进程启动前设置
`CUBLAS_WORKSPACE_CONFIG=:4096:8`（也支持 `:16:8`）。该选项启用 PyTorch 确定性核，
原版入口须同时开启 `--paired-rng`；省略时保留已有核选择。实际 worker 会核验该设置，
执行合同及 workspace 参与精确恢复校验；它不改变模型参数或计算 dtype。
专用 matched Stage-1 工具的 `--clip-layout-contract PATH` 显式加载从参考执行捕获的 flat 梯度布局，
按该布局调用原 dtype 的 PyTorch 梯度裁剪。它仅支持 grouped `NO_SHARD`；默认仍保留
Enactive 原逻辑组。布局摘要参与精确恢复校验，不改变模型算子、精度、通信组或推理导出。
其中未使用参数的 `None` 梯度保持不变；布局匹配不等于未使用参数的 Adam 计数也相同。
专用工具还可显式使用 `--reduction-layout-contract PATH` 控制归约打包，与
`logical_groups` 互斥。它在同步反向结束后按参考布局逐组归约，再进入原优化器，
保留模型包装、dtype 和 `None` 语义；要求无分片、无 offload／FSDP 精度转换及禁用
GradScaler。布局摘要和 world size 参与恢复校验；默认不安装，不能据此宣称整网对齐。
布局 v3 还可在 mean 组指定 `reduction_tree`（如 `[0, [1, [2, 3]]]`）；叶子为
进程组内 rank 且每个恰好一次。原 predivide 后 all_gather 真实操作数、逐节点原 dtype
相加再原 postdivide；未指定仍用默认 collective，local 组禁止指定树。树和实际全局 rank
映射显式写入运行／精确恢复合同；该数值控制不自动证明后续原版归约顺序或完整训练对齐。
`--checkpoint-format local_shard` 显式选择原版逐 rank 恢复格式；默认仍为 `dcp`。
local-shard 检查点要求同 world size 和包装合同，完整权重与推理 `policy/` 导出不变。
同一专用工具的 `--autotune-contract PATH --autotune-contract-sha256 SHA
--autotune-cache-root ABS_PATH` 必须成组提供。纯数据合同记录参考运行逐 rank 的真实
kernel 启动选择；仅在 Enactive 模型构造前写入全新私有编译缓存，并校验软件、设备、
world size 及合同摘要。每个 `rank-N` 目录必须不存在，缓存根目录可为节点本地路径；
恢复须使用新缓存目录和相同合同。合同摘要参与原训练状态恢复校验，不改变原版运行、
默认编译策略或推理元数据。实际命中和完整更新对齐仍由数值验收检查。

查看模型/数据/runtime 摘要：

```bash
enactive config inspect --model layerwise-qwen3-vl-action-video-vit-gen --data upload-all --runtime upload
```

摘要用 `model_type` 展示完整模型架构。独立 Generator 初始化和预训练沿组件专属入口处理，
不作为模型 preset 提供。

查看 accelerate 摘要：

```bash
enactive config inspect --accelerate g16
```

## 数据工具

启动导航、操作和全身控制共用的轨迹数据工作台：

```bash
enactive data studio
enactive data studio datasets/openpi/libero
enactive data studio datasets/vla_lerobot \
  --workspace outputs/data/studio_annotations \
  --materialize-root outputs/data/curated
enactive data studio \
  datasets/upload/125cm_30deg/VLN-CE-r2r \
  datasets/openpi/libero \
  --include-demo --read-only --host 0.0.0.0 --port 8050
```

输入可以是 data preset、YAML、LeRobot 目录，或包含多个 LeRobot 子目录的集合。网页同步显示全部相机、三维轨迹、每轨独立二维平面和高维状态/动作信号，并支持 crop、子任务片段、标签、逐帧备注、相机框选和 LeRobot v3 物化；不传输入时使用内置多形态演示。`--format-spec <yaml-or-json>` 可为元数据不完整的数据声明位置和姿态列；`--read-only` 仍读取 `--workspace` 中已有 sidecar，但关闭标注与物化写入。详见 `docs/data/studio.md`。

查看数据配置摘要：

```bash
enactive data inspect seg-ce-h16
enactive data inspect upload-all
```

顺带检查数据路径：

```bash
enactive data inspect upload-all --check-paths
```

严格检查数据路径，缺失路径时返回非零退出码：

```bash
enactive data validate upload-all --strict-paths
```

轻量 smoke：

```bash
enactive data smoke seg-ce-h16
```

当前 `data smoke` 是轻量检查，只校验 YAML 结构和路径，不会构建真实 DataLoader，避免在无数据或无 GPU 环境误触发重任务。

按完整 data config 预生成版本化 sharded trajectory norm stats（mixed config 只处理其中
`execution: sharded` 的轨迹条目）：

```bash
enactive data warmup-trajectory-stats \
  scripts/configs/data/mixed__maximal_upload_n1_dataengine_realworld_vqa_cot2__h16.yaml \
  --cache-dir datasets/.cache/enactive_norm_stats/maximal_mixed_h16_decel15 \
  --audit-dir outputs/data/norm_stats/maximal_mixed_h16_decel15/audit \
  --workers 32 \
  --max-steps 0 \
  --expected-datasets 231
```

`--cache-dir` 是独立 stats cache，不会覆写数据源目录里的旧 JSON。`--audit-dir`
中的 `manifest.json` 记录每个 source 的 contract digest、cache 路径、处理步数和
复用/新算状态；`summary.json` 汇总合并 yaw q01/q99、逐 horizon 分布以及
PointNav count 异常；`merged_enactive_norm_stats.json` 用于审计合并分布。
count 原因按 `processed_steps`、`episodes.jsonl` length sum、`info_total_frames` 和
source contract 计数分开汇总，用于区分统计漏样和 source metadata 陈旧。
`--max-steps 0` 是全量扫描，用有限步数抽样时该值也会进入 contract，不会与全量
cache 混用。逐 source 校验完成后还会生成一个不含 histogram `_running_state` 的 compact
merged runtime stats；训练各 rank 只加载这个小文件。多节点时只有 global rank 0 扫描
source identity；compact 文件和本轮 ready manifest 会先广播，再由各节点 local rank 0 发布到本地
`output_dir/enactive_norm_stats_runtime/`。因此 4.1G source cache 可以只在 rank0 本地，训练 output
也不要求共享文件系统。长训使用预热结果时，把 rank0 的 source cache 传给训练：

```bash
enactive train --init "$INIT_CHECKPOINT" ... \
  --env ENACTIVE_NORM_STATS_CACHE_DIR=datasets/.cache/enactive_norm_stats/maximal_mixed_h16_decel15
```

每个 stats 文件都携带 post-transform contract。校验包括 trajectory representation、
action horizon、dataset type、key action horizon、canonical target、`decel_zone_m`、
pipeline version 和 source identity，不再仅看 h16 shape。显式设置
`datasets[].norm_stats_path` 时会 fail-closed：文件缺失、无 contract 或 contract 不匹配都
直接报错，不会覆写该路径或静默回退。完整契约见
[数据体系](../docs/data/index.md#采样与归一化)。
checkpoint/open-loop 内部使用顶层 `premerged_norm_stats_path` 复用 checkpoint 合并统计；这是
eval-only 覆盖，不应写入训练 data config，也不等同于逐 source 的 `datasets[].norm_stats_path`。

`enactive data stats` 是保留的单数据集底层/诊断入口：

```bash
enactive data stats \
  --dataset-path datasets/upload/125cm_30deg/VLN-CE-r2r \
  --output-path output/norm_stats.json \
  --dataset-type UPLOAD_POSE_ONLY \
  --max-steps 10000
```

它不会解析整个 mixed data config，输出也不携带当前 config 的版本化
contract，不应直接设为新训练的显式 `norm_stats_path`。长训前的正式 cache
构建使用 `warmup-trajectory-stats`。

## Tools 入口

`tools/` 下的人工分析脚本可以通过通用入口运行。优先使用已有的专用命令，例如 `enactive tokenizer`、`enactive metadata`、`enactive dagger`、`enactive profile`；没有专用封装时使用 `enactive tool`。

列出全部工具：

```bash
enactive tool list
```

输出包含 `path`、`name` 和 `description` 三列；`description` 是中文用途说明，方便直接判断脚本是做什么的。`--json` 输出会保留兼容字段 `tools`，并额外提供 `items[].description`。

只列出某个子目录：

```bash
enactive tool list --category model_interpretability
```

运行工具。工具参数原样放在 `--` 后：

```bash
enactive tool run model_interpretability/enactive_inspect_vggt_omega_outputs.py -- --help
enactive tool run enactive_inspect_vggt_omega_outputs -- --help
```

`enactive tool run` 只负责统一 repo、Python/shell 和 dry-run/print-cmd；具体参数仍以各工具自己的 `--help` 为准。

RTC 完整预测、committed prefix 和逐关节反馈位置/估算速度图使用：

```bash
uv sync --group eval
enactive tool run eval/plot_rtc_diagnostics.py -- \
  --input <client_result.json-or-run-directory> --output <plot-directory>
```

支持单回合文件或递归扫描运行目录，导出 PNG/PDF 和 `summary.json`。省略 `--output` 时写入输入文件所在
目录或输入目录下的 `rtc_diagnostics/`。速度由反馈位置差分估算并保留正负号；原始预测和请求窗口不等于
最终发布命令。缺少反馈时间戳映射时，反馈位置按采样序号展示，省略速度；详见 [`tools/eval/README.md`](../tools/eval/README.md)。

闭环 episode artifacts 的视频修复和只读浏览使用：

```bash
enactive tool run eval/serve_debug_artifacts.py -- \
  <artifact-source> --host 127.0.0.1 --port 18081
```

模型可解释性脚本的完整三模型矩阵见 `tools/model_interpretability/README.md`。常用入口：

这里的闭环快照离线复测，是指把 Habitat 闭环测试保存下来的某一步图片、历史帧和指令重新喂给模型做扰动分析；它不重新跑完整 Habitat 环境。

```bash
# layerwise action-flow / conditioned 通用
enactive tool run enactive_analyze_text_image_shuffle_occlusion -- --help
enactive tool run enactive_visualize_generator_attention -- --help

# OneVLA 对照
enactive tool run model_interpretability/onevla/onevla_probe_token_attention.py -- --help
enactive tool run model_interpretability/onevla/onevla_analyze_semantic_proxy_occlusion.py -- --help

# InternVLA-N1 对照
enactive tool run model_interpretability/internvla_n1/internvlan1_analyze_semantic_proxy_occlusion.py -- --help
enactive tool run model_interpretability/internvla_n1/internvlan1_analyze_visual_to_action_transfer.py -- --help
```

InternVLA-N1 不套 OneVLA 的 DiT token attention；它主要看 perturbation、semantic-proxy occlusion、pixel-goal/NavDP bridge 和 visual-to-action transfer。

## Checkpoint 和 Metadata

查看 checkpoint 摘要：

```bash
enactive ckpt inspect output/some_run/checkpoint-1000
```

仅含 `config.json` 的目录也可检查。缺失路径或不合法配置返回非零退出码，`--json` 输出含 `ok: false` 和 `error` 的错误对象。
摘要包含 effective `flow_matching_padding_mode`；action-flow checkpoint 缺字段时显示 `padded_denoise`，
OpenDM 导入产物应显示 `valid_only`。
action-flow 摘要在 `operators` 中显示已保存的数值约定和后端。
`training_attention_execution` 缺字段时显示兼容默认 `split`。

旧 checkpoint 的 `config.json` 若还包含已退休的 `model_mode`，或 `model_type` 使用[可迁移的旧身份](../docs/architecture/models/index.md)，先预览并执行一次性迁移：

```bash
enactive ckpt migrate-model-type output/some_run/checkpoint-1000 --dry-run
enactive ckpt migrate-model-type output/some_run/checkpoint-1000
```

该命令同步配置与已有 manifest 的顶层身份。旧 `pi` 和 `cosmos3` 迁移为 `layerwise` 并补充对应 `generator_core`，旧 `dreamzero` 迁移为 `generator`。
旧长名 `layer_conditioned/conditioned_action/generator_owned` 分别改为 `layerwise/conditioned/generator`；
`layer_conditioned` 已有的 `generator_core` 保持不变，缺失时不猜测。
其他已退役身份需要重新导出 checkpoint。迁移保留权重，JSON 结果通过 `updated_files` 报告修改的元数据文件。

检查推理/评测 sidecar 是否齐全：

```bash
enactive ckpt validate output/some_run/checkpoint-1000
```

只检查 metadata 相关 sidecar：

```bash
enactive metadata verify output/some_run/checkpoint-1000
```

重建 metadata：

```bash
enactive metadata rebuild \
  --model default \
  --config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --output-dir output/metadata_cache
```

`--model` 必须选择该次训练使用的 Model preset 或 YAML（示例为 `default`），提供唯一视觉历史合同。
命令通过训练使用的统一 data builder 解析当前 `adapter/path`、horizon 和 source 覆盖值，
输出新的 `metadata.json`，不合并旧文件里的统计。动作统计来自实际启用的 transform。
数据集路径和 adapter 统一写在 Data YAML；`--dataset-path`、`--data-config-name` 和未使用的
`--relpose-max-samples` 已移除。训练仍负责发布模型输入对应的 checkpoint-local sidecar 与 manifest。

## 评测

训练数据 open-loop eval：

```bash
enactive eval data output/some_run/checkpoint-1000 --samples 50
```

预览 eval 命令：

```bash
enactive eval data output/some_run/checkpoint-1000 \
  --samples 50 \
  --dry-run \
  --print-cmd
```

指定 prompt、context mix、输出目录：

```bash
enactive eval data output/some_run/checkpoint-1000 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --context-mix none=1.0 \
  --output outputs/eval/my_eval
```

batch eval：

```bash
enactive eval data output/some_run/checkpoint-1000 \
  --batch \
  --gpus 4 \
  --batch-size 8 \
  --samples 200
```

只评测某个数据集路径：

```bash
enactive eval data output/some_run/checkpoint-1000 \
  --dataset-path datasets/upload/125cm_30deg/VLN-CE-r2r \
  --dataset-config UPLOAD_POSE_ONLY \
  --samples 50
```

trained RTC 关节 checkpoint 的 open-loop A/B：

```bash
enactive eval data output/some_run/checkpoint-1000 \
  --action-chunking sync --samples 50 \
  --output outputs/eval/rtc_sync

enactive eval data output/some_run/checkpoint-1000 \
  --action-chunking rtc --rtc-strategy trained-prefix \
  --action-execute-horizon 25 --samples 50 \
  --output outputs/eval/rtc_async

enactive eval data output/some_run/checkpoint-1000 \
  --action-chunking rtc --rtc-strategy training-free \
  --rtc-max-prefix-steps 5 --action-execute-horizon 25 --samples 50 \
  --output outputs/eval/rtc_training_free
```

RTC 使用同一 episode 的上一预测未执行后缀，不使用 GT action 作为前缀。`--action-chunking` 决定是否重叠
执行，`--rtc-strategy` 决定模型如何利用 prefix：`trained-prefix` 使用训练过的 action prefix conditioning，
`training-free` 使用推理期 guidance，不要求 checkpoint 学过 prefix。默认 `auto/auto` 从 status 的
`rtc_strategies` 能力集合中选策略；当前 navigation `--batch` evaluator 尚不支持 RTC，这与 online navigation
handler 的 prefix capability 是两个独立入口。

启动 online policy server：

```bash
enactive online server output/some_run/checkpoint-1000 --port 9998
```

导航和操控入口都读取 `ENACTIVE_SIM_HOST`。默认监听 `0.0.0.0`，仅本机使用时可设置 `ENACTIVE_SIM_HOST=127.0.0.1`。
非交互 `online client` 会先保存 episode 结果和 `summary.json`，然后在策略请求或动作执行出错时返回非零状态。此类 episode 不计入成功率。

stable action noise 的默认 namespace 是路径无关的 `enactive`。paired baseline/candidate 必须使用相同
`--action-noise-seed` 和 `--action-noise-namespace`；省略 namespace 即共享默认值。只有复现旧版本结果时，
才把旧 checkpoint 目录 basename 显式传给 `--action-noise-namespace`。

需要显式选择模型 compute precision 或可选的 `inference.compile_mode` 时传
可选的 `--inference-runtime <path>`。参数 dtype 由 checkpoint 恢复。
编译在实际请求时触发，新的 batch 或 prefix KV 序列长度可能重编译；server 没有独立的形状预编译参数，
健康检查也不会预热模型。simulator/benchmark 协议由 client 转成
canonical HTTP contract，不通过 inference runtime 选择，也不提供独立 task policy server。

兼容写法仍可用：

```bash
enactive online server output/some_run/checkpoint-1000 --port 9998
```

Habitat eval：

```bash
enactive online habitat output/some_run/checkpoint-1000 \
  --prompt scripts/configs/prompts/cot_10img.py \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --target 100 \
  --ids 0,1,2,3
```

通用 closed-loop launcher：

```bash
enactive online closed-loop output/some_run/checkpoint-1000 \
  --simulator ue \
  --prompt scripts/configs/prompts/cot_10img.py \
  --port 9998 \
  --gpu 0 \
  --out outputs/eval/some_run_ue
```

存在本机 client hook 时，launcher 默认最多尝试 3 次；用 `--max-attempts` 显式调整。达到上限但
`result.json` 仍未满足 `--target` 时命令失败，不会无限重启 server/client。

`enactive online habitat` 使用动态 episode 队列；`--workers-per-gpu` 配置仿真 client 数，
`--policy-servers-per-gpu` 配置独立模型服务数。多个 client 可连接同一服务，由独立 session 管理状态。`--target/--ids` 用于固定 episode
canary；完整 split 不传 `--ids`，`--target` 保持 `0`。普通评测将同一个动态 Run 目录用于 `--out` 和
`--resume-from`，从 scheduler ledger 恢复当前已提交结果与尝试次数，可以改变 GPU 和 worker 数。
独立节点结果使用 `python -m scripts.entrypoints.eval.merge_habitat_split --catalog <full-catalog>
--source <node-a> --source <node-b> --output <merged>` 合并；完整成员、提交状态和推理合同均须一致，
不接受仅按数量判断完成。详见 [Habitat 跨节点合并](../docs/training/habitat_eval.md#merge-full-split)。

EVTBench 的 STT/DT/AT 使用同一个动态队列和资源规划接口。其原生 adapter 按原始
`dataset_index` 标识任务，因为官方 `episode_id` 在 split 内会重复：

```bash
enactive online evtbench output/some_run/checkpoint-1000 \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --suite stt \
  --camera-profile scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml \
  --gpus 2 3 --workers-per-gpu 2 --base-port 19000 \
  --target 10 \
  --out outputs/evtbench_eval/checkpoint-1000/stt
```

EVTBench bridge 每个 native step 都读取独立的 `front/left/right/rear` RGB，并通过 canonical
`rgb_views` 交给 `cot_10img_current4view.py`。上面的严格 camera profile 固定四视角、离地高度
`1.5 m` 和渲染 HFOV `120°`；有效配置会记录到 `run_manifest.json`。不传 profile 时使用 benchmark
默认相机。camera-aligned 结果属于修改相机合同后的 ablation，不是官方默认相机口径。

`--target=0` 跑原生 split 的完整 episode 集合。每个 worker 拥有一个 TrackVLA Habitat 实例，
每个 policy server 独立加载模型；服务内的 session 并发不等于模型请求 batching。根 `summary.json` 汇总官方
success/following/collision rate；续跑用 `--resume-from <已有目录>`。

启用 Codex agent 高层规划：

```bash
enactive online habitat output/some_run/checkpoint-1000 \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --gpus 0 1 --workers-per-gpu 8 --base-port 12000 --target 38
```

Navigation 的 canonical 配置与注册表一一对应：`navigation__codex_agent.yaml`、
`navigation__mrr.yaml`，均位于 `scripts/configs/high_policy/`。
每份 YAML 只允许自己的 provider section。

它只从 checkpoint 训练过的 history sampling 中选择命名 profile；10 帧前视合同、当前多视角
合同和现有 stop gate 保持不变。Codex Agent 默认按 segment 完成事件重规划；旧固定频率实验
需使用将 `scheduler` 设为 `env_steps` 或 `act_calls` 的 High Policy YAML variant。两种导航 provider、输出字段和
scheduler 对比见 [`docs/architecture/high_policy/navigation/index.md`](../docs/architecture/high_policy/navigation/index.md)；
Codex Agent 工具协议见 [`docs/architecture/codex_agent_high_policy.md`](../docs/architecture/codex_agent_high_policy.md)。

真实世界 / Go2 部署 client：

```bash
enactive online server output/some_run/checkpoint-1000 \
  --port 9998 \
  --cuda 0 \
  --compute-precision bf16

enactive online client --backend go2 \
  --server-url http://<server_ip>:9998/act \
  --instruction "Walk to the kitchen and stop at the table" \
  --net-iface eth0 \
  --camera-views auto \
  --dashboard --dashboard-port 18080
```

`enactive online client` 也支持 `--backend agx_cobot` / `--backend arx` / `--backend habitat` / `--backend hm3d` / `--backend ovon` / `--backend insight` / `--backend mujoco` / `--backend evtbench` / `--backend ue`，用于同一套 live loop 对接不同 `SimulatorClient`。AGX Cobot 使用 `scripts/configs/robots/agx_cobot__cobot_magic_2.yaml` 声明 ROS topic 和安全限位，默认使能机械臂并发布通过安全检查的双臂命令；显式 `--disable-motion` 才切换为只观测。`safety.tracking_timeout_s` 是命令发布后等待关节进入 `max_tracking_error` 的最大窗口，不是每步固定延迟；反馈断流仍由 `ros.max_sensor_age_s` 独立判断。MuJoCo 的 LIBERO 本机评测显式使用 `--env-profile libero --env-config libero_spatial`；旧版 SDK 可由 `--env-python` 放进隔离环境，但 `/act`、episode、summary 和视频仍由统一主进程拥有。

EVTBench 使用 `--env-config stt|dt|at --env-root benchmarks/EVTBench`。worker 默认使用仓库 `.venv`，安装 `evtbench` 组后可用 `enactive doctor --evtbench` 检查原生绑定。[EVTBench 安装步骤](../docs/closed_loop/evtbench.md)
`--action-execute-horizon` 是可选覆盖；不传时 server 从 checkpoint 的完整 action Horizon 取半 Horizon
执行窗口，因此 h10/h16/h50 分别为 5/8/25。同步模式在窗口后重规划，RTC 模式按下述 overlap 合同并行推理。
显式传值时 client 与 server 会按该整数协商并校验。
`--action-chunking auto|sync|rtc` 是 client 侧执行模式，`--rtc-strategy auto|trained-prefix|training-free`
是模型 prefix 使用策略。默认 `auto/auto` 从 backend temporal subchunk、handler prefix 编码、model hook 和
checkpoint/status `rtc_strategies` 的交集中选策略，优先 trained-prefix，其次 training-free；没有安全交集时回退同步。
当前 AGX Cobot、ARX 和 MuJoCo backend 支持 temporal commit。navigation handler 已能编码 Pi prefix，但现有导航 backend
是空间 lookahead，仍保持同步。`sync` 强制同步基线，`rtc` 在能力不满足时快速失败。Server 命令和
Inference/Robot YAML 都没有第二个 RTC 开关。

已有 `--dashboard` 会显示 RTC 完整预测与 committed prefix 的逐维对比、请求执行窗口和测量/调度延迟。
执行状态描述 apply 调用结果，不证明整段原始预测已执行。离线导出与产物合同见
[`docs/closed_loop/deployment.md`](../docs/closed_loop/deployment.md#rtc-diagnostics)。

Cobot 从干净 robot shell 启动时不需要单独 source ROS；默认 robot YAML 已声明 ROS setup、domain 和
system Python。机器人不能直连 GPU policy 端口时，先在独立终端手动建立 policy 本地转发和可选 dashboard
反向转发：

```bash
ssh -N -T -o ExitOnForwardFailure=yes \
  -L 9998:127.0.0.1:9998 \
  -R 18080:127.0.0.1:8080 \
  <gpu-user>@<gpu-host>
```

然后用统一 client 参数启动：

```bash
.venv/bin/enactive online client --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --dashboard --dashboard-port 8080 \
  --max-act-calls 10000 --episodes 1
```

GPU 机器通过反向转发打开 `http://127.0.0.1:18080/`。SSH 是部署环境准备，不是 `online client` 参数，
也不写入 robot YAML；直连时直接把 `--server-url` 指向 GPU 可达地址。
完整的 Server、SSH 通道、Client 三终端生命周期见
[`docs/closed_loop/deployment.md`](../docs/closed_loop/deployment.md)。
ARX X5 / AC One 使用 `--backend arx --env-config scripts/configs/robots/arx__ac_one.yaml`，
复制为本机 robot YAML，并按训练数据 FPS 设置 `control.model_hz`；默认允许运动，`--disable-motion` 只观测。ARX 的原始夹爪单位为弧度，
不会应用 Cobot 的目标裁剪与跟踪门槛。AC One 准备姿态通过同一 Dashboard 提交，发送成功不等于到位。
完整流程见 [ARX 接入](../docs/closed_loop/arx.md)。

ARX 真机在线 RLT 在 `online client` 上使用 `--rlt-executor-token-file`、`--dashboard` 和显式 `--action-execute-horizon`。在线作业租用这个执行器；用 ARX 录制示范做 Stage 1 或离线 Actor-Critic 都不需要启动它。

LIBERO SDK 是独立的外部 benchmark submodule，不从 OpenPI 仓库借用运行时文件：

```bash
git submodule update --init benchmarks/LIBERO
enactive online client --backend mujoco \
  --server-url http://127.0.0.1:9998/act \
  --env-profile libero --env-config libero_spatial \
  --env-root benchmarks/LIBERO \
  --env-python .libero-eval-venv/bin/python \
  --trials-per-task 50 --action-execute-horizon 5 \
  --env-seed 7 --episodes -1 \
  --output outputs/eval/enactive-native-libero-spatial
```

每个 episode 完成后立即保存自己的视频和 summary；整套 `client_run_video.mp4` 只在批量结束后编码一次。
操控 checkpoint 可在 server 端加
`--high-policy-config scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml`，由 Codex 在冻结 VLA 和
固定解析 primitive 之间逐轮选择；完整 checkpoint 导入、memory 和 RPent 对照命令见
[`Codex Harness`](../docs/architecture/harness_vla.md)。
同一个 `--high-policy-config` 也用于 navigation mode；CLI 根据 checkpoint manifest 的
`runtime.online_policy_contract` 自动把
YAML 交给 navigation 或 manipulation owner。顶层 `provider` 选择实现，provider section 保存专属参数。
`--high-policy` 只保留为无 YAML 时的默认选择，以及同名确认或 `off` 临时关闭；跨 contract/provider 会在加载权重前报错。
`xhigh` planner turn 没有累计墙钟上限；Harness client 使用 `--timeout 0`，表示 TCP 连接仍限时 10 秒，
但 `/act` 响应只要服务端持续规划就一直等待。同一观测的稳定 `request_id` 会复用 server 缓存结果，连接恢复后
不会重复下发 primitive。每个 planner round 必须在 300 秒内产生 function call，否则由
`codex_harness.progress_timeout_s` 中断并重试；变化中的 reasoning 文本只用于 UI，不能延长该截止时间。
协议化摘要持续 120 秒仍没有 function call 时由 `codex_harness.summary_stall_timeout_s` 提前中断。
planner 没有固定工具轮数上限；连续 3 轮只复用
已经见过的工具参数和结果时，才由 `codex_harness.max_stalled_tool_rounds` 判定无新证据。文本完成但没有 function call 和上游瞬时
`stream_read_error` 都会自动重试 2 次；可用 `codex_harness.response_retries` 调整。
RPent 对照使用 `--env-variant pro --env-config libero_10_task`，环境根为
`--env-root ../reference/LIBERO-PRO`，并设置
`--env-seed 0 --env-max-steps 10000 --env-perception-resolution 1024`；标准 LIBERO 仍可用
`--env-max-steps 1200` 显式扩展 episode 预算。RPent Harness server 还必须显式使用
`--inference-steps 5`；模型 action horizon 保持 10，client 的 `--action-execute-horizon` 保持 5。
SAM3 使用 `codex_harness.sam3_checkpoint: checkpoints/sam3/sam3.pt` 和 `sam3_device: cuda`，由
Enactive policy 进程按需加载，不需要 RPent checkout 或独立 HTTP 服务。显式 RPent 对照可把导出的官方
Task/Global Memory 数据目录通过 `codex_harness.reference_memory_dir` 只读加载。Task-Specific reference
始终选择匹配 suite/task 的 seed-0 audit/recipe；当前评测 seed 只标识 episode，不参与 reference 文件名。

交互 Harness 调试在 MuJoCo client 增加 `--dashboard --dashboard-port 18080`，无需新前端。网页会显示
base/wrist 图像、LIBERO 环境目标、success 和 High Policy 下发给 Low Policy 的指令；task 下拉框切换
benchmark task，“重置回合”切换该 task 的 trial。网页 instruction 会进入 canonical `/act`，但不会
覆盖所选 task 的 BDDL success predicate。标题右侧固定小点只表示 High Policy 是否启用，下面大灯只表示
当前活动；规划临时窗口只显示清洗、去重后的最新语义摘要。

backend 只选择 client 实现；环境连接统一使用 `--env-url` / `--env-config`
/ `--env-root`，网络接口统一使用 `--net-iface`，相机合同统一使用
`--camera-views` / `--camera-map` / `--image-width` / `--image-height`。
旧 backend 前缀参数只在 `enactive online client` 内部作为隐藏参数兼容；不会再注册第二套根命令。

Client 只从 `enactive online client` 启动，backend 通过参数选择，不为具体环境增加根命令。例如：

```powershell
python -m cli online client --backend habitat --server-url http://127.0.0.1:9998/act
```

机器、端口和可执行文件属于本机部署配置，不属于 CLI 命令名，也不随开源仓库绑定某台机器。
重渲染已有 client 输出视频：

```bash
enactive online render-videos --output output/deploy_run --fps 2.0
```

## 分布式工具

根据 runtime 计算默认 accelerate 配置：

```bash
enactive distributed plan --runtime upload --nodes 2 --gpus-per-node 8
```

已有拓扑必须与指定节点数和总进程数一致。`--allow-missing` 允许缺少默认拓扑时继续输出 batch 规划。

查看分布式相关环境变量：

```bash
enactive distributed env
```

检查 accelerate：

```bash
enactive distributed check-accelerate --version
```

检查 NCCL/IB 常用命令是否存在：

```bash
enactive distributed check-nccl
```

多机启动器按到 rank 0 的本机路由选择 socket interface，并从本机 Active InfiniBand/RoCE 端口中选择
最高速率的一组，不要求节点间 HCA 名、端口号、速率和 rail 数相同。任一节点没有 RDMA 时，在所有节点
传 `--nccl-transport tcp`；自动探测出的 InfiniBand/RoCE fabric 类型也必须跨节点兼容，不要混用强制
TCP 与 RDMA。

## Tokenizer 工具

训练 pi_fast action BPE：

```bash
enactive tokenizer train-bpe \
  --data-config seg-ce-h16 \
  --output-dir output/bpe_assets_test \
  --num-samples 200000 \
  --vocab-size 2048
```

先预览：

```bash
enactive tokenizer train-bpe \
  --data-config seg-ce-h16 \
  --output-dir outputs/tokenizers/enactive-bpe \
  --num-samples 100 \
  --dry-run \
  --print-cmd
```

评估 BPE：

```bash
enactive tokenizer eval-bpe \
  --data-config seg-ce-h16 \
  --tokenizer current=enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1 \
  --output-json output/bpe_eval.json
```

查看 tokenizer JSON：

```bash
enactive tokenizer inspect enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1
```

## 原生导航与任务归一化

HM3D、OVON、INSIGHT 复用 `enactive online` 的 policy server、episode scheduler 和 canonical client。
模型 Python 与仿真 Python 分开指定：HM3D/OVON 使用各自原生 SDK，INSIGHT 使用 Isaac 环境。
先按对应命令 `--help` 提供数据、场景、解释器及 profile；初始化代码依赖：

```bash
git submodule update --init benchmarks/HM3D-ObjectNav benchmarks/HM3D-OVON benchmarks/Light-INSIGHT-Bench
enactive online hm3d --help
enactive online ovon --help
enactive online insight --help
```

仅运行导航 client 的 checkout 可用 `uv sync --only-group navigation-client` 安装客户端依赖，通过
`.venv/bin/python -m cli online client` 启动。该组包含 `--dashboard`、`--save-snapshots` 和 H.264 视频依赖。
模型权重与推理依赖由服务端拥有。省略 `--max-act-calls` 时采用后端或 episode 的调用预算，
两者都未提供时采用 60 次。HM3D 和 OVON 使用各自的原生步数预算。
动态队列按场景亲和分配 episode，复用输出目录恢复时跳过已确认完成的 episode。
多机使用互斥 episode ID 集合；policy session、结束 ACK 和 DAgger 提交回执分别绑定同一 episode 身份。

数据集显式声明 `navigation_task` 后，训练生成 `navigation_normalization_v1` 任务统计表。
checkpoint manifest 的 `normalization_file` 决定归一化格式；普通 checkpoint 继续使用其原有统计。
在线请求按 `navigation_task` 选择统计，同一 session 内不能切换任务，也不会修改共享模型状态。
`--normalization-task` 和 `--normalization-path` 用于显式选择或覆盖统计；离线评测与在线推理共享此选择规则。
详情见 [HM3D ObjectNav](../docs/closed_loop/hm3d.md) 与各命令帮助。

## DAgger 工具

DAgger 配置使用严格的版本 3 JSON 合同，生成配置会记录任务、teacher、统计与配置摘要。
训练标签和原生环境实际执行的纠正动作分别记录；成功的 episode 结束回执只引用已经提交的 replay 索引。
HM3D/OVON 的目标进度由各自原生 teacher 提供，EVTBench tracking 使用 native tick 观察窗口。

ScaleVLN 使用 `--habitat-config scripts/eval/configs/vln_scalevln_no_oracle.yaml` 与 `SCALEVLN_ROOT`。
该原生路线采集读取 manifest/shards；水平四视角设置 `INIT_LOOK_DOWN_STEPS=0`。

`enactive dagger collect` 默认使用 Habitat `train` split。默认采集 R2R；RxR 使用
`--habitat-config scripts/eval/configs/vln_rxr_en_no_oracle.yaml`。省略 `--ids` 且显式传入
`--target 0` 会采集完整 split；省略 `--ids` 并传入正数 target 会从 split 中采集对应数量。
非 `gt_dense` 的 Habitat collect 自动使用 `habitat_replay` teacher label：它在隔离的 sensor-free shadow Habitat-Sim
中复制 student pose，执行 reference/official-goal greedy follower，并严格校验 navmesh 与主环境未被修改；
失败会拒绝 label，不回退为不受验证的几何 teacher。该模式只属于 Habitat DAgger，普通 eval、EVTBench 和
UE 仍使用各自的 teacher contract。
EVTBench STT 使用同一入口：

```bash
enactive dagger collect output/train/checkpoint-XXXX \
  --simulator evtbench \
  --suite stt \
  --dataset-split train \
  --ids 6295,6296,6297 \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --output outputs/dagger/evtbench_stt \
  --target 3 \
  --gpus 0 \
  --workers-per-gpu 1 \
  --action-execute-horizon 8 \
  --execute-corrections \
  --target-path-length-m 1.5
```

这里模型每次仍输出完整 h16，h8 只作为空间 lookahead；EVTBench client 从中选择一个 native tick 可达的
最远位姿并生成单个速度命令，teacher 接管时复用同一个控制器。worker 按主人真实上一 tick 运动和当前计划
步长预测下一位置，并在其周围 `2m` 全圆生成 NavMesh 候选；collector 选择单 tick 时空安全且路径最短的
候选生成 canonical h16 teacher label。前方、侧方和后方只要满足官方距离/可见性和动态安全条件都有效；
只在恢复成功后提交整个纠正周期。EVTBench 不接受 `--single-step-student`。

UE DAgger 也从本入口启动，NavBench 配置负责 task、train split 和分布式资源：

```bash
enactive dagger collect output/train/checkpoint-XXXX \
  --simulator ue \
  --navbench-config configs/benchmark/runs/enactive_vln_dagger.yaml \
  --navbench-cluster <machine-cluster.yaml> \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/dagger/ue_vln \
  --target 16 \
  --execute-corrections \
  --single-step-student
```

checkpoint、prompt、output 和内部 DAgger payload 都由 CLI 填入；不要在模板中写第二套默认值。UE 的
GPU/Windows/UE 槽位只从 NavBench run/cluster 配置读取，因此不传 `--gpus`。固定 episode 使用
`--ids a,b,c` 并省略 `--target`。`enactive benchmark run --simulator ue` 只负责 evaluation。
UE oracle 默认在本地持续执行，不重复请求 server；需要保存 oracle 中间帧时显式传
`--query-server-during-oracle`。

UE evaluation 和采集共享 `--navbench-cluster`、`--dataset-root`。cluster 优先级为
`--navbench-cluster` > `--env NAVBENCH_CLUSTER_CONFIG=...` > `--env-file` > shell 环境；
相对路径按 Enactive 项目根解析，再以绝对路径环境变量传给 run 模板的
`${NAVBENCH_CLUSTER_CONFIG}`。数据根默认 `data/datasets/eval/navbench`，覆盖目录应包含
`dataset.json`；`--dataset-root` 仅用于 UE。

evaluation 的固定 episode 使用可重复的 `--episode-id`，不与 `--limit` 同用；已有 run 可用
`--resume-from` 加可重复的 `--retry-termination-reason` / `--retry-scene-ref` 选择重跑范围。
顶层 `--dry-run` 只打印命令，不启动模型、UE 或采集 finalization。

NavBench 成功结束后，CLI 自动把 `dagger_samples/sessions/` 合并成
`dagger_samples/all_samples.jsonl`，重复 canonical request 保留最新记录；失败或中断不发布新的正式
replay。session 目录保存 JSONL 引用的图片，不能在合并后删除。UE `hard_failure` 只接受默认的
`--dataset-format jsonl`。

检查 DAgger JSONL：

```bash
enactive dagger inspect outputs/eval/run/dagger_samples --min-corrections 1
```

合并 DAgger JSONL：

```bash
enactive dagger merge dagger_samples/a.jsonl dagger_samples/b.jsonl \
  --output dagger_samples/merged.jsonl
```

只保留 correction 样本：

```bash
enactive dagger merge dagger_samples/*.jsonl \
  --output dagger_samples/corrections.jsonl \
  --correction-only \
  --min-corrections 1 \
  --balance-by-failure-type
```

生成带 `dagger_jsonl` 的临时 data config：

```bash
enactive dagger build-data-config \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --dagger-jsonl dagger_samples/corrections.jsonl \
  --output outputs/dagger/stage/configs/data_with_dagger.yaml
```

`dagger build-data-config` 和 `dagger train` 都接受 `--exclude-base-trajectory`。生成的 Data YAML 保留基础轨迹的归一化统计来源，并从训练批次移除其轨迹样本。

启动 DAgger 训练前先 dry-run：

```bash
enactive --dry-run dagger train output/train/checkpoint-XXXX dagger_samples \
  --output outputs/dagger/stage \
  --base-data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --model-config scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
  --runtime-config scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml
```

采集 Habitat GT dense 样本时，server 输入仍走当前模型/prompt/history 格式，teacher label 来自 GT reference path，Habitat oracle 负责实际闭环执行：

```bash
enactive dagger collect output/train/checkpoint-XXXX \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/dagger/stage/gt_dense_collect \
  --target 3 \
  --ids 70,76,89 \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --mode gt_dense \
  --execute-corrections \
  --target-path-length-m 1.5 \
  --query-server-during-oracle
```

把 GT-dense JSONL 后处理成 sharded execution 可直接读取的 LeRobot pose-only 目录：

```bash
enactive dagger export-sharded-dataset outputs/dagger/stage/gt_dense_collect/server/dagger_samples \
  --output datasets/dagger/gt_dense_enactive_pose_only
```

这个导出目录包含 `data/*.parquet`、`videos/chunk-000/video.front/*.mp4` 和 `meta/*.jsonl`，适合在 data YAML 里使用 `adapter: habitat_discrete_pose`。普通 hard-failure DAgger correction 使用 `adapter: dagger_replay`，因为 per-step `loss_weights/intervene_flags` 不是 pose parquet 能表达的训练语义。

生成多轮 DAgger 计划。YAML 只接收 `rounds` 和 `output`，各阶段参数直接传给对应命令。

```bash
enactive dagger iterate output/train/checkpoint-XXXX \
  --config scripts/configs/dagger/enactive_dagger_stage.yaml \
  --rounds 3 \
  --plan-only
```

可视化轨迹：

```bash
enactive dagger viz dagger_samples/merged.jsonl \
  --output outputs/dagger/trajectory.gif
```

## Psi0 下载、转换与训练 Lockstep

Psi0 是导入/parity 来源，不是新的模型类型。转换后的 checkpoint 使用
`model_type=conditioned` 和来源中立的三轴 assembly；其中 action core 是 `joint_attention_dit`，condition source
是 understander hidden states，condition projector 是 `identity`。正式训练继续走统一 `enactive train`。

```bash
git clone https://github.com/physical-superintelligence-lab/Psi0 ../reference/Psi0
cd ../reference/Psi0 && uv sync --group psi && cd -

enactive psi0 download --output-dir outputs/weights/psi0

VLM=outputs/weights/psi0/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k
ACTION=outputs/weights/psi0/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k/action_header.safetensors
enactive psi0 convert \
  --vlm-checkpoint "$VLM" \
  --action-checkpoint "$ACTION" \
  --output-dir output/policy-init-conditioned-joint-attention-dit

# 在线/benchmark 导入完整 task run，不能只使用基础 action header。
enactive psi0 convert \
  --vlm-checkpoint "$VLM" \
  --run-dir <official-task-run> \
  --checkpoint-step 40000 \
  --output-dir output/policy-conditioned-joint-attention-task

enactive psi0 train-lockstep \
  --action-checkpoint "$ACTION" \
  --enactive-checkpoint output/policy-init-conditioned-joint-attention-dit \
  --reference-root ../reference/Psi0 \
  --workspace outputs/analysis/psi0_lockstep \
  --num-steps 20 \
  --snapshot-steps 1,10,20 \
  --atol 0 --rtol 0
```

RTC task run 的 lockstep 可直接把 `--action-checkpoint` 指向官方 combined `model.safetensors`，并传
`--rtc-max-delay 8`。该值保留官方 exclusive 上界语义；fixture 实际生成 0 到 7 的 prefix，转换后的
checkpoint 则以 `rtc_training_max_delay_steps: 7` 保存同一合法范围。

转换将 VLM tensor 双射到 `understander.*`，将 action header 的 181 个 tensor 双射到
`generator.flow_model.*`；报告逐 tensor 检查 key、shape、dtype 和值。lockstep 两侧读取同一组固定
hidden/state/action/noise/sigma/dropout seed，比较每步 loss、global grad norm、probe 和里程碑全参数快照。
完整 task run 转换还会恢复 H/D、图像 resize/crop、state/action bounds normalization 和 RTC capability；
统一 online server 只消费这些 checkpoint 合同，不按模型或来源名称分流。

正式 post-training 使用 H16 Data、官方优化器/精度 runtime 和普通 DDP：

```bash
enactive train --init "$INIT_CHECKPOINT" conditioned-qwen3-vl-joint-attention-dit <compatible-h16-data-preset-or-yaml> \
  --runtime joint-attention-dit-posttrain \
  --accelerate ddp-g2 \
  --output output/conditioned-joint-attention-dit-posttrain
```

`joint-attention-dit-posttrain` 固定 BF16 compute、BF16 frozen understander、FP32 generator、两卡
global batch 128、AdamW `lr=1e-4`、constant scheduler 和 clip 1.0。官方配置中的
`warmup_steps=1000` 被 Transformers `constant` scheduler 忽略，因此两侧实际都从首步使用完整 LR。组件级
参数 dtype 当前不支持 FSDP。

## OpenPI 下载、转换与 Parity

官方 π₀-FAST 直接从 Orbax 导入 `model_type=understander`：

```bash
uv sync --group checkpoint-import
enactive openpi download pi0-fast-base --output-dir outputs/openpi/pi0_fast_base
enactive openpi convert-fast \
  --openpi-checkpoint outputs/openpi/pi0_fast_base \
  --policy-tokenizer /path/to/paligemma_tokenizer.model \
  --action-dim 32 --action-horizon 32 \
  --output-dir output/policy-init-understander-paligemma-pi0-fast
```

用 `--init` 加载上一步导出的官方权重。训练命令使用 FAST 别名，并显式选择与这些权重配套的 Prompt。

```bash
enactive train --init output/policy-init-understander-paligemma-pi0-fast pi0-fast /path/to/matching_data__h32.yaml \
  --runtime autoregressive-action-fast \
  --set runtime.prompt_path=scripts/configs/prompts/action_token_state_instruction.py \
  --dry-run --print-cmd
```

Data 必须是真实匹配 H32 的配置。DROID 来源则显式覆盖 checkpoint、action/state width，改用 H10 Data；
维度分别读取真实 DROID 转换 checkpoint，视角、图像预处理和归一化也从该工件恢复。
Model/Runtime 不声明 Horizon，也不自动绑定彼此。

H/D 必须明确，不从权重猜。`--normalization-json` 与 `--asset-id` 互斥；统计来源与
`--policy-input-json` 同时提供时发布 `converted_policy`，均缺失时发布 `initialization`，缺一报错。
`--processor-path` 可选；保存 dtype 默认 FP32，`--max-shard-size` 默认 5GB；
`--action-token-max-length` 默认 256，`--max-token-len` 是非图像前缀文本上限，默认 250。
训练保留完整动作后缀，超后缀预算时报错，不复刻官方对完整非图像序列的总长度裁剪。
转换保留 SentencePiece 动作词表和完整 Action 前后缀，执行完整参数覆盖、shape 与 strict load 校验；
逐元素重排证据来自 fixture 测试，不等于 JAX/HF BF16 全模型逐位一致或完整真机 parity。
输出目录必须不存在或为空；导入 codec 保存 `clip_input=false`，继续训练恢复该设置。
详见[官方 FAST 导入](../docs/architecture/models/understander.md#official-fast-import)。

从官方 GCS 下载 pi0.5 LIBERO JAX/Orbax checkpoint：

```bash
enactive openpi download pi05-libero --output-dir outputs/openpi/pi05_libero_jax
```

先用 OpenPI 官方脚本把 JAX checkpoint 转成 PyTorch，再把 PyTorch checkpoint 转成 LayerwiseModel：

```bash
enactive openpi convert \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --output-dir outputs/openpi/policy_pi05_libero \
  --no-discrete-state-input \
  --normalization-json /path/to/norm_stats.json \
  --policy-tokenizer /path/to/paligemma_tokenizer.model
```

默认从源 `config.json` 继承 action horizon；没有 config 的 RPent Pi0.5 LIBERO checkpoint 需要显式传
`--action-horizon 10 --no-discrete-state-input`。连续 state 转换只自动检测 checkpoint-local sidecar；
源目录没有 normalization/tokenizer 时必须用 `--normalization-json` / `--policy-tokenizer` 显式传入，
不会静默选择仓库全局 LIBERO 资产。真实 checkpoint
model-to-action parity：

```bash
enactive openpi parity \
  --openpi-root /path/to/openpi \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --enactive-checkpoint outputs/openpi/policy_pi05_libero \
  --workspace outputs/openpi/policy_pi05_libero/parity
```

OpenPI reference 和 LayerwiseModel 分别使用自己的 Python 环境，读取同一份三路图像、token ids、state 和固定
noise，最终只比较 action。默认使用 `atol=rtol=1e-5` 的 float32 容差并记录 `exact`；传
`--atol 0 --rtol 0` 可要求 bitwise。通过 `--input` 可传入
`tools/openpi/prepare_libero_pi05_input.py` 生成的官方 LIBERO 真实图像/token 输入。该命令覆盖完整模型
forward/denoise，不包含 LIBERO checkpoint 的 state normalization 和 action postprocess。

只做 mapping/load 检查，不保存：

```bash
enactive openpi convert \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --output-dir outputs/openpi/policy_pi05_libero_check \
  --skip-save
```

完整 JAX 到 PyTorch 命令、隔离进程产物以及 raw observation adapter 的当前边界见 `docs/golden_path.md`。

Enactive 的 `pi05_libero` 训练使用 `pi05-openpi`，对应
`enactive_layerwise__paligemma_action_native_und_state.yaml`。将 `INIT_CHECKPOINT` 指向与 LIBERO H10 兼容的完整初始权重。

```bash
.venv/bin/python tools/openpi/download_openpi_libero.py --download --verify
enactive train --init "$INIT_CHECKPOINT" pi05-openpi openpi-libero-h10 \
  --runtime openpi-pi05-libero \
  --accelerate fsdp-limit-all-gathers-g8 \
  --output output/pi05-libero-reproduction
```

此模型的正式 CLI 入口是 `layerwise-paligemma-action-native-und`。原生视觉、Flax tanh-GELU、Torch SDPA 是
OpenPI LIBERO 唯一的 20 步 CI 配方。若需复现历史 LIBERO eager 联合训练调试，可在上面的 `train` 命令增加
`--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}'` 和 `--set model.training_attention_execution=joint`。
常规单帧训练选择 `pi05`。
Horizon 由 Data 选择，初始化 checkpoint 的 flow-stat 张量须与该 Horizon 匹配。

`libero_panda` profile 和训练 parity 工具见 `docs/data/index.md`。只有 reference parity runner
需要官方 OpenPI checkout；正常 Enactive 训练不需要。

连续训练数值对齐使用四卡官方 JAX 与四卡 Enactive FSDP 的 lockstep。将 `SDPA_INIT` 指向按上述 Flax GELU + SDPA 配方物化的 LIBERO H10 初始 checkpoint。

```bash
enactive openpi train-lockstep \
  --enactive-checkpoint "$SDPA_INIT" \
  --runtime-config scripts/configs/runtime/vla__openpi_pi05_libero.yaml \
  --workspace outputs/analysis/openpi_pi05_lockstep_100 \
  --exchange-dir /tmp/openpi_pi05_lockstep_100 \
  --num-steps 100
```

官方 runner 直接调用未修改的 `scripts/train.py` DataLoader、`init_train_state` 和 `train_step`。每一步只发布
一个实际增强后的 global batch、noise 和 flow time；Enactive 完成对应 FSDP update 后才进入下一步。
`comparison.json` 比较全部 100 步 loss/global grad norm，并在 step 1/10/100 比较五个映射参数的
梯度、AdamW delta、参数和 EMA。默认并发拓扑中官方使用 0-3、Enactive 使用 4-7；
默认的顺序执行模式只需要一组四张 GPU，两个阶段可以复用同一组卡。
`--exchange-dir` 是收到逐步 ACK 后删除的临时大张量目录，建议使用本机盘。
默认顺序执行官方 fixture 轨迹与正式 `VLACoTrainer` 消费阶段，避免两套四卡任务同时驻留导致测速失真。
`--global-batch-size` 默认 256，与官方训练一致；显式减小该值只用于共享 GPU 上的短程诊断，
必须能被四卡整除，并会在报告中标记
它不是官方 global-batch 合同。
Enactive 的计算精度来自该 runtime 的 `runtime.compute_precision`，模型加载和标准 checkpoint dtype 来自
`runtime.parameter_precision`，Adam master/m/v 来自独立的 `runtime.optimizer_precision`（默认 FP32）；FSDP/optimizer 的
master state 属于 resume 状态。Accelerate 文件只负责
四卡 FSDP 拓扑。

CI golden 的最低正式长度是 20 步，必须使用 global batch 256，并至少保留 step 1/10/20：

```bash
enactive openpi train-lockstep \
  --enactive-checkpoint "$SDPA_INIT" \
  --runtime-config scripts/configs/runtime/vla__openpi_pi05_libero.yaml \
  --workspace outputs/analysis/openpi_pi05_lockstep_20 \
  --exchange-dir /tmp/openpi_pi05_lockstep_20 \
  --num-steps 20 \
  --global-batch-size 256 \
  --milestones 1 10 20

.venv/bin/python -m tools.openpi.pi05_ci_golden export \
  --workspace outputs/analysis/openpi_pi05_lockstep_20
.venv/bin/python -m tools.openpi.pi05_ci_golden check
```

`train-lockstep` 校验 checkpoint 的算子。正式 `sdpa` golden 使用 `scaled_dot_product / torch_sdpa` MoT、
`flax_tanh / torch_eager` GELU 与 `activation_product / torch_eager` GLU。独立诊断可通过 `--expected-operators`
指定要核对的完整算子映射。Eager 与 FA2 的前反向及 mask 回退由算子测试覆盖，GPU smoke 验证真实 FA2 kernel。

导出的 golden 只包含官方每步 tensor 的 shape/dtype/完整哈希、固定位置数值采样、两侧 20 步
loss/grad norm/LR 和里程碑参数证据。CPU CI 校验这份证据。GPU CI 可以通过
`tools.openpi.pi05_ci_golden verify-gpu --replay-baseline` 读取保存的完整输入与官方结果，
只训练 Enactive。参见 [GPU 对齐 CI](../docs/development/ci.md)。

完整 30k policy eval 配对运行官方发布 checkpoint 与 Enactive checkpoint，默认各跑相同四套 2000 episode：

```bash
enactive openpi eval-libero-paired \
  --enactive-checkpoint output/pi05-libero-reproduction \
  --official-checkpoint /path/to/official/pi05_libero \
  --openpi-root ../reference/openpi \
  --openpi-python .openpi-official-venv/bin/python \
  --libero-python .libero-eval-venv/bin/python \
  --gpus 0 1 2 3 \
  --output outputs/eval/pi05-libero-reproduction-30k
```

`--gpus` 将四个 suite 分配到显式 GPU 并行评测；不设置时使用 `--gpu` 单卡。每个 worker 仍走同一个
`openpi_libero_suite.py`、官方 LIBERO runner 和统一 policy server，完成后确定性合并为标准 summary。

推理计算精度默认为 BF16 autocast；参数 dtype
直接从 checkpoint 恢复。`--compute-precision` 只作为显式 inference runtime 覆盖，它不受 Model 配置或
`operators.mot_attention` 约束。inference runtime 不选择 client、simulator、benchmark 或 transport；模型输入
由 checkpoint 对应的 `models/<family>/runtime.py` 提供。Enactive 端只启动统一 canonical HTTP
`policy_server`，官方 LIBERO runner 的 OpenPI websocket 由无模型 `enactive.runtime.client.openpi` bridge 转发。

输出包含两侧每套官方 runner log、MP4、各自 `summary.json` 和根目录 paired `comparison.json`。单侧
`eval-libero` 只用于调试，不构成官方对齐证据。Enactive checkpoint 必须自带 manifest 声明的
`policy_tokenizer.model` 和 `normalization.json`，CLI 不接受外部路径覆盖；两侧结果按稳定 episode ID
联接并校验 task 与 runner settings，不按日志列表位置配对。

## Profile

训练路径 profile：

```bash
enactive profile train --init "$INIT_CHECKPOINT" \
  --model layerwise-qwen3-vl-action-video-vit-gen \
  --data seg-ce-h16 \
  --runtime mix-vlnbpe \
  --output output/enactive_profile \
  --profile-max-steps 20
```

预览 profile 命令：

```bash
enactive profile train --init "$INIT_CHECKPOINT" --max-steps 1 --dry-run --print-cmd
```

## Doctor

检查项目环境：

```bash
enactive doctor
```

检查项目环境 + 数据配置：

```bash
enactive doctor --data seg-ce-h16
```

检查项目环境 + checkpoint：

```bash
enactive doctor --checkpoint output/some_run/checkpoint-1000
```

JSON 输出适合脚本消费：

```bash
enactive --json doctor
```

## 离线 Actor-Critic

Stage 1 的 `pi05-rlt` 训练特征。离线 Stage 2 显式选择 `pi05-rlt-actor-critic` 和 Runtime `rlt-offline-actor-critic`。`STAGE1` 指向已训练的冻结特征策略，`ANNOTATIONS` 指向审核过的示范区间。准备用 checkpoint、Data 和标注提取特征，无需 Model。拟合核对 Stage 2 Model 和冻结 checkpoint 是否匹配，只训练新增的 `model.rlt_head`。示例使用录好的 ARX 示范，物理坐标来自 Data 或 checkpoint。[关节坐标](../docs/data/configuration.md#joint-action-coordinates)

```bash
DATA=scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml
CACHE=outputs/rlt/offline-actor-critic/features
RUN=outputs/rlt/offline-actor-critic/fit
enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic
enactive train prepare --runtime rlt-offline-actor-critic --init "$STAGE1" --data "$DATA" --annotations "$ANNOTATIONS" --output "$CACHE"
enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$STAGE1" --features "$CACHE" --output "$RUN"
```

单独检查配方用 `enactive config validate --runtime rlt-offline-actor-critic`。拟合时 Actor 用 BC 预测记录的示范动作，双 Q 用 MSE 回归 MC 回报标签。`$RUN/model` 存放 v2 组件及其完整 Model 声明。要从该 Actor 和 Critic 开始新的 episode 在线训练，在作业副本设置 `model.config: pi05-rlt-actor-critic` 和 `training.component_init_dir`，再运行 `enactive train --config JOB`。`training.actor_init_dir` 专用于通过留出验证的 Actor，两种初始化互斥。提供服务使用另行导出的完整策略。[ARX mock 作业副本与运行命令](../docs/training/rlt.md#episode-component-initialization)

## 在线 RL

### RLT Actor 初始化与更新验证

Cobot 和 MuJoCo 共用基于 journal 的 RLT 路径。以下 Cobot 示例先用观测作业缓存冻结特征，再用旧 Actor 作业模仿参考动作，最后评估组件在完整留出 episode 上的表现。LIBERO 的动作编码见[直控 RLT 配方](../docs/training/rlt.md#stage-2-native-libero-episodes)。

在线 episode 配方用 `model.config` 选择完整 Model，按其 `model.rlt_head` 构建 Actor 和 Critic；Actor 的归一化输出激活、标准差及 Critic 投影均由 Model 声明。`env.<backend>.action_encoding` 显式提供后端的物理转换。旧 `algorithm.action_std`、`algorithm.output_activation`、`algorithm.critic_input_projection` 和 `algorithm.action_encoding` 会报告迁移错误。[ARX、Cobot 与 MuJoCo 的字段分工](../docs/training/rlt.md#episode-action-config)

```bash
enactive train prepare --config /path/to/observe.yaml --data /path/to/data.yaml \
  --output outputs/rlt/features --device cuda
enactive train --config /path/to/actor-imitation.yaml
enactive train evaluate-actor /path/to/actor-init-component \
  --features outputs/rlt/features --output outputs/rlt/holdout.json
enactive train validate-updates /path/to/guarded-rlt.yaml \
  --output outputs/rlt/update-validation --seeds 1234,2345,3456 --rounds 20
```

`validate-updates` uses the production learner and explicit imported replay,
including candidate admission and save/restore; it does not connect to a robot.
`--dry-run` validates the requested plan. Initialization, guard and replay assets
must use matching feature, action and environment contracts.

### Continuous robot capture and human takeover

The existing `online client` accepts `--collect-rollout`, `--rollout-dir`,
`--rollout-capture-service`, `--rollout-capture-timeout` and
`--rollout-sensor-tail-tolerance`. Add `--human-intervention` with
`--action-chunking sync` and a calibrated robot `intervention` mapping to alternate
between policy and master-arm control within one recording. The backend must
advertise capture and interruptible execution. The dashboard labels outcomes;
labeling never triggers an automatic robot reset. `--disable-motion` cannot be
combined with physical rollout collection.

### 在线作业与管理命令

在线 GRPO/PPO/RLT 使用 `enactive train --config JOB` 启动。UE 包装脚本位于 `scripts/entrypoints/train/rl/`。
作业用 `env.backend` 显式选环境：导航 PPO/GRPO 使用 UE 或 Habitat；RLT 的现有接入有 ARX、Cobot、MuJoCo/LIBERO 和原生批量 ManiSkill。按选中的后端核对 checkpoint 动作、所需标定和执行能力，不能从示范来源或模拟器客户端名称推断兼容。[后端对照](../docs/training/rlt.md#rlt-config-ownership)
环境准备、计划与评测等命令直接跟在 `train` 后面，例如 `enactive train setup`、`enactive train plan JOB` 和 `enactive train evaluate JOB`。
示例配置包括 `scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml`、
`scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml`、
`scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml` 和
`scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml`。Habitat farm 默认使用
`127.0.0.1`，换成远端 farm 时覆盖 `ENACTIVE_HABITAT_*_HOST` 即可：

```bash
uv run python -m cli train setup
uv run --group rl python -m cli train doctor
uv run --group rl python -m cli train validate scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
uv run --group rl python -m cli train workers scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
uv run --group rl python -m cli train plan scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
uv run --group rl python -m cli train readiness scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml --service-only
uv run --group rl python -m cli train --config scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml --dry-run
uv run --group rl python -m cli train plan scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml
uv run --group rl python -m cli train plan scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml
uv run --group rl python -m cli train plan-evaluate scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml \
  --ids 1,2,3 --target 3 --gpu 0 --port 9998
```

Habitat 的 `enactive train evaluate JOB` 默认通过 policy server 和 Habitat benchmark client 运行闭环 canary。正式成功率读取输出目录中的 `metrics_summary.json` 和 `result.json`。调试 RLinf 内部 rollout/reward 时可传 `--engine rlinf`。

ManiSkill 的 `native_batched` RLT 同样使用 `train --config JOB` 训练，使用 `train plan-evaluate JOB` 和 `train evaluate JOB` 评测。在 RL YAML 的 `model.config` 选择已有 Model preset、文件或内联模型配置，`model.model_path` 提供权重。模型算子经共享模型配置 hook 解析，完整生效配置进入特征合同供评测重载。使用 `enactive train plan JOB` 检查组合。
独立评测使用原版 evaluation runner，仅启动 env/rollout；需在配置中提供
`runner.ckpt_path: .../actor/model_state_dict/full_weights.pt` 及同一 checkpoint 新保存的
`enactive-schedule-rank-0.pt`。权重摘要、特征/动作合同和实际更新计数必须匹配，
旧 sidecar 缺少绑定元数据时明确拒绝；不会把未预热策略伪装成已接管。原版 P0/P1/P2 评测及两臂输入要求见
[ManiSkill 对照工作流](../docs/development/ci.md#rlt-upstream-workflow)。

真实 Habitat farm 可以直接用 Enactive 自带 supervisor：

```bash
uv run --group rl python -m cli train habitat-farm-supervisor \
  --host 0.0.0.0 --port 5899 --project-root .
```

然后在训练侧执行 `enactive train readiness JOB` 或 `enactive train --config JOB`，CLI 会按 YAML 自动管理 worker service 的启停。

RLinf 固定为只读 `third_party/RLinf` submodule，并通过仓库 `.venv` 的 `rl` dependency
group 安装。ManiSkill RLT 额外使用 `maniskill` group，仍复用同一个 `.venv`：

```bash
uv sync --group maniskill
```

不要通过 `RLINF_PATH`、`Enactive-envs` 或其他 Python 环境替换它。Habitat 和 UE submodule 均跟踪各自远端
`main`，实际检出版本由 Enactive 提交中的 gitlink 固定，普通 submodule update 不会自动升级到最新提交。

UE/Habitat backend、新增 backend 流程、Windows/remote Habitat supervisor、环境变量、Ray 临时目录和验收要求见
[`docs/training/online_rl.md`](../docs/training/online_rl.md)。

## 常见问题

### `enactive: command not found`

说明还没有安装 console script，使用其中一种方式：

```bash
uv pip install -e .
uv run enactive --help
.venv/bin/python -m cli --help
```

### `python: command not found`

本项目环境里可能只有 `.venv/bin/python` 或 `python3`。CLI 内部会优先使用 `.venv/bin/python` 启动子脚本；手动运行时建议使用：

```bash
.venv/bin/python -m cli --help
```

### `ckpt validate` 报缺 checkpoint sidecar

训练输出和评测需要 checkpoint-local 的中立 sidecar。除模型权重和 processor 文件外，
checkpoint 目录应包含：

```text
vla_metadata.json
checkpoint_manifest.json
normalization.json
```

训练启用 action tokenizer 时还必须包含 `action_tokenizer_config.json`；未启用 action
tokenizer 的连续动作 checkpoint 不生成该可选 sidecar。
使用 checkpoint-local `policy_tokenizer.model` 的 Pi0.5 操作策略也不要求额外的 Hugging Face
processor 文件；其他依赖 processor 的模型仍必须在合并产物中携带并校验这些文件。

数据集配置属于实验输入，不写入 checkpoint。需要重建 DataLoader 的命令必须显式传入
`--data-config <yaml>`。

可以用：

```bash
enactive metadata verify output/some_run/checkpoint-1000
```

### `distributed plan` 报默认 accelerate config 不存在

`scripts/entrypoints/train/train_enactive.sh` 会按总 GPU 数和节点数推导默认 accelerate 拓扑文件名；batch 和 grad accumulation 由 runtime 注入。如果文件不存在，可以：

```bash
enactive distributed plan --runtime upload --nodes 2 --gpus-per-node 8
enactive train --init "$INIT_CHECKPOINT" ... --accelerate ds-zero2-g16-multinode
```

或者新增对应的 `scripts/configs/runtime/accelerate/*.yaml`。

## 开发约定

- 新命令在 `cli/commands/__init__.py` 登记名称和顶层帮助，并在 `cli/commands/<name>.py` 配置参数。
- 公共逻辑放在 `cli/core/`，不要在命令模块里重复写路径解析、env 合并、subprocess dry-run。
- 常用实验组合优先加到 `cli/presets/*.yaml`，不要把长文件名散落在脚本里。
- 说明性注释使用中文；函数名、参数名保持 Python 生态惯例。

Spike visualization and archive tools require `--model-config <resolved-model.yaml-or-checkpoint-config.json>`. Data YAML only supplies source and action semantics; Model `visual_memory.history` supplies the history sampler and frame count.

### SpaceSim remote manipulation

The registered `spacesim` backend uses the shared `ManipulationSimulatorClient` and
canonical policy service:

```bash
enactive online client --backend spacesim \
  --env-config scripts/configs/simulators/spacesim__remote.yaml \
  --server-url http://127.0.0.1:9998/act --episodes 1 \
  --action-chunking sync --action-execute-horizon 1 --env-max-steps 100 \
  --output outputs/spacesim
```

Set the named `SPACESIM_USERNAME` / `SPACESIM_PASSWORD` environment variables and edit the
platform `base_url` in the config. No simulator process is launched. Repeated
resets use the current scene without seed randomization, and only the physical
environment can establish success. See the
[SpaceSim profile documentation](../docs/closed_loop/manipulation_environments.md#spacesim-remote-platform)
for JSON/YAML fields, paired snapshots, actual applied-target receipts, cleanup,
and `tools/smoke/replay_spacesim.py` for bounded LeRobot replay without a checkpoint.

`operators.prefix_attention` 选择独立 prefix 内核。joint 训练仍走 `operators.mot_attention`。
`runtime.image_training_augmentation: none` 允许输入已完成预处理和增强的图像。默认 `random`，另有 `fixed_crop`。

action-flow 的 `--set model.flow_matching_loss_reduction=dense_mean` 显式选择直接均值归约，
要求最终有效 loss mask 全为 1；否则模型报错。默认 `masked_mean` 保留现有 masked sum/count。
省略加载覆盖会保留 checkpoint 值，`config inspect` / `ckpt inspect` 摘要显示该字段；
这不是更改 runtime reduction_precision。

Matched Stage1 also supports experimental `--fsdp-tensor-view-setter guarded_direct` (default `checked`) for guarded NO_SHARD parameter-view assignment. See the RLT training guide for restrictions and exact-resume requirements; this option does not select model precision.
