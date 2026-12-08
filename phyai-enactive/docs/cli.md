# CLI 参考

SFT 和 RLT Stage 1 使用 `enactive train [MODEL DATA] --runtime RUNTIME --init CHECKPOINT`。`MODEL DATA` 沿用原有的位置参数。Stage 1 选择带 `model.rlt` 的 Model 和启用表征目标的 Runtime。`--init` 选择完整策略，精确续训使用 `--resume CHECKPOINT`。只有组件权重时，先用 `enactive ckpt export-init MODEL DATA --runtime RUNTIME --vlm-path VLM --output CHECKPOINT` 制作起点。

`enactive train` 按 YAML 内容选择训练方式。普通 SFT Runtime 和声明 `runtime.recipe: offline_actor_critic` 的离线 Runtime 都用 `--runtime` 指定。离线 `prepare` 按 checkpoint 提取特征。拟合用 `--model` 显式指定带 `rlt_head` 的完整 Stage 2 Model，只训练该头。在线作业用 `--config JOB`，以 `algorithm.name` 选择算法。旧 Actor 模仿作业在 YAML 中给出特征缓存和留出 episode。`--config YAML` 也接受 Runtime 文件，追加 `--help` 显示所选配方的参数。省略所有配置时，只有普通 SFT 沿用默认 Model、Data 和 Runtime，启动仍需 `--init` 或 `--resume`。

`--config` 的 YAML 路径与 Model、Runtime 配置路径一样，接受绝对路径或相对于 `--repo` 的路径。`--repo` 默认为项目根目录。例如 `enactive --repo /path/to/Enactive train --config scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml` 从指定仓库读取作业。如果作业内使用 `runtime: ../runtime/<name>.yaml`，该引用以**作业 YAML 所在目录**为基准。

从仓库外使用已安装的 wheel 时，`train validate JOB`、`train plan JOB` 和 `train --config JOB` 均从 `--repo` 读取相对作业路径。计划和启动共用该仓库的 Model preset、RLinf 源码目录和相对输出目录。

模型运行时按四种架构选择：`layerwise`、`conditioned`、`generator`、`understander`。普通 PaliGemma 初始化和官方 π₀-FAST 导入共用 `understander-paligemma-native-und` 与 `autoregressive-action-fast` Runtime。使用官方权重时，可用别名 `pi0-fast` 并显式选择 FAST Prompt。其他系列可查[模型别名表](configuration/index.md#model-preset-aliases)。动作 Token CE 由 `runtime.objectives.action` 控制，模型通过统一 train/eval/online 入口运行。`layerwise` 配置使用 `enactive_layerwise__<understander>_action_*.yaml` 或 `enactive_layerwise__<understander>_video_action_*.yaml`，正式 CLI 入口对应 `layerwise-<understander>-action-*` 或 `layerwise-<understander>-video-action-*`。π₀.₅ 常规训练用 `pi05`，多帧视觉历史用 `pi05-video-vit`，OpenPI 和 RLinf 数值对照分别用 `pi05-openpi` 和 `pi05-rlinf`。两个 layerwise core 使用同一个 `LayerwiseModel`，通过 `generator_core=action_flow|video_action_flow`选择生成器执行组件。使用旧来源名或旧长架构名的 checkpoint，用 `enactive ckpt migrate-model-type <checkpoint>` 显式迁移；该命令同步 `config.json` 和已有 `checkpoint_manifest.json`，保留所有权重。

本页是 `enactive` 命令的任务索引与详细参考。第一次从安装跑到评估请先看[快速开始](quickstart.md)；不清楚 model/data/runtime/accelerate 和在线配置的职责时先看[配置体系](configuration/index.md)。本页不再重复项目配置心智模型和完整 onboarding 流程。

`cli/` 是 Enactive 的统一命令行入口。它不重写训练、评测和数据处理逻辑，而是把现有 `scripts/`、`tools/` 和配置 preset 包装成稳定命令。

CLI 负责：

- 用短名解析 model/data/runtime/accelerate 配置。
- 统一 `--dry-run`、`--print-cmd`、`--json`、`--env`、`--env-file`。
- 自动根据 GPU 数选择 accelerate topology；profile 只影响显存容量估计。
- 串起训练、eval trained data、online policy server、Habitat closed-loop 和模型分析工具。

## 入口方式

推荐激活虚拟环境后使用：

```bash
source .venv/bin/activate
enactive --help
```

如果 shell 没有激活环境：

```bash
uv run enactive --help
```

如果 console script 暂时不可用：

```bash
.venv/bin/python -m cli --help
```

这三种方式目标等价，后续示例统一写成 `enactive ...`。

全局选项可以放在子命令前后，但必须位于 `--` 之前。`enactive tool run <tool> -- --dry-run --json` 会将两个选项原样交给子工具；
CLI 不会把它们解释为自己的 dry-run 或 JSON 开关。

命令预览用 `<redacted>` 显示常见凭据环境变量。实际运行时，子进程通过环境变量接收原值。

以下表及 `--help` 为公开命令索引。旧的顶层 `rl` 和 `train` 下的 `sft`、`rl`、`bc-mc`、`actor-init` 分组仅用于兼容已有脚本。

## 命令分层

先按任务选入口，再看子命令：

| 任务 | 入口 | 心智模型 |
|------|------|----------|
| 训练前检查 | `enactive doctor` / `enactive config` / `enactive gpu` | 环境、preset/YAML、GPU 推荐 |
| 监督训练与 RLT Stage 1 | `enactive train [MODEL DATA] --runtime RUNTIME --init CHECKPOINT` | 普通 SFT Runtime 给出目标与训练参数，Model、Data 分别选择结构与样本；可选 `--accelerate` 指定进程拓扑 |
| 在线强化学习 | `enactive train --config JOB` | `algorithm.name` 选择 PPO、GRPO 或 RLT，`enactive train validate JOB` 和 `enactive train plan JOB` 可先检查作业 |
| 离线 Actor-Critic | `enactive train prepare --runtime RUNTIME`，再 `enactive train --model pi05-rlt-actor-critic --runtime RUNTIME` | 从冻结 checkpoint、Data 和审核区间准备特征缓存，再拟合 Stage 2 Model 声明的 Actor 与 Q 头。[必需参数与示例](#offline-actor-critic) |
| 旧 Actor 离线初始化 | `enactive train --config JOB` | 作业声明 `features`、`output_dir` 和 `validation_episodes`，Actor 模仿冻结策略 |
| open-loop 评测 | `enactive eval data` | 在训练数据/metadata 分布上看 action 预测 |
| 闭环/真机/远端 client | `enactive online` | Habitat canary、policy server、Go2/Habitat/UE client |
| 资产和 sidecar | `enactive data` / `enactive ckpt` / `enactive metadata` | 数据、checkpoint、metadata 维护 |
| 专项流程 | `enactive dagger` / `enactive tokenizer` / `enactive distributed` / `enactive profile` / `enactive openpi` / `enactive psi0` | DAgger、tokenizer、多卡规划、profiling、官方权重转换与 reference parity |
| 高级工具 | `enactive tool` | 人工分析工具 |

### 推理速度 profiling

`enactive profile speed` 在 Slurm GPU 节点上读取真实 checkpoint 和已 collate 的本地 CPU
`.pt` batch，分开执行预热、可选 trace 和正式计时，并写出 wall/CUDA 延迟、峰值显存以及固定噪声下的 `output.pt`。固定形状的 action-flow 推理可显式传`--compile-mode default` 或 `--compile-mode reduce-overhead` 做编译对照；默认不编译。省略 `--inference-runtime` 时直接使用 BF16 和 eager，`--compute-precision` 可覆盖计算精度，
checkpoint 参数精度保持不变。首次调用（含延迟编译）单独记录；稳态延迟不含预处理、
H2D、网络和动作解码。完整参数见 `python tools/profiling/profile_enactive_speed.py --help`。

```bash
enactive profile speed \
  --checkpoint <checkpoint> \
  --batch <collated-batch.pt> \
  --output outputs/profiling/<run> \
  --warmup 5 --iterations 30 --inference-steps 5
```

`enactive dagger collect` 默认从 Habitat `train` split 采集；R2R/RxR 由 `--habitat-config` 选择。省略 `--ids` 且传入 `--target 0` 会采集完整 split；不指定 IDs 且 target 为正数时按 split采集对应数量。

`enactive dagger build-data-config` 和 `enactive dagger train` 的 `--exclude-base-trajectory` 保留 base 轨迹的归一化统计来源，训练批次排除 base 轨迹样本。详见 [DAgger 训练](closed_loop/dagger.md)。

除 `gt_dense` 外，Habitat DAgger collect 会自动启用已执行的 `habitat_replay` teacher：evaluator 在隔离的、无传感器 shadow
Habitat-Sim 中从 student 的精确 pose 重放 greedy follower，并把通过严格 pose/navmesh 校验的轨迹转换成
canonical teacher chunk。它不推进或渲染 student 环境；普通 eval、EVTBench 和 UE 不受影响。`--simulator evtbench --suite stt --dataset-split train` 使用同一采集入口运行 EVTBench dynamic-tracking
DAgger。每个 `/act` 保存 student h16；worker 用主人上一 native tick 的真实位移方向和 controller 计划步长预测下一位置，并在其周围 `2m` 全圆生成 NavMesh 候选。collector 选择单 tick 时空安全且 NavMesh 路径最短的候选构造 teacher h16，不把“位于主人前方”单独视为失败。student 或 teacher 都以 h8 作为空间 lookahead，由 EVTBench client 重定时成一个 native tick；成功恢复的纠正周期才进入训练索引。EVTBench 不接受`--single-step-student`。

单 client 调试 EVTBench 时，camera profile 使用独立的 `--camera-profile` 参数；`--env-profile` 仍只表示
backend 的环境/task provider，不会被解释为相机配置。

UE 的正式采集入口也是 `enactive dagger collect`，但分布式启动继续由 NavBench runner 完成：

```bash
enactive dagger collect output/<train>/checkpoint-XXXX \
  --simulator ue \
  --navbench-config configs/benchmark/runs/enactive_vln_dagger.yaml \
  --navbench-cluster <machine-cluster.yaml> \
  --prompt scripts/configs/prompts/cot_10img.py \
  --output outputs/dagger/<stage>/ue_vln \
  --target 16 \
  --execute-corrections \
  --single-step-student
```

运行模板固定 task、`train` split、GPU 副本和 UE worker；cluster 文件只描述机器连接。checkpoint、
prompt、输出目录和 DAgger 行为来自本命令。UE 指定固定 episode 时使用 `--ids a,b,c` 并省略`--target`；UE 不接受 `--gpus`，因为资源只由 NavBench 配置决定。`enactive benchmark run
--simulator ue` 只用于 evaluation，不能加载 DAgger 模板。

UE evaluation 与 DAgger 共用 `--navbench-cluster` 和 `--dataset-root`。cluster 选择顺序是`--navbench-cluster` > `--env NAVBENCH_CLUSTER_CONFIG=...` > `--env-file` > shell 环境；路径相对 Enactive 项目根或使用绝对路径，解析后通过 `NAVBENCH_CLUSTER_CONFIG` 传给 NavBench run模板的 `${NAVBENCH_CLUSTER_CONFIG}`。数据根默认 `data/datasets/eval/navbench`，可用`--dataset-root` 指向包含 `dataset.json` 的目录；其他 simulator 不接受此参数。

`enactive benchmark run --simulator ue` 支持重复 `--episode-id` 选择固定 episode，不能与`--limit` 同用。恢复已有 run 时，可配合 `--resume-from` 重复指定 `--retry-termination-reason`和 `--retry-scene-ref`。这些参数使用当前固定 NavBench 版本的接口；顶层 `--dry-run` 只打印命令。

oracle 期间 UE 默认缓存 server 已给出的目标并继续本地 executor，完成前不再请求 server，也不会运行模型。只有需要记录 oracle 中间帧时才显式增加 `--query-server-during-oracle`；模型动作仍不会覆盖 oracle executor。

NavBench 成功结束后，CLI 自动把各 server session 合并到`<output>/dagger_samples/all_samples.jsonl`，同一 canonical request 的重试保留最新记录；session 目录和图片原样保留。NavBench 失败或中断时不生成新的正式 replay。UE `hard_failure` 只接受默认`--dataset-format jsonl`；需要 pose-only 数据时只对连续 oracle `gt_dense` 另行运行显式导出。

闭环和部署统一使用 `enactive online`。`eval` 提供离线/open-loop 评测和 DROID websocket bridge；
server、client、托管闭环和 Habitat worker pool 不再注册重复入口。

## Preset

常用短名定义在：

```text
cli/presets/models.yaml
cli/presets/data.yaml
cli/presets/runtime.yaml
cli/presets/accelerate.yaml
```

查看可用配置：

```bash
enactive config list
enactive config list model
enactive config list data
enactive config list runtime
enactive config list accelerate
```

解析短名：

```bash
enactive config resolve model qwen3-vl-video-vit
enactive config resolve data default
enactive config resolve runtime default
```

检查一组训练配置：

```bash
enactive config inspect --model default --data default --runtime default
```

完整策略以 `model_type` 标识架构，独立 Generator 的初始化和预训练沿组件专属入口处理。用 `enactive config resolve model pi05-rlt` 查看 Stage 1 特征 Model，用 `enactive config resolve model pi05-rlt-actor-critic` 查看增加 `model.rlt_head` 的完整 Stage 2 Model。
VLM backend 和视觉记忆摘要由正式组件解析器生成。普通 SFT Runtime 摘要分别展示 YAML 声明的 `compute_precision`、`parameter_precision`、`parameter_precision_overrides`、`optimizer_precision`；未声明的值为空，不推测运行时默认值，也不从旧 `precision` 或 `training.bf16/fp16` 字段推导。`enactive config inspect --runtime rlt-offline-actor-critic` 则展示离线配方的 `recipe`、`runtime` 和 `training`。

静态校验一整组 SFT 配置。Model 和 Runtime 使用正式训练入口的参数定义，校验无需加载模型权重。离线 Actor-Critic 可以校验完整 Stage 2 Model 与离线 Runtime，也可只检查 Runtime。[离线校验示例](#offline-actor-critic)

```bash
enactive config validate --model default --data default --runtime default
enactive config validate --model default --data default --runtime default --strict-paths
```

模型组件发现、解释、组合和脚手架统一从 `enactive model` 进入：

```bash
enactive model components --model-type layerwise
enactive model components --kind vlm_backend --model-type layerwise
enactive model components --scope runtime
enactive model explain layerwise-qwen3-vl-action-video-vit-gen
enactive model compose layerwise-qwen3-vl-action-native-gen --vlm-backend qwen3_vl --visual-memory video-vit
enactive model create my_policy --dry-run
```

真实公开权重和 reference parity 分别从 `model golden-path`、`openpi` 与 `psi0` 命令组进入：

```bash
enactive model golden-path list
enactive openpi --help
enactive psi0 --help
```

官方 π₀-FAST Orbax 导入使用 `enactive openpi convert-fast`，pi0.5 PyTorch 导入仍使用 `convert`：

```bash
enactive openpi convert-fast \
  --openpi-checkpoint /path/to/pi0_fast_base \
  --policy-tokenizer /path/to/paligemma_tokenizer.model \
  --action-dim 32 --action-horizon 32 \
  --output-dir output/policy-init-understander-paligemma-pi0-fast
```

训练时通过 `--init` 指定上一步转换的完整权重。训练示例使用匹配 base H32 的真实 Data，并显式覆盖 Runtime 的 pi0.5 Prompt：

```bash
enactive train --init output/policy-init-understander-paligemma-pi0-fast pi0-fast /path/to/matching_data__h32.yaml \
  --runtime autoregressive-action-fast \
  --set runtime.prompt_path=scripts/configs/prompts/action_token_state_instruction.py \
  --dry-run --print-cmd
```

离线导入依赖组为 `checkpoint-import`。`--normalization-json` 或 `--asset-id` 与`--policy-input-json` 成对提供才发布部署策略；缺少两者时只发布初始化资产。可选 `--processor-path`、`--dtype`、`--max-shard-size`、`--action-token-max-length` 和`--max-token-len` 的合同及 DROID checkpoint/维度覆盖见[官方 FAST 导入](architecture/models/understander.md#official-fast-import)。

ready profile、下载/转换、固定输出验证，以及 OpenPI 的训练与 paired LIBERO 边界统一见[公开模型](golden_path.md)。
OpenPI LIBERO H10 唯一的 20 步训练 golden 使用 `pi05-openpi`，即原生视觉、Flax tanh-GELU 和 Torch SDPA 的`enactive_layerwise__paligemma_action_native_und_state.yaml`。[官方结果回放](development/ci.md)在装有 CUDA 12 工具链的 Linux x86_64 节点上复测官方 OpenPI JAX 时，用 `uv sync --group openpi-jax-gpu`安装参考实现所需的 Python 依赖。在已分配的 GPU 上运行 `JAX_PLATFORMS=cuda .venv/bin/python -c 'import jax; print(jax.devices())'`确认 CUDA 设备，然后用同一解释器启动官方源码。
console script、wheel 或 tiny model 无法运行时见[安装自检](model_composition.md)。本页只保留命令入口，不复制公开模型和安装诊断的完整步骤。

`enactive config inspect` 与 `enactive ckpt inspect` 在 `operators` 中显示每个算子的数值约定与后端。训练可覆盖一个完整条目，例如 `--set 'model.operators.gelu={numerics: erf, backend: torch_gelu}'`。省略条目时沿用 checkpoint，运行时的权重 dtype 与 autocast 独立选择。详见[算子配置](configuration/index.md#operator-field-naming)。

`enactive train` 可用 `--set model.training_attention_execution=joint` 选择 action-flow 的联合训练 attention。
Model 省略该字段时沿用初始化 checkpoint 的值，缺记录时使用 `split`。缓存推理使用 `split`。支持条件见[模型配置](architecture/models/layerwise_action_flow.md)。`joint` 根据 rotary adapter 声明的旋转规则和 Q/K 布局能力，自动在兼容时拼接后旋转；两流投影、参数和模块边界保持独立，不改变所选 RoPE 算术或精度。支持 `reference`；`compiled` 仅在实际 Q/K 为 BF16 且关闭梯度 checkpoint 时合并，包含 FP32 权重配 BF16 autocast。
FP32 的 compiled、`compiled_static`、不兼容布局和其他未支持组合保持所选算子的逐流旋转。旧配置或 checkpoint 的 `joint_rotary` 值兼容读取为 `joint`，重新保存只写 `joint`，无需第三种执行选项。

`--set model.rlt.sdpa_backend=math` 仅为 RLT 表征注意力选择 math SDPA；默认 `auto` 保留
PyTorch 调度。该值随 `model.rlt` 保存，省略覆盖时沿用 checkpoint，并不改变各精度轴。

旧 checkpoint 可通过显式迁移发布到新目录：

```bash
python -m tools.checkpoint.migrate_artifact_schema SOURCE OUTPUT --model-family layerwise --split-operator-selection
```

`--set model.vision_qkv_layout=packed` 显式选择 action-flow PaliGemma/SigLIP 的联合 Q/K/V线性投影；默认 `separate`。训练参数省略时保留 checkpoint 的选择，旧 checkpoint 缺字段时使用`separate`；模型与 checkpoint 摘要显示该字段。它不改变参数/计算/优化器/归约/导出精度、
RMSNorm 或训练 attention 执行选择。packed 的 FSDP owner 必须包含完整 vision attention，不能单独包装 Q/K/V 投影；matched Stage-1 入口自动遵守此规则。

视觉 attention 在 `operators.vision_attention` 选择。融合 `torch_mha` 需要 packed QKV 和 Python 标量缩放。内核支持条件和已记录的回退见[算子配置](configuration/index.md#operator-value-naming)。

专用 matched Stage-1 工具可显式开启 `--paired-rng`，默认关闭：初始化凭据种子用于模型构造，`actor.seed + rank` 用于首次新训练，恢复时保留检查点 RNG。单独设置`--actor-seed` 不保证进程随机性配对；协议与 world size 参与精确恢复校验。详见 [上游 CI 协议](development/ci.md#rlt-upstream-workflow)。原版对照使用 `tools.ci.rlt_upstream_control stage1 --paired-rng --initialization-seed 0 --actor-seed 2026`，两个种子必须显式提供。该模式可用 `--resume-dir` 恢复带匹配 RNG 合同的原生检查点；默认仍直接运行原版入口，隔离子进程不导入 Enactive。

专用 matched Stage-1 工具的 `--policy-contract-source` 只为导出的 `policy/` 选择带哈希的推理元数据，不改训练状态；`--actor-placement` 显式选择原版 scheduler 设备。`--fsdp-wrap-strategy grouped_preserve_clip` 显式合并安全的 FSDP 执行单元，并保留原逻辑梯度分组的裁剪算术；默认仍为 `precision_leaf`。该选项仅支持 FSDP1 `NO_SHARD`、`use_orig_params=false` 和原存储/归约精度；训练恢复要求相同包装合同，详见[RLT 训练](training/rlt.md#stage-1-feature-checkpoint)。`--fsdp-wrap-strategy decoder_grouped_preserve_clip` 进一步利用现有 PaliGemma解码层调用边界合并同精度投影，保留 FP32 归一化和末层无梯度参数的独立包装。它要求受支持的 joint attention、split-per-norm AdaRMS 和 `operators.glu.backend: torch_compile`（GELU 三值均可）；旧策略不变，不允许跨策略直接恢复优化器状态。`--fsdp-wrap-strategy decoder_grouped_include_unused` 将末层 prefix 的未使用输出投影和
MLP 也纳入活跃投影 flat，使 FSDP 提供零梯度切片，原 Adam 随 flat 更新计数并执行
weight decay。它复用 decoder 策略的算子与裁剪合同，保留 norm 和 unused state 投影边界；与独立 `None` 梯度的旧策略有不同优化器语义，不能跨策略直接恢复训练。零梯度也可能改变默认 norm 向量的归约舍入；严格参考对齐须同时验证捕获的`--clip-layout-contract` 和 `--reduction-layout-contract`。`--fsdp-wrap-strategy flow_grouped_preserve_clip` 在 decoder 策略上，将同为 FP32 的时间条件及 AdaRMS 投影交给已有 flow 父模块包装，保留两流结构、归一化精度和未使用
state 投影的独立边界。原逻辑梯度组及注册顺序写入新合同；旧策略不变，不能跨策略直接恢复优化器状态。搭配 `--fsdp-reduction-strategy logical_groups` 保留原通信分组。`--fsdp-reduction-strategy logical_groups` 配合上述 grouped 策略，按原逻辑 flat 分组通信，保留原 dtype 和平均算术；默认 `flat` 保持原有通信方式。只减少包装可能改变
collective 长度并产生归约舍入差异；此选项保留 Enactive 原逻辑边界，不保证与其他实现的分组相同。归约策略写入包装合同，不允许跨归约策略直接恢复训练；不改模型精度或推理导出。两侧专用 Stage1 入口可显式加 `--deterministic-compute`，并在进程启动前设置`CUBLAS_WORKSPACE_CONFIG=:4096:8`（也支持 `:16:8`）。该选项启用 PyTorch 确定性核，原版入口须同时开启 `--paired-rng`；省略时保留已有核选择。实际 worker 会核验该设置，执行合同及 workspace 参与精确恢复校验；它不改变模型参数或计算 dtype。专用 matched Stage-1 工具的 `--clip-layout-contract PATH` 显式加载从参考执行捕获的 flat 梯度布局，按该布局调用原 dtype 的 PyTorch 梯度裁剪。它仅支持 grouped `NO_SHARD`；默认仍保留
Enactive 原逻辑组。布局摘要参与精确恢复校验，不改变模型算子、精度、通信组或推理导出。其中未使用参数的 `None` 梯度保持不变；布局匹配不等于未使用参数的 Adam 计数也相同。专用工具还可显式使用 `--reduction-layout-contract PATH` 控制归约打包，与`logical_groups` 互斥。它在同步反向结束后按参考布局逐组归约，再进入原优化器，保留模型包装、dtype 和 `None` 语义；要求无分片、无 offload／FSDP 精度转换及禁用
GradScaler。布局摘要和 world size 参与恢复校验；默认不安装，不能据此宣称整网对齐。布局 v3 还可在 mean 组指定 `reduction_tree`（如 `[0, [1, [2, 3]]]`）；叶子为进程组内 rank 且每个恰好一次。原 predivide 后 all_gather 真实操作数、逐节点原 dtype相加再原 postdivide；未指定仍用默认 collective，local 组禁止指定树。树和实际全局 rank映射显式写入运行／精确恢复合同；该数值控制不自动证明后续原版归约顺序或完整训练对齐。`--checkpoint-format local_shard` 显式选择原运行时的逐 rank 训练状态保存，默认 `dcp` 不变；
local-shard 恢复要求相同 world size 和包装合同，不改变完整权重及推理 `policy/` 导出。同一专用工具的 `--autotune-contract PATH --autotune-contract-sha256 SHA
--autotune-cache-root ABS_PATH` 必须成组提供。纯数据合同记录参考运行逐 rank 的真实
kernel 启动选择；仅在 Enactive 模型构造前写入全新私有编译缓存，并校验软件、设备、
world size 及合同摘要。每个 `rank-N` 目录必须不存在，缓存根目录可为节点本地路径；恢复须使用新缓存目录和相同合同。合同摘要参与原训练状态恢复校验，不改变原版运行、默认编译策略或推理元数据。实际命中和完整更新对齐仍由数值验收检查。

两种 layerwise core、conditioned 与 understander 共享 `enactive/modeling/components/vlm/` registry，支持`qwen3_vl/qwen3_5/paligemma/paligemma2/gemma3`；`auto` 从实际来源配置推断。原生 Cosmos snapshot通过显式导入边界接入。模型名称、配置文件和完整外部模型的关系见[外部模型对应表](architecture/models/index.md#external-model-correspondence)。

`video_vit` 的共享参数时空 attention 使用现有 Model override，不另设 PI-MEM 模型或训练命令：

```bash
enactive train --init "$INIT_CHECKPOINT" pi05-video-vit \
  scripts/configs/data/joint_position__red_cube_on_green__h50.yaml \
  --runtime pi05-joint-position \
  --set model.visual_memory.temporal_attn_mode=same_patch \
  --set model.visual_memory.temporal_weight_sharing=shared \
  --set model.visual_memory.temporal_placement=before_spatial \
  --set model.visual_memory.pose_dim=0 \
  --set 'model.visual_memory.history={num_frames: 6, interval_seconds: 1.0, sampling: {mode: timestamp}, views: all}' \
  --dry-run --print-cmd
```

attention 范围、参数共享、执行顺序和 pose projection 分别选择；history 独立固化到 checkpoint `visual_memory.history`，部署默认恢复。`history.num_frames` 是时间点数，`history.views` 选择历史相机；当前相机数量不能覆盖它们。单次在线实验用 `ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE` JSON，RL 用`model.visual_memory_history_override` mapping。二者局部覆盖 history，`sampling` 整块替换，并记录有效值与来源；旧 sampling/scheduler 环境变量和 RL 对应旧字段已退休。layerwise metadata 只使用 `visual_memory`。已有 preset 默认值和未配置 history 的行为保持不变。字段范围、视角选择及在线采样限制见[视觉记忆](architecture/visual_memory.md)。

## GPU 显存档位（GPU Profile） {#gpu-profile}

`enactive gpu` 根据模型显存估计、GPU 数量和 profile 给出单卡容量估计与 accelerate topology 建议；实际 global batch 和 GA 仍由 runtime 决定。少数高频模型 preset 可通过 `accelerate_prefer_backend` 影响 CLI 推荐的 topology family；它只是
preset metadata，不进入训练 YAML 或 checkpoint。

```bash
enactive gpu --model default --profile safe
enactive gpu --model default --profile balanced
enactive gpu --model default --profile aggressive
```

| profile | 用途 |
|---------|------|
| `safe` | 新模型、新数据、新机器第一次试跑，优先避免 OOM |
| `balanced` | 默认建议，兼顾吞吐和稳定性 |
| `aggressive` | 已确认显存安全后探吞吐上限 |

`enactive train` 根据 GPU 数和应用 `--set` 后的 Runtime 自动选择 accelerate topology。显式 `--accelerate` 优先。
CLI 预演和训练脚本都校验拓扑中的节点数和进程数是否与启动布局一致。profile 只影响显存容量估计。
`--dry-run --json` 将拓扑提示写入标准错误，标准输出保留给 JSON 计划。
Preset YAML 和 `--set` 都会报告重复键或递归引用的位置。
`enactive distributed plan` 同样检查默认拓扑的节点数和总进程数。缺少默认拓扑时，可用 `--allow-missing` 查看 batch 规划。

## Doctor

`enactive doctor` 用来做训练前体检：

```bash
enactive doctor
enactive doctor --train-default --gpu-profile safe
```

建议每次新机器、新环境、新默认配置变更后先跑一次。它会检查：

- 项目根目录和关键目录是否存在；
- Python / CUDA / GPU 可见性；
- 默认 model/data/runtime preset 是否能解析；
- 默认训练组合会选择哪个 accelerate profile。

## 训练与评估命令

### 数据与归一化检查

环境、默认配置和 GPU profile 由前面的 `doctor / config / gpu` 命令检查。本节只列训练数据与归一化的专项诊断。

在训练前查看原始 episode 的全部相机、三维/二维位置轨迹和高维关节/动作信号：

```bash
enactive data studio <data-preset-or-yaml-or-lerobot-directory>
enactive data studio datasets/vla_lerobot
```

不传数据源会打开导航、双臂操作和灵巧手全身控制演示；多个来源或包含多个 LeRobot 子目录的集合可在同一页面切换。页面支持 crop、子任务片段、结果标签、逐帧备注、相机框选、撤销/重做和 LeRobot v3 物化。默认标注工作区是 `outputs/data/studio_annotations`，默认物化根目录是 `outputs/data/curated`；可用 `--workspace`、`--materialize-root` 覆盖。`--read-only` 仍读取指定工作区中的已有标注，但关闭写入和物化。参数、完整截图和视频教程见[轨迹数据工作台](data/studio.md)。

如果要判断当前训练数据的 16 步未来轨迹是否太直、转向是否不足、左右转是否失衡，先跑离线窗口分布审计：

```bash
enactive data window16-distribution default \
  --output-dir outputs/data/analysis/training_window16_distribution/default_h16_sample2048 \
  --samples-per-dataset 2048 \
  --workers 8
```

输出目录里优先看 `summary.md`、`08_turn_richness_bars.png`、`09_turn_sign_balance.png`、`04_cumulative_16point_quantiles.png`、`05_endpoint_xy_scatter.png` 和`12_dataset_metric_heatmap.png`。该命令封装 `tools/data/analyze_training_window16_distribution.py`，看的是 NormalizeTransform 之前的物理 action 标签，不解码视频。

需要全量生成 post-transform enactive normalization stats 时，使用独立的
contract-addressed cache，并同时输出逐数据源 count 和逐 horizon yaw 审计：

```bash
export ENACTIVE_NORM_STATS_CACHE_DIR=outputs/data/cache/enactive_norm_stats/<case-name>
enactive data warmup-trajectory-stats <data-config.yaml> \
  --cache-dir "$ENACTIVE_NORM_STATS_CACHE_DIR" \
  --audit-dir outputs/data/analysis/enactive_norm_stats/<case-name> \
  --workers 32 \
  --max-steps 0 \
  --expected-datasets <enactive-source-count>
```

缓存契约包含 trajectory representation、horizon、dataset type、key horizon、canonical目标距离、`decel_zone_m`、pipeline version 和数据源指纹。契约不匹配会生成新 artifact；该命令不会覆盖共享数据目录中的历史 `meta/enactive_norm_stats*.json`。训练和 watchdog 会读取并转发`ENACTIVE_NORM_STATS_CACHE_DIR`。逐 source 校验完成后，训练只加载 contract-addressed 的 compact
merged runtime stats；多节点仅 global rank 0 扫描 source 并合并，随后通过 Gloo 广播 compact payload。每个节点的 local rank 0 将 payload 原子写入本节点的`output_dir/enactive_norm_stats_runtime/`，不依赖共享 output filesystem，也不需要跨节点复制 source cache。

### Checkpoint 合同检查与修复

检查 checkpoint 的模型资产和 runtime sidecar：

```bash
enactive ckpt inspect <checkpoint>
enactive ckpt validate <checkpoint>
```

`inspect` 可读取仅包含 `config.json` 的目录。路径不存在、缺少 `config.json` 或配置无法解析时，命令返回非零退出码。使用 `--json` 时，错误以标准 JSON 对象输出，其中 `ok` 为 `false`，`error` 提供原因。`action_dim` 也可从 `dit_config.generator_cfg.action_dim` 读取，已有顶层和 `dit_config.action_dim` 字段仍优先。

`inspect` 会显示 effective `flow_matching_padding_mode`；action-flow checkpoint 缺字段时明确显示`padded_denoise`，OpenDM 导入产物应显示 `valid_only`。

旧 checkpoint 若 `config.json` 仍有已退休的 `model_mode` 字段，或 `model_type` 使用[可迁移的旧身份](architecture/models/index.md)，先预览再迁移：

```bash
enactive ckpt migrate-model-type <checkpoint> --dry-run
enactive ckpt migrate-model-type <checkpoint>
```

迁移更新 checkpoint 根部的 `config.json` 与已有 `checkpoint_manifest.json`。旧 `pi` 和 `cosmos3` 转换为 `layerwise` 并补充 `generator_core`，旧 `dreamzero` 转换为 `generator`。旧长名 `layer_conditioned/conditioned_action/generator_owned` 分别改为 `layerwise/conditioned/generator`。`layer_conditioned` 必须已有显式的 `generator_core`。权重和其他 sidecar 不变。JSON 结果包含 `generator_core` 和 `updated_files`。处理一个训练目录下的多个 checkpoint 时可使用 `--recursive`，命令会先检查全部冲突再写入。其他已退役身份需要重新导出 checkpoint。

navigation 训练 checkpoint 必须显式保存`runtime.canonical_history_target_path_length_m`：正数表示训练时的 canonical 弧长，`null`表示未启用。缺字段不再等价于关闭，因为那会让在线推理退回另一套 history 选择方式。

旧 checkpoint 若确认训练实际使用了 1.5m，可只回填这个 manifest 字段：

```bash
enactive ckpt repair-canonical-history <checkpoint> \
  --target-path-length-m 1.5 --sampling-rule arc_length_v1
enactive ckpt validate <checkpoint>
```

修复命令不读取当前 data YAML 猜值，不修改权重，也不覆盖已有的冲突合同。只有训练阶段、`online_policy_contract: navigation` 的 manifest 可补全已确认的距离和采样规则；输入值必须由原训练配置和日志确认，已有字段必须与请求完全一致。

### 训练

将 `INIT_CHECKPOINT` 设为完整的 Enactive 策略 checkpoint。`--init` 从这些权重开始新训练，`--resume` 恢复已有训练步数和优化器。提交 Slurm 作业前先运行同一条命令的 `--dry-run`。

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
```

确认输出命令里的 `MODEL_CONFIG_FILE`、`DATASET_CONFIG_FILE`、`TRAIN_RUNTIME_CONFIG_FILE`、`ACCELERATE_CONFIG` 都对后，再启动真实训练：

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --print-cmd
```

`--output` 指定本次训练的完整输出目录；单机省略时使用`<repo>/output/<model>_<runtime>_<timestamp>`。多机必须在各节点显式传入该参数，拓扑、节点参数和输出路径的约定见 [训练运行时](training/runtime.md)。

复现历史 H50 action-only 的 `D=5` trained-prefix 运行时，从 `pi05-openpi` 的 Flax GELU + SDPA 配方开始。
MoT 算子与训练执行方式需要分别覆盖为 eager 和 `split`。先选择数据、Runtime 和拓扑。

```bash
RUNTIME_CONFIG=scripts/configs/runtime/vla__pi05_joint_position.yaml
DATA_CONFIG=scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml
ACCELERATE=${ACCELERATE:?set ACCELERATE to a matching topology preset}
OUTPUT=${OUTPUT:?set OUTPUT to a new run directory}
```

若要从 PaliGemma 组件导出记录 eager 和 `split` 的 H50 初始化权重，将 `VLM_PATH` 指向组件目录，`INIT_CHECKPOINT` 设为新的导出目录。`ckpt export-init` 与 `train` 使用相同的 `--set` 语法。

```bash
enactive ckpt export-init pi05-openpi "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" --vlm-path "$VLM_PATH" \
  --set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' \
  --set model.training_attention_execution=split \
  --output "$INIT_CHECKPOINT"
```

已有兼容的 H50 权重时可直接设置 `INIT_CHECKPOINT`。训练时在同一基础配方上再次显式选择 eager 和 `split`。

```bash
enactive train --init "$INIT_CHECKPOINT" pi05-openpi "$DATA_CONFIG" \
  --runtime "$RUNTIME_CONFIG" \
  --accelerate "$ACCELERATE" \
  --output "$OUTPUT" \
  --set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}' \
  --set model.training_attention_execution=split \
  --set runtime.rtc_training_max_delay_steps=5
```

同步训练对照保留两个 Model 覆盖，只去掉最后的 RTC 覆盖。`config inspect` 和 `config validate` 读取所选的原始
preset 或 YAML。这里的 `--set` 只传给 `ckpt export-init` 和 `train`，用 `train --dry-run` 核对覆盖后的组合。

该 runtime 显式使用 `context_mix: {none: 1.0}`，canonical global batch 是 48；G2/G3/G4/G8/G16自动使用单卡 batch 24/16/12/6/3。四轮或 FP32 参数实验使用`--set training.num_train_epochs=4`、`--set runtime.parameter_precision=fp32`；需要明确 Adam master 精度时使用`--set runtime.optimizer_precision=fp32`（默认即为 FP32）。最终解析配置保存在`OUTPUT_DIR/resolved_configs/{model,data,runtime,accelerate}.yaml`，不会依赖 CLI 临时目录。四份配置的字段归属、joint action 语义和完整 dry-run 流程见 [π₀.₅ 微调](training/pi05_finetuning.md)。

layerwise action-flow semantic subtask + FAST label-conditioning 使用 runtime preset
`pi05-joint-position-cot-fut-gen`；需要既有扩展 diagnostics 配方时使用`pi05-joint-position-cot-fut-gen-diagnostics`。两者固定 `cot_fut_gen: 1.0`，推理默认也是该 mode。
action-only diagnostics 使用 `pi05-joint-position-diagnostics`。

H50 `cot_fut_gen` trained RTC 继续使用 `pi05-joint-position-cot-fut-gen-diagnostics`，在训练命令增加`--set runtime.rtc_training_max_delay_steps=10`。当前五数据集配方组合`scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml`、常规训练 Model `pi05` 和`fsdp-limit-all-gathers-g8` Accelerate preset；两节点各 8 卡使用`fsdp-limit-all-gathers-g16`。这个字段只训练 `trained-prefix` RTC 能力；`training-free` RTC 是推理期`--rtc-strategy training-free`，不写进 Model/Data/Inference 配置。

旧 checkpoint 的 `pi0_use_training_rtc`、`rtc_train_max_delay`、`rtc_train_delay_sampling` 只由显式 artifact
migration 改写；模型加载和 `ckpt inspect` 不做隐式回退。

π₀.₅ trained-prefix 推理也必须在 Eval/Client 显式打开：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/pi05_trained_rtc
```

在线部署时把同样的两个 RTC 参数放在 `enactive online client`，不要放在 Server 或 Inference YAML；从训练到部署的完整 π₀.₅ 示例见 [π₀.₅ 微调](training/pi05_finetuning.md#pi05-rtc-workflow)。没有训练 RTC 的
checkpoint 可单独使用 `--rtc-strategy training-free --rtc-max-prefix-steps 5`。

Psi0 官方权重接入复用 `model_type=conditioned`。离线 converter 将权重映射为来源中立的三轴 conditioned assembly：`joint_attention_dit + understander_hidden_states + identity`。下载、逐 tensor 转换和隔离训练对照属于 `psi0` 工具边界，正式训练仍走上面的 `enactive train`：

```bash
enactive psi0 download --output-dir outputs/weights/psi0
enactive psi0 convert \
  --vlm-checkpoint outputs/weights/psi0/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
  --action-checkpoint outputs/weights/psi0/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k/action_header.safetensors \
  --output-dir output/policy-init-conditioned-joint-attention-dit
enactive psi0 convert \
  --vlm-checkpoint outputs/weights/psi0/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
  --run-dir <official-task-run> --checkpoint-step 40000 \
  --output-dir output/policy-conditioned-joint-attention-task
enactive psi0 train-lockstep \
  --action-checkpoint outputs/weights/psi0/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k/action_header.safetensors \
  --enactive-checkpoint output/policy-init-conditioned-joint-attention-dit \
  --reference-root ../reference/Psi0

enactive train --init "$INIT_CHECKPOINT" conditioned-qwen3-vl-joint-attention-dit <compatible-h16-data-preset-or-yaml> \
  --runtime joint-attention-dit-posttrain --accelerate ddp-g2 \
  --output output/conditioned-joint-attention-dit-posttrain
```

完整 task run 的 RTC 训练对照可让 `--action-checkpoint` 直接读取 combined `model.safetensors`，再传`--rtc-max-delay 8` 表示官方 `torch.randint` 的 exclusive 上界；fixture 生成 0 到 7 的固定 prefix length，两侧按同一逐 token timestep 和后缀 loss mask 更新。

转换报告默认落在 checkpoint 旁边并逐 tensor 校验 key、shape、dtype 和值；lockstep 比较每步
loss/grad norm/probe 与里程碑全参数快照。完整数值合同和官方 reference 环境准备见[conditioned](architecture/models/conditioned.md#psi0-import-lockstep)。`--action-checkpoint` 导入基础 action header；`--run-dir` 与它互斥，用于导入完整 task policy 以及 checkpoint-local图像/state/action 合同。在线服务只应使用后者或其他已经包含等价 task normalization 的完整 checkpoint。

使用 `--watchdog` 时，首次启动可没有 checkpoint；首个完整 checkpoint 前只允许自动从零重试 1 次，第二次仍失败就熔断。一旦出现完整 checkpoint，后续只能恢复最新的完整 checkpoint；通用保护仍限制 6 小时窗口内最多自动重启 3 次。
watchdog 会把 CLI `--env-file` / `--env` 提供的 W&B 凭据、cache 目录和分布式环境变量转发到它管理的
tmux 训练 window。`--print-cmd` 遮蔽 `WANDB_API_KEY` 的值，训练启动时从一次性私有文件读取并删除该文件。

常用覆盖：

```bash
enactive train --init "$INIT_CHECKPOINT" \
  --model layerwise-qwen3-vl-action-video-vit-gen \
  --data upload-all-h16 \
  --runtime mix-vlnbpe \
  --gpu-profile balanced \
  --env WANDB_MODE=offline \
  --print-cmd
```

### 离线评估

open-loop 是第一道门槛，用来确认 action 预测是否可学：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --batch \
  --gpus 8 \
  --samples 200 \
  --batch-size 4 \
  --workers 8 \
  --context-mix none=1.0 \
  --output outputs/eval/<eval_name>_trained_data
```

如果要公平对比两个 checkpoint，应使用同一批 sample ids：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --sample-indices 6798 9459 14907 \
  --context-mix none=1.0 \
  --output outputs/eval/<eval_name>_fixed_ids
```

`--output` 表示最终输出目录，未指定时评估入口会生成稳定的默认目录名；指定目录不会再自动追加时间戳或模式后缀。单进程、batch 和 joint-position evaluator 使用同一语义。

关节 checkpoint 的 RTC open-loop 使用连续同 episode 样本，并复用上一预测的未执行后缀，不读取 GT 前缀：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy trained-prefix \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/<eval_name>_rtc

enactive eval data output/<train_name>/checkpoint-XXXX \
  --action-chunking rtc \
  --rtc-strategy training-free \
  --rtc-max-prefix-steps 5 \
  --action-execute-horizon 25 \
  --samples 50 \
  --output outputs/eval/<eval_name>_rtc_tf
```

不显式给 sample ids 时，RTC evaluator 按执行窗口跨帧取样；跨 episode 或 frame 不连续时清空前缀。`--action-chunking auto` 是默认值：它和 `--rtc-strategy auto` 从 `rtc_strategies` 能力集合中优先选`trained-prefix`，不可用时选 `training-free`，仍不可用则回退 `sync`。固定可比实验应显式分别传 `sync` 与`rtc`，并写清 `--rtc-strategy`；trained-prefix RTC 与 online Client 共用`d_max=min(D,s-1,H-s)`，再按 measured latency 裁剪；training-free默认最多使用 5 个 prefix step，显式 RTC 要求 `d>0`。

layerwise action-flow / flow-matching generator 评测时要把采样口径写清楚。默认从 Gaussian noise初始化，和训练的 `x_t = t * noise + (1 - t) * action` 一致。先读取 checkpoint-local
`dit_config.generator_cfg.flow_matching_padding_mode`：`padded_denoise` 对完整 padded action width 去噪，`valid_only` 则在每个 generator step 前 mask 无效维；评测、画图和闭环执行都只消费有效动作维。如果固定样本出现单侧弯曲、`yaw_large` 高或 endpoint-y 明显偏一边，可以补跑诊断 ablation：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --samples 100 \
  --context-mix none=1.0 \
  --inference-steps 4 \
  --pi-init-mode zero \
  --output outputs/eval/<eval_name>_zero_init

enactive eval data output/<train_name>/checkpoint-XXXX \
  --samples 100 \
  --context-mix none=1.0 \
  --inference-steps 4 \
  --pi-init-mode gaussian \
  --pi-num-samples 8 \
  --output outputs/eval/<eval_name>_gaussian_avg8
```

如果 zero-init 或多样本 Gaussian 明显变好，优先怀疑 FM 推理采样/低步数 ODE稳定性，而不是直接判定数据坐标或画图合同坏了。`zero` 是诊断口径，不应静默替换默认 canary。

### 闭环评估

open-loop 过关后再跑 closed-loop。推荐统一走 `enactive online ...`；旧的底层脚本仍可供自动化直接调用，但 CLI 不再提供 `launch`、`deploy` 或 `eval` 下的闭环别名。
Habitat canary 直接用托管 launcher，它会启动 policy server 和本机 Habitat client：

```bash
enactive online habitat output/<train_name>/checkpoint-XXXX \
  --prompt scripts/configs/prompts/cot_10img.py \
  --gpus 0 1 \
  --workers-per-gpu 8 \
  --base-port 12000 \
  --target 38 \
  --ids 70,76,89 \
  --out outputs/eval/<eval_name>_habitat
```

通用后端写法：

```bash
enactive online closed-loop output/<train_name>/checkpoint-XXXX \
  --simulator ue \
  --prompt scripts/configs/prompts/cot_10img.py \
  --port 9998 \
  --gpu 0 \
  --out outputs/eval/<eval_name>_ue
```

普通 `online habitat` 从持久化 scheduler 向 worker 分配 episode lease。续跑时将同一个动态 Run 目录用于`--out` 和 `--resume-from`，恢复当前已提交结果与尝试次数；可以按本次 GPU/并发数重建 worker。跨节点独立 Run 通过 `python -m scripts.entrypoints.eval.merge_habitat_split --catalog <full-catalog>
--source <node-a> --source <node-b> --output <merged>` 严格合并，要求完整 catalog 和已提交 lease，不能只按
episode 数量或散落的 `result.json` 判断完成。详见 [Habitat 跨节点合并](training/habitat_eval.md#merge-full-split)。通用 `online closed-loop` 仍用于非 Habitat 后端。

普通 Habitat/EVTBench 新 Run 使用 checkpoint 文件内容 SHA-256 记录推理身份；恢复旧 size/mtime Run仍严格使用原身份，不对历史结果补写内容证明。详见 [推理合同与跨节点合并](training/habitat_eval.md#merge-full-split)。

普通 Habitat/EVTBench 评测使用持久化 episode lease 和固定 worker pool。执行故障最多消耗 4 次已启动的尝试，只有确认 native 进程组退出且 policy session 收到匹配的结束确认后才会释放任务。CPU OOM 或无法归因的强制退出会停止新增或补建 worker，健康 worker 继续处理已有队列和到期重试；没有健康 worker 时保留已完成结果并以`incomplete` 结束。CUDA OOM 只作为当前尝试的有界故障处理，不自动改变 batch、精度或模型配置。显式恢复会重新建立 worker pool，同时保留完成结果和 episode 尝试记录。

EVTBench 批量评测使用自己的托管 pool；每个 shard 同样拥有独立的 policy server、client 和
TrackVLA Habitat worker：

```bash
enactive online evtbench output/<train_name>/checkpoint-XXXX \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --suite stt \
  --camera-profile scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml \
  --gpus 2 3 \
  --workers-per-gpu 2 \
  --base-port 19000 \
  --target 10 \
  --out outputs/evtbench_eval/<checkpoint-name>/stt
```

Enactive 的 EVTBench worker 在每个 native step 都直接读取 `front/left/right/rear` 四路 RGB，并通过
canonical `rgb_views` 交给当前多视角 prompt；不是把同一张前视图复制四次。`--camera-profile` 是严格解析的 simulator-side YAML。上例 profile 将四路相机统一设为离导航地面 `1.5 m`、水平 FOV `120°`，同时让 policy state 使用相同高度。profile 的解析路径和值会写入 `run_manifest.json`。

不传 `--camera-profile` 时保留 EVTBench benchmark 自身的相机安装与 `90°` HFOV。使用 camera-aligned
profile 得到的是修改相机合同后的 STT ablation，不应与官方默认相机指标混为一组。

`--target` 是整个 suite 的总 episode 数；`0` 表示完整 val split。STT、DT、AT 各有 1405 条。
pool 先按原始数据集位置 `dataset_index` 选取全局集合，再无重叠地分到 shard。官方 `episode_id` 可以重复。
根目录 `result.json` 按 `dataset_index` 去重归并。`summary.json` 只用选定集合中属于当前 suite 且具有完整评分字段的条目计算
官方 success rate、following rate 和 collision rate。集合外条目保留在 `result.json`，其索引列在 `unexpected_dataset_indices`。
`--resume-from` 也按同一身份只重跑缺失条目。`workers-per-gpu=2` 会在同一 GPU 加载两份完整模型和两个 Habitat 实例，必须按实际显存决定并发数。

当前 online action contract 对 EVTBench、Habitat、Go2、UE 统一返回 canonical h16 action chunk；SE(2) 重建和后端原生执行都在 client。Habitat 新 client 会声明 capability 并本地转换为 `0/1/2/3`，同时兼容旧 server 的 `actions` 响应；EVTBench client 则把同一 canonical chunk 转成官方环境的速度控制。无 capability 的旧 Habitat client 仅走迁移期 legacy server-side 离散路径。

需要 Qwen-RobotNav 风格的 Codex 高层规划时，通过统一 server 参数启用 Enactive 适配版；高层只选择
checkpoint 白名单历史 profile，低层输入形状和 stop gate 不变：

```bash
enactive online habitat output/<train_name>/checkpoint-XXXX \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml \
  --prompt scripts/configs/prompts/cot_10img_current4view.py \
  --gpus 0 1 --workers-per-gpu 8 --base-port 12000 \
  --target 38 --out outputs/eval/<eval_name>
```

Navigation 注册表中的每个 provider 都有一份 canonical 配置：

| Provider | 配置文件 | 用途 |
|---|---|---|
| `codex_agent` | `navigation__codex_agent.yaml` | 带关键帧证据与 segment 生命周期的 agentic 规划 |
| `mrr` | `navigation__mrr.yaml` | Mapping-Rendering-Reasoning 与 LingBot map 路径 |

两者都位于 `scripts/configs/high_policy/`，只包含自己的 provider section；不能混用参数。

Codex Agent 默认使用 `segment` scheduler：一个局部导航段结束后才规划下一段。默认每段最多
20 个物理动作响应，连续 3 次无进展会提前重规划；这些值在 YAML 的`segment_max_action_calls` 和 `segment_stagnation_action_calls` 中配置。旧实验需要固定频率时使用将 `scheduler` 设为 `env_steps` 或 `act_calls` 的配置 variant。

provider、输出字段和 scheduler 对比见[导航策略](architecture/high_policy/navigation/index.md)；
Codex Agent 的工具与 segment 生命周期见[Codex Agent](architecture/codex_agent_high_policy.md)。

### 真实世界与通用 Client

Go2 live control 走 `online client`，不走 `online closed-loop` 的本机 hook loop。先启动 policy server：

```bash
enactive online server output/<train_name>/checkpoint-XXXX \
  --port 9998 \
  --cuda 0 \
  --compute-precision bf16
```

设置 `ENACTIVE_SIM_HOST=127.0.0.1` 可把导航和操控 server 的监听范围限制在本机。默认地址为 `0.0.0.0`。

stable action noise 默认使用路径无关的 `enactive` namespace。同一批 baseline/candidate 需要显式命名噪声流时，两边都传 `--action-noise-seed 0 --action-noise-namespace <comparison-name>`；不要用 checkpoint 目录名区分。复现旧版本结果时，可把旧 checkpoint basename 显式作为 namespace。

再启动 Go2 client：

```bash
enactive online client --backend go2 \
  --server-url http://<server_ip>:9998/act \
  --instruction "Walk to the kitchen and stop at the table" \
  --net-iface eth0 \
  --camera-views auto \
  --dashboard --dashboard-port 18080 \
  --output outputs/deploy/<case_name>
```

非交互 `online client` 会保存 episode 结果。策略请求或动作执行出错的 episode 不计入成功率，进程在汇总落盘后以非零状态退出。
省略 `--max-act-calls` 时采用后端或 episode 的调用预算，两者都未提供时采用 60 次。
可用正整数进一步限制调用次数，环境的原生步数限制同时生效。HM3D 和 OVON 使用各自的原生步数预算。

同一入口也支持 AGX Cobot/ARX/Habitat/UE/MuJoCo/EVTBench client。Cobot Magic 默认使能机械臂并执行通过安全检查的
policy response；只观测验证三路图像、14 维状态和 policy response 时显式传 `--disable-motion`：

```bash
enactive online client --backend agx_cobot \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" \
  --dashboard --dashboard-port 8080 \
  --disable-motion \
  --output outputs/deploy/<case_name>
```

这一条 client 命令会读取默认 `scripts/configs/robots/agx_cobot__cobot_magic_2.yaml`，自动为隔离 worker加载 ROS base/相机/PiPER overlay、`/usr/bin/python3`、ROS domain 和 localhost 设置；父 shell 不需要先`source` ROS。worker 会先复用已有的三相机/双 PiPER driver；某一组完全没有数据和 publisher 时才按 YAML启动该组并等待五路输入同步，部分掉线不会重复启动第二套 driver。网络连接不属于 client 生命周期；`online client` 和所有 backend 一样只通过 `--server-url` 访问 canonical policy server。
PiPER controller 的 `auto_enable` 由同一个运动状态生成：默认是 `true`；传入 `--disable-motion` 后为 `false`，自动 bring-up 不会绕过只观测模式。机器人可直连 policy server 时，把 `--server-url` 写成可达地址。不能直连时，先在独立终端手动建立 SSH 转发：

```bash
ssh -N -T -o ExitOnForwardFailure=yes \
  -L 9998:127.0.0.1:9998 \
  -R 18080:127.0.0.1:8080 \
  <gpu-user>@<gpu-host>
```

随后 client 使用 `--server-url http://127.0.0.1:9998/act`。`-R` 只用于让 GPU 机器通过`http://127.0.0.1:18080/` 查看机器人 dashboard；不需要该入口时可以省略 `-R`。

省略 `--instruction` 时，Cobot live backend 使用当前 red-cube-on-green 训练任务的默认文本`Place the red cube on the green cube.`；dashboard 输入框从 backend 的已解析初始指令填充，不再使用空文本覆盖它。其他任务仍应显式传 `--instruction`，避免把该默认值误用于不同 checkpoint。

不传 `--action-execute-horizon` 时，capability-aware client 由 server 按 checkpoint 的实际`action_horizon` 使用半 Horizon 执行窗口，例如 h10 为 5、h16 为 8、h50 为 25。同步模式在窗口完成后重新观测；RTC 模式按下面的 overlap 合同重叠推理。只有需要诊断或复现特定执行频率时才显式传入该参数；显式值会覆盖自动值并受完整 chunk 长度校验。`--action-chunking auto|sync|rtc` 是 client 侧执行模式，`--rtc-strategy auto|trained-prefix|training-free`是模型 prefix 使用策略。默认 `auto/auto` 从 backend temporal subchunk、handler prefix 编码、model hook 和
checkpoint/status `rtc_strategies` 的交集中选策略，优先 trained-prefix，其次 training-free；没有安全交集时回退同步。`sync` 用于 A/B 基线；`rtc` 强制要求能力并快速失败。当前 navigation handler 已支持 layerwise prefix，但现有导航
backend 仍是空间 lookahead，因此保持同步。

`--dashboard` 同时展示 RTC 的上一轮/当前完整预测、committed prefix、请求窗口与延迟。离线图表使用现有工具入口（先用 `uv sync --group eval` 准备绘图依赖）：

```bash
enactive tool run eval/plot_rtc_diagnostics.py -- \
  --input <client_result.json-or-run-directory> --output <plot-directory>
```

`--output` 可省略，默认写到输入文件所在目录或输入目录下的 `rtc_diagnostics/`。工具导出 PNG/PDF 和`summary.json`；反馈速度是位置差分估算值，预测窗口不代表实际发布行。字段和缺失反馈处理见[RTC 诊断产物](closed_loop/simulator.md#rtc-diagnostic-artifacts)。

默认命令会使机械臂运动，运行前必须确认 ROS topic、图像方向、左右臂顺序、当前关节状态和安全检查；只观测时显式增加 `--disable-motion`。使用 SSH 转发时应先配置免密登录，并让独立 SSH 命令通过`ExitOnForwardFailure` 在端口占用或连接失败时立即退出；client 不负责创建、重试或回收网络通道。完整的 Server、SSH 通道、Client 三终端生命周期和 dashboard 地址见[在线部署](closed_loop/deployment.md)。单臂任务必须同时在 robot YAML 中设置 `control.enabled_arms: [left]` 或 `[right]`；未启用侧使用实时反馈覆盖模型输出，且 worker 不为该侧创建 ROS command publisher。双臂任务使用 `[left, right]`，并分别发布 `/joint_left_states`、`/joint_right_states`。安全 YAML 中`position_min/max` 把模型目标裁到逐轴绝对安全区间，`max_initial_delta` 再把本轮完整执行前缀裁到当前反馈附近的逐轴安全包络，`max_step_delta` 限制实际命令速率；ROS worker 在发布前还会基于最新关节反馈重新逐轴限速，吸收推理期间的状态漂移；这些裁剪不会把绝对零解释成 no-op；`max_tracking_error` 防止机械臂反馈未跟上时继续开环发送后续目标。
worker 在每个目标后先等待启用臂的新 joint feedback；第一帧仍落后时，会在从命令发布时开始的`safety.tracking_timeout_s`（默认 `0.25s`）内继续消费新反馈，进入误差范围就立即继续，而不是第一帧或固定等待窗口结束才决定。反馈 topic 在 `ros.max_sensor_age_s` 内未更新时报 `joint feedback stale`，不会用旧缓存制造
tracking error。窗口结束仍超限会显示 step、left/right、joint name、feedback、target、error、limit、feedback
age、实际等待时间、反馈样本数和全部超限关节；最后一个目标完成后也执行同一检查。安全停机在 dashboard 中显示为单行诊断，不附 worker traceback；未知 worker 异常仍保留 traceback。执行阶段触发这些保护时，client 会 hold 并在 dashboard 以 `execution_error` 暂停，而不是退出。排除错误后点击继续会使用最新机器人观测重新规划；保护不会自动重试或被静默忽略。启用运动后，dashboard 的“重置回合”会先暂停并 hold，再把启用的机械臂按 `max_step_delta` 分段送回本次
client 第一次成功观测时记录的 startup pose；它不会调用模型，也不会把后续 episode 的当前位置覆盖成新起点。只观测模式不暴露该按钮能力。回位同样经过 position、controller 和 tracking-error 检查，失败时保持暂停。命令发布完成后还会读取最新 joint feedback；只有启用臂均进入 YAML 配置的 `max_tracking_error` 范围才报告成功。

ARX X5 / AC One 使用`enactive online client` 的 `--backend arx` 和 `scripts/configs/robots/arx__*.yaml`。默认允许运动，`--disable-motion` 用于只观测；AC One Dashboard 先发送准备姿态，RUN 后发送起始姿态，均只表示命令发送完成。ARX 直接发布物理位置目标，不套用上述 Cobot 的限位、跟踪检查或夹爪单位。硬件配置、统一 RTC 参数与训练模板见 [ARX X5 与 AC One](closed_loop/arx.md)。

只有在 ARX 真机上采集在线 RLT 回合才需要租用执行器。它使用 `--rlt-executor-token-file`、`--dashboard` 和显式 `--action-execute-horizon`，通过现有部署客户端的回环 Dashboard 提供环境控制。Stage 1 和离线 Actor-Critic 都不调用它。

仅运行导航客户端的 checkout 可先执行 `uv sync --only-group navigation-client`，再用
`.venv/bin/python -m cli online client` 启动。该组支持 Dashboard、PNG 快照和 H.264 视频。

其他后端示例：

```bash
python scripts/fetch_deps.py libero

enactive online client --backend habitat --server-url http://127.0.0.1:9998/act
enactive online client --backend ue --server-url http://<server_ip>:9998/act --env-url http://127.0.0.1:8900
enactive online client --backend mujoco \
  --server-url http://127.0.0.1:9998/act \
  --env-profile libero \
  --env-config libero_spatial \
  --env-root benchmarks/LIBERO \
  --env-python .libero-eval-venv/bin/python \
  --episodes 1 --trials-per-task 50 \
  --action-execute-horizon 5 \
  --video-fps 10 \
  --output outputs/eval/enactive-native-libero-spatial

enactive online client --backend evtbench \
  --server-url http://127.0.0.1:9998/act \
  --env-config stt \
  --env-root benchmarks/EVTBench \
  --episodes 10 --action-execute-horizon 8 \
  --output outputs/eval/evtbench-stt
```

这里 `mujoco` 是 simulator，`libero` 是显式 task/environment profile，二者不是同一个选择轴。`benchmarks/LIBERO` 是按固定 commit 下载的外部 benchmark SDK；native client 运行时不读取官方 OpenPI 仓库。该 SDK 只拥有环境和资源，不拥有 Enactive 模型、policy transport 或推理配置。主进程仍使用 `enactive.runtime.client.deploy.run_episodes` 调 canonical HTTP `/act`；旧依赖隔离进程只执行
LIBERO SDK 的 reset/render/step，不加载模型、不连接 policy server。输出目录按 suite/episode 保存`client_result.json`、action-step frames、`client_video.mp4`，根 `summary.json` 包含 success rate。批量评测只在全部 episode 完成后编码一次根 `client_run_video.mp4`，不会逐回合重复编码已有历史视频。

Harness VLA 操控在同一个 server/client 主链上启用：server 增加`--high-policy-config scripts/configs/high_policy/manipulation__codex_harness_libero_pro.yaml`，Codex planner 每轮只返回一个固定 primitive；MuJoCo worker执行解析 primitive，VLA action 仍由 checkpoint 模型 hook 生成。配置、memory 与官方 RPent 对照见[Codex Harness](architecture/harness_vla.md)。`--high-policy-config` 是统一的 server 配置入口；CLI 从 checkpoint manifest 的`runtime.online_policy_contract` 判断 navigation或 manipulation，并把 YAML 交给对应 owner 严格解析。顶层 `provider` 选择实现，provider section 保存专属参数。`--high-policy` 只保留为无 YAML 时的默认选择，或在有 YAML 时做同名确认、用 `off` 临时关闭；跨 contract 或跨 provider 配置会在模型权重加载前报错。使用 `xhigh` 时 planner turn 没有累计墙钟上限；Harness client 使用 `--timeout 0`，表示 TCP 连接仍限时
10 秒，但 `/act` 响应只要服务端持续规划就一直等待。同一观测重试会凭稳定 `request_id` 复用 server 缓存响应，不会重复规划或执行 primitive。`codex_harness.progress_timeout_s` 是有效语义进展的空闲超时：新的、非重复且非协议元话语的 reasoning/output 会续期，因此持续规划可以超过默认 300 秒；只有 300 秒没有新语义进展且仍未开始 function call 才中断并重试。协议化摘要持续 120 秒仍没有 function call 时由`codex_harness.summary_stall_timeout_s` 提前中断。
planner 没有固定工具轮数上限；连续 3 轮只复用已经见过的工具参数和结果时，才由 `codex_harness.max_stalled_tool_rounds` 判定无新证据。文本完成但没有 function call 和瞬时 SSE/连接错误都会在执行新 primitive 前自动重试 2 次，可通过 `codex_harness.response_retries` 调整；strict 模式只在重试耗尽后暂停 client。默认重试等待为 5、10 秒，分别由 `codex_harness.response_retry_base_delay_s` 和`codex_harness.response_retry_max_delay_s` 控制，并在上限内尊重代理返回的 `Retry-After`。错误状态保留上游`x-request-id`，便于从代理日志追踪具体请求。`client.responses_base_url` 是精确 API 前缀：系统只追加`/responses`；需要官方 `/v1/responses` 时应把 `/v1` 写入 base URL。配置文件中的 client key 留空时读取 `~/.codex/auth.json`；通用 `OPENAI_API_KEY` 不覆盖该值。只有专用`ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY` 会显式覆盖操控 High Policy 的认证。
LIBERO 多阶段交互任务可在 client 显式传 `--env-max-steps 1200` 覆盖标准 suite 预算。RPent 对照固定`--env-variant pro`、`--env-config <libero_*_{task,swap,lan,object}>`、`--env-seed 0`、`--env-max-steps 10000` 和 `--env-perception-resolution 1024`，并使用相同 checkpoint/runtime/action horizon。
SAM3 由 `codex_harness.sam3_checkpoint` 和 `sam3_device` 配置，在 Enactive policy 进程内按需加载；不需要
RPent checkout 或外部 SAM3 服务。显式 RPent 对照可通过 `codex_harness.reference_memory_dir` 只读加载导出的
memory 数据。Task-Specific reference 固定读取匹配 suite/task 的 seed-0
audit/recipe；运行未见 seed 时不会查找或学习同 seed reference，所有字面坐标都必须从当前 RGB-D 重定位。

MuJoCo/LIBERO 也可以在上述 client 命令增加 `--dashboard --dashboard-port 18080`。网页复用通用
instruction、task 下拉、episode reset 和多视角组件：base/wrist 实时图像进入现有视图；网页输入作为
canonical instruction 发给 High Policy；下拉框选择的 LIBERO task 继续拥有 BDDL success predicate。标题右侧的固定小点只表示 High Policy 是否启用（绿/灰），下面的大灯只表示当前规划或执行活动；规划中的临时窗口只显示 provider 清洗、去重后的最新语义摘要，不显示 Responses 协议元话语。交互探索推荐 `--env-config libero_10 --episodes -1 --trials-per-task 5`，避免只反复运行简单的`libero_spatial` task 0。

本机 native client 用于日常 Enactive checkpoint 评测和调试。正式 OpenPI paired parity 仍使用上文同一个官方 runner 驱动两侧，避免把环境 client 实现差异混入模型 checkpoint 对比。

单 client 调试时，EVTBench 的 `--env-config` 接受 `stt`、`dt`、`at` 或官方 config 路径。TrackVLA 源码来自 `benchmarks/EVTBench`。单 client、分片评测和 DAgger 默认使用仓库 `.venv` 中的 Habitat SDK，模型由 online server 加载。正式分片评测使用 `enactive online evtbench`。[EVTBench 安装与诊断](closed_loop/evtbench.md)

从已有 client 输出目录重渲染视频：

```bash
enactive online render-videos --output outputs/deploy/<case_name> --fps 2.0
```

命令按 `summary.json` 的回合顺序使用分组子目录。旧输出缺少汇总时，命令会递归查找已有快照。

### DROID 闭环

启动 canonical policy server 和无模型 DROID websocket bridge：

```bash
enactive eval droid output/policy-generator-droid \
  --port 8000 --cuda 0
```

仿真端在独立的 sim-evals `.venv` 里用 `run_eval.py` 连接（IsaacSim 必须独立环境，且需 RT-capable GPU）。完整流程、数据流、反归一化、H20 渲染限制见[DROID 闭环仿真](training/droid_sim.md)。

## 指标范围

### 开环指标（Open-loop） {#open-loop}

| 指标 | 含义 | 主要判断 |
|------|------|----------|
| `ADE` | 每步平均距离误差 | 轨迹整体贴合度 |
| `FDE` | 最后一步距离误差 | endpoint 是否到位 |
| `Endpoint<20cm` | endpoint 小于 20cm 的比例 | Minti / DataEngine 离线成功率 |
| `Mid<20cm` | 中间点小于 20cm 的比例 | 是否只会起步，不会收尾 |
| `median length ratio` | 预测长度 / GT 长度 | 欠冲或过冲 |
| `sign_mismatch` | yaw / 横向方向符号错误 | 左右转和方向 grounding |

经验上，open-loop 只能说明动作分布是否学到，不能证明闭环导航成功。

### 闭环指标（Closed-loop） {#closed-loop}

| 指标 | 含义 | 当前推荐口径 |
|------|------|--------------|
| `SR@1m / SR@3m` | final navigation error ≤ 阈值且模型 STOP | 严格 / 宽口径成功率 |
| `SPL@1m / SPL@3m` | 成功率加路径效率惩罚 | 是否绕路成功 |
| `OS@1m / OS@3m` | 轨迹任一点到目标 ≤ 阈值 | 是否曾经靠近目标 |
| `NE` | final navigation error | 最终距离 |
| `OS - SR` | 靠近但没停好的 gap | progress / stop 失败信号 |

闭环输出优先读 `metrics_summary.json` 的 `metrics_by_threshold.1m` 和 `metrics_by_threshold.3m`。`summary.json` 仍保留旧字段，但只代表本次 Habitat 原生 `success_distance` aggregate。

NavBench、Habitat 和 DAgger collect 的闭环 episode artifacts 使用同一个只读浏览器；它会在启动前自动把浏览器不兼容的 MP4 转换为 H.264：

```bash
enactive tool run eval/serve_debug_artifacts.py -- \
  <artifact-source> --host 127.0.0.1 --port 18081
```

`<artifact-source>` 可直接传 NavBench task 根目录，也可传某一次精确 run 目录（其中同时包含 `episode_results.jsonl`、`snapshots/` 和 `episodes/`）。需要只检查一轮实验时应传精确 run，页面会读取该 run 的 termination reason，并只展示该 run 的
GT/实际轨迹和 episode，不会混入同一 task 下的其他时间戳结果。

NavBench 新生成的轨迹图使用 run-local Go2 support graph 作为背景，并排显示`Reference path` 与 `Executed path`：两张图共享 graph extent 和画布尺寸，但不再把两条轨迹叠在一起。浅色为可支撑 cell、灰色为图内不可支撑 cell，执行图中的红色轨迹段/点表示记录位姿已落在 support graph 之外。renderer 会按 graph/轨迹世界范围选择横向、方形或纵向画布；桌面页面把视频与轨迹区按 3:5 分配宽度，轨迹图最大显示高度为 480px。点击图片仍可查看完整分辨率。页面同时显示 `Virtual support patches`（UE 本轮运行时触发并成功创建临时支撑 tile 的事件次数）和 `Outside support`（离线按归档图判定的记录位姿数），两者语义不同。旧 run 经 `navbench artifact backfill-navigation-surfaces` 归档后可用同一 renderer重画；页面会明确标成 `posthoc support graph`，不能视作运行开始时的快照证据。

逐时刻 generator attention 是离线 GPU 分析产物，不由只读页面临时推理。先对保存了精确 prompt、状态、历史和初始噪声的 snapshots 做重放，再把轻量结果接入页面：

```bash
CUDA_VISIBLE_DEVICES=0 enactive tool run \
  model_interpretability/enactive_replay_snapshot_attention.py -- \
  --checkpoint <checkpoint> \
  --snapshot-root <run>/snapshots/<task> \
  --output-root outputs/model_analysis/<case>/raw \
  --device cuda:0

enactive tool run model_interpretability/enactive_analyze_realworld_explain.py -- \
  --root outputs/model_analysis/<case>/raw \
  --output-dir outputs/model_analysis/<case>/browser \
  --workers 8

enactive tool run eval/serve_debug_artifacts.py -- \
  <artifact-source> \
  --analysis-root outputs/model_analysis/<case>/browser \
  --host 127.0.0.1 --port 18081
```

重放必须逐步通过 prompt、初始噪声哈希和 action 的精确校验；resume 也只接受同时存在非空逐 token attention 的时刻。默认只汇总最后一层、最后一个 denoise step，不保存原始大 attention 张量，不运行视觉遮挡、指令扰动或梯度分析。attention 表示当前 generator action token 与输入 token 的关联权重，不是因果归因。页面用逐 step 滑块同步显示动作 token 对全部指令词的 attention、当前四视角热力图，以及实际送入模型的 9 个历史 understander slot 和 4 个当前视角。指令词按原 prompt顺序排列；颜色只在当前 step 内归一化，悬停显示原始 attention 和指令内占比。桌面 attention 区按 1:2 分配宽度；四张当前视角 attention 以单行 1×4 显示，下面的当前视觉输入使用紧凑缩略图。step 控件支持大尺寸拖拽手柄、前后一步按钮和精确 step数字跳转，并在 episode 卡片内吸顶，查看下方视觉输入时仍可直接切换 step；在最后一步点击“下一步”会循环回到第一步。
NavBench 页面同时显示当前决策位置到 GT 参考折线最近点的 XY 距离（米）；该值不应用失败阈值。页面不再展示合成 snapshot、局部预测轨迹或逐步模型输出诊断框。

## 模型分析工具

`tools/` 下的分析脚本可以通过 CLI 发现和运行：

```bash
enactive tool list
enactive tool list --category model_interpretability
enactive tool run model_interpretability/enactive_summarize_geometry_usage.py -- --help
```

`enactive tool list` 会显示 `path`、`name` 和中文 `description`。JSON 输出保留 `tools` 路径列表，并额外提供 `items[].description` 供脚本或 agent 使用。

`tools/model_interpretability/README.md` 维护三类模型的完整脚本矩阵。常用入口：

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

推荐分析顺序：

1. action 分布：确认 canonical stats、长度比例、turn sign 没有偏。
2. 输入使用：用 ablation / zero / shuffle 判断 video_vit、geometry memory、history action 是否被模型用上。
3. attention / gradient：定位模型关注的是当前帧、历史帧、文字还是 geometry token。
4. Habitat snapshot / video：把指标失败落回可见行为，例如撞墙、滑墙、绕圈、stop 失败。
5. 写结论：只有当 open-loop、closed-loop、可解释性证据一致时，才把它写进日志作为结构结论。

## 和脚本入口的关系

CLI 是推荐入口，但不是唯一入口。它最终仍会调用：

- `scripts/entrypoints/train/train_enactive.sh`
- `scripts/entrypoints/eval/eval_trained_data.py`
- `enactive/runtime/inference/server.py`
- Habitat benchmark client
- `tools/*` 分析脚本

调试底层问题时可以直接跑这些脚本；需要可复现流程、统一参数和多人协作时优先用 CLI。

## 离线 Actor-Critic {#offline-actor-critic}

Stage 1 用 `pi05-rlt` 和 SFT Runtime 训练特征。离线 Stage 2 用 `pi05-rlt-actor-critic` 和 `rlt-offline-actor-critic`（`scripts/configs/runtime/rlt__offline_actor_critic.yaml`）。准备按 `--init` 的冻结 checkpoint 提取特征，无需 Model。拟合核对完整 Stage 2 Model 与同一冻结 checkpoint，只构建和训练 `model.rlt_head`。`DATA` 的动作合同须匹配，`ANNOTATIONS` 是审核过的区间文件，`CACHE` 与 `RUN` 分别保存特征和拟合产物。

```bash
enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic
enactive train prepare --runtime rlt-offline-actor-critic --init "$STAGE1" --data "$DATA" --annotations "$ANNOTATIONS" --output "$CACHE"
enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$STAGE1" --features "$CACHE" --output "$RUN"
```

`enactive config validate --runtime rlt-offline-actor-critic` 只静态检查 Runtime。拟合从缓存读输入，Actor 用 BC 拟合示范动作，双 Q 用 MSE 回归 MC 回报标签。要用拟合结果启动 episode 在线训练，在作业里将 `training.component_init_dir` 指向 `$RUN/model`，再执行 `enactive train --config JOB`。它与仅加载留出验证 Actor 的 `training.actor_init_dir` 互斥。部署另需完整策略。[ARX mock 作业副本与运行命令](training/rlt.md#episode-component-initialization) · [关节坐标与标定](data/configuration.md#joint-action-coordinates)

## 在线 RL

### RLT Actor 初始化与更新验证

下面是旧 Actor 模仿流程：Cobot 示例用观测作业的特征和标定配置准备缓存，用参考策略的动作拟合 Actor，再用完整的留出 episode 评估。它不训练 Critic，也不以记录的示范动作为标签。原生 LIBERO 使用[直控 RLT 配方](training/rlt.md#stage-2-native-libero-episodes)。

在当前在线 episode 作业中，`model.config` 选择完整 Model，`model.rlt_head` 选择归一化激活、Actor/Critic 隐藏层和投影，`env.<backend>.action_encoding` 显式提供物理动作转换。旧结构字段会被拒绝并给出迁移提示。[字段、标定与后端能力](training/rlt.md#episode-action-config)

```bash
enactive train prepare --config /path/to/observe.yaml --data /path/to/data.yaml \
  --output outputs/rlt/features --device cuda
enactive train --config /path/to/actor-imitation.yaml
enactive train evaluate-actor /path/to/actor-init-component \
  --features outputs/rlt/features --output outputs/rlt/holdout.json
enactive train validate-updates /path/to/guarded-rlt.yaml \
  --output outputs/rlt/update-validation --seeds 1234,2345,3456 --rounds 20
```

`validate-updates` 使用生产 learner 与显式导入的 replay，覆盖候选准入与保存/恢复，但不连接真实机器人。`--dry-run` 用于校验请求计划。初始化、守卫与 replay 资产必须使用匹配的特征、动作与环境合同。

### 连续机器人采集与人工接管

现有的 `online client` 接受 `--collect-rollout`、`--rollout-dir`、`--rollout-capture-service`、`--rollout-capture-timeout` 和 `--rollout-sensor-tail-tolerance`。配合 `--human-intervention`、`--action-chunking sync` 以及标定后的机器人 `intervention` 映射，即可在单次录制中于策略控制与主臂控制之间交替切换。后端必须声明采集与可中断执行能力。Dashboard 用于标注结果，标注绝不会触发机器人自动重置。`--disable-motion` 不能与真机 rollout 采集同时使用。

### 在线作业与管理命令

`enactive train --config JOB` 启动在线作业。`validate`、`workers`、`plan`、`readiness`、`evaluate` 和 `stop-workers` 直接跟在 `train` 后面，以作业路径作位置参数。`train setup`、`train doctor`、`train ray` 和 `train export` 分别管理依赖、环境检查、Ray 和策略导出。

```bash
uv run python -m cli train setup
uv run --group rl python -m cli train doctor
uv run --group rl python -m cli train validate scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
uv run --group rl python -m cli train plan scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml
uv run --group rl python -m cli train --config scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml --dry-run
uv run --group rl python -m cli train plan scripts/configs/rl/habitat_stable_ppo_8habitat_1slot.yaml
uv run --group rl python -m cli train plan scripts/configs/rl/habitat_validation_grpo_8habitat_1slot.yaml
uv run --group rl python -m cli train plan-evaluate scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml \
  --ids 1,2,3 --target 3 --gpu 0 --port 9998
```

`enactive train evaluate JOB` 在 Habitat backend 上默认复用普通闭环 canary 合同（policy server + Habitat benchmark client），输出 `result.json`、`metrics_summary.json`、视频和 server snapshots。调试 RLinf 内部 rollout/reward 链路时显式传 `--engine rlinf`。

ManiSkill 的 `native_batched` RLT 同样通过 `enactive train --config JOB` 启动。`model.config` 可选用已有 Model preset、文件或内联模型配置，`model.model_path` 提供权重。共享模型配置 hook 解析算子，生效配置进入特征合同供评测重载。可用 `enactive train plan JOB` 检查该组合。

独立评测使用 `train plan-evaluate JOB` 和 `train evaluate JOB`。原版 evaluation runner 只启动 env/rollout，需要配置 `runner.ckpt_path: .../actor/model_state_dict/full_weights.pt` 并提供同一 checkpoint 保存的 `enactive-schedule-rank-0.pt`。加载时校验权重摘要、特征与动作合同及实际更新计数，拒绝缺少绑定元数据的旧 sidecar，按训练时的预热条件决定是否由 Actor 接管。[ManiSkill 对照工作流](development/ci.md#rlt-upstream-workflow)

真实 Habitat farm supervisor 也走同一层 CLI：

```bash
uv run --group rl python -m cli train habitat-farm-supervisor \
  --host 0.0.0.0 --port 5899 --project-root .
```

RLinf 来自 `dependencies.toml` 固定的 `third_party/RLinf` 源码，运行环境通过仓库 `.venv` 管理：普通 RL 使用`rl` dependency group，ManiSkill RLT 使用额外的 `maniskill` group。两组都不会创建或读取`Enactive-envs` 之类的外部 Python 环境。

```bash
python scripts/fetch_deps.py rlinf
uv sync --group maniskill
uv run --group maniskill python -m cli train doctor
```

原版 RLinf `openpi_rlinf` 的参考推理还需要 `openpi-reference` 功能组：

```bash
python scripts/fetch_deps.py rlinf
uv sync --group maniskill --group openpi-reference
uv run --group maniskill --group openpi-reference python -m cli train doctor
```

`enactive train doctor` 检查共享 RLinf API。将 `OPENPI_DATA_HOME` 显式指向仓库内缓存目录，以保存参考模型的 tokenizer 等资产。OpenPI 导入、归一化、tokenizer 检查及依赖约束见 [RLT 参考环境](development/ci.md#rlt-upstream-workflow)。

环境侧通过 `enactive/training/rl/backends/` backend registry 扩展，CLI 不直接绑定某个 simulator；新增 backend 的实现流程见 [在线 RL](training/online_rl.md#add-online-rl-backend)。

配置、动作 mask、reward 分配、Windows worker/UE 端口分工、Habitat farm和验收要求见 [在线 RL](training/online_rl.md)。

## DreamZero-DROID 导入与对照

完整 DreamZero-DROID 权重导入后由 `model_type=generator` 在 Enactive 环境运行；普通 Wan 先验初始化不等于该已训练策略。开源 NVIDIA GEAR 实现仅作数值参考，使用独立 venv：

```bash
# 装开源参考实现到独立 venv（不动 Enactive uv env）
bash tools/dreamzero/setup_dreamzero_venv.sh
# 拉权重到 ${DREAMZERO_MODELS}（默认见 download_dreamzero_weights.sh）
bash tools/dreamzero/download_dreamzero_weights.sh

# enactive-native canonical server + DROID bridge
enactive eval droid output/policy-generator-droid

# reference / parity 对照属于 tools 侧，按需用 enactive tool 发现和运行
enactive tool list --category dreamzero
```

详见 [架构文档](architecture/models/generator.md)。

数据历史采样通过 `--set model.visual_memory.history=...` 选择；Data preset 只负责数据源与动作语义，历史采样配置与旧 checkpoint 离线转换见[视觉记忆](architecture/visual_memory.md#historical-checkpoint-conversion)。

Spike 可视化与归档工具需要传入 `--model-config <resolved-model.yaml-or-checkpoint-config.json>`；时间历史来自 `visual_memory.history`，而非 Data YAML 或图像槽位数量。

### SpaceSim 远程操控 Client

SpaceSim 复用已注册的共享操控 client 与现有的规范 policy server。在进程环境变量中设置 `SPACESIM_USERNAME` 和 `SPACESIM_PASSWORD`，并在传给 `--env-config` 的 JSON/YAML 中配置运行中的平台 URL：

```bash
enactive online client --backend spacesim \
  --env-config scripts/configs/simulators/spacesim__remote.yaml \
  --server-url http://127.0.0.1:9998/act --episodes 1 \
  --action-chunking sync --action-execute-horizon 1 --env-max-steps 100 \
  --output outputs/spacesim
```

该 profile 按场景会话声明校验配对 RGB、关节状态、绝对动作目标和执行周期。环境配置中的 `timeout_s` 与策略 `/act` 的 `--timeout` 相互独立。多轮运行使用当前场景的确定性重置。详细协议、物理成功判定和 LeRobot 回放工具见[SpaceSim 远程平台](closed_loop/manipulation_environments.md#spacesim-remote-platform)。

Matched Stage1 还支持实验性选项 `--fsdp-tensor-view-setter guarded_direct`（默认 `checked`），用于受保护的 NO_SHARD 参数视图赋值。限制条件与精确恢复要求见 RLT 训练指南；该选项不选择模型精度。

原版 Stage1 对照入口可显式加 `--stem-fsdp-call-fix`（要求 `--paired-rng`），使用有源码与补丁哈希凭据的 SigLIP stem FSDP 调用修正版。它仅支持已核验的 FP32
stem、NO_SHARD、无 autocast/FSDP dtype casts，保留原包装及裁剪分组；默认关闭，不修改 clean 上游 checkout。启用后报告必须称“修正后的 RLinf 参考”，不能称
“未修改原版”。实际 worker 与 resume 都核验该源码合同，运行时再次校验卷积精度。
