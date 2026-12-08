# 公开模型

本页集中说明公开上游权重在 Enactive 中的下载、转换、固定输出验证和 parity 状态。它不承担安装诊断或默认训练 onboarding：安装问题见[安装自检](model_composition.md)，默认训练首跑见[快速开始](quickstart.md)。完整 Model YAML 与公开具身模型的对应关系见[外部模型对应表](architecture/models/index.md#external-model-correspondence)；本页的 `ready`、parity 和评估状态说明已验证的范围，不代替结构或权重来源判断。

## 状态总览

先查看当前 profile 及状态：

```bash
enactive model golden-path list
```

| 对象 | 当前状态 | 能证明什么 |
|---|---|---|
| Cosmos3-Nano 视频生成 | `ready` | 固定 revision 下载、Enactive 转换、真实模型加载与 canonical 视频帧指纹 |
| OpenPI pi0.5 LIBERO | `evaluation-pending` | model-input parity 已有；完整 2000 episode paired policy 结论尚未完成 |
| OpenPI π₀-FAST | 官方 Orbax 导入已接入，完整 parity 待验证 | 参数重排及来源 Token 合同校验；不宣称完整 JAX/HF BF16 逐位一致或真实机器人 parity |
| Cosmos3 Policy-DROID | 未接入 | 当前转换器缺少 policy vision/state preprocessing，不能冒充 ready profile |

## Cosmos3-Nano Canonical 视频生成

当前 ready profile 是 `cosmos3-nano-video`。它固定使用 NVIDIA 公布的[`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano) revision
`03c14e74a6ddb51985d614b75d70f2443efc6a05`，执行以下任务：

1. 下载 transformer、VAE 和 tokenizer，并转成自包含的 layerwise video-action checkpoint。
2. 使用固定 prompt、BF16、seed 1234、35 steps 和 guidance 6.0，生成 49 帧 720x480
   `enactive_demo.mp4`。
3. 运行前校验 checkpoint 显式声明 `operators.mot_attention` 为 `scaled_dot_product / torch_sdpa`，并把该值写入 run manifest。
4. 离线校验来源 revision、checkpoint、完整采样参数、MP4 元数据，以及 49 个解码 RGB 帧的
   SHA-256 指纹。

当前导入关闭 sound 和 understander ViT，接入的是该世界模型的视频/动作子路径，未接入官方模型的全部模态与 policy 输入链。因此这个配置不能标为“完整官方 Cosmos3-Nano 具身 policy”。这里的 `ready`只覆盖上述固定视频生成合同；这一限制不改变已通过的视频帧指纹验证。

固定输入 recipe 是 `scripts/configs/prompts/video_generation.py`，任务是`A mobile robot navigates a warehouse aisle and stops at a shelf.`。Golden Path 会把 prompt、seed、采样参数和预期解码帧指纹写入 `results/run.json`。recipe 本身不包含 `DEFAULT_INSTRUCTION`，任务属于固定
Golden profile。可安装实现位于 `enactive.modeling.models.layerwise.video_action_flow.video_generation`；要试其他 prompt、分辨率或采样参数，可运行该 module；实验输出不标记为 Golden Path 通过。`verify` 要求 checkpoint 与 run manifest 分别记录规范 attention 字段；缺失记录不会从默认值或当前 checkpoint 补推。

三条公开命令：

```bash
enactive model golden-path setup --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path run --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path verify --workspace outputs/golden-path/cosmos3-nano
```

默认 setup 会从 Hugging Face 下载。模型要求先接受 license 时，在 Hugging Face 页面完成授权并设置 `HF_TOKEN`。源权重和转换后权重会同时存在，开始前应为 workspace 预留足够空间；推理需要能容纳 16B BF16 模型、VAE 和生成中间量的 NVIDIA GPU。普通 GitHub CPU runner 不执行它。

已有官方 snapshot 时可避免重复下载：

```bash
enactive model golden-path setup \
  --source-dir /path/to/Cosmos3-Nano-snapshot \
  --workspace outputs/golden-path/cosmos3-nano
```

需要先检查命令和路径时加全局 `--dry-run --print-cmd`。重新转换或推理时显式加 `--force`，默认不会覆盖已有 checkpoint 或结果。共享 GPU 上若 denoise 能完成但 VAE decode 显存不足，可给 `run`增加 `--offload-model-before-vae`；它只在 decode 前释放 MoT 主干权重，不改变 prompt、noise、denoise
latent 或 VAE 数值路径。

workspace 产物：

```text
outputs/golden-path/cosmos3-nano/
├── source/              # 固定 revision 的官方 HF 文件；--source-dir 时不创建
├── checkpoint/          # Enactive 自包含 checkpoint
├── golden_path.json     # 来源、revision、license、任务和 checkpoint 合同
└── results/
    ├── run.json         # 固定 prompt、seed、采样参数、帧指纹和退出状态
    └── enactive_demo.mp4
```

这个 profile 复现的就是 `outputs/cosmos3_demo/enactive_demo.mp4` 同款视频。固定环境下 MP4 和解码像素均应逐值一致；verify 使用解码 RGB 帧指纹，避免只检查“能解码”却生成了另一段内容。它证明公开权重下载、Enactive 转换、真实模型加载和 canonical 视频生成路径可执行，不是机器人 policy benchmark。
Cosmos3 的联合视频/action 实验可用`python -m enactive.modeling.models.layerwise.video_action_flow.video_generation --with_action`，但不属于这个固定 Golden profile。

## OpenPI π₀-FAST 导入

`enactive openpi convert-fast` 将官方 Orbax checkpoint 直接导入 `model_type=understander`。使用 `uv sync --group checkpoint-import` 安装离线读取依赖；公开 checkpoint 可由`enactive openpi download pi0-fast-base` 或 `pi0-fast-droid` 加 `--output-dir` 下载。转换必须显式提供源 SentencePiece、动作 H/D 和输出目录；部署策略还必须同时提供真实归一化与 `policy_input` 合同。无部署资产时只发布 `initialization`。完整命令、参数和来源链接见[官方 FAST 导入](architecture/models/understander.md#official-fast-import)。

该功能不新增 ready Golden Path profile。张量重排与 Token 编码核验、完整模型数值对照、机器人闭环效果是不同的验收范围；目前不宣称后两项已完成。

## OpenPI pi0.5 LIBERO 推理与训练边界

使用官方预训练的 π₀.₅ 动作专家时，先转换 `pi05_base` 权重，再以 `enactive train --init` 加载完整策略。`pi05`（常规原生视觉训练，PyTorch tanh-GELU + SDPA）和 `pi05-openpi`（OpenPI 数值参考，Flax tanh-GELU + SDPA）都能加载同一份兼容的 H50 转换 base。复现旧 H50 base 或 RTC 的 eager 训练时，在 `pi05-openpi` 上同时指定 `--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}'` 和 `--set model.training_attention_execution=split`。从普通 PaliGemma 组件构建起点时，理解器继承组件权重，动作专家另行初始化。下方命令下载已经在 LIBERO 上微调的 `pi05_libero` 权重。各算子组合的逐步数值对照见[π₀.₅ 模型配置清单](architecture/models/layerwise_action_flow.md#openpi-pi05-configs)。

Enactive 已公开以下导入和数值对照入口：

```bash
# 1. 下载官方 JAX/Orbax checkpoint tree
enactive openpi download pi05-libero --output-dir outputs/openpi/pi05_libero_jax

# 2. OpenPI 官方脚本先转成 PyTorch；在 OpenPI checkout 中执行
uv run examples/convert_jax_model_to_pytorch.py \
  --checkpoint_dir /path/to/pi05_libero_jax \
  --config_name pi05_libero \
  --output_path /path/to/pi05_libero_pytorch \
  --precision float32

# 3. 转成 LayerwiseModel；action_horizon 默认从源 config.json 读取，LIBERO 为 10
enactive openpi convert \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --output-dir outputs/openpi/policy_pi05_libero \
  --no-discrete-state-input \
  --normalization-json /path/to/norm_stats.json \
  --policy-tokenizer /path/to/paligemma_tokenizer.model

# 4. 两套实现分别在自己的环境运行，比较最终 action
enactive openpi parity \
  --openpi-root /path/to/openpi \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --enactive-checkpoint outputs/openpi/policy_pi05_libero \
  --workspace outputs/openpi/policy_pi05_libero/parity
```

parity 默认生成一份固定 synthetic model input；也可用 `tools/openpi/prepare_libero_pi05_input.py` 从
Physical Intelligence 官方 LIBERO Data Studio 行生成真实两路图像、真实任务 token、state 和固定
flow-matching noise，再通过 `--input` 传入。OpenPI reference 与 LayerwiseModel 分别加载真实 checkpoint，完整执行
vision tower、文本 embedding、18 层 VLM/KV cache、action generator 和 ODE denoise，最后只比较 action。默认 `atol=1e-5, rtol=1e-5`，并在报告中单独记录 `exact` 和最大误差；传`--atol 0 --rtol 0` 可要求 bitwise。

两个 runner 不共享解释器：OpenPI runner 使用 `<openpi-root>/.venv/bin/python`，其 `PYTHONPATH` 只有
OpenPI `src/`；Enactive runner 使用根目录 `.venv/bin/python`，正常加载 Enactive 的完整依赖，包括`diffusers`。可用 `--openpi-python` / `OPENPI_PYTHON` 和 `--enactive-python` 分别覆盖解释器，但不再支持或要求一个能同时 import 两套仓库的混合环境。

workspace 会保留 `model_input.npz`、两侧 action、各自运行报告和 `parity.json`，便于独立重放。该合同从已经归一化/分词的 model input 开始，因此是模型端到端 parity，不冒充 LIBERO policy 端到端。真实样本准备脚本覆盖官方图像 resize 和 PaliGemma tokenizer；websocket 服务和 simulator rollout 仍属于单独的 policy/闭环评测合同。

复现 LIBERO H10 训练时，Model 选 `pi05-openpi`，Runtime 选 `openpi-pi05-libero`。将 `INIT_CHECKPOINT` 指向与 H10 Data 兼容的 Enactive 初始化策略目录。

```bash
.venv/bin/python tools/openpi/download_openpi_libero.py --download --verify

enactive train --init "$INIT_CHECKPOINT" pi05-openpi openpi-libero-h10 \
  --runtime openpi-pi05-libero \
  --accelerate fsdp-limit-all-gathers-g8 \
  --output output/pi05-libero-reproduction
```

正式单机八卡训练从统一 runtime 自动物化 `32 × 8 = 256` global batch，并以 `FULL_SHARD` 分片 FP32 参数、梯度、AdamW状态和 EMA；BF16 只用于前后向计算。与官方四设备 `(data=1, fsdp=4)` mesh 对齐的逐步实验使用`--runtime openpi-pi05-libero --accelerate fsdp-limit-all-gathers-g4`；同一 runtime 自动物化每卡 batch 64、无梯度累积，并以 `FULL_SHARD` 分片参数、梯度、FP32 AdamW 状态和 FP32 EMA。最终 policy 保存为完整 EMA safetensors，周期 checkpoint 以 distributed-checkpoint shards 保留可精确恢复的 FSDP/optimizer 状态。该 runtime 的 `runtime.compute_precision: bf16` 控制计算；FP32 master state 与 BF16 compute 是两个独立合同。

`libero_panda` profile 固定官方 revision、q01/q99、PaliGemma tokenizer、三路 image mask、horizon 10 末帧重复和
32D padding。训练 runtime 固定官方 AdamW、clip、parameter EMA 0.999、30k update、10k warmup 和 global batch 256。独立训练
runner 在同一个真实 batch 上比较增强后的 forward、backward 和 AdamW step；这项 parity 不要求把 Enactive安装进 OpenPI 环境。详细合同见[数据体系](data/index.md)。连续数值轨迹使用 `enactive openpi train-lockstep`：官方 JAX 和 Enactive FSDP 逐步共享官方实际
batch/增强/noise/time。正式准入至少运行 20 个 update，并在 step 1/10/20 保留参数、梯度、AdamW 和 EMA映射证据；发布级复现仍建议运行 100 步并保留 step 1/10/100。大规模运行应把 `--exchange-dir` 指到本机临时盘；持久指标仍由 `--workspace` 保存。默认 `--global-batch-size 256` 才是官方训练合同。共享 GPU 上可以显式传较小且能被四卡整除的值做短程回归；两侧仍消费同一个增强后 batch/noise/time，但报告会标记`official_global_batch_contract=false`，不能替代 batch 256 的正式复现结论。
Enactive runner 默认显式使用 `--image-batch-size 64` 分块执行 SigLIP；该值属于基准执行资源参数并写入
provenance，不从旧 checkpoint 的 `visual_memory.image_batch_size` 继承。逐图值 `1` 会在 FSDP 下重复触发
unshard，不能代表生产训练吞吐。

官方 runner 会额外保存每一步输入张量的 shape、dtype、完整 SHA-256，以及固定 32 个位置的数值采样。通过的 SDPA 20 步运行可导出为仓内 CPU CI golden。该基准使用固定的官方输入、LIBERO H10 Data、Runtime 和四卡 FSDP 配置。

```bash
.venv/bin/python -m tools.openpi.pi05_ci_golden export \
  --profile sdpa \
  --workspace outputs/analysis/openpi_pi05_sdpa_lockstep_20
.venv/bin/python -m tools.openpi.pi05_ci_golden check
```

`check` 验证 SDPA 基准。模型显式选择 `scaled_dot_product / torch_sdpa`、`flax_tanh / torch_eager` 和 `activation_product / torch_eager`。
Eager 前向与梯度、FA2 实际分派与稠密掩码回退由注意力算子测试覆盖。self-hosted GPU smoke 检查 BF16 GQA 的 FA2 前反向和非连续 padding 输入。独立的 lockstep 诊断可通过 `--expected-operators` 声明完整 `operators` 映射。`verify-gpu` 从传入的初始化权重准备 SDPA 配置。直接运行 `enactive openpi train-lockstep` 时，传入与期望算子匹配的 checkpoint。复测转换器导出的 eager checkpoint 时，显式提供它的完整算子映射。仓内只保存紧凑张量证据、20 步标量轨迹和 1/10/20 里程碑采样，不保存约数 GB 的完整 global batch，也不保存模型权重。GitHub CPU CI 因此不需要下载 OpenPI、LIBERO 或 checkpoint；它校验来源 revision、官方 tensor 结构与采样、SDPA 基准的四份配置哈希、scheduler 轨迹和已经通过的 20 步比较证据。这个检查是日常回归门禁，不冒充重新执行 3B 模型的 GPU lockstep；模型数值实现发生实质变化时，仍必须重新跑正式
GPU 对齐并显式更新 golden。本次算子名称统一只显式迁移 manifest 中的配置路径、哈希与 profile 名称，`operator_value_naming_migration` 保留原配置和身份；原 metrics、tensor archive 及 fixture 目录不变，未重跑这些数值证据。GELU/GLU 拆分另以 `gelu_glu_split_migration` 记录相同有效算子对应的配置哈希迁移，同样不重写原 metrics 或冒充重新运行。新运行会在启动时写入 source/config provenance；工作树不干净的运行不能导出正式 CI golden。

LIBERO policy eval 使用公开的 raw observation/state normalization 和 7D action postprocess。Enactive 模型始终由 canonical HTTP policy server 提供；无模型 OpenPI client bridge 只为官方`examples/libero/main.py` 转换 websocket 协议，环境、episode、success 判定和视频仍由该 runner 原样负责：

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

设置 `--gpus 0 1 2 3` 时，四个 suite 在显式四张卡上并行；未设置时由 `--gpu` 单卡顺序执行。两种模式都执行 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`，每套 10 个 task、每个 task 50次，共 2000 个 episode；固定 environment seed 7、policy seed 0、replan 5、ODE 10 steps。每套的官方日志和
MP4 写入 `official_reference/` 与 `enactive_30k/` 独立目录。`comparison.json` 记录同 episode 的
both-success、official-only、Enactive-only、both-failure、McNemar exact p-value、suite/平均差值和运行时间比。
episode 通过 `suite/task_index/trial_index` 稳定 ID 配对，并校验 task 文本与 runner settings，不按两份日志的列表位置直接 zip。Enactive policy 所需 tokenizer 和 normalization 必须由 checkpoint manifest 声明并存放在
checkpoint 内，评测 CLI 不接受外部资产路径覆盖。`--dtype bfloat16` 表示 BF16 autocast 计算；policy 参数按训练合同保持 FP32，SigLIP patch embedding在模型内部显式使用 FP32，然后回到 BF16 计算边界。默认准入线是平均不低于本机官方 baseline 2 个百分点、任一 suite 不低于 4 个百分点；同时本机官方
baseline 必须和官方发布表格每套相差不超过 3 个百分点，否则先判环境复现失败，不能评价 Enactive。

`openpi-pi05-libero` 在 `golden-path list` 中标为 `evaluation-pending`，表示 raw policy 合同已经实现，但完整
30k 四套评测尚未完成；只有真实 2000 episode 结果完成后才能标记 ready。model-input parity 与这项 policy评测仍是两项独立证据，不能互相替代。

同理，公开的 `Cosmos3-Nano-Policy-DROID` 目前也不能直接替换本页 base profile：现有 Enactive 转换器只转换 plain Cosmos3 transformer/VAE/tokenizer，没有转换 Policy-DROID 的 vision encoder 和 DROID
state/image preprocessing；强行运行会把任务错误写成 `camera_pose`。在这些合同补齐前，不把它标成
ready Golden Path。
