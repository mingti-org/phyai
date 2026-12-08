# tools/openpi 目录说明

这里放 OpenPI 兼容、checkpoint 转换和对齐验证工具，不属于模型可解释性分析。

## 文件

| 文件 | 用途 |
|---|---|
| `pi05_mapper.py` | OpenPI pi0.5 权重 key 到 Enactive state_dict key 的映射 helper |
| `convert_openpi_pi05_to_policy.py` | 将 OpenPI pi0.5 PyTorch checkpoint 转成 portable policy `save_pretrained` checkpoint |
| `convert_openpi_fast_to_policy.py` | 将官方 π₀-FAST Orbax 参数直接导入 `model_type=understander`，保留 SentencePiece 动作词表与来源 Token 合同 |
| `check_openpi_pi05_mapping.py` | 检查 OpenPI pi0.5 权重 key 到 Enactive state_dict key 的映射与加载情况 |
| `make_pi05_e2e_fixture.py` | 生成固定图像/token/state/noise model input |
| `prepare_libero_pi05_input.py` | 从 Physical Intelligence 官方 LIBERO Data Studio 行生成真实图像/token model input |
| `run_openpi_pi05_e2e.py` | 只在 OpenPI 环境运行 reference checkpoint |
| `run_enactive_pi05_e2e.py` | 只在 Enactive 环境运行转换后的 LayerwiseModel checkpoint |
| `check_openpi_pi05_real_checkpoint_parity.py` | 只读取两侧 action 文件并生成 parity 报告 |
| `download_openpi_gcs_checkpoint.py` | 从公开 GCS object root 下载 OpenPI checkpoint 文件 |
| `make_openpi_aria2_input.py` | 从 GCS manifest 生成 aria2 输入文件，便于断点续传 |
| `download_openpi_libero.py` | 下载并校验固定 revision 的 LIBERO parquet、tokenizer 和 normalization 资产 |
| `make_libero_pi05_training_fixture.py` | 从本地 parquet 生成带 action/noise/time 的单步训练 fixture |
| `run_openpi_pi05_train_step.py` | 编排官方 JAX 与 Enactive 单步训练对照 |
| `run_openpi_pi05_lockstep.py` | 编排官方 JAX 与 Enactive FSDP 连续多步对照 |
| `run_enactive_pi05_fsdp_trainer_lockstep.py` | 使用正式 Trainer 与只读回调记录 FSDP 参数、梯度、更新和 EMA 对齐证据 |
| `check_openpi_pi05_train_step_parity.py` | 比较单步 loss、grad、AdamW update 和 EMA |
| `check_openpi_pi05_lockstep.py` | 比较连续里程碑和首个发散 step |
| `pi05_ci_golden.py` | 编排 GPU 双端对照或单端回放，导出和校验紧凑证据 |

## 公开 CLI

普通用户从仓库根目录使用 `enactive openpi`，不需要记住本目录脚本名：

π₀-FAST 使用独立的格式导入命令，不需要先经过 OpenPI 的 PyTorch 转换器：

```bash
uv sync --group checkpoint-import
enactive openpi download pi0-fast-base --output-dir outputs/openpi/pi0_fast_base
enactive openpi convert-fast \
  --openpi-checkpoint outputs/openpi/pi0_fast_base \
  --policy-tokenizer /path/to/paligemma_tokenizer.model \
  --action-dim 32 --action-horizon 32 \
  --output-dir outputs/openpi/policy_fast_init
```

该命令使用 CPU Orbax 读取和张量映射；正式模型运行不 import OpenPI/JAX。
只有同时提供真实 `--normalization-json`（或显式 `--asset-id`）和 `--policy-input-json` 时才发布
`converted_policy`；都不提供时发布初始化资产，缺一报错。H/D 和机器人输入合同不从权重猜测。
可选 `--processor-path` 提供 processor 资产。完整参数与导入边界见
[`understander` 家族文档](../../docs/architecture/models/understander.md#official-fast-import)。
每次转换校验完整参数覆盖、shape 与 strict load；重排逐元素证据来自 fixture 测试。
这些检查不意味着官方 JAX 与 HF BF16 完整前向逐位相等，也不代表完整真机 parity。
输出目录必须不存在或为空，非空目录会在读取权重/写入前拒绝。导入 FAST codec 保存
`clip_input=false` 并在继续训练时恢复；普通初始化仍默认裁剪输入。
导入后微调仍用统一 `understander` 与 `autoregressive-action-fast` Runtime，但必须加
`--set runtime.prompt_path=scripts/configs/prompts/action_token_state_instruction.py`，让模型生成完整
Action 前缀；不能复用已经预置 `Action: ` 的默认 pi0.5 Prompt。H/D 与 state prompt width 跟随
导入 checkpoint；无需另建 Runtime preset。

pi0.5 的既有转换与 reference parity 入口为：

```bash
enactive openpi download pi05-libero --output-dir outputs/openpi/pi05_libero_jax
enactive openpi convert \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --output-dir outputs/openpi/policy_pi05_libero \
  --action-horizon 10 \
  --no-discrete-state-input \
  --normalization-json /path/to/pi05_libero_pytorch/physical-intelligence/libero/norm_stats.json \
  --policy-tokenizer datasets/openpi/paligemma_tokenizer.model
enactive openpi parity \
  --openpi-root /path/to/openpi \
  --openpi-checkpoint /path/to/pi05_libero_pytorch \
  --enactive-checkpoint outputs/openpi/policy_pi05_libero \
  --workspace outputs/openpi/policy_pi05_libero/parity
```

官方 GCS checkpoint 是 JAX/Orbax；pi0.5 的 `convert` 接收的是先用 OpenPI 官方脚本生成的 PyTorch
checkpoint。parity 不创建混合 Python：OpenPI runner 不 import `enactive`，Enactive runner 不 import
`openpi`，comparator 不加载任何模型。完整步骤和覆盖边界见 `docs/golden_path.md`。
RPent 发布的 PyTorch checkpoint 没有 OpenPI `config.json`，因此必须显式选择
`--action-horizon 10 --no-discrete-state-input`。转换器只自动检测 checkpoint-local 的嵌套
`norm_stats.json` 和 tokenizer；仓库全局 LIBERO 资产不会被静默选中。源 checkpoint 没有 tokenizer 时
必须显式传 `--policy-tokenizer`，转换结果仍发布为 checkpoint-local policy sidecar。
`enactive openpi convert` 是纯 CPU 格式转换，命令会为子进程隐藏 GPU，避免可选 DeepSpeed 安装在
转换期间探测 CUDA toolkit；它不要求 `nvcc`，也不会改变当前 shell 或训练进程的 CUDA 环境。

The Trainer-based runner instantiates `VLACoTrainer` directly. Its `LockstepObserver`
records raw gradients at `on_backward_end` and updated parameters/EMA at
`on_update_end`; the reported gradient norm comes from the Trainer's single clipping
operation. The observer retains the fixture, milestone NPZ, metrics JSONL and per-step
acknowledgement formats without changing weights, gradients, EMA or random state.
Reports from the former runner, which clipped gradients once more in its Trainer
subclass, require a new run before claiming numerical equivalence with this path.

正式 lockstep 至少运行 20 步、global batch 256，并保留 step 1/10/20。官方 runner 会在 workspace 的
`official/fixture_contracts.json` 和 `official/fixture_samples.npz` 中保存每步输入 tensor 的结构、完整哈希和
固定 32 个位置的数值。CI 只使用 LIBERO H10 的 `sdpa` golden。其 Model 别名 `pi05-openpi` 对应
`scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state.yaml`。这份 YAML 选择 `scaled_dot_product / torch_sdpa` MoT 和 Flax tanh-GELU，归档运行记录的训练执行方式是 `split`。
常规训练别名 `pi05` 同样使用 SDPA MoT，搭配 PyTorch tanh-GELU 和 Triton GLU。CPU 校验 golden 所用模型、数据、Runtime 和 FSDP 四份配置的 SHA-256，
并按归档的官方 JAX 轨迹和容差重算标量检查。导出和校验命令默认选择 `sdpa`，也可显式传 `--profile sdpa`。

```bash
.venv/bin/python -m tools.openpi.pi05_ci_golden export \
  --workspace outputs/analysis/openpi_pi05_sdpa_lockstep_20 \
  --output-dir outputs/analysis/openpi_pi05_sdpa_golden
.venv/bin/python -m tools.openpi.pi05_ci_golden check
```

`check` 默认读取 `tools/ci/fixtures/openpi_pi05_sdpa_lockstep_v1/`。要检查刚导出的证据，传
`--golden-dir outputs/analysis/openpi_pi05_sdpa_golden`。确认要更新仓内 golden 时，从通过对比的双端运行执行
`export --workspace <lockstep> --replace`。导出器会核对 Enactive 实际记录的算子和训练执行方式。
已有的 SDPA manifest 显式记录了 `profile` 和历史 `mot_attention_implementation`，可据此验证原始轨迹。

GPU 回放用已保存的初始权重和官方完整输入训练当前 Enactive，再与该次官方 JAX 结果对比。

```bash
.venv/bin/python -m tools.openpi.pi05_ci_golden verify-gpu \
  --workspace outputs/ci/openpi-replay \
  --enactive-gpus 0,1,2,3 \
  --replay-baseline /path/to/passed-live-run/sdpa
```

用 `verify-gpu --execution-mode sequential --keep-fixtures` 运行双端并保留完整输入。
验收通过后，将该 run 的 `sdpa/` 子目录作为回放基准。回放读取其中配对的 `init_checkpoint/`、
`lockstep/official/` 和 `lockstep/exchange/`，逐步核对输入哈希，并将本次 SDPA 结果写入新的 workspace。
用法和仓库变量见 [CI 文档](../../docs/development/ci.md)。

当前 operator 配置使用 `model.operators.<operator>.{numerics,backend}` 两段式选择。SDPA manifest 中的
`operator_value_naming_migration` 保留 `original_configs`、`original_identity` 和名称映射。
`gelu_glu_split_migration` 记录 GELU/GLU 拆分前的配置哈希，两次迁移均沿用原运行的指标和张量证据。
PyTorch tanh/erf GELU 分别使用
`tanh / torch_gelu`、`erf / torch_gelu`；编译后端使用对应算子的 `torch_compile` backend，
完整映射见[可选值命名](../../docs/configuration/index.md#operator-value-naming)。旧 checkpoint 使用
`python -m tools.checkpoint.migrate_artifact_schema SOURCE OUTPUT --model-family layerwise --rename-operator-values`
显式迁移；该选项包含字段改名和 MLP 算子拆分，不改权重或算术。若还缺少视觉 attention 版本则使用
`--migrate-vision-attention`。运行时不会把旧算子值作为别名接受。

GELU 与 GLU 分别保存在 `operators.gelu`、`operators.glu`。旧字段和旧合并 selector 的 checkpoint 可以用
`--split-mlp-operators` 显式迁移；完整映射见 [MLP 算子拆分](../../docs/configuration/index.md#gelu-glu-operators)。
严格 OpenPI golden 使用 `flax_tanh / torch_eager` 和 `activation_product / torch_eager`。
PaliGemma 的三种 GELU 均可独立搭配 eager 或 compile 的 `activation_product` GLU；
编译保留所选 GELU 和投影模块，SigLIP 的非 gated MLP 仅受 GELU 选择影响。

需要把官方 LIBERO 真实图像和真实 PaliGemma token 纳入 parity 时，先在 OpenPI 环境准备输入：

```bash
/path/to/openpi/.venv/bin/python tools/openpi/prepare_libero_pi05_input.py \
  --output outputs/openpi/libero-row-0/model_input.npz \
  --tokenizer-model /path/to/paligemma_tokenizer.model \
  --row-index 0 \
  --action-horizon 50 \
  --discrete-state-input

enactive openpi parity \
  --openpi-root /path/to/openpi \
  --openpi-checkpoint /path/to/pi05_base_pytorch \
  --enactive-checkpoint outputs/openpi/enactive_pi05_base \
  --input outputs/openpi/libero-row-0/model_input.npz \
  --workspace outputs/openpi/libero-row-0/parity
```

脚本默认从 `physical-intelligence/libero` 的 Data Studio 和固定 revision 的 `meta/tasks.jsonl` 读取样本；
NPZ 会记录 dataset revision、split、row/task/frame index、prompt 和两张源图的 SHA-256。固定 OpenPI
revision 的 `pi05_libero` 显式设置 `pi05=True, discrete_state_input=False`：指令不包含状态，动作专家也不添加
连续状态 Token；输入字典保留 `state` 不代表模型使用它。准备该 checkpoint 的输入时不要传
`--discrete-state-input`，并把 `--action-horizon` 设为 10。需要状态的随机学习实验应显式选择
`openpi_pi05_state_instruction.py` 并指定有效状态维度；这个配方与原 `pi05_libero` 的输入合同不同。

## 底层命令

下面的路径都用环境变量表示，避免把个人机器路径写进文档。先在仓库根目录设置：

```bash
export ENACTIVE_ROOT="$(pwd)"
export OPENPI_CHECKPOINT="/path/to/openpi/pi05_libero_pytorch"
export ENACTIVE_PI05_OUTPUT="outputs/openpi/policy_pi05_libero"
```

转换 OpenPI pi0.5 checkpoint：

```bash
PYTHONPATH="$ENACTIVE_ROOT" .venv/bin/python \
  tools/openpi/convert_openpi_pi05_to_policy.py \
  --openpi-checkpoint "$OPENPI_CHECKPOINT" \
  --output-dir "$ENACTIVE_PI05_OUTPUT" \
  --no-discrete-state-input
```

检查转换后的 Enactive checkpoint 和 OpenPI 原 checkpoint 是否对齐，推荐直接使用上面的公开 CLI。它按顺序
生成以下可审计产物：

```text
parity/
├── model_input.npz
├── openpi_actions.npz
├── openpi_run.json
├── enactive_actions.npz
├── enactive_run.json
└── parity.json
```

`model_input.npz` 是数据文件，不包含可执行代码。它固定三路图像张量、token ids/mask、state 和初始
noise，使两个解释器执行同一条模型输入/ODE 轨迹。公开 CLI 默认使用 `atol=rtol=1e-5` 的 float32
容差并单独记录 `exact`；传 `--atol 0 --rtol 0` 可要求 bitwise。LIBERO checkpoint 的 state
normalization 和 7D action postprocess 仍不在这个合同内。
