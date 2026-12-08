# tools/dreamzero — DreamZero 数值对齐测试指南

enactive-native DreamZero 是按 Enactive `understander` / `generator` 边界内化的 DreamZero 实现。验收标准：**同一份输入 → enactive-native 和开源参考的 `normalized_action` bitwise 完全一致**（关掉 `torch.compile` 时 max-abs = 0；开启时 < 0.1，差异完全来自编译路径选择）。

本目录放环境装配、权重下载、ground truth 采集和数值对齐验证工具。

## 0. 前置条件

| 条件 | 说明 |
|---|---|
| NVIDIA GPU | H20 / H100 / A100（需要 ≥ 46 GB VRAM 加载 22.9B 模型，单卡即可） |
| 磁盘 | ~120 GB（Wan2.1 77G + DreamZero-DROID 43G） |
| Python 3.11 | dreamzero venv 需要；Enactive 主 env 用 Python 3.10 |
| 开源代码 checkout | `git clone https://github.com/dreamzero0/dreamzero` 到某个目录 |

## 1. 设置环境变量

在仓库根目录，**每次新终端都要 export**（没有默认值，脚本会 fail-fast）：

```bash
cd /path/to/Enactive

export DREAMZERO_REPO="/path/to/dreamzero"            # 开源 checkout
export DREAMZERO_VENV="/path/to/venv/dreamzero"        # 独立 venv（将创建）
export DREAMZERO_MODELS="/path/to/models"              # 权重落盘目录
```

## 2. 创建独立 dreamzero venv

```bash
bash tools/dreamzero/setup_dreamzero_venv.sh
```

脚本做三件事：
1. 用 `uv python find 3.11` 找 Python 3.11（没有会自动 `uv python install 3.11`）
2. 创建 venv → pip install dreamzero 核心依赖（跳过 tensorrt / nvidia-modelopt 等 GB200-only 包）
3. editable install 开源 dreamzero reference stack（仅用于 parity / dump reference intermediates）

完成后验证：

```bash
$DREAMZERO_VENV/bin/python -c "import groot.vla.model.n1_5.sim_policy; print('reference stack OK')"
```

## 3. 下载权重

共 3 个仓库、~120 GB：

| 仓库 | 大小 | 用途 |
|---|---|---|
| `GEAR-Dreams/DreamZero-DROID` | 43 GB | DROID fine-tune checkpoint（10 分片） |
| `Wan-AI/Wan2.1-I2V-14B-480P` | 77 GB | Wan2.1 understander（7 DiT 分片 + T5 + CLIP + VAE + tokenizer） |
| `google/umt5-xxl` | ~10 GB | T5 tokenizer（也可用 Wan2.1 自带的子目录） |

```bash
bash tools/dreamzero/download_dreamzero_weights.sh
```

> **网络说明**：脚本支持 `HF_PROXY`（走代理）和 `HF_ENDPOINT`（走 hf-mirror.com 国内镜像）。大文件用 `aria2c` 多线程 + sha256 校验更稳——脚本内部已做。下载完后建议手动校验：
>
> ```bash
> # sha256 校验示例
> sha256sum $DREAMZERO_MODELS/Wan2.1-I2V-14B-480P/models_t5_umt5-xxl-enc-bf16.pth
> # 期望：7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d
> ```

Wan2.1 仓库里的 tokenizer 子目录（`google/umt5-xxl/` 和 `xlm-roberta-large/`）也要下，不在脚本默认列表里的可手动补：

```bash
mkdir -p $DREAMZERO_MODELS/Wan2.1-I2V-14B-480P/google/umt5-xxl
# 下载 special_tokens_map.json / spiece.model / tokenizer.json / tokenizer_config.json
```

## 4. 跑开源 ground truth

用 dreamzero venv 跑一次开源 GrootSimPolicy 推理，dump 合成输入 + 输出：

```bash
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
export HF_HUB_OFFLINE=1
export DREAMZERO_DISABLE_COMPILE=1   # 关掉 torch.compile，确保确定性

$DREAMZERO_VENV/bin/python -u tools/dreamzero/run_reference_inference.py \
    --model-path $DREAMZERO_MODELS/DreamZero-DROID \
    --out-dir outputs/dreamzero_compare/reference \
    --seed 0
```

> 首次跑约 2 分钟（加载 22.9B 模型 + 推理 ~16s）。输出文件：
>
> ```
> outputs/dreamzero_compare/reference/
> ├── action_pred.npy             # (24, 8) 最终 action（unapply 后）
> ├── normalized_action.npy       # (1, 24, 32) 模型直出（parity 对比用）
> ├── normalized_input.npz        # 喂进模型的 normalized 输入
> ├── inputs.npz / inputs_text.json  # 原始合成观测
> ├── video_pred.pt               # 视频预测 latent
> └── manifest.json               # 元信息
> ```

## 5. enactive-native 数值对齐测试

用 Enactive 主 uv env 跑同输入对比：

```bash
export DREAMZERO_DISABLE_COMPILE=1

uv run python -u tools/dreamzero/check_dreamzero_droid_parity.py \
    --ref-dir outputs/dreamzero_compare/reference \
    --model-path output/policy-generator-droid \
    --out-dir outputs/dreamzero_compare/enactive \
    --dtype bfloat16 \
    --threshold 1e-3
```

预期输出：

```
[parity] ===== RESULT =====
[parity] max-abs diff : 0.000000e+00  (threshold 1e-03)
[parity] mean-abs diff: 0.000000e+00
[parity] cosine sim   : 1.000000
[parity] verdict      : PASS ✓
```

> **关键**：`DREAMZERO_DISABLE_COMPILE=1` 必须两侧都设。开启 `torch.compile` 时，Enactive uv env (transformers 4.57) 和 dreamzero venv (transformers 4.51) 的 Dynamo 编译路径不同，会导致 VAE encode 阶段 ~1e-2 量级差异（在 diffusion 多步中累积到 ~7e-2）。这**不是**模型或权重错误，是编译器选择不同 cublas kernel 的精度差。

## 6. 逐层中间值诊断（可选）

如果 step 5 报 FAIL，需要定位差异源。先两侧各 dump 中间值：

```bash
# 开源 reference
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
export DREAMZERO_DISABLE_COMPILE=1

$DREAMZERO_VENV/bin/python -u tools/dreamzero/dump_layer_intermediates.py \
    --variant ref \
    --model-path $DREAMZERO_MODELS/DreamZero-DROID \
    --out-dir outputs/dreamzero_compare/ref_intermediates \
    --seed 0

# enactive-native
uv run python -u tools/dreamzero/dump_layer_intermediates.py \
    --variant enactive \
    --model-path output/policy-generator-droid \
    --ref-inputs outputs/dreamzero_compare/reference/normalized_input.npz \
    --out-dir outputs/dreamzero_compare/enactive_intermediates \
    --seed 0 --dtype bfloat16
```

对比所有中间值：

```bash
uv run python -u tools/dreamzero/diff_intermediate_dump.py \
    --ref-dir outputs/dreamzero_compare/ref_intermediates \
    --enactive-dir outputs/dreamzero_compare/enactive_intermediates \
    --threshold 1e-3
```

输出示例：

```
=== encode_prompt ===
  encode_prompt[0]/prompt_emb: max-abs=0.000e+00  ✓
  encode_prompt[1]/prompt_emb: max-abs=0.000e+00  ✓

=== encode_image ===
  encode_image/clip_feas:  max-abs=0.000e+00  ✓
  encode_image/image_out:  max-abs=1.562e-02  ✗  ← torch.compile 差异源

=== scheduler_step ===
  scheduler_step[0]/sample_in:     max-abs=0.000e+00  ✓  (起始一致)
  scheduler_step[0]/model_output:  max-abs=2.8e-01    ✗  (DiT 放大)
```

中间值 dump 包含：`encode_prompt` × 2（positive + negative）、`encode_image`（clip + vae）、`generate_noise` × 2（obs + action）、`scheduler_step` × 32（每步 model_output + sample_in + prev_sample）。第一个出现 ✗ 的位置就是差异源。

## 7. 文件清单

| 文件 | 用途 |
|---|---|
| `setup_dreamzero_venv.sh` | 创建独立 venv，装开源 dreamzero + 依赖 |
| `download_dreamzero_weights.sh` | 下载 DreamZero-DROID + Wan2.1 + umt5-xxl 权重 |
| `run_reference_inference.py` | 开源 GrootSimPolicy 推理，dump ground truth |
| `check_dreamzero_droid_parity.py` | enactive-native vs 开源，报 max-abs / cosine / PASS or FAIL |
| `check_dreamzero_droid_e2e_parity.py` | enactive-native DreamZero model runtime 端到端 parity（raw obs → action） |
| `check_transform_parity.py` | enactive-native DreamZero input normalization vs 开源 normalized_input element-wise 验证 |
| `convert_checkpoint.py` | open-source 散落多目录权重 → 单目录自包含 checkpoint |
| `dump_layer_intermediates.py` | dump 逐层中间值（encode_prompt / image / noise / scheduler_step） |
| `diff_intermediate_dump.py` | 对比两份中间值 dump，逐 tensor 报差异 |

## 8. 常见问题

### Q: `LocalEntryNotFoundError: An error happened while trying to locate the file on the Hub`

A: 模型加载时会 fallback 到 `hf_hub_download` 拉 Wan2.1 权重。`run_reference_inference.py` 已经 monkey-patch 了 `hf_download` / `hf_hub_download` / `AutoTokenizer.from_pretrained` 把请求重定向到本地 `$DREAMZERO_MODELS/Wan2.1-I2V-14B-480P/`。确认：
- `$DREAMZERO_MODELS` 已 export
- 权重完整（`sha256sum` 校验通过）
- Wan2.1 子目录 `google/umt5-xxl/` 和 `xlm-roberta-large/` 里有 tokenizer 文件

### Q: parity FAIL 但 cosine sim > 0.999

A: 几乎肯定是 `torch.compile` 差异。确认两侧都设了 `DREAMZERO_DISABLE_COMPILE=1`。

### Q: 开 `torch.compile` 想要 max-abs < 1e-3

A: 只有在两侧 Python 版本 + transformers 版本 + torch 版本完全一致时才可能。当前 Enactive uv env (py3.10 + transformers 4.57) 和 dreamzero venv (py3.11 + transformers 4.51) 的 Dynamo 编译路径不同，VAE encode kernel 选择不一致。解决方案：将两者统一到同一个 env，或接受 eager mode（关 compile）的 bitwise 对齐作为 acceptance。

### Q: `PytorchStreamReader failed reading zip archive: failed finding central directory`

A: `.pth` 文件损坏（末尾缺失 EOCD 标记）。通常是 `aria2c` 多线程下载 + NFS write buffer 未 flush 导致。用 `sha256sum` 校验，不对就重下。单线程 `wget -c` 或浏览器下载更稳。

### Q: 首次推理 ~130s，后续 ~16s

A: 首次包含 `torch.compile` 编译开销（关掉后首次也只 ~16s）。22.9B 模型推理本身 8 step diffusion 约 8s。
