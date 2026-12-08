# 快速开始

本文只写从安装到第一次闭环评估的最短可执行路径。先理解 model/data/runtime/accelerate 为什么分开时看[配置体系](./configuration/index.md)，命令参数和专项流程见[CLI 参考](./cli.md)，模型结构见[架构设计](./architecture/index.md)。

新人和常规实验优先使用 `enactive` CLI。`scripts/` 下的 Python/shell 入口仍保留给调试、tmux/watchdog、多机自动化和历史命令兼容，但不作为 quickstart 的主路径。

## Clone 与安装

```bash
git clone https://github.com/mingti-org/phyai.git
cd phyai/phyai-enactive
uv sync --locked
```

该命令安装 CPU 可用的公共模型运行时。按任务指南用 `python scripts/fetch_deps.py` 获取所需 benchmark 或 RLinf 源码。
训练需要额外安装训练组。

```bash
uv sync --group train
```

真实 GPU 推理使用 `uv sync --group inference`，完整评测使用 `uv sync --group eval`。三个 GPU 路径共享 `gpu-model` dependency group，因此都会安装默认 Qwen3-VL backend 所需的 FlashAttention 2。

仅作为远端导航客户端使用的 checkout 可用 `uv sync --only-group navigation-client`，再通过
`.venv/bin/python -m cli online client --help` 查看入口。该组包含 Dashboard 和 H.264 视频依赖，
模型推理由连接的 policy server 提供。

EVTBench 客户端使用 CPython 3.10 和 `evtbench` 组。首次安装先准备固定版本的原生源码，再执行 `uv sync --locked --group evtbench`。安装后运行 `enactive doctor --evtbench` 检查 Bullet 与 NumPy 绑定。[EVTBench 安装与诊断](closed_loop/evtbench.md)

基础安装和导航客户端使用 `opencv-python-headless` 提供 `cv2`，支持图像处理和视频输出。
旧环境若同时装过桌面版和无头版，升级时在原有 `uv sync` 参数后加上
`--reinstall-package opencv-python-headless`，恢复两版共用的 `cv2` 文件。

`uv sync` 默认会创建 `.venv`、安装基础依赖并 editable 安装根项目，同时生成`.venv/bin/enactive`；不需要再执行 `uv pip install .`。激活后直接使用：

```bash
source .venv/bin/activate
enactive --help
```

不激活环境时使用：

```bash
uv run enactive --help
```

需要所有可选开发、评估和训练依赖时再执行：

```bash
python scripts/fetch_deps.py rlinf
uv sync --all-groups
```

## 启动文档

```bash
uv run --only-group docs python docs/serve.py serve --port 8000
```

浏览器打开 `http://127.0.0.1:8000`。静态构建：

```bash
uv run --only-group docs python docs/serve.py build
```

## 检查默认训练配置

当前默认训练入口使用：

| 类型 | 默认 preset |
|------|-------------|
| 模型 | `layerwise-qwen3-vl-action-video-vit-gen` |
| 数据 | `upload-all-h16` |
| runtime | `mix-vlnbpe` |

先做环境和配置检查：

```bash
enactive doctor --train-default --gpu-profile safe
enactive config inspect --model default --data default --runtime default
enactive gpu --model default --profile safe
```

如果 `enactive` 命令没有安装，用：

```bash
.venv/bin/python -m cli doctor --train-default --gpu-profile safe
```

## 预览训练命令

先将 `INIT_CHECKPOINT` 设为与当前模型匹配的完整 Enactive checkpoint 目录。提交训练前，可用 `--dry-run` 检查权重与配置。

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --dry-run --print-cmd
```

确认 model/data/runtime/accelerate 都对后，再启动：

```bash
enactive train --init "$INIT_CHECKPOINT" --gpu-profile safe --print-cmd
```

未显式传 `--accelerate` 时，CLI 会根据 GPU 数选择 accelerate topology；模型 profile 只用于显存容量估计。首次跑新结构建议用 `safe`；确认不会 OOM 后再尝试 `balanced` 或 `aggressive`。

## 离线评估

训练到一个 checkpoint 后，先跑 open-loop：

```bash
enactive eval data output/<train_name>/checkpoint-XXXX \
  --batch \
  --gpus 8 \
  --samples 200 \
  --batch-size 4 \
  --workers 8 \
  --context-mix none=1.0 \
  --output outputs/eval/<eval_name>
```

重点看：

- `ADE` / `FDE`
- `Endpoint<20cm`
- `median length ratio`
- `sign_mismatch`

这些指标只能证明离线动作是否学到，不能替代 Habitat closed-loop。

## Habitat 闭环

open-loop 通过后再跑闭环。`enactive online habitat` 会托管启动 policy server 和本机 Habitat client：

```bash
enactive online habitat output/<train_name>/checkpoint-XXXX \
  --prompt scripts/configs/prompts/cot_10img.py \
  --gpus 0 \
  --base-port 9998 \
  --target 3 \
  --ids 70,76,89 \
  --out outputs/eval/<eval_name>_habitat
```

closed-loop 重点看：

- `SR@1m`
- `SPL@1m`
- `OS@1m`
- `NE`
- `OS@1m - SR@1m` gap

## 分析失败原因

如果指标不理想，不要只改 loss。先用 CLI 包装的工具入口列出可用分析脚本：

```bash
enactive tool list
enactive tool list --category model_interpretability
```

常见分析方向：

- action 长度分布和 canonical stats 是否一致；
- video_vit / geometry memory 是否真的被模型使用；
- attention / gradient / ablation 是否指向有效输入；
- Habitat snapshot/video 里是否存在撞墙、滑墙、stop 失败或方向反转。

## 后续入口

| 目标 | 文档 |
|---|---|
| 理解 model/data/runtime/accelerate 和在线配置如何组合 | [配置体系](./configuration/index.md) |
| 查某个命令、参数或专项流程 | [CLI 参考](./cli.md) |
| console script、wheel 或 tiny model 无法运行 | [安装自检](./model_composition.md) |
| 下载并验证真实公开权重 | [公开模型](./golden_path.md) |
| 用自己的关节数据微调 Pi0.5 | [Pi0.5 微调](./training/pi05_finetuning.md) |
| 在 GPU 机器和机器人之间部署 checkpoint | [在线部署](./closed_loop/deployment.md) |
| 组合 VLM backend、memory、state 或 action head | [通用能力与组件](./architecture/components/index.md) |
