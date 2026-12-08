# Enactive

Enactive 是面向具身智能的统一训练、推理与评估框架，共享同一套数据、训练与评估流水线。模型运行时按四种架构选择：`layerwise`（通过 `generator_core=action_flow|video_action_flow` 切换生成器）、`conditioned`、`generator`、`understander`；结构说明见[模型架构](docs/architecture/models/index.md)，外部模型映射见[外部模型对应表](docs/architecture/models/index.md#external-model-correspondence)。旧来源名或旧架构名 checkpoint 使用 `enactive ckpt migrate-model-type <checkpoint>` 显式迁移（同步 `config.json` 与 `checkpoint_manifest.json`，保留权重）。

官方 π₀-FAST 和普通 PaliGemma 初始化共用 `understander-paligemma-native-und`。用 `enactive openpi convert-fast` 导入官方权重后，训练命令可使用别名 `pi0-fast`，搭配 `autoregressive-action-fast` Runtime 和 FAST Prompt。[官方 FAST 导入](docs/architecture/models/understander.md#official-fast-import) · [其他模型的 CLI 别名](docs/configuration/index.md#model-preset-aliases)

π₀.₅ 常规单帧训练选 `pi05`，需要多帧视觉历史时选 `pi05-video-vit`。OpenPI LIBERO H10 的 20 步 CI 使用 `pi05-openpi`，RLinf 数值对照使用 `pi05-rlinf`。[四份模型配置与历史 H50/RTC 复现命令](docs/training/pi05_finetuning.md)

本目录从 `mingti-org/Enactive` 的 `3ef594ad` 迁入。操控 harness 的启动命令见 [Codex Harness](docs/architecture/harness_vla.md)。以下命令都在本目录运行，使用独立的 `.venv` 和 `uv.lock`。

## Clone 与安装

```bash
git clone https://github.com/mingti-org/phyai.git
cd phyai/phyai-enactive
uv sync --locked
```

`uv sync` 安装 CPU 可用的公共模型运行时。需要训练或 GPU Golden Path 时再安装 CUDA/训练组件：

```bash
uv sync --group train
```

基础安装和 `enactive doctor smoke` 只需要 Enactive 源码。模拟器和在线 RL 按任务下载外部仓库；[dependencies.toml](dependencies.toml) 记录各仓库的 URL、目标路径及固定提交。下载工具需要 Git，以及 Python 3.11+ 或装有 `tomli` 的 Python 3.10。以下命令任选所需的一条。

```bash
python scripts/fetch_deps.py libero           # LIBERO 操控评测
python scripts/fetch_deps.py habitat          # Habitat 导航闭环
python scripts/fetch_deps.py rlinf navbench   # 使用 UE 后端的在线 RL
```

其他可选依赖为 `evtbench`、`hm3d`、`ovon`、`insight`。重复执行会复用已检出的固定版本。如遇版本不符或本地改动，脚本会报告对应路径，保留现有文件。可运行 `python scripts/fetch_deps.py --check libero` 核对本地版本。
参见 [Habitat 闭环](docs/training/habitat_eval.md)和[在线 RL](docs/training/online_rl.md)。

`uv sync` 会完成三件事：创建 `.venv`、安装基础依赖、把仓库根项目以 editable
方式安装进 `.venv`。根项目安装时会根据 `pyproject.toml` 自动生成
`.venv/bin/enactive`，因此正常流程**不需要**再执行 `uv pip install .`。

激活环境后直接使用：

```bash
source .venv/bin/activate
enactive --help
```

不激活环境也可以：

```bash
uv run enactive --help
```

需要文档、测试、RL 等全部可选依赖的开发环境时再使用：

```bash
python scripts/fetch_deps.py rlinf
uv sync --all-groups
```

只有旧 `.venv` 没有生成 `enactive`，或修改了 `[project.scripts]` 后需要立即重装入口时，
才运行下面的修复命令：

```bash
uv pip install --no-deps -e .
```

`flash-attn` 和 Ninja 位于共享的 `gpu-model` group，并由 `train`、`inference`、`eval` 自动包含；
因此训练使用 `uv sync --group train`，GPU 推理使用 `uv sync --group inference`，评测使用
`uv sync --group eval`。它们都不会进入普通 `uv sync`。仓库 CPU smoke 只安装
`inference-server`，不会在 CPU runner 构建 FlashAttention。

如果 console script、wheel 资产或模型加载看起来异常，可运行安装故障诊断：

```bash
enactive doctor smoke
```

它使用包内 tiny fixture 检查 checkpoint load 和 `get_action`，不是新人必须执行的 Quickstart，
也不代表真实导航性能。

## 快速开始

从[快速开始](docs/quickstart.md)开始阅读。它只写从安装到训练、评估的最短可执行路径；model/data/runtime/accelerate 和在线配置的职责见[配置体系](docs/configuration/index.md)，完整参数见[CLI 参考](docs/cli.md)。

模型组件发现、scope、兼容矩阵和 YAML 组合见[通用能力与组件](docs/architecture/components/index.md)；
安装诊断见[安装自检](docs/model_composition.md)。

第一次验证真实第三方 checkpoint 时，可运行公开 Cosmos3-Nano Golden Path：

```bash
enactive model golden-path setup --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path run --workspace outputs/golden-path/cosmos3-nano
enactive model golden-path verify --workspace outputs/golden-path/cosmos3-nano
```

它需要大容量磁盘和 NVIDIA GPU，不是安装必跑项；公开来源、固定 revision、产物和 OpenPI
支持边界见[公开模型](docs/golden_path.md)。

以 8×H800 训练 Pi0.5 关节位置模型为例（完整上下游说明见 [Pi0.5 微调](docs/training/pi05_finetuning.md#pi05-h800-fast-workflow)）：

1. 首次使用目标 Horizon 时，从官方 `pi05_base` 转换并校验起点权重：

```bash
USE_TF=0 enactive openpi convert \
  --openpi-checkpoint "$PI05_BASE_CHECKPOINT" \
  --policy-tokenizer <path/to/policy_tokenizer.model> \
  --output-dir outputs/init/pi05_base_h50 \
  --action-horizon 50 \
  --dtype float32
enactive ckpt validate outputs/init/pi05_base_h50
```

2. 校验配置并预览最终启动命令（不真正训练）：

```bash
enactive train pi05 scripts/configs/data/<your_data_config>.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate fsdp-limit-all-gathers-g8 \
  --init outputs/init/pi05_base_h50 \
  --dry-run --print-cmd \
  -o outputs/<run-name>
```

3. 确认无误后启动 8×H800 训练（`pi05-joint-bf16-diagnostics` 已内置 BF16 梯度归约、全局 batch 1088、12 workers 与诊断参数，无需额外 `--set`）：

```bash
OMP_NUM_THREADS=1 enactive train pi05 scripts/configs/data/<your_data_config>.yaml \
  --runtime pi05-joint-bf16-diagnostics \
  --accelerate fsdp-limit-all-gathers-g8 \
  --init outputs/init/pi05_base_h50 \
  -o outputs/<run-name>
```

4. 训练完成后先校验产物并跑离线开环评估：

```bash
enactive ckpt validate outputs/<run-name>
enactive eval data outputs/<run-name> \
  --action-chunking sync \
  --samples 64 \
  --output outputs/eval/<eval-name>
```

## 代码 Agent

如果使用 Codex、Claude Code 或其他代码 agent，可以先加载本仓库提供的项目操作指南。

根目录的 [`AGENTS.md`](AGENTS.md) 定义所有 agent 的通用执行、委派、验证和沟通规则；领域流程继续以 `agents/skills/` 为准。

项目 skill 的唯一维护源在 `agents/skills/<name>/SKILL.md`。安装脚本会把同一份 skill 分别拷到 Codex 或 Claude Code 的 harness 目录；如确有 agent 专属差异，才在 `agents/codex/<name>/` 或 `agents/claude/<name>/` 放 override。

下表列出 Enactive 专用技能。通用工具技能另外提供内核编写、性能分析和调试。

| Enactive 技能 | 何时使用 |
|---|---|
| `enactive-cli` | 查询公开命令，组合配置并检查实际启动参数 |
| `enactive-docs` | 审查公开合同，按 Diátaxis 组织文档，应用 SpaceX 字体与版式规范 |
| `enactive-engineering-principles` | 修改架构、Python 实现、模型和组件，检查配置与 checkpoint 的归属 |
| `enactive-training` | 启动或恢复训练，诊断异常，测量分布式吞吐和显存 |
| `enactive-training-compute` | 估算训练 FLOPs、访存和通信量，计算 MFU/HFU 与预期提速上限 |
| `enactive-eval` | 用固定样本比较 checkpoint，检查开闭环行为，修复或浏览评估产物 |
| `enactive-experiment-lessons` | 规划模型、数据和训练目标的对照实验与消融 |
| `enactive-kda` | 开发 CUDA/Triton 算子，检验数值对齐和性能 |

- Codex：安装到 `~/.codex/skills/`。

```bash
bash agents/install_codex_skill.sh
```

- Claude Code：默认安装到 user 级 `~/.claude/skills/`，重启会话后即可在 skill 列表里看到 `enactive-*` skill。

```bash
bash agents/install_claude_skill.sh
```

只想给当前仓库本地启用，加 `--project`，安装到 `<repo>/.claude/skills/`：

```bash
bash agents/install_claude_skill.sh --project
```

按需安装时传入技能名，例如 `bash agents/install_claude_skill.sh enactive-cli enactive-docs`。两个安装脚本也接受合并前的名字。首次迁移会在安装目录旁的 `skill-backups/` 保留原有副本和本地修改，`skills/` 中启用合并后的入口。

- 其他 agent：可直接读取 `agents/skills/<name>/SKILL.md` 中的内容。

## 文档

文档入口见 [docs/index.md](docs/index.md)。

本地预览文档网站：

```bash
cd <repo>
uv run --only-group docs python docs/serve.py serve --port 8000
```

文档服务默认监听 `0.0.0.0`。使用 VS Code Remote 时，打开转发端口：

```text
http://localhost:8000/
```

在云服务器上，如果安全组或防火墙已经放行 TCP `8000`，可以访问：

```text
http://<服务器公网 IP>:8000/
```

构建可部署的静态 HTML：

```bash
uv run --only-group docs python docs/serve.py build
```

构建结果输出到 `outputs/docs/site/`。

| 需求 | 文档 |
|------|----------|
| 运行项目 | [快速开始](docs/quickstart.md) |
| 使用统一 CLI 训练、评估和分析 | [CLI 参考](docs/cli.md) |
| 部署双臂 ARX X5 / AC One | [ARX 接入](docs/closed_loop/arx.md) |
| 理解模型、数据、训练、闭环设计 | [docs/index.md](docs/index.md) |
| 理解 Pi 或 Conditioned 模型内部结构 | [docs/architecture/models/index.md](docs/architecture/models/index.md) |
| 新增数据 backend 或模型 | [docs/development/index.md](docs/development/index.md) |
