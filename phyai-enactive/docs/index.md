# Enactive 文档

Enactive 是面向具身智能的统一训练、推理与评估框架。`enactive/` 代码按六个物理包域组织：`core`、`data`、`modeling`、`training`、`runtime` 与 `evaluation`。文档按“能跑起来、理解结构、复现流程、扩展模块”四条线组织。

## 全局系统与代码包域总览

```mermaid
flowchart LR
    CFG["配置四件套\nmodel / data / runtime / accelerate\n(enactive/core/config)"]
    DATA["数据主链\nAdapter -> Canonical Sample -> Collator\n(enactive/data)"]
    MODEL["模型主链\nEnactiveBase: Understander + Generator\n(enactive/modeling)"]
    TRAIN["统一训练\nVLACoTrainer (SFT / DAgger / Online RL)\n(enactive/training)"]
    CKPT["Checkpoint 合同\nWeights + Config + Norm/Prompt Sidecars\n(enactive/core/checkpoint)"]
    RT["在线推理与闭环\n统一 /act 服务 + High Policy + 仿真/真机\n(enactive/runtime)"]
    EVAL["递进评估与诊断\n训练诊断 -> Open-Loop -> Closed-Loop\n(enactive/evaluation)"]

    CFG --> DATA
    CFG --> MODEL
    CFG --> TRAIN
    DATA --> TRAIN
    MODEL --> TRAIN
    TRAIN --> CKPT
    CKPT --> RT
    CKPT --> EVAL
    RT --> EVAL
```

*上图概括 Enactive 六大代码包域的主数据流：所有训练与在线部署共享同一份 Checkpoint 合同，模型家族不复制第二套 Trainer 或推理服务。更细的在线 `/act` 与双流模型关系见[架构设计](./architecture/index.md)。*

## 按目标选择入口

| 顺序 | 文档 | 读完应该知道什么 |
|---|---|---|
| 1 | [快速开始](./quickstart.md) | 如何准备环境、检查默认配置、启动一次训练和评估 |
| 2 | [配置体系](./configuration/index.md) | 项目如何用 model/data/runtime/accelerate 和在线配置组织运行 |
| 3 | [CLI 参考](./cli.md) | 如何查询 `enactive` 的配置、训练、评估、online 和专项命令 |
| 4 | [公开模型](./golden_path.md) · [安装自检](./model_composition.md) | 真实第三方权重转换与 parity 状态，以及无 GPU 环境自检 |
| 5 | [架构设计](./architecture/index.md) | Base、understander/generator、模型输入输出合同与 High/Low Policy 如何组成一条主链 |
| 6 | [模型架构](./architecture/models/index.md) | [配置与完整外部模型的对应表](./architecture/models/index.md#external-model-correspondence)，以及四种运行时架构与 `tiny` 诊断边界 |
| 7 | [通用能力与组件](./architecture/components/index.md) | VLM backend、memory、state、action head 和 tokenizer 如何按 scope 接入模型 |
| 8 | [模型输入、动作与上下文](./action_context/index.md) | 视觉、state、action、Token、Prompt 和 Summary 如何从统一 sample 进入模型 |
| 9 | [数据体系](./data/index.md) | `adapter + path`、runtime objectives、全遍历 epoch、post-transform stats 与[跨数据源装载实测](./experiments/sft-input-pipeline-2026-11-28.md) |
| 10 | [训练与评估](./training/index.md) | 训练、诊断、open-loop、closed-loop、在线 RL/RLT 及对应[π₀.₅ 实测依据](./experiments/pi05-manufacet-2026-11-28/index.md)与[RLT 耗时分解](./experiments/stage2-rlt-speed-breakdown-2026-11-13/index.md) |
| 11 | [仿真与闭环数据](./closed_loop/index.md) | simulator client、canonical server 和 DAgger 的边界 |
| 12 | [开发指南](./development/index.md) | 新增模块时如何保持模型、数据、训练、simulator 解耦 |

## 当前稳定口径

| 主题 | 当前口径 |
|---|---|
| 默认入口 | 优先使用 `enactive` CLI；直接调用 `scripts/` 仍保留给调试和自动化脚本 |
| 默认训练数据 | `upload-all-h16`，对应 upload pose-only 数据的 Horizon16 训练配置 |
| 默认模型 | layerwise action-flow + Qwen-VL + video_vit/history memory + gen state |
| action 语义 | 训练前统一到 post-transform / canonical action 口径，再生成 norm stats 和 action token |
| 评估顺序 | 先 eval trained data 检查 action 分布，再跑 policy server / Habitat closed-loop |
| 实测依据归属 | 实测数据与图表作为对应领域章节的补充说明挂载在所属目录（如数据体系、Pi0.5 微调、RLT、分布式训练）下；排版与组织规范见[文档组织与视觉规范](./development/documentation.md) |

## 本地启动文档

```bash
cd <repo>
uv run --only-group docs python docs/serve.py serve --port 8000
```

生成静态站点：

```bash
uv run --only-group docs python docs/serve.py build --strict
```

输出目录是 `outputs/docs/site/`。
