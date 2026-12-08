# 开发指南

本章回答的不是“某个实验怎样启动”，而是“怎样在不复制主链的前提下给 Enactive 增加一种能力”。先确定扩展点，再修改它的 contract、唯一 registry、配置和测试；不要从训练脚本、server handler 或某个模型里临时加分支。

## 扩展点总览

| 需求 | 唯一实现位置 | 配置入口 | 教程 |
|---|---|---|---|
| 新模型家族 | `enactive/modeling/models/<family>/` | `scripts/configs/models/` | [新增模型](./add_model.md) |
| 新 VLM、视觉/几何记忆、动作头等通用能力 | `enactive/modeling/components/<kind>/` | model 或 runtime YAML，由组件 scope 决定 | [新增通用组件](./add_component.md) |
| 新 raw 数据 schema | `enactive/data/` | `scripts/configs/data/` | [新增数据 Adapter](./add_data.md) |
| 新 Prompt 与上下文排布 | `scripts/configs/prompts/` | runtime YAML 的 `prompt_path` | [新增 Prompt](./add_prompt.md) |
| 新导航或操作 High Policy | `enactive/runtime/inference/<task>/high_policy/` | `scripts/configs/high_policy/` | [新增 High Policy](./add_high_policy.md) |
| 新仿真器或真机 client | `enactive/runtime/simulator/` | `enactive online client --backend` | [新增仿真后端](./add_simulator.md) |
| 新用户命令 | `cli/commands/` | CLI 参数或已有 YAML | [新增 CLI 命令](./add_cli.md) |

如果只是新增数据路径、训练超参数、High Policy 参数或同一家族的模型尺寸，通常只需要新增 YAML，不应该新增 Python 类型。

## 标准开发顺序

所有扩展都按同一顺序落地：

1. 找到已有 contract 和最接近的实现，先写清输入、输出和生命周期。
2. 把实现放进该子系统的 owner 目录；共享层不能依赖具体模型、数据集、任务或仿真器名称。
3. 在唯一 registry 注册一次，让 CLI、配置校验和 runtime 从 registry 派生可选项。
4. 用严格 YAML 暴露行为；路径、密钥、设备和训练参数放在正确配置层。
5. 先加 contract/unit test，再跑一个能读取真实样本或完成一次闭环交互的 smoke。
6. 同步架构文档、开发教程、相关 Skill 和 wheel/CI 覆盖。

跨 checkpoint、handler、client、backend 的能力还必须先列 capability matrix。任务和 backend 名只负责在
registry 选择 owner，不能作为能力开关；共享 resolver 对显式 capability 求交。测试要覆盖所有 mode/能力轴组合、身份字段不变性和 committed value 的完整闭环，而不是只覆盖最先接入该能力的设备。

## 配置归属

| 配置层 | 应包含 | 不应包含 |
|---|---|---|
| model | checkpoint 加载所需的结构 | 数据路径、Prompt recipe、训练 batch、服务地址 |
| data | `adapter + path`、action horizon 与物理变换选项 | reader/execution、loss、模型 hidden size、optimizer、High Policy |
| runtime | objectives、Prompt、context、精度、优化器和训练策略 | 模型家族内部结构、数据源路径 |
| high policy | provider、planner 参数、外部感知/记忆端点 | low-policy checkpoint 结构、client 场景 |
| inference | dtype、设备内存等服务运行参数 | benchmark 或 simulator 私有语义 |

完整口径见[配置体系](../configuration/index.md)和[目录规范](./directory_layout.md)。

## 最小完成标准

一个扩展只有在下列事项同时完成后才算接入：

- registry 能枚举它，错误配置会在启动前失败。
- 最小输入通过 contract，错误 shape、类型或不支持组合会明确报错。
- 保存并重新加载 checkpoint 后行为一致；如果该扩展不进入 checkpoint，也要证明它只属于 runtime。
- 不需要在 trainer、server、client 中按扩展名称新增平行分支。
- 文档命令不包含机器专属绝对路径，临时产物只写入 `outputs/tmp/`。
- 相关测试、完整 CPU CI 和文档严格构建通过。

```bash
uv run ruff check enactive cli scripts tools
.venv/bin/python -m pytest -q tools/ci
uv run --only-group docs python docs/serve.py build --strict
```

涉及训练或闭环行为时，不能只停在 CPU 测试。还要按[训练与评估](../training/index.md)运行对应 canary；新增仿真器必须完成 observation、动作、reset 的闭环 smoke。

## 查找入口

- [代码地图](./code_map.md)：从训练、推理、数据和评估流程定位实现。
- [目录规范](./directory_layout.md)：判断新文件应该放在哪里。
- [CI 分层](./ci.md)：选择与改动风险匹配的测试层级。
