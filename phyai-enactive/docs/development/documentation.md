# 文档组织与视觉规范

读者选模型时需要配置名和比较依据，准备启动训练时需要可复制的命令，复核数值时需要协议、图和数据。为每页选择一个主要问题，通过链接连接这三条阅读路径。Enactive 采用 Diátaxis 的写作文类，站点导航按训练、架构、配置等项目领域组织。[Diátaxis](https://diataxis.fr/) · [GitHub 开源写作技能](https://github.com/github/awesome-copilot/blob/93fc8b9ee3ef56b9b5e7261e6ce92d314cb2c1cf/skills/documentation-writer/SKILL.md)

## 选择页面位置与层级归属

| 读者要完成的事 | 文类与位置 | 项目实例 |
|---|---|---|
| 从头走通第一个工作流 | 教程，放快速开始或对应领域入口 | [快速开始](../quickstart.md) |
| 使用已准备的数据完成具体任务 | 操作指南，放拥有该流程的领域，命令旁写输入和验收方法 | [Pi0.5 微调](../training/pi05_finetuning.md) |
| 查找字段、组件或支持的配置 | 参考，放配置、CLI 或具体模型页，表格保留可复制的标识符 | [Action Flow 配置清单](../architecture/models/layerwise_action_flow.md#openpi-pi05-configs) |
| 理解设计依据或查看实测补充 | 稳定机制放领域解释页；实测依据作为 `实测：` 子页挂载在所属领域下，物理文件按日期存放在 `docs/experiments/` | [ManuFacet 吞吐与 JAX 数值对齐](../experiments/pi05-manufacet-2026-11-28/index.md) |

导航层级必须遵守三条边界：

- **同级同抽象**：侧边栏同一层级只放同一粒度的概念。例如四大家族模板（`Layerwise`、`Conditioned`、`Generator`、`Understander`）与 `Enactive-Tiny（CPU 自检）` 同级，家族专属核心与扩展下沉至所属家族内；跨家族通用插件归入 `通用能力与组件`。
- **不单设“实验记录”一级大章，导航不带日期**：所有性能基准与消融页均直接挂载在所属领域目录（如 `数据体系`、`Pi0.5 微调与基准`、`在线强化学习`）下；测量日期写在正文协议段，不挂在侧边栏标题中。
- **不把一次性作业复盘与历史迁移账本写进文档站**：单次 Slurm 作业事故/收口审计、历史重构分批计划、旧 YAML 批量改名表不属于正式文档，只把长期有效的接口合同、现行用法或离线转换命令提炼并入所属领域页（如 `visual_memory.md`、`directory_layout.md`、`distributed.md`），历史过程留给 git 记录。

## 语言、命名与页面骨架

- **统一简体中文**：导航项、各级标题、正文与图注统一使用简体中文；仅保留代码标识符、YAML 键名、CLI 参数、模型/预设名与通用技术缩写原文（必要时用全角括号括注英文，如 `表征 Token（Representation Tokens）`）。同一术语全站保持一致。
- **中文段落单行书写**：中文正文禁止句中硬换行，避免 Markdown 转 HTML 后产生多余字间空格。
- **同类页面使用统一章节骨架**（调整标题时保留既有显式锚点 `{#...}`）：

| 页面类型 | 推荐二级章节骨架 |
|---|---|
| 模型模板页（`docs/architecture/models/*.md`） | `定位与边界` → `核心结构与数据流` → `配置与预设` → `训练、推理与校验` |
| 通用组件/插件页（`docs/architecture/components/*.md` 等） | `职责与适用范围` → `配置合同` → `代码所有权与扩展` → `验证与常见问题` |
| 操作指南页（`docs/training/*.md`、`docs/closed_loop/*.md`） | `前置条件与配置分工` → `可执行步骤与命令` → `验收指标与排障` |
| 实测补充页（`docs/experiments/**`） | `结论与选型表` → `测量条件与口径` → `图表与明细数据` → `边界与未测项` |

## 撰写实测图表

比较表写出完整 Model YAML 文件名、指标单位和方向。吞吐注明每卡 batch、总卡数、重算策略及计时窗口。动作指标注明参考实现、归一化口径、动作维度和样本数。保留两种卡数时，分别列出全局 batch 和累积微步。重命名后的配置用测量原件的 SHA-256 建立对应关系。[文件名与测量原件](../experiments/pi05-manufacet-2026-11-28/index.md#config-map)

每张图紧邻解释它的表格或结论。图注写明横纵轴和读图所需的条件，图片替代文本概括比较内容。将图、CSV 和小型核验清单随实验页发布，正文通过站内相对链接引用。checkpoint、预测张量和原始训练日志留在实验存储。[吞吐与显存示例](../experiments/pi05-manufacet-2026-11-28/throughput.md) · [优化消融示例](../experiments/pi05-manufacet-2026-11-28/optimization_ablations.md)

## 字体与排版

站点采用 SpaceX 网站使用的 D-DIN 字体家族和黑白排版。英文、数字使用本地提供的 D-DIN Regular/Bold，中文依系统使用思源黑体、苹方或微软雅黑，代码和文件名使用等宽字体。字号和行高适配中文长文。浅色与深色主题共用标题层级、细分隔线和带下划线的正文链接，实验图保留测量原图的颜色与图例。[SpaceX 网站](https://www.spacex.com/) · [VoltAgent 的开源设计分析](https://github.com/VoltAgent/awesome-design-md/blob/fcc70284932276d085f01ef9f83edde90b1258cb/design-md/spacex/DESIGN.md) · [D-DIN 字体与 OFL 许可](../assets/fonts/d-din/OFL.txt)

字体声明由 `docs/assets/stylesheets/fonts.css` 管理，主题由 `docs/assets/stylesheets/mission-control.css` 管理。宽屏和手机都应能读到完整的 YAML 文件名、表头和图例。代码标识符保留原始大小写。[前端设计技能来源](https://github.com/anthropics/skills/tree/e4bb5d960d87126ff3b3a8af1a104b7db67560ba/skills/frontend-design)

## 发布前复读

第一轮从领域入口出发，确认读者能找到操作、配置或实测依据，检查导航与 H1 命名一致、无残留全英文正文段落或句中硬换行。第二轮阅读生成的网页，逐一打开图、锚点和 CSV，抽查表中数值，并运行严格构建与文档合同测试：

```bash
uv run --only-group docs python docs/serve.py build --strict
.venv/bin/pytest -q tools/ci/test_public_surface_documentation.py
```

仓库的 `enactive-docs` 技能包含文档阅读与公开接口核验、Diátaxis 组织和 SpaceX 视觉三个入口。安装后，新会话按任务读取相应指南。

```bash
bash agents/install_codex_skill.sh enactive-docs
```
