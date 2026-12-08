# Summary 状态

Summary 是可选的跨 step 进度状态：把此前完成的导航进度压缩成短文本，在下一次 Prompt 中继续提供给 understander。它同时可以作为 assistant label 参与 LM 监督，但不会取代连续动作监督。

Summary 不是 High Policy Memory，也不是任意运行日志：

| 概念 | 生命周期 | Owner |
|---|---|---|
| Summary 状态 | 单个 episode 内的 Low Policy/VLM 跨步状态 | Prompt recipe、collator、navigation handler |
| High Policy Memory | task/global 规划先验，可跨 episode 持久化 | 对应 High Policy provider |
| CoT | 当前样本的即时推理 label | 数据样本 + Prompt recipe |
| Agent 步骤记录 | 面向 operator 的执行事件 | online client/dashboard |

## 启用合同

Summary 需要三项同时成立：

1. runtime YAML 设置 `enable_summary: true`。
2. `prompt_path`选择实现 `format_summary_context()`的 recipe；需要 Summary-only label 时同时实现 `format_summary_only()`。
3. action tokenizer 以 `with_summary=true`保存 `<summary>`和 `</summary>` special tokens。

代表性 runtime：

```yaml
runtime:
  prompt_path: scripts/configs/prompts/cot_progress_4img.py
  enable_summary: true
  fast_tokenizer_type: pi_fast
```

`PromptAdapter.allow_summary`由 recipe 能力推导，不靠文件名判断。训练组装会把有效 Prompt 和 tokenizer 配置写入 checkpoint；推理必须恢复这套组合。只打开布尔开关、却使用不支持 Summary 的 recipe，不构成有效配置。

## 数据字段

统一样本使用两个不同字段：

| 字段 | 语义 |
|---|---|
| `cot_summary` | 当前 step 应监督生成的进度状态；可以为空 |
| `cot_summary_context` | 当前 step 输入应看到的此前进度状态，通常由 backward lookup 得到 |

二者不能互换，否则会把当前标签泄漏进输入。没有 Summary 标注的数据允许字段为空；关闭 `enable_summary`时，collator 不注入上下文，也不构造 Summary label。

推荐结构化进度状态包含：

```text
Task scope: ...
Progress so far: ...
Remaining task: ...
Stop allowed now: yes/no
```

自由文本 cumulative summary 仍可用于兼容实验，但结构化状态更容易审计 stop/progress 语义。recipe 决定具体文案，公共 adapter 只传递 `summary_context`。

## Prompt 与 Label

支持 Summary 的 recipe在统一 Prompt 合同上增加两个可选扩展：

```python
def format_summary_context(cot_summary: str) -> str:
    return "\n\nPrevious progress state:\n" + cot_summary if cot_summary else ""


def format_summary_only(cot_summary: str) -> str:
    return f"<summary>{cot_summary}</summary>" if cot_summary.strip() else ""
```

`format_summary_context()`的输出作为 `summary_context`传给统一 `format_user_text(instruction, **context)`；它不能建立第二套 Prompt renderer。`format_summary_only()`只负责没有 CoT/future 文本时的 assistant label。

有 Summary 的常见 label：

```text
<summary>Reached the hallway; the kitchen remains ahead.</summary><think>...</think>...
```

没有 Summary 时不输出空标签。`<think>`使用当前 VLM 的 CoT 边界；`<summary>`边界由 action tokenizer config 记录，decode 诊断时需要保留 special tokens 才能解析。

## 训练生命周期

```text
sample.cot_summary_context
  -> format_summary_context()
  -> PromptAdapter.render_sample(summary_context=...)
  -> user Prompt

sample.cot_summary
  -> format_point(..., cot_summary=...) 或 format_summary_only()
  -> assistant label
  -> LM loss
```

Context Mix 下的行为：

| 模式 | 有 Summary 时的 assistant label |
|---|---|
| `cot_only` | Summary + CoT |
| `cot_fut` | Summary + CoT + future action Token |
| `fut_only` | Summary + future action Token |
| `none` | Summary only |
| `cot_only_gen` | 与 `cot_only` 相同；generator 可见当前 label |
| `cot_fut_gen` | 与 `cot_fut` 相同；generator 可见当前 label |
| `fut_only_gen` | 与 `fut_only` 相同；generator 可见当前 label |

连续 action target 保留在公共 sample；`cot_only` / `cot_only_gen` 的 collator action mask 会关闭 action loss，其余模式保留。基础模式的当前 Summary label 对 generator 不可见；`*_gen` 把当前 assistant label 整体设为可见，因此启用 Summary 时当前 Summary 也会随 CoT/future Token 一起进入 generator context。历史 Summary
context 始终属于 Prompt，不受该区别影响。

普通 runtime 不同时混合基础模式与对应的 `*_gen` 模式；这种混合只用于单独控制的 visibility ablation。
Pi0.5 recipe 中 `cot` 表示 semantic subtask，Summary 语义仍保持独立，不能把二者当成同一个字段。

## 离线评估

Open-loop eval 的输入 Summary 来自数据 batch 的 `cot_summary_context`，与训练的 backward lookup 对齐；它不会在样本之间在线累积。启用 Summary quality evaluation 时，评估可解析 GT `<summary>`并生成预测 Summary，报告生成覆盖率和文本指标。

离线评估必须区分两件事：

- teacher/context 对齐：当前样本是否收到训练口径的历史 Summary。
- generation quality：模型是否能生成正确、可解析的新 Summary。

前者通过不代表后者通过，也不能用 Summary 文本指标替代动作 ADE/FDE 或闭环 Success。

## 在线生命周期

Navigation handler 在每个 episode 维护独立的 `last_summary`：

```text
last_summary
  -> format_summary_context()
  -> 当前 step Prompt
  -> understander greedy generation
  -> 解析 <summary>...</summary>
  -> 更新 last_summary
  -> 下一 step 使用
```

新 episode/reset 会清空状态。生成失败或没有可用文本时保留上一条 Summary，不应把空输出当成新进度。

`ENACTIVE_SIM_SUMMARY_MODE`控制在线来源：

| 模式 | 行为 |
|---|---|
| `generated` | 默认；模型生成并 carry-forward |
| `empty` | 禁用输入与在线生成，用于无 Summary 对照 |
| `no_completion` | 过滤声称任务已完成的 Summary，降低错误提前停止风险 |
| `gt_like` | 从显式 GT progress 规范查找阶段，只用于 oracle/诊断对照 |

`summary_max_new_tokens`和 fallback 长度属于 online server 运行参数；它们不改变训练标签合同。Summary 可参与 stop gate 的进度证据，但最终 STOP 仍必须通过本地 gate，不能仅凭一段文本宣告成功。

## Checkpoint 与恢复

完整推理恢复需要同时满足：

- checkpoint `config.json`记录有效 Prompt/runtime 选择。
- `action_tokenizer_config.json`记录 `with_summary=true`和 delimiter。
- processor/tokenizer 已 resize 并保存对应 special token。
- online server 加载的 Prompt 与 checkpoint 合同一致，只有显式诊断参数可覆盖。

历史 checkpoint 如果没有 Summary token 或匹配 recipe，应按无 Summary 模型运行，不能只用环境变量强行开启。

## 常见问题

| 现象 | 优先检查 |
|---|---|
| 输入看不到历史进度 | `enable_summary`、recipe capability、`cot_summary_context`是否非空 |
| 输出有文字但解析不到 Summary | decode 是否保留 special tokens，recipe label 与 parser 边界是否一致 |
| 每步重复旧 Summary | 当前标注密度、生成质量、fallback parser 和 episode state 更新 |
| 提前停止 | 使用 `no_completion`诊断，检查 stop gate，而不是删除所有 Summary |
| open-loop 正常、online 失效 | 区分数据 backward lookup 与在线 carry-forward 两种来源 |
| generator 行为意外变化 | 检查模型 attention/visibility；Summary hidden state 是否被错误暴露给 generator |
