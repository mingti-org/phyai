# Prompt 与上下文

`scripts/configs/prompts/*.py` 是训练、评估、在线推理和公开 demo 共用的输入 recipe。layerwise、conditioned、
video-action-flow 和外部来源 generator 全部通过 `enactive.core.prompt.adapters.PromptAdapter` 执行同一份配置合同；模型或工具不能直接调用 recipe 内部函数，也不能直接调用 `build_prompt_turn()` 或`processor.apply_chat_template()` 绕过 adapter。

动作数值、监督和 horizon 由[模型输入、动作与上下文](index.md)定义，离散 Token 的编码与恢复由[动作分词器](../architecture/components/action_tokenizer.md)负责；可选跨步进度状态由[Summary 状态](summary.md)定义。Prompt 只负责排列调用方已经选好的媒体、指令和上下文，不负责从数据集采样，也不改变模型结构。

## 唯一合同

每个 prompt recipe 必须提供以下四项：

```python
PROMPT_SERIALIZATION = "chat_template"  # 或 "raw_text"
SYSTEM_PROMPT = "You are an embodied navigation policy."  # 无 system role 时为 None

USER_CONTENT_LAYOUT = [
    {"type": "video", "source": "history_video", "optional": True},
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, **context):
    return f"Instruction:\n{instruction}"
```

`format_user_text(instruction, **context)` 是唯一 user 文本 formatter 约定。所有 recipe 都使用这个函数名和入口参数；recipe 可以按任务读取额外上下文：

| 上下文 | 含义 |
|------|------|
| `instruction` | 调用方显式提供的任务文本，必需 |
| `state` | OpenPI base 等 recipe 使用的 normalized state |
| `summary_context` | 已格式化的历史 summary 或 high-policy state |
| `sub_mode` | `context_mix` 当前样本的子模式；基础模式为 0/1/2/3，`*_gen` 为 4/5/6 |
| `inference` | 是否按推理文案渲染 |
| `num_frames` | 本次已经由调用方选定的帧数 |
| `embodiment` | generator 的 embodiment 名称，例如 `oxe_droid` |

未使用的上下文通过 `**_` 忽略。模板常量、mode 到模板的映射可以由 recipe 自己保存，但 adapter不会识别这些常量，也不会依据模型类型进入专属分支。

禁止使用旧 formatter 或隐藏默认任务：

```text
format_prompt
build_user_content
get_system_prompt
USER_PROMPT_HIST_ACT*
DEFAULT_INSTRUCTION
DEFAULT_NEGATIVE_PROMPT
```

任务 instruction 必须来自数据样本、在线请求或 CLI 参数。公开 Golden Path 可以在自己的任务参数层提供示例 instruction，但不能把默认任务藏进 prompt recipe。

## 字段语义

| 字段 | 作用 |
|------|------|
| `PROMPT_SERIALIZATION` | `chat_template` 调用 processor chat template；`raw_text` 直接使用 layout 中的文本 |
| `SYSTEM_PROMPT` | 只表示 `chat_template` 的 system role；没有 system role 时必须为 `None` |
| `USER_CONTENT_LAYOUT` | 声明 user message 内图像、视频、上下文 token 和文本的顺序 |
| `format_user_text()` | 从 instruction 和上下文生成 `user_text` |
| `NUM_UNDERSTANDER_IMAGES` | 可变 layout 的可选帧数回退值；固定 image slot 由 layout 推导。Model 存在 `visual_memory.history` 时，时间点数以 `num_frames` 为准 |
| `NEGATIVE_PROMPT` | 可选；视频生成模型的 classifier-free guidance 负面文本 |
| `format_point()` | 可选；构造 assistant waypoint/CoT label |
| `COORDINATE_REGEX` | 可选；解析生成的文本 waypoint |

`SYSTEM_PROMPT` 不得同时充当 user 模板。`PROMPT_SERIALIZATION="raw_text"` 的 recipe 必须令`SYSTEM_PROMPT = None`。对于 `chat_template` recipe，`PromptAdapter` 只在 `SYSTEM_PROMPT` 非空时创建
system turn。

`PROMPT_SERIALIZATION` 只决定文本在进入 tokenizer 前是否经过 `apply_chat_template()`。两种策略最终都进入各自模型的 processor/tokenizer；它不表示 VLM 架构是不是“聊天模型”，也不负责媒体选择或
tokenization backend。

`USER_CONTENT_LAYOUT` 是唯一 content 组织方式。常用 slot：

| `type` | 常用 `source` | 说明 |
|------|------|------|
| `text` | `user_text` | `format_user_text()` 的输出 |
| `images` | `image_frames` / `prompt_images` | 多个独立图像 |
| `video` | `history_video` | 历史视频 |
| `image` | `current_image` | 当前图像 |
| `current_views` | `current_views` | 带名称的当前多视角图像 |
| `labeled_images` | `prompt_images` | 固定数量的图像，每项对应一个 `labels` 名称 |
| `hist_tokens` | 固定 | 历史 action token 文本 |
| `geometry_tokens` | 固定 | geometry embedding 替换 marker |
| `cognitive_map_tokens` | 固定 | cognitive-map embedding 替换 marker |

媒体选择发生在 dataset/collator；layout 只排列已选媒体。tokenization、image-token 前缀、padding、
EOS 和 VLM 专属序列化属于加载后的 processor 或 `enactive/modeling/components/vlm/<backend>.py`，不属于 prompt。`CURRENT_VIEW_NAMES` 和 `current_views` 描述当前图像槽位，不拥有历史时间点数；哪些当前相机读取历史由
Model `visual_memory.history.views` 选择并按实际输入能力校验。
Adapter 加载时校验 slot 类型、专属字段、label 和 view 数量。历史 `kind` 写法会归一到 `type`。

prompt recipe 不允许声明 `TOKENIZATION`、`MEDIA_SELECTION`、`CAPABILITIES`、`STATE_INPUT`、`MODEL_REQUIREMENTS`、`model_type`、`understander_backend` 或 `visual_memory_type`。模型结构只来自
model config；训练组合由 runtime config 选择。

## 执行路径

统一调用关系为：

```text
runtime/checkpoint prompt_path
  -> load_prompt_adapter()
  -> PromptAdapter.render_sample()
  -> format_user_text(instruction, **context)
  -> USER_CONTENT_LAYOUT
  -> chat_template 或 raw_text
  -> processor/tokenizer
```

- layerwise（action-flow 与 video-action-flow）、conditioned VLA：common collator、open-loop、policy server 和 RL policy 调用 adapter。
- layerwise video-action-flow 视频生成：`python -m enactive.modeling.models.layerwise.video_action_flow.video_generation` 要求显式 `--prompt`，adapter 渲染
  Qwen chat；Cosmos3 tokenizer 再追加 EOS 和 `<|vision_start|>`。
- generator：`GeneratorInputNormalizer` 调用同一个 adapter 的 `raw_text` recipe，并把渲染结果交给
  UMT5 tokenizer；它不再直接调用 `format_prompt(task, embodiment)`。

源码 model YAML 不选择 prompt。训练 runtime 的 `prompt_path` 选择本次 recipe，训练组装后写入
checkpoint `config.json`。新 checkpoint 的 `prompt_resource.json` 保存传递依赖的 sibling recipe 源码和内容校验值。完整 checkpoint 的 manifest 引用该资源。默认加载校验同一目录中的 recipe 和资源，旧 tokenizer 中的 prompt 声明若存在须指向同一 recipe。无版本资源的历史 checkpoint 可以只在 model config 声明 `prompt_path`，也可以只在`action_tokenizer_config.json` 声明 `prompt_recipe` 或旧字段 `prompt_path`。多个声明须解析到同一个文件。历史声明继续使用 checkpoint 本地优先查找，并保留原有显式路径或仓库路径查找。重新导出或离线迁移时，共享 checkpoint writer 将解析出的 recipe 及其依赖写入新资源，并在新 `config.json` 记录本地文件名。导航、默认操控和 Pi0.5 操控都使用同一 checkpoint prompt 解析规则。有效 checkpoint 可用显式 prompt 参数或 `ENACTIVE_SIM_PROMPT_PATH` 选择诊断 recipe，显式参数优先。

## 上下文混合模式（Context Mix） {#context-mix}

支持 `context_mix` 的 recipe 在自己的 `format_user_text()` 中处理 `sub_mode`。训练 formatter 收到的`*_gen` 模式会先映射到对应 Prompt 子模式 `0/1/2`；推理时基础模式使用 mode 3，只有显式的 `*_gen`模式保留对应的生成提示：

```python
from enactive.core.prompt.context_mix import prompt_sub_mode_for_inference


USER_PROMPT_MODES = {
    0: "Reason about navigation progress.\n\nInstruction:\n{}",
    1: "Reason and plan the future trajectory.\n\nInstruction:\n{}",
    2: "Plan the future trajectory.\n\nInstruction:\n{}",
    3: "Instruction:\n{}",
}


def format_user_text(instruction, sub_mode=None, inference=False, **_):
    if inference:
        sub_mode = prompt_sub_mode_for_inference(sub_mode)
    if sub_mode is None:
        raise ValueError("Navigation training requires an explicit sub_mode")
    template = USER_PROMPT_MODES[sub_mode]
    return template.format(instruction)
```

四个 Prompt 子模式分别对应 `cot_only`、`cot_fut`、`fut_only`、`none`。runtime 还可选择`cot_only_gen`、`cot_fut_gen`、`fut_only_gen`；它们分别复用 Prompt 子模式 `0/1/2`，只改变 generator对 assistant label 的可见性，因此 Prompt recipe 不需要复制三套模板。是否插入 hist action token 只由
runtime、action tokenizer 和 layout 中的 `hist_tokens` slot 决定，不由 formatter 字段名决定。

`raw_text` recipe 也可以声明 `context_mix`：定义 `format_cot_label(cot)` 后，adapter 将 assistant label直接拼到 prompt 文本后，并分别 tokenization prompt/full 两条序列。Pi0.5 的`openpi_pi05_subtask_context_3view.py` 使用这条合同；其中 canonical `cot` 是共享字段名，实际表示
semantic task/subtask，而不是要求输出通用推理段落或链式 CoT。该 recipe 的 mode 3 / `none=1.0`渲染为原 instruction-only 文本，不监督 `cot`，也不追加 future action token。recipe 可用`DEFAULT_INFERENCE_CONTEXT_MIX` 声明无显式 override 时的单一推理模式。

## 纯语言与 VQA 对话模式（LM-only / VQA） {#lm-only-vqa}

VQA 样本仍经过同一个 `PromptAdapter`，但使用独立的 LM-only 对话合同，不调用当前导航 recipe 的`SYSTEM_PROMPT`、`format_user_text()` 或 `USER_CONTENT_LAYOUT`。其 conversation 固定为：中性问答 system、
VQA 样本已经选择好的图像与原始问题、原始 assistant 答案。这样 mixed batch 中的 VQA 不会出现`navigation`、`generate actions` 或 `future trajectory` 文案，也不会插入历史动作、geometry 或
cognitive-map marker。manifest 含多张图片时，collator 按样本的 `vqa_prompt_image_count` 保留所有真实图片，上限由 data config 的 `vqa.max_images` 和 understander frame 数共同限制；为 batch shape 补齐的帧不会进入
conversation。VQA 的 action mask 继续为零；该分支只影响 LM 输入和标签。

## Summary 与 Assistant Label

summary recipe 可以额外定义：

```python
def format_summary_context(cot_summary: str) -> str:
    return "\n\nProgress so far:\n" + cot_summary if cot_summary else ""


def format_summary_only(cot_summary: str) -> str:
    return f"<summary>{cot_summary}</summary>" if cot_summary.strip() else ""
```

调用方把 `format_summary_context()` 的结果作为 `summary_context` 传给统一 `format_user_text()`。`format_summary_only()` 和 `format_point()` 属于 assistant label 扩展，不改变 user formatter 合同。

启用 goal-text label 时，`format_point()` 必须接受 `include_answer`：

```python
def format_point(point_tensor, cot="", include_answer=True, cot_summary=""):
    ...
```

如果评估需要从文本解析 waypoint，`COORDINATE_REGEX` 必须和 `format_point()` 的 answer 输出一致。

方向厘米（directional-centimeter）类 recipe 共用 `enactive.core.prompt.coordinates` 完成米到厘米缩放、方向词生成、舍入以及配套正则表达式，各 recipe 仍各自拥有推理/summary 包装格式与上下文语义。Checkpoint 本地 recipe 会直接导入该已安装的辅助模块，因此坐标格式化不再依赖额外的 recipe 文件。

## 检查

新增或修改 recipe 后运行：

```bash
.venv/bin/python -m py_compile scripts/configs/prompts/*.py
.venv/bin/python -m pytest -q tools/ci/test_openpi_prompt_recipe.py
uv run ruff check enactive cli scripts tools
uv run --only-group docs python docs/serve.py build --strict
```

测试会遍历整个 `scripts/configs/prompts/`，验证统一字段、formatter 签名、禁用字段、统一 adapter，并覆盖导航、OpenPI 输入 recipe、layerwise video-action-flow 视频生成和 generator raw-text 的代表性渲染结果。
