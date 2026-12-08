# 新增 Prompt

Prompt recipe 同时服务训练和在线推理，负责 system/user 文本、媒体顺序和可选上下文槽位。它不是模型结构，因此放在 `scripts/configs/prompts/`，由 runtime YAML 的 `prompt_path` 选择；训练完成后，有效 recipe 信息会随 checkpoint 固化。

## 必需 Contract

每个 recipe 是受约束的 Python 模块，必须定义：

| 字段 | 作用 |
|---|---|
| `PROMPT_SERIALIZATION` | `chat_template` 或 `raw_text` |
| `SYSTEM_PROMPT` | chat system role；`raw_text` 必须为 `None` |
| `USER_CONTENT_LAYOUT` | 图像、视频、token 和文本的有序槽位 |
| `format_user_text(instruction, **context)` | 构造 user 文本 |

可选字段包括 `NEGATIVE_PROMPT`、`COORDINATE_REGEX`、`format_point()`、`format_cot_label()`、`DEFAULT_INFERENCE_CONTEXT_MIX` 和 summary formatter。`PromptAdapter` 会从 layout和函数推导 capability；不要在 trainer 维护另一份 Prompt 类型名单。旧 recipe 的 `NUM_UNDERSTANDER_IMAGES` 只在完全没有 Model history 时提供 fallback。新历史合同在`model.visual_memory.history.num_frames` 声明时间点数；当前图像槽位不拥有这个值。

## 最小 Recipe

新增 `scripts/configs/prompts/my_navigation.py`：

```python
PROMPT_SERIALIZATION = "chat_template"
SYSTEM_PROMPT = "You are an embodied navigation policy."

USER_CONTENT_LAYOUT = [
    {"type": "images", "source": "image_frames", "optional": True},
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "text", "source": "user_text"},
]


def format_user_text(instruction, summary_context="", **_):
    text = f"Follow this instruction:\n{instruction}"
    if summary_context:
        text += f"\n\nPrevious progress:\n{summary_context}"
    return text
```

`format_user_text` 必须保留 `instruction` 参数，并用 `**_` 接受共享 renderer 提供但当前 recipe 不消费的上下文。不要读取环境变量、数据路径或 checkpoint；recipe 应是确定的纯格式化模块。

## Layout 槽位

常用槽位由 `PromptAdapter` 和 `prompt/layout.py` 统一解释：

| 类型 | 典型来源 | 含义 |
|---|---|---|
| `video` | `history_video` | 历史视频输入 |
| `images` | `image_frames` | 多帧图像序列 |
| `image` | `current_image` | 当前图像 |
| `hist_tokens` | runtime action tokenizer | 历史动作 token |
| `geometry_tokens` | geometry memory | 几何 token 占位 |
| `cognitive_map_tokens` | cognitive map | 地图 token 占位 |
| `text` | `user_text` | 格式化后的指令与上下文 |

顺序就是送入 chat template 的顺序。新增 layout 类型会影响所有 processor，只有确实出现新的输入模态时才应扩展共享 renderer；单个 recipe 的文字差异不需要新类型。

固定 `image` 和 `labeled_images` 槽位的数量可以从 layout 推导。日期、任务与语义标签由各 recipe 自己定义。`current_views` 的 `min_items` 和 `max_items` 必须与声明的 `CURRENT_VIEW_NAMES` 兼容。

## 选择 Recipe

Prompt 属于 runtime：

```yaml
runtime:
  prompt_path: scripts/configs/prompts/my_navigation.py
  context_mix: none=1.0
```

用 `config inspect` 查看所选 Model、Data 与 Runtime，核对 `prompt_path`。

```bash
enactive config inspect \
  --model pi05-openpi \
  --data scripts/configs/data/smoke__tiny_navigation__h4.yaml \
  --runtime scripts/configs/runtime/my_navigation.yaml
```

不要把 `prompt_path` 放进 source model YAML。checkpoint 中保存的是训练得到的有效运行契约，源 recipe 的选择仍由 runtime config 拥有。同目录依赖使用 `from .helper import name`。现有的 `from scripts.configs.prompts.helper import name`写法也会把传递依赖一起保存。验证导出时，将 checkpoint 移到其他目录，隔离 recipe 源目录，并在新位置调用 adapter 渲染同一输入。

## 增加可选能力

| 目标 | Recipe 变化 | 还需验证 |
|---|---|---|
| 输出坐标文本 | `format_point()`、`COORDINATE_REGEX` | train label 与 inference parser round-trip |
| Summary 上下文 | `format_summary_context()` 或 `format_summary_only()` | collator 和 online summary 都启用 |
| 历史动作 token | layout 加 `hist_tokens` | runtime 选择 action tokenizer，checkpoint 含资产 |
| Geometry Memory | layout 加 `geometry_tokens` | model config 启用 geometry component |
| Cognitive Map | layout 加 `cognitive_map_tokens` | model config 启用 cognitive map |
| raw-text VLA | `PROMPT_SERIALIZATION="raw_text"` | `SYSTEM_PROMPT=None`，processor 不走 chat roles |
| raw-text Context Mix | `format_cot_label(cot)`；需要 action Token 时加 `hist_tokens` slot | prompt/full 分词边界和默认推理 mode |

capability 必须由 recipe 明确声明。配置启用了 summary/geometry 等能力而 recipe 不支持时，应在训练启动前失败，不能静默丢弃上下文。

LM-only/VQA 是 `PromptAdapter` 的共享训练合同，不由具体 trajectory recipe 定制。VQA 渲染不会调用 recipe的 `SYSTEM_PROMPT`、`format_user_text()` 或 layout；新增导航/操控 recipe 时不得为 VQA 添加品牌或动作分支。支持 `context_mix` 的 formatter 必须要求训练调用方显式提供 sub-mode。基础模式和 `*_gen` 模式分别使用公共 `prompt_sub_mode_for_context_mode()` / `prompt_sub_mode_for_inference()` 映射到 recipe 的`0/1/2/3` 模板；基础模式推理退回 mode 3，`*_gen` 推理保留对应的生成提示。不要复制三套只在
generator visibility 上不同的模板。

## 测试清单

1. `load_prompt_adapter()` 可以加载 recipe，必需字段和函数签名正确。
2. 用真实 processor 渲染最小样本，媒体数量和顺序符合 layout。
3. 训练与 inference 渲染同一输入时，system/user 边界一致。
4. `format_point()` 与 parser 对正负方向、单位、零值做 round-trip。
5. 所有可选 capability 都有 enabled 与 disabled 用例。
6. source model YAML 不包含 `prompt_path`，runtime YAML 明确选择 recipe。

```bash
.venv/bin/python -m pytest -q \
  tools/ci/test_config_validation.py \
  tools/ci/test_openpi_prompt_recipe.py
```

若仓库尚无覆盖新能力的专用 Prompt 用例，应在 `tools/ci/` 新增 contract test，不要把验证写成 recipe 内的 `__main__`。最后同步[Prompt 与上下文](../action_context/prompt.md)。
