# 状态输入

本文记录模型输入中的 state 放置方式和 und-state 文本格式。`state_input_mode` 是共享模型输入契约，具体架构只接受自己能够消费的路由；默认值由模型配置决定。常规双流配置默认 `gen`，`understander` 没有独立生成器，固定使用 `und` 并拒绝 `gen/both`。

## 配置边界

`state_input_mode` 决定 forward 和 eval 的状态路由。训练时若 Model YAML 省略该字段，入口继承所选
checkpoint 的状态路由。显式设置必须与 checkpoint 一致。解析后的状态路由用于训练数据组装、模型和生成器，
并随 checkpoint 保存。

```yaml
model:
  state_input_mode: und
```

新训练使用 `und` 或 `both` 时，训练器按 Data adapter 提供的状态字段顺序，在张量补齐前确定真实宽度。例如 ManuFacet 的 13 维实测状态全部进入提示。混合数据中的轨迹来源需要共用一套状态字段顺序，VQA 样本跳过状态序列化。训练将解析后的宽度写入 checkpoint。`--resume-from-checkpoint`、开环评估和在线推理恢复该宽度，旧 checkpoint 也保留此前使用的状态前缀。`--init` 加载权重开始新训练，宽度随新 Data 解析。已有 Model YAML 或 `--set` 中的 `model.understander_state_prompt_dims` 应移除。直接转换带离散状态的 OpenPI 策略时，转换器从归一化文件确定实际状态宽度并写入 checkpoint，补齐列留在模型张量里。

## 输入模式

| 模式 | Und stream prompt | Gen stream | 用途 |
|---|---|---|---|
| `gen` | 不写 state 文本 | 连续 state token 进入 generator 的动作条件 | 具有连续 state 路径的 generator；常规双流配置默认 |
| `und` | 写入离散 state 文本 | 不加连续 state token | 离散 und-state 输入 |
| `both` | 写入离散 state 文本 | 同时注入连续 state token | 两条状态路径的组合或消融 |

判断逻辑在 `enactive/modeling/models/common/state_input.py` 的 `uses_gen_state(...)` / `uses_und_state(...)`。`layerwise` 两个核心和 `conditioned` 的 `gen/both` 均消费数值 state，不能把 `gen` 解释成只是不写 prompt。`understander` 没有独立 generator，只接受 `und`。实际选择须满足模型配置校验与 capability。

`video_action_flow` 的数值 state 使用 generator 自有投影和条件 token，训练与动作采样读取同一份最新状态；该 token 不作为预测目标，也不进入理解流。投影参数随 checkpoint 保存。没有此投影的权重不能仅改`state_input_mode` 就获得数值状态能力，必须显式重新导出初始化并训练新增参数。原生纯视频来源使用显式 `und` 保持无数值 state 分支；仅生成视频不要求动作状态输入。

## 离散 State Prompt

Model 决定状态路由，Data 提供状态宽度和列顺序，Prompt recipe 决定量化算法、文本格式以及`raw_text` 或 `chat_template`。部署从 checkpoint 恢复训练使用的宽度和 recipe。

通用 state 片段由下列入口构造，并作为 `summary_context` 交给 recipe：

```python
format_understander_state_prompt(prompt_adapter, state, dims=checkpoint_dims)
```

该 helper 位于 `enactive/core/prompt/state.py`，先校验维数并取所需的 normalized state；输入不足直接报错。
recipe 提供 `format_state_prompt(state)` 时使用该 hook；否则默认 clip 到 `[-1, 1]`，按 256 个等宽区间量化到 `0..255`，生成 `State: ...;`。Cobot/Gemma3 三视角 recipe 的 hook 使用 OpenDM 的 inclusive
endpoint 公式 `floor(((x + 1) / 2) * 255)`，生成 `States: ...`。

通用片段不是所有官方输入的唯一序列化入口。现有 OpenPI 配方直接在 `format_user_text(instruction, state=...)`中消费 normalized state，选择 `PROMPT_SERIALIZATION="raw_text"`，不包 Qwen chat：

| Recipe | 状态与动作前缀合同 |
|---|---|
| `openpi_pi05_state_instruction.py` | 使用 `np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1`，不先 clip；生成 `Task: ..., State: ...;`、换行与 `Action: ` |
| `action_token_state_instruction.py` | 官方 FAST 导入配套 recipe，使用相同分桶边界；只生成 Task/State 前缀，`Action: ` 由模型根据 checkpoint 的动作 Token 布局预测 |

这些 recipe 使用传入的 `state`，不消费通用 helper 生成的 state 片段；不能再把片段拼入文本而重复注入，也不能用通用 clipped 量化替代来源规定的分桶。普通导航 recipe 可以使用 `chat_template`，例如：

```text
Plan the future trajectory.

Instruction:
Turn left and go forward.

State: 128 130 126 140;
```

完整输入是否对应外部模型，还要核对 tokenizer、图像、归一化与动作合同，见[外部模型对应关系](models/index.md#external-model-correspondence)。

## Prompt 构造

通用 state 片段通过 `summary_context` 传入 `enactive/core/prompt/layout.py`。使用这条路径的 recipe必须在 `format_user_text(...)` 中消费该值，或在 `USER_CONTENT_LAYOUT` 中显式放置`{"type": "text", "source": "summary_context"}`。直接序列化 `state` 的 raw-text recipe 使用上节的自身格式；不要求同时消费 `summary_context`。显式 `und` 模式下的 formatter/shape 错误不会回退为空文本。`cobot_joint_state_3view.py` 使用 chat template，依次渲染 Robot、speed、Task、三个带标签的相机图像和 state。

训练和 eval 的对齐点：

| 入口 | 对齐点 |
|---|---|
| `VLACoTrainDataCollator` | 从 Model 读取路由，使用已绑定的状态宽度和 Prompt formatter |
| `enactive eval data` | batch/single 都从 checkpoint 恢复同一 mode、dims 和 Prompt recipe |
| `enactive online` | navigation 与 manipulation policy 输入均使用 checkpoint 的同一 state prompt 合同 |

## 常见坑

| 现象 | 原因 / 处理 |
|---|---|
| `state_input_mode=und` 但 prompt 里没有 state | 检查 recipe 是否按其合同消费 `summary_context` 或直接序列化 `state`，以及 checkpoint 的 dims 是否正确 |
| eval 和训练 state 输入不一致 | eval 必须从 checkpoint 读取 mode、dims 和 Prompt recipe，不要手写默认 |
| 从 archived checkpoint resume 后输入混杂 | state prompt 相关 bug 修复后，应从干净 init/checkpoint 重新训练或明确标记为混合输入实验 |
