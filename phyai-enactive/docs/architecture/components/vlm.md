# VLM 后端

VLM backend 是 **understander stream 的一种通用实现能力**，两者不是同一个概念：

- `understander` 是 `EnactiveBase` 规定的顶层架构角色，负责形成任务与环境 condition；
- `VLM backend` 是该角色可选用的 processor、vision tower、language model 和 adapter 实现；
- 不是每个 understander 都必须来自 VLM registry。generator 等架构 可以在公共 Base 合同内使用自己的编码组件。

因此本页放在“通用能力与组件”下是为了描述可复用的 **VLM backend**，而不是把 Understander 本身定义成一个组件。双流模型的总体关系见[架构设计](../index.md)。

## 所在位置

![EnactiveBase 向下分为 Understander 与 Generator；Understander 组合 VLM Backend、Visual / Geometry Memory 和 State / Action Context。](../../assets/images/architecture/vlm-stream-boundary.png)

*EnactiveBase 的双流边界：Understander 负责组织可复用感知与上下文能力，Generator 的内部结构由模型家族拥有。*

两种 layerwise core、conditioned 和 `understander` 通过统一 factory 构建 VLM。`video_action_flow` 使用原生 VLM context 与逐层 decoder 接口，原生 Cosmos3 导入路径保留来源张量所需的计算合同。它们不各自复制 HuggingFace loader。`generator` 架构由自己的编码组件组装，不伪装成此 registry 的 VLM backend。

## 当前 Backend

| 名称 | 实现 | 兼容模型 | 关键路径 |
|---|---|---|---|
| `qwen3_vl` | Qwen3-VL | layerwise、conditioned、`understander` | packed `grid_thw`、DeepStack、Qwen decoder |
| `qwen3_5` | Enactive-owned checkpoint-compatible Qwen3.5 | layerwise、conditioned、`understander` | hybrid text layers、Qwen-compatible ViT、逐层 adapters |
| `paligemma2` | PaliGemma 2 | layerwise、conditioned、`understander` | SigLIP vision tower、projector、Gemma2 decoder |
| `gemma3` | Gemma3 | layerwise、conditioned、`understander` | image-placeholder、q/k norm、local/global RoPE、Gemma3 decoder |
| `paligemma` | PaliGemma compatibility backend | layerwise、conditioned、`understander` | PaliGemma checkpoint 与 decoder adapter |

运行时名字、module/class、checkpoint markers、摘要和兼容模型由 `enactive/modeling/components/vlm/names.py` 唯一维护。`enactive/modeling/components/catalog.py` 直接消费这份 metadata，并以 `kind=vlm_backend` 暴露，不维护第二套 VLM 名单。

**DM0.5** 是外部完整模型名，Gemma3 是它使用的 VLM backend；二者不能互相代称。OpenDM 组合 checkpoint 只在 `tools/opendm/convert_dm05_to_pi.py` 的离线导入边界解析；导入后固定写成 `model_type=layerwise` + `generator_core=action_flow` 与 `understander_backend=gemma3`，训练、评估和服务不识别 `dm05` runtime identity。只有保留官方完整结构、权重与输入/动作合同的导入产物才对应 DM0.5，任意 Gemma3 action-flow 配置不自动成为 DM0.5；对应关系与验证边界见[模型总览](../models/index.md#external-model-correspondence)。

## 公共接口

| 接口 | 用途 |
|---|---|
| `build_understander_backend(...)` | 按显式名字或 checkpoint config 构建 VLM backend |
| `UnderstanderRuntime.build_context(...)` / `refresh_context(...)` | 构造 understanding context，并在其他组件插入 token 后刷新 backend-owned 派生 mask |
| `prepare_processor_for_visual_memory(...)` | 在 `video_vit` 时对齐 image/video processor |
| `LayerAlignedDecoderAdapter` | 提供 decoder layer、Q/K/V、MLP 与 norm 的稳定访问合同；layerwise 等模型架构只是消费者 |
| `VisualMemoryHost` | 由 backend 暴露当前视觉塔上的 native/video_vit hook |

Backend 可以拥有 VLM 专属 LoRA target、mRoPE、DeepStack、placeholder scatter 和视觉 forward；它不能定义整个 understander stream 的生命周期，也不能实现 action loss、simulator adapter 或 family generator。

Qwen3-VL 的 attention 投影宽度由 checkpoint 的 `num_attention_heads × head_dim` 决定，可以不同于
residual stream 的 `hidden_size`。初始化保留这两个独立维度，Generator 通过既有 decoder adapter 读取真实投影尺寸；不能用 `hidden_size / num_attention_heads` 覆盖 checkpoint 已声明的 `head_dim`。

## 选择与恢复

Model YAML 可以显式选择 backend：

```yaml
model:
  model_type: layerwise
  generator_core: action_flow
  understander_backend: qwen3_vl
  vlm_path: outputs/checkpoints/qwen3-vl
```

配置和 `--vlm-backend` 只接受上表的正式名称；配置还允许 `auto`。别名、大小写变体、连字符写法和空字符串均会报错。外部 Hugging Face `model_type` 与 architecture 标记由独立的 `config_markers` 识别，不作为运行时名称。

配置字段保留 `understander_backend`，因为它表示“为 understander 选择哪个 backend”；catalog kind 和 CLI 使用更精确的 `vlm_backend`。`understander_backend: auto` 会根据 checkpoint config marker 推断。新训练和新 checkpoint 应保存规范化后的 backend 名字；eval/server 从 checkpoint-local config 恢复，不用仓库默认值覆盖。

Model YAML 在 `understander_backend` 选择后端。`vlm_config.backend` 由 checkpoint 保存为组件元数据，已有 checkpoint 继续按该约定读取。

`vlm_config.attn_implementation` 保存 VLM 文本及提供方默认 attention 选择。Layerwise action-flow 的显式视觉覆盖用 `operators.vision_attention`，动作 suffix 用 `operators.mot_attention`。例如可在 Gemma3 的模型配置中声明：

```yaml
model:
  operators:
    vision_attention: {numerics: provider_default, backend: auto}
```

Gemma3 的视觉 `auto` 在可用 CUDA、FP16/BF16 和 `flash_attn` 时解析为 `flash_attention_2`，其他环境使用`sdpa`。Gemma3 文本的 `auto` 使用 `sdpa`。视觉 FlexAttention 可显式选 `torch_flex_attention`，文本
FlexAttention 由 `vlm_config.attn_implementation.text_config` 的 `flex_attention` 选择。

CLI 发现和组合：

```bash
enactive model components --kind vlm_backend
enactive model components --kind vlm_backend --model-type layerwise
enactive model compose <base-model> --vlm-backend qwen3_vl
```

Compatibility check 校验所需接口与实际张量维度；不以 VLM 名字限制模型模板。`auto` 会识别嵌套文本配置，例如 PaliGemma2 的外层仍为 `paligemma`，通过 `text_config.model_type=gemma2` 解析为正确后端。原生 decoder 前向保留各后端的 mask、softcap、滑窗、RoPE 和 DeepStack 语义；新增适配应测试逐层 K/V 与原生前向的一致性。

### PaliGemma checkpoint 的位置与文本编码

`paligemma` 的原生 VLM 调用支持下列 checkpoint-local `vlm_config` 字段；加载时恢复，缺省值保留既有行为。离线导入器根据源权重的输入合同写入这些字段：

| 字段 | 默认值 | 合同 |
|---|---|---|
| `position_id_offset` | `0` | 整数；无缓存内容的 prefill 和 teacher-forced forward，在 HuggingFace position IDs 上加该偏移 |
| `cached_position_id_offset` | `0` | 整数；已有 K/V 内容的增量解码使用独立的位置偏移 |
| `separate_final_newline` | `true` | 布尔；raw-text prompt 末尾换行是否单独分词；`false` 将包括末尾换行的整串交给 tokenizer |
| `add_bos_token` | 不覆盖 | 可选布尔；processor 加载完成后恢复 tokenizer 的 BOS 行为，避免 processor 构造时重置该值 |

例如，`position_id_offset: -1` 与 `cached_position_id_offset: 0` 使前缀从位置 `0` 开始，保持原生缓存解码位置。两个偏移独立保存，不从 checkpoint 名字推断。原生 processor prompt hook 的文本长度上限取 checkpoint `max_token_len`，缺省为 `200`；
BOS/EOS 是否自动添加由 checkpoint tokenizer 配置拥有；若 processor 构造过程会重置 BOS，
checkpoint 可显式保存上述 `add_bos_token` 覆盖值，缺省时不修改 tokenizer。训练 collator 与默认 policy runtime 复用同一 raw-text processor hook，保持 token 和图像输入一致。

这些字段只定义位置和分词合同。算子计算精度、参数存储精度和 attention 实现仍由各自配置控制；跨框架的 BF16 logits 不因此获得逐元素一致性保证。

## 与 Visual Memory 的边界

VLM backend 回答“当前模型的图像如何进入视觉塔和 language stream”；Visual Memory 回答“使用 native 视觉路径，还是给视觉塔增加跨帧 temporal memory”。

| 顺序 | Owner 与产物 |
|---:|---|
| 1 | `visual_memory` strategy 选择视觉历史策略 |
| 2 | VLM-owned `VisualMemoryHost` 接收策略并调用 backend-specific vision forward |
| 3 | backend 将视觉输出整理为 understander context |

因此 Qwen3-VL 的 packed `grid_thw` 实现保留在 `qwen3_vl.py`，sequence-shaped ViT 的跨 backend 复用 primitive 放在 `components/visual_memory/`。

## 新增 Backend

1. 在 `enactive/modeling/components/vlm/<name>.py` 实现薄 `VLMBackend` adapter。
2. 在 `vlm/names.py` 的唯一 registry 声明 module、class、config markers、summary 和兼容 family。
3. 实现目标 family 所需的 processor、context builder、decoder 与 visual-memory host 能力。
4. 添加 checkpoint config 推断、native visual path 和必要的 `video_vit` smoke。
5. 运行 `enactive model components --kind vlm_backend`，确认 catalog 自动出现新 backend。

新增 VLM backend 不得创建新的 layerwise/conditioned 模型类、trainer、checkpoint loader 或 policy server。
