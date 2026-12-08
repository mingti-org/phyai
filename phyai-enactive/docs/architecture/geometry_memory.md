# 几何记忆

Geometry memory 是 Enactive understander 的可选几何记忆输入路径。它把历史 RGB 窗口编码成一组 Qwen-compatible continuous tokens，用来给 layerwise 的 action-flow 或 video-action-flow 生成核心提供长期几何上下文。

它不替代 action-flow generator，也不改变 action target、FAST tokenizer、flow matching loss 或 canonical h16 action 语义。

当前主线设计：

![当前指令与 RGB 进入 Qwen Understander；历史 RGB 经 Geometry Backend、Token Projector 形成 Geometry Tokens 并注入 Understander；action-flow generator 同时读取 State 与 Action History，输出 Canonical Action。](../assets/images/architecture/geometry-memory-chain.png)

*Geometry Memory 只提供历史几何条件；Qwen 仍拥有当前视觉与语言融合，action-flow generator 仍拥有动作生成。*

## 设计边界

Geometry memory 是 layerwise action-flow 的条件输入来源：

- Qwen-VL 仍负责语言与当前帧视觉融合。
- VGGT-Omega 或其他几何后端消费历史帧窗口。
- `GeometryTokenProjector` 将后端 token 映射到当前 VLM 的隐藏维度。
- action-flow generator 通过共享的 MoT 跨路径注意力读取由此得到的理解上下文。

它不会：

- 直接生成动作；
- 改变动作维度或 horizon；
- 修改 `LayerwiseFlowMatchingGenerator`；
- 要求在 Qwen tokenizer 中新增特殊 token embedding；
- 要求普通的 `geometry_memory.enabled=false` 训练安装 VGGT 依赖。

## 核心文件

| 路径 | 职责 |
|---|---|
| `enactive/modeling/components/geometry_memory/base.py` | 后端中立的 `GeometryMemoryEncoder`、`GeometryMemoryOutput` 与 `GeometryTokenProjector` |
| `enactive/modeling/components/geometry_memory/config.py` | 配置归一化与默认值（锁定为 VGGT-Omega 256 text-aligned 变体） |
| `enactive/modeling/components/geometry_memory/factory.py` | 构建 disabled、mock 或 VGGT-Omega 后端 |
| `enactive/modeling/components/geometry_memory/vggt_omega.py` | 已安装 VGGT-Omega 代码包的适配器 |
| `enactive/modeling/models/common/enactive_base.py` | 运行几何后端/投影器并暴露共享的几何投影辅助方法 |
| `enactive/modeling/models/layerwise/action_flow/runtime.py` | 将几何 embedding 传入共享的理解上下文构建器 |
| `enactive/modeling/models/layerwise/video_action_flow/runtime.py` | 在 MoT 打包前将 video-action-flow 的 prompt 标记区间替换为投影后的几何 embedding |
| `enactive/modeling/components/vlm/context.py` | 将显式几何标记区间替换为连续几何 embedding |
| `enactive/modeling/components/vlm/qwen3_vl.py` | 构建 Qwen 理解流 embedding、当前图像特征以及几何 token 插入 |
| `enactive/core/prompt/layout.py` | 将 `geometry_tokens` 布局项渲染为 `<geometry>` 标记 |
| `scripts/configs/prompts/cot_current_vggt_hist.py` | Prompt：当前 RGB + 几何标记 + 历史 token + 指令 |
| `scripts/configs/prompts/cot_current_vggt_hist_videovit.py` | 在上述基础上额外增加 video_vit 当前帧 token 标记（叠加路径） |

## Prompt 标记

该标记为纯文本：

```text
<geometry>
```

在训练与评估期间，代码会定位该标记对应的 token 区间，并将该区间替换为投影后的几何 embedding。

这无需扩充 Qwen tokenizer 词表或增加特殊 token embedding 行，即可提供受控的融合位置。

推荐布局：

```python
USER_CONTENT_LAYOUT = [
    {"type": "image", "source": "current_image", "optional": True},
    {"type": "geometry_tokens", "optional": True},
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]
```

action-flow 使用的共享理解上下文构建器在未提供标记区间时也可追加几何 embedding，但设计预期路径仍是标记替换。video-action-flow 强制要求标记替换，且当前要求标记 token 区间长度与投影后的几何 token 数量一致，从而保持 MoT 打包索引显式且不变。

## 图像路由

对于预期的 VGGT 路径：

```yaml
visual_memory: {type: native}
geometry_memory:
  type: vggt_omega
  vlm_current_image_only: true
```

这意味着：

- Qwen-VL 通过常规图像路径仅接收当前 RGB 帧。
- 完整的 `understander` 历史窗口送入 geometry memory。
- 历史文本/动作 token 仍可在几何标记之后正常渲染。

这与历史帧进入 VLM 视觉编码器的 `video_vit` 不同；启用 VGGT geometry memory 后，历史帧会转而编码为几何 token。

`video_vit + geometry_memory` 同样是一条受支持的叠加路径（`enactive_layerwise__qwen3_vl_action_video_vit_gen_state_vggt_omega_geometry.yaml`）：当前帧同时经过 Qwen-VL native 与 video_vit 时序编码器，而完整历史窗口同时送入 VGGT-Omega。该设计有意保留两条历史视觉路径，用于验证 VGGT 几何信息是否能在 ego-motion 路径之上带来额外增益。

## VGGT-Omega 后端

Enactive 使用已安装的 `vggt_omega` 代码包。请将其安装在与训练和推理相同的环境中；模型配置只包含权重资产与几何参数，不包含 Python 源码路径。加载 checkpoint 从不修改 `sys.path`，也不依赖同级参考代码仓。

所有模型级几何配置均归属 `geometry_memory` 映射。扁平的 `geometry_memory_*` 训练参数及模型/checkpoint 字段会被拒绝，加载前须将其迁入映射中；例如权重资产使用 `geometry_memory.model_path`，投影输入宽度使用 `geometry_memory.projector.input_dim`。

同步 Enactive 环境后，安装锁定版本的可选后端：

```bash
uv pip install --no-deps 'vggt-omega @ https://github.com/facebookresearch/vggt-omega/archive/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6.tar.gz'
python -c 'from vggt_omega.models.vggt_omega import VGGTOmega'
```

[上游包元数据](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/pyproject.toml)要求 NumPy 低于 2，而 Enactive 的 OpenCV 栈使用 NumPy 2。`--no-deps` 用于保留 Enactive 已解析的运行时依赖。在启动完整几何训练前，请先在该环境中验证可选后端；仅执行 import 检查不会加载权重。

封装层锁定为 **256 text-aligned** VGGT-Omega 变体（`vggt_omega_1b_256_text.pt`），并按上游 README 要求以 `VGGTOmega(enable_alignment=True)` 加载。该权重在 Hugging Face 上受访问权限控制，因此可复现训练通常应使用本地目录。

示例模型配置（对齐论文的最小配置）：

```yaml
model:
  visual_memory: {type: native}
  geometry_memory:
    type: vggt_omega
    model_path: output/VGGT-Omega
    vlm_current_image_only: true
runtime:
  prompt_path: scripts/configs/prompts/cot_current_vggt_hist.py
```

配置层自动补齐的默认值如下（见 `geometry_memory/config.py`）：

- `checkpoint_filename: vggt_omega_1b_256_text.pt`
- `image_resolution: 256`（README 对 text-aligned 变体的推荐值）
- `use_text_alignment_embedding: true`（README 建议读取 `predictions["text_alignment_embedding"]`）
- `enabled: true`（由 `type != "none"` 自动隐含）
- `frozen: true`

封装层仅读取 VGGT-Omega 的聚合器（aggregator）registers：

```text
aggregator output[-1] layout: [B, frames, 1 + 16 + P, 2*embed_dim=2048]
                              ^   ^      ^    ^
                              |   |      |    patch tokens (unused)
                              |   |      registers (kept)
                              |   camera token (skipped)
                              |
                              cached at the final layer
```

代码切片 `[:, :, 1:patch_token_start]` 以仅保留每帧的 16 个 registers。当 `use_text_alignment_embedding=true` 时，会在整个窗口前额外拼接一个语言对齐的场景 embedding。

封装层最终输出：

```text
tokens:     [B, frames * 16 + (1 if text_alignment_embedding else 0), 2048]
token_mask: [B, tokens_per_window]   # all True
```

由于 Enactive 既不使用 VGGT 的深度输出也不使用位姿输出，封装层在加载后会关闭未使用的 VGGT 头：

```text
model.camera_head = None
model.dense_head = None
```

聚合器以及（启用时的）`text_alignment_head` 保持完好。

两者均继承外层运行时的计算精度。模型设备放置与参数 dtype 在分布式包装之前即已确定；几何前向传播不会移动或重铸参数。在锁定版本上游头的 `token_norm` 输入处，由于上游会无条件提升 token 精度，适配器会将其对齐到当前归一化参数的 dtype；这在保证原生 FP16/BF16 正常执行的同时，将算子 autocast 交由调用方控制。冻结的几何特征仍为普通张量，以便可训练的几何投影器通过自身参数正常反传梯度。

## GeometryTokenProjector

一个轻量级逐 token 投影器，将 VGGT register/alignment token 映射到 Qwen 隐藏维度：

```text
VGGT tokens [B, N, 2048]
        |
        v
Linear(2048 -> Qwen hidden)
        |
        v
Dropout
        |
        v
LayerNorm
        |
        v
geometry embeddings [B, N, Qwen hidden]
```

启用 text alignment 时 `N = frames * 16 + 1`，否则为 `frames * 16`。投影器在 `__init__` 中即刻初始化，这是有意设计，目的是让 DeepSpeed 在包裹模型前看到稳定的 `named_parameters()` 集合。

## 训练行为

典型训练流程：

1. 正常加载 layerwise action-flow / Qwen。
2. 从配置的本地路径或缓存加载冻结的 VGGT-Omega。
3. 关闭未使用的 VGGT 头（`camera_head`、`dense_head`）。
4. 按 runtime 配置训练 Qwen 理解流与 action-flow 生成器，并将几何投影器作为模型一部分同步训练。
5. 默认保持 VGGT-Omega 冻结。

默认不要全量微调 VGGT-Omega。若冻结几何 token 被证实有效，后续再考虑 LoRA 或 adapter 微调。

## 图像预处理

封装层在 `_prepare_images` 中复现了上游 `load_and_preprocess_images(mode="balanced", image_resolution=256)` 的尺寸规则：在不做方形裁剪、保持每帧纵横比的前提下，使总 token 数接近 `(256/16)^2 = 256`。对于典型的 270x480 understander 帧，输出为 192x336 张量（252 个 patch）。输入经浮点归一化至 [0, 1]；ImageNet 均值/方差归一化由聚合器内部完成。

## 推荐消融实验

可通过以下消融验证模型是否真正利用了几何记忆：

- 在评估阶段丢弃几何 token。
- 在不同样本之间打乱几何 token。
- 在送入 VGGT 前打乱历史帧顺序。
- 用当前帧重复填充整个历史窗口。
- 开关 `use_text_alignment_embedding`，单独衡量语言对齐读出项的贡献。
- 在相同数据、相同统计量与相同评估样本 ID 下，对比 `visual_memory.type: native` + VGGT 与最强 video_vit ego-motion 基线。
- 对比叠加路径（`video_vit + VGGT`）与任一单独分支，并分别测试在 video_vit 当前帧 token 上是否启用逐样本模态 dropout。
