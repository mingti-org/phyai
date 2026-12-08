# 新增通用组件

通用组件是多个模型家族可以组合的能力，例如 VLM backend、视觉记忆、几何记忆、认知地图、状态输入、动作头和动作分词器。它们位于 `enactive/modeling/components/`，但组件内部的具体使用位置仍由模型 family hook 决定；catalog 只保存可枚举元数据，不构造模型。

## 组件还是模型家族

| 变化 | 应新增 |
|---|---|
| 换一个 HuggingFace VLM，但 Generator 和训练 contract 不变 | VLM backend |
| 新的历史视觉聚合、几何 token、地图编码 | 通用组件 |
| 新辅助 action head | 通用 action head |
| 新的 action token 编码算法 | action tokenizer |
| Generator 结构、forward contract 或 checkpoint 布局根本不同 | 模型家族 |

不要为了新增一个组件复制现有模型架构。反过来，只有一个模型会用的内部 block 不应伪装成全局组件。

## 三种配置 Scope

`ComponentSpec.config_scope` 只有三种值：

| Scope | 用途 | 例子 |
|---|---|---|
| `family` | 由模型家族固定，不能任意插接 | Generator 主结构 |
| `model` | checkpoint 加载必须知道 | `visual_memory.type`、geometry memory 结构 |
| `runtime` | 训练/推理过程选择，不属于模型结构 | action tokenizer recipe |

组件参数必须放在对应 YAML 层。model scope 的结构需要写入 checkpoint `config.json`；runtime scope 若产生加载资产，应写 checkpoint-local sidecar，而不是把来源路径塞进模型 config。

## 示例：新增 Geometry Memory

假设新增 `sparse_voxel`，输入历史图像和 pose，输出统一 `GeometryMemoryOutput`。

### 实现 Contract

新增 `enactive/modeling/components/geometry_memory/sparse_voxel.py`：

```python
import torch

from enactive.modeling.components.geometry_memory.base import (
    GeometryMemoryEncoder,
    GeometryMemoryOutput,
)


class SparseVoxelGeometryMemoryEncoder(GeometryMemoryEncoder):
    def __init__(self, config: dict):
        super().__init__()
        self.num_tokens = int(config.get("num_tokens", 32))

    def forward(
        self,
        images: torch.Tensor | None = None,
        *,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        arc_gap_m: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> GeometryMemoryOutput:
        tokens, mask = build_sparse_voxel_tokens(
            images=images,
            pose_delta=pose_delta,
            intrinsics=intrinsics,
            num_tokens=self.num_tokens,
        )
        return GeometryMemoryOutput(tokens=tokens, token_mask=mask)
```

组件返回 canonical token contract，不应知道 PaliGemma、Qwen 或某个 Generator 的 hidden size。投影到 VLM hidden space 继续复用 `GeometryTokenProjector`。

### 配置与 Factory

在 `geometry_memory/config.py` 增加允许类型和严格参数归一化；在 `factory.py` 增加唯一构造分支：

```python
if cfg["type"] == "sparse_voxel":
    from enactive.modeling.components.geometry_memory.sparse_voxel import (
        SparseVoxelGeometryMemoryEncoder,
    )

    return SparseVoxelGeometryMemoryEncoder(cfg)
```

只有 factory 按组件类型分派。模型、trainer、数据和 inference handler 都只调用 `build_geometry_memory_encoder()`。

### Catalog 元数据

在 `enactive/modeling/components/catalog.py` 增加 summary、兼容 model types、`requires/provides` 和配置位置。catalog 枚举必须是轻量操作，不能下载权重或实例化 torch module。

完成后应能看到：

```bash
enactive model components --kind geometry_memory
```

### 模型 Hook

如果现有 family 已经消费 `GeometryMemoryOutput`，不修改 family 主流程。只有 contract 增加了新的可选能力时，才在 `EnactiveBase` 或对应 family 的 component hook 接入一次；禁止在 trainer 中写：

```python
if geometry_memory_type == "sparse_voxel":
    ...
```

## 新增 VLM Backend

VLM backend 是 Understander 的可复用实现，不是 action-flow 专属 adapter。新增 backend 时：

1. 在 `enactive/modeling/components/vlm/<name>.py` 实现 `VLMBackend`。
2. 在 `enactive/modeling/components/vlm/names.py` 的 `UNDERSTANDER_BACKEND_SPECS` 注册 module、class、HF config markers 和兼容 family。
3. 由 backend 创建 VLM-specific `VisualMemoryHost` 与 layer-aligned decoder capability。
4. 继续复用 `build_understander_backend()`、统一 processor 对齐和模型 family。
5. 测试显式名称、`auto` config 推断、processor、checkpoint 保存/加载和至少一个 forward。

具体类方法和初始化示例见[新增模型的 VLM Backend 小节](./add_model.md#add-vlm-backend)。不要把 backend 选择复制进 init exporter 或训练脚本。

## 新增视觉记忆或认知地图

这两类扩展与 geometry memory 使用同一模式：

| 扩展 | Contract | 类型 owner | Factory |
|---|---|---|---|
| visual memory | `visual_memory/base.py` | `visual_memory/config.py` | `visual_memory/factory.py` |
| cognitive map | `cognitive_map/base.py` | `cognitive_map/config.py` | `cognitive_map/factory.py` |

视觉记忆 adapter 只拥有历史视觉策略；VLM-specific 取特征方法属于 `VisualMemoryHost`。因此新增 VLM 不需要复制每种视觉记忆，新增视觉记忆也不应按 VLM 名称分支。

## 新增动作头或动作分词器

动作头属于模型结构，必须声明输入 hidden contract、输出字段、loss 和 checkpoint 参数。辅助 head 的 loss 由模型返回给共享 Trainer，不能新建 Trainer。

动作分词器属于 runtime 编码策略，实现 `ActionTokenizerBase` 的 encode、vocab 和可序列化配置 contract，并在 `fast_tokenizer` 的唯一 factory/允许类型中注册。训练后所需 tokenizer 资产必须打包进 checkpoint sidecar，在线加载不能依赖训练机器上的源目录。

## 测试清单

1. 配置归一化拒绝未知类型、未知字段和错误 scalar 类型。
2. factory 对每个注册类型可构造；`none`/disabled 路径不增加参数。
3. catalog 能枚举组件，`compatible_model_modes` 和实际 validation 一致。
4. CPU shape/dtype/device test 覆盖空输入、mask 和 batch。
5. checkpoint round-trip 不缺参数、不产生 unexpected keys。
6. 至少一个真实 family forward 验证组件确实被消费。
7. 多 GPU 构造顺序一致，lazy module 在 optimizer/ZeRO 包装前完成。

```bash
enactive model components
.venv/bin/python -m pytest -q \
  tools/ci/test_architecture_ownership_contract.py \
  tools/ci/test_config_validation.py \
  tools/ci/test_model_registry_contract.py
```

测试文件名以仓库当前实际用例为准；新增组件时还要在 `tools/ci/` 增加自己的 contract test，并同步[通用能力与组件](../architecture/components/index.md)和相关 Skill。
