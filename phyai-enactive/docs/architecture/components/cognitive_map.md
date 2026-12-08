# 认知地图

Cognitive Map 是 layerwise cores 可选的 model-scope 历史表示组件。它把已有因果窗口中的 pose、frame gap 和 pooled visual features 压缩成少量 continuous tokens，再替换 prompt 中的 `<cognitive_map>` marker。

它不是 SLAM 系统，也不保存跨 episode 世界状态；输入只来自当前训练/推理请求已经拥有的因果历史。

## 当前实现

| Type | 状态 | 说明 |
|---|---|---|
| `none` | stable | 关闭 Cognitive Map |
| `slot_mlp` | stable | 固定历史 slots 经 per-slot MLP 和 flatten MLP 生成 map tokens |

![因果历史中的位姿增量、帧间隔和视觉特征依次经过固定 slots、Slot MLP 与 Map Tokens，最后进入 Understander Prompt。](../../assets/images/architecture/cognitive-map-flow.png)

*Cognitive Map 只压缩当前请求已有的因果历史，不维护跨 episode 的 SLAM 或世界状态。*

v0 使用固定 slot MLP，不使用自由 attention。这样保留历史位置身份并限制参数规模；是否改善导航必须通过 canary 和输入 ablation 验证。

## 配置

```yaml
model:
  cognitive_map:
    enabled: true
    type: slot_mlp
    num_slots: 8
    num_tokens: 4
    visual_dim: 256
    grid_dim: 48
    meta_dim: 8
    hidden_dim: 256
    dropout: 0.0
    freeze_visual_vit: true
    zero_current_visual: true
```

| 字段 | 含义 |
|---|---|
| `num_slots` | 保留的因果历史 slot 数；过长窗口从尾部截取，不足时前补零 |
| `num_tokens` | 注入 understander 的输出 token 数 |
| `visual_dim / grid_dim / meta_dim` | pooled visual、sinusoidal pose grid 和 slot metadata 宽度 |
| `use_visual / use_grid / use_pose` | 输入分支 ablation 开关 |
| `zero_current_visual` | 当前 slot 的 visual feature 置零，避免重复当前帧视觉 |

Model YAML、Config Studio 验证和 `--set` 统一使用 `model.cognitive_map`。将旧 YAML 的`cognitive_map_*` 移入分组并去掉前缀，将 `freeze_landmark_vit` 改为 `freeze_visual_vit`。旧 YAML 同时使用两种写法时，保留已生效的分组值。已有 checkpoint 仍按历史规则读取。`cognitive_map: true` 是分组选项的简写，使用默认的 `slot_mlp`。省略配置时默认关闭。

```bash
enactive model components --kind cognitive_map --model-type layerwise
enactive model compose <layerwise-base> --cognitive-map slot-mlp
```

## Owner 与边界

| 路径 | 职责 |
|---|---|
| `enactive/modeling/components/cognitive_map/config.py` | type、默认值和严格 normalization |
| `enactive/modeling/components/cognitive_map/base.py` | output contract、null encoder、slot MLP encoder |
| `enactive/modeling/components/cognitive_map/factory.py` | 唯一 encoder factory |
| `enactive/modeling/models/common/enactive_base.py` | 按模型 hidden size 建立组件并暴露公共接入点 |
| `enactive/core/prompt/layout.py` | `<cognitive_map>` marker layout |

Cognitive Map 不应读取 future action、GT path 或本步 summary label，也不应实现 visual-memory temporal attention。Visual Memory 保留历史视觉融合；Geometry Memory 使用外部几何 encoder；Cognitive Map 只压缩当前因果窗口的 slot 表示。

两种 layerwise core 共用 backend-owned 历史视觉池化，支持五种已实现 VLM。输出为 `[batch, time, understander_hidden_dim]`；同一时间的多个视角按 sample/view 映射聚合，缺少历史时不会复制当前帧冒充历史。`freeze_visual_vit=true` 仅停止这条历史视觉路径的 ViT 梯度，认知图投影仍可训练；`zero_current_visual=true` 在认知图中清零当前 slot 的视觉特征。视频动作核心的训练与 cached 推理使用同一 geometry/cognitive token 注入、span 与可见性合同。若关闭理解视觉塔，同时启用 `cognitive_map.use_visual`，配置会报依赖冲突；可以开启视觉塔或关闭认知图视觉分支，保留 pose/grid 分支。这个约束不依赖所选 VLM 名称。

## 验证

至少比较：关闭 map、打乱 slot 顺序、移除 visual 分支、移除 pose/grid 分支、重复当前帧，以及固定样本的 open-loop/closed-loop 指标。只有输入扰动和闭环行为同时支持，才能声称模型使用了 map tokens。
