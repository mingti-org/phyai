# 视觉记忆

Visual Memory 是 VLM understander 的可插拔视觉特征策略槽位，不是 `video_vit` 的别名。当前唯一 factory 注册 `native` 和 `video_vit` 两种互斥策略；layerwise 的 action-flow、带 ViT 的 video-action-flow 与 understander 通过同一套 adapter 接入，模型和 VLM backend 只提供各自的 host 能力。

本文只描述稳定配置、接口和实现边界。阶段性实验数据、失败路径和待验证假设可以保存在本地 `experiment_log_pi.md`；该文件由 Git 忽略，干净 checkout 不包含它，也不作为公开架构合同或 CI 依赖。

![Pi0.5 visual memory training and online manipulation inference flow](../assets/images/architecture/pi05-training-inference-flow.png)

上图是基于 Pi0.5 初始化的操控示例：`layerwise + action_flow + video_vit + current_only`，`state_input_mode=und`，在线采用 causal temporal attention 和同步 action chunk。训练图展示动作
flow-matching 主链，未展开可选 LM loss、RTC 或其他模型 family，不能当作全项目的唯一结构。`Vc` 表示当前图像槽位数，`Vm` 表示启用历史的视角数，`T` 表示采样时间点数；例如三路相机全部读取六个时间点时为 `Vc=Vm=3, T=6`。历史也可只选部分相机，实际值以模型及 checkpoint 合同为准。

输入适配在共享 collator 内执行，之后组装 batch 和 token；Pi0.5 的 model-ready 路径不需要再经过一个独立的 HF Processor。训练 batch 的当前图像 `[B,Vc,C,H,W]` 在进入 ViT 前展平为`[B*Vc,C,H,W]`；在线单样本直接提供 `[Vc,C,H,W]`。历史保持 `[B,Vm,T,C,H,W]`。ViT 只返回历史窗口最后一帧的特征，回填选中的当前图像 token。当前机器人状态继续由 `state_input_mode` 输入；视觉历史不再生成历史状态 token。图中的在线历史使用默认 timestamp 取样；其他采样方式也保留当前帧，历史不足时可重复首帧。成功构造响应后才提交待定历史，同一 episode 内保留，reset 时清空。客户端按执行窗口消费动作 chunk，未必执行整段。

对应的 Graphviz 源文件与无损 SVG 版本分别为 [`pi05-training-flow.dot`](../assets/images/architecture/pi05-training-flow.dot)、[`pi05-inference-flow.dot`](../assets/images/architecture/pi05-inference-flow.dot)、[`pi05-training-flow.svg`](../assets/images/architecture/pi05-training-flow.svg) 和 [`pi05-inference-flow.svg`](../assets/images/architecture/pi05-inference-flow.svg)。

## 配置边界

Visual Memory 改变视觉 feature 的构造方式，因此属于 model config：

```yaml
model:
  visual_memory: {type: native}
```

需要 ViT 内时序压缩时显式选择：

```yaml
model:
  visual_memory:
    type: video_vit
    temporal_attention_every: 4
    temporal_causal: true
    temporal_attn_mode: joint_causal_replace
    output_mode: current_only
```

Model YAML、Config Studio 验证和 `--set` 只接受 `model.visual_memory`。将旧 YAML 的`visual_memory_type` 移到 `visual_memory.type`，将 `video_vit_*` 移到 `visual_memory` 并去掉前缀。例如，使用 `--set model.visual_memory.pose_dim=0`。已有 checkpoint 仍按历史规则读取这些别名。迁移同时使用两种写法的旧 YAML 时，保留原来生效的值。通常分组值优先，但非默认的`video_vit_temporal_weight_sharing`、`video_vit_temporal_placement` 和 `video_vit_pose_dim` 曾覆盖分组值。

五种视觉 backend 都支持 `same_patch`、`joint_causal` 和 `joint_causal_replace`。
Pali/Gemma 的原生 prompt 没有视频 placeholder，当前只支持 `current_only` 输出；
Qwen 还可通过原生视频 placeholder 使用 `full_tokens`。导航训练、开环评估和在线推理都会保留短历史：`current_only` 在只有 1 或 2 帧时也构造独立 memory 输入，LLM 只接收当前图像。`full_tokens` 保留全部视觉 token，沿用训练布局：
1–2 帧作为图像，3 帧及以上将历史帧作为视频、当前帧作为图像。只有一个历史帧时没有历史帧之间的时序注意力，图像与单帧视频的视觉特征等价；它仍作为独立 token 输入 LLM。`full_tokens` 的位姿和时间差在公共视觉适配层按实际视频所属样本对齐：当前图像单独出现时，视频只消费历史部分；纯视频保留完整时间窗。混合批次中的纯图像样本不会影响其他视频的元数据。替换模式复用公共时序注意力和原生 FFN，在选中层跳过原空间注意力。它不能与`before_spatial` 同时选择：同一层不能既替换空间注意力，又在该空间注意力之前执行。

历史输入由同一份 `model.visual_memory.history` 选择时间点数、采样方式和历史相机。
layerwise 两个核心与五种 VLM 都支持物理时间图像历史，模型通过`supports_observation_history` 声明能力。当前图像、历史图像与视角映射使用共享输入合同；
Qwen 的 packed patch、grid 与 DeepStack 由视觉 host 处理，Pali/Gemma 使用序列视觉塔。物理历史通过独立 memory-image 张量输入，必须选择 `current_only`；`full_tokens` 的 prompt-video路径不能代替该合同。数据源必须实际提供采样所需的时间戳；canonical 导航轨迹的
frame/pose 输入不会被猜测成物理 timestamp。当前机器人状态仍由独立的当前观测输入提供。

```yaml
model:
  visual_memory:
    type: video_vit
    temporal_attn_mode: same_patch
    temporal_weight_sharing: shared
    temporal_placement: before_spatial
    pose_dim: 0
    output_mode: current_only
    history:
      num_frames: 6
      interval_seconds: 1.0
      sampling: {mode: timestamp}
      views: all
```

`views` 也可写成有序列表，例如 `[base, left_wrist]`。模型组装后将该配置固化为 checkpoint
`visual_memory.history`，训练和部署共同读取。action-flow metadata 也只记录 `visual_memory`，不再在线读取旧的`visual_memory_history` key。config 与 sidecar 的 history 合同冲突时拒绝加载。`interval_seconds` 与采样策略一起保存在 checkpoint；非 timestamp 策略也保留该单位，在线 history 覆盖和 RL 导出不会丢弃它或改用默认值。省略 `visual_memory.history` 表示没有时间历史，适用于只使用当前相机的物理模型。导航轨迹必须明确声明
history；导航的 `native` 也可使用历史帧。没有额外的 `use_visual_memory` 总开关。物理观测历史无论按时间还是按记录选择，都要求模型支持 `supports_observation_history`。

历史关节状态输入已经移除。`history.include_proprio`、旧的 `visual_memory.include_proprio` 和`visual_memory.proprio_token_layout` 均不再是有效配置；即使写成 `false` 也会拒绝，新的配置应省略这些字段。当前机器人状态仍按 `state_input_mode` 输入，历史图像仍按 `visual_memory.history` 采样。依赖历史状态投影训练的旧权重不兼容当前模型，加载时明确报错；不能删除配置和投影参数后宣称等价转换。没有历史状态能力的旧配置若保留了 `include_proprio: false`，需先显式离线更新配置后再加载。

`visual_memory.temporal_pos_embed` 独立选择 ViT 时间位置编码：默认`fixed_sinusoidal_zero_current` 使用输入的历史时间偏移；`fixed_sinusoidal_slot_zero_current` 使用采样槽位 `[-T+1, ..., 0]`，忽略历史帧间隔，适用于按槽位位置训练的权重。`none` 或 `disabled` 关闭时间位置编码。这与历史帧选择是不同的配置轴：选取跨度为 250 帧的 10 张图像，不意味着位置编码也使用`[-250, ..., 0]`。转换历史权重时必须核对其时间编码计算并显式保留相应模式。

历史索引由 `enactive/core/common/understander_sampling.py` 的共享选择器产生。操控 history 可在分组内显式写`sampling: {mode: timestamp}`；时间间隔由同组的 `interval_seconds` 提供，省略策略时使用按秒取样。`num_frames` 和 `interval_seconds` 只在 history 顶层声明，不能在 `sampling` 内重复声明。操控还支持按观测记录取样的 Ebbinghaus、均匀、最近记录、固定 stride 和随机策略；支持范围与时间语义见[操控历史采样](#manipulation-history-sampling)。导航也由同一个 history 合同选择 frame/arc/random 策略。原生视觉与 video_vit 的时间历史都只在 `model.visual_memory.history`声明，再传给数据 reader。Data 和 checkpoint runtime 的 `understander_sampling` 会被拒绝，不会自动迁移或从 Prompt 的图像数量推断。

`history.num_frames` 是历史时间点数 T 的唯一声明，不从 Prompt 的 `NUM_UNDERSTANDER_IMAGES`或 runtime 帧数提示推断。三路当前相机不是三个历史时间点；当前相机槽位与顺序仍由 prompt、Data 映射和
adapter 输入布局确定。`history.views` 只选择其中哪些相机读取历史：操控可选 base/wrist；当前导航消费者只支持 `[front]`。导航侧后相机请求历史时会明确报错，不能静默降成 front。未选择历史的当前相机仍照常输入。

训练时可通过 `--set model.visual_memory.history=...` 覆盖采样合同，例如十帧弧长采样导航历史：

```bash
enactive train --init "$INIT_CHECKPOINT" --set 'model.visual_memory.history={num_frames: 10, views: [front], sampling: {mode: arc_eqfar, k: 3.0}}' --dry-run --print-cmd
```

旧 checkpoint 的 runtime sampler、`visual_memory_history` 和 Prompt 帧数不再作为在线历史来源。确认训练合同后，使用[显式离线转换](#historical-checkpoint-conversion)写入 `visual_memory.history`；loader 不进行隐式迁移。

### 在线实验覆盖

默认部署与 RL 都恢复 checkpoint 的 history。需要单次对照时，policy server 只接受一个 JSON 入口：

```bash
ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE='{"sampling":{"mode":"latest","include_start":false}}' \
  enactive online server <checkpoint>
```

RL 使用相同的 mapping：

```yaml
model:
  visual_memory_history_override:
    sampling: {mode: latest, include_start: false}
```

覆盖是局部合并：未写字段保持 checkpoint 值，`sampling` 一旦给出便替换整份策略，不把旧的 `k` 或`choices` 混进新模式。允许覆盖 `num_frames`、`sampling`、`interval_seconds` 和 `views`；覆盖不会创建新的模型参数。没有基线 history 时，必须完整提供 `num_frames`、`views`、`sampling`，不能猜测帧数或相机。有效值仍经过同一采样和消费者能力校验。显式覆盖 `sampling` 时固定使用该实验策略，高策不能再切换采样 profile；只覆盖帧数或视角时，高策仍可选择 checkpoint 已声明的 profile。`interval_seconds` 控制 timestamp 的目标间隔；操控各采样模式还用它归一化真实时间差，因此改变它也会改变模型收到的 gap 数值。

状态与产物记录 `checkpoint_history`、`history_override`、`effective_history` 和 `source`，便于复现实验；覆盖不会改写 checkpoint。旧 `ENACTIVE_SIM_UNDERSTANDER_SAMPLING_*`、`ENACTIVE_SIM_HISTORY_SCHEDULER*`以及 RL 的独立 history scheduler/sampling 字段已退休，设置后直接报迁移错误。

训练策略仍放在 train runtime，例如 prompt、context mix、batch、优化器和保存间隔。模型配置不得记录某次实验的样本数、训练步数或输出目录。

## 策略合同

视觉特征入口统一经过 `enactive/modeling/components/visual_memory` adapter：

| 类型 | 稳定语义 |
|---|---|
| `native` | 完全沿用当前 VLM backend 的原生视觉路径。Qwen3-VL 保留 DeepStack feature 和 placeholder scatter；PaliGemma2 保留 SigLIP vision tower 与 projector。 |
| `video_vit` | 让当前 VLM 的 ViT 读取完整视频窗口，在 temporal layers 中融合跨帧信息。当前导航配置使用 `joint_causal_replace`。 |

`native` 不表示没有历史视觉。单图、多图或原生视频由模型输入合同、prompt 和 VLM backend 决定；adapter 只调用 host 的原生 image/video feature hook。

两种策略位于同一个插件槽位，不能同时启用。新增跨 VLM 策略时增加一个 `VisualMemoryAdapter` 并接入唯一 factory；新增 VLM 时实现 `VisualMemoryHost`，不得复制另一套 Visual Memory registry。

## 代码所有权

Visual Memory 分成通用策略层和 backend 实现层：

| 文件 / 目录 | 职责 |
|---|---|
| `enactive/modeling/components/visual_memory/base.py` | adapter 与 host 的公共合同 |
| `enactive/modeling/components/visual_memory/factory.py` | 唯一策略 registry 和构造入口 |
| `enactive/modeling/components/visual_memory/native.py` | 通用 `native` adapter |
| `enactive/modeling/components/visual_memory/video_vit.py` | `video_vit` 策略选择、`output_mode` 校验和 backend hook 调用 |
| `enactive/modeling/components/visual_memory/config.py` | 视觉策略与分组历史配置的归一化、校验和 checkpoint 合同 |
| `enactive/modeling/components/visual_memory/temporal_vit.py` | temporal config、module 注册、pose/frame-gap 对齐和 attention primitive |
| `enactive/modeling/components/visual_memory/sequence_video_vit.py` | sequence-shaped vision tower 的复用实现 |
| `enactive/modeling/components/vlm/backend.py` | `VisualMemoryHost`、`UnderstanderRuntime` 和 processor 对齐入口 |
| `enactive/modeling/components/vlm/*.py` | backend 专有的 vision tower、feature 投影、placeholder 和 decoder 适配 |

模型外部不能直接调用 backend 的 visual-memory 私有方法。训练、eval 和 server 统一通过：

- `model.prepare_understander_processor_for_visual_memory(...)`
- `model.set_visual_memory_config(...)`
- `model.understander_runtime.build_context(...)`

`temporal_vit.py` 不包含 PaliGemma 或 Qwen 专有逻辑；`sequence_video_vit.py` 描述 sequence-shaped视觉塔，支持单视角 `[B,T,C,H,W]` 与多视角 `[B,V,T,C,H,W]` 输入，每路视角独立沿时间融合。
Qwen3-VL 使用 packed `grid_thw`，其 DeepStack、`spatial_merge_size` 和 packed forward 留在`enactive/modeling/components/vlm/qwen3_vl.py`：

```text
Qwen3-VL:  [sum(T * H * W), D] + grid_thw + spatial_merge_size + DeepStack
PaliGemma: [B*V*T, patches, D] + vision_tower + projector
```

## `native` 路径

`native` 有三个稳定用途：

- 保持预训练 VLM 的视觉语义和 token 组织方式。
- 作为 `video_vit` 的因果对照，区分时序压缩与训练、动作、状态合同的问题。
- 为不需要 ViT temporal module 的模型保持最小 checkpoint 表面。

只有 `visual_memory_type == "video_vit"` 时才允许调用 video processor 对齐逻辑。`native` 结果因该对齐而变化属于实现错误。

## `video_vit` 路径

当前稳定配置含义如下：

| 字段 | 含义 |
|---|---|
| `visual_memory.temporal_attention_every` | 每隔 N 个 ViT block 使用一次 temporal attention |
| `visual_memory.temporal_causal` | 控制 temporal attention 是否只能读取当前及历史帧 |
| `visual_memory.temporal_attn_mode` | 选择 attention 的检索范围及是否替代空间 attention，见下表 |
| `visual_memory.temporal_weight_sharing` | `independent`（默认）使用独立 temporal attention / norm，`shared` 复用该层原 attention / norm |
| `visual_memory.temporal_placement` | residual temporal attention 在空间 block 的 `after_spatial`（默认）或 `before_spatial` 执行 |
| `visual_memory.pose_dim` | 复用已有 pose projection 的输入维度，默认 `4`。设为 `0` 显式关闭，与 attention 参数共享独立 |
| `visual_memory.output_mode=current_only` | ViT 读取完整窗口，LLM 只接收当前帧 visual tokens |

| attention mode | 检索与计算结构 |
|---|---|
| `same_patch` | 同一 patch 位置沿时间做 residual attention |
| `joint_causal` | 跨帧、跨 patch 做 residual attention |
| `joint_causal_replace` | 在选中层用跨帧、跨 patch attention 替代空间 attention；当前导航配置沿用此模式 |

检索范围、参数共享、执行顺序和 pose projection 分别由各自字段控制，不能用一个来源名称同时改写。例如 `same_patch + shared + before_spatial` 表示：先用原 ViT attention/norm 做同位置时间 attention，再执行原逐帧空间 attention 和 FFN；是否额外投影 pose 由 `video_vit_pose_dim` 决定。`same_patch + independent + after_spatial` 保持原有独立参数的空间后 residual 路径。多视角历史采样与这些计算选择独立，不会隐式更改 attention 配置。

上述 residual 组合和 `joint_causal_replace` 同时由 packed Qwen 和 sequence-shaped 视觉塔实现。替换模式已有明确的替代位置；它与 `before_spatial` 矛盾，会直接报错，不会静默改成另一种模式。参数共享和执行位置固化为 checkpoint `visual_memory.temporal_weight_sharing` /
`visual_memory.temporal_placement`；旧 checkpoint 缺字段时分别保持 `independent` / `after_spatial`。`video_vit_pose_dim` 固化到已有的 `visual_memory.pose_dim`，缺省维度继续为 `4`。

`video_vit` 是完整的 ViT 时序视觉策略。gzq 的 `5c4e8b51` 中 `pi_mem` 对应上述`same_patch + shared + before_spatial`，并显式设 `video_vit_pose_dim: 0`；因此不需要额外的 attention mode。
PI-MEM 只用于说明来源，不是 model family、factory 类型、adapter 或运行时别名。来源分支的旧 `pi_mem` checkpoint 需核对完整配置；依赖历史 proprio projection 的权重已不兼容，不能删除投影参数或只重命名 attention 字符串后当作等价工件。两者无需维护两套记忆机制，也不能仅凭名字认定论文数值等价。

共享 temporal/spatial 权重并非本次才提出的结构。2026-09-12 核查的历史来源 `experiment_log_pi.md`
§3.3 / §8.1 记录过早期共享权重路径；合入前 `dd49c3bf` 的代码已使用独立 temporal 模块。本次显式拆开配置轴，默认保留后者，历史日志不作为当前默认值或效果结论的依据。

模块必须在 checkpoint load 和 optimizer 创建前注册。选择 `independent` 时，Qwen3-VL backend 注册`temporal_attn`、`temporal_norm1`，PaliGemma2 backend 注册 `temporal_attn`、`temporal_norm`。选择 `shared` 复用原模块，并在显式切换时清除残留的独立 attention/norm。

两种权重选择都能独立配置 pose projection：`video_vit_pose_dim > 0` 时注册 `temporal_pose_proj`，使用
zero-init 使未训练状态不引入 pose 偏置；维度为 `0` 时清除或不创建投影，并拒绝传入 `pose_delta`。已有非零 pose projection 的维度必须与权重一致；不匹配的覆盖会在准备阶段失败，不会静默重建或留下不可恢复的 checkpoint。只有 `shared` 加 `video_vit_pose_dim: 0` 才不新增 temporal 参数。结构切换须在 optimizer 或分布式包装之前完成。

当前导航配置保持 `joint_causal_replace`。稳定文档不根据单次 open-loop 或 closed-loop 结果宣称某个策略更强；策略变更必须同时验证输入合同、action 分布和闭环指标。

## `current_only` 数据流

`current_only` 的固定数据流为：

1. Prompt 只放各路当前帧 image placeholder。
2. 完整 understander frame window 通过 `visual_memory_pixel_values_videos` 和 `visual_memory_video_grid_thw` 单独进入 adapter。
3. Adapter 对完整窗口执行当前 VLM 的 ViT 和 temporal attention。
4. 只抽取最后一帧 token，按显式视角索引回填相应的当前 image placeholder；未选择历史的视角保留当前图像。

因此 LLM 侧 visual token 数不随历史帧数线性增长。三路相机、六个时间点仍只产生三组当前视觉 tokens。历史图像通过 ViT temporal path 影响当前帧表示，不直接拼接成 LLM 历史图像 tokens。当前 state 继续由 `state_input_mode` 选择的文本或 generator state 路径提供，不追加历史状态 tokens。

## 操控历史采样 {#manipulation-history-sampling}

`visual_memory.history` 的 `num_frames` 是每路相机的采样记录数，`interval_seconds` 是 timestamp 模式下相邻目标时间点的物理间隔，也是各操控采样模式的时间差归一化单位；`views` 指定历史相机。分组内省略字段时分别使用 `1`、`1.0`、`[base]`；完整省略分组则保持旧合同。`num_frames` 必须为正整数，时间间隔必须为正有限数；`views` 为 `all` 或非空、无重复的相机名有序列表。通用 schema 不固定相机名，实际可选集合由消费者与当前输入映射共同校验；当前操控的标准相机是`base`、`left_wrist`、`right_wrist`。重复、不存在或未接入历史的视角应报错，不能把
wrist history 固定回填到 base 图像。

`num_frames: 1` 只选择当前时刻，不引入过去图像。物理观测的 `native` 只接受单帧的无额外历史配置。`same_patch + shared + before_spatial` 且`video_vit_pose_dim: 0` 的单帧视觉计算保持原视觉路径。

数据集和在线 handler 使用同一个 `history.sampling` 配置。省略时保持 `timestamp` 默认值：以当前时刻为终点，按固定秒数向过去选择不晚于目标的最近观测，历史不足时重复最早观测。

| `sampling.mode` | 选择规则 |
|---|---|
| `timestamp` | 按 `interval_seconds` 选择物理时间点 |
| `frame_ebbinghaus` | 在当前 episode 的记录序列上按 `k` 控制的曲线选择；`k: 0` 表示全局均匀选择 |
| `frame_uniform` | 在最近 `window_frames` 条记录跨度内均匀选择，offset 按最近偶数取整；历史不足时重复首帧，不压缩窗口 |
| `latest` | 选择最近的记录 |
| `replan_sparse` | 按 `stride` 条记录向过去选择；stride 不代表秒数 |
| `random_global` | 从当前 episode 已有记录中随机选择 |
| `temporal_decay` | 按记录距离衰减的权重随机选择；`gamma` 的单位不是秒 |
| `weighted_mixed` | 按 `choices[].weight` 选择上述非 timestamp 策略之一；每个候选都必须满足操控输入合同 |

例如在已有 history 分组中设置 `sampling: {mode: frame_ebbinghaus, k: 0}` 即选择全局均匀记录。

固定窗口使用 `sampling: {mode: frame_uniform, window_frames: 250, include_start: false}`。`window_frames` 必须是正整数，表示最旧槽位与当前记录之间的跨度；它只用于 `frame_uniform`。十帧时 offset 为 `[250, 222, 194, 167, 139, 111, 83, 56, 28, 0]`，单帧时只选当前记录。`include_start: true` 仍遵循共享规则，将最旧槽位改为 episode 首帧。这类采样按记录计数，只有观测记录为 50 Hz 时 250 条跨度才对应 5 秒；在线请求频率不能代替传感器频率。`history.interval_seconds` 继续独立控制真实时间差的归一化单位，不能从窗口跨度推断。`include_start` 默认保留 episode 首条记录；需要纯最近或固定 stride 布局时显式设置`include_start: false`。共享采样器固定保留当前帧、按边界补齐历史，并在弧长策略中使用 XY 路径长度。新 Model YAML 的 `sampling` 及 `choices` 省略固定字段 `include_current`、`pad_mode`、`distance_metric` 和未使用的输入 `debug`。加载 checkpoint 时仍接受历史记录中与固定规则一致的值。操控输入没有 XY 路径合同，因此拒绝 `arc_ebbinghaus`、`arc_eqfar` 及包含它们的混合策略；不能把关节状态的前两维解释为平面位置，也不能静默回退成另一种采样。

所有模式先选择同一组索引，再同步读取各相机图像。模型收到的 `frame_gaps` 始终为`(selected_timestamp - current_timestamp) / interval_seconds`；按记录选择不等于用记录差冒充时间差。训练时一条记录是 episode 中的一行观测；在线一条记录是一次成功提交的 policy 观测。部署方需要匹配训练与在线的记录定义和观测频率，不能仅凭同一配置声称输入时序一致。

在线 handler 优先使用 observation 的 `timestamp_s`，其次使用有限的 `sensor_timestamps` 中的最大值；都没有时使用本机单调到达时间近似。一个 episode 内不能切换时钟来源或让时间倒退。各模式均保留同一时间戳的不同成功观测，与数据集中同时间戳的不同行一致；同 request ID 的重放不会再次追加。只有 policy 推理成功后才提交 history，失败请求不改变已有历史；reset、
episode 结束或客户端会话释放会清空缓存，无 High Policy 时也遵守同样生命周期。启用历史后，同一 handler 只接受一个活跃客户端，避免混合不同机器人的观测；切换客户端前需结束会话或
reset。server status 中的 `visual_memory.history` 和 `policy_image_views` 来自已加载 checkpoint/runtime，不是部署时的第二份配置。

timestamp 缓存按请求时间窗口裁剪，并保留边界采样所需的前一条观测。非 timestamp 模式保留完整
episode 历史，直到 reset 或结束；缓存会随记录数增长，不保证固定内存占用。若 client 仅每个执行
chunk 上传一帧，server 无法还原中间未上传的相机帧。使用到达时间还会包含网络与调度延迟。`stride: 30` 在 30 Hz 数据里约为一秒；线上 30 次成功观测的时间跨度取决于实际提交频率。

## Processor 对齐

`video_vit current_only` 要求当前 image placeholder 与 memory video 最后一帧具有相同 spatial grid。训练和 eval 通过 `model.prepare_understander_processor_for_visual_memory()` 分派到 backend 对齐逻辑。Qwen3-VL 最终调用：

```python
align_video_processor_to_image_processor(
    processor,
    num_frames=visual_memory["history"]["num_frames"],
)
```

该函数位于 `enactive/modeling/components/visual_memory/processor.py`，负责：

- 使用 image processor 的单帧 pixel budget 乘以帧数。
- 固定 `num_frames`、`min_frames` 和 `max_frames`。
- 设置 `fps=None`，避免进入视频 metadata/fps 分支。

未对齐时必须在 token count 检查处失败，不能静默截断或补齐 visual token。

## 训练、Eval 与在线对齐

新增物理 history 当前用于直接动作推理。若同时启用需要在线生成 CoT/future 标签的 context mode，训练组装与
policy 初始化会明确拒绝：现有原生文本生成入口尚未消费完整 history prefix，不能静默退回只看当前图片。既有不带该 history 的标签生成流程保持原样。

| 入口 | 必须遵守的合同 |
|---|---|
| `VLACoTrainDataCollator` | `current_only` prompt 只放当前图，同时额外构造 memory video inputs |
| `scripts/entrypoints/eval/eval_trained_data.py` | 从 checkpoint 恢复 Visual Memory 配置并构造同名输入 |
| `enactive/runtime/inference/navigation/handler.py` | 从 checkpoint 恢复配置；显式环境覆盖只用于受控诊断 |
| joint-position dataset / layerwise policy inputs / manipulation handler | 从同一 `visual_memory.history` 恢复物理时间和视角合同；在线 reset 清空历史 |
| `DaggerVLADataset` | 从对齐的 `understander_states_xyzyaw` 重建 pose delta；缺字段的 legacy JSONL 拒绝混训 |

训练、open-loop eval 和 online server 必须使用同一 processor 对齐路径。部署端不得根据文件名猜测 `visual_memory_type`，也不得用运行时默认覆盖 checkpoint 的已固化选择。

## 验证要求

结构或配置变更至少覆盖：

| 检查 | 目的 |
|---|---|
| `native` 回归 | 确认 video processor 对齐没有污染默认路径 |
| image/video grid 一致性 | 防止 current placeholder 与 memory current token 错位 |
| temporal module 参数枚举 | 确认模块在 optimizer 创建前已注册 |
| checkpoint round-trip | 确认 temporal 参数和 Visual Memory config 一起保存、恢复 |
| train/eval/server 输入对照 | 确认三条路径构造相同的 visual-memory tensor 和 pose/frame-gap |
| 多视角历史对照 | 验证任意视角顺序、时间边界、当前帧保留与 reset；不能只检查 tensor shape |
| 操控采样模式对照 | 用同一观测序列比较数据集与在线消费者的索引和真实时间差，覆盖确定性/随机/混合模式、重复时间戳、失败重试及历史保留；不能只验证 selector |
| attention 配置轴与因果性 | 分别验证检索范围、共享权重、执行顺序、pose projection、冲突组合拒绝、单帧退化和历史/未来扰动语义 |
| open-loop 与 closed-loop 联合验证 | 避免把单一指标当作结构有效性的充分证据 |

## 历史 Checkpoint 离线转换 {#historical-checkpoint-conversion}

对于 2026-10-10 之前仅含旧采样器字段（`understander_sampling` / `visual_memory_history`）的历史 checkpoint，需先核对原训练合同，再使用离线转换工具显式写入 `visual_memory.history`：

```bash
python tools/checkpoint/migrate_artifact_schema.py OLD_CHECKPOINT NEW_CHECKPOINT \
  --model-family layerwise \
  --visual-history '{"num_frames":10,"views":["front"],"sampling":{"mode":"frame_ebbinghaus","k":3.0}}'
```

转换器会写入规范化的 `visual_memory` 合同，并从已发布的 runtime 及外部化 Data 配置中移除过时的采样器字段；未提供显式 `--visual-history` 时会直接拒绝。

## 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `native` 结果变化 | 检查是否错误调用 video processor 对齐 |
| `video_vit` token 数不匹配 | 检查 image/video grid 和 understander frame 数 |
| LLM token 数随历史帧线性增长 | 检查是否误用 full-video prompt；`current_only` 只保留当前 placeholder |
| Eval 与训练视觉输入不一致 | 必须从 checkpoint 恢复配置，不要手写默认 |
| checkpoint 缺 temporal 参数 | 检查 module 注册是否发生在 `from_pretrained` 和 optimizer 创建之前 |
| DAgger pose 全零 | 缺历史位姿的数据不能自动补零后混训 |

历史实验的指标、失败案例和结构演进记录可以维护在本地 `experiment_log_pi.md`。这些可选记录用于形成新假设，不定义当前公开接口，也不随文档站发布。
