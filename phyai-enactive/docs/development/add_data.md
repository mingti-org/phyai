# 新增数据 Adapter

Enactive 的机器人数据只有一条公开主链：

```text
data YAML -> DatasetAdapterSpec -> canonical sample -> shared collator
```

Adapter 只回答两个问题：原始数据怎样变成 canonical sample，以及它能提供哪些训练 target。模型结构、loss、精度和 optimizer 不属于 adapter。

Canonical sample 中的时序字段必须来自真实记录。不能为了满足模型形状而重复当前帧、填入伪 pose 或伪历史；模型不消费的字段由 shared collator 裁掉，模型需要但数据缺失的字段由模型输入合同明确报错。

## 先判断是否需要 Python

| 需求 | 修改 |
|---|---|
| 已有 raw schema 的新目录 | 只增加 data YAML entry |
| 组合多个已有来源 | 只在 YAML 增加 `datasets` entry |
| 同一数据改训 action 或 high-policy 文本 | 只修改 runtime `objectives` |
| 新字段、动作坐标、相机角色或物理语义 | 新增 adapter 实现 |
| 新磁盘格式 | 优先离线转换为 LeRobot/JSONL；确实不适用时扩展 adapter reader |

不要因为数据来自一个新项目或网站，就创建第二套 dataset facade、trainer 或 collator。

## 只新增数据源

```yaml
action_horizon: 16
datasets:
- adapter: continuous_pose
  path: datasets/my_robot/train
```

每个 entry 通常只写 `adapter` 和 `path`。混合来源默认完整遍历，`sample_fraction` 可以固定选择一个 source 的部分样本，默认 `1.0`。动作宽度、reader 和执行方式由 adapter registry 声明。`valid_action_dim`、`effective_action_dim`、`policy_action_dim`、`actual_action_dim` 和 `metadata` 属于内部合同。公开选项见 [Data YAML 配置合同](../data/configuration.md)。

LeRobot 绝对关节目标使用 `joint_position`（14D）、`joint_position_7d` 或 `joint_position_20d`，通过 `image_views` 显式映射相机角色。三者均支持 `absolute_target` 和 `chunk_anchor`。7D 和 20D 的 chunk-anchor mask 必须显式配置。LIBERO 控制动作由 `libero_joint_action` 读取。

`maniskill_joint_action` 另声明 `control_command` 合同：LeRobot v2.1、9D state 与8D `pd_joint_delta_pos` 控制量，不要求等宽，也不调用关节绝对目标转换。它与 LIBERO 复用 embedded-image reader；真实 `action_is_pad` 和显式尾部监督能力分开保存。详见[数据配置](../data/configuration.md)。

## 新增 Adapter

先在 `enactive/data/adapters.py` 注册稳定、语义化的名字：

```python
register_dataset_adapter(
    DatasetAdapterSpec(
        name="my_robot_pose",
        kind="trajectory",
        builder="canonical_sharded",
        storage="lerobot",
        execution="sharded",
        targets=frozenset({ACTION_TARGET}),
        action_dim=4,
        implementation_key="MY_ROBOT_POSE",
    )
)
```

`storage`、`execution` 和 `implementation_key` 是 registry 内部元数据，不能要求用户在 YAML 重复填写。`targets` 是 capability，不是 loss 选择。能从真实相邻 pose 生成离散动作辅助标签的 adapter 声明 `supports_discrete_action_target=True`；map builder 读取这个 capability，不能按 adapter 名称开关。标签的姿态数学由 `enactive/data/common/discrete_action.py` 共享，map 和 sharded reader 各自拥有装载流程。

### Sharded 实现

在 `enactive/data/trajectory/sharded/data_types/` 定义并注册 `DatasetTypeConfig`。stats extractor 与 train extractor 可以读取不同字段，但必须经过等价的 physical action transform。必须明确：

- 原始 pose/action 表示、坐标轴、单位和 yaw 正方向；
- action horizon、末帧 padding 与 mask；
- post-transform action 的 stats 口径；
- rank、worker、epoch 的确定性分片。

`data_types/__init__.py` 负责发现实现；不要在 builder 增加 adapter 名字分支。

### Map 实现

在 `enactive/data/trajectory/map/data_configs/` 新增 `DataConfig`，再把其 lazy loader 填入 `DatasetAdapterSpec.implementation_loader`。modality config 只描述原始字段；transform 负责 physical/canonical sample。不要复制公共 mixture、normalization 或 trainer。

导航 map adapter 通过同目录的 `navigation_transforms.build_navigation_transforms` 组合公共视频增强、当前视角提取、state 处理和最终 packing。Adapter 显式提供指令处理、动作转换及归一化步骤；裁剪前分辨率按数据合同传入，历史帧数和采样规则直接读取已解析的 video selector，避免图像与姿态重建采用不同默认值。新数据源不要复制整条 transforms 列表，也不要改变当前视角在 generator 裁剪前提取的顺序。N1/Minti 与 CE/SegCE 的动作插值、canonical action 和统计差异仍由 adapter 拥有。

导航 delta-to-absolute 转换复用 `transform/enactive/canonical_action.py` 的`RelativeToAbsoluteActionTransform`。源数据末行是额外 anchor 时显式设置 `preserve_anchor=True`，该行原样保留；普通动作序列积分全部行。不要为这项布局差异复制转换类。
Post-transform 统计统一使用 `post_transform_action_stats.sample_axis_statistics`，只归约样本轴：`[N,D]` 得到 `[D]`，`[N,H,D]` 得到 `[H,D]`，是否合并 horizon 由调用处的真实 target 布局决定。

实际启用的 action transform 在 `prepare_dataset()` 中把最终统计写入该 source 的 `metadata.statistics.action`；聚合器只读这份已解析 metadata。不要在 builder 或 evaluator 中再按全局配置重算、猜选 sidecar。Canonical action 缓存按 horizon、目标弧长和有效动作维度分别保存，CE 插值缓存同时区分 action/key-action horizon；缓存完整写入后原子发布，不同 recipe 或 rank 不会互相覆盖。

### 其他 physical map 实现

同一 joint-position schema 的新物理宽度通过 registry 显式声明 `action_contract`、`action_dim` 和允许的 `action_representations`，并复用 joint-position loader；不能只增加名称后跳过 representation或 delta mask 校验。state/action 即使是绝对目标也必须等宽。单位和归一化夹爪位置属于 source合同，force/wrench 不能未经模型输入合同支持就拼接进 state。

如果数据需要独立的 physical action contract，可实现返回 `VLADataBuildResult` 的 builder，并通过 adapter `builder` 类别进入统一 trajectory facade。只有 contract 确实不同才增加 builder 类别；数据集品牌本身不是理由。

## 可选文本 Target

同一 raw sample 若还能产生 high-policy 文本，把它放进：

```python
sample["training_targets"]["high_policy_text"] = text
```

并给 adapter 增加 `HIGH_POLICY_TEXT_TARGET` capability。不要新建 high-policy adapter，也不要覆盖原始 `cot`。训练选择属于 runtime：

```yaml
runtime:
  objectives:
    action: 0.0
    language:
      weight: 1.0
      target: high_policy_text
```

validator 必须在训练前拒绝不具备该 target 的来源。

## VQA 与混合

```yaml
action_horizon: 16
datasets:
- adapter: habitat_discrete_pose
  path: datasets/r2r
- adapter: vqa_jsonl
  path: datasets/vqa/processed
  include:
  - "**/*.jsonl"
```

VQA reader 生成不含 `action_input` 的 LM-only canonical sample。共享 collator 按轨迹行或已组装 Model的张量合同补齐零掩码。builder 根据 adapter capability 自动组合，每个 source 按 effective size 进入 exhaustive epoch。

导航训练和评测代码通过 `with_resolved_navigation_config` 把已解析统计绑定到 Data 配置。公开输入通过 `navigation_normalization.stats_paths` 选择统计文件。

## 测试清单

新增 adapter 至少验证：

1. 缺少 `adapter/path`、未知 adapter 和退休字段会在启动前失败。
2. stats 与 train transform 的动作单位、坐标和 horizon 一致。
3. 不同 rank/worker 得到不同但确定性的样本子序列。
4. exhaustive epoch 完整遍历 effective subset；`sample_fraction` 子集跨 epoch 固定且先于 rank/worker 分片。
5. canonical image、state、action、mask 和文本字段通过 collator。
6. 用真实最小 fixture 构建 DataLoader，并完成一次 optimizer step。

```bash
.venv/bin/python -m pytest -q \
  tools/ci/test_config_validation.py \
  tools/ci/test_trajectory_dataset_refactor_contract.py \
  tools/ci/test_enactive_norm_stats_contract.py

enactive data inspect scripts/configs/data/my_robot__h16.yaml --check-paths
enactive train --init "$INIT_CHECKPOINT" smoke-tiny scripts/configs/data/my_robot__h16.yaml \
  --runtime smoke-tiny --dry-run --print-cmd
```

最后同步[数据体系](../data/index.md)、[Data YAML 配置合同](../data/configuration.md)、[配置体系](../configuration/index.md)和数据相关 Skill。公共 YAML 使用仓库相对路径或环境变量，不提交机器专属绝对路径。
