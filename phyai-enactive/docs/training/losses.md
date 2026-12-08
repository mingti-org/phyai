# 损失与日志

Loss 属于训练 runtime 和模型目标函数。不同模型可以用连续去噪或自回归动作 Token 预测，训练日志和权重组合保持统一语义。

`runtime.objectives` 由所选训练配方解释。SFT（含 RLT Stage 1）使用下文的动作、语言及可选表征目标。[离线 Actor-Critic](rlt.md#offline-stage2-actor-critic) 使用两项不同的监督：

- `runtime.objectives.behavior_cloning`：Actor 在有效动作位置用 MSE 拟合记录的示范动作。`weight`（预设 30.6）及 `weight_schedule` 调节 BC 的贡献；`reference_dropout_prob`（0.5）控制训练时丢弃参考动作输入的概率。
- `runtime.objectives.monte_carlo_return`：`gamma`（0.99）决定如何从区间奖励计算折扣回报。回报是固定**标签**，预设的两个 Q 头都用 MSE 回归它；`weight`（1.0）缩放回归损失，不参与计算标签。头的数量与结构由所选完整 Stage 2 Model 的 `model.rlt_head` 决定，不由目标创建。

## 总 Loss

常见组合：

```text
total_loss = action_loss * objectives.action + lm_loss * objectives.language.weight + aux_losses
```

| 指标 | 含义 |
|------|------|
| `action_loss` | 动作主监督：layerwise action-flow 路径为 flow matching 速度场误差，`understander` 为自回归动作 Token CE |
| `lm_loss` | 可选语言 labels 的 next-token CE，不包含 `understander` 的动作 Token 主监督 |
| `aux_losses` | 轨迹几何、relative/absolute 辅助项、平滑项等 |
| `objectives` | runtime 显式选择 action/language target 及各自权重 |

统一合同要求模型 forward 返回已经包含模型专属辅助项的总 `loss`。标量 `loss_*` 会被 Trainer记录；`loss_action` 和 `loss_lm` 在日志中分别显示为 `action_loss` 和 `lm_loss`。只有启用
action/language 重加权或 understander 梯度路由时才强制要求对应的 named loss。Trainer从模型总 loss 中重加权 `loss_action` 和 `loss_lm`，因此不会丢掉模型已经计入总 loss的 bridge、几何或其他辅助项。

layerwise action-flow 的 LM loss 在同一次 MoT forward 内计算，不需要额外跑一遍独立 VLM forward。Conditioned 的 LM
loss 来自 Understander/VLM forward；Bridge diversity 等模型专属辅助项由 Conditioned 模型内部返回。

`understander` 的 `objectives.action: 1` 与 `language.weight: 0` 表示纯动作 Token CE。模型从 normalized `action_input.action` 编码动作目标，`context_mix: {none: 1.0}` 不会关闭该目标。动作 CE 仍遵守 action 的微批次汇总合同，不套用下文辅助语言 CE 的全局 token 分母。

LM CE 的训练分母是当前完整 optimizer accumulation window 内、全部 data-parallel ranks 的有效
token 总数，不是各 rank 或各微批次的 mean 再等权平均。模型公共层返回基于最终 shift/mask 后标签的
local CE sum 和有效 token count；共享 Trainer 在取出完整 GA window 后汇总 global count，并补偿
Trainer 的 GA average 与 DDP/DeepSpeed 的 rank average。action loss 仍按微批次 mean 走原 GA 合同，不会被 LM token count 缩放。本地没有 LM token 的 rank 仍参加相同 collective；全局窗口没有有效
LM token 时返回与 LM graph 相连的零损失。

### Trainer 内置验证 loss

`Trainer.evaluate()` 和带 labels 的 `Trainer.predict()` 通过共享 `prediction_step` 明确选择验证 loss，而不是用 `model.training`、是否存在梯度或缺失分母来猜测调用意图。验证没有 optimizer accumulation window，不乘 world size 或训练 GA。共享 `evaluation_loop` 在整份验证数据处理完之后，按全部真实样本的有效 token 计算 LM mean：

```text
eval_lm_loss = sum(valid_token_CE) / sum(valid_token_count)
eval_loss = native_non_lm_mean + effective_language_weight * eval_lm_loss
```

`native_non_lm_mean` 保留原 action 权重、模型辅助项及原生 batch/sample 汇总口径，不能除以 LM token数；这里不承诺 action/辅助项对 batch 划分完全不变。LM 汇总在固定逐 token 输出的前提下，不再因 batch划分、GA 或 rank 数而改变（浮点误差除外）。模型输入、随机数或实际前向数值改变仍可能改变指标。新增 `eval_lm_valid_tokens` 记录总 token 数；全验证集零 token 时 LM 指标定义为 0，同时 count 为 0，不能将其解释为语言模型预测完美。`predict()` 使用 `test_*`，多验证集和自定义 prefix 使用对应前缀。

模型只在验证 loss 入口收到 `return_lm_statistics=True`，基于同一次 forward 的 logits 和最终
shift/mask 标签返回 `[batch]` 的 `lm_loss_sum_per_sample`、`lm_valid_tokens_per_sample`。公共模型 helper 在 FP32 计算统计 CE，使用 FP64 求和；统计 detached，不增加模型 forward、不改变默认训练的 CE reduction 或反传图。Causal-LM 路径从 logits/shifted labels 计算，不能用 batch mean乘逐样本 token 数伪造样本 loss；零 token 时不继承 backend mean 的 NaN。

共享 Trainer 每批通过 `Accelerate.gather_for_metrics` 收集逐样本统计、裁掉分布式末尾补齐的重复项，然后流式累加。不能先对 batch 标量 all-reduce 再尝试删除重复项；不保存整份数据的 logits。显式传入的验证 DataLoader 也通过同一 `accelerator.prepare_data_loader` 准备（输入应为完整验证集，不另加 rank-local sampler）；重复调用不会二次分片。训练 DataLoader 的采样/分片合同不在这里改变。统计字段不进入 `predict().predictions`。完整数据指标在日志、`on_evaluate`、调度器和最佳模型选择读取前完成替换；重复验证、多数据集和异常退出均清理本次累计状态。统一入口要求 `use_legacy_prediction_loop=False`；旧 prediction loop 不受支持，配置开启时直接拒绝，不能绕过全局统计后悄悄返回旧口径。

单独调用 `prediction_step` 返回的仍是当前 batch loss，不应把它当完整验证集指标。独立 open-loop、Habitat/EVTBench closed-loop 推理不走此 validation-loss 入口。

验证不会覆盖训练诊断的最近 forward context 或安装训练梯度 hooks；成功或异常退出后均恢复调用状态。训练缺少全局 token 分母仍立即失败，验证缺少逐样本统计也必须失败，不退回旧均值口径。`eval_strategy=no` 且未手动调用验证时，本修改不执行；若使用验证指标做早停、plateau LR 调度或
best checkpoint 选择，口径变化会间接影响训练决策，不能宣称它永远只改变日志。
CPU 回归测试见 `tools/ci/test_prediction_loss_contract.py` 和 `tools/ci/test_lm_evaluation_statistics.py`：覆盖原生 evaluate/predict、GA1/2、不同 batch、零/不等量 token、action-only、无 labels、回调、异常清理、模型 shift/mask 与双进程尾部补齐；这不代表真实 GPU backend 的完整验收。

## 流匹配（Flow Matching） {#flow-matching}

layerwise action-flow 和 conditioned 当前都复用 `enactive/modeling/models/common/flow_matching_loss.py`。主监督是预测从噪声到目标动作的速度场，统一参数化为：

```text
x_t = t * noise + (1 - t) * action
v = noise - action
action_hat = x_t - t * v_hat
```

layerwise action-flow 和 conditioned 共享这套参数化。action-flow generator 另外读取 checkpoint-owned `flow_matching_padding_mode`：

| `flow_matching_padding_mode` | 训练与推理语义 |
|------|------|
| `padded_denoise` | 默认和旧 checkpoint 行为。有效 timestep 的完整模型 action width 都参与 loss，padding 维学习把 Gaussian noise 去噪到 0；推理也对完整 width 积分，最后再截取有效维。 |
| `valid_only` | 混合后的 `x_t` 在进入 generator 前乘逐元素 `action_mask`，主 loss 只统计有效元素，并先按每个 active sample 的有效元素数归一化再对样本求均值；推理每个 ODE step 进入 generator 前使用同一 mask。 |

该字段位于共享 generator schema，但当前只有 layerwise action-flow 实现 `valid_only`；conditioned 明确只接受 `padded_denoise`。它不由模型 family、VLM backend、数据集名称或 runtime 推断。
OpenDM 导入器将其固化为 `valid_only`；通用 layerwise/conditioned 与 OpenPI 导入产物和缺失该字段的旧 checkpoint 保持`padded_denoise`。

训练式 RTC 对支持该 capability 的 flow generator 使用逐 action timestep，并从 `[0, D]` 均匀采样前缀长度；采样前缀内 `t_i=0`，所以`x_i=action_i`；后缀继续使用样本的 flow timestep。action-flow 的主 FM mask、valid-dim 统计、velocity smooth loss 和
relative-to-absolute 辅助 mask 都排除干净前缀；conditioned `conditioned_action_core=joint_attention_dit` 的固定 FM reduction 同样只监督后缀。诊断中的 `fm_rtc_prefix_length` 记录本 batch 每个样本实际使用的前缀长度；`rtc_training_max_delay_steps=0` 时两种结构都保持原来的标量 timestep 和完整 action loss 路径。

noise 与 timestep 的采样口径与 OpenPI 对齐：noise 为 `N(0, 1)`、t 为 `Beta(noise_beta_alpha, noise_beta_beta) × 0.999 + 0.001`，两者都在 float32 中采样并完成 `x_t`/`v` 混合，再一次性降到训练精度（bf16 下直接采样会量化插值和时间嵌入输入）。action-flow 训练从 sample metadata 的稳定 key 分别派生 `flow_noise`、`flow_time` 与 `flow_rtc_prefix` seed；Conditioned 的 `joint_attention_dit` 训练派生 `flow_rtc_prefix` seed。同一逻辑样本在不同 rank、worker、world size 或 local batch 分组中得到相同 target 和 RTC mask。key 缺失会在 collator/adapter 阶段失败，不回退到 rank-local 全局 RNG。action-flow 的 `forward(noise=..., time=...)` 仍支持显式注入做复现/对比实验。

| 参数 | 说明 |
|------|------|
| `action_dim` | 单步 action 维度 |
| `action_horizon` | 预测步数 |
| `flow_matching_padding_mode` | padded action 维参与完整去噪或仅监督有效维；由 checkpoint 恢复 |
| `num_inference_steps` | eval/inference denoise 步数 |
| `q01/q99` 或 norm stats | action 归一化/反归一化统计 |
| `trajectory_representation` | `step_delta`、`chunk_anchor` 或 `absolute_target` |

action norm stats 不应该写死在模型结构 config 中；训练保存 checkpoint metadata 后，eval 从 `vla_metadata.json` 读取。

## 相对与绝对动作表示（Relative / Absolute） {#relative-absolute}

| 表示 | 含义 | 注意点 |
|------|------|--------|
| `step_delta` | action 是逐步 delta pose/control，轨迹由 delta 累积得到 | 导航 yaw 需要环形处理；LIBERO 夹爪维度仍可为绝对值 |
| `chunk_anchor` | H 个未来目标都相对当前 observation/state；不是相对前一个 horizon 点 | 导航 ego waypoint；OpenPI-style 关节 state-anchor delta |
| `absolute_target` | action 直接表示环境/控制器绝对目标 | 必须由 checkpoint metadata 与 normalization 共同恢复 |

map 和 sharded execution 的插值、yaw 平滑、delta 累积、state pose 相对化必须复用 `enactive/core/common/trajectory_ops.py` 的公共函数。

## 几何辅助项

可选辅助项包括：

| loss | 作用 |
|------|------|
| relative aux abs loss | relative 主监督时，额外约束累积后的 abs trajectory |
| endpoint loss | 强化终点位置 |
| heading loss | 约束朝向 |
| yaw circular loss | 用环形误差处理 yaw |
| velocity smooth loss | 约束轨迹平滑 |
| stop / length gated loss | 用停止和长度条件约束不合理轨迹 |

这些 loss 的权重来自 train runtime，并通过训练入口写入 generator config；action q01/q99 来自训练数据的
post-transform normalization，trajectory q01/q99 来自本次 run 输出目录的 `traj_stats.json`。两者都会作为训练状态 buffer 随 Trainer checkpoint 保存：action q01/q99 写入既有 `action_min/action_max`，trajectory
q01/q99 写入既有 `traj_min/traj_max`，以便同一次 run 的 watchdog resume 恢复。它们不进入用于推理反归一化的 `normalization.json`。动作统计在所有 relative flow-matching 训练中都会加载；启用 relative aux abs loss 时，
trajectory 统计缺失、shape 与 horizon 不符、包含 NaN/Inf 或 q01 大于 q99 会在训练开始前直接报错。

关闭 relative aux abs loss 时，数据构建不会扫描 trajectory stats，也不会创建或读取 run-local
`traj_stats.json`；主 relative loss 仍继续使用已有的 action normalization。

relative aux abs loss 只改变 `loss_abs` 及其 shape 辅助项，不改变主 `loss_rel`：step-delta 先用 action q01/q99反归一化，再按共享轨迹几何累积到 chunk-start-local absolute trajectory；XYZ 用全局 per-step trajectory
q01/q99 归一化，circular yaw、heading 和 yaw-range 都用固定 180 度尺度，不使用数据集 yaw range。

当前仓库的标准 runtime 配置统一关闭所有辅助 loss，只保留 `objectives.action`、`objectives.language` 选择的主监督。源码默认值也采用相同口径：`enable_relative_aux_abs_loss=false`、所有 `relative_aux_abs_loss_*` 功能开关为 `false`、`loss_use_timestep_reweight=false`，并且 velocity/endpoint/heading/yaw-range/small-action、
bridge diversity/consistency 权重均为 `0.0`。阈值和动态缩放参数即使保留在配置中，在主开关关闭时也不参与 loss。需要显式对照 relative→absolute trajectory 辅助约束时，使用`vla__navigation_current4view_mix_aux_abs.yaml`。该配置只相对标准`vla__navigation_current4view_mix.yaml` 打开 aux abs 主开关、`t>=0.4` gate、aux horizon reweight和 circular yaw；其他辅助项仍关闭。仓库合同测试会逐项比较这两个文件，并继续扫描所有标准 runtime，防止配置迁移或重命名时意外打开辅助项。

relative aux abs loss 的动态缩放有两个层次：

| 参数 / 指标 | 含义 |
|------|------|
| `abs_loss_scale` / `diag/fm/abs_loss_scale` | 根据 `loss_rel / loss_abs` 自适应得到的 raw scale，会随 checkpoint 保存恢复 |
| `abs_loss_scale_max` | raw scale 的上限，用于避免 aux loss 在 hard batch 或 resume 初期过大 |
| `abs_loss_scale_beta` | raw scale 的 EMA 平滑系数，越大变化越慢 |
| `abs_loss_update_interval` | 每隔多少个 generator forward 更新一次 raw scale |
| `abs_loss_scale_warmup_steps` | 训练 forward 数上的 warmup，逐步打开 aux abs 的实际贡献 |
| `diag/fm/abs_loss_effective_scale` | 真正乘到 `loss_abs` 上的 scale，即 raw scale 经过 warmup 后的值 |
| `diag/fm/abs_loss_warmup_mult` | 当前 warmup multiplier |

动作边界、轨迹边界以及自适应 scale/step 由六个持久化 buffer 保存；完整 checkpoint 恢复要求这些张量齐全，不会静默补默认值，也不再将旧的 `action_q01/action_q99/traj_q01/traj_q99` 权重名称映射为当前名称。外部 OpenPI 权重导入明确保留 Enactive 新建的训练状态；这只属于初始化边界，不放宽完整策略的恢复要求。

resume 后如果 `loss_abs_scaled` 瞬间很高，而 `loss_rel` 不高，优先看 `abs_loss_effective_scale` 和 `abs_loss_warmup_mult`。需要抑制尖刺时，先调小 `abs_loss_scale_max`、调大 `abs_loss_scale_beta` 或增加 `abs_loss_scale_warmup_steps`，再考虑关闭 aux loss。

## 日志观察

| 指标 | 预期 |
|------|------|
| `action_loss` | 初期快速下降，然后进入平台 |
| `lm_loss` | 从接近词表随机 CE 的值下降 |
| `grad_norm` | 初期较高，稳定后下降 |
| `total_loss` | 受 runtime objectives 和 aux loss 影响，不能单独代表轨迹质量 |

判断训练修改是否等价，不能只看代码结构一致，应对齐数据配置、prompt、metadata、norm stats、context mix、`vlm_und_causal`，再比较同一 checkpoint 或短训模型的离线轨迹指标。
