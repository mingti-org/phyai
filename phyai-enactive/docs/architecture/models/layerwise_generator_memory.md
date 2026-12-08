# Layerwise · 生成器记忆

`model_type: layerwise` 配合 `generator_memory: {type: ttt}` 可为 `action_flow` 或 `video_action_flow` 增加 episode-local 函数式快速权重（functional fast weights）。两个核心通过现有 VLM adapter 均支持 Qwen3-VL、Qwen3.5、PaliGemma、PaliGemma2 和 Gemma3。设置 `generator_memory: {type: none}` 则关闭记忆。两个核心共用同一个记忆组件、episode 训练适配器、policy-state 合同、Trainer、checkpoint 加载器和策略服务。

记忆配置拥有以下五个可调参数：

```yaml
model:
  model_type: layerwise
  generator_core: action_flow
  generator_memory:
    type: ttt
    num_register_tokens: 16
    fast_hidden_size: 1024
    inner_base_lr: 0.1
    rope_theta: 10000.0
    gate_init: 0.001
```

省略的记忆参数将采用上述默认值。层数与模型宽度由所选生成器推导。记忆配置与核心选择器相互独立；模型能力由完整配置解析得出。启用 TTT 会使策略变为有状态（stateful），同时保留所选核心的 RTC 能力。

## 计算与状态

每个全注意力（full-attention）生成器层在注意力残差与前馈网络（FFN）之间均包含可学习的 register tokens 以及带门控的 TTT 记忆更新。记忆算子从当前决策的生成器表示中学习；外层 flow-matching 目标负责训练其投影层、初始权重、内层学习率和门控参数。`memory_only` 仅训练这些慢速参数与 register tokens；`full` 还可在现有微调策略下同步训练常规动作专家。

快速权重是在决策之间显式传递的 FP32 张量，不属于模型参数、buffer 或优化器状态。每个 episode 均从学习到的初始权重出发。非活跃的 batch 行保持其先前状态，且不计入动作损失。填充（padded）的动作维度在记忆更新前会被屏蔽。当前的四个相机视角仍由常规视觉编码器处理；即使不向学生模型提供视觉历史，也可以保留 Video-ViT 权重。

FP32 快速状态与逐层可学习内层学习率是固定的组件不变量，并非配置开关。内层学习率的初始值仍可通过 `generator_memory.inner_base_lr` 配置。YAML 与 checkpoint 配置共用同一份 `generator_memory` 映射。

可学习参数 `log_inner_lr` 的形状为 `[1]`，以便支持 FSDP 扁平化。早期 TTT checkpoint 在该键上存储的是标量张量，在严格加载前必须先显式离线 reshape 为 `[1]`。运行时不提供自动旧形状转换；参数数值与学习率公式本身保持不变。

每个去噪步均读取同一份动作前记忆（pre-action memory），只有最后一个去噪步产出的候选状态才能提交。这避免了将单次动作的去噪迭代次数意外变成 episode 记忆更新次数。

重复采样遵循同样规则：每次采样都从同一份动作前记忆出发；候选快速权重按与动作样本相同的权重合并后再统一提交一次。动作平滑仅修改返回的动作，不会引入额外的记忆更新。Action-flow 的 CFG 从完全相同的动作前状态分别评估条件与无条件分支，且只发布条件分支的候选状态。RTC 通过常规 action-flow 循环同时支持 trained-prefix conditioning 与 training-free guidance；register tokens 跟随 postfix 时间条件。

Video/action 打包包含相同的可学习 register 前缀。其注意力掩码将 register 读取与快速权重更新限制在所有生成器查询均可见的 token 范围内；其余有效 token 可以读取记忆，但不会参与该次更新。这可防止未来的视频或动作目标通过快速权重绕过已配置的可见性边界。状态与 register tokens 始终位于扩散目标之外。

## 训练与初始化

协同使用以下现有配置入口：

| 归属方 | 配置 |
|---|---|
| Model | `enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml` |
| Data | `enactive__vln_full_episode__h16` |
| Runtime | `vla__action_flow_memory_ttt_episode` |

将 `model.source_checkpoint` 设为所选 layerwise 核心的一个不带生成器记忆的可加载 checkpoint。共享的 layerwise 初始化导出器接收 `source_checkpoint` 与 `generator_memory`，严格加载源策略、保留其原有权重，并仅初始化所选的记忆组件。它会保存一份可通过常规加载器重新加载的完整 checkpoint，且不修改源 checkpoint。生成的配置会连同源归一化与动作语义一起保存 `generator_memory`。Prompt、视觉历史和上下文默认沿用源设置；Action-flow 初始化还额外支持对这些设置进行显式覆盖。Flow-matching 填充、动作/状态宽度与归一化布局均会被继承。Action-flow 初始化还支持更改 action horizon，并通过共享对齐函数对齐轨迹统计 buffer，已学习权重保持不变。Video/action 初始化保留源架构，并拒绝相互冲突的显式结构选项。所提供的 model/runtime preset 请求当前视角历史与 prompt；启用记忆本身不会自动选定训练配方或填充策略。

现有组合命令同样暴露了 `--generator-memory none|ttt`。使用 `--set model.generator_memory.<field>=<value>` 覆盖字段参数，并为所选 VLM 配置全注意力生成器及兼容的视觉记忆模式。组合流程会先应用组件选择与字段覆盖再执行校验，因此可在单条命令内同时切换 VLM 及其所需的时序模式。常规 checkpoint 加载无法覆盖其记忆结构；变更结构必须通过显式初始化导出完成。

Data 通过 `sequence.mode: full_episode` 提供完整 episode；采样与 batch 结构归属[序列数据合同](../../data/configuration.md#complete-episodes-and-sequence-windows)。Runtime 负责 `sequence_tbptt_segment_length`。模型提供的适配器在决策之间传递状态，对每个片段立即执行反向传播，随后在片段边界处 detach 状态。损失会在各 rank 和梯度累积之间按有效决策数归一化，包括不等长 episode 以及末尾较短片段。常规共享 Trainer 仍负责优化器步进、学习率调度、日志记录与 checkpoint 保存。

Runtime 目标要求动作损失权重为正、语言损失权重为零。Action-flow 的 RLT 表示重建可独立开启；episode 适配器会将 `runtime.objectives.representation` 应用于各有效决策上的逐样本损失。RLT 头保持其原有的 detached-prefix 梯度边界，而动作损失负责训练 TTT 记忆。逐样本总损失仍保留视频重建以及启用的辅助分类器损失；runtime 动作权重仅作用于动作项。`memory_only` 会冻结原始策略与辅助头；若需要同时训练这些参数，请使用 `full` 并配合现有的微调开关。可选的 `policy_teacher_checkpoint`、`policy_teacher_prompt_path` 和 `policy_distillation_weight` 支持从带视觉历史的冻结无状态 action-flow 教师模型向 action-flow 学生模型进行速度蒸馏；video/action 的教师蒸馏尚未实现。学生与教师共享同一份采样噪声与时间步，教师接收其自身的 collator 输入，且不产生梯度或循环状态。蒸馏权重独立于动作目标权重。

各精度轴保留其[共享 runtime 语义](../../training/runtime.md)。当 portable 导出转换改变了训练张量 dtype 时，普通/DDP checkpoint 会额外保存 `training_model.safetensors`，完整保留所有参数及持久化 buffer（含冻结参数）。恢复训练前会校验步数、训练精度合同、键名、形状与 dtype，再精确还原数值。导出精度可独立于续训合同进行调整。Portable 策略不包含该训练专用产物；DeepSpeed 与 FSDP 仍保留各自原生的 checkpoint 状态管理。

Checkpoint 校验会区分持久化张量/优化器续训状态的精确一致，与另行构造策略实例时的数值等价性。恢复相同的 FP32 数值并不保证在不同 CPU kernel 或存储布局下产生逐比特完全一致的算术结果。同实例的重置与重放仍保持确定性；portable 加载测试则在保持参数与持久化 buffer 精确校验的同时，使用显式且匹配 dtype 的容差界限比较模型输出与循环状态。小型 FP32 测试用例按最大范数约束派生循环状态误差：`max(abs(actual - expected)) <= 2 * float32_eps * max(abs(expected))`。该界限随每个状态张量的幅值缩放，涵盖点积产生的近零坐标；而全零参考张量仍要求精确相等。

## 在线生命周期

导航与操控服务为每个会话维护一份不可变的策略状态。单次策略调用接收动作前状态，并返回动作及候选状态。只有当请求响应被接受且关联采集工作全部成功后，候选状态才会提交。调用失败、被取消或响应序列化失败均不会修改先前状态。缓存命中重试会复用原响应，已准备好的 High Policy 重试也会复用已计算出的候选状态。

记忆在每次被接受的策略调用后推进一次，包括复用同一张物理图像的新 High Policy 规划；它不会对物理帧去重。会话重置或 episode 结束会清空状态。多个会话可交错执行；每次模型调用使用 batch size 为 1，并遵循主推理并发控制。

`ENACTIVE_SIM_POLICY_MEMORY_MODE` 用于选择显式消融模式：

| 取值 | 行为 |
|---|---|
| `episode` | 在被接受的策略调用之间持续传递记忆（默认值）。 |
| `reset_each_action` | 每次动作均从学习到的初始记忆重新开始。 |
| `bypass` | 禁用记忆与 register 的贡献，同时保留所选生成器路径。 |

常规无状态模型会拒绝非默认记忆模式。`/health` 会上报 `stateful_policy_enabled` 与 `policy_memory_mode`。在线可解释性重放会从相同的动作前状态和消融设置出发，经由生产去噪循环执行；诊断重放不会提交记忆。

## 支持的功能组合

两个生成器核心及全部五个 VLM 后端均支持全注意力生成器层、当前视角学生输入以及共享的 episode 生命周期。重复采样仍保持每次决策只发生一次状态转移。Action-flow 支持在启用记忆的同时使用 CFG、RTC 和 RLT；但这些选项不会为本身不具备对应能力的生成器核心凭空添加能力。尚不支持编译（compiled）模式下的 TTT 推理。

两个核心均通过共享 Trainer 支持非重入（non-reentrant）生成器梯度检查点与 FSDP 训练。梯度检查点重放使用全新的局部候选状态，并在重计算外部统一发布一次。单个 episode 的初始快速权重在首次被包裹的前向传播内物化，此时完整参数由 FSDP 持有。内层更新对相同的带掩码 MSE 使用可微解析梯度，避免在 FSDP 前向过程中触发嵌套反向传播。`use_reentrant=true` 仍被拒绝，因其不符合受支持的重放合同。常规 DDP 与 DeepSpeed 的精度归属保持不变。

验证覆盖双卡 FULL_SHARD 配合 `use_orig_params=true`，遍历两个核心、全部五个 VLM 适配器、full/memory-only 训练以及梯度检查点开/关组合；共享 Trainer 还验证了不等长 episode 以及模型/优化器的保存与续训。这些小型模型检查不衡量生产级模型的显存开销、吞吐量或任务表现。

状态路由 `gen/und/both`、native/Video-ViT 视觉路径、几何记忆、认知地图和辅助分类器各自保留其原有输入要求。全部五个视觉宿主均支持 `same_patch`、`joint_causal` 和 `joint_causal_replace`；替换模式不可运行在 `before_spatial`。独立视频 demo 没有 episode 状态接口，会拒绝 TTT checkpoint；需要循环动作生成时请使用有状态策略接口。

Episode-local 记忆取代了早期的跨 episode 示范记忆实验，不再提供示范上传或持久化跨 episode 状态 API。数值、生命周期与分布式冒烟测试仅验证实现行为；导航质量的提升仍需对训练后的 checkpoint 执行对齐的开环与闭环评估来确认。
