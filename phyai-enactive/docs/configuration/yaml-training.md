# 训练 YAML 逐文件索引

`scripts/configs/runtime/` 顶层有 38 份监督训练配方和 1 份离线 Actor-Critic 配方。子目录 `accelerate/` 有 23 份进程拓扑。`scripts/configs/rl/` 有 10 份在线作业。下文每行给出文件名，路径由所在小节指定。

## 训练入口怎么选

`enactive train --config YAML` 先读文件内容，再为选中的入口解析命令行参数。`--config` 接受绝对路径或相对于 `--repo` 的文件路径，默认以项目根目录为基准。`--runtime` 接受训练 Runtime 的预设名或文件路径。用 `enactive train --config YAML --help` 可以查看这份文件实际支持的参数。[训练 CLI](../cli.md)

| 文件内容 | 命令 | 数据和产物 |
| --- | --- | --- |
| 普通 SFT Runtime，含 RLT 第一阶段 | `enactive train MODEL DATA --runtime RUNTIME --init POLICY` | Model 选结构，Data 选轨迹和 `action_horizon`，Runtime 选训练方法。从完整策略开始用 `--init`，从训练断点恢复用 `--resume`，两者必选其一。只有普通 SFT 在省略配置时使用默认的 Model、Data、Runtime。 |
| `runtime.recipe: offline_actor_critic` | `enactive train prepare --runtime RUNTIME --init STAGE1 --data DATA --annotations FILE --output CACHE`，再用 `enactive train --model pi05-rlt --runtime RUNTIME --init STAGE1 --features CACHE --output DIR` | 准备不传 Model；拟合显式复用 Stage 1 的完整 Model，只训练 `model.rlt_head`。`--init` 在两步中都是冻结的特征策略，不初始化头。缓存与产物分目录保存。 |
| 在线作业的 `algorithm.name` | `enactive train --config JOB` | `model.model_path` 指向策略或特征 checkpoint，`env.backend` 选环境，`rollout` 和 `training` 控制采集与更新。`enactive train validate JOB` 检查配置，`enactive train plan JOB` 展开执行计划，`enactive train evaluate JOB` 进入评估。 |
| 旧式 Actor 模仿作业的 `validation_episodes` | `enactive train --config IMITATION_JOB` | 作业还须提供 `features`、`output_dir` 和 `validation` 验收阈值。只训练 Actor 模仿冻结参考策略的动作，按完整 episode 留出验证，产物可用作在线 `training.actor_init_dir`。 |

旧式 Actor 缓存可用 `enactive train prepare --config OBSERVE_JOB --data DATA --output CACHE` 从 `rlt_ac` 作业准备。拟合后用 `enactive train evaluate-actor COMPONENT --features CACHE --output FILE` 复核留出集。这 10 份在线 YAML 中，Cobot 的 `observe` 作业可以提供冻结特征配置，独立的模仿作业示例见训练指南。[离线 Actor 初始化](../training/rlt.md#offline-actor-initialization)

旧 Runtime 仅在 `bc_mc` 是 `runtime` 唯一键时走兼容入口，不能与新布局混写。过渡格式 `runtime.actor` / `runtime.critic` 不再接受，不自动转换。另有旧离线作业，以顶层 `rl_config`、`prepare`、`objective` 或 `critic_input_projection` 为标记。只有 `features` 和 `output_dir` 这两个标记时也走旧离线 Actor-Critic；`validation_episodes` 则把带缓存的拟合作业分到旧 Actor 模仿入口。CLI 拒绝混用互斥的作业标记。[兼容格式与字段归属](../training/rlt.md#offline-stage2-actor-critic)

## 监督训练配方

本节文件均在 `scripts/configs/runtime/`。`runtime` 控制目标及权重、Prompt、上下文采样、可训练组件、精度和诊断。`training` 控制每设备 batch、梯度累积、学习率与调度器、训练步数、数据加载和保存频率。可选的 `artifact.online_policy_contract` 将服务类型写进产物。表述中的“全局批量”取自 `runtime.expected_global_batch_size`。`training.per_device_train_batch_size=auto` 时，CLI 以全局批量除以总进程数与梯度累积步数的乘积，结果须为正整数。[训练 Runtime](../training/runtime.md)

下文的“四路混合”指 `cot_only`、`cot_fut`、`fut_only`、`none` 依次占 15%、35%、35%、15%。`fut_only/none` 的 70/30 表示 70% 样本追加未来动作 Token。`*_gen` 模式让动作生成器读取当前样本的助手标签。文件名里的 `gen`、`und`、`video_vit` 或 `vggt` 指配套模型，具体结构与状态注入位置由 Model 选择。[上下文混合模式](../training/runtime.md#context-mix)

### 自检、训练目标与可训练组件

- `smoke__cpu.yaml` 用于 CPU 安装自检。FP32 计算与参数、全局批量 1、仅动作目标、学习率 0，执行 1 步。
- `vla__representation_action.yaml` 是 RLT 第一阶段的 SFT Runtime。配带 `model.rlt` 的 Model、匹配的示范 Data 和初始策略；可另选 Accelerate 拓扑。动作与表征重建权重各为 1，语言权重为 0，同时训练 VLM 与动作生成器。三视角指令、全局批量 8，产物供第二阶段提取特征。[第一阶段特征训练](../training/rlt.md#stage-1-feature-checkpoint)
- `vla__action_flow_memory_ttt_episode.yaml` 按完整 episode 训练 TTT 记忆。`train_architecture=memory_only` 冻结 VLM、DiT 和桥接层，动作目标驱动更新，每 16 步截断反向传播，全局批量 8。
- `vla__autoregressive_action_fast.yaml` 训练理解器自回归预测动作 Token。使用 `pi_fast` 原生 BPE，动作交叉熵权重 1、辅助语言目标 0，更新 VLM，关闭 DiT 与桥接层训练，全局批量 32。
- `vla__conditioned_cot_only.yaml` 使用初始图与当前图的方向／厘米 Prompt，`cot_only=1`，仅计语言损失并冻结视觉编码器。全局批量 192，预热 1000 步，`memory_step=4`。
- `vla__g1_cot_only.yaml` 沿用双图方向文本目标与视觉冻结设置，将全局批量降到 64，预热 100 步，`memory_step=2`，每 500 步保存。
- `vla__high_policy_qwen_native_lm_only.yaml` 用十图 Prompt 和摘要上下文训练高层指令。仅 VLM 学习 `high_policy_text`，动作权重 0，`cot_only=1`，全局批量 128、累积 2 步，开启分层诊断。
- `vla__joint_attention_dit_posttrain.yaml` 仅微调 DiT 的动作目标，冻结 BF16 理解器，生成器参数与优化器用 FP32。训练实时分块（RTC）的最大前缀延迟为 7 步，全局批量 128，学习率 `1e-4`，调度器为 `constant`。
- `wam__droid.yaml` 用 DROID 视频与动作配方做全量微调冒烟。`wam_cotrain.py`、BF16、全局批量 8、学习率 `1e-5`，文件将训练限制为 5 步。
- `wam__droid_lora.yaml` 同为 DROID 的 5 步冒烟，`train_architecture=lora` 冻结基础网络，训练适配器、动作／状态头等可训练投影，全局批量降到 1。

### π₀.₅ 操作与关节训练

- `vla__openpi_pi05_base.yaml` 采用带状态的指令 Prompt，BF16 计算、FP32 参数和优化器，动作／语言权重 10/1。按长度组批，全局批量 80，余弦学习率训练 1 轮。
- `vla__openpi_pi05_libero.yaml` 采用 LIBERO 指令 Prompt，动作／语言权重 1/1，全局批量 256，参数 EMA 为 0.999。AdamW 作用于全部参数，30000 步中前 10000 步预热，随后保持学习率，导出操作策略。
- `vla__pi05_joint_position.yaml` 是三视角关节训练的纯动作基线。`none=1`、动作／语言权重 1/0，BF16 计算与参数、FP32 优化器，EMA 0.999。全局批量 48，训练 2 轮，按轮保存。
- `vla__pi05_joint_position_bf16_reduce.yaml` 保留纯动作基线的批量 48 和 2 轮设置，单独把 `runtime.reduction_precision` 从随优化器的 FP32 改为 BF16，用于比较跨卡梯度归约精度。
- `vla__pi05_joint_position_diagnostics.yaml` 在纯动作目标上记录分层指标、范数及尖峰。全局批量 128，训练 3 轮，每 100 步记录范数，按轮保存。
- `vla__pi05_joint_position_bf16_reduce_diagnostics.yaml` 组合 BF16 归约与分层诊断，全局批量 1088，累积 1 步时八卡各 136 个样本。训练 2 轮，每 50 步记录范数，每 1000 步保存，数据加载用 12 个 worker。
- `vla__pi05_joint_position_large_batch_diagnostics.yaml` 同样采用全局批量 128、3 轮，改用 `openpi_pi05_instruction_3view.py`。文件给动作与语言各设权重 1，省略 `context_mix`，开启常规范数和尖峰诊断。语言监督取决于实际标签。
- `vla__pi05_joint_position_cot_fut_gen.yaml` 令 `cot_fut_gen=1`，训练语义子任务和原生 FAST 未来动作 Token。生成器训练时读取真值标签，推理时读取生成标签。动作／语言权重 1/1，全局批量 48，训练 2 轮。
- `vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml` 保留子任务和 FAST 条件，加入分层指标、范数及尖峰记录，全局批量提高到 128，训练 3 轮并按轮保存。

### 导航提示、摘要与几何历史

- `vla__summary_context.yaml` 用 `cot_summary_4img.py` 读取前序摘要并监督当前摘要，采用四路混合、动作／语言权重 10/1，全局批量 64。
- `vla__progress_context.yaml` 与四图摘要配方的训练参数相同，仅替换为 `cot_progress_4img.py`，用任务范围、已完成进度、剩余任务和是否可停止等结构化字段表达进度。
- `vla__cot4_futonly_none_nosummary.yaml` 选四图 `cot_4img.py`，关闭摘要，按 `fut_only/none` 70/30 采样。FAST BPE 路径留空，全局批量 64，训练 3 轮。
- `vla__navigation_fut70_none30.yaml` 将 70/30 导航配方换为十图 `cot_10img.py` 和显式 VLN H16 BPE。全局批量 128、累积 1 步，训练 1 轮，理解器和生成器都开激活重算。
- `vla__navigation_current4view_mix.yaml` 用历史图像与当前四视角 Prompt，采用四路混合、全局批量 128、累积 2 步。启用分层诊断和样本筛除，批次填充预算 700 个输入 Token，保护动作样本。
- `vla__navigation_current4view_mix_aux_abs.yaml` 沿用四视角配方，额外把相对动作积分得到的绝对轨迹纳入损失。辅助项以 `t_min=0.4` 为门限，启用时间步加权与环形偏航角误差。
- `vla__vggt_geometry_mix_vlnbpe_nosummary.yaml` 用 `cot_current_vggt_hist.py` 把当前图和历史几何 Token 送入理解上下文。VLN H16 BPE、四路混合、关闭摘要，全局批量 64，训练 1 轮。
- `vla__vggt_geometry_fut70_none30_parity.yaml` 保留同一几何 Prompt、BPE 和批量 64，改为 `fut_only/none` 70/30，并显式设置 `max_steps=34300` 供等步数对照。
- `vla__vggt_geometry_text_und_fut70_none30_vlnbpe_nosummary.yaml` 配套文本理解器的几何历史实验。保留几何 Prompt、70/30 配比和 34300 步，将全局批量改为 80。

### 视频历史与 DAgger 再训练

- `vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml` 是 SFT 默认 Runtime `mix-vlnbpe`。用十图 Prompt、VLN H16 BPE、四路混合，关闭摘要，全局批量 160、累积 2 步，记录分层诊断。
- `vla__video_vit10_cognitive_map_gen_mix_vlnbpe_nosummary.yaml` 与默认视频配方的训练字段相同，仅改用 `cot_10img_cognitive_map.py`，为模型的认知地图 Token 提供输入位置。
- `vla__video_vit10_gen_mix_vlnbpe_summary.yaml` 改用 `cot_summary_10img.py`，打开摘要，保留四路混合，全局批量 80、累积 1 步，梯度裁剪上限 0.5。
- `vla__video_vit10_current4view_gen_mix_vlnbpe_nosummary.yaml` 用 `cot_10img_current4view.py` 展示当前前、左、右、后视角，只有前视图时使用当前前视图。四路混合、关闭摘要，全局批量 80、累积 1 步。
- `vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml` 用常规十图 Prompt 对 DAgger 回放数据做监督再训练。关闭按长度组批，全局批量 64、累积 2 步，学习率 `2e-6`，训练 1000 步，每 500 步保存。
- `vla__video_vit10_current4view_gen_mix_vlnbpe_nosummary_dagger.yaml` 同样对回放做 1000 步再训练，批量、累积、学习率和保存频率与十图 DAgger 配方一致，仅替换为当前四视角 Prompt。采集由 `enactive dagger collect` 负责。
- `vla__video_vit10_gen_futonly_none_vlnbpe_nosummary.yaml` 用十图与 VLN H16 BPE 做 `fut_only/none` 70/30 对照。关闭激活重算，全局批量 80，训练 3 轮。
- `vla__video_vit10_und_state_nosummary.yaml` 配套状态输入理解器的模型，十图 `fut_only=1`，FAST BPE 路径留空。动作／语言权重 10/1，全局批量 80，开启激活重算，训练 1 轮。
- `vla__video_vit10_gen_distill_nosummary.yaml` 是蒸馏学生配方，`fut_only=1`，只调 VLM／视频路径，动作／语言权重 0/1。全局批量 16，学习率 `5e-6`，训练 10000 步。冻结教师和 KL 项由独立的 `train_video_vit_distill.py` 入口装配。
- `vla__video_vit10_vggt_geometry_gen_mix_vlnbpe_nosummary.yaml` 用 `cot_current_vggt_hist_videovit.py` 配合 VideoViT 和 VGGT。实际混合是 `fut_only/none` 70/30，全局批量 48、累积 1 步，`max_steps=34300`。

<a id="bcmc"></a>
<a id="offline-actor-critic-runtime"></a>

## 离线 Actor-Critic 配方

`scripts/configs/runtime/rlt__offline_actor_critic.yaml`（预设 `rlt-offline-actor-critic`）通过 `runtime.recipe: offline_actor_critic` 选择配方。它管特征提取与训练，不选头结构、机器人或模拟器。物理坐标来自 checkpoint 或匹配 Data 顶层的 `joint_action_coordinates`。拟合使用[同一完整 Model 的 `rlt_head`](yaml-models.md#rlt-head)，共享 Trainer 保存可重载的头组件，不导出完整策略。[完整字段示例、输入与产物](../training/rlt.md#offline-stage2-actor-critic)

| 字段归属 | 这份配方如何使用 |
| --- | --- |
| `runtime` | `device` 选择提取设备，`feature_compute_precision` 与 `feature_parameter_precision` 均为 BF16，`chunk_size` 为 25。可用同层的 `num_inference_steps` 显式指定冻结策略生成参考动作的推理步数。 |
| `runtime.objectives.behavior_cloning` | Actor 对有效示范动作计算 MSE。`weight: 30.6` 是初始权重，`reference_dropout_prob: 0.5` 控制训练时丢弃参考动作输入的概率。`weight_schedule` 按 Critic 更新计数：前 3000 次保持 30.6，再用 8000 次过渡到 12.25。 |
| `runtime.objectives.monte_carlo_return` | `gamma: 0.99` 决定区间折扣回报标签；每个 Q 头以 MSE 回归该标签，`weight: 1.0` 是回归损失的系数。 |
| `training` | 每设备批量 256，训练 20000 步，学习率 `1e-4`，Critic 学习率恒定，每两次 Critic 更新拟合一次 Actor。 |

## 分布式启动拓扑

以下文件位于 `scripts/configs/runtime/accelerate/`，SFT 通过 `--accelerate` 选择预设或路径。`num_machines` 是节点数，`num_processes` 是所有节点的进程总数。多机启动还须在各节点提供本机 rank、每节点 GPU 数、主机地址、端口和输出目录。FSDP 的模型层包裹策略由启动器根据 Model 生成。[分布式训练](../training/distributed.md)

### 数据并行

- `ddp_g2.yaml` 单机 2 进程，`MULTI_GPU` 启动 PyTorch DDP。每个进程持有模型副本，用 all-reduce 同步梯度。
- `ddp_g4.yaml` 单机 4 进程，沿用相同的 DDP 与静态会合设置。
- `ddp_g8.yaml` 单机 8 进程，用八个副本执行同一数据并行配方。
- `ddp_g16_multinode.yaml` 两节点各 8 进程，16 个 DDP 进程跨节点同步梯度，使用静态会合。

### DeepSpeed 二阶段分片

本组均使用 ZeRO-2 分片梯度和优化器状态。下文桶大小同时指 `reduce_bucket_size` 与 `allgather_bucket_size`，单位是元素。所有模板均设置 `timers.throughput.enabled=false`。[DeepSpeed 配置核对](../training/distributed.md#deepspeed-effective-config)

- `ds_zero2_g2.yaml` 单机 2 进程，5000 万元素桶，关闭通信重叠，参数与优化器均留在设备上。
- `ds_zero2_g3.yaml` 单机 3 进程，沿用 5000 万元素桶、关闭重叠与卸载的设置。
- `ds_zero2_g4.yaml` 单机 4 进程，5000 万元素桶，关闭重叠与卸载。
- `ds_zero2_g6.yaml` 单机 6 进程，5000 万元素桶，关闭重叠与卸载。
- `ds_zero2_g7.yaml` 单机 7 进程，5000 万元素桶，关闭重叠与卸载。
- `ds_zero2_g8.yaml` 单机 8 进程的常驻 GPU 版本，5000 万元素桶，关闭通信重叠。
- `ds_zero2_offload_g8.yaml` 单机 8 进程，仅将优化器卸载到 CPU，参数仍在 GPU。桶增到 1 亿元素，通信重叠保持关闭。
- `ds_zero2_g16_multinode.yaml` 两节点各 8 进程，桶增到 2 亿元素，开启通信重叠，参数与优化器均留在设备上。
- `ds_zero2_g24_multinode.yaml` 三节点各 8 进程，共 24 进程，沿用 2 亿元素桶和跨节点配置的通信重叠设置。

### 参数、梯度与混合分片

`FULL_SHARD` 分片参数、梯度与优化器状态，`HYBRID_SHARD_ZERO2` 在节点内分片、节点间复制。本组均使用 `fsdp_use_orig_params=true`。名称带 `limit_all_gathers` 的文件沿用 Accelerate 插件的默认限制，源 YAML 省略该开关。

- `fsdp_full_shard_g2_limit_all_gathers.yaml` 单机 2 进程全分片，以 `SHARDED_STATE_DICT` 保存分片状态，关闭前向预取。
- `fsdp_full_shard_g3_limit_all_gathers.yaml` 单机 3 进程全分片，沿用分片状态与 `BACKWARD_PRE` 反向预取。
- `fsdp_full_shard_g4_limit_all_gathers.yaml` 单机 4 进程全分片，保存分片状态，供四卡全分片训练及数值对照。
- `fsdp_full_shard_g8.yaml` 单机 8 进程 FSDP1 全分片，保存分片状态，开启反向预取，关闭前向预取与参数卸载。
- `fsdp_full_shard_g8_limit_all_gathers.yaml` 单机 8 进程全分片。解析后的 YAML 字段与同组八卡 `FULL_SHARD` 文件完全相同。
- `fsdp_hsdp_g16_multinode.yaml` 两节点各 8 进程，`HYBRID_SHARD_ZERO2` 在节点内分摊梯度与优化器状态，跨节点同步副本，保存分片状态。
- `fsdp_hsdp_g16_limit_all_gathers_multinode.yaml` 两节点共 16 进程，解析后的字段与同组普通 16 进程混合分片文件完全相同。
- `fsdp_hsdp_g32_limit_all_gathers_multinode.yaml` 四节点各 8 进程，把同一混合分片与分片状态保存策略扩到 32 进程。
- `fsdp_shard_grad_g8.yaml` 单机 8 进程使用 `SHARD_GRAD_OP`，采用 `FULL_STATE_DICT`，开启前向预取及节省 CPU 内存的加载。
- `fsdp_shard_grad_g8_sharded_state.yaml` 单机 8 进程保留 `SHARD_GRAD_OP`，显式选 FSDP1 和 `SHARDED_STATE_DICT`，关闭前向预取及节省 CPU 内存的加载。

## 在线强化学习作业

本节文件均在 `scripts/configs/rl/`。PPO 使用 GAE、价值头和动作块级奖励，GRPO 使用组内相对优势和动作级奖励。`rlt_ac` 冻结第一阶段特征，在环境回合与回放上训练小型 Actor 和双 Critic。作业可用顶层 `runtime` 路径引用相对于作业文件的精简 Runtime。PPO／GRPO 只接受共享的计算、参数、归约、优化器精度和学习率、权重衰减，RLT 只接受冻结特征的计算与参数精度。重复或超出范围的字段会报错。[在线训练配置](../training/online_rl.md)

### Habitat 与 UE 导航

`workers` 和 `slots_per_worker` 给出环境服务数与每服务槽数。`cluster.component_placement` 分配 Actor、rollout 和环境进程，`algorithm.group_size` 是每组采样数，`data.rollout_batch_size` 是采集批量。`validation` 配方经 `train --config` 启动时仍会更新策略。Habitat 作业使用 `val_unseen`，每次执行最多 8 步动作，UE 作业使用 NavBench `val_seen`，每次最多执行 16 步。

- `habitat_validation_ppo_8habitat_1slot.yaml` 用 8 个单槽远程服务，Actor 在 0，rollout 分布于 0–7。PPO 组大小 1，采集批量 8，全局训练批量 8，任务上限 64，最多 5 轮。
- `habitat_validation_grpo_8habitat_1slot.yaml` 同为 8 个单槽服务，Actor、rollout 和环境各用一个进程。GRPO 组大小 8、采集批量 1，用同组的 8 条轨迹计算优势，全局训练批量 8。
- `habitat_validation_smoke_ppo_1habitat_1slot.yaml` 文件名含 `1habitat`，`workers` 实列两个单槽服务。Actor、rollout 和环境各用一个进程，采集及全局训练批量均为 2，任务上限 4，回合与采集轮上限均为 32 步，只做 1 个训练步。
- `habitat_stable_ppo_8habitat_1slot.yaml` 用 8 个单槽服务，采集 2 轮、更新 1 轮。PPO 加入 KL 与裁剪跳步门限，奖励包含偏航线和终距惩罚，噪声降至 0.20，采集批量 16、全局训练批量 192，最多 64 步。
- `habitat_stopaware_multiscale_ppo_7habitat_1slot.yaml` 用 7 个单槽服务，Actor 占 0，rollout 占 1–7。十帧前视历史配合多尺度近目标奖励、误停惩罚、两次确认的停车门控和无进展截断。`flow_ode_noise` 噪声为 0.04，采集批量 7、全局训练批量 56，最多 32 步。
- `ue_validation_grpo_2ue_8slot.yaml` 用两个各 8 槽的 UE worker（端口 5851、5852），Actor 占 0–3，rollout 占 4–7。GRPO 组大小 8、采集批量 4，关闭自动重置，全局训练批量 256。
- `ue_validation_ppo_2ue_8slot.yaml` 沿用 2×8 槽与相同进程布局，worker 端口为 5853、5854。PPO 组大小 1、采集批量 32，开启自动重置，每次采集 2 轮、更新 1 轮，全局训练批量 256。

### 在线 RLT 作业：机器人后端

episode 作业的 `model.model_path` 指向冻结的 Stage 1 checkpoint，必填的 `model.config` 接受匹配的完整 Model YAML、预设或带 `model:` 外层的映射。解析器核对冻结的架构与算子，按 `rlt_head` 构建 Actor 和 Critic。`env.<backend>.action_encoding` 提供物理转换并与 Stage 1 已声明的坐标核对。旧 `algorithm.action_std`、`algorithm.output_activation`、`algorithm.critic_input_projection`、`algorithm.action_encoding` 均会触发配置错误。MuJoCo/LIBERO episode 也按此分工。ManiSkill 的 `native_batched` 配置见[原生配方](../training/rlt.md#stage-2-matched-maniskill)。[旧字段迁移表](../training/rlt.md#episode-action-config)

- `agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml` 通过 Cobot 网关读取观测。默认 `rollout.mode=observe`、`motion_enabled=false`，采 10 份观测，不执行手机放入支架动作。网关需匹配 `master` 参考系 checkpoint 和 `ENACTIVE_COBOT_CALIBRATION` 指定的现场标定。文件另给出训练时的 25 步动作块、200 回合回放容量和每回合 32 次更新预算。
- `arx_mock_rlt_ac_1arx_1slot.yaml` 用进程内 mock 检查 ARX X5 在线回合与执行回执；既不控制真机，也不模拟螺钉插入的物理过程。`rollout.mode=train`、`env.arx.mode=mock`，`chunk_anchor_v1` 动作块长 25，最多 1 回合、每回合 50 步。
- `arx_paper_warmup_rlt_ac_1arx_1slot.yaml` 在同一 ARX mock 后端测试预热调度。`pi05-rlt` 的 Actor 选择 `identity`，`env.arx.action_encoding` 提供弧度标度。`insertion_v1` 仅取插入区间，回放步幅 5，先积累 1000 条记录，Actor 启用门限为 3000 次 Critic 更新。Actor 的 BC／Q 权重再用 8000 次更新过渡，Critic 学习率恒定，每回合更新预算 160，Critic 与 Actor 更新比 2∶1。

这三份文件都选 `algorithm.name: rlt_ac`。两份 ARX 作业的 `model.config` 为 `pi05-rlt`；Cobot 作业引用原有 eager RLT Model，保留 `tanh` Actor 与无投影 Critic。使用定制 Stage 1 策略时，将 `model.config` 指向训练该策略的 Model YAML。Cobot 的 `master` 目标与 ARX 的 `robot` 目标分别使用各自的执行标定。仿真另有匹配的 MuJoCo/LIBERO 和原生批量 ManiSkill 路径。[后端、动作和能力要求](../training/rlt.md#rlt-config-ownership)

## 吞吐、依赖与调度

训练吞吐用 `enactive profile train --model MODEL --data DATA --runtime RUNTIME --init POLICY` 测量。比较样本/秒时应记录硬件、输入形状、全局批量、激活重算、是否计入取数和计时窗口。冒烟配方检查链路能否跑通，`train_diagnostics_*` 采集训练指标，大批量和归约精度是实验条件。ManuFacet 的八卡 H800 记录分别给出了端到端取数训练与输入预驻 GPU 的计时口径，后者包含上游 RLinf 实现的吞吐对照。[ManuFacet 测量条件与结果](../experiments/pi05-manufacet-2026-11-28/throughput.md)

依赖由仓库 `pyproject.toml` 和 `uv.lock` 管理。`uv sync --group train` 安装含 DeepSpeed 的训练依赖，`enactive train setup --group rl` 执行 `uv sync --group rl`，把 RLinf 等在线依赖安装到同一 `.venv`。`--group maniskill` 在 RL 依赖上增加仿真栈。实际算法仍由作业的 `algorithm.name` 选择。[在线训练环境准备](../training/online_rl.md)

调度决定何时采集或更新。在线 RLT 可显式用 `training.schedule=rlinf` 选择同步调度，本目录三个机器人作业都沿用默认 `episode` 调度。`vla_warmup` 控制采集和 Actor 启用门限，`actor_weight_schedule` 控制目标权重，`critic_lr_schedule` 控制 Critic 学习率。离线 Runtime 的 `runtime.objectives.behavior_cloning.weight_schedule` 也可按 Critic 更新数改变 BC 权重，拟合数据始终来自示范缓存。[RLT 调度适配](../training/rlt.md#rlinf-schedule-adaptation)
