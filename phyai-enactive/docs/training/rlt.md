# 表征学习与 Actor-Critic 训练

Stage 1 联合训练动作预测与表征模块，或将表征模块附加到冻结的 `layerwise/action_flow` 策略上。Stage 2 冻结训练后的特征 checkpoint。在线作业用 `algorithm.name: rlt_ac` 通过 RLinf 从环境交互与回放中学习；离线 Runtime 用 `runtime.recipe: offline_actor_critic` 通过共享 Trainer 在已标注的示范上拟合 Actor 和双 Critic。旧 Actor 初始化作业只拟合参考策略的动作。

**RLT 是训练方法，不是机器人或模拟器。** ARX、Cobot 或仿真任务名出现在 Data 中时，描述的是录制示范的来源和动作含义。读取这些示范不会连接设备，也不会为后续训练选择在线后端。

## 两个阶段的配置分工 {#rlt-config-ownership}

| 配置职责 | Stage 1 表征训练 | Stage 2 离线 Actor-Critic | Stage 2 在线 RLT |
| --- | --- | --- | --- |
| Model 与权重 | `pi05-rlt` 用 `model.rlt` 定义表征编码器和解码器。`--init` 提供初始策略 | `--model pi05-rlt-actor-critic` 选择带 `model.rlt_head` 的完整 Stage 2 Model。`--init` 提供冻结的 Stage 1 特征 | episode 作业用 `model.config` 选择同一 Stage 2 Model，`model.model_path` 指向冻结特征 checkpoint。可用 `training.component_init_dir` 加载离线拟合的 Actor 和 Critic |
| Data 与动作 | Data YAML 选择轨迹、相机、动作表示和 `action_horizon` | `prepare` 读取同一动作合同的 Data 和审核过的示范区间，拟合读取特征缓存 | 环境和 rollout 采集新转移供回放。`rollout.chunk_size` 选择执行长度，完整预测长度取自 checkpoint |
| Runtime 与训练参数 | `runtime.objectives` 选择损失和权重，`tune_*` 选择可训练组件，`training` 给出学习率与 batch | `runtime` 设置特征提取；`runtime.objectives` 指定行为克隆和蒙特卡洛回报监督，`training` 管优化与更新比例 | 在线作业定义采集、回放与更新调度，支持的共享精度可由作业内的 `runtime` 引用提供 |
| 训练或算法 | 共享 SFT Trainer 拟合动作并重建表征，产出特征策略 | Actor 用带掩码的行为克隆拟合示范动作；双 Q 各自回归同一示范回报标签，产出离线组件 | `algorithm.name: rlt_ac` 选择 RLinf 在线 Actor-Critic 算法，按环境回执和作业调度更新 |

**优化版的两个 Model 共享冻结特征结构。** Stage 1 的 `pi05-rlt` 只声明特征策略，用 `vla__representation_action.yaml` 和示范 Data 联训动作与表征。Stage 2 的 `pi05-rlt-actor-critic` 沿用这些特征与算子，在同一 `layerwise/action_flow` 架构中增加 Actor 和 Critic。离线 Runtime `rlt-offline-actor-critic` 从冻结 checkpoint、Data 和标注准备缓存，再用缓存拟合 Stage 2 Model 的头。在线 episode 可以从拟合出的组件开始采集。[离线拟合与 ARX mock 接续示例](#episode-component-initialization)

**只有在线采集才选执行后端。** 在作业中显式指定 `env.backend`，核对 checkpoint 的动作表示、轴顺序、单位、参考系和执行窗口，再按后端的要求核验标定与执行能力。已实现的路径不能仅靠改名互换：

| 在线 RLT 后端 | 执行什么、如何判断是否匹配 |
| --- | --- |
| [ARX](#stage-2-arx-operator-episodes)（`arx`） | X5 双臂 `robot` 参考系关节目标，夹爪用原始弧度。`mock` 只测回合与回执链路；真机执行器另需核对机器人配置、执行窗口和所请求的能力。 |
| [Cobot](#stage-2-cobot-operator-episodes)（`agx_cobot`） | 已有网关配方从 `master` 参考系绝对目标出发，使用现场 master-to-puppet 标定。不能因同为 14 维双臂就复用 ARX 的夹爪范围或标定。 |
| [MuJoCo / LIBERO](#stage-2-native-libero-episodes)（`mujoco`） | 历史诊断路径使用原生 EEF 增量与夹爪控制指令，按环境实际接受的动作前缀记回执，不把指令解释为关节角。 |
| [ManiSkill](#stage-2-matched-maniskill)（`maniskill`） | 匹配的原生批量配方使用 `pd_joint_delta_pos` 控制器和同步 runner，不走机器人执行器。 |

`train validate`、`train plan` 检查作业和所选后端的配置合同；检查通过不等于真机就绪、取得控制权或模拟任务成功。UE、Habitat 的[导航 PPO/GRPO 作业](online_rl.md)也不是这些 RLT 后端的替代品。

### 在线 episode 的动作配置 {#episode-action-config}

ARX、Cobot 和 MuJoCo 的 episode 作业必须同时提供 `model.model_path` 和 `model.config`。前者指向冻结的 Stage 1 checkpoint，后者接受完整 Stage 2 Model 的预设、YAML 路径或带 `model:` 外层的内联映射。完整 Model 声明 `model_type`、`rlt` 和 `rlt_head`。解析器与 checkpoint 核对冻结的维度、表征和算子。learner 将实际输入维度与物理坐标绑定到 `rlt_head`，再用组件工厂构建 Actor 和 Critic。

从旧 episode 作业迁移时，删除以下四个 `algorithm` 字段。校验器会拒绝其中任何一个，即使它与新位置的值相同。

| 旧字段 | 当前配置位置与含义 |
| --- | --- |
| `algorithm.action_std` | 完整 Model 的 `model.rlt_head.actor.action_std`，激活前的归一化噪声标准差 |
| `algorithm.output_activation` | `model.rlt_head.actor.output_activation`，归一化输出的 `identity` 或 `tanh` |
| `algorithm.critic_input_projection` | `model.rlt_head.critic.input_projection`，各输入的投影宽度。`null` 选择无投影的 Critic |
| `algorithm.action_encoding` | 物理标度、偏移和标定归 `env.<backend>.action_encoding`。原编码中的输出激活移至 Model 的 Actor 声明 |

ARX 论文预热作业选用 `pi05-rlt-actor-critic`，并在 ARX 后端声明实际的关节标度与夹爪范围。

```yaml
algorithm:
  name: rlt_ac
model:
  model_path: ${ENACTIVE_RLT_FEATURE_CHECKPOINT}
  config: pi05-rlt-actor-critic
env:
  backend: arx
  arx:
    action_encoding:
      version: chunk_anchor_v1
      joint_delta_scale: [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
      gripper_ranges_rad: [[-2.8, 0.1], [-2.8, 0.1]]
```

后端将显式物理转换与 Stage 1 已声明的动作坐标核对。旧 checkpoint 缺少坐标时按后端配置执行，Cobot 还需要现场标定。两份 ARX 作业选 `pi05-rlt-actor-critic`。Cobot 作业选匹配 eager 特征策略的 Stage 2 Model，使用有界 `tanh` Actor 与无投影 Critic。若 Stage 1 使用自定义维度或算子，请在对应的完整 Stage 2 Model 中保留这些设置并声明 `rlt_head`。冻结生成器的输出可以比环境接受的动作更宽。ManiSkill 的 `native_batched` 作业使用其匹配的原生协议。[Model 配对与字段](../configuration/yaml-models.md#rlt-head)

## Stage 1：特征 Checkpoint {#stage-1-feature-checkpoint}

下面以 ARX X5 录制示范为例：`ENACTIVE_ARX_DATASET` 指向双臂示范，`INIT_CHECKPOINT` 指向与所选 Model 和 Data 匹配的初始策略。示例显式选双卡 DDP；它不是 RLT 的必要条件。Data 定义 H50 和 `chunk_anchor`，Runtime 设 `action: 1.0`、`representation: 1.0` 和 `language: 0.0`。

```bash
enactive train pi05-rlt scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml \
  --runtime scripts/configs/runtime/vla__representation_action.yaml --init "$INIT_CHECKPOINT" \
  --accelerate ddp-g2 --output outputs/rlt/arx-stage1
```

Stage 2 使用这次训练保存的特征 checkpoint。已有审核标注时按[离线 Actor-Critic 步骤](#offline-stage2-actor-critic)准备缓存并拟合。从环境采集时使用[在线 ARX 作业](#stage-2-arx-operator-episodes)。

共享 Trainer 路径复用 SFT 数据与 action-flow 策略。它可以同时训练动作预测与表征重建，也可以将表征模块附加到已训练并冻结的 SFT 策略上。LIBERO CI 采用后者，以使原始 SFT checkpoint 保持精确的行为基线，而不在 RLT runner 内重复执行 SFT。该冻结策略的 LIBERO 路径仅作为历史诊断方案，并非 RLinf 上游训练配方。上游工作流目前在两个分支均使用 ManiSkill，采用预训练的 `pi05_base` 初始化并进行动作与表征的联合训练。其 Enactive Stage 1 适配器继承原生 RLinf SFT worker、loader、优化器与 runner，仅替换模型构建部分。每次原生保存都会在 actor checkpoint 的 `policy/` 目录下同步导出一个可移植的 Enactive checkpoint，保留训练后的 VLA/RLT 权重、组件存储 dtype、激活配置、归一化参数与 tokenizer。特征加载与评估应使用 `policy/` 目录；精确的训练恢复（exact resume）则使用其旁的原生 checkpoint。导出成功并不代表任务学习有效，详见[上游 CI 协议](../development/ci.md#rlt-upstream-workflow)。序列化生成器与可移植 manifest 均会记录所选的 `num_steps`。当初始化资产包含与训练无关的推理 sidecar 时，`pi05_maniskill_stage1 --policy-contract-source <directory>` 可用于显式选择仅含元数据的导出合同。其 `contract.json` 使用 `enactive.policy-export-contract.v1` schema，对 `normalization.json`、`vla_metadata.json` 与 `policy_tokenizer.model` 进行哈希校验，并声明动作合同及允许的推理设置。导出过程会检查维度、horizon 与去噪步数，并将合同摘要记录到 `policy-export.json` 中。该选项无法提供模型权重、训练算子或精度设置；训练输入、实时模型配置与原生恢复状态均保持不变。省略该选项则会保留初始化器的 sidecar。在宣称模型具备学习效果之前，训练后的策略仍须通过实际推理合同检查与固定评测。

如需显式的进程级 RNG 对照，可添加 `--paired-rng`（默认关闭）。模型构建种子取自经验证的初始化参考；首次全新训练前向使用 `actor.seed + rank`（可通过 `--actor-seed` 显式指定），后续前向延续同一随机数流。精确恢复会保留原生 checkpoint 还原的 RNG 状态，并要求记录的 RNG 协议与 world size 一致。该选项不会改变算子精度、初始化资产、共享 Trainer 的单样本 RNG 或推理配置。仅匹配种子本身并不足以证明初始张量或训练更新一致。独立的原生对照组使用 `tools.ci.rlt_upstream_control stage1 --paired-rng --initialization-seed 0 --actor-seed 2026` 并传入所需的路径与执行参数。它会将一个轻量级原生 worker 子类与共享 RNG 工具复制到隔离运行环境中；Enactive 运行时导入仍被禁止。原生模型、loader、优化器与 runner 均保持原始实现。其可选参数 `--resume-dir` 用于指定原生 runner 的 checkpoint 根目录，并要求存在匹配的逐 rank RNG 合同 sidecar。两个配对 worker 均要求原始 checkpoint 拥有者实际恢复 RNG 状态；若缺少 RNG 载荷则直接失败，而非静默继续。原生 StatefulDataLoader checkpoint 还额外要求逐 rank 的 `rng.pt` 列表。多卡恢复后的轨迹等价性仍需单独验证。不带该标志时，启动器仍执行未修改的原始入口。

`--actor-placement 1-2` 通过原始调度器显式选择设备；省略时保留源配置中的部署位置。更改 world size 会改变每个 rank 的梯度累积与 RNG 配对，但不会自动改变全局 batch size。

`--fsdp-wrap-strategy grouped_preserve_clip` 是匹配 Stage 1 入口的可选执行策略。默认值 `precision_leaf` 保留现有包裹方式。分组策略会合并实际调用了前向方法的受支持同构视觉、MLP 与表征模块，同时保留 packed vision attention 与共享参数所有权。它为原生优化器的梯度裁剪回调保留原始逻辑扁平梯度分组及顺序，不会改变参数、激活、归约或优化器精度。该策略要求 FSDP1 `NO_SHARD`、`use_orig_params=false`、关闭 CPU offload 与 AMP，且不设置 FSDP 参数/归约 dtype 覆盖。不受支持的自定义或混合所有权模块会被拒绝；未分组的共享所有权模块会在运行时回执中显式列出。

`--fsdp-wrap-strategy decoder_grouped_preserve_clip` 在此基础上，进一步在现有 PaliGemma decoder 层调用边界对同构投影进行分组。它要求联合训练注意力（joint training attention）、split-per-norm AdaRMS 以及配合 `operators.glu.backend: torch_compile` 的受支持常规 Gemma 投影；任意受支持的 GELU 组合均可接受。FP32 归一化层所有权以及最后一个 prefix 层的非活跃输出/MLP 所有权仍保持独立，从而保留 `None` 梯度与优化器权重衰减行为。自定义子树、共享投影参数与异构投影分组均会被拒绝。该选项不改变模型算术、精度设置或参数名称。被扁平化的常规 Linear 子模块会从其当前 weight 视图解析计算 dtype；autocast 与自定义 Linear 子类保留各自原有规则。原有的 `grouped_preserve_clip` 策略与默认策略保持不变。该 decoder 策略还会将每个经校验的同构 SigLIP encoder 层直接作为 packed-attention 的所有权者，避免嵌套 attention 包裹器。仅此策略会标记视觉精度边界以读取当前 Q 投影的 weight dtype；FP32 图像 stem 与已配置的 encoder 精度均予保留。其 checkpoint 回执会记录视觉所有权布局与版本，因此旧版仅含 decoder 布局的 checkpoint 无法在此布局下静默恢复。完整更新等价性是在禁用 AMP 的条件下验证的；分组运行时配置守卫仍会拒绝启用 AMP。

`--fsdp-wrap-strategy decoder_grouped_include_unused` 使用相同的 decoder 所有权者与裁剪合同，但会将最后一个 prefix 层的输出投影与 MLP 纳入该层活跃投影的扁平参数中。FSDP 随后会为这些未使用的投影提供零梯度切片，而现有优化器会对其应用该扁平参数的 Adam 步数计数器与权重衰减。这与 `decoder_grouped_preserve_clip` 保持独立 `None` 梯度的行为不同；仅在需要匹配包含未使用参数的扁平布局时才应显式选择该策略。归一化层所有权者、未使用的 state 投影、模型运算及存储 dtype 均保持原有边界。包裹回执会记录这一独立策略，因此精确恢复会拒绝来自其他策略的优化器 checkpoint。若要宣称该选项对齐了完整训练状态，必须在不设 zero/None 或步数计数器例外的情况下校验原始梯度与所有 Adam 字段。具体化的零梯度可能会向默认逻辑范数向量中引入额外项并改变其舍入结果。因此，匹配参考训练布局还必须配合捕获的 `--clip-layout-contract` 与 `--reduction-layout-contract`；仅靠包裹策略本身并不足以确立一致的梯度裁剪或分布式更新。

`--fsdp-wrap-strategy flow_grouped_preserve_clip` 扩展了 decoder 策略，允许现有的 FP32 flow 模块拥有其常规的时间条件（time-conditioning）与 split-AdaRMS 投影。它保留独立的 prefix 与 suffix decoder 模块、FP32 归一化层以及未使用的 state 投影所有权者。仅允许受支持的唯一、可训练 FP32 投影进入分组；其算术与参数名称保持不变。通过在新的包裹合同中记录显式的子模块注册顺序，原始动作输入/输出逻辑分组得以保持连续。可配合 `--fsdp-reduction-strategy logical_groups` 以保留原始集合通信边界。这是一个独立的可选策略：旧版 decoder checkpoint 无法直接恢复到其变更后的优化器布局中。可移植策略导出与模型精度配置均独立于此训练期选择。

`--fsdp-reduction-strategy logical_groups` 显式保留 Enactive 原有的逻辑扁平分组，同时用于梯度通信与梯度裁剪。当需要保留原有分布式更新算术时，应与上述分组包裹策略之一配合使用。默认值 `flat` 保留现有 FSDP 通信方式。合并扁平张量会改变集合通信的块大小，即便本地梯度完全一致，也可能改变浮点归约结果；归约 dtype 不变本身并不能保证分布式更新一致。这些分组不必与其他实现的扁平布局一致。逻辑分组策略使用相同的 dtype、平均系数与进程组，不改变 NCCL 算法设置。它要求已准入的 FSDP1 `NO_SHARD` 分组配置。其稳定的归约合同会持久化在包裹 sidecar 中；精确恢复会拒绝不同的归约策略。该策略不改变可移植推理元数据或模型的精度配置。

如需可复现的算子核（kernel）控制，两个 Stage 1 CI 入口均接受 `--deterministic-compute`；原生入口还额外要求 `--paired-rng`。请在启动进程前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（或 `:16:8`）。入口会在 CUDA/Ray 启动前检查该环境变量；每个 worker 会启用严格的 PyTorch 确定性算法并在首次前向时进行校验。省略该标志则保留现有 kernel 选择。显式的计算与工作空间合同参与精确恢复，且不改变模型 dtype。

可选的仅限 CI 参数 `--clip-layout-contract PATH` 用显式捕获的参考扁平参数合同替换梯度裁剪布局。它使用相同的 PyTorch 裁剪函数与存储 dtype，同时保留模型运算、通信分组与优化器所有权。默认配置保留 Enactive 原始逻辑分组。合同摘要参与精确恢复；不同布局需要重新启动全新训练。缺失梯度在优化器中仍保持 `None`，即使在复现参考分组时需要构造临时零切片也是如此。因此，有效更新一致并不意味着非活跃 Adam 计数器一致，也不代表任务学习有效。该控制项要求分组的 `NO_SHARD` 配置。

独立的 CI 选项 `--reduction-layout-contract PATH` 使用相同的捕获布局格式来控制通信打包方式。它要求归约策略为 `flat`，且不能与 `logical_groups` 同时使用。模型包裹与算子均保持不变：延迟钩子（deferred hook）会记录梯度就绪状态，随后 worker 在最后一次同步反向传播之后、原始优化器入口之前按各分组执行通信。版本 1 对所有活跃分组求平均；版本 2 要求为每个分组显式声明 `communication: mean` 或 `communication: local`。`local` 分组跳过平均但保留其活跃梯度，即使 `local` 切片与平均切片共享同一个扁平参数也是如此；它们仍参与该 rank 完整的裁剪范数计算与 Adam 更新，而非非活跃附加项。存储 dtype、默认平均系数与 `None` 梯度均予保留。运行时准入要求 `NO_SHARD`、`use_orig_params=False`、无 offload 或 FSDP 精度转换、禁用 GradScaler 以及独占钩子所有权。所有 rank 必须在布局、活跃梯度、通信模式与更新代数上达成一致。只要存在任意 `local` 分组，准备阶段、运行时与 checkpoint 入口就都必须指定 `--checkpoint-format local_shard`：复制型 DCP 状态去重无法保留各 rank 分化的参数与优化器状态。精确恢复要求相同的 world size、布局摘要、通信模式与已保存的包裹合同；可移植策略导出不受影响。

版本 3 保留版本 2 的通信模式，并允许在 `mean` 分组上配置可选的 `reduction_tree`，例如 `[0, [1, [2, 3]]]`。每个进程组 rank 必须作为整数叶子节点恰好出现一次；每个内部节点为二元列表。叶子节点索引实际进程组的 gather 顺序；`process_group_ranks` 记录对应的全局 rank（包括子进程组情形）。该分组先应用原始 predivide 系数，gather 真实的各 rank 本地打包梯度，在存储 dtype 下逐个执行二元加法，再应用原始 postdivide 系数并将结果拷回。全过程不进行精度提升、操作数替换或结合律重排。未配置树结构的分组保留默认集合通信；`local` 分组不能携带 `reduction_tree`。所有 rank 在数值通信前必须准入相同的树结构与 rank 映射，且两者均作为显式字段写入安装器、单步与精确恢复回执中。更改其中任意一项都需要全新训练。该可选功能会占用与分组大小及进程组 world size 成正比的额外 gather 缓冲区；它并不决定参考集合通信在未来更新中实际使用的归约树。

观测器必须在 `_reduce_reference_gradients()` 返回后捕获归约后的梯度；外层 `optimizer_step()` 入口处仍包含本地梯度。该可选机制会改变通信重叠行为，属于数值对照控制项，而非默认加速优化或整模型对齐的证明。

解析后的训练配方与 `fsdp-wrap-rank-*.json` 均会记录此选择。匹配的 Stage 1 CI 入口还接受显式三元组 `--autotune-contract PATH --autotune-contract-sha256 SHA --autotune-cache-root ABS_PATH`，用于选择从实际参考 kernel 启动中捕获的编译器配置。该可移植 JSON 将每个 rank 生成的 kernel 源码摘要、配置集摘要及选定的启动配置绑定到编译器、工具链、设备与 world size。准备阶段在不初始化 CUDA 的情况下完成校验；每个 worker 在模型构建前验证其实际设备，并仅向全新的 `rank-N/inductor` 缓存目录注入种子。Enactive 仍自行编译其 kernel。参考代码、编译器缓存、RNG 与训练入口均保持不变。缓存根目录可位于各节点本地；每个全局 rank 目录在启动前必须不存在（包括重启时）。`autotune-rank-N.json` 记录注入情况，而现有训练状态 sidecar 则为精确恢复绑定 manifest 摘要与软件标识（不含临时缓存路径）。仅注入缓存并不证明发生缓存命中：数值验收还必须验证实际生成的源码与启动选择、完整梯度、裁剪结果、Adam 状态与权重。省略该三元组则保留现有编译器行为；可移植推理元数据不变。

原生 checkpoint 包含 `enactive-fsdp-wrap.json`；精确恢复要求策略与逻辑分组摘要一致。不含该 sidecar 的旧 checkpoint 沿用 `precision_leaf` 语义。可移植推理策略保留其模型权重与算术合同，不受训练期包裹策略约束。在替换正式训练任务前，务必在目标 rank 数量下验证完整梯度、裁剪、Adam 状态与参数更新：单步梯度一致或双 rank 检查并不能确立 8-rank 的更新轨迹一致。

`--checkpoint-format local_shard` 显式选择原生运行时的逐 rank checkpoint 格式用于训练恢复；默认格式仍为 `dcp`。训练配方与包裹 sidecar 会持久化该格式，且 local-shard 恢复要求相同的 world size 与包裹合同。可移植 `policy/` 导出仍使用完整权重，独立于此训练状态格式。请针对所选格式执行保存/加载验收：在已测双 rank `NO_SHARD` 运行时中，两种包裹策略下的 DCP 优化器加载均告失败，而原生 local-shard 路径则精确恢复了参数、Adam 状态、调度器与逐 rank 随机状态。这并不确立 DCP 兼容性，也不允许在恢复 local-shard checkpoint 时更改 world size。

`--fsdp-tensor-view-setter guarded_direct` 可选地在每个准入的匹配分组 FSDP handle 上启用 PyTorch 的直接 Tensor 视图赋值。默认值 `checked` 保留现有赋值路径与 checkpoint sidecar。该可选路径要求常规模块属性语义、FSDP1 `NO_SHARD`、`use_orig_params=false` 以及现有的无 offload/无 AMP 精度合同。在修改任何 handle 之前，它会拒绝自定义属性访问、类级参数描述符、活跃的全局参数注册钩子以及已被覆盖的 setter。checkpoint/state-dict 操作期间的参数赋值仍保留 PyTorch 的 checked setter；模块前向钩子与张量算术保持不变。解析后的配方与包裹 sidecar 会记录此选择，精确恢复会拒绝不同的选择。该选项不改变模型配置或可移植推理元数据。用于正式训练前，必须在目标设备上验证完整更新与原生恢复；CPU 计时不能证明 GPU 吞吐提升。

匹配的 Stage 1 CI 会在原生 worker 初始化模型与 FSDP 之后显式应用 `float32_matmul_precision=high`，以匹配原生 Pi0 构造函数的设置。`pi05_maniskill_stage1 --float32-matmul-precision highest` 用于选择显式算术控制；它不会转换参数类型或改变模型计算 dtype。解析后的 `enactive_sft.compute` 配方与 `runtime-rank-*.json` 会记录该选择及实际标志。首次模型前向会在 `first-forward-rank-*.json` 中校验这些标志，若发生漂移则直接失败，而非静默重置精度。配对的 P0/P1 评测使用相同的默认计算合同。该 CI 设置不改变常规训练的精度默认值，也不影响独立的原生 RLinf 入口。

匹配的 Stage 1 诊断入口接受工具专用覆盖参数，并将生效的算子对写入导出的 checkpoint。如需可复用的配置，请使用 Model YAML。

```text
--operators '{"mot_attention":{"numerics":"qk_softmax_fp32","backend":"torch_eager"},"prefix_attention":{"numerics":"qk_softmax_fp32","backend":"torch_eager"},"vision_attention":{"numerics":"packed_qkv","backend":"torch_mha"},"rms_norm":{"numerics":"fp32_rms","backend":"torch_eager"},"rotary_embedding":{"numerics":"fp32_rotation","backend":"torch_compile"},"gated_residual":{"numerics":"gated_add","backend":"torch_compile"},"gelu":{"numerics":"erf","backend":"torch_gelu"},"glu":{"numerics":"activation_product","backend":"torch_compile"},"vision_attention_scaling":{"numerics":"scalar_multiply","backend":"torch_eager"},"text_embedding_scaling":{"numerics":"scalar_multiply","backend":"torch_eager"}}'
--training-attention-execution joint
--vision-qkv-layout packed
--rlt-sdpa-backend math
--image-training-augmentation none
--flow-matching-loss-reduction dense_mean
```

将上述标志附加到 `python -m tools.ci.pi05_maniskill_stage1` 命令中，并配合现有的 checkpoint、溯源（provenance）与原始配置参数使用。省略 `--operators` 会保留 checkpoint 中每一项算子选择。RMS 配置项仅适用于 PaliGemma 的非自适应 prefix 归一化层。联合损失注意力（joint loss attention）要求全注意力、split adaRMS、无 knowledge insulation 或 generator memory，且使用 `qk_softmax_fp32 / torch_eager` 或 `scaled_dot_product / torch_sdpa`；带缓存的动作推理仍保持拆分执行。这些选项不改变参数、计算、优化器、归约或导出精度，仅用于提供受控对照。仅当对照组提供已预处理图像或有意关闭增强时，才应使用 `none` 图像增强。Stage 1 启动器会将该选择记录到 `resolved.yaml` 的 `enactive_sft.image_training_augmentation` 字段中（默认 `random`），并传递给训练输入适配器；恢复匹配运行时须使用相同模式。`dense_mean` 使用直接均值并拒绝存在被掩码的有效损失元素；默认值 `masked_mean` 保留常规监督与 padding 语义。仅选择这些选项并不足以确立完整的 RLinf 数值一致性或任务学习效果。

`operators.gelu` 选择激活公式与后端，`operators.glu` 选择该激活与 up 分支乘法的 eager 或编译执行方式。PaliGemma 支持全部六种组合。版本化选项与 checkpoint 迁移详情见[算子配置](../configuration/index.md#operator-field-naming)。

### 可复用的 Pi05 数值对照配置 {#reusable-pi05-numerical-comparison-configuration}

使用 Model 别名 `pi05-rlinf` 进行固定版本的 RLinf 对照。该别名选择 `layerwise-paligemma-action-native-und-vision-packed-qkv`，即带 packed 视觉投影的 Enactive `layerwise/action_flow` 配置。OpenPI LIBERO 20-step golden 则使用 `pi05-openpi`，将 Torch SDPA 与 `flax_tanh / torch_eager` GELU 组合。可通过解析别名查看对应的 YAML 路径。

```bash
python -m cli config resolve model pi05-rlinf
```

模型预设只是对照的一部分，而非完整的训练配方。必须显式选择实际导入的初始化 checkpoint。Data 配置负责任务与 horizon；runtime 配置负责训练目标与精度；RLT 表征结构则是独立的 checkpoint/模型能力。

对于新的 native-batched Stage 2 运行，请通过 `model.config` 选择同一份 Model YAML；`model.model_path` 仍是唯一的 checkpoint 权重来源。从原生配方复制而来的 Enactive 输入 YAML 中应移除 `rollout.rlt_feature_model.model_path`，启动计划会自动为 rollout worker 推导该字段。解析后的模型配置会提交到特征合同中，并在加载 Stage 2 actor 进行评估时复用。包括 `operators.vision_attention` 在内的算子选择属于 Model YAML；不要添加对照专用 CLI 开关，也不要通过精度字段来选择注意力实现。该数值预设显式为视觉部分选择 `packed_qkv / torch_mha`。OpenPI 的 `flax_tanh / torch_eager` 预设保留为独立的模型配置。

如需执行已验证的训练后 checkpoint 推理对照，还须同时使用以下配置：

- 转换器显式参数 `--weight-load-semantics rlinf_selective_bf16` 及兼容的 `--preserve-source-storage`。这会复现参考加载器的有效权重值，包括后续恢复为 FP32 的孤岛参数上所保留的 BF16 舍入误差。默认的 `source` 转换有意保留原始数值。
- 状态与动作统计中均使用 `normalization_arithmetic: float32_input_float64_stats`，且可移植 checkpoint 中的 tokenizer、动作/状态维度、图像 batch size 与去噪步数完全匹配。
- 在**两个**分支中均运行 `pi05_maniskill_eval --mha-fastpath disabled`，并配合相同的捕获观测与显式噪声。这是受控计算合同，而非原先默认的融合 MHA（fused-MHA）评估。

受控训练证据涵盖两步全网训练（8753；第一步学习率为零，第二步更新权重）；推理证据涵盖 16 条真实观测组成的固定 batch，其完整模型/物理动作与观测到的中间边界均完全一致（8905）。这些结果不能确立任意形状或分布式场景下的等价性、闭环成功率或 Stage 2 提升。特别地，不得将早期默认 MHA 的成功率与此显式计算合同下的评估混用。

历史 LIBERO GPU 工作流也支持通过 `sft_output` 复用已有 SFT 产物，从而避免在诊断运行中重复训练策略。产物标识与复用规则见 [CI 协议](../development/ci.md#from-sft)。

表征模块是一个 Transformer 编码器/解码器，而非 actor MLP。其编码器将 VLM prefix 压缩为一个连续向量 `z_rl`；解码器通过带掩码的 MSE 目标学习重建经过 detach 的 prefix。RLT 表征预设在编码器与解码器中各使用两层，token 维度为 2,048；上述 Pi05 算术预设不会创建该模块。后续阶段中，actor MLP 接收 `z_rl`、机器人状态与参考动作来预测动作块（action chunk）。在 Cobot/LIBERO 路径上，可在在线 actor-critic 训练之前通过离线 actor 模仿学习初始化这一独立动作预测器。

`pi05-rlt` 在 ManuFacet 测速的基础 Model 上加入 `model.rlt`。MoT 和视觉注意力使用 Torch SDPA，GELU 使用 PyTorch tanh，GLU、RMSNorm、RoPE 和 gated residual 选择 Triton 融合实现。独立语言前缀注意力沿用文本组件设置。基础模型在 8×H800、三视角 H50、每卡 B123、全量重算及 BF16 归约下测得 191.29 样本/s。带 RLT 分支的端到端吞吐待实测。[算子与拓扑消融记录](../experiments/pi05-manufacet-2026-11-28/optimization_ablations.md)

使用 Cobot 绝对关节动作复现已有 eager 配方时，选择 `scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml`，并匹配 checkpoint 的绝对动作约定。

结构化的 `model.rlt` 映射保存在 checkpoint 中。共享的 `runtime.objectives.representation` 系数控制重建损失权重，精度由常规 runtime 精度字段控制。

如需仅针对表征模块的注意力 kernel 控制，可在模型 YAML 中设置 `model.rlt.sdpa_backend: math`，或在运行 `enactive train` 时传入 `--set model.rlt.sdpa_backend=math`。默认值 `auto` 保留 PyTorch 自动分发。该设置随表征配置保存，并可独立于 checkpoint 所属结构形状进行修改；省略时保留已保存的选择。它不会改变 VLA 注意力或任何精度字段。作用范围与计算权衡见[表征合同](../architecture/models/representation_tokens.md)。

如需在保留原始 SFT 策略的前提下仅训练新增的表征模块，可按如下方式设置现有运行时目标与训练开关：

```yaml
runtime:
  objectives: {action: 0.0, language: 0.0, representation: 1.0}
  train_architecture: full
  tune_vlm: false
  tune_dit: false
  tune_bridge: false
```

共享的 action-flow 前向仍会消费规范动作输入及其有效性掩码。其动作损失权重为零；重建过程会 detach understander 特征，仅更新 `rlt_module`。因此该配置需要具备动作数据的轨迹源，不能使用纯文本数据集。冻结原始策略必须是显式的：仅将动作系数设为零并不会冻结其参数。除检查表征编码器与解码器均正常更新外，还须验证原始 checkpoint 的所有张量与归一化参数保持完全一致。若将动作系数设为正值并开启相应训练开关，仍可进行表征与动作的联合训练。

对于 LIBERO，从 π0.5 SFT checkpoint 出发并保留其 `step_delta` 动作合同、7 维动作、8 维状态、归一化参数与 tokenizer。在现有 `action_flow` 配置中加入 `model.rlt` 表征结构，并使用共享表征目标进行训练。Stage 2 启动前，产出的特征 checkpoint 必须包含已训练的表征权重；仅附加未训练的表征模块或仅声明 `model.rlt` 并不能构成已训练的特征提取器。

同一个 checkpoint 可以启用 `generator_memory: {type: ttt}`，配合共享的全 episode 数据合同与 TBPTT 适配器；动作目标与表征目标保留各自独立的运行时权重。表征重建使用 detach 后的 understander 特征，因此它训练表征模块，而动作损失训练循环生成器记忆（recurrent generator memory）。

可选的离线导入工具为 `python -m tools.checkpoint.convert_rlinf_rlt --help`。它要求显式提供源权重、归一化参数、tokenizer、元数据、action horizon 以及有效动作维度。导入校验通过并不代表物理任务性能达标。

对于混合 FP32/BF16 源权重，传入 `--preserve-source-storage` 可保留每个映射张量的原始 dtype，包括 FP32 表征参数。不带该选项时，沿用现有的 `--dtype` 转换规则。导出的 manifest 会记录实际参数与持久化 buffer 的存储类型，供常规 `torch_dtype="auto"` 加载使用。状态归一化保留其自身的源宽度；`--valid-action-dim` 仅作用于动作。

`--weight-load-semantics source` 为默认值，在执行现有导出 dtype 选择前保留源张量数值。显式替代项 `--weight-load-semantics rlinf_selective_bf16` 用于复现固定版本 RLinf 加载器的有效权重：加载后，`llm` 与 `img` 张量先经过 BF16，随后视觉 stem/position 与语言/自适应归一化参数再转回 FP32 **并保留 BF16 舍入结果**；动作、时间、状态、价值与 RLT 所有者不经过该 BF16 转换。该选项仅用于复现参考评估行为，不会修复或提升源训练权重。它接受 FP32/BF16 源张量，且绝不修改源文件。

现有 `--preserve-source-storage` 的语义保持不变。将其与有效加载语义选项组合使用时，要求源 checkpoint 的张量 dtype 已符合选择性存储合同，不兼容的组合将显式报错。不启用存储保留时，现有全局 `--dtype` 导出转换依然生效并单独记录。`conversion_report.json` 记录所选加载语义、源/有效状态与张量哈希、变更元素数量以及实际导出存储类型。仅比对源文件哈希不足以证明有效推理权重一致。显式的绝对目标关节元数据保留其 `robot` 或 `master` 参考系；导入器不会将仿真器关节重新标记为 master 关节。绝对目标不要求状态与动作宽度相同（例如 state9/action8），而相对 chunk-anchor 转换仍要求宽度匹配。

`--config-source /path/to/config-directory` 接受通过常规配置所有者保存的 checkpoint 本地 `ActionFlowConfig`。其显式算术选择与 RLT 结构会被保留；若 horizon、表征形状、actor 或绝对目标合同存在冲突，导入器会拒绝执行。导入 5 步评估配方时使用 `--num-inference-steps 5`，该值会写入模型配置与运行时元数据；现有默认值仍为 4 步。这些选项不改变训练默认值。若源管线使用 FP32 数值与 FP64 分位数统计，请设置 `--normalization-arithmetic float32_input_float64_stats`，以在解码中保留 FP64 统计前的 FP32 `(action + 1) / 2` 运算。该选项针对状态与动作统计分别独立存储；省略时保留源声明，若源未声明则沿用现有 FP32 默认值。

## 离线 Actor 初始化 {#offline-actor-initialization}

在采集由 actor 控制的 episode 之前，小型 actor 可以先在已记录观测上模仿其冻结的参考策略。该流程复用现有的轨迹读取器、模型特征钩子与 `VLACoTrainer`，不启动机器人 worker，也不创建额外的策略服务。

初始化器通过同一套特征缓存、trainer 与组件加载器同时支持两种动作编码：

| 编码 | 已记录观测 | 模仿与验证坐标 |
| --- | --- | --- |
| `chunk_anchor_v1` | 含 `absolute_target` 或 `chunk_anchor` 动作的物理关节轨迹 | 分组计算关节与夹爪误差。此处 Cobot 示例的夹爪单位是米；旧验证指标 `gripper_mae_m` 的命名不表示其他设备的夹爪值已换算为米 |
| `direct_affine_v1` | 含 `step_delta` 动作的规范 LIBERO 轨迹 | 全部 7 个动作维度上的统一归一化指令误差 |

LIBERO 的 8 维状态并非动作锚点。其 7 维 EEF 控制器指令在准备与拟合全过程中始终保持直接指令语义，不会因为共用传输层而变成关节角语义。

请使用常规 **observe 模式** 的 RLT 配置来准备缓存，并确保其 checkpoint、标定与动作编码与目标在线运行完全一致。要求初始化组件的训练配置无法自行引导生成缺失的组件。

```bash
enactive train prepare --config scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml \
  --data /path/to/joint_position_data.yaml \
  --output outputs/rlt/features --device cuda --stride 25 --seed 1234
```

对于 LIBERO，在同一命令中使用下文原生配置的 observe 模式版本及其配套 LIBERO 数据配置。数据的 horizon 必须与冻结 checkpoint 的参考 horizon 一致；`chunk_size` 选择 actor 预测的前缀长度。准备阶段会拒绝不兼容的数据源或动作语义。

特征提取按 episode 顺序遍历选定帧，遵循 checkpoint 的视觉历史长度，且仅在单个 episode 内传递循环状态。缓存会记录冻结特征标识、精度、动作编码、源 episode 以及样本哈希。训练目标是冻结策略预测的动作块，不会用已记录动作替代策略预测。对于 LIBERO，读取器在每个 episode 内应用 `stride`；当 `sample_fraction` 选取子集时，准备阶段仅保留该 stride 网格上的选定帧。无效的 padding 动作步会被掩码屏蔽。

Stage 1 特征标识 v5 保留推理精度与 autocast 合同，并使用共享 prompt 资源摘要绑定实际执行的入口和它直接或间接导入的配方。仅修改被导入的配方也会改变标识。v4 及更早的缓存需要重新运行 `enactive train prepare`，使用相同的冻结 Stage 1、Data 和对应的 Runtime 或 observe 作业，输出到新目录。随后重新拟合并验证 `actor_init`。引用旧标识的 episode 快照需要开始新运行。

按如下关节动作示例创建初始化配置：

```yaml
features: outputs/rlt/features
output_dir: outputs/rlt/actor-imitation
validation_episodes: [source000-episode000003]  # choose complete held-out episodes
input_normalization: true
std_floor: 0.01
reference_intervention_prob: 0.0
loss_weights: {joint: 1.0, gripper: 1.0, velocity: 0.0, acceleration: 0.0}
training:
  max_steps: 1000
  per_device_train_batch_size: 64
  learning_rate: 0.0003
  save_steps: 250
  logging_steps: 25
  gradient_accumulation_steps: 1
  seed: 1234
  use_cpu: false
validation:
  max_joint_mae_rad: 0.02
  max_joint_error_rad: 0.1
  max_gripper_mae_m: 0.005
  max_second_diff_ratio: 2.0
  min_reference_response_gain: 0.25
```

对于 `direct_affine_v1`，需将 `loss_weights` 与 `validation` 映射整体替换为归一化指令配置，例如：

```yaml
loss_weights: {action: 1.0, velocity: 0.0, acceleration: 0.0}
validation:
  max_action_mae: 0.05
  max_action_error: 0.25
  min_reference_response_gain: 0.25
```

`action` 表示全部动作维度上的带掩码归一化 MSE。直接指令模式下的速度与加速度损失同样覆盖全部维度；关节动作模式下的导数损失则仅保留关节维度。两种模式均比较预测差分与参考差分，而非将参考运动惩罚至零。直接指令验证会报告 `action_mae_normalized`、`action_max_error_normalized` 以及逐维归一化误差，其阈值均以编码坐标计，而非弧度或米。`min_reference_response_gain` 用于检验 actor 对参考条件固定变化的响应增益。

目标保持为原始编码后的参考预测值。MuJoCo 直控示例使用 `tanh`，直接指令验证会报告 `reference_outside_fraction` 与 `reference_max_abs_normalized`；留出集中有任何有效目标超出 `[-1, 1]`，验证就会失败，不会裁剪参考预测。请在 `env.mujoco.action_encoding` 中显式选择能覆盖参考范围的 `scale` 与 `center`，并用同一编码准备缓存与训练。原生控制器裁剪属于独立的环境动力学操作。

上述数值阈值仅为任务相关示例，并非物理验收标准或 LIBERO 成功的证明。训练使用 FP32，且输入统计量仅从训练 episode 计算。`reference_intervention_prob` 可选地用另一条训练样本的编码动作替换参考条件（若编码使用锚点，则在当前锚点处解码）；这种合成监督绝不会进入物理转移回放。

```bash
enactive train --config /path/to/actor-imitation.yaml
enactive train evaluate-actor outputs/rlt/actor-imitation/actor-init-00001000 \
  --features outputs/rlt/features --output outputs/rlt/actor-holdout.json
```

训练结果会报告实际组件路径。周期性保存的 `checkpoint-N` 目录包含优化器、调度器、RNG 与组件训练合同；在初始化 YAML 中设置 `resume_from_checkpoint` 即可精确续训。最终的 `actor-init-NNNNNNNN` 目录包含 `actor.safetensors`、`actor_init.json` 与 `validation.json`。在线加载时会校验哈希、特征标识、actor 结构、编码 buffer 以及通过的留出 episode 检查。设置 `training.actor_init_dir` 指向该组件，并设置 `training.require_actor_init: true` 以强制在采集在线 actor episode 前完成已验证的初始化。这些选项适用于两种编码。该组件仅作为 actor 初始化器；可移植部署仍需使用完整导出的策略 checkpoint。

<a id="offline-stage2-bc-mc"></a>

## 离线 Stage 2：Actor-Critic {#offline-stage2-actor-critic}

这份配方从审核过的示范区间学习，不采集新的环境转移。它区分**如何训练 Actor** 和 **Critic 要预测什么**：

- `runtime.objectives.behavior_cloning`：Actor 用行为克隆（BC）拟合**记录的示范动作**，在有效动作位置计算均方误差（MSE），再乘以当前 BC 权重。参考动作是输入，不是这里的标签。
- `runtime.objectives.monte_carlo_return`：从动作块起点到区间终止步，用 `gamma` 折扣累加奖励，得到固定的蒙特卡洛（MC）回报。预设的两个 Q 头分别用 MSE 回归这个**标签**；该目标的 `weight` 缩放回归损失，不改变标签。MC 不是损失函数。

当前离线配方实现这两项目标。拟合时传 `--model pi05-rlt-actor-critic`。离线 Runtime 选择完整 Stage 2 Model 的 `model.rlt_head` 子图，组件工厂按声明构建 Actor 和 Q 头。`--init` 在准备与拟合时都提供冻结的 Stage 1 特征策略，头的初始权重由组件工厂创建。[优化与 eager 的 Model 配对](../configuration/yaml-models.md#rlt-head)

准备输入是已训练的 Stage 1 checkpoint、匹配的 joint-position Data YAML 和 JSON 区间标注。区间审核使用 joint-position reader；要核对参考 horizon、机器人类型、动作表示、状态与动作宽度、参考系、显式轴名顺序及单位。同一离线 Runtime 可以读取合同匹配的 ARX X5 示范、带标定的 Cobot `master` 示范或单臂仿真关节位置记录，不需要三套执行后端。LIBERO、ManiSkill 的原生控制指令不能仅凭 `step_delta` 或已有在线后端就当作这种示范。

物理动作坐标来自训练时保存的 `joint_position` 元数据或匹配 Data 顶层的 `joint_action_coordinates`。仓库的 ARX X5 示例保留已有数值：12 个相对关节轴用 ±0.3 rad，两只夹爪各用 `[-2.8, 0.1]` rad 的绝对目标编码。这不是运动限位。受支持的 `robot` 参考系可用可信的 checkpoint 动作统计推导坐标；统计缺失或退化时须显式声明。`master` 参考系还须显式提供源到机器人坐标的标定。旧 Stage 1 缺少新字段时，用带该字段的匹配 Data **重新 prepare**，不要修改 checkpoint 或把标定填进 Runtime。[坐标字段与对应参考系](../data/configuration.md#joint-action-coordinates)

`source_index` 是 Data 中从零开始的数据集序号。每个区间包含首尾两帧，`outcome` 取 `success` 或 `failure`。从区间第一帧起按 `runtime.chunk_size` 采样，短尾使用有效动作掩码。引用在线配方的旧作业从 `rollout.chunk_size` 读取此长度。缺帧、重复区间或缺少终止窗口会导致准备或训练失败。

```json
{"episodes":[{"source_index":0,"episode_index":7,"start_frame":120,"end_frame":194,"outcome":"success"}]}
```

通用配方 `scripts/configs/runtime/rlt__offline_actor_critic.yaml` 的预设名是 `rlt-offline-actor-critic`。下面是该文件的节选。`runtime.device` 是提取冻结特征的设备；`chunk_size`、`feature_compute_precision`、`feature_parameter_precision` 也直属 `runtime`。可选的 `runtime.num_inference_steps` 指定冻结策略生成参考动作的推理步数。

```yaml
runtime:
  recipe: offline_actor_critic
  device: cuda
  chunk_size: 25
  feature_compute_precision: bf16
  feature_parameter_precision: bf16
  objectives:
    behavior_cloning:
      weight: 30.6
      reference_dropout_prob: 0.5
      weight_schedule:
        enable: true
        update_unit: critic_updates
        warmup_updates: 3000
        ramp_updates: 8000
        online_bc_weight: 12.25
    monte_carlo_return:
      weight: 1.0
      gamma: 0.99
training:
  learning_rate: 0.0001
  per_device_train_batch_size: 256
  critic_actor_ratio: 2
```

`weight_schedule` 按 Critic 更新数调节 BC 权重，不改变 Critic 标签。同级 `training` 在本例中安排每两次 Critic 更新拟合一次 Actor。

拟合先核对完整 Model 中**冻结的部分**与 `--init`：理解器、生成核心、表征配置和算子必须与特征策略兼容，不能只比输入宽度。再核对缓存的特征身份、`z_rl`、状态与动作维度、参考 horizon、动作块长度和物理坐标。隐藏层、输出激活、Q 头数和投影只取自 `model.rlt_head`；仅修改该头的结构而不改冻结特征与输入合同时，可以复用同一份缓存。

使用 ARX 示范时，将 `ENACTIVE_ARX_DATASET` 指向录好的轨迹。`STAGE1` 是上面 Stage 1 训练后的特征 checkpoint，`ANNOTATIONS` 是审核过的区间 JSON；`CACHE` 和 `RUN` 是不同的输出目录。两个预设均可换成各自的 YAML 路径。准备不传 `--model`：提取器由 checkpoint 决定，不构建头。拟合必须传完整 Model，不再读原数据集。

```bash
DATA=scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml
CACHE=outputs/rlt/offline-actor-critic/features
RUN=outputs/rlt/offline-actor-critic/fit
enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic
enactive train prepare --runtime rlt-offline-actor-critic --init "$STAGE1" --data "$DATA" --annotations "$ANNOTATIONS" --output "$CACHE"
enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic --init "$STAGE1" --features "$CACHE" --output "$RUN"
```

只想检查配方时，可用 `enactive config validate --runtime rlt-offline-actor-critic`；它不验证缓存，也不能替代拟合时的 `--model`。

**重载组件。** 拟合保存 `model/model.safetensors` 和 `model/component_manifest.json`。`enactive_rlt_actor_critic_component` 清单版本 2 的 `model` 保存完整 Model 声明，`trainable_component: rlt_head` 标明本次训练的子图，`input_contract` 保存已绑定的输入维度与物理坐标。`load_actor_critic_component` 通过同一组件工厂重建并加载头，检查清单与权重摘要、张量形状与 dtype、动作编码与标准差。版本 1 的组件清单仅按其旧版本显式兼容读取，不改写为版本 2。这些版本号属于清单，不是 `rlt_head.component_version`。

组件目录 `$RUN/model` 含 Actor 和完整 Critic 的权重，包括 Model 声明的 Q 输入投影。提供策略服务另需导出含冻结 VLA 的完整策略。CPU 小样本拟合与重载可核对同一输入的 Actor 和 Q 输出，任务成功率需用任务评测衡量。

### 从离线拟合开始 ARX mock 在线训练 {#episode-component-initialization}

沿用上例的 `STAGE1` 和 `RUN`。复制仓库的 ARX mock episode 作业，然后编辑副本。`realpath` 打印的组件目录就是下一步要填的值。

```bash
export ENACTIVE_RLT_FEATURE_CHECKPOINT="$(realpath "$STAGE1")"
JOB="$RUN/arx-mock-online.yaml"
cp scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml "$JOB"
realpath "$RUN/model"
```

在副本已有的 `model` 和 `training` 段内设置下列字段，用实际绝对路径替换示例路径。保留 `model.model_path`、`env.arx.mode: mock`、动作标度和其余作业字段，给这次在线训练分配新的输出目录。

```yaml
model:
  config: pi05-rlt-actor-critic
training:
  component_init_dir: /absolute/path/to/offline-fit/model
  output_dir: outputs/rl/arx_mock_from_offline_fit
```

```bash
enactive train validate "$JOB"
enactive train plan "$JOB"
enactive train --config "$JOB"
```

| episode 作业字段 | 加载内容与使用条件 |
| --- | --- |
| `training.component_init_dir` | 开始新 run 时读取 v2 离线组件。核对冻结特征身份、完整 Stage 2 Model、绑定的输入与动作坐标，以及清单和权重摘要后，加载 Actor 和完整 Critic。在线优化器、回放和计数器从头开始。 |
| `training.actor_init_dir` | 另一种新 run 入口，只加载通过留出 episode 验证的 Actor。它与 `component_init_dir` 互斥。以初始 Actor 为 BC 目标、候选保护、更新约束、BC 重演或基于 Actor 统计量的 Critic 标定，均须满足各自的 Actor 准入条件。[Actor 留出验证](#offline-actor-initialization) |
| `training.resume_dir` | 精确续训从在线快照恢复 worker、优化器、回放和计数器，并沿用原 run 记录的初始化来源。[快照与恢复](#recovery-and-export) |

这里的 mock 检查 episode 的采集与训练流程。ARX 真机新 run 仍须使用通过留出验证的 Actor，或显式配置 `training.vla_warmup`。从离线 Actor-Critic 组件开始的真机 run 适用预热门槛。ManiSkill `native_batched` 使用单独的原生批量训练协议。[ARX 执行与预热](#stage-2-arx-operator-episodes) · [ManiSkill 原生配方](#stage-2-matched-maniskill)

### 兼容旧作业

旧 `runtime.bc_mc` 必须是 `runtime` 下的**唯一键**，与旧独立作业一样走原有入口。过渡格式 `runtime.actor` / `runtime.critic` 会被拒绝，不会自动转换。迁移源配置时，将隐藏层、标准差、输出激活与 Critic 投影写入完整 Model 的 `model.rlt_head`，将 BC 权重、参考动作 dropout、权重调度和回报折扣放入 `runtime.objectives`；同级的 `training` 保持原样。不混写格式，不改写已有版本化产物。

下面是另一种兼容格式：已有作业通过 `rl_config` 引用在线配方；它**不是**新 Runtime 的必需输入。旧作业允许把标注写入 YAML。`prepare` 的每个参数只声明一次。命令行的 `--data`、`--annotations`、`--output`、`--device`、`--seed` 补齐旧作业缺省的输入，`--output` 对应 `features`。旧作业内的 `rl_config`、数据与产物路径相对于该作业文件，命令行补入的数据、标注和输出路径相对于调用目录。`features` 和 `output_dir` 使用独立目录。

```yaml
rl_config: ../arx_paper_warmup_rlt_ac_1arx_1slot.yaml
features: /path/to/features
output_dir: /path/to/experiment
prepare:
  data: /path/to/data.yaml
  annotations: /path/to/intervals.json
  device: cuda
training:
  max_steps: 20000
  per_device_train_batch_size: 256
  logging_steps: 100
  seed: 1234
  use_cpu: false
```

下表只适用于旧作业引用的在线配方，新 Runtime 不从 `algorithm` 或 `rollout` 读取这些设置。

| 字段归属 | 实际用途 |
| --- | --- |
| episode 作业的 `model.config`、`rollout` 和后端动作转换 | 准备阶段将完整 Model 的 `rlt_head.actor` 与冻结特征和 `env.<backend>.action_encoding` 绑定。训练核对 checkpoint、参考 horizon、推理步数和 Actor 合同。 |
| 完整 Model 的 `model.rlt_head.critic.input_projection` | 通过 episode 作业准备旧版示范缓存时，`features.json` 的 `source.critic_input_projection` 记录已绑定的投影设置，供旧版拟合核对。 |
| RLT 的 `algorithm.gamma`、`bc_weight`、`reference_dropout_prob` | 分别进入示范 MC 回报、Actor 的带掩码 BC 损失和训练时的参考输入 dropout。`actor_weight_schedule` 中的 BC 系数按所选 RLT 调度的规则和已完成的 Critic 更新数求值。`training.schedule: rlinf` 沿用其默认权重及预热后的首步爬坡语义。离线 Critic 的目标始终是示范回报。 |
| RLT 的 `algorithm.actor_lr`、`critic_lr`、`clip_grad` 和 `training.critic_actor_ratio` | 各 Adam 参数组使用相应学习率，省略的组学习率继承 `algorithm.lr`。共享 Trainer 对本步有梯度的参数做裁剪。Critic 每步更新，Actor 从第 0 步开始按比例更新。`critic_lr_schedule` 仅调度 Critic，支持恒定和共享的 `warmup_cosine`。 |
| 离线作业的 `training` | 共享 Trainer 使用这里的步数、每设备 batch、日志间隔、训练种子和 CPU 选择。准备种子只控制特征提取。论文配方的离线 Actor 每两个 Critic 更新步拟合一次。 |

在准备命令后加 `--dry-run` 可检查配置与输入。在拟合命令后加 `--dry-run --json` 可核对已有缓存并查看组件和训练参数。旧分组命令仍兼容通过 ARX 在线配方、Data、区间标注和输出路径准备缓存。旧版独立训练 YAML 可继续从缓存运行，保留 `objective`、`training.actor_lr`、`training.critic_lr`、`training.critic_actor_ratio` 及相对调用目录的路径。只有缓存缺少投影记录时，旧配方的顶层 `critic_input_projection` 才能补入该值。

`model/component_manifest.json` 记录权重摘要、特征及编码合同、训练区间所属 episode 与更新数。
`result.json` 中的 loss 是对训练示范的拟合误差。部署仍需按现有流程做独立验收。

## Stage 2：匹配 ManiSkill {#stage-2-matched-maniskill}

上游工作流在 `PegInsertionSideWideClearance-v1` 上配对运行原生实现与 Enactive 实现。Enactive 在核验原生 Stage 2 解析配置的回执、任务、固定源修订版本与哈希后继承该配置，随后提供特征 checkpoint 与显式计算合同，添加 `algorithm.name: rlt_ac` 与 `env.backend: maniskill`，并更改输出路径。`enactive train --config JOB` 使用已注册的 `native_batched` 执行所有者。环境并行度、关键阶段门控（critical-phase gates）、无专家路由（no-expert routing）、密集块回放（dense chunk replay）、优化器与调度均保持原生实现。提交作业前运行 `enactive train validate JOB` 或 `enactive train plan JOB`，检查 Actor 的参考块数量与动作块数量是否相等，以及可选的 `runner.ckpt_path` 是否指向存在的 Actor 权重文件。

在带插桩的 Enactive 运行中使用 `mode: golden-verify`。它会将 Stage 1 与已保存的 RLinf 参考进行对比，检查 300 轮 Stage 2 运行是否加载了该 Stage 1 运行导出的策略，并将其调度、损失、更新、checkpoint 与评估结果与已保存的 Stage 2 参考逐项比对。CPU 验证器会报告首个出现差异的事件或调度行。输入规范及比对正在运行尝试的命令见 [RLinf RLT golden 文档](../development/ci.md#rlt-golden)。

使用 `mode: stage2-verify` 审计生成 golden 的原始归档文件。该模式会读取两次已保存的运行尝试，详见 [Stage 2 证据规范](../development/ci.md#rlt-stage2-evidence)。

仿真器运行时通过功能性依赖组安装到仓库 `.venv` 中。请将资产保存在该环境旁，并将路径显式传递给 runner：

```bash
uv sync --group train --group maniskill
export MS_ASSET_DIR="$PWD/.venv/.maniskill"
export PHYSX_DIR="$PWD/.venv/.sapien/physx/105.1-physx-5.3.1.patch0"
bash third_party/RLinf/requirements/embodied/download_assets.sh \
  --dir "$PWD/.venv" --assets maniskill
```

`maniskill` 依赖组会在同一 `.venv` 中安装 TensorFlow 2.20、与之匹配的 `tf-keras` 兼容 API 以及 Keras 3。`tensorflow-graphics` 会引入 TensorFlow，而 Transformers 4.x 使用 `tf_keras`；降级主 Keras 包会与 TensorFlow 的依赖要求冲突，锁文件已固定这些版本，无需设置 `USE_TF=0` 或 `TF_USE_LEGACY_KERAS` 覆盖。安装完成后，可通过 `.venv/bin/python -c "import tensorflow, keras, tf_keras; from transformers import Trainer"` 检查两套 API，或运行 `.venv/bin/python -m pytest -q tools/ci/test_tensorflow_transformers_compatibility.py`。

匹配工作流要求在其 Enactive 规范中设置 `compute_precision: checkpoint` 与 `parameter_precision: auto`，并会在生成的 RL 配置中写入 `model.compute_contract: checkpoint_selective_no_autocast`。特征加载器会依据 checkpoint 的 FP32/BF16 存储元数据逐一恢复并校验每个参数。特征提取会禁用环境 autocast，从而由模型自身显式转换决定计算类型。运行时合同会记录这些选择。冲突的全局 dtype 请求将直接报错；未声明此显式合同的常规 native-batched 配置保留原有的 FP32/BF16 加载与 autocast 行为。该适配器合同本身并不确立匹配的特征、GPU 算术或闭环任务性能。

如需显式的原生计算对照，可在同一 RL `model` 配置块中将 `float32_matmul_precision: high` 与 `mha_fastpath_enabled: true` 同 `checkpoint_selective_no_autocast` 一起配置。Enactive 特征构造函数会在加载完成后应用这些可选的 PyTorch 进程级设置，同时它们也会作用于该 rollout 进程中的小型 actor。两项设置均会记录在特征合同、合同摘要及保存的 actor 评估元数据中；省略则保持进程默认状态不变。这些设置要求启用选择性合同；精度接受 `highest`、`high` 或 `medium`，MHA 标志必须为布尔值。它们不改变 checkpoint 存储 dtype，也不会启用 autocast。原生 Pi0 构造函数选择 `high`；在选择候选值前请先核对原生进程的实际 MHA 设置，参考进程必须保持未修改。此前在两个进程中显式强制设为 `high` 并禁用 MHA fastpath 的固定特征探针，并不能确立自然在线进程设置下的等价性。

请复用模型预设，而非在启动命令中重复指定模型算子：

```yaml
model:
  model_path: /path/to/existing/policy
  config: pi05-rlinf
  compute_precision: checkpoint
  parameter_precision: auto
  compute_contract: checkpoint_selective_no_autocast
  float32_matmul_precision: high
  mha_fastpath_enabled: true
```

`config` 接受现有的模型预设/路径或内联 Model YAML 映射。它通过与训练相同的模型家族加载钩子，将模型拥有的实现选择与 checkpoint 组合；checkpoint 的结构、RLT 维度、归一化参数与权重仍具权威性。不受支持的结构变更会在加载权重前报错。解析后的配置参与特征标识与合同摘要，因此评估阶段无法静默选择不同实现。匹配工作流规范会将 `enactive.model_config` 与显式进程计算设置转发至该配置块。常规在线策略服务继续使用 checkpoint 本地模型配置。加载数值差异与算子选择相互独立：选择该预设不会将 FP32 checkpoint 数值经 BF16 舍入。

当对照需要声明特定的初始值精度时，请单独配置全新冻结特征的初始化器：

```yaml
model:
  initialization:
    version: 1
    parameter_value_precision_overrides:
      understander.model.vision_tower.vision_model.embeddings.patch_embedding.weight: bf16
```

请使用所选 checkpoint 中实际的规范参数或模块路径。该配置会在全新加载并冻结之后、特征提取之前，将每个选定参数一次性转换至声明的值精度再转回其原有存储 dtype，同时保留参数/存储标识、buffer 与 RNG，未选中的数值保持不变。它仅修改候选模型内存中的初始数值，绝不改写 checkpoint 文件或导入参考权重。未知路径、非浮点张量、仅含 buffer 或冲突的别名选择都会在应用配方前报错。重复应用、可训练模型以及训练恢复均会被拒绝。规范化后的版本化配方会纳入特征合同与评估标识；`initialization_receipt` 记录实际应用情况。省略该配置则保留原始加载数值。该轴不用于选择注意力实现或存储精度。

2026-11-11 的冻结特征对照（H800 作业 14586）使用原生 Oct31 step-2000 checkpoint 与 16 条固定真实观测完整演练了这条配置路径。在显式设置 `high`、视觉 `packed_qkv / torch_mha` 以及 114 个规范值精度选择下，全部 874 个共享加载参数条目（含一个 tied alias）、归一化状态、`z_rl` 与参考动作块均逐比特一致（bit exact）。两个分支在加载后均一次性设置了相同的 Torch 种子；Python/NumPy 状态未配对。该实验验证的是固定特征提取边界，而非自然 worker 初始化、world4 在线采样或 Stage 2 学习。

数值验收必须演练真实的入口点与解析后的运行时配置。组件级测试仅能证明其所记录的条件，不能外推至不同的注意力分支、batch 形状、dtype、设备拓扑或 checkpoint 加载路径。在选择 Enactive 显式配置前，应先记录原生实现实际执行的分支与进程设置。在 2026-11-04 的诊断中，作业 11292 与 11296 在形状为 `[16, 256, 1152]`、16 头的相同 BF16 输入上隔离并匹配了融合视觉注意力分支；但该组件结果若与更早或更晚的实际整模型输出存在任何差异，即被证伪为整模型结论，不能视作在线训练验收。

进行实现对照时，应同时监控两个分支，并逐个比对每个已完成的公共边界。一方较慢意味着等待其到达该边界，而非不匹配。从实际输入、初始参数、RNG 与计算设置开始检查；随后依次核对特征/动作输出、transition 内容与顺序、回放计数、采样索引、critic/actor/target 更新、权重同步与策略接管。回放计数相等本身不能证明回放内容一致。当受控诊断从原生分支恢复 Enactive 的初始 RNG 时，须记录该干预并在之后让双方状态独立演化；绝不能通过反复向候选分支注入参考输出、参数或 RNG 来掩盖分歧。

匹配 Stage 2 配方中的 `actor.seed` 仅初始化回放缓冲区与私有采样生成器，不会在策略与目标网络构造函数之前为默认参数初始化器设置种子。共用的 Stage 1 特征 checkpoint 也不会提供相同的小型策略初始权重。在解读在线动作差异前，应先比对实际的 learner 构造函数状态。若实验需要将 Enactive 的初始 RNG 与未修改的参考分支对齐，应在首个策略构造函数之前一次性施加该控制，并将其与被动观测分开记录；随后目标网络必须消费自然推进后的状态。在模型构建之后恢复 rollout RNG 无法确立一致的 learner 初始化。

请将环境初始化视为独立的 RNG 边界。在匹配的 ManiSkill 配方中，首次显式带种子的 reset 在 `fork_rng` 内执行物体摆放；后续 `seed=None` 的 reset 则使用环境进程的默认 Torch RNG。因此，即使使用私有 episode RNG 的机器人关节状态仍保持一致，peg 与 box 的位姿也可能不同。跨 reset 需比对实际的相机输入与物体位姿。显式对照可在首次训练 reset 前一次性恢复候选分支的环境默认 RNG，但必须保留原始 reset 参数并让后续 reset 自然推进。

在放行任一作业之前，应先安装并验证持久化比对器。保留首个不匹配点及其输入、配置与原始张量，在该诊断边界同时停止两个分支，并在仅修改 Enactive 修复后重跑最小失败用例。注意区分应用逻辑不匹配与观测器、设备或启动故障。记录实际分配的 GPU UUID：逻辑 CUDA 索引在跨分配时并不能标识同一物理设备。已知的特定设备相机故障在再次运行仿真器前需要显式准入检查。

Stage 1 验收分别覆盖前向输入/损失、原始与裁剪后梯度、优化器矩（moments）、更新后参数以及真实的保存/加载边界。更新后权重一致不能作为梯度或 Adam 矩不一致的借口。历史通过与失败记录须保留其精确范围；未复现历史失败的新运行通过，并不意味着该历史失败已解决。仅当实际的短前缀对照通过后，才应扩展至长程对照；学习效果提升与性能仍需各自独立的匹配实验验证。

下文的可选 journal 路径实验不纳入此匹配对照，其校验器会固定以下设置：

| 配置项 | 匹配 ManiSkill 固定值 | 可选 Cobot/LIBERO 实验 |
| --- | --- | --- |
| `algorithm.bc_prediction_source` | `sampled` | `mean` |
| `algorithm.bc_target_source` | `reference` | `initial_actor` |
| `algorithm.bc_rehearsal_fraction` | `0` | 训练缓存重演 |
| `algorithm.critic_input_normalization` | `none` | `actor_stats_v1` |

如需执行独立的原生 Stage 2 对照，请使用 `python -m tools.ci.rlt_upstream_control stage2 --actor-objective q_supervised` 或 `--actor-objective supervised_only`，并保持相同的 Stage 1 checkpoint、归一化参数、运行时与训练预算。默认值 `q_supervised` 保留原始配方；`supervised_only` 会将 `algorithm.q_weight` 以及调度中的 `warmup_q_weight` 和 `online_q_weight` 全部清零，同时保留监督权重调度、critic 训练、回放预热、actor 接管门控、采样噪声及所有优化器设置。回执会记录生效权重。启用调度时，仅将 `algorithm.q_weight` 清零是不够的。两者均为 actor 目标对照分支，均不会另起 VLA SFT 训练。

请先使用 `--dry-run` 并配合独立输出目录运行各命令，检查原生解析后的配置，再使用 `--run` 正式执行。监督权重在前 20,000 次 learner 更新内保持为 7，随后在 50,000 次更新内线性过渡至 2.5。原生回放要求至少记录 10,000 个动作块；actor 仅在完成 30,000 次更新且任务关键阶段门控为真时才可接管。5,000 轮外层预算并非梯度更新次数，务必比对实际更新次数与调度指标。一旦两个 actor 产生差异，各自采集的回放数据也会随之分化：该在线对照同时衡量目标函数及其采样反馈效应。若要隔离移除 Q 项的影响，必须进行固定回放、固定噪声的梯度检查；dry-run 无法确立这一点。

启动该后端前会拒绝上述设置中的非默认值。这些选项仍保留用于独立诊断运行，并非已确立的任务退化修复方案，也不是原生 RLinf 配方所需配置。BC 指监督行为模仿目标；SFT 指可用于优化该目标的监督训练流程。

该路径要求具备原生动作/状态合同的可加载 Enactive Stage 1 特征 checkpoint。配置一致并不能证明权重、GPU 更新或任务学习一致。上游 CI 工作流通过 `pi05_maniskill_eval` 提供配对的 P0（基础模型）与 P1（Stage 1 VLA）评估，使用相同的原生环境、runner、运行时与显式动作噪声。Enactive 按保存的混合存储 dtype 加载导出的 `policy/` checkpoint。配对噪声要求 rollout 拓扑完全一致。捕获的观测、输入、动作、reset ID、指标与视频用于比对；GPU 闭环验收仍然必需。独立的 Enactive P2 actor 评估使用已注册的批量策略/特征适配器与原生评估 runner。评估工具的 `--dry-run` 在不启动 Ray 的情况下检查经验证的原生解析配置与本地输入合同；单条 `--observation` 回放也可脱离调度器运行；闭环执行则保留 RLinf 的集群校验。因此 dry-run 成功并不证明集群可用。如需受控推理对照，`pi05_maniskill_eval --mha-fastpath disabled` 会在两个分支中选择相同的显式 PyTorch MHA 执行合同。默认值 `preserve` 保持现有运行时标志不变；`enabled` 在满足条件时显式请求 fast path。解析配置与运行时回执会记录该选择，执行期间会拒绝后续标志漂移。该进程级 CI 选项不改变 checkpoint 存储、模型默认值或训练精度。显式设置下的评估结果必须配备自身的原生基线，不得与早期默认运行时评估混同报告。

`enactive train plan-evaluate JOB` 与 `enactive train evaluate JOB` 接受同一份 native-batched 配置。`runner.ckpt_path` 指向已保存的 `actor/model_state_dict/full_weights.pt`，配套的 `actor/enactive-schedule-rank-0.pt` 提供与权重绑定的评估元数据。评估在启动前校验策略权重、特征内容与精度、Actor 合同、调度与任务路由，并从 sidecar 读取实际更新次数。缺少这些字段的旧版 sidecar 会被拒绝。资源分配、评估种子与输出路径可以独立调整。

独立评估仅通过 RLinf 的 `EmbodiedEvalRunner` 启动环境与 rollout worker，策略处于 eval 模式且禁用梯度。它会将记录的 learner 更新次数还原到原生 rollout 版本中。原生关键阶段门控与预热门控依然生效：低于接管阈值的 checkpoint 会评估其参考策略行为，而不会静默伪装成在线 actor。`evaluation-checkpoint-rank-*.json` 记录准入的更新次数，`evaluation-route-rank-*.jsonl` 统计请求的 actor/参考动作块行数（而非物理上执行完成的动作块数）。评估不启动回放、优化器或训练 worker。该能力仅提供评估支持，不构成物理环境精确恢复，也不作为任务学习提升的证据。原生 P2 评估仍可通过其独立的固定运行时执行。

原生 checkpoint 与调度 sidecar 保存运行证据；物理环境精确恢复不受支持。原生保存间隔予以保留，不自动删除 checkpoint。下文的 journal actor 初始化、候选守卫、保留策略、恢复与可移植导出控制适用于 Cobot/LIBERO 路径，不适用于此批量集成。完整的 GPU、checkpoint 与闭环验收仍为独立的待完成检查；输入要求与证据边界见[工作流协议](../development/ci.md#rlt-upstream-workflow)。

## Stage 2：原生 LIBERO Episode {#stage-2-native-libero-episodes}

这是历史 LIBERO 诊断路径，仍可独立使用，但不由匹配 ManiSkill 上游工作流路由。

### RLinf 调度适配 {#rlinf-schedule-adaptation}

`training.schedule: rlinf` 用于启用固定版本 RLinf 的同步 RLT 调度器；常规默认值仍为现有的按 episode 更新合同。该开关仅对齐更新调度，不对齐 ManiSkill 任务特定的关键阶段谓词、并行环境拓扑或动作维度。

```yaml
algorithm:
  update_epoch: 5
  gamma: 0.99
  actor_lr: 0.0001
  critic_lr: 0.0001
  reference_dropout_prob: 0.5
  rlt_schedule:
    warmup_min_size: 10000
    warmup_post_collect_updates: 30000
    max_updates_per_train_step: 400
    train_every_transitions: 5
    train_every_episodes: 0
  actor_weight_schedule:
    enable: true
    warmup_updates: 20000
    ramp_updates: 50000
    warmup_bc_weight: 7.0
    warmup_q_weight: 0.05
    online_bc_weight: 2.5
    online_q_weight: 0.45
training:
  schedule: rlinf
  replay_transitions: 50000
  checkpoint_keep_last: 2
```

此处的 transition 指一个经确认且可入回放的请求动作块（requested action chunk），而非单个原语动作或完整 episode。原生调度器先等待采集满 10,000 个此类动作块，随后分配初始 30,000 次 learner 更新（每次调用最多 400 次更新），之后每新增记录 5 个动作块即追加 5 次更新。actor 在这批初始更新期间也会同步学习，每 4 次 critic 更新对应 1 次 actor 更新；在 learner 达到 30,000 次更新之前，数据采集仍继续执行参考 VLA。BC 表示监督行为模仿目标，Q 表示 critic 估计的动作价值；两者共同构成 Stage 2 actor 目标，其权重由实际 learner 更新计数器解析得到。

调度状态、累计计数器与就绪锚点均随三 worker 快照一并保存。该模式会拒绝旧版 `updates_per_episode` 以及旧版在线 warmup/ramp 字段，而不是将两套调度混用。`training.schedule: rlinf` 启用 transition 调度；episode 模式使用 `training.updates_per_episode`，并按每 4 次 critic 更新推导出 1 次 actor 更新。生成的 worker 配置携带生效更新节奏与恢复摘要。Episode RLT YAML 会拒绝未知键及生成的 worker 字段。`checkpoint_keep_last` 为可选配置：每次完整原子保存后，保留 round 0 与最近 N 个完整常规快照，以及候选快照与未完成快照，同时保留 journal、测量日志与视频，并写入删除回执；设为 0 则保留全部快照。

如需有界的重复仿真器训练，请设置 `env.mujoco.repeat_episodes: true` 与正整数 `training.max_episodes`。`env.mujoco.num_episodes` 选择初始状态目录；重复执行不会将其扩展为留出状态。每条 journal 同时保留物理 episode ID 与其绝对采集序号，因此在目录循环回绕期间恢复不会跳过或重复任何更新。联合训练的 LIBERO 诊断实验循环使用训练初始状态 0–39 并在状态 40–49 上评估；它直接使用联合 Stage 1 checkpoint 并全新初始化小型 actor，不执行历史离线 actor 拟合。

### 原生配置 {#native-configuration}

已注册的 `mujoco` RL 后端组合了现有仿真器客户端与隔离环境配置。LIBERO 提供自动重置、经确认的原生动作回执以及任务真实成功谓词。历史 canary 从训练回执读取 Stage 1 Model；其默认头显式声明 `tanh`、`action_std: 0.002` 和无投影的 Critic。学习配方只用训练集的有效参考动作标定物理 `scale`，再把换算后的逐轴标准差写入该作业的 `rlt_head.actor.action_std`，不改 Stage 1 文件。针对参考 horizon 至少为 5 的特征 checkpoint，一份精简配置如下：

```yaml
model:
  model_path: /path/to/trained-libero-feature-checkpoint
  config: /path/to/libero-stage1/model.yaml
  compute_precision: bf16
  parameter_precision: bf16
algorithm:
  name: rlt_ac
rollout:
  mode: train
  chunk_size: 5
  num_inference_steps: 10
cluster:
  component_placement: "0"
env:
  backend: mujoco
  mujoco:
    action_encoding:
      version: direct_affine_v1
      scale: [1, 1, 1, 1, 1, 1, 1]
      center: [0, 0, 0, 0, 0, 0, 0]
      source_to_robot_scale: [1, 1, 1, 1, 1, 1, 1]
      source_to_robot_offset: [0, 0, 0, 0, 0, 0, 0]
    env_profile: libero
    env_config: libero_spatial
    env_variant: standard
    env_root: /path/to/pinned/LIBERO
    env_python: .venv/bin/python
    proprio_dim: 8
    num_episodes: 2
    trials_per_task: 2
    max_episode_steps: 220
    seed: 20261020
training:
  output_dir: outputs/rl/libero
  seed: 20261020
  max_episodes: 2
  batch_size: 2
  replay_episodes: 2
  updates_per_episode: 4
  save_video: true
```

依次运行 `enactive train validate JOB`、`enactive train plan JOB` 与 `enactive train --config JOB`，其中 `JOB` 为上述作业的 YAML 路径。原生环境配置必须声明 `native_action_receipts`，环境 worker 在启动前校验该能力。`observe` 仅提取特征，`vla` 采集冻结参考策略的轨迹，`train` 执行小型 Actor 并启用 RLinf 更新。指令来自每个原生 episode 的任务规范。

LIBERO 观测包含 EEF 位置、旋转向量以及两指位置（共 8 个值）。动作为 7 个原生控制器输入：6 个 EEF 增量控制与 1 个夹爪控制。`direct_affine_v1` 对这些指令直接做归一化而不减去本体感知；其 `scale` 与 `center` 均以原生控制输入为单位。actor 的状态宽度与动作宽度相互独立。原生控制器的缩放与裁剪仍属于环境动力学。共享操作传输层沿用格式名 `joint` 与执行语义 `joint_action_v1`，这些现有通信线名称不会把 LIBERO 的 EEF 控制指令变成关节角目标。动作回执显式声明 `native_action_input`，而该后端在 journal 的 `robot_targets` 字段中存储的就是这些提交的原生控制输入。

worker 仅记录完成 `env.step()` 的调用。采集器会对照结果观测校验其 episode ID、前缀长度、前后步数计数器与最终结果。成功在最后一个已确认步给予奖励 1；完成的失败 episode 给予 0。回执错误会丢弃该 episode。最终终止步不执行 bootstrap，包括耗尽配置步数预算的失败 episode。系统绝不生成人为的成功标签或奖励来让冒烟测试通过。

快照会持久化 episode 目录与下一个 episode 游标。每个选定的初始状态都会使用配置的种子启动全新的原生 SDK 进程，因此连续采集与新进程恢复使用完全相同的重置状态与 RNG。采集在达到配置的目录大小或 `training.max_episodes`（以先到者为准）时停止。[GPU CI](../development/ci.md) 会验证实际更新、恢复与导出策略执行；从随机 actor 开始的短程运行不能证明其已学会解决 LIBERO。

学习门控在相同的留出初始状态、种子与动作合同下比对原生结果。RLT 必须保留 SFT 教师原本成功的 episode 并至少额外完成 1 个 episode，同时还必须优于初始 actor 与匹配的纯 BC 对照组。实际的 critic minibatch 必须消费正奖励与零原生奖励，且在 Q 驱动的 actor 更新之前必须已有正奖励消费。当教师来自特征 checkpoint 时，其 SFT 动作策略必须被精确保留，否则不再是原始 SFT 基线。若教师已经解决了所选全部 episode，则该选集上无法确立严格提升。

开环演示 MAE/RMSE、参考范围及所有训练损失均仅作为诊断指标。更接近演示模仿对于此 RL 结论既非充分条件也非必要条件：成功的策略可以采用不同于已记录演示的动作。这一有限配对门控仅确立所选 episode 上的证据，不代表全套基准成功率或普适提升结论。

## Stage 2：Cobot 操作员 Episode {#stage-2-cobot-operator-episodes}

先运行 `python scripts/fetch_deps.py rlinf` 获取固定版本的 RLinf 源码，再运行 `enactive train setup` 与 `enactive train doctor`。以 `scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml` 作为起始配方。将 `ENACTIVE_RLT_FEATURE_CHECKPOINT` 设为已训练的 Stage 1 checkpoint，将 `ENACTIVE_COBOT_CALIBRATION` 设为现场 master-to-puppet 标定报告。该 checkpoint 必须声明 `master` 参考系的绝对关节目标，并匹配作业引用的完整 Model。默认引用 `enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml`，其头保留 `tanh`、标准差 `0.002` 与无投影的双 Q。Cobot 后端读取 `env.agx_cobot.action_encoding` 中的关节增量缩放与夹爪范围，结合 `env.agx_cobot.calibration` 推导 `chunk_anchor_v1` 编码；checkpoint 中显式声明的坐标须与之匹配。解析后的编码版本与数值投影随 learner 合同保存。

网关在机器人主机上通过常规 Cobot worker 运行：

```bash
uv run python -m scripts.entrypoints.realworld.agx_cobot_rlt_gateway \
  --config scripts/configs/robots/agx_cobot__cobot_magic_2.yaml \
  --calibration "$ENACTIVE_COBOT_CALIBRATION" --port 18091
uv run --group rl python -m cli train validate \
  scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml
uv run --group rl python -m cli train plan \
  scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml
uv run --group rl python -m cli train --config \
  scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml
```

该配方默认以 `rollout.mode: observe` 与 `motion_enabled: false` 启动。`vla` 采集参考策略 episode 而不触发 learner 更新；`train` 启用 episode 更新以及操作员的 actor 切换控制。物理运动要求同时匹配网关 `--enable-motion` 与 YAML 中的 `motion_enabled: true`，并完成仪表盘的启动与硬件确认流程。仪表盘绑定在配置的 `dashboard_port` 本地回环地址上，远程访问请使用现有的 SSH 端口转发工作流。操作员通过成功、失败或丢弃结束每个 episode；停止操作会撤销运动许可，不会伪造结果。

运行由 1 个 actor、1 个 rollout worker 与 1 个环境 worker 在独立进程中组成。`cluster.component_placement` 选择它们的设备部署位置；该配方拒绝多 rank 或多节点配置。actor 使用 FP32。冻结特征推理独立使用共享的 `model.compute_precision` 与 `model.parameter_precision` 字段：BF16 计算支持 FP32 或 BF16 参数存储；FP32 计算要求 FP32 存储。在线 rollout 与离线特征准备使用相同的推理精度上下文，不重新转换存储权重，且 actor 执行保持 FP32。不受支持的精度以及已移除的 `model.precision` 字段会在启动前报错。这两个精度轴均纳入恢复标识；沿用旧精度合同的快照不会被重新解释。critic 与 actor 梯度裁剪各自仅包含当前活跃优化器的参数。梯度在更新边界清零，避免未保存的残留梯度在恢复后改变下一次更新的范数或裁剪结果。RLinf 仍负责更新循环、优化器、调度器、目标网络更新与 FSDP 范数归约。环境任务指令必须显式指定；手机任务属于所提供的预设。机器人/标定与 episode 标识归已注册的环境后端所有。`rollout.chunk_size` 可以短于特征 checkpoint 的参考 horizon；导出的推理策略默认采用该 actor 块大小，同时保留客户端显式执行 horizon 覆盖能力。

对于循环特征 checkpoint，rollout worker 会在当前 episode 内维护显式策略状态。新观测生成一个候选动作；`act_cached` 复用其特征而不触发新的记忆状态转移。开始新 episode 会重置该状态。恢复运行在结算现有执行 journal 后会开启一个全新 episode，不会恢复不确定的在途 fast weights。

## Stage 2 ARX 操作员回合 {#stage-2-arx-operator-episodes}

将 `ENACTIVE_RLT_FEATURE_CHECKPOINT` 指向已训练的 ARX_X5 Stage 1 特征 checkpoint。以下作业声明 `algorithm.name: rlt_ac` 和 `env.backend: arx`，使用进程内 mock 检查交互链路，不连接真机，也不模拟插入任务的动力学。`rollout.chunk_size: 25` 指定本作业的下发长度，checkpoint 中的 `action_horizon` 记录完整预测长度。

```bash
job=scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml
enactive train validate "$job"
enactive train plan "$job"
enactive train --config "$job"
```

真机配置通过 `env.arx` 指定 `mode: executor`、`executor_url`、`executor_token_file`、
`robot_config`、`instruction`、`dashboard_port` 与 `motion_enabled`。执行器连接与交接见
[ARX 部署](../closed_loop/arx.md#stage-2-executor)。训练 Dashboard 的操作者决定执行来源和回合结果。
只有与执行回执身份匹配的新鲜终止观测可以承接成功或失败奖励。

ARX learner 使用 `confirmed_robot_executed_windows_v1`。它同时记录源帧中的请求、机器人帧中的提交目标
和执行证据，使用有效动作掩码处理短尾窗口。训练快照保存回放和动作语义，迁移历史 journal 时须核对这些合同。
可用 `training.critic_use_measured_positions: true` 将 Critic 输入切到逐步实测位置。
缺少终止动作实测值的回合不会向较早的窗口补发终止奖励。

新建真机训练 run 时，可使用已经验证的 `training.actor_init_dir`，或显式配置 `training.vla_warmup`。
预热使用 `replay_chunks_critic_updates_v1`，以可采样回放数 `min_replay_records` 开始训练，
达到 `actor_enable_after_critic_updates` 并同步策略后允许 Actor 执行。
`warmup_post_collect_updates` 配置首批更新目标，`training.utd_ratio` 按可采样回放数约束累计更新。

`scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml` 提供插入任务的预热配方。它使用
`ENACTIVE_RLT_FEATURE_CHECKPOINT` 指定站点可加载的 Stage 1 checkpoint，默认使用进程内 mock。
mock 作业使用回环端口 `18097` 的 Dashboard 接收回合开始、进入插入阶段和结果标注；它不验证插入动力学。
配方以 1,000 个可采样窗口启动学习，在 3,000 次 Critic 更新后开放 Actor 接管。Actor 的 BC 和 Q
权重在保持期之后用 8,000 次 Critic 更新线性过渡。Critic 使用独立的输入投影与恒定学习率。
Actor 和 Critic 共用 `algorithm.lr`。需要不同学习率时可单独设 `actor_lr` 或 `critic_lr`。
保持期使用 `algorithm.bc_weight` 和 `algorithm.q_weight`，过渡终值由 `actor_weight_schedule` 中的 `online_bc_weight` 和 `online_q_weight` 指定。

这份配方选择 `pi05-rlt-actor-critic`，其 `model.rlt_head.actor.output_activation` 为 `identity`。`env.arx.action_encoding` 提供 ARX 物理标度。输出激活随 Actor 组件和部署 checkpoint 保存。`identity` 保留原始归一化数值，执行器按机器人配置校验维度、有限性、控制权和启用臂。

### 插入区间、Training-Time RTC 与步幅回放

`training.replay_scope: insertion_v1` 把训练回放限定在操作员标注的插入区间。配方的
`training.replay_stride: 5` 使用执行回执中每隔五个已确认动作的观测构建重叠窗口。
执行代数、动作来源、插入区间或接管边界发生变化时，回放窗口也在该处断开。

在具有训练前缀能力的 Stage 1 checkpoint 上，可设置 `env.arx.vla_rtc_mode: training_prefix`。
VLA 在接近和收尾阶段复用执行器已提交的动作前缀。VLA 预热期间可以在插入区间继续使用 Training RTC，
Actor 接管后使用普通动作块。点击插入成功会绑定最后一次执行回执并封存插入结果，随后的回程动作仅供审计。

### 独立 30 Hz 人工纠偏

在具备教学接口的双臂 30 Hz ARX 执行配置上，把现场录制服务的回环 URL 和独立令牌文件写入 `env.arx.human_recording`。训练机需要能读取录制服务返回的 HDF5 路径。`enactive train setup --group rl` 安装 HDF5 读取依赖 `h5py`。在 RL YAML 对应段内加入以下配置。

```yaml
env:
  arx:
    human_recording:
      url: http://127.0.0.1:10866/api/internal/recordings
      token_file: /path/to/recording.token
```

在训练 Dashboard 点击“接管并录制纠偏”，拖动完成后点击“保留纠偏并接回策略”。每个片段以硬件回合、
录制 ID 和控制代数绑定接管与接回。释放执行器后，训练端核验 HDF5、三路图像、双臂时间戳及采样频率，
将归档保存在 episode journal 的 `human_raw/` 下。Critic 以相邻帧的下一实测位置为动作代理。
配置录制端点会启用两类纠偏目标。旧配方中显式声明的 `human_critic.action_semantics` 和 `human_bc.enabled` 仍按相同合同校验。
成功片段同时向 Actor 提供模仿标签，可用 `training.human_bc.gripper_closure` 声明以弧度标定的夹爪闭合目标。
失败片段仍可训练 Critic。最后一段人工动作要获得终止奖励，必须具有匹配的接回权限和新鲜终止观测。

## 动作、回执与学习 {#actions-receipts-and-learning}

在 `chunk_anchor_v1` 下，Actor 相对单个实测块锚点预测归一化动作块。`tanh` 将输出限制在 `[-1, 1]`；论文 ARX 的 `identity` 不做这一步。所选 episode 后端按[显式物理转换](#episode-action-config)解码，ARX 使用 `robot` 目标，Cobot 网关对 `master` 目标只应用一次标定。编码范围不能替代执行端的绝对位置、连续性、速率或包络检查。

每条指令都具有唯一标识与执行回执。journal 同时保留请求目标与实际执行目标；critic 学习的是完整的请求归一化动作块，包括可靠终止请求中未执行的尾部。current-Q、actor-Q 与 next-Q 均使用同一决策时动作表示。执行有效性绝不能将 critic 动作输入置零，因为该有效性只有在执行后才可知。部分执行的 actor 动作块仅在其经确认的执行前缀上贡献奖励与 BC 监督，并使用其实际奖励折扣持续时长。不确定的回执与被丢弃的 episode 不进入训练。最终可靠成功在最后执行步获得奖励 1，失败获得 0；终止步不执行 bootstrap。

原生合同使用 `replay_semantics: confirmed_model_full_requests_v2`。使用前缀填充 critic 动作的旧版原生快照与回放导入均会被拒绝，即使允许调度变更也不例外；不支持跨语义自动恢复。部分执行的 transition 必须包含其完整的原始归一化请求，并具有精确匹配的已确认前缀；缺失尾部会被直接拒绝，绝不猜测补全。完整长度的回执本身已包含完整请求。可移植 actor 推理与动作解码未变；这属于 critic/回放训练合同变更。

`training.updates_per_episode` 默认为 32 且必须为 4 的正整数倍；`critic_actor_ratio` 为 4。回放缓冲区保留配置数量的近期 episode。可通过 `training.wandb` 可选启用 W&B；本地更新与 episode 指标始终写入。这些训练指标不能替代固定物理评估协议。episode 上限、更新次数、batch size、回放容量与 critic/actor 比例均要求整数配置值；小数、字符串与布尔值会被拒绝，而不会四舍五入为不同的训练预算。

`algorithm.critic_input_normalization` 默认为 `none`。选择 `actor_stats_v1` 时，完整 Model 必须声明 `model.rlt_head.critic.input_projection: null`，并且 `training.actor_init_dir` 必须指向已通过验证且启用了输入归一化的 Actor。Critic 用该组件在训练划分上计算的 `z_mean`、`z_std`、`proprio_mean` 与 `proprio_std` 归一化状态特征，不从在线回放或评估 episode 估计统计量。动作及其执行前缀掩码保留各自的奖励/BC 角色。

对于全新训练，加载 actor 组件后，每个 critic 的第一层线性层会进行重参数化以保持其初始原始输入函数不变：`W_normalized = W_raw * scale` 且 `b_normalized = b_raw + W_raw @ mean`。在启动继续之前，必须在确定性标定空间输入上执行真实原生前向检查，且最大绝对输出误差不超过 `1e-5`（含目标 critic 构建）。actor、可移植 actor 产物以及模型 state-dict schema 保持不变。归一化坐标会改变优化器与梯度裁剪几何；该选项本身并不宣称能提升任务性能。

选定的非默认模式会绑定到原生算法合同中。同模式恢复会直接加载已变换的权重，而不再重复施加仿射变换。跨模式恢复会被拒绝，即使启用了 `resume_allow_schedule_change` 也是如此。在 v5 合同中，显式的 `none` 与省略该字段等价。

## 保守在线更新 {#conservative-online-updates}

本节以及下文的可选 BC 目标/预测小节描述的是 Cobot/LIBERO journal 路径。其实验性控制项均为可选启用，不改变匹配 ManiSkill 的默认配置或其验收标准。

### 可选训练缓存 BC 重演 {#optional-training-cache-bc-rehearsal}

`algorithm.bc_rehearsal_fraction` 默认为 `0`（禁用）。设置为 `(0, 1]` 内的正有限数时，要求配置 `training.bc_rehearsal_cache` 与已准入的 `training.actor_init_dir`。该缓存必须与该组件的冻结特征/动作标识、缓存摘要及训练数据标识完全一致。仅加载其中显式声明的训练 episode，绝不采样验证 episode。禁用该选项时不会执行任何缓存加载或额外 RNG 调用，显式的 0 与省略该字段等价。禁用重演时提供缓存路径会被拒绝，将重演比例设为布尔值或字符串同样会被拒绝。

当比例为 `f` 时，现有 actor 目标变为 `-q_weight * Q_online + bc_weight * ((1-f) * BC_online + f * BC_traincache)`。在默认的 `bc_prediction_source: sampled` 下，两个 BC 项均使用现有的随机 SAC 动作前向、reference-dropout 设置、探索调度、物理参考编码与有效前缀掩码归约。重演会在同一次反向传播与优化器步内增加一次包裹的随机 actor 前向。独立的[确定性 BC 选项](#optional-deterministic-bc-prediction)可为两项同时选择均值预测，同时保留原有采样调用与 RNG 顺序。仅启用重演不会自动启用该选项或 donor 数据增强。重演不会增加 critic 更新、奖励、transition 或回放条目，也不会改变冻结的 actor 归一化 buffer。

每个 actor microbatch 从训练缓存行中有放回地均匀采样相同数量的行。采样使用 learner 现有的全局 CPU torch RNG；动作噪声使用其现有设备 RNG。两者均已保存在原生快照中，不引入新的生成器或采样器游标。额外的 RNG 消耗也会相对于禁用模式改变后续 learner 目标动作的抽取结果；仅匹配种子不会使两种模式下的抽取结果相同。缓存标识、数据划分选择、采样语义与比例均受合同绑定；跨模式或更换缓存的恢复会被拒绝，即使配置了调度覆盖也不例外。

actor 诊断指标会暴露 `bc_online_loss`、`bc_rehearsal_loss`、`bc_mixture_loss`、重演比例、采样行数以及所选索引的 min/max/sum。索引仅指向按 manifest 排序的训练子集。现有参考误差诊断仍描述在线 batch。评估该目标需要配套的新纯 BC 对照组以及原生精确恢复验证；启用重演本身不是任务提升的证据。

以下可选控制项可与同一套 actor、critic 和 RLinf worker 组合使用：

| 配置项 | 作用 |
| --- | --- |
| `training.actor_init_dir` / `require_actor_init` | 加载已验证的 actor 组件；可选要求在启动前必须提供。 |
| `algorithm.actor_lr` / `critic_lr` | 分别设置学习率，各自默认继承 `algorithm.lr`。设为 0 可冻结对应优化器的参数更新用于匹配对照；负数/非有限值会被拒绝。 |
| `algorithm.bc_weight` / `q_weight` | 非负目标权重。`q_weight: 0` 表示纯 BC；`bc_weight: 0` 表示纯 Q。零值会通过原生 worker 配置原样保留。 |
| `algorithm.bc_group_weights` | 独立加权 `joint` 与 `gripper` 参考误差，排除 padding 步。 |
| `training.min_replay_episodes` | 要求在开始优化前具备足够数量的合格回放 episode。 |
| `training.online_q_warmup_updates` / `online_ramp_updates` | 在保留 BC 的同时对 actor 的 Q 贡献执行预热与斜坡上升；零长度斜坡在预热结束后直接切换。 |
| `training.online_exploration_max_scale` | 在 tanh 前噪声坐标中限制对应探索斜坡的上限。 |
| `training.candidate_guard` | 在发布候选 actor 权重前，在固定、独立的特征或 journal 观测上对其进行评估。 |
| `training.actor_update_bound` | 在每次提议的优化器更新前后，于显式训练锚点上限制物理输出变化。 |
| `training.actor_execution_guard` | 在执行前检查请求的物理步长、二阶差分以及初始锚点误差。 |
| `training.replay_import` | 从兼容的完整快照中导入显式指定的可靠模型 episode，而不导入其优化器状态。经确认的 actor 与 VLA 动作符合资格；人工、混合与未确认动作均被排除。 |

分组关节/夹爪 BC、候选守卫、物理更新边界与执行守卫目前使用关节专用数据或单位，要求使用 `chunk_anchor_v1`。配置校验会在 `direct_affine_v1` 下拒绝这些选项，避免将 EEF 控制器数值误解为弧度或米。已验证的 actor 初始化、独立学习率、回放预算、Q 预热、探索调度以及兼容回放导入同样适用于直接控制路径。

`candidate_guard` 声明带名称的 `datasets`（`kind: features` 或 `journal`）、显式路径与 episode 选择、`joint_groups`、五项离线 `thresholds`、`relative_tolerance` 以及 `absolute_floor_rad`。关节分组必须构成关节维度的完整划分。守卫观测必须独立于模仿训练、更新锚点与导入的训练 episode。即使 journal 观测的请求无法用于 RL 回放，也可作为评估输入使用。

`actor_update_bound` 声明 `features`、`episode_ids`、`anchor_samples`、`anchor_seed`、`max_backtracks` 以及六项正值物理上限：`max_joint_step_rad`、`max_gripper_step_m`、`max_joint_second_diff_step_rad`、`max_joint_drift_rad`、`max_gripper_drift_m` 和 `max_joint_second_diff_increase_rad`。可选的 `direction_projection` 声明 `max_iterations`、`margin_fraction` 与 `replay_scope: window_all`，用于修正私有 actor 输出头的提议更新；在接受更新前仍会重新核验精确边界。这些基于采样输出的检查不确立全局策略界限，也不代表实测机器人速度/加速度。

候选模型在准入前会先保存。通过检查则发布该候选模型；未通过则保留上一个已接受的 actor 与版本，暂停后续学习，并记录判定结果。快照会保存已接受的 actor、待定候选模型、守卫基线、暂停状态以及更新边界计数器。恢复包含被拒候选模型的快照不会重启优化。

回放导入使用 `training.replay_import: {snapshot: /path/to/round-NNNNNN, episode_ids: [episode-id]}`。源快照的冻结特征、actor/动作、机器人与环境合同以及回放语义必须匹配。actor 与 VLA transition 均要求显式的 `q_eligible: true` 执行确认，且保留其原始来源；人工、混合与不确定的交接片段会被排除。使用 `rollout.mode=vla` 采集可在 actor 训练前预填回放，采集本身不会优化 actor 或 critic。导入的 episode 不消耗新运行的采集预算。runner 会区分 episode 内部的采集边界与终止任务结果。

可在导入回放上演练生产级更新、准入与保存/恢复：

```bash
enactive train validate-updates /path/to/guarded-rlt.yaml \
  --output outputs/rlt/replay-validation --seeds 1234,2345,3456 --rounds 20
```

该命令为每个种子在独立全新进程中启动生产级 actor worker，不启动环境或 rollout worker。它要求配置 `candidate_guard` 与 `replay_import`，并从 actor 初始化而非 `resume_dir` 启动。可使用 `--dry-run` 校验请求计划。其报告仅验证回放更新与恢复行为，不代表物理任务成功。

## Cobot 控制器所有权 {#cobot-controller-ownership}

常规机器人 YAML 赋予 Enactive 直接指令所有权。若需对接由操作员管理的现有 `cobot-dagger` 控制器，请通过同一 RLT 环境的 `robot_config` 选择 `scripts/configs/robots/agx_cobot__cobot_magic_2_cobot_sync.yaml`。该配置使用 `controller.kind: cobot_sync`：Enactive 发布策略目标并观测控制片段与转发回显（forwarding echoes），而外部控制器拥有控制源切换与硬件生命周期所有权。

转发回显证明 sync 转发了某条特定指令；新鲜的关节反馈则单独证明跟踪状态。每个执行步都绑定到一段连续观测到的模型控制片段。人工接管会暂停采集；返回模型控制需要新的所有权证据与新观测。回显损坏、过期所有权与未确认指令不会被转换为成功执行回执。sync 配置不会启动驱动、使能机械臂、重置硬件或发出竞争性的保持指令。

取消在途指令后，转发账本会等待静默窗口结束再恢复。重复轮询期间，如果没有新的待取消指令，静默窗口继续按原来的时间计算。

`cobot_sync` 的 critic 样本要求 `next_obs` 携带观测采集时的控制证据，并与执行回执处于同一 worker 的同一新鲜模型控制片段。缓存观测不提供此证据。证据缺失、过期或控制片段变化时，journal 仍保留执行记录，该样本不进入 critic replay。

当回显值不匹配时，worker 暂停发送并等待控制片段通知，最晚等到当前执行步首次发布时确定的原始回显截止时间。只有在期限内观测到有效的新控制片段才按接管暂停处理，否则保持控制器故障判定。受影响的指令不会重发，也不会生成已确认的执行回执。

直接仪表盘接管与连续原始采集使用常规在线客户端，详见[人工干预与采集](../closed_loop/human_intervention.md)。它们属于不同的指令所有权拓扑，不能与外部 sync 控制器混用于同一份机器人配置中。

## 恢复与导出 {#recovery-and-export}

本节描述 ARX、Cobot 与 LIBERO 的 episode 快照。匹配 ManiSkill 的批量集成不使用这些恢复或导出控制。

完整快照保存在 `checkpoints/round-NNNNNN` 下，包含全部三个 worker、优化器/回放状态、RNG 状态、已摄入 episode ID、journal 位置以及 runner 轮次号。将 `training.resume_dir` 指向带有 `complete` 标记的目录即可恢复。episode 快照合同版本 5 在 `runner.pt` 的 `contract_payload.model` 中记录规范化的完整 Model，在 `contract_payload.head_component` 中记录绑定输入维度与动作坐标后的组件规格。精确恢复核对这两项。版本 4 及更早的 episode 快照不能续训，请用冻结特征 checkpoint 和匹配的 Model 开始新运行。

存储的轮次号必须为非负整数；格式错误的值会在加载 worker 状态前被拒绝。恢复流程会对已完成的 journal episode 仅处理一次，并保留未标注的 Cobot episode 供操作员显式结算；在确认结果前中断的原生仿真器 episode 会被丢弃。`env.pt` 存储环境所有者的状态，即 Cobot 重置目标或原生仿真器 episode 游标与目录。journal 元数据将源 episode 保存为 `environment_episode_id`，保留字符串形式的仿真器 ID。恢复会在继续采集前先根据已完成的 journal episode ID 推进原生目录，包括上次快照之后完成的 episode。新的训练运行也会在采集首个 episode 之前保存 `round-000000`，确保初始化后的 learner、回放以及所有 worker 的 RNG 状态均可恢复。actor 已处理的 episode 标识决定已完成计数，runner 的快照轮次号必须与该计数一致。从 journal 恢复的已完成 episode（包括被丢弃或空 episode）与在线 episode 消耗相同的 `training.max_episodes` 预算。恢复后的状态会在采集下一条 episode 前先落盘 checkpoint；若恢复后已达到预算上限，runner 会直接返回该 checkpoint 而不请求更多机器人运动。episode 视频保存在 `episodes/<journal-episode-id>/` 下，其持久化 episode 标识可防止恢复运行复用被中断 episode 的目录。checkpoint 写入使用全新的暂存目录，因此中断的写入不会阻塞已恢复轮次的发布，且完整 checkpoint 会被妥善保留。

续训默认使用快照记录的 journal 位置。请保留完整 journal，包含保存 checkpoint 后产生的回合。迁移时，将 `training.journal_dir` 显式指向迁移后已存在的 journal 目录。`enactive train plan JOB`、`enactive train --config JOB --dry-run` 和 runner 都要求所选目录存在且有读取和搜索权限。原 journal 确实为空时可正常续训。新采集还要求写权限。首次训练由运行时创建所需目录。

快照合同锁定特征权重与声明的 checkpoint 资产、标定与机器人配置、任务/episode 设置、actor 编码、学习 batch size 以及算法配置。在学习配置范围内，仅当显式设置 `training.resume_allow_schedule_change: true` 时才允许更改更新次数；batch size 保持固定。运行设置（如 `training.max_episodes`、输出位置、日志与视频录制）可在不改变学习标识的情况下调整。更换任务、标定、动作约定或特征权重均需开启独立运行。特征身份版本 5 对共享解析器实际选定的 Prompt 入口和完整依赖源码包计算摘要，包括显式环境覆盖或 tokenizer-sidecar 配方。仅修改被导入的辅助模块也会改变身份。版本 4 及更早的特征缓存需要重新运行 `enactive train prepare`；Actor 初始化组件和快照必须匹配当前特征身份，不能靠重新计算外层摘要绕过版本或内容校验。

完成至少一次更新后，设置 `training.export_policy: true` 会将可移植策略导出到运行目录下的 `policy` 目录中，包含冻结特征策略、actor 结构/权重以及常规 checkpoint manifest 与资产。critic 与回放保留为训练状态。导出将 rollout 实际使用的求解步数同时写入 manifest 的 `runtime.num_inference_steps` 和生成器配置。因此重载模型的 `get_action()` 和推理服务默认使用相同的步数。从完整快照重导出时，步数来自 `runner.pt` 的 `contract_payload.feature.num_inference_steps`，并校验 Stage 1 及其 prompt 资源摘要。导出也会记录实际的组件存储 dtype。例如 BF16 特征配合 FP32 actor 会声明 `parameter_precision: bf16` 与 `parameter_precision_overrides: {rlt_actor: fp32}`。使用 `auto` 加载时会同时保留两者。

CPU CI 验证固定版本 RLinf 路由与 PPO/GRPO 更新、官方 RLT 损失与梯度一致性、部分回执、回放与快照恢复。模型测试验证 Stage 1 梯度、分布式归一化以及 checkpoint/导出往返。这些检查不驱动物理 Cobot，也不确立真机成功率。

### 部署导出的 Actor {#deploying-an-exported-actor}

可移植 actor 保留其 checkpoint 的动作参考系。规范关节响应对源/`master` 目标携带 `action_reference_frame: master`。对于常规 `enactive online client --backend agx_cobot`，请在现有机器人 YAML 中设置 `control.master_calibration: /path/to/calibration.json`（相对路径相对于该 YAML 解析）。客户端使用与 Stage 2 网关相同的标定映射，在应用机器人限位与执行之前转换一次，并将提交的切片标记为 robot 参考系。即使配置了标定，robot 参考系的 checkpoint 也会直接透传。缺少标定或遇到未知/缺失的通信参考系会在运动前直接报错。

Stage 2 网关继续负责其独立的原生 master 目标交换，不会将已标定的目标再经由该客户端路径传递。master 参考系的规范策略使用同步动作块，因为 RTC 反馈前缀处于 robot 坐标系下。原生仿真配置要求 robot 参考系的关节动作。

### 可选不可变初始 Actor BC 目标 {#optional-immutable-initial-actor-bc-target}

`algorithm.bc_target_source` 接受 `reference`（默认）或 `initial_actor`。默认值保留现有的 VLA 参考 BC 目标、RNG 行为与原生合同标识（显式配置 `reference` 时亦然）。`initial_actor` 要求已准入的 `training.actor_init_dir`；它仅改变 BC 目标，不改变 actor 的观测特征或 critic 的奖励目标。

选择 `initial_actor` 后，在线 BC 与已启用的重演 BC 均以原始已准入 actor 在同一 `z_rl`、`proprio` 与 VLA `ref_chunk` 上的确定性归一化输出为目标。VLA 参考仍作为学生模型的条件输入。默认情况下，学生模型仍使用现有的随机 SAC 前向、探索调度与 reference dropout。重演比例、掩码、Q 与 BC 权重、优化器、回放与更新次数均保持不变，无需也不会向训练数据添加评估观测。

原生 worker 在保持 RNG 状态不变的前提下，从原始已准入组件重新加载该不可变 actor，并将其置于可训练模型与优化器之外。该模型以 eval 模式运行且禁用梯度，不包含在 rollout 或可移植策略导出中。恢复运行始终重新加载原始组件，绝不加载恢复后 learner 的 actor。启用后的原生合同会绑定目标模式与原始组件摘要。启用后的 `native_state.pt` 还会记录包含原始标识、冻结张量摘要与冻结状态校验的 `bc_target`；保存时校验实际张量，恢复时要求相同回执。跨模式或跨锚点恢复即使配合调度变更覆盖也会被拒绝。

启用后的 actor 指标包含 `bc_target_initial_actor`、`bc_anchor_normalized_mae` 与 `bc_teacher_normalized_mae`；启用重演时还包含 `rehearsal_bc_anchor_normalized_mae` 与 `rehearsal_bc_teacher_normalized_mae`。现有的 `reference_*` 诊断指标保留 VLA 教师语义。`bc_ref_loss` 描述当前所选 BC 目标的损失，而显式的 anchor 与 teacher 指标确保两类误差清晰可区分。混合损失指标保留原有含义。

这是一个可选的目标函数假设，并非有保证的行为保持约束。即使学生模型的确定性输出与锚点一致，随机动作噪声仍可能产生非零 BC 梯度。宣称效果提升前，须与采用相同目标模式的新纯 BC 对照组比较，并验证原生恢复与实际闭环表现。

### 可选确定性 BC 预测 {#optional-deterministic-bc-prediction}

`algorithm.bc_prediction_source` 接受 `sampled`（默认）或 `mean`，且独立于 `bc_target_source`。`mean` 要求 `algorithm.reference_dropout_prob: 0`，并对在线 BC 与重演 BC 均使用可训练 actor 的确定性动作。此处的 `mean` 指 `tanh(mu)`，而非压缩随机动作 `tanh(mu + sigma * noise)` 的期望；这会同时改变期望模仿目标及其采样方差。

Q 项仍使用原有的随机动作。原有的在线与重演采样调用及缓存抽取均按原顺序保留；额外的确定性前向带梯度通过包裹后的 learner 执行，且不消耗任何随机数。目标 critic 采样与 rollout 探索不受影响。`bc_prediction_mean: 1` 用于标识启用该选项的 actor 指标；BC 与参考误差指标描述所选预测，而上游 `action_ref_abs_mean` 继续描述采样动作。

显式设置 `sampled` 会规范化为原始默认原生合同。`mean` 会写入算法合同，跨模式恢复即使配置了调度变更覆盖也会被拒绝。可移植导出无需新增推理字段。当学生模型与不可变初始 actor 权重相同时，确定性 BC 的损失与梯度均为零，但 Q 项仍可推动学生模型更新。这是一个实验性目标选择，不构成任务提升的证据或行为保证。

### 可复现算术配置

以下模型算子设置会随 checkpoint 保存。

```yaml
model:
  operators:
    vision_attention_scaling: {numerics: scalar_multiply, backend: torch_eager}
    text_embedding_scaling: {numerics: scalar_multiply, backend: torch_eager}
    rotary_embedding: {numerics: fp32_rotation, backend: torch_compile}
    gated_residual: {numerics: gated_add, backend: torch_compile}
    gelu: {numerics: erf, backend: torch_gelu}
    glu: {numerics: activation_product, backend: torch_compile}
```

RoPE 的 `torch_compile_static` 使用相同数值约定，按输入 shape 分别编译。

默认值继续保留已有 OpenPI 算子行为；所有参数名、共享参数、存储 dtype 以及运行时精度轴分别保持各自合同。选择这些配置不等于已经证明任务学习有效；仍需同输入与随机数的实际更新对照，以及保存检查点后的同条件闭环评测。具体数值、分布式与任务结果分别记录，不能由小模型算子测试推导完整 4B 训练或 SFT/RLT 成功率。

`operators.prefix_attention` 默认以 `provider_default / inherit` 使用文本组件的 attention。独立 prefix kernel 可以显式选择，joint 训练的联合 attention 使用 `operators.mot_attention`。`runtime.image_training_augmentation` 控制训练输入，默认 `random`，也支持 `fixed_crop` 和 `none`。`none` 适合已完成预处理与增强的图像，输入适配只展平相机 batch，保留像素和增强 RNG 状态。匹配 Stage 1 时用 `--image-training-augmentation` 选择同一行为，恢复旧实验时按当时运行记录填入原值。`operators.prefix_attention` 继续由模型配置和 checkpoint 保存。

严格复现原版全密集 VLA 损失标量时，可显式选择 `flow_matching_loss_reduction=dense_mean`。默认 `masked_mean` 仍保留原有求和/有效 mask 计数；直接均值只接受最终有效 mask 全为 1，不允许把 RTC、padding 或缺失样本掩码悄悄丢弃。该选项随模型 checkpoint 保存，只影响损失归约的算术顺序，不改变全局精度设置或训练目标；整网标量一致仍须实际验证。

若要对齐**未修改的 RLinf**，须直接运行固定版本的原生入口与 worker，不得施加 stem 补丁覆盖、替换 worker 或方法，也不得添加额外的 RNG/计算设置器。Enactive 必须在显式候选配置下匹配原生实现的实际行为；特别要保留原生的本地 stem 梯度与逐 rank 梯度裁剪，并在两种实现之间按对应 rank 进行比对。如果外部启动器篡改了实际执行的实现，仅凭干净的上游源码检出并不足以确立这一边界。

下文标志描述的是一项历史修改版参考诊断，其结果不能用于确立与未修改 RLinf 的对齐，也不能替代该基线的学习评估。

可选的原生 Stage 1 标志 `--stem-fsdp-call-fix` 要求配合 `--paired-rng`，并显式选择一个**经修正的 RLinf 参考实现**，而非未修改的上游代码。固定版本的 SigLIP 函数式卷积在不进入独立包裹的 stem FSDP 所有者的情况下读取了其权重。该标志会导入一份经哈希校验的副本，仅将该调用改为 `self.stem(x.float())`，而保持干净源码检出、包裹策略、裁剪分组、优化器与默认执行不变。准入条件要求已验证的 FP32 stem 几何结构、`NO_SHARD`、无 autocast 且无 FSDP dtype 转换。每个 worker 都会验证实际源码/类并在真实卷积调用处检查精度。源码与补丁摘要会记录在回执与恢复合同中。该选项属于同步修正；学习有效性仍须通过匹配的分布式训练与任务评估加以验证。
