# 训练运行时

SFT 和 RLT Stage 1 使用 `enactive train [MODEL DATA] --runtime RUNTIME --init CHECKPOINT`。Model 定义结构，Data 定义样本和动作窗口，Runtime 选择训练目标与优化设置。离线 Stage 2 用 `train prepare --runtime RUNTIME` 从冻结策略提取特征，再用 `train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic` 从缓存拟合完整 Stage 2 Model 的 `model.rlt_head`（在线 episode 共用该 Model，并可选通过 `training.component_init_dir` 加载拟合出的 Actor 和 Critic）。两步的 `--init` 都是冻结特征策略，不是头的权重。[离线字段与完整命令](rlt.md#offline-stage2-actor-critic)。带 `algorithm.name` 的在线作业和旧 Actor 拟合作业仍用 `train --config JOB`。下文介绍普通 SFT Runtime。

## 入口关系

| 任务 | shell | Python |
|------|-------|--------|
| layerwise / conditioned 端到端训练 | `scripts/entrypoints/train/train_enactive.sh` | `scripts/entrypoints/train/train_enactive.py` |
| conditioned generator 独立训练 | `scripts/entrypoints/train/train_conditioned_generator.sh` | `scripts/entrypoints/train/train_conditioned_generator.py` |
| video-ViT 蒸馏 | `scripts/entrypoints/train/train_video_vit_distill.sh` | `scripts/entrypoints/train/train_video_vit_distill.py` |

shell 应该只做三件事：选择 model config、选择 train runtime config、选择 data config，然后调用 accelerate/deepspeed 启动 Python 入口。

三个 launcher 共用 `train_enactive.sh` 的环境、GPU 拓扑校验和 NCCL 初始化；组件训练与蒸馏通过 source 执行这部分初始化后，仍使用各自的 Python 参数和 Accelerate 选择。多机启动都必须显式提供 `NODE_RANK`、可达的 `MAIN_NODE_IP`、各节点相同的 `MASTER_PORT` 和每个节点的 `OUTPUT_DIR`，不再为组件任务在各节点随机选择 rendezvous 端口。

## 统一 Trainer

`train_enactive.py -> train_builder.py` 对 layerwise、conditioned、generator、understander 都创建同一个`VLACoTrainer`，它直接继承 Transformers `Trainer`。Trainer 创建前，`model_wiring.py` 只把
runtime 字段投影为稳定的`ModelTrainingPolicy` 并记录可训练参数报告；`model.configure_training(policy)` 负责执行策略。
LoRA target/injection 属于 VLM 或 generator 组件，stream 冻结、永久冻结模块和结构不变量属于模型。
Trainer 本身不读取 `model_type`，也不决定模型组件如何组合。独立 generator component 训练也直接创建 `VLACoTrainer`；不同产物的 schema、metadata writer 和 finalizer仍由对应 checkpoint 模块持有，训练入口不重复准备 optimizer/master 精度。

训练观测通过 `TrainerCallback` 注册，并提供两个可选只读事件：

- `on_backward_end(args, state, control, *, trainer, model, inputs, loss)`：每个微批次 backward 完成后、
  梯度裁剪前触发。梯度累积时，这里观察到的是截至当前微批次的累积梯度。
- `on_update_end(args, state, control, *, trainer, model, grad_norm)`：每个 global step 的 EMA 更新后、
  log/save/evaluate 前触发一次；`grad_norm` 复用正式训练返回的裁剪前范数，未裁剪时可能为 `None`。

这两个事件只采集状态，不返回控制指令，也不得修改梯度、参数、optimizer、EMA 或随机数状态。对齐工具通过这些事件记录轨迹，不派生另一套 Trainer，不额外执行裁剪或 EMA 更新。

`model_wiring.py` 还负责解析共享组件配置和装配输入合同，然后调用模型族的 action-data、
action-training、维度校验与归一化 hook。生成器内部配置、bridge 结构及冻结规则由模型族或
layerwise execution core 持有；checkpoint consolidation 复用同一套装配和模型 hook。

`autoregressive-action-fast` 选择 `understander` 的动作 Token CE 训练：`objectives.action: 1`、`language.weight: 0`、`context_mix: {none: 1.0}`，`tune_vlm: true`、`tune_dit: false`、`tune_bridge: false`。
FAST 分词器使用包内 `pi_native` 资产；动作 labels 由模型从 normalized action 构建。完整命令与限制见[理解器自回归动作](../architecture/models/understander.md)。

这条边界意味着 runtime 决定“训练哪些组件、使用 full 还是 LoRA”，模型决定“这些策略如何作用于自己的模块”。不要在 builder/Trainer 中遍历模型族内部路径，也不要先全量解冻再补冻 VAE、视觉编码器等永久冻结模块。checkpoint 恢复所需的 adapter 结构必须在载入权重前由模型重建，配置不匹配直接失败。

默认训练完全使用 Transformers 的标准 `training_step`。layerwise/conditioned 只有在 runtime 显式请求
understander 的 action-loss 梯度路由时才启用可选的分拆 backward。Enactive 当前的 DeepSpeed集成未实现该路由，显式请求时会在 Trainer 初始化时报错，不能关闭路由后继续训练；若不需要路由，应显式设置 `understander_action_grad_last_n_layers: -1`。两条可用路径都调用同一个`model.forward(**batch)`，checkpoint 和 resume 格式不因 trainer 统一而改变。梯度路由由共享 Trainer 构建入口统一安装，包括 `model_ready` 输入路径；“最后 N 层”指模型提供的语言解码器层，不包含名称中同样有 `layers` 的视觉塔。语言及视频等其他 loss 的梯度保持各自语义。

`VLACoTrainer.compute_loss` 返回当前微批次的组合 loss；LM 项使用 `num_items_in_batch` 中的完整 GA 窗口、全部 data-parallel ranks 有效 token 数，action 项不使用该分母。
Trainer 初始化后明确声明 `model_accepts_loss_kwargs=False`，由 Transformers 在标准 backward 前除以本次实际累积窗口长度；即使模型有 `forward(**kwargs)` 也不能推断它已处理跨微批次平均。
GA=1 不变，GA>1 恢复微批次等权平均，尾窗口使用实际微批次数。DeepSpeed 收到`scale_wrt_gas=False`，不会再除一次；可选 gradient router 继续负责其自身缩放，不走标准 backward。只有 LM 项采用全局 token mean 及对应 rank/GA 补偿；action 项仍保持原微批次平均，不改变学习率。
Trainer 展示 loss 的缩放口径可能变化，不能用展示 loss 下降代替模型效果对照。
CPU 合同测试见 `tools/ci/test_gradient_accumulation_contract.py`；DeepSpeed 调度测试使用 CPU engine替身，仅约束调用参数和传入 loss，不代表真实 ZeRO-2 engine／多卡验收。

内置 `evaluate/predict` 的 loss 通过 `prediction_step` 选择独立验证语义：模型仅在验证入口返回逐样本
LM sum/count，共享 `evaluation_loop` 经原生分布式尾部裁剪后，计算整份验证数据的有效 token mean，加上保持原汇总口径的 action/辅助项。该指标不应用训练 GA 或 rank 平均补偿，并在日志与回调前完成汇总。训练分母缺失仍报错，不把验证处理作为训练兜底；完整口径见[损失与日志](losses.md#trainer-loss)。

`train_enactive.sh` 和 video-vIT distillation launcher 默认使用`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。current4view 的视觉 shape 会随 batch变化；不要在默认值中追加 `garbage_collection_threshold` 或较小的`max_split_size_mb`，否则 allocator 可能频繁回收和重新分配显存，显著降低吞吐。如需实验其他 allocator 设置，可在启动命令中显式覆盖该环境变量；launcher 会在启动摘要中打印实际值。

## 图像预处理设备（Image preprocessing device） {#image-preprocessing-device}

PaliGemma π0.5 的 `runtime.image_training_augmentation` 由训练配方选择。`random` 为默认，`fixed_crop` 使用确定性裁剪，`none` 用于已增强的回放输入。恢复旧训练时，请把旧 checkpoint 或旧 Model YAML 中记录的模式填入 Runtime YAML。

训练入口把图像预处理延迟到模型所在的 rank。DataLoader worker 只读取、解码、采样增强参数，并返回可序列化的原始图像与变换描述；不创建 CUDA 上下文，不提前按 BF16/FP16 计算精度量化图像。公共 collator 在明确的目标设备上完成裁剪、缩放、增强和 processor 像素转换，模型仍拥有具体输入规则。显式 CPU 运行和数据诊断继续支持 CPU；GPU 训练不允许处理器悄悄将像素搬回 CPU。

同一批次有相同相机布局时，worker 按视角把连续的 `uint8` NumPy 帧写入共享内存，只读 PIL 数组也直接写入目标存储。延迟图像变换中的 NumPy 帧按形状分组，多个视角、历史位置或变换引用同一帧时可以复用。已有的 Torch 张量沿用 PyTorch 原生进程间传输。异构的原始相机布局保留逐样本传输。启用 `dataloader_pin_memory` 时，DataLoader 在后台锁页，rank 按组搬运后按原样本顺序取图。测量条件和等待分布见[跨数据源装载实验](../experiments/sft-input-pipeline-2026-11-28.md)。

`VLACoTrainer._prepare_inputs` 解析延迟 batch，episode/TBPTT 仍逐时刻处理，避免整段历史同时驻留 GPU。启用语言损失时，梯度累积窗口先在目标设备生成各微批次的 labels，再计算原有全局有效 token 数；这一步不执行模型前向，不能为了延迟图像处理而改变 LM loss 的归一化分母。蒸馏的 teacher/student使用各自的 collator，序列仍检查行顺序、样本身份和禁止独立丢行的约束。

图像设备与 `parameter_precision`、`compute_precision`、optimizer/reduction/export 精度相互独立。解码后的 uint8 或 FP32 像素保持其精度直到模型输入 owner 执行原有转换。OpenPI 直接输入路径使用
Pillow 对应的整数缩放规则；HF slow→fast 转换保留 checkpoint 配置，并在设备上保留 Pillow 的逐轴整数缩放和量化规则。整数像素必须逐值一致；最终 FP32 归一化按独立参考检查浮点舍入误差。
PaliGemma action-flow 的模型直接输入还可用检查点字段`model.operators.pixel_normalization` 的 `fp32_divide / torch_eager` 固定 uint8 像素除 255 的 FP32 舍入。它在 GPU 上短暂使用 FP64 除法并立刻返回 FP32，后续乘 2、减 1 仍用 FP32；默认 `reference` 保留原设备算术，其他模型和精度轴不受影响。已保存的 fast processor 保留自身插值实现，不套用 slow processor 的规则。原 OpenCV 路径保留插值类型与变换顺序，不合并连续缩放。图像数值一致性检查通过也不代表任务学习有效，行为结论仍需固定条件闭环评测。

## Gradient checkpointing 配置合同 {#gradient-checkpointing}

`runtime.use_gradient_checkpointing` 是总开关，`runtime.gradient_checkpointing_understander` / `runtime.gradient_checkpointing_generator` 决定各 stream。把旧 YAML 中的 `training.use_gradient_checkpointing` 和两个 stream 开关移到 `runtime`。移除 Transformers 的 `gradient_checkpointing`、`gradient_checkpointing_kwargs` 和 Accelerate 的`fsdp_activation_checkpointing`，让三个 Runtime 开关统一控制重计算。
layerwise/conditioned 每次应用训练策略都先清除已有 GC 状态，再按本次配置启用，使用 non-reentrant checkpoint；因此重新配置为关闭、或只保留一个 stream，不会残留上一次开启的状态。组件执行开关失败时直接传播原始异常，不能仅打印日志后按未生效的配置继续训练。`video_action_flow` 的 MoT 两个 stream 共用一次 layer 重计算；任一子开关开启即启用这个共同单元，两个子开关都关闭或总开关关闭则禁用。子开关不代表独立重计算其中半个 layer。

`action_flow` 的 `split` 路径分别对 understander 前缀和动作专家后缀应用对应的 Runtime 开关。`joint` 的两路共用一个 decoder layer 重计算单元，任一子开关开启即启用该单元。

`runtime.gradient_checkpointing_prefix_skip_layers` 默认是空列表。`split` action-flow 启用 understander 重算后，可以用零起始语言层索引保留个别层的激活，例如 `--set 'runtime.gradient_checkpointing_prefix_skip_layers=[16]'` 保留第 17 层。其余语言层、视觉塔和动作专家沿用各自的重算设置。训练使用时需要为保留的激活预留显存。

Qwen3-VL video_vit 的 temporal-replace 直接替换视觉 block 运算，必须显式复用该 block 已配置的
checkpoint 函数；普通视觉 block 仍由 Transformers 自身调度。替换分支仅在 training 且该 block开启 GC 时重计算，按层固定前向参数，不改变参数结构、视觉计算或 loss。GC 关闭和 eval 路径不重计算。
CPU 合同测试见 `tools/ci/test_gradient_checkpointing_contract.py`；它不代表完整多卡显存／吞吐验收。

GC 管理激活重计算，GA 管理优化器更新前的微批次累积，二者独立；关闭 GC 不能修复 GA 漏平均。

## CUDA Graph 训练 {#cuda-graph-training}

在 Runtime YAML 中将 `runtime.cuda_graph_prefix_length` 设为固定的正整数，例如 `968`，或通过
`enactive train --set runtime.cuda_graph_prefix_length=968` 启用。默认值 `null` 走常规训练。首版支持 PyTorch 2.8、BF16、
单个 FSDP1 分片组和 `gradient_accumulation_steps=1`。模型为使用原生视觉且只训练无状态 action-flow loss 的 PaliGemma π₀.₅。
activation checkpoint 可用，参与重计算的模块需要确定性的前向。

Trainer 在图外准备每批输入和 flow noise/time，将前缀补至固定长度，并将有效 token mask 一起更新到固定 GPU 缓冲区。
配置长度应覆盖含图像 token 的最长训练前缀。超过长度时直接报错。补齐后的 GEMM 形状和未补齐的常规训练可能有舍入差异。
Graph 捕获模型前向、loss、反向和相应的 FSDP collective。梯度裁剪、optimizer、scheduler、EMA 和 checkpoint 继续由 Trainer 执行。
保存、评估、层诊断和 DataLoader 尾部前释放图，后续完整批次重新预热和捕获。恢复 checkpoint 时在新进程中重新捕获。
`FULL_SHARD` 捕获时用同一条 CUDA stream 执行参数展开、前反向和梯度归约，暂停 backward prefetch 以降低显存峰值。
`SHARD_GRAD_OP` 捕获保留原有多流调度。

启用时，训练入口在初始化分布式进程组前设置 `TORCH_NCCL_ASYNC_ERROR_HANDLING=0`、`NCCL_GRAPH_REGISTER=0` 和
`NCCL_LOCAL_REGISTER=0`，供 NCCL 图捕获使用。各 rank 通过 Gloo 同步输入准备和捕获结果。捕获期间使用独立的 CUDA 内存池。
实测时使用同样补齐的常规执行作为对照，比较完整 optimizer step 的吞吐和显存。

2026-12-01 在 node14 八张 H800 上用同一训练 checkpoint 对比了 BF16、FSDP1 `SHARD_GRAD_OP`、每卡 112 个样本和
968 个前缀 token。Slurm 作业 `21950` 和 `21949` 分别用常规执行和 Graph，稳定窗口的完整 optimizer step 从 4.864 秒降至
4.792 秒，峰值 PyTorch reserved 显存从 65.81 GiB 降至 65.12 GiB。第 6024 步的模型、optimizer、scheduler、EMA 和 RNG
状态在八个 rank 逐位一致。作业 `21952` 从 `checkpoint-6024` 恢复，第 6025 步的状态与连续训练逐位一致，随后重新捕获成功。

同一 node14 八卡上，每卡 136 个样本使用 `FULL_SHARD` 单流捕获和前缀 Attention logits 原地复用成功。
使用同一个 checkpoint 和 968 token 的固定前缀，`21959` 的常规执行与 `21958` 的 Graph 对照从 6.485 秒降至
6.184 秒每步，吞吐提升 4.87%，峰值 PyTorch reserved 显存从 75.14 GiB 降至 68.08 GiB。第 6024 步的状态在八个 rank 逐位一致。

## 配置 YAML

| YAML | 例子 | 管辖范围 |
|------|------|----------|
| model config | `scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml` | 模型结构、组件和算子选择 |
| train runtime config | `scripts/configs/runtime/vla__progress_context.yaml` | 全局 batch 合同、学习率、context mix、loss 权重、训练预算 |
| launch runtime config | `scripts/configs/runtime/accelerate/fsdp_hsdp_g16_multinode.yaml` | Accelerate/FSDP/ZeRO 进程拓扑、并行策略配置 |
| data config | `scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml` | adapter、数据路径和 physical/canonical action 语义 |

`action_horizon` 只在 Data YAML 声明，用它定义本次训练的目标窗口和完整预测 chunk。训练加载会由模型自己的
hook 校验，只有 checkpoint 保存张量形状兼容时才允许 retarget，并把最终值固化进训练产物 `config.json`；部署只读取 checkpoint。
train runtime 不得声明或覆盖 Horizon，它只管理精度、global batch、优化器、epoch 和保存频率，因此同一
runtime 可以复用于不同 Data Horizon。新增可复用 runtime 的文件名只描述训练策略，不绑定 Data Horizon 或
GPU 拓扑。

Runtime YAML 保留学习率、batch、保存频率、随机种子等影响训练复现的参数。以下参数由已有配置入口提供：

| 从旧 YAML 删除 | 取值来源 |
|---|---|
| `understander_memory_size`、`dataset_backend` | Prompt 提供输入图像槽数，Model 提供显式时间历史，Data 的 `datasets[].adapter` 决定 reader 类型 |
| `accelerate_config_path`、`output_dir`、`ignore_data_skip` | 启动器接收 `--accelerate`、`--output` 和 `IGNORE_DATA_SKIP` |
| `local_rank`、`remove_unused_columns`、`use_legacy_prediction_loop` | 分布式进程提供 rank，Enactive Trainer 保留输入列并使用当前预测循环 |
| `deepspeed`、`fsdp`、`fsdp_config`、`accelerator_config` 和继承的 wrap 参数 | `--accelerate` 选择拓扑，Model 提供 FSDP wrap 类 |
| `bf16`、`fp16`、`bf16_full_eval`、`fp16_full_eval` 和继承的 AMP 参数 | [Runtime 精度合同](#training-precision) |
| `per_gpu_train_batch_size`、`per_gpu_eval_batch_size` | `training.per_device_train_batch_size`、`training.per_device_eval_batch_size` |

设备数量属于 Accelerate/FSDP 拓扑。采用固定 `expected_global_batch_size` 和 `per_device_train_batch_size: auto` 的 SFT Runtime 从 Accelerate 的 `num_processes` 推导单卡 batch。`vla__pi05_joint_position.yaml` 是 Pi0.5 action-only 基线，显式使用 `context_mix: {none: 1.0}`，固定全局 batch 48，因此 G2/G3/G4/G8 分别物化为 24/16/12/6，optimizer update、epoch 和 cosine 样本进度不随卡数变化。训练轮数或参数精度的实验变体使用 `enactive train --set training.num_train_epochs=...` 或 `--set runtime.parameter_precision=...`。

`training.dataloader_drop_last` 由统一训练 DataLoader 实际执行：默认 `false` 会保留 epoch 尾部，显式设为 `true` 时丢弃不完整的本地 batch。长度分桶等自定义 `batch_sampler` 也会收到同一设置；评估/工具路径可以显式传 `train_drop_last=false` 保留完整样本。

video-ViT 蒸馏入口会实际执行 `gradient_accumulation_steps`、`max_steps/num_train_epochs`、`warmup_ratio/warmup_steps`、scheduler、`save_strategy` 和 `dataloader_drop_last`；它只发布可加载的`policy-step-*` 快照，不保存 optimizer/scheduler resume 状态，因此传入 `resume_from_checkpoint` 会直接报错。

蒸馏与普通训练共用 visual-memory 和 generator 配置解析及 checkpoint 训练加载入口。分组配置中的 `history.num_frames` 会传入 processor；非默认 temporal 模式、注意力偏置和
hold/warmup 日程会完整保留。动作 Horizon 和结构兼容性在载入权重前由模型校验。

Pi0.5 action-only 与 subtask 条件化走同一个 Context Mix/prompt 合同：`none=1.0` 不产生 assistant
label 或 future Token；`cot_fut_gen=1.0` 使用 semantic subtask label 和 FAST future Token，并让 action
generator 在训练/推理都读取该 label。对应 runtime 使用 `vla__pi05_joint_position_cot_fut_gen.yaml`；为复现已有扩展 diagnostics 合同另提供 `vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml`。GPU 数仍只由
Accelerate 选择；文件差异只表达训练语义和诊断预算。
Context Mix 的普通配置只选基础族或 `*_gen` 族，不把两族混在同一训练中；π₀.₅ recipe 中公共字段 `cot`表示 semantic subtask。

真实 CLI 训练会在启动前把覆盖项和自动 batch 全部物化，并将最终 model/data/runtime/accelerate 写入`OUTPUT_DIR/resolved_configs/`。训练和 watchdog 直接读取这些永久文件；同一输出目录再次启动时，任何 resolved
config 差异都会被拒绝，避免恢复过程中静默改变实验合同。

迁移旧运行时，先备份 `resolved_configs/`。把旧 `runtime.yaml` 的 checkpointing 开关移到 `runtime`，核对 Prompt、Model 和 Data 能复现 reader 的实际布局，再删除这两个 reader 字段。按相同方式迁移本次启动用的源配置及 `sources.yaml` 记录的相关 override 路径。旧 Accelerate 快照中等价的生成字段在恢复时自动兼容。

## 训练精度 {#training-precision}

训练 runtime 分别声明计算、加载参数、优化器、梯度归约和发布权重精度：

```yaml
runtime:
  compute_precision: bf16     # fp32 | bf16 | fp16 | fp8
  parameter_precision: bf16   # fp32 | bf16 | fp16; model loading
  optimizer_precision: fp32   # master parameters and Adam moments
  reduction_precision: fp32   # distributed gradient collectives
  export_precision: fp32      # optional uniform portable checkpoint dtype
```

这个例子在 FSDP 下使用 BF16 前向参数、FP32 梯度归约和 FP32 更新主参数，并导出 FP32 权重。改动 `export_precision` 不改变初始化、计算、通信、优化器或精确续训状态；导出转换只作用于保存用的
state dict，不修改训练中的参数。FP32 导出同时提升低精度浮点 buffer，保留整数及专用 FP64 buffer。

| 字段 | 缺省值与作用 |
| --- | --- |
| `compute_precision` | 缺省 FP32；BF16/FP16 使用 autocast 或相同参数类型的原生计算；FP8 需要相应 CUDA 硬件及 Accelerate backend |
| `parameter_precision` | BF16/FP16 计算时缺省跟随计算类型，否则为 FP32；控制初始化加载，不能据此推断优化器主参数或发布权重 dtype |
| `optimizer_precision` | 缺省 FP32；普通/DDP/FSDP 可显式选择与参数相同的原生低精度 AdamW 更新 |
| `reduction_precision` | 缺省跟随 optimizer，通常为 FP32；只声明跨卡梯度归约，不承诺所有中间累积 buffer 的类型 |
| `export_precision` | 省略时沿用参数加载精度及组件覆盖；显式设置时统一发布参数 dtype，覆盖导出的组件 dtype，不改变训练组件设置 |

配置解析、CLI、Trainer 与 checkpoint writer 使用同一合同。预设显式值优先于缺省值。模型算子选择与这些精度轴分开保存。`model.operators.rms_norm` 的 `fp32_rms / torch_eager` 只选择
PaliGemma prefix 非 adaptive RMSNorm 的 FP32 计算实现，输出恢复输入 dtype；不覆盖参数、
optimizer、reduction 或 export 精度。
OpenPI LIBERO H10 的 20 步 CI 使用 `pi05-openpi` 的原生视觉、Flax tanh-GELU 和 Torch SDPA，golden 记录的是 `split` 执行。
RLinf Stage 1 数值对照使用的 `pi05-rlinf` 显式选择 `joint`。自定义 action-flow 配方省略 `model.training_attention_execution` 时沿用初始化 checkpoint 的值，无记录时用 `split`。缓存推理使用 `split`。精确续训时，Trainer 要求训练执行方式与所恢复的优化器状态匹配。该选项不隐式改变 compute/parameter/optimizer/reduction/export精度；支持条件见[模型配置](../architecture/models/layerwise_action_flow.md)。`joint` 根据 rotary adapter 声明的旋转规则和 Q/K 布局能力，自动在兼容时拼接后旋转；两流投影、参数和模块边界保持独立，不改变所选 RoPE 算术或精度。支持 `reference` 和`compiled`；`compiled_static`、不兼容布局，以及 `compiled` 的梯度 checkpoint 路径仍逐流旋转。旧配置或 checkpoint 的 `joint_rotary` 值兼容读取为 `joint`，重新保存只写 `joint`，无需第三种执行选项。`parameter_precision_overrides` 接受模块路径或精确参数/浮点持久 buffer 路径；最长匹配路径生效，因此可在 BF16 模块下保留指定的 FP32 norm/stem/head 岛。普通/DDP 支持，FSDP 当前拒绝组件覆盖，
DeepSpeed 不允许不同于基础参数 dtype 的覆盖。FP32 optimizer 在包装前准备 FP32 主参数，因此 `parameter_precision: bf16` 不表示训练内存里的所有参数都是 BF16。发布 state dict 时，模块级参数覆盖不会顺带降低 FP32/FP64 buffer；只有显式的精确 buffer 路径覆盖允许改变该 buffer 的发布 dtype。FP32 发布仍会提升未单独指定的低精度 buffer，整数状态保持原样。默认加载或 `auto` 通过共享 checkpoint loader 恢复实际存储精度；持久浮点 buffer 从 safetensors原值恢复，避免 FP64/FP32 数据先被低精度构造舍入。非持久 cache 不属于发布状态。
RLT 附加 actor 的导出也记录实际参数和持久 buffer 的精度，不改写源模型或源 checkpoint。目前优化器状态精度的已验证保证针对 AdamW：master 参数及 `m/v` 跟随 `optimizer_precision`，
step 计数不属于该浮点状态合同。其他算法有自己的状态策略，不能从参数 dtype 推断；`transformers_default` 下的 `training.optim: adafactor` 始终以 FP32 维护统计量，因此要求`optimizer_precision: fp32`，配置检查和实际创建入口都会拒绝冲突。`adamw_all_parameters` 实际创建
AdamW，不受被它替代的 `training.optim` 选择影响。可选择其他优化器不代表其状态 dtype 已得到验证，也不表示量化优化器满足上述 AdamW 精度保证。

计算精度控制适合低精度的算子；loss、归一化与其他数值敏感路径可以保留 FP32。激活没有额外的全局 dtype 开关。`training.tf32` 独立控制 FP32 运算的 TF32 策略；严格数值对照应显式设为 `false`。普通/DDP 当前要求 `reduction_precision == optimizer_precision`；不支持的不同归约类型会在启动前拒绝。
FSDP 在加载参数为 FP32 时保持 FP32 前向参数并使用算子 autocast；加载参数为低精度时，前向参数
cast 跟随计算精度。归约独立使用 `reduction_precision`；原生低精度 optimizer 要求计算、加载参数和
optimizer 相同。日志直接读取后端的实际前向参数与归约策略；发布格式不参与这些决策。

Accelerate YAML 只描述拓扑；`mixed_precision` 固定为 `no`，训练入口按 runtime 配置后端。不接受 `training.bf16`、`training.fp16` 或 Accelerate YAML 中另一套精度来源。`runtime.precision`、`parameter_storage_dtype`、`fsdp_reduce_dtype` 已退出正式接口，无兼容别名。主训练、conditioned generator 组件训练和 video-ViT 蒸馏共用解析器；共享计算上下文也覆盖未包装的 teacher。冻结 teacher 不经过主参数提升，FP32 计算时在加载阶段直接物化 FP32 参数。
FSDP2 不安装普通 Accelerator 的 forward 包装，因此不能依赖该包装兑现计算精度。

DeepSpeed 的下表描述 **Enactive 当前集成**，不是整个框架的永久限制；当前锁定版本为 0.18.4：

| 计算 | 加载参数 | optimizer/master | 归约 |
| --- | --- | --- | --- |
| FP32 | FP32 | FP32 | FP32、BF16 或 FP16 |
| BF16 | FP32 | FP32 | FP32；AMP 的逐模块通信机制不能表达统一的低精度归约 |
| FP16 | FP32 | FP32 | 同上；使用可恢复的动态 loss scaler |
| BF16 | BF16 | FP32 | FP32、BF16 或 FP16 |
| FP16 | FP16 | FP32 | FP32、BF16 或 FP16；使用梯度缩放 |
| BF16 | BF16 | BF16 | 原生 BF16 主参数与 Adam 状态，要求 ZeRO 1/2/3；归约可独立选择 |

原生 BF16 optimizer 通过后端的 `bf16_master_weights_and_grads` 和 `bf16_optimizer_states` 同时启用，不在 Enactive 中另写优化器。其他未支持的组合在配置或 engine 创建前拒绝，不静默降级。原生低精度 ZeRO 即使选择 FP32 通信，保留的跨微批次梯度仍可能是低精度；`reduction_precision` 不等于梯度累积精度。AMP + FP32 参数路径则使用 FP32 累积和通信。
FP16 ZeRO 继续使用后端已有的 scaler、溢出检查与优化器分片；同一次更新共享 scale，成功更新后才增长，溢出时所有 rank 一起跳过。scale 与增长计数随原生 optimizer checkpoint 恢复。

完整 policy 与独立 generator component 共用 `VLACoTrainer` 保存和恢复机制，各自保留原产物格式。
manifest 中 `parameter_precision` / `parameter_precision_overrides` 描述实际发布权重；`training_compute_precision`、`training_parameter_precision`、`training_parameter_precision_overrides`、`optimizer_precision`、`reduction_precision` 描述训练合同，恢复前逐项校验，不从旧字段猜测缺失事实。只改变导出精度允许继续精确续训。普通/DDP 在发布转换会改变训练 tensor dtype 时保存 `training_model.safetensors`，包含全部参数和持久 buffer，包括冻结参数；checkpoint 记录是否必须具备该文件。恢复先校验 step、合同、完整键、形状与 dtype，再恢复原值。
FSDP/DeepSpeed 继续从各自原生分片恢复，不增加一套平行训练状态。精确续训文件不进入 portable policy export。

DeepSpeed 至少需要 **0.18.4**：0.18.3 的输出反向 hook 无视 `scale_wrt_gas=False`，在 Trainer 已按梯度累积窗口归一化后再次除以累积次数。0.18.4 包含[上游修复 #7724](https://github.com/deepspeedai/DeepSpeed/pull/7724)，无需在模型 loss 中补偿倍率。相同 compute/parameter/optimizer 配置可以对齐数学目标和精度合同，但不保证 ZeRO2、FSDP1、FSDP2逐位相等：微批次累积、通信归约及除以 world size 的顺序不同。跨后端比较应同时固定初始化、数据顺序、
global batch、实际累积窗口、裁剪、优化器、FP16 scaler 和 TF32 设置；只比较 loss 或同后端续训不足以发现梯度重复缩放。GPU CI 对三种后端的五种公共精度组合检查真实前向 dtype、FP32 master/Adam 状态、导出与恢复，并用独立解析梯度核对 FP32 的累积归一化。

RLinf 是独立的第三方 actor backend。其 runtime 也接受`model.compute_precision`、`model.parameter_precision`、`model.fsdp_reduce_precision` 和`model.optimizer_precision` 四个 owner；Enactive 当前的 RLinf launcher 接线只支持`compute_precision == parameter_precision` 且 `optimizer_precision == parameter_precision` 的组合，不满足时 launcher 会在启动前报错。这是 Enactive actor/rollout 集成的限制，并非 RLinf/FSDP 本身不能分离计算与参数精度。Enactive 配置不接受旧 `model.precision`；只有 launcher 输出给第三方 RLinf 的配置仍包含其所需的 `precision` 字段。需要 FP32 Adam master而参数保持低精度时，请使用统一 `train_enactive.py` 主 Trainer。

`parameter_precision` 同时约束初始化 checkpoint 的真实浮点参数 dtype；`optimizer_precision` 只约束训练时的
optimizer-facing 参数和 Adam 状态，不改变 checkpoint 权重 dtype。训练入口会在 checkpoint 恢复后再次物化该 dtype，并在分布式包装前逐参数校验。因此 runtime 写 BF16、实际仍加载 FP32 参数会直接失败，不能形成名义精度与真实参数精度不同的 checkpoint；optimizer-facing 参数则在创建 optimizer 前再次按 `optimizer_precision` 校验。

Gemma3 action-flow 对齐 OpenDM DM0.5 标准推理的 BF16 mixed 数值对照由一组普通配置共同决定：VLM nested map 将 text attention 设为`eager`，`operators.mot_attention` 设为 `scaled_dot_product / torch_sdpa`，decoder 使用 `split_per_norm`，GELU 设为`flax_tanh / torch_eager`，导入 checkpoint 的共享 generator 将 `flow_matching_padding_mode` 固化为`valid_only`，Runtime 再将 `compute_precision` 与 `parameter_precision` 设为 `bf16`。这些字段分别属于 VLM、Model 和 Runtime owner；它们共同复用唯一的 prefix-KV -> suffix-self-attention 主路径，不需要来源专属 operator contract，也不要从模型文件名或外部来源名推断数值行为。

少数参考训练的组件本来就使用不同参数 dtype 时，可使用来源中立的顶层组件覆盖：

```yaml
runtime:
  compute_precision: bf16
  parameter_precision: fp32
  parameter_precision_overrides:
    understander: bf16
    generator: fp32
```

key 必须是模型现有模块或精确参数/浮点 buffer 路径，value 只接受 `fp32/bf16/fp16`。loader、Trainer 启动校验和 portable
safetensors 保存共同消费同一映射；checkpoint 不保存权重来源，也不靠模型名推断混合 dtype。带组件级覆盖的 checkpoint 先以 FP32 恢复，再直接转换到各组件最终存储 dtype，避免 FP32 覆盖先经过 BF16/FP16而丢失精度；这会增加加载期间的峰值内存。默认推理加载（未传 dtype 或 `auto`）也按 manifest 中的组件覆盖恢复，包括 bridge 等顶层组件；显式加载 dtype 则表示调用方主动选择精度转换。共享同一参数的组件必须声明相同存储 dtype。当前带组件级参数 dtype 的训练支持 DDP；FSDP 会在启动前拒绝组件覆盖，因为 flatten/shard 后无法继续保证逐组件存储 dtype与逐步参考轨迹一致。DeepSpeed 要求所有组件与基础 `parameter_precision` 一致，也会拒绝上述混合 dtype 配置。`vla__joint_attention_dit_posttrain.yaml` 使用上述 BF16 understander + FP32 generator合同和 `ddp_g2.yaml`，同时复现 AdamW、constant scheduler、clip、两卡 global batch 128 与随机 seed。官方
YAML 虽写 `warmup_steps=1000`，但 `constant` scheduler 实际忽略该字段；Enactive 保留同一字段和值，也保持首步即完整 LR 的真实行为。

公开加载入口省略 `dtype` 或指定 `auto` 时，统一 BF16 checkpoint 的参数会以 BF16 恢复。没有精度声明的旧 checkpoint 按 safetensors 中各参数的实际 dtype 恢复。持久浮点 buffer 也从权重文件恢复原值，包括 FP64 统计量。

需要与官方 OpenPI JAX 参数轨迹或 checkpoint 严格对齐时，显式配置 `parameter_precision: fp32`。此时模型按
FP32 加载；未显式更改 `export_precision` 时，标准 checkpoint 也保存为 FP32；`compute_precision: bf16` 仍表示前向/反向使用 BF16 mixed
precision。当前默认环境没有安装 FP8 backend；选择 `fp8` 会在训练开始前明确失败，不会静默退回 BF16。

Pi0.5 的算子由 `model.operators` 保存。`gelu` 选择逐步 Flax tanh、PyTorch tanh 或 PyTorch erf；`glu` 的 `torch_eager` 和 `torch_compile` 分别逐步执行或编译所选激活与 up 分支的乘法。`pi05` 和 `pi05-video-vit` 为 GLU 选择 `activation_product / triton_fused`。
SigLIP 非门控 MLP 只使用 GELU 选择。完整取值和迁移命令见[算子配置](../configuration/index.md#operator-field-naming)。前向过程直接读取当前 autocast 状态，不存在数据 builder 或训练器事后调用的
dtype/数学 setter。runtime 的 `compute_precision` 只建立 autocast；`libero_joint_action` 或其他 data adapter不得改变模型算子。

需要保存部署参数时可传 `--inference-runtime <path>`，其中 `compute_precision` 选择 autocast，`compile_mode` 选择推理编译模式：

```yaml
inference:
  compute_precision: bf16
```

inference runtime 的 `compute_precision` 控制 autocast；模型参数 dtype 由 checkpoint 的 `config.json` 和权重及 manifest 的组件覆盖决定，加载时不允许 inference runtime 覆盖。推理的 `fp32` 关闭 autocast，并在执行前要求参数为 FP32、没有 BF16/FP16 浮点 buffer。低精度 checkpoint 会明确报错，不自动提升权重；应选择匹配的低精度计算，或使用 FP32 导出的 checkpoint。参数和算子 dtype 不等于 TF32 内部乘法策略；严格对照还需要固定 CUDA backend 的 TF32 设置。它不得选择 simulator、benchmark、client transport 或模型输入；外部 wire schema 在 client 边界转成
canonical HTTP observation，模型输入合同由 checkpoint 对应的 `enactive/modeling/models/<family>/runtime.py`提供。checkpoint manifest 的 `runtime.online_policy_contract` 声明 `navigation` 或 `manipulation` 任务
handler；它来自训练配置的 `artifact.online_policy_contract`，不进入模型 `config.json`，也不由 Prompt名称或是否传 precision YAML 隐式推断。公共入口始终是`python -m enactive.runtime.inference.server`。磁盘 checkpoint 的序列化 dtype 和内存参数 dtype 都不由推理配置改写。

官方 Pi0.5 训练还在 runtime 显式设置 `expected_global_batch_size: 256`、`optimizer_contract: adamw_all_parameters` 和 `enable_ddp_gradient_as_bucket_view: true`。这些字段不放进 data config；换数据集不会静默改变 optimizer 或 DDP 行为。

`optimizer_contract` 是模型无关的训练策略：默认 `transformers_default` 复用 Transformers Trainer 的参数分组，`adamw_all_parameters` 对所有可训练参数使用单一 AdamW group。scheduler 由`training.lr_scheduler_type` 唯一选择，`training.warmup_steps` 和可选的`training.lr_scheduler_kwargs` 提供参数；optimizer contract 不得覆盖 scheduler。joint-position runtime使用 `cosine`，warmup 后从峰值衰减；OpenPI 对齐 runtime 使用 `warmup_stable_decay`，显式复现官方`peak_lr == decay_lr` 的首步非零 warmup 和恒定阶段。

多机 / 多阶段（init export、主训练、resume、watchdog）的完整启动命令见 [distributed.md](./distributed.md)。当前推荐 FSDP HSDP，2 节点 × 8 A100 sustained 2.27 s/it。

`context_mix`、Loss 权重、batch size、resume、日志间隔都属于训练 runtime。模型 `config.json` 只保存加载模型和推理必须知道的结构参数。训练式 RTC 是一个有意的例外：用户仍只在 runtime 选择 `rtc_training_max_delay_steps`，训练组装会把解析后的值固化到 generator config，使部署能判断 checkpoint 是否学过动作前缀条件；model/data YAML 不重复该字段。training-free RTC 是推理期 `--rtc-strategy`，不读取训练 runtime。

state 输入位置和 visual memory 是模型接口，属于 model config，不属于 train runtime。当前常用 Qwen3-VL action-flow model config：

| 文件 | 说明 |
|------|------|
| `scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml` | 原生视觉基线：`state_input_mode=gen`，`visual_memory.type=native` |
| `scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_und_state.yaml` | und-state 消融：`state_input_mode=und`，`visual_memory.type=native` |
| `scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_und_state.yaml` | 视频视觉记忆 und-state 消融：`state_input_mode=und`，`visual_memory.type=video_vit` |
| `scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml` | 当前 video_vit 导航主线：`state_input_mode=gen`，`visual_memory.type=video_vit`，`visual_memory.temporal_attn_mode=joint_causal_replace` |

这些字段会保存进模型 `config.json`，eval 会从 checkpoint 自动读取：

| 字段 | 默认 | 说明 |
|------|------|------|
| `state_input_mode` | `gen` | 公共 state 输入位置契约：`gen` 是连续 generator-side state / 默认不注入 und-state 文本，`und` 是离散 state 文本，`both` 同时启用两侧输入 |
| `visual_memory.type` | `native` | understander 视觉特征路径：`native` 保持当前 VLM backend 原生 image/video 路径；`video_vit` 对视频输入增加跨帧 temporal attention。layerwise 的 action-flow 与带 ViT 的 video-action-flow 都通过公共 adapter 接入；`understander_vit_enabled=false` 的 video-action-flow 不能开启 `video_vit` |

选择 `visual_memory.type: video_vit` 后，可以在同一分组配置以下字段。

| 字段 | 默认 | 说明 |
|------|------|------|
| `temporal_attention_every` | `4` | 每隔多少个 ViT block 插入一次 temporal attention |
| `temporal_causal` | `true` | temporal attention 是否只看历史帧和当前帧 |
| `temporal_attn_mode` | `joint_causal_replace` | attention 检索范围与替代结构；保留 `same_patch`、`joint_causal`、`joint_causal_replace` 三个既有值 |
| `temporal_weight_sharing` | `independent` | temporal attention/norm 使用独立参数，或通过 `shared` 复用原空间参数 |
| `temporal_placement` | `after_spatial` | residual temporal attention 在空间 block 之后或 `before_spatial` 之前执行；替代模式拒绝 `before_spatial` |
| `pose_dim` | `4` | 既有 pose projection 输入维度；`0` 关闭，shared / independent 均可独立选择 |
| `output_mode` | `current_only` | ViT 看完整视频，LLM 每路图像只接收当前帧 visual tokens |
| `history` | 未设置 | `num_frames`、`sampling` 和 `views` 写入 checkpoint 的 `visual_memory.history` |

多视角 joint-position 历史沿用现有 model preset，通过 `--set model.visual_memory=...` 或 Model
YAML 配置，当前完整输入链路要求 layerwise action-flow 和 sequence-shaped 视觉 host，不新增单独的训练入口或 runtime。`same_patch + shared + before_spatial` 加 `pose_dim: 0` 表达来源分支的共享参数、无 pose
projection 组合。各选择互不隐式改写，history 也不选择 attention 结构。历史状态投影与 token 路径已移除；当前 state 输入保留。省略 history 保持此前输入链路。数据和在线输入按相同物理时间间隔采样；在线只能选择已经收到的观测，不能把 chunk 请求频率当作相机帧率。

train runtime 只保留 prompt、summary、context mix、loss、batch、保存间隔等训练策略。例如已有导航 10 帧
video_vit und-state 训练继续使用：

```bash
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_und_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__video_vit10_und_state_nosummary.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
bash scripts/entrypoints/train/train_enactive.sh
```

更多 `state_input_mode=und` 的输入语义见 [state_input.md](../architecture/state_input.md)；attention拓扑、history 配置、processor 与 eval 对齐的唯一说明见 [visual_memory.md](../architecture/visual_memory.md)。

`scripts/configs/runtime/accelerate/` 下的文件只描述 launch 拓扑和非模型 FSDP 行为变体。使用 FSDP 时，`TRANSFORMER_BASED_WRAP` 和 `fsdp_transformer_layer_cls_to_wrap` 由训练入口根据
Model config 物化到 `resolved_configs/accelerate.yaml`，source accelerate 文件不写模型结构：

| 片段 | 示例 | 含义 |
|---|---|---|
| 策略前缀 | `fsdp_hsdp` | `fsdp_hsdp / fsdp_full_shard / ds_zero2 / ddp` |
| `g<N>` | `g16` | 总 GPU 进程数，即 `NUM_NODES × NUM_GPUS_PER_NODE` |
| 后缀 | `_multinode` | 多机 launch 配置 |

多机配置额外带 `_multinode`，例如 `fsdp_hsdp_g16_multinode.yaml`、`ds_zero2_g16_multinode.yaml`。batch、gradient accumulation、clip 和 precision 不进入 launch文件名或具体值。启动器在生成的 DeepSpeed 配置中填入 `auto`，Trainer 从 Runtime 解析实际值。**首选`fsdp_hsdp_*`**（cross-rank consistency 由 FSDP 保证，无需 manual sync 兜底）；ZeRO-2 / DDP仅在 FSDP 不可用时作 fallback。

ZeRO-2 多机预设 `ds-zero2-g16-multinode` 和 `ds-zero2-g24-multinode` 分别对应
2 × 8 和 3 × 8 进程；简写为 `g16`、`g24`。两者的 DeepSpeed 策略相同，只在`num_machines`、`num_processes` 上不同；24 卡配置不表示独立的显存优化策略。
CLI 按 GPU 数选择 ZeRO-2 拓扑时会使用这些预设；直接运行 shell 时按`ds_zero2_g<N>_multinode.yaml` 查找。启动的节点数和总进程数必须与 YAML 一致。使用自动 batch 的 Runtime 时，`expected_global_batch_size` 还须能被总进程数与梯度累积步数的乘积整除；需要调整时使用 `--set runtime.expected_global_batch_size=...`，不修改 Accelerate 配置。

## Checkpoint 与输入预算

训练 runtime 可以要求每个周期 checkpoint 在精确续训状态之外，同时导出可由标准模型 loader 直接读取的
portable safetensors：

```yaml
runtime:
  checkpoint_export_safetensors: true
  checkpoint_export_max_shard_size: 5GB
```

FSDP 用 DCP、分片 optimizer state、scheduler 和 RNG 恢复训练。Portable safetensors 服务于模型加载、评估和部署。所有 rank 参与 full-state gather，global rank 0 发布权重，并把同一份 `config.json` 同步给各节点的写入进程。
权重 dtype 遵循 `runtime.export_precision`，省略时沿用参数精度及覆盖。导出会校验参数名和数量，配置读写失败时所有 rank 会收到写入错误并停止本次 checkpoint 发布。

DeepSpeed ZeRO-2 的 node-local checkpoint 不使用 DDP/FSDP checksum marker。多节点且`save_on_each_node=true` 时，每台机器的 local writer 会补齐本地 `latest`，并只验证本节点的 optimizer
rank shards 与全局 DP/MP 拓扑一致；watchdog 协调所有节点选择同名 `checkpoint-N`，但不会把`global_stepN` 目录 rsync 成跨节点 union。普通 `checkpoint` 严格校验仍要求单目录拥有完整 DeepSpeed
rank shards。

混合视觉/语言数据还可以在 processor 之后应用两层输入预算：

```yaml
runtime:
  long_sample_policy: drop
  long_sample_max_tokens: 200000
  long_sample_max_image_grid_tokens: 0

  batch_memory_budget_policy: drop
  batch_memory_budget_max_cost: 0
  batch_memory_budget_max_padded_input_tokens: 700
  batch_memory_budget_min_samples: 1
  batch_memory_budget_min_action_samples: 0
  batch_memory_budget_allow_action_drop: false
```

- `long_sample_*` 检查单个样本 processor 输出的文本和 image-grid 长度。
- `batch_memory_budget_*` 检查组合后的 local batch cost 和最大 padding 长度。
- `drop` 会删除允许删除的异常样本并继续当前 microbatch；它不是无条件忽略错误。若整批样本都超长、删除后
  仍违反预算，或只剩受保护的 action 样本仍超限，会明确失败，避免静默改变 action 监督或直接随机 OOM。
- `batch_memory_budget_allow_action_drop: false` 表示只允许删除 LM-only/VQA 样本；需要允许删除 action 样本时，
  必须同时设置可审计的 `batch_memory_budget_min_action_samples` 下限。
- `0` 表示关闭对应数值上限。只设置 policy 但两个 batch 上限都为 `0` 时，batch budget 不生效。

详细 cost 公式、JSONL 位置和诊断指标见[训练诊断](diagnostics.md#batch-memory-budget)。梯度裁剪仍由`training.max_grad_norm` 唯一控制，不属于 Model、Data 或 Accelerate。

## 训练起点

新训练用 `enactive train MODEL DATA --runtime RUNTIME --init /path/to/policy` 选择完整策略。精确续训用 `--resume /path/to/checkpoint-N`，从该目录恢复训练状态。两个参数互斥。只有组件权重时，先制作完整策略，再用训练命令加载。例如：

```bash
enactive ckpt export-init MODEL DATA --runtime RUNTIME --vlm-path /models/paligemma-3b-pt-224 --output /runs/pi05-init
```

Model YAML 声明结构、VLM 规格与算子。提交端和训练进程使用同一套 CPU 检查，核对权重分片、模型结构和 Data Horizon。

Pi0.5 LIBERO 的文本 tokenizer 来源只允许在显式 OpenPI checkpoint 转换命令中提供；训练 model YAML不保存该路径。转换结果必须自带 `policy_tokenizer.model`，训练不会从数据目录或源码配置补齐。`artifact:` 位于 runtime YAML，`online_policy_contract` 会进入 manifest，供统一在线 server 路由。

## 上下文混合模式（Context Mix） {#context-mix}

`context_mix` 是训练/推理 runtime 参数，定义 batch 中有哪些 prompt、assistant label、future action token，以及 action generator 是否读取当前 assistant label。它不是模型结构字段；具体能力由 `EnactiveBase`
capability 声明决定。

| 模式 | Assistant label | Future Token | Generator 读取当前 label | Action loss | 推理生成 label |
|------|-----------------|--------------|--------------------------|-------------|----------------|
| `cot_only` | CoT / summary | 否 | 否 | 关闭 | 是 |
| `cot_fut` | CoT / summary | 是 | 否 | 保留 | 是 |
| `fut_only` | summary only，如启用 | 是 | 否 | 保留 | 否 |
| `none` | summary only，如启用 | 否 | 否 | 保留 | 否 |
| `cot_only_gen` | 与 `cot_only` 相同 | 否 | 是 | 关闭 | 是 |
| `cot_fut_gen` | 与 `cot_fut` 相同 | 是 | 是 | 保留 | 是 |
| `fut_only_gen` | 与 `fut_only` 相同 | 是 | 是 | 保留 | 是 |

所有行使用相同的图像、hist action 和指令 Prompt。三个 `*_gen` 模式分别复用基础模式的 Prompt、label、
future Token 和 action mask；唯一语义变化是 generator visibility。训练时 generator 读取 GT label，推理时先由 understander 生成对应 label，再将生成序列交给 generator。

推荐写成字典或字符串比例：

```yaml
context_mix:
  cot_only: 0.15
  cot_fut: 0.35
  fut_only: 0.35
  none: 0.15
```

这取代旧的单一 `context_mode`。`full_cot_hist_act` 不是模型类型，而是若干 context 子模式的混合策略。

`none=1.0` 是 instruction/action-only 训练，不需要 assistant label、future action token 或 FAST/BPE
action tokenizer；它仍通过 Context Mix 记录为 mode 3，诊断中会显示为 `none`。`cot_fut` / `fut_only`及其 `*_gen` 变体会追加 future action token，只能用于声明支持 action context
tokens 的模型。基础模式当前由 layerwise action-flow 和 video-action-flow 支持；conditioned/generator 默认不支持。`*_gen` 还要求模型具备从训练 GT label 到推理生成 label 的端到端 conditioning 路径，当前仅 layerwise action-flow 声明支持。配置校验和训练入口都会 fail fast。`cot_only` / `none` 仍可作为普通 LM/text 或 prompt-only batch 语义复用。

`enable_knowledge_insulation` 是公共 runtime 开关：支持该 capability 的模型会让 action/video denoise loss 使用隔离的 understander KV cache，从而不把 denoise loss 反传进 understander；hybrid decoder 中属于 generator 的 condition K/V projection 仍接收 action 梯度，LM/COT loss 也仍可训练 understander。这个梯度边界与当前 microbatch 是否存在 LM label 无关，纯 `none` / action-only batch 也必须使用隔离 cache。共享 trainer 会为 KI 的 plain DDP 训练自动启用 unused-parameter detection，避免 action-only microbatch 等待 understander 梯度；FSDP 和 DeepSpeed 不使用该 DDP 参数。当前 layerwise 的 action-flow 和 video-action-flow 支持该开关，不支持的模型在开启时会直接报错。

Layerwise 的两个生成核心都支持可选的离散动作分类头。用 Model 的`discrete_action_classifier_enabled` 开启分类头，用 `runtime.discrete_action_classifier_loss_weight` 设置辅助
CE 权重。启用时权重默认为 `0.3`，与仓库原分类头预设一致。已有自定义 Model YAML 中的权重应移到 Runtime。如果自定义配方依赖过去的隐式权重 `0.1`，请在 Runtime 中显式填写 `0.1`。启用分类头后，训练和离线评估会向支持该标签的数据适配器请求 `discrete_action_target`，用于辅助 loss 或评估指标。

`num_samples`、`smooth_sigma`、`chunk_ensemble`、`act_lambda` 属于推理采样后处理参数，不写进模型结构 config。支持该 capability 的模型会通过 `filter_generator_sampling_kwargs(...)` 接收这些参数；默认值不改变单次 generator 推理。

## 训练期实时分块（Trained RTC） {#trained-rtc}

Real-Time Chunking（RTC）的训练入口只有一个：

```yaml
runtime:
  rtc_training_max_delay_steps: 10
```

`0` 是源码和普通 runtime 的默认值，表示不做动作前缀条件化；`D>0` 时从 `[0, D]` 均匀采样。前缀 action 保持干净（逐 action timestep 为 `0`），flow-matching loss 和平滑/absolute 辅助项只监督后缀；episode 尾部会把前缀限制到`valid_steps - 1`，保证至少一个有效后缀。必须满足 `D < action_horizon`。它直接消费 Data 已产生的 canonical
action target，不按数据集、navigation/manipulation 或 robot 名称选择路径。训练值随 checkpoint 保存，推理配置自定义 `--inference-runtime <path>` 只控制推理计算精度和编译模式。支持 RTC 的 flow generator 会从逐样本训练 RNG key 派生
prefix draw，因此改变 rank、worker、world size 或 local batch 分组不会改变该样本的 RTC mask；action-flow 的 noise/time也使用同一 key 的独立 domain。

π₀.₅ 关节训练的 `cot_fut_gen=100%` diagnostics 配方继续使用`scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml`；需要 trained RTC 时在本次命令增加`--set runtime.rtc_training_max_delay_steps=10`。conditioned `conditioned_action_core=joint_attention_dit` 的官方数学合同 runtime 使用 `D=7`；外部配置中的 exclusive `max_delay=8` 转换为 checkpoint 的最大合法前缀 7。`cross_attention_dit` action core 不支持该能力并在训练加载时拒绝正数。两种支持结构都不需要 RTC 专属 data adapter；是否在线异步还要由 handler 和
backend capability 决定。RTC 与 Context Mix 正交：前者条件化已承诺的连续 action prefix，后者控制
subtask/CoT 与 future Token label 的可见性；不要为 RTC 新建一套 prompt 或 data adapter。

复现历史 H50 action-only、uniform `D=5` 的 π₀.₅ RTC 训练时，选用 `pi05-openpi` 和`scripts/configs/runtime/vla__pi05_joint_position.yaml`。在 `enactive train` 传入`--set 'model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}'`、`--set model.training_attention_execution=split` 和 `--set runtime.rtc_training_max_delay_steps=5`。
H50 常规训练可在 Model 位置选择 `pi05`，使用原生视觉、Torch SDPA 和 PyTorch tanh-GELU。RTC 前缀长度由 Runtime 独立选择。早期 checkpoint 旧字段只通过 `tools/checkpoint/migrate_artifact_schema.py` 显式迁移，不进入模型加载主链。

实现采用 [Training-Time Action Conditioning](https://arxiv.org/html/2512.05964v2) 的干净前缀训练，并在部署侧采用 [Real-Time Chunking](https://arxiv.org/html/2506.07339) 的推理/执行重叠。trained-prefix RTC 使用 `rtc_training_max_delay_steps` 学到的前缀条件化；training-free RTC 使用 Client/Eval 的 `--rtc-strategy training-free`，在 PI denoise loop 内对同一个 encoded committed prefix 做 endpoint guidance，不要求 checkpoint 学过 prefix。

High-policy 文本训练使用 `scripts/configs/runtime/vla__high_policy_qwen_native_lm_only.yaml`：

- `context_mix.cot_only: 1.0`：所有样本只监督 assistant 文本，不追加 future action token。
- `objectives.action: 0`、`objectives.language.target: high_policy_text`：collator 显式清零 action mask，并从 `training_targets.high_policy_text` 选择 assistant label；模型仍可在同一次 forward 中计算 LM loss。
- 数据使用 `adapter: habitat_discrete_pose`。同一 adapter 始终保留 physical action，并提供可选 high-policy target；数据 YAML 不选择 loss。assistant label 形如 `ENACTIVE_INSTRUCTION: ...\nHIGH_STATE: ...`，prompt 通过 `cot_summary_context` 注入上一帧 `HIGH_STATE`，下游给 Enactive low_policy 时只取 `ENACTIVE_INSTRUCTION` 行。
- `sub_tasks.range` 按半开区间 `[start, end)` 处理，progress 用 `(step-start+1)/(end-start)`。跨段首帧的 context 来自真实上一帧，因此会覆盖「上一段 stop_ready=true → 下一段 early」的训练分布。只有最终 stage 的 `stop_ready` 会输出 low-policy `Stop...`，中间 stage 只输出 transition/prepare 文案。

## Prompt 与 Summary

prompt 文件位于 `scripts/configs/prompts/`。训练和评估必须使用同一套 prompt/token 约定。

| 文件 | 说明 |
|------|------|
| `cot_summary_4img.py` | 当前 summary 训练常用 prompt，含 `<summary>` token 语义 |
| `cot_4img.py` | 无 summary 的 4 图 CoT prompt |
| `cot_8img.py` | 8 图 prompt，显存更高 |
| `archived_cot_*.py` | archived `<think>` 坐标文本风格 |
| `nothink_directional_cm_*.py` | 无 CoT、方向词加厘米格式的快速评估/消融 prompt |

有 Model `visual_memory.history` 时，时间点数只读取 `history.num_frames`，不会被 prompt 的图像槽位数或旧 `UNDERSTANDER_MEMORY_SIZE` 覆盖。完全未配置 history 的旧输入保留 prompt fallback；新配置直接在
Model 声明历史合同，Prompt 只排列当前媒体与上下文。

新增 prompt 的统一 `format_user_text()` 合同、layout 与 hist token 的关系、`COORDINATE_REGEX` 的用途见 [Prompt 与上下文](../action_context/prompt.md)。

## Resume 与输出

| 参数 | 说明 |
|------|------|
| `OUTPUT_DIR` | 本次训练的完整输出目录；CLI 通过 `--output` 设置，直接运行 shell 时通过此环境变量设置 |
| `RESUME_CHECKPOINT` | 从指定 checkpoint 恢复 |
| `IGNORE_DATA_SKIP` | 默认 false；resume 时跳过已消费 batch，保持数据进度连续 |
| `SAVE_STEPS` | checkpoint 保存频率 |
| `LOGGING_STEPS` | 日志打印频率 |

单机 policy 训练未指定输出目录时，在 `<repo>/output/<model>_<runtime>_<timestamp>` 下创建本次运行目录。更换磁盘或父目录时直接指定完整路径，例如 `enactive train ... --output /scratch/enactive/run-001`。多节点训练必须在每个节点显式设置 `--output`（或直接运行 shell 时的 `OUTPUT_DIR`）。

每个 checkpoint 应包含模型权重、模型 `config.json`、`checkpoint_manifest.json`、所需 tokenizer/processor文件，以及 `vla_metadata.json` 等数据 metadata。Pi0.5 物理输入 checkpoint 还必须包含`policy_tokenizer.model`，不能在部署时回读源码 YAML 的初始化路径。

默认恢复时，sharded 轨迹和 `IterableMixtureDataset` 沿原调度推进已消费前缀的轨迹引用或 map-style 索引（包括 VQA 和 DAgger replay）。
Trainer 仍跳过原批次数，前缀无需读取或变换样本，也不运行实际 collator。混合流中有前缀要跳过的 worker 约每 10 秒报告已推进的样本数和预计剩余时间，并报告完成。
混合流中的 iterable 子组件必须支持引用级遍历和 worker 样本计数，否则恢复非空前缀时会报错。

独立的 map-style 数据集沿用 Trainer 的常规跳过流程。该优化只影响已消费的数据前缀，checkpoint 读取及 optimizer、scheduler 恢复沿用原流程。
精确恢复数据位置时须保留采样设置和训练拓扑。

## Watchdog 断点续训

`scripts/entrypoints/train/watchdog_train.sh` 是 `scripts/entrypoints/train/train_enactive.sh` 的后台守护脚本。它监控一个固定 `OUTPUT_DIR`：

- 如果训练进程还在，按 `CHECK_INTERVAL` 等待。
- 首次允许从零启动；首个完整 checkpoint 前最多自动从零重试 1 次，再失败就熔断退出。
- 一旦出现完整 checkpoint，后续只选择最新的完整 checkpoint，并把它作为 `RESUME_CHECKPOINT` 传给 `train_enactive.sh`；不会退回从零启动。
- 同一 `OUTPUT_DIR` 只允许一个 watchdog 持有锁，避免并发守护绕过重试计数。
- watchdog 验证 `OUTPUT_DIR/training_complete.json` 与最终策略的 manifest 和 Trainer 状态一致后退出。

示例：

```bash
cd <repo>

OUTPUT_DIR=<repo>/output/<train_name> \
MODEL_CONFIG_FILE=<repo>/scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=<repo>/scripts/configs/runtime/vla__summary_context.yaml \
DATASET_CONFIG_FILE=<repo>/scripts/configs/data/gr00t__ce_r2r_rxr__h32.yaml \
TMUX_SESSION=run \
TMUX_WINDOW=run \
nohup bash scripts/entrypoints/train/watchdog_train.sh \
  > <repo>/output/<train_name>/watchdog.log 2>&1 &
```

训练命令会被发送到 `tmux` 的目标 window。`TMUX_SESSION` 或 `TMUX_WINDOW` 不存在时，watchdog 会自动创建。
设置 `WANDB_API_KEY` 时，训练启动命令从一次性私有文件读取它，将其导出给训练进程并删除该文件。

## 常用启动

```bash
cd <repo>
./scripts/entrypoints/train/train_enactive.sh
```

```bash
cd <repo>
MODEL_CONFIG_FILE=scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__conditioned_cot_only.yaml \
./scripts/entrypoints/train/train_enactive.sh
```

```bash
cd <repo>
DATASET_PATHS="<dataset-a> <dataset-b>" \
./scripts/entrypoints/train/train_conditioned_generator.sh
```

Data `understander_sampling` 已删除；Model `visual_memory.history` 是时间历史帧数、采样和视角的唯一入口。内部 reader 的 `understander_memory_size` 由 Model history 投影，不作为第二个用户配置入口或 checkpoint 历史源。
