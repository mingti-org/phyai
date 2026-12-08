# 分布式训练

端到端训练统一使用 `scripts/entrypoints/train/train_enactive.sh`。单机、多机与架构的区别都由环境变量和 YAML 决定，不需要换训练入口。

**当前推荐拓扑（2 节点 × 8 GPU）**是 FSDP HYBRID_SHARD_ZERO2。通用配置使用`fsdp_hsdp_g16_multinode.yaml`；OpenPI pi0.5 推荐使用`fsdp_hsdp_g16_limit_all_gathers_multinode.yaml`（preset `fsdp-limit-all-gathers-g16`）。计算精度由 runtime选择，FSDP auto-wrap class 由训练入口根据 Model config 物化到 `resolved_configs/accelerate.yaml`。带 `parameter_ema_decay` 的 pi0.5 runtime 不允许回退到 DeepSpeed；配置校验会在启动前拒绝该组合。

## 配置文件

| 配置 | 作用 |
|------|------|
| `MODEL_CONFIG_FILE` | 选择模型结构，默认 layerwise action-flow 使用 `scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml`，conditioned 用 `scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml` |
| `TRAIN_RUNTIME_CONFIG_FILE` | 选择训练 runtime，例如 `vla__navigation_fut70_none30.yaml` 或 `vla__conditioned_cot_only.yaml` |
| `DATASET_CONFIG_FILE` | 用 `adapter + path` 选择数据来源和物理 sample 语义 |
| `ACCELERATE_CONFIG` | 必填（多机）；选择并行拓扑 — FSDP HSDP / ZeRO-2 / DDP |

`scripts/configs/runtime/accelerate/` 下的 launch runtime 文件名描述具体拓扑：

| 文件名片段 | 含义 | 示例 |
|---|---|---|
| 策略前缀 | `fsdp_hsdp / ds_zero2 / ddp` | `fsdp_hsdp` |
| `g<N>` | 总 GPU 进程数，即 `NUM_NODES × NUM_GPUS_PER_NODE` | `g16` |
| `_multinode` | 多机 launch 配置 | `fsdp_hsdp_g16_multinode.yaml` |

其他有效示例包括 `fsdp_hsdp_g16_limit_all_gathers_multinode.yaml`、`ds_zero2_g16_multinode.yaml` 和`ddp_g16_multinode.yaml`。launch 配置不声明 batch、gradient accumulation、clip、precision 或模型层 wrap class；这些值分别由 runtime 和 model-derived materialization 拥有。

编辑拓扑时保留后端、进程数、节点数、rendezvous 策略和实际使用的 FSDP/ZeRO 选项。统一启动器生成`LOCAL_MACHINE` 和 `mixed_precision: 'no'`，由 Runtime 设置训练精度。旧拓扑中的 `fp16`、`mixed_precision`、`machine_rank`、`main_process_ip`、`main_process_port`、`gpu_ids` 及 TPU 占位项应删除。节点和设备选择使用下表中的启动参数。FSDP wrap 字段的两种拼写都从 Model 解析，梯度检查点使用[`runtime.use_gradient_checkpointing`](./runtime.md#gradient-checkpointing)。
FP8 通过 `runtime.compute_precision` 启用并使用后端默认参数。Accelerate 只在 launch 自己启用 FP8 时转发 `fp8_config`，因此该 map 不属于源拓扑。

现有 `fsdp-limit-all-gathers-*` preset 保留其名称，使用 `fsdp_use_orig_params: true` 以支持参数 EMA。`fsdp_limit_all_gathers` 由 Accelerate 插件取默认值 `true`，从旧拓扑删除该字段。

`ddp_g2.yaml` 是单机两卡普通 DDP。需要为不同顶层组件保存不同参数 dtype 的 reference-aligned 训练使用
DDP；当前 FSDP 会明确拒绝 `runtime.parameter_precision_overrides`，避免 flatten 后丢失逐组件 dtype 合同。
DeepSpeed 也要求模型参数 dtype 统一，组件覆盖不能指定与基础 `parameter_precision` 不同的值。

切换并行策略只需要换 `ACCELERATE_CONFIG`；`scripts/entrypoints/train/train_enactive.sh` 不需要改。

SFT 的 `training.per_device_train_batch_size` 和 `training.gradient_accumulation_steps` 都属于 Trainer 执行参数。
设为自动 batch 时，CLI 用 `runtime.expected_global_batch_size` 除以进程数和梯度累积步数。例如全局 batch 为 8、进程数为 2、梯度累积为 4 时，每设备 batch 为 1。执行参数写进 `runtime` 段会在配置解析时报出正确位置。
已有配方中的 `training.memory_step` 和 `training.goal_step` 保留原有的数据采样含义。

## 环境变量

| 变量 | 说明 |
|------|------|
| `NUM_NODES` | 机器数，单机默认 `1` |
| `NODE_RANK` | 当前机器 rank；多机必须显式设置，主节点 `0` |
| `NUM_GPUS_PER_NODE` | 每台机器 GPU 数；多机必须显式设置，当前 Accelerate/FSDP 拓扑要求各节点相同 |
| `MAIN_NODE_IP` | rank 0 的可达 hostname、IPv4 或 IPv6 地址；多机必须显式设置 |
| `MASTER_PORT` / `MAIN_NODE_PORT` | 所有节点相同的通信端口；多机必须显式设置 |
| `ENACTIVE_PREFLIGHT_PORT` | NCCL 初始化前交换合同的 TCP 端口；默认取 `MASTER_PORT + 1`（65535 时取 65534），防火墙需放行 |
| `CUDA_VISIBLE_DEVICES` | 当前机器可见 GPU |
| `OUTPUT_DIR` | 当前节点的本地训练输出目录；多机必须在每个节点显式设置，路径可以不同 |
| `RESUME_CHECKPOINT` | 当前节点的本地 checkpoint 路径；各节点路径可以不同，但必须指向同名 `checkpoint-N` |
| `ENACTIVE_NCCL_TRANSPORT` | `auto`（默认）按本机链路探测，`tcp` 在所有节点禁用 RDMA |
| `WANDB_MODE` | 多机集群通常 `offline`，跑完用 `wandb sync` 上传 |

总 GPU 进程数为 `NUM_NODES * NUM_GPUS_PER_NODE`，需要和 accelerate config 里的 `num_processes` 一致；`num_machines` 也必须等于 `NUM_NODES`。当前 Accelerate/FSDP launch 不能表达各节点 GPU 数不同的拓扑，各节点必须声明相同的 `NUM_GPUS_PER_NODE`。物理 GPU 数不同时，以较小节点为准，并在较大节点用`CUDA_VISIBLE_DEVICES` 或 CLI `--cuda` 选择相同数量的参与设备；本机可见设备少于声明值时启动器会立即拒绝。

NCCL process group 初始化前，各 rank 会通过独立 TCP preflight 核对 Git revision、训练源码、四份解析配置、
PyTorch/Accelerate/CUDA/NCCL 版本、rendezvous 值、恢复 checkpoint 名称、网络 fabric 和进程拓扑。每个节点的 hostname、配置文件绝对路径、`OUTPUT_DIR`、网卡名和 HCA 名是本地属性，不要求字符串相同；同一节点内的各进程必须看到一致的本地属性。任何全局合同差异都会让全部 rank 同步失败，避免以 NCCL hang 或周期性 GPU 空转的形式暴露。

`auto` 网络探测先按到 rank 0 地址的路由选择 socket interface，再枚举本机所有 HCA 的所有 Active 端口，兼容 InfiniBand 和 Ethernet link layer 的 RoCE。它选择本机最高速率的一组端口，不假设 HCA 名、端口号、
100/200/400Gb 速率或 rail 数在节点间一致。节点间仍需使用可互通的 fabric；自动探测发现 InfiniBand、
RoCE 或无 RDMA 的类型不一致时，preflight 会拒绝启动。此时所有节点都显式设置`ENACTIVE_NCCL_TRANSPORT=tcp`；不能让一部分节点强制 TCP、另一部分节点强制 RDMA。

## DeepSpeed 配置核对 {#deepspeed-effective-config}

统一 launcher 将生成的 `resolved_configs/accelerate.yaml` 传给 `accelerate --config_file` 与训练入口的`--accelerate_config_path`。ZeRO overlap、bucket、contiguous buffer 和 throughput timer由该 YAML 唯一声明；训练 runtime 继续拥有 batch、梯度累积、裁剪与精度。从源 `deepspeed_config` 删除 `gradient_accumulation_steps`、`gradient_clipping`、`train_batch_size` 和`train_micro_batch_size_per_gpu`。启动器在生成文件中补齐这四个 `auto`，并单独把 Runtime 的数值梯度累积通过 `--gradient_accumulation_steps` 传给 Accelerate。Trainer 使用实际 microbatch 和 world size 解析全局 batch。配置桥只把 Accelerate 未转发的字段写入现有 plugin，不构造第二份 DeepSpeed 配置。项目模板关闭 throughput timer，避免计时器引入逐步设备同步。
video-ViT 蒸馏也使用同一拓扑文件和配置桥，并在创建 Accelerator 前解析四个 Runtime 数值。

Trainer 建立引擎后会核对真实引擎与 optimizer 的配置、运行时 batch 及原生精度 flags，失败会终止训练。每个 rank 的记录位于 `resolved_configs/deepspeed-effective-rank<N>.json`。
FP32 参数配合 BF16/FP16 计算仍遵循当前 precision owner 的 autocast 规则；配置桥不改变参数存储、梯度通信或 optimizer/master precision。CPU offload 下 ZeRO-1/2 强制的 contiguous buffers作为 DeepSpeed 的原生行为单独核对。

## 训练阶段示例

Enactive 的训练 pipeline 由以下阶段串起来。**每一步都用 `scripts/entrypoints/train/train_enactive.sh` 入口**，区别只在环境变量和 YAML：

### Stage 0 — 准备训练起点

提交前使用 `enactive train MODEL DATA --runtime RUNTIME --init CHECKPOINT --dry-run` 检查完整权重与架构。只有组件权重时，先用 `enactive ckpt export-init` 导出。多节点训练的各节点需要能读取同一份完整 checkpoint。

### Stage 1 — Layerwise action-flow 主训练（FSDP HSDP 推荐，2 节点 × 8 A100）

主节点：

```bash
# RUN_ID 是逻辑运行名；两台机器可将 OUTPUT_DIR 放到不同的本地挂载点。
RUN_ID=20260830_120000
NUM_NODES=2 \
NODE_RANK=0 \
NUM_GPUS_PER_NODE=8 \
MAIN_NODE_IP="<main-node-ip>" \
MASTER_PORT=29503 \
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_hsdp_g16_multinode.yaml \
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__navigation_fut70_none30.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
OUTPUT_DIR=output/run_pi_fsdp_${RUN_ID} \
WANDB_MODE=offline \
bash scripts/entrypoints/train/train_enactive.sh
```

从节点：把 `NODE_RANK=0` 改成 `NODE_RANK=1`。代码、配置内容、rendezvous 和 `RUN_ID` 保持一致；`OUTPUT_DIR`、配置绝对路径、网络接口和 HCA 可按该节点环境设置。

OpenPI pi0.5 的两节点命令还需将模型/runtime/data 换成对应 pi0.5 配方，并使用：

```bash
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_hsdp_g16_limit_all_gathers_multinode.yaml
```

不要对带 `parameter_ema_decay` 的 pi0.5 runtime 使用下面的 DeepSpeed 替代路径。

预期：`accelerate prepare` 后第一次保存 checkpoint 会看到 `DDP checkpoint consistency check skipped: model is FSDP-wrapped`（callback 在 FSDP 下自动 no-op），sustained ≈ 2.27 s/it。

### Stage 1（替代）— DeepSpeed ZeRO-2

对不启用 parameter EMA、且训练器支持 DeepSpeed 的模型，显存吃紧或者不想 FSDP shard 时：

```bash
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/ds_zero2_g16_multinode.yaml
```

精度仍由 Runtime 的 compute/parameter/optimizer 字段选择。ZeRO 支持 `fp32/fp32`、`bf16/bf16`、`fp16/fp16`、`bf16/fp32` 和 `fp16/fp32`（依次表示计算/参数），optimizer 均为 FP32。后两种组合使用
DeepSpeed `torch_autocast`，保留 FP32 参数、梯度累积和通信。FP16 的 loss scaler 随 ZeRO optimizer shards恢复；溢出时各 rank 一起跳过更新，scheduler 只计成功更新。完整组合与初始化时序见[训练精度](./runtime.md#training-precision)。

其他环境变量同 stage 1。step time 约 4.6–5.6 s/it，跨 rank 梯度一致性由 ZeRO-2 自身的梯度 reduce 保证（历史上的代码层 manual flat-allreduce 兜底已随 DDP hybrid 实验一并移除）。**优先 FSDP，ZeRO-2 仅作 fallback**。多机且 `save_on_each_node=true` 时，DeepSpeed 的 checkpoint 是节点本地 resume 合同：每个节点的`checkpoint-N/global_stepN/` 只需要包含本节点的 ZeRO-2 optimizer rank shards；非全局 rank 0 节点缺失的`latest` 会由 Enactive local writer 补成本地文件。这个目录可以用于同一 `NUM_NODES × NUM_GPUS_PER_NODE`拓扑继续训练，但不能当作单机可加载的完整全局 DeepSpeed checkpoint。

### Stage 1（conditioned）— conditioned 完整训练

如果使用 conditioned：先要一个 conditioned generator 的预训练 checkpoint。

子阶段 1a — generator 预训练（DiT only）：

```bash
NUM_GPUS_PER_NODE=8 \
DATASET_PATHS="<dataset-a> <dataset-b>" \
bash scripts/entrypoints/train/train_conditioned_generator.sh
```

子阶段 1b — conditioned 完整 VLA 训练（用 1a 产出的 generator）：

```bash
NUM_NODES=2 \
NODE_RANK=0 \
NUM_GPUS_PER_NODE=8 \
MAIN_NODE_IP="<main-node-ip>" \
MASTER_PORT=29503 \
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_hsdp_g16_multinode.yaml \
MODEL_CONFIG_FILE=scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__conditioned_cot_only.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/gr00t__ce_r2r_rxr__h32.yaml \
OUTPUT_DIR=output/run_conditioned_fsdp_${RUN_ID:?set the same RUN_ID on every node} \
bash scripts/entrypoints/train/train_enactive.sh
```

Conditioned 的 freeze 策略（`TUNE_BRIDGE` / `TUNE_DIT` / `TUNE_VLM`、`UNDERSTANDER_ACTION_GRAD_LAST_N_LAYERS`）详见 [../architecture/models/conditioned.md](../architecture/models/conditioned.md)；这些是 train runtime 层面的 stage 切换，不依赖并行拓扑。

### Stage 2 — 断点续训（Resume） {#stage-2-resume}

所有节点使用各自本地的 `OUTPUT_DIR` 和 `RESUME_CHECKPOINT`；checkpoint 路径可不同，但 basename 必须是同一个 `checkpoint-N`：

```bash
NUM_NODES=2 \
NODE_RANK=0 \
NUM_GPUS_PER_NODE=8 \
MAIN_NODE_IP="<main-node-ip>" \
MASTER_PORT=29503 \
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_hsdp_g16_multinode.yaml \
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__navigation_fut70_none30.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
OUTPUT_DIR=output/run_pi_fsdp_20260528_071552 \
RESUME_CHECKPOINT=output/run_pi_fsdp_20260528_071552/checkpoint-2000 \
bash scripts/entrypoints/train/train_enactive.sh
```

注意：FSDP 默认保存 `SHARDED_STATE_DICT`，resume 只能从 sharded checkpoint 加载，并且**并行拓扑必须与保存时一致**（同样的 `NUM_NODES × NUM_GPUS_PER_NODE`）。换并行策略前需要先把 sharded checkpoint 合并成 full state_dict。

Resume 只接受完整的 `checkpoint-N`，不会把训练根目录中的最终 policy 当成可恢复状态：

- 普通 Trainer checkpoint 必须同时包含模型、optimizer、scheduler 和 RNG state。
- 单进程使用 `rng_state.pth`。分布式精确恢复需要从 `rng_state_0.pth` 到 `rng_state_<world_size-1>.pth` 的每个文件。校验使用同一步的一致性标记、DeepSpeed 保存的 DP/MP 拓扑或明确的启动拓扑。即使只缺最后一个 rank，恢复也会失败。
- FSDP/DCP 的模型与 optimizer 目录都必须有 `.metadata`，且它声明的 `.distcp` 分片必须与磁盘文件精确一致。
- checkpoint finalizer 会在发布前清除 DCP `.metadata` 中仅用于记录保存来源的
  `storage_meta.checkpoint_id`；恢复时由调用方传入 checkpoint 目录，并继续使用 metadata 中的相对 shard路径。因此可恢复 checkpoint 不保存机器绝对路径，移动整个 `checkpoint-N` 后仍可加载。
- DeepSpeed ZeRO-2 的严格单目录 resume 必须只有一个与 `N` 一致的 `global_stepN`，`latest` 必须指向它；模型和 optimizer rank 分片必须与 state 中声明的 DP/MP 拓扑完整对应，禁止混入其他 step 或 FSDP 分片。DeepSpeed scheduler 可以保存在 model state 内，因此根目录的 `scheduler.pt` 是可选项。
- DeepSpeed model state 的 `skipped_steps` 记录溢出跳过的更新次数。恢复校验按 `global_steps - skipped_steps`
  核对内嵌或根目录 scheduler；不能把一次合法的溢出跳步误判成 checkpoint 不完整。
- DeepSpeed ZeRO-2 的多节点 node-local resume 是一个显式例外：每个节点用自己的本地 `RESUME_CHECKPOINT`
  启动，checkpoint metadata 声明的 DP/MP world size 必须等于本次拓扑，本节点 optimizer shard 数必须等于`NUM_GPUS_PER_NODE`，但不要求本机磁盘拥有其他节点的 optimizer shards。该例外只用于继续同拓扑训练；`enactive.core.checkpoint.training_lifecycle checkpoint` 仍按严格单目录完整性校验。
- 最终训练根目录由 `training_complete.json`、policy manifest 和 `trainer_state.json` 的一致 step 证明“训练完成且可加载”；它不包含完整 optimizer/RNG 状态时仍然不能用于 resume。

多机 ZeRO-2 使用节点本地磁盘时，runtime 必须设置 `save_on_each_node: true`；
Transformers 会据此开启 DeepSpeed `checkpoint.use_node_local_storage`，每台机器保存
model state、Trainer state、scheduler 和 policy sidecars，本地 rank 保存各自的 optimizer/RNG。保存回调按运行中的进程拓扑检查本节点的完整 rank 集。ZeRO-2 的本地 RNG 文件必须与本节点 optimizer 分片的全局 rank 集完全一致。
DeepSpeed 只在 global rank 0 写 `latest`，因此其他节点在此实时保存检查中可以没有该文件。所有 rank 共同收敛 finalizer 的成功/错误结果，任一 writer 校验失败时全组退出，不继续下一个训练 step。

“本地保存成功”不等于“可直接 resume”。恢复前必须先将同一保存事件的分片汇集成完整 checkpoint，再同步至各节点并通过严格 resume 校验（包括全部 optimizer、全部 rank 的 RNG、模型和 scheduler step）。普通自动恢复/同步候选门槛仍不接受任意缺片的 DeepSpeed 目录；不能凭文件名把不同保存事件混合。

### Stage 3 — Watchdog 后台守护

把 stage 1 的命令交给 `scripts/entrypoints/train/watchdog_train.sh`，它会监控 `OUTPUT_DIR`、训练进程消失时自动选最新 checkpoint resume：

```bash
NUM_NODES=2 \
NODE_RANK=0 \
NUM_GPUS_PER_NODE=8 \
MAIN_NODE_IP="<main-node-ip>" \
MASTER_PORT=29503 \
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_hsdp_g16_multinode.yaml \
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__navigation_fut70_none30.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
OUTPUT_DIR=output/run_pi_fsdp_watchdog \
TMUX_SESSION=fsdp_run \
TMUX_WINDOW=fsdp_run \
nohup bash scripts/entrypoints/train/watchdog_train.sh > output/run_pi_fsdp_watchdog/watchdog.log 2>&1 &
```

每台机器都跑一份 watchdog（`NODE_RANK` 各自正确）。watchdog 只在`OUTPUT_DIR/training_complete.json` 与最终 policy manifest、`trainer_state.json` 的`global_step` 完全一致时自动退出。单独存在 `config.json`、半写入的 `checkpoint-N` 或不完整的 FSDP/DCP 分片都不代表训练完成，也不会被选为 resume 来源。
FSDP 节点本地 checkpoint 会在协调重启前 gather/broadcast DCP shards；DeepSpeed ZeRO-2 不做这个跨节点 tag 目录合并，因为每个节点只加载自己的 ZeRO shards。watchdog 只协调所有节点选择同名`checkpoint-N`，并分别验证各节点的 node-local DeepSpeed shard 合同。

本地和远端目录分类统一调用`python -m enactive.core.checkpoint.training_lifecycle layout <checkpoint-dir> <step>`。该命令只返回 `missing/plain/fsdp/deepspeed`，不写文件，也不代表允许 resume；混合布局、外来 tag 和链接到外部的 tag/latest 会被拒绝，恢复准入仍执行完整校验。

### Tmux 多机查看

每个节点的 watchdog / 训练都跑在 tmux 里（推荐 session 名 `fsdp_run`）：

```bash
tmux attach -t fsdp_run                          # 本机
ssh <node1-host> -t tmux attach -t fsdp_run      # 远端节点
```

只看日志不进 tmux：`tail -f $OUTPUT_DIR/train_local.log`。

## 单节点 layerwise action-flow 训练（FSDP 或 DDP）

单节点不需要 `MAIN_NODE_IP` / `NODE_RANK`：

```bash
NUM_GPUS_PER_NODE=8 \
ACCELERATE_CONFIG=scripts/configs/runtime/accelerate/fsdp_full_shard_g8.yaml \
MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__navigation_fut70_none30.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml \
OUTPUT_DIR=output/run_pi_singlenode_$(date +%Y%m%d_%H%M%S) \
bash scripts/entrypoints/train/train_enactive.sh
```

更少 GPU / 显存吃紧用 `ds_zero2_g8.yaml` 等单机 ZeRO-2 topology；runtime 会按其全局 batch合同物化单卡 batch，不可整除时启动前直接报错。

## 排查

| 问题 | 检查 |
|------|------|
| 找不到 accelerate config | `NUM_NODES * NUM_GPUS_PER_NODE` 是否对应已有 topology YAML |
| NCCL hang | `MAIN_NODE_IP`、端口、防火墙和路由；启动器按本机路由选择 socket interface，并从 InfiniBand/RoCE Active 端口中选最高速率的一组；启动摘要必须列出本机接口、HCA 和 RDMA selection |
| 某节点没有 RDMA | 在所有节点设置 `ENACTIVE_NCCL_TRANSPORT=tcp`，不能只在缺少 RDMA 的节点设置 |
| rank 错误 | 每台机器 `NODE_RANK` 是否唯一，且 0..N-1 连续 |
| 节点物理 GPU 数不同 | 当前 Accelerate/FSDP launch 要求每节点进程数相同；以较小节点为准，在较大节点用 `CUDA_VISIBLE_DEVICES` / `--cuda` 选择相同数量 |
| 数据路径错误 | 所有节点都能访问数据 yaml 里的路径 |
| FSDP resume 失败 | 是否换了 `NUM_NODES × NUM_GPUS_PER_NODE`；sharded checkpoint 不能跨拓扑 resume |
| FSDP 训练结束但 portable safetensors 导出误报缺参数 | full-state dict 使用 canonical FQN；dtype 校验会移除 `._fsdp_wrapped_module.` 内部路径组件后再严格核对，不能把 auto-wrap 名称直接与 full-state key 比较 |
| `Upcasted low precision parameters` warning | `runtime.optimizer_precision=fp32` 下 bf16 → fp32 master 的正常提示，**不要**删除初始化 checkpoint |
| 第 1000 步 checkpoint save 失败（旧 callback 在 FSDP 下误判分片为发散）| 已修，`enactive/core/checkpoint/training_callbacks.py` 在 FSDP 下跳过 DDP replica checksum，并用节点本地 save contract 校验分片 |
| ZeRO-2 多节点本地 checkpoint 报 `latest` 缺失或 optimizer rank 只看到本节点 | 使用修复后的训练入口；这是 DeepSpeed node-local resume 语义，不应走严格单目录校验，也不应 rsync 合并 `global_stepN` |
| 双节点代码、配置或运行库不一致 | 训练 preflight 会列出不同的全局合同分区；同步完整仓库和配置后重启，不能只复制单个 Python 包；本地路径和网络设备名不同不属于错误 |

## 运行本地轨迹统计（Run-local trajectory stats） {#run-local-trajectory-stats}

启用 relative auxiliary absolute-trajectory loss 的 sharded `step_delta` 训练会在构建 DataLoader 前初始化
distributed process group。global rank 0 负责生成或严格校验 `$OUTPUT_DIR/traj_stats.json`，随后通过独立
Gloo group 把 payload 广播到所有 rank；每个节点的 local rank 0 再把同一 payload 原子写入本节点的输出目录。因此双机不要求共享文件系统，也不通过 SSH/rsync 同步。关闭该 loss 时跳过扫描、广播和 artifact 读写。

每个 source 的扫描使用与训练相同的 `sample_fraction` 和选择 seed，因此统计的是本轮实际进入 exhaustive
epoch 的固定子集；统计端不做跨 rank 尾部补齐。global 统计仍按各 source 实际选中的样本数合并。

动作 normalization 也只由 global rank 0 扫描一次。rank 0 广播去掉 running histogram 的 compact payload，每个节点的 local rank 0 将它写入本节点的`$OUTPUT_DIR/enactive_norm_stats_runtime/`。这条路径不要求跨节点共享；任一节点发布或校验失败会让所有 rank一起终止。

新输出目录会重新计算；同一输出目录的 watchdog resume 会复用 fingerprint 完全匹配的文件。source、transform、
horizon 或 trajectory representation 发生变化但仍指向旧输出目录时会直接失败，避免静默使用过期尺度。统计生成或节点本地发布失败时所有 rank 一起终止，不能降级为关闭 auxiliary loss。
