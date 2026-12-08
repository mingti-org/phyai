# 表征 Token（Representation Tokens）

`layerwise` 搭配 `generator_core: action_flow` 可通过 `model.rlt` 挂载表征编码器与解码器。它沿用现有的 understander、flow-matching 生成器、Trainer、checkpoint 加载器和操控策略服务。Stage 1 的 `pi05-rlt` Model 选择 Torch GELU 和 SDPA，只声明底座和 `model.rlt`；复现已有 eager 表征训练时选择 `pi05-rlt-eager`（`enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml`），并提供与所选 Model 和 Data 匹配的初始策略。[Stage 1 配置与命令](../../training/rlt.md#stage-1-feature-checkpoint)

## 核心结构与配置

编码器将最终带掩码的 understander 前缀压缩为一个维度为 `embed_dim` 的向量 `z_rl`，解码器负责重建已 detach 的该前缀。填充（padding）既不参与注意力键（keys），也不计入重建损失。重建梯度更新编码器与解码器；动作损失保留原有的 understander/generator 梯度路径。Understander 是否参与训练仍由常规微调策略控制。

| `model.rlt` 字段 | 合同 |
|---|---|
| `embed_dim` | 表征宽度；须能被 `num_heads` 整除 |
| `prefix_seq_len` | 最大重建前缀长度 |
| `num_layers`、`num_heads` | Transformer 结构 |
| `mlp_ratio`、`dropout_rate` | 前馈层宽度倍率与 dropout |
| `sdpa_backend` | `auto`（默认）沿用 PyTorch 自动选择；`math` 仅在表征注意力内部选用 math SDPA |

模型会从 understander 的隐藏宽度自动推导 `input_dim` 并写入 `config.json`，Model YAML 中应省略该字段。加载 checkpoint 时会核对保存的宽度与 understander 是否一致，后续训练也只能在已保存的形状下复用现有表征模块。Runtime 精度通过各自独立字段控制计算、参数和优化器状态。

注意力后端同样会持久化至 checkpoint。省略覆盖项时保留 checkpoint 中的值，旧 checkpoint 默认为 `auto`。训练覆盖项若仅包含 `model.rlt: {sdpa_backend: math}`，则只改变 kernel 选择，不会替换参数或改变结构；显式指定 `auto` 可恢复常规分发。该选择同时作用于编码器与解码器（包括推理阶段），不会影响其他模型注意力、TF32 及精度轴。Math SDPA 可能消耗更多显存与时间，且与 efficient SDPA 的数值计算路径不同；它有助于复现性控制，但不承诺跨硬件逐比特一致，也不直接证明任务学习效果。

## 训练目标与 RLT 衔接

共享目标为 `runtime.objectives.representation`。Runtime 文件 `scripts/configs/runtime/vla__representation_action.yaml` 将动作与重建目标的权重均设为 1。模型返回原始 `loss_representation`，由共享 Trainer 统一乘以一次权重。仅训练表征时可设 `action: 0`、`representation: 1`，共享前向仍需提供 canonical action 输入与掩码。若需冻结 SFT 核心，可使用 `train_architecture: full` 并将 `tune_vlm`、`tune_dit`、`tune_bridge` 全部设为 false。冻结生成器也会同步冻结其可选记忆模块。关闭重建目标会自动冻结其余未使用的表征参数。[RLT 训练、rollout、标定与恢复](../../training/rlt.md)

冻结特征策略通过 `extract_rl_observation(...)` 返回 `z_rl`、本体感知（proprioception）以及解码至 checkpoint 声明源坐标系的参考动作块。离线 Stage 2 的 `prepare` 缓存这些输入，物理坐标来自特征 checkpoint 或匹配 Data。离线拟合（`--model pi05-rlt-actor-critic`）与在线 episode（`model.config: pi05-rlt-actor-critic`）共用完整 Stage 2 Model：其冻结底座和 `model.rlt` 须与 Stage 1 checkpoint 匹配，同级 `model.rlt_head` 描述待训练的 Actor 与 Critic。Stage 1 不声明也不实例化这些头，Stage 2 的 `--init` 也不初始化它们；在线 episode 可选通过 `training.component_init_dir` 加载离线拟合产出的 v2 Actor+Critic 组件。只有在线采集需要环境后端及其执行标定。[两阶段配置分工](../../training/rlt.md#rlt-config-ownership)

## 导出、转换与组合边界

`enactive ckpt export-init` 从 VLM 或完整策略 checkpoint 初始化时，都会按 Model 的 `rlt` 声明装配表征模块；仅当所选 Model 显式声明 `rlt_head` 时才会保留该延迟声明（Stage 1 预设 `pi05-rlt` 与 `pi05-rlt-eager` 不含 `rlt_head`）。源 checkpoint 已有表征模块时，导出沿用其权重并校验结构。离线拟合省略 `model.rlt.sdpa_backend` 时沿用特征 checkpoint 的选择。显式填写 `auto` 或 `math` 必须与冻结的特征配置一致。

`export_rl_policy(...)` 将 actor 挂载到完整的常规 checkpoint 上，保留源元数据、归一化配置与 tokenizer。生成器参考 horizon 保持不变，actor 较短的 horizon 成为默认执行窗口；显式客户端执行窗口优先级更高，但不能超过 actor horizon。Actor checkpoint 既不声明 trained-prefix RTC 支持，也不声明 training-free RTC 支持。输出目标保留其声明的源坐标系（包括 `master`），由机器人网关统一应用一次源坐标系到机器人坐标系的标定。

离线工具 `enactive tool run checkpoint/convert_rlinf_rlt.py -- ...` 用于导入源 RLinf/OpenPI 张量布局。它要求显式提供 tokenizer、归一化配置、action horizon、动作维度以及绝对关节目标元数据，并保留源文件声明的 `robot` 或 `master` 参考系。转换器消费全部源张量并写出转换账本（conversion ledger），不在生产推理中引入参考代码包。映射与小模型测试仅验证张量覆盖与运行时合同，不能替代完整源 checkpoint 的数值对齐（parity）或真机任务表现。

表征 token 归属 `action_flow`，并可与 `generator_memory: {type: ttt}` 组合使用。Episode 训练会在有效决策上独立加权动作损失与表征损失。RL 特征提取接收并返回显式 `policy_state`，缓存命中的动作请求会复用相同的特征与候选状态。源模块的 Apache-2.0 版权声明保留在对应组件中。
