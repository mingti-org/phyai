# CI 分层

Enactive 将软件合同、代码质量、真实 GPU 推理和导航回归分开运行。默认托管 CPU job 不下载真实
checkpoint，也不启动 Habitat；配置原生 runner 后，相关 PR 还会触发下述相机原生测试。

| 层 | Workflow | 触发 | 覆盖范围 |
|---|---|---|---|
| 架构合同 | `ci.yml` | push / pull request | stdlib AST 扫描服务清单、动态 import owner、相对依赖和通用层名字分流 |
| CPU smoke | `ci.yml` | push / pull request | wheel、console script、preset、严格 config、checkpoint load、`get_action` |
| 静态检查 | `ci.yml` | push / pull request | Ruff、仓库 YAML、MkDocs strict build（输出到临时目录） |
| 原生相机 | `camera-native.yml` | 相关路径 push / pull request，手动 | Habitat 原生几何、可选 EVTBench Spot 几何和 Habitat 场景像素 |
| GPU smoke | `gpu-smoke.yml` | 手动 | `contracts` 检查精度/恢复；`pi05-e2e` / `pi05-rlt-e2e` 检查短链路；`pi05-learning` / `pi05-rlt-learning` 增加实际任务学习硬门禁 |
| OpenPI π0.5 训练对齐 | `ci.yml` / `openpi-pi05-lockstep.yml` | push / pull request 查归档，定期 / 手动跑 GPU | CPU 检查 LIBERO H10 唯一的 Flax GELU + SDPA 20 步 golden。GPU 训练当前 Enactive，可使用保存的官方结果或实时运行 OpenPI |
| RLinf RLT 基准检查与归档验收 | `ci.yml` / `rlt-upstream.yml` | push / pull request 查基准，手动验收 | CPU 检查基准并运行小规模训练合同，完整验收读取另外采集的 Enactive Stage 1 → Stage 2 记录 |
| Branch core GPU performance | `branch-core-performance.yml` | 定期 / 手动 | 固定 shape 的 layerwise MoT attention 延迟、显存和可选同型号 baseline |
| Public Golden Path | `golden-path.yml` | 手动 | 固定 Cosmos3-Nano revision 的下载/转换、canonical 视频生成和解码帧指纹校验 |
| Canary | `canary.yml` | 定期 / 手动 | 固定 open-loop 样本与 Habitat closed-loop |

## RLT 上游工作流 { #rlt-upstream-workflow }

可选的 ManiSkill 依赖与 Transformers 共用仓库 `.venv`，其 TensorFlow/Keras 3 安装包含匹配的 `tf-keras` 兼容 API。安装 TensorFlow 后，`test_tensorflow_transformers_compatibility.py` 会在不禁用任一 Transformers 后端的前提下，校验两种导入顺序、原生与兼容 Keras 梯度、Transformers TensorFlow 模型以及 Torch/JAX 共存。未安装 TensorFlow 时，最小 CPU job 会跳过该可选集成测试；依赖组契约测试仍会校验其声明。

### RLinf RLT 固定基准 { #rlt-golden }

RLinf RLT 和 OpenPI 使用各自的训练基准。RLinf RLT 基准位于`tools/ci/fixtures/rlt_maniskill_v1`，保存 Stage 1 每步各 rank 的 loss 和数值摘要、Stage 2每轮调度和每个更新事件的摘要，以及最终参数和评估指标。常规 `ci.yml` 的 `rlinf-cpu`检查基准文件的摘要和覆盖范围，并执行当前 checkout 的小规模 learner 合同。

`rlinf-cpu` 从 `uv.lock` 导出 `ci-cpu` 和 `inference-server` 约束，再用
`uv pip install --torch-backend=cpu` 一起解析这两组和 worker 所需的依赖。该 job 检查 Enactive
worker 是否能导入Enactive 的 `dependencies.toml` 固定的 RLinf API，并从 pytest 的 JUnit 报告拒绝意外跳过。
未设置 `RLINF_REFERENCE_ROOT` 时，只有 `test_rlt_weight_load_semantics.py` 中依赖原版 dtype 对照的
两个测试函数及其参数化用例可以因缺少该对照而跳过。配置该变量后，任何跳过都会使 job 失败。

同一个 `rlinf-cpu` job 运行 `tools/ci/test_arx_rlt_*.py` 和现有 RLT、Cobot 合同。
ARX 用例覆盖模拟回合经共享 worker 入库、执行器租约和停止、终止回执配对、实测动作回放及预热预算。
这些用例使用本地模拟执行器和小型 checkpoint 夹具，缺依赖引起的跳过会使该 job 失败。
真机验收使用现场生效配置、策略 checkpoint 和执行记录。

这份 ManiSkill 基准来自固定 RLinf commit `db66ac56d1aa4a9c8441c4026e4212b21811970d`。
Stage 1 对照使用显式 FP32 stem FSDP 调用修正，覆盖 8 个 rank 的 2,000 步和 512,000 个
microbatch，逐步核对输入、随机数、loss、裁剪和学习率，在约定的采样步及保存点比较张量。
Stage 2 的 RLinf 归档覆盖 300 轮，包含 28,106 个事件和 7,774 个 loss 值或摘要。补跑的
RLinf 参考逐字节复现了原任务前 200 轮和 18,706 个事件，启动状态仍取自原任务。

`rlt-upstream.yml` 默认执行 `golden-verify`。它只接收 Enactive 产物，按这个顺序验收：

1. 用基准核对 Stage 1 的逐步记录和采样张量，确认最终策略出自这次运行的 step 2000。
2. 核对 Stage 2 绑定并加载的策略文件。图像微批大小可从 16 改到 48，权重、归一化、
   tokenizer 和其余模型配置必须与这次 Stage 1 导出的策略一致。基准同时记录原始策略元数据和用现有工具离线迁移后的元数据摘要。两种格式使用相同的权重、归一化、tokenizer 和 prompt。
3. 逐轮比较 Stage 2 的调度、loss 和更新事件，并核对启动 RNG、keyed replay、最终 policy、
   target 和评估指标。首个差异会写入 `complete.json`，两阶段和交接均通过才返回成功。

验收命令运行在 CPU 上，读取 Enactive 的逐 rank 记录、Stage 1 最终导出和 Stage 2 采集目录。验收当前版本需要先用该版本在 GPU 上训练并采集这套记录。CI 目前的 `stage-run` 可以单独启动训练，只记录运行配置和退出状态。全链路采集仍由实验脚本完成，需要给 Stage 2 提供冻结的启动控制资产，包括 learner、rollout 和环境的 RNG 状态。仓内基准保存的是比较用的摘要。已有归档验收通过只对应生成该归档的 Enactive 运行。

```json
{
  "schema": "enactive.rlt.golden-candidate.v1",
  "stage1": {
    "trace": "/path/to/enactive-stage1/trace/enactive",
    "launch_receipt": "/path/to/enactive-stage1/runs/enactive/launch.json",
    "policy": "/path/to/enactive-stage1/global_step_2000/actor/policy"
  },
  "stage2": {
    "attempt": "/path/to/enactive-stage2/attempt",
    "config": "candidate.yaml",
    "feature_checkpoint": "/path/to/enactive-stage1-policy-for-stage2"
  }
}
```

`config` 相对于 `attempt`，其他路径使用绝对路径。训练期间可以运行 `check-prefix` 检查已完整落盘的调度和事件。完整训练链验收由第二条命令执行。

```bash
.venv/bin/python -m tools.ci.rlt_golden check-prefix --attempt /path/to/enactive-stage2/attempt
.venv/bin/python -m tools.ci.rlt_upstream_workflow \
  --spec /path/to/enactive-candidate.json --output /path/to/rlt-verification
```

### 独立 Stage 1 诊断

`tools/ci/stage1_tensor_compare.py` 严格比对三份原始摘要，要求全部 877 条共享记录、两条声明的候选额外记录以及别名合同均一致。`tools/ci/stage1_alignment.py` 重新核验这些哈希，并要求提供包含每一步与每个 rank 的带哈希 `stage1-step-manifest.v1`。原始快照可通过 `--snapshot-only` 单独运行，但不能作为 2,000 步对齐结果。该 workflow 不重新训练，只归档收据、摘要和步级 manifest。受跟踪输入（tracked-input）模式会拒绝仓库本地未跟踪、被忽略或符号链接形式的证据。
Stage 1 收据比较器使用 Python 标准库，工作流安装 `pytest` 和 Ruff 执行测试与静态检查。

### Stage 2 数值验收 { #rlt-stage2-evidence }

手动选择 `stage2-verify` 可以重新审计已有的两套原始记录。在可以读取实验归档的自托管 CPU runner 上，`tools.ci.rlt_stage2_alignment` 逐行复核两臂的 300 轮 `exact-schedule.jsonl` 和`exact-updates.jsonl`。它从已解析配置和每轮回放计数推导更新预算，再核对 microbatch loss、每次更新的 loss、replay、Adam、scheduler、target 与 RNG 所在的事件记录。任一行不同会报告首个差异并退出。两臂都必须自然完成 300 轮且清理成功。外层 Slurm 状态独立于验收，例如训练完成后外层 wrapper 超时仍可复核已完整落盘的产物。旧的 `online-reset-result.v1`只用于检查重置和首两次预测，Stage 2 验收会拒绝这种收据。

门禁读取原始启动控制、GPU、逐轮 keyed replay、最终 checkpoint 和 TensorBoard 记录。如果 Enactive 使用的是原始 RLinf 的启动证据，而验收使用补跑的 RLinf，必须逐字节复核原参考的全部调度和更新前缀。最终 policy 与 target 的公共参数逐位比较。DCP 文件和保留的
replay shard 检查覆盖落盘和索引，恢复执行由独立测试覆盖。评估比较 TensorBoard 记录的每个 `eval/` 指标。结果写入新目录的 `complete.json`。

将训练时的两个 attempt 目录和各自的 effective YAML 写入 spec。`config` 相对于对应的`attempt`，其余路径为绝对路径。`native_control_receipt` 是两臂运行时都记录了 SHA256 的原版配置收据。`original_reference` 指向提供启动状态的原始 `native` 目录，只有 RLinf 补跑时才需要。

```json
{
  "schema": "enactive.stage2.continuous-alignment.v1",
  "task": "ManiSkill/PegInsertionSideWideClearance-v1",
  "rounds": 300,
  "native_control_receipt": "/path/to/frozen/native-control/receipt.json",
  "native_normalization": "/path/to/frozen/assets/norm_stats.json",
  "original_reference": "/path/to/frozen/original-attempt/native",
  "arms": {
    "native": {
      "attempt": "/path/to/frozen/native-attempt",
      "config": "resolved-native.yaml",
      "feature_checkpoint": "/path/to/frozen/native-stage1"
    },
    "enactive": {
      "attempt": "/path/to/frozen/enactive-attempt",
      "config": "candidate.yaml",
      "feature_checkpoint": "/path/to/frozen/enactive-stage1-policy"
    }
  }
}
```

来自不同磁盘或搬迁后的资产用新的绝对路径定位。门禁记录解析后的真实路径，并将 checkpoint、
normalization、tokenizer 和配置的文件摘要与运行时证据核对。此协议的任务是 ManiSkill Peg
Insertion，关联的 drawer π0.5 权重和数据用于另一套实验。验收只需要归档和仓库 `.venv` 中的
PyTorch、TensorBoard、PyYAML，可以在已安装训练依赖的环境中运行同一条命令：

```bash
.venv/bin/python -m tools.ci.rlt_upstream_workflow --verify-stage2 \
  --spec /path/to/frozen/stage2-spec.json \
  --output /path/to/runner-output/rlt-stage2-verify
```

`stage2-verify` 验收归档所绑定的训练版本。新版本沿用固定参照时，用 `golden-verify` 验收该版本生成的 Enactive 记录即可。

“上游”固定指 [RLinf 的 RLT 示例](https://github.com/RLinf/RLinf/blob/db66ac56d1aa4a9c8441c4026e4212b21811970d/docs/source-en/rst_source/examples/embodied/rlt.rst)，
commit `db66ac56d1aa4a9c8441c4026e4212b21811970d`。[RLT 方法的原作者是 Physical Intelligence](https://www.pi.website/research/rlt)。
RLinf 的 π0.5 / ManiSkill 示例不是原作者 π0.6 实验的逐项复现，不能统称为同一“官方结果”。

正式的原版／Enactive 接入对照统一采用 ManiSkill `PegInsertionSideWideClearance-v1`。双方必须共享数据、归一化、初始权重、实际训练批次、精度、环境并行度、关键阶段路由、回放采纳规则和评测初态。`tools.ci.pi05_maniskill_inputs` 比较原版 loader 的真实输入转储与注册的 Enactive `maniskill_joint_action` reader、共享 collator 和模型预处理：包括固定训练批次、轨迹首尾、FP64 归一化后 token 化、FP32 模型输入、重复尾部目标及图像增强。门禁必须核对 reference payload 和 tokenizer SHA256，任一逐值差异都会失败。
2026-10-25 的固定 8 行及 3 个边界样本已逐值一致；该证据只涵盖这些输入，不代表模型损失、梯度、优化器更新或任务学习已一致。后续 GPU 对照必须单独验收这些部分。已有 LIBERO 适配不能作为同条件对照，不能用跨任务成功率验收接入。

### OpenPI 与 RLinf 数值参照的边界

既有 OpenPI JAX 对齐与此处固定版本的 RLinf PyTorch 对照是两个数值参照。两者的权重加载舍入、激活公式和中间 dtype 可以不同；发现差异后应通过同输入回放和单变量干预归因，不能仅为缩小 RLinf loss 差距而改变共享 PaliGemma 算子或既有 OpenPI 默认配置。
OpenPI 的模型算子配置、runtime 精度轴和既有 golden 证据继续独立验收。

`tools.ci.pi05_maniskill_stage1` 调用的 `enactive.training.rl.policies.sft_matched` 是专用数值对照适配器。它按原版参数清单设置存储 dtype；可选 FP32 patch 仅加载到该次对照实例。模型依靠组件自身的精度边界运行，不再安装全模型输入 dtype hook：视觉编码器从自己的投影层解析计算 dtype，decoder 在未启用 autocast 时于投影/MLP 入口匹配存储 dtype，RLT 编码器在输入投影和位置相加前进入自身存储精度。归一化、AdaRMS gate 与残差保留原有公式。`operators.gelu` 的 `erf / torch_gelu` 显式选择 erf-GELU；`operators.glu` 的 `activation_product / torch_compile` 独立选择编译所选 GELU 与 up 乘法，支持三种 GELU。省略时遵循 checkpoint，不会自动切换激活公式；旧合并字段或无版本合同另需[显式离线迁移](../configuration/index.md#gelu-glu-operators)。该入口不写回输入权重，也不改变标准 Trainer 对 FSDP 参数覆盖的限制。`--paired-rng` 显式启用训练进程随机性配对，默认关闭。构造模型前使用已核验`native-initial.json` 的初始化种子；第一次实际训练前使用 `actor.seed + rank`，后续训练步不重新设种子。`--actor-seed` 单独使用时只覆盖上游配置/loader 种子，不保证模型进程的随机流相同。两个阶段分开设种子，防止不同模型构造消耗随机数的差异传播到训练噪声。协议和 world size 写入原训练检查点包装合同，恢复后保留原生检查点恢复的 RNG，不能把旧的未配对检查点当成同协议精确恢复。`tools.ci.pi05_matched_rng.PairedTrainingRNG` 不导入 Enactive，原版独立对照可在相同生命周期边界使用；共同种子仍不能代替完整初始张量、真实输入和更新的数值门禁。逐 rank 的 `training-rng-rank-*.jsonl` 记录边界与 RNG 摘要；不会导出到推理 policy 配置。

两侧 Stage1 对照入口的 `--deterministic-compute` 是显式的进程计算协议，默认关闭。启动前必须设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 或 `:16:8`；入口在 CUDA/Ray初始化前预检，worker 初始化后启用严格的 PyTorch 确定性算法，并在首次真实前向核验。原版控制同时要求 `--paired-rng`，通过隔离的原模型/runner worker 设置，不导入
Enactive runtime。compute 和 workspace 进入恢复合同，不能将非确定性自动核的末位差异误报为跨实现错误；确定性控制通过也不能代替真实任务学习评测。

`--fsdp-wrap-strategy decoder_grouped_include_unused` 显式将末层 prefix 的输出投影和
MLP 纳入同层活跃投影的 flat parameter，复用现有 decoder 包装与裁剪 owner。未使用切片由真实 FSDP 生成零梯度，并随该 flat 执行原优化器的 Adam 计数和 weight decay；旧 `decoder_grouped_preserve_clip` 继续保留独立 owner 的 `None` 语义。该选择不改变模型算子、参数精度、norm 或 unused state 投影边界，独立策略身份参与精确恢复校验。新原始状态对照必须要求全部公共参数的梯度、裁剪后梯度、Adam 字段和权重精确一致，不能沿用历史四项 zero/None 或 step 计数豁免；旧实验报告保持其原有判定。实际零梯度会改变默认逻辑 norm 向量的有效项数及归约舍入；严格参考对齐还须使用捕获的 `--clip-layout-contract` 和 `--reduction-layout-contract`，不能只验证包装选择。

`--clip-layout-contract PATH` 是可选的 CI 裁剪布局合同：参考运行的实际 FSDP 参数顺序、形状和存储 dtype 转换为有序逻辑切片，使用原 PyTorch 裁剪算术，不改用共同 FP64 norm。`tools/ci/pi05_reference_clip.py` 负责外部权重布局转换；通用 `flat_clip_contract.py` 负责完整覆盖校验、参考布局及有效梯度回写。默认不安装该合同，不改变模型配置或通信分组。组内缺失梯度仅在 norm 临时缓冲中补零，真实 `grad=None` 和优化器所有权保持原样；全部缺失的组跳过。精确恢复要求合同文件哈希相同。该控制用于检验裁剪分组是否引入更新差异；它本身不能证明任务学习或多卡归约对齐。

`--reduction-layout-contract PATH` 是另一个显式 CI 控制，用同一布局格式指定归约打包，不能与 `--fsdp-reduction-strategy logical_groups` 同用。它保留 FSDP 包装和模型算子，在最后一次同步反向结束后、原优化器入口之前，按参考布局逐组通信。v1 对所有有效组执行原 dtype 的默认平均归约；v2 要求每组显式声明 `communication: mean` 或`communication: local`。local 组跳过平均，保留本 rank 的有效梯度；即使与 mean 组共享同一 flat parameter 的不同切片，也仍参与本 rank 的完整 clip norm 和 Adam 更新，不能归为 inactive extras。该控制不激活 `None` 梯度，要求 `NO_SHARD`、`use_orig_params=False`、无 offload、无 FSDP 参数／归约转换及未启用 GradScaler，并校验所有 owner 的进程组、平均因子和 hook 所有权。默认路径不安装它。完整布局、通信模式、各 rank 的有效梯度掩码和更新代次须一致。存在 local 组时，准备、运行和 checkpoint 入口均强制 `--checkpoint-format local_shard`，避免 DCP 的副本去重丢失各 rank 不同的参数与优化器状态。精确恢复绑定布局摘要、通信模式、world size和已保存的包装合同；完整权重及推理 policy 导出保持原有边界。

v3 保留 v2 的逐组通信选择，允许 `mean` 组可选 `reduction_tree`，例如`[0, [1, [2, 3]]]`。叶子必须是进程组内 rank 索引，每个恰好一次；内部节点必须为二元列表，布尔值、缺失和重复 rank 均拒绝。`process_group_ranks` 明确索引对应的全局 rank，子进程组也须绑定。执行顺序为原 predivide → all_gather 真实本地 packed 梯度 → 按树逐次原 dtype相加 → 原 postdivide → 回填；不升精度、不替换操作数、不重新结合。未指定树的 mean 组仍走默认 collective，local 组禁止指定树。所有 rank 在数值通信前共同核验树及映射，安装、逐步收据和精确恢复合同均显式记录；变更须 fresh run。额外 gather 缓冲随该组大小和进程组 world size 增长；指定树本身不证明原版后续更新仍采用相同结合顺序。

观察器须在 `_reduce_reference_gradients()` 返回后采集归约后梯度，不能将外层`optimizer_step()` 入口的本地梯度误标为归约完成。该诊断会改变通信重叠时序，不用于默认性能优化，也不能用小模型通过替代实际模型的完整更新验收。

专用 Stage1 CI 入口的 `--autotune-contract PATH`、`--autotune-contract-sha256 SHA`和 `--autotune-cache-root ABS_PATH` 必须同时提供，省略时不改变编译行为。`tools/ci/inductor_autotune_contract.py` 管理纯数据合同：逐 rank 记录实际参考 kernel启动时的源码摘要、配置集合摘要和选中配置，并绑定编译器源码、工具链、设备及 world size。准备阶段仅做 CPU 校验；worker 在模型构造前核验实际设备，在全新的`rank-N/inductor` 目录写入配置选择缓存，Enactive 自行编译内核。原版源码、缓存、入口和 RNG 保持原样。缓存根目录可为各节点本地同名绝对路径；恢复时也须换用全新目录。`autotune-rank-N.json` 记录 seed 结果，原训练状态 sidecar 保存合同和软件身份摘要，不把临时缓存路径写入精确恢复身份。seed 成功不等于实际命中；对齐验收必须观察真实 kernel 源码与 launcher，并比较完整梯度、裁剪、Adam 和权重。此选项不进入模型或推理 checkpoint 配置，不以修改原版计算或放宽容差替代验证。

输入 tracing 默认关闭；只有 `trace_path` 或 `ENACTIVE_MATCHED_TRACE_PATH` 开启时，才将输入复制到 CPU 并计算诊断摘要。记录诊断不应改变 loss、梯度或 RNG；关闭时不执行这些摘要计算。

需要将诊断结论用于正式路径时，应在现有 owner 中以明确的算子或精度配置表达，保留已有默认值并写入 checkpoint；不能将实例 hook、源文件名或第三方框架名称变成隐式配置开关。共享精度改动需要同时通过计算/参数/优化器/归约/导出精度、保存加载、OpenPI 算子与输入合同的回归。小型 CPU 合同和已保存 golden 的完整性检查不能替代完整权重的 GPU OpenPI lockstep 重跑。`test_pi_mixed_precision_contract.py` 检查真实小模型的联合训练与混合存储，`test_mlp_activation_contract.py` 检查显式激活选择、梯度和公开入口；这些测试通过也不表示原版 RLinf 的全部中间值已一致，更不能据此判定 SFT/RLT 任务学习有效。

`rlt-upstream.yml` 的两臂统一进入 ManiSkill。旧 LIBERO 的 `pi05_e2e`、`pi05_rlt_e2e`和 `gpu-smoke.yml` 路径保留为历史诊断，不再由本 workflow 路由；其成功率和学习门禁不能作为 ManiSkill 同条件对照的验收结果。其中 `--recipe upstream` 仍分别进入 `pi05_upstream_stage1` 和 `pi05_rlt_upstream`，只是将上游配方适配到 LIBERO，不能替代这里的 ManiSkill 两臂。它们保留供历史实验复查，不应据入口名称把它们的报告认作原版 RLinf 同条件复现。

| 项目 | 原版 RLinf | Enactive 接入 |
|---|---|---|
| 环境 | ManiSkill `PegInsertionSideWideClearance-v1` | 同一任务与原生批量环境 |
| 第一阶段 | 原 `train_vla_sft.py`、预训练 π0.5 base、联合动作/表示训练 | `pi05_maniskill_stage1` 继承原 SFT worker，仅替换模型构造 |
| 第二阶段 | 原同步 `train_embodied_agent.py`、文档中的 no-expert 变体 | `enactive train plan JOB` 和 `enactive train --config JOB`，使用注册的 `maniskill` backend 与 `native_batched` owner |
| 原版条件继承 | 保存解析配置与内容 hash | Stage 1 绑定原配置及初始化凭据；Stage 2 继承原解析配置 |
| 独立评测 | P0 base / P1 Stage1 可进入配对评测。P2 Stage2 保留原生入口 | 此工作流的配对入口覆盖 P0/P1，GPU 闭环待验收。独立 P2 的输入见 [ManiSkill 配方](../training/rlt.md#stage-2-matched-maniskill) |
| 验收状态 | 配置解析与进程退出分别记录 | 完整 GPU 对齐、配套检查点及闭环学习证据仍需独立验收 |

原版入口通过干净的固定 revision source checkout 和仓库根目录 `.venv` 运行；子进程禁止导入
Enactive。source checkout 优先使用按清单下载的 `third_party/RLinf` 源码，不能再依赖`Enactive-envs` 或外部 Python。原版控制工具不会替换 learner、环境或 action 路由。

先在同一个仓库环境中按功能同步依赖。普通 RL 只需要 `rl`；ManiSkill RLT 和
Enactive native-batched 需要额外的 `maniskill` 组，仍安装到同一个 `.venv`：

```bash
uv sync --group train --group maniskill
export MS_ASSET_DIR="$PWD/.venv/.maniskill"
export PHYSX_DIR="$PWD/.venv/.sapien/physx/105.1-physx-5.3.1.patch0"
mkdir -p "$PHYSX_DIR"
curl --fail --location --retry 3 \
  https://github.com/sapien-sim/physx-precompiled/releases/download/105.1-physx-5.3.1.patch0/linux-so.zip \
  --output "$PHYSX_DIR/linux-so.zip"
unzip "$PHYSX_DIR/linux-so.zip" -d "$PHYSX_DIR"
```

原版 RLinf 的 standalone `openpi_rlinf` 参考推理还需要独立的 `openpi-reference` 组：

```bash
python scripts/fetch_deps.py rlinf
uv sync --group maniskill --group openpi-reference
```

该组安装 PyPI 的真实 `rlinf-openpi==0.1.1` wheel，提供原版 transforms、configuration 和
normalization。`pyproject.toml` 的 `tool.uv.dependency-metadata` **显式替换此版本的
distribution dependency metadata**，仅声明这条导入链所需的依赖；并非原样采用上游的整套训练环境。它保留本仓库的 Torch 2.8.0、Transformers 4.57.1、NumPy 2、JAX 0.6.2 和
Orbax 0.11.22，使用 Flax 0.10.6/Optax 0.2.4，避免安装会覆盖 `transformers` namespace 的`rlinf-transformer-openpi`，以及无关的 LeRobot/ALOHA 训练依赖。PyTorch 模型算子由固定
RLinf source 内的 standalone Pi0 拥有；这项兼容声明不保证旧 OpenPI PyTorch/JAX 模型或
LeRobot 训练可用。`openpi-client==0.1.2` 另有单独的 metadata override，保留原依赖，仅放宽其旧 NumPy 上限；实际图像变换需随参考推理验收。真实 wheel、依赖及哈希均由`uv.lock` 解析和记录。

同步后应使用 `JAX_PLATFORMS=cpu` 实际导入并构建`rlinf.models.embodiment.openpi_rlinf.transforms.pipeline.build_openpi_transforms`，再对保存的真实 observation 运行输入变换。仅检查包名不能证明这条运行链可用。原版统计文件必须为`norm_stats.json` 并含顶层 `norm_stats`；Enactive `normalization.json` 的附加算术字段属于另一加载合同。原版 tokenizer 缓存通过 `OPENPI_DATA_HOME` 显式指向仓库拥有的目录。

例如，使用实际解析配置构建原版变换管线，避免只做空的包导入检查：

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
OPENPI_DATA_HOME="$PWD/.venv/cache/openpi" \
.venv/bin/python - /path/to/resolved.yaml <<'PY'
import sys
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi_rlinf.transforms.pipeline import build_openpi_transforms

model = OmegaConf.load(sys.argv[1]).rollout.model
inputs, outputs = build_openpi_transforms(
    model.model_path,
    model.openpi.config_name,
    OmegaConf.to_container(model.openpi_data, resolve=True),
)
print({"input_transforms": len(inputs), "output_transforms": len(outputs)})
PY
```

`.venv` 负责 Python 包；GPU 驱动、Vulkan ICD、Slurm 和模型/数据权重仍是部署机器上的显式前置条件，不能由 `uv` 虚构。下载的 simulator assets 必须使用上述仓库环境路径，不要回退到隐式的 `$HOME/.maniskill` 或外部环境目录。

固定的 SAPIEN 3.0.1 的 `enable_gpu()` 不读取 `PHYSX_DIR`，默认会到用户主目录查找或下载
PhysX GPU 库。P0/P1 配对评测在两臂的环境 worker 中共享`configure_physx_gpu_library()`，显式加载上述版本目录中的 `libPhysXGpu_64.so`；目录名必须匹配安装的 PhysX 版本，库缺失或进程已加载其他库时直接报错。GPU reset/step probe 也应先调用 `tools.ci.pi05_maniskill_eval.configure_physx_gpu_library()`，不要修改 `HOME` 或固定的
RLinf source。运行后保存的 `simulator-runtime-rank-*.json` 记录实际库路径、版本与 SHA256。未配置 `PHYSX_DIR` 时保留 SAPIEN 的原有行为。

该 peg-insertion 任务的 Panda URDF、网格和桌面模型已包含在 ManiSkill Python 包中，peg 和
hole 由程序生成。只跑此任务时无需下载 `bridge_v2_real2sim` 或 `widowx250s` 资产；仍需先准备与安装版本一致的 PhysX GPU 库。

```bash
uv run --no-sync python -m tools.ci.rlt_upstream_control stage1 \
  --upstream-root third_party/RLinf --python .venv/bin/python \
  --model /path/to/pi05_base --dataset /path/to/maniskill-demonstrations \
  --norm-stats /path/to/norm_stats.json --output outputs/ci/native-stage1-check --dry-run
```

`--dry-run` 实际调用原入口的 `--cfg job --resolve`，只证明配置解析。显式 `--run` 才执行训练，记录完整输入内容 hash、原配置、解析配置、命令与退出状态。原版 Stage 1 可显式加 `--paired-rng --initialization-seed 0 --actor-seed 2026`：隔离目录中的薄 worker 子类在构造前和首次训练前调用同一 RNG 协议，原版模型、
loader、优化器与 runner 不替换；子进程仍禁止导入 Enactive。两个种子必须显式提供，初始化种子须与另一臂的已核验凭据一致；相同种子不等于完整初值已经验证相同。每个 rank 在原生 checkpoint 内保存 `paired-training-rng-rank-*.json`。仅此模式可用 `--resume-dir <native-runner-checkpoint-root>`，恢复前检查协议/world size，成功后保留原生恢复的 RNG；旧无合同 checkpoint 被拒绝。省略 `--paired-rng` 时仍直接执行原版入口，默认行为不变。配对入口的 dry-run 仍只验配置，不验 GPU 更新。两臂的配对恢复还观测原 `Checkpoint.load_state_dict`，拒绝缺少 RNG 或未执行真实恢复的路径；只有原生 StatefulDataLoader 路径才额外要求完整逐 rank `rng.pt`。该检查不替代目标卡数的保存/恢复轨迹验收，也不改写原生 checkpoint 格式。
Stage 1 显存不足时可显式传 `--micro-batch-size 1`，仅调整微批并保留原总 batch；省略时沿用官方配方，receipt 会明确记录显存适配及梯度累积关系，两臂应使用同一微批设置，不能据此宣称逐位等价。`stage2` 的 `--model` 指向原 Stage1 的 actor 目录，保留上游 5,000 outer rounds。`stage2 --actor-objective supervised_only` 同时清零默认、预热和在线 Q 权重，保留监督模仿调度、critic 更新、回放和接管门槛；默认 `q_supervised` 保留原配方。两组应使用相同 checkpoint 和预算，分别保存 dry-run receipt；在线采样反馈仍会影响后续回放数据。详见 [Stage 2 对照](../training/rlt.md#stage-2-matched-maniskill)。`evaluate --policy P0|P1|P2` 使用原评测入口；P2 另需 `--actor-checkpoint full_weights.pt`。独立 P2 评测仅关闭训练预热门槛，保留 critical gate，不引入 expert。`runtime_admitted` 只表示原进程成功退出，`task_learning_proven` 不会因此变为 true。

工作流的 `spec` 是 runner 上的 JSON 文件，路径和 hash 必须按本次真实资产填写：

```json
{
  "original": {
    "upstream_root": "third_party/RLinf",
    "python": ".venv/bin/python",
    "base_model": "/path/to/pi05_base",
    "dataset": "/path/to/maniskill-demonstrations",
    "norm_stats": "/path/to/norm_stats.json",
    "feature_model": "/path/to/native-stage1/actor",
    "policy": "P2",
    "actor_checkpoint": "/path/to/native-stage2/full_weights.pt"
  },
  "enactive": {
    "python": ".venv/bin/python",
    "stage1_config": "/path/to/native-stage1/control.yaml",
    "checkpoint": "/path/to/converted-pi05-base",
    "reference_dir": "/path/to/native-stage1-reference",
    "pretrained_provenance": "/path/to/pi05-base-provenance.json",
    "pretrained_provenance_sha256": "REVIEWED_PROVENANCE_DIGEST",
    "stage2_control_receipt": "/path/to/native-stage2/receipt.json",
    "feature_checkpoint": "/path/to/enactive-stage1-policy-checkpoint",
    "model_config": "pi05-rlinf",
    "compute_precision": "checkpoint",
    "parameter_precision": "auto"
  }
}
```

`mode: stage-run` 保留单臂 Stage 1、Stage 2 和已有评估入口。传入 `--arm` 和 `--stage` 选择单阶段入口。`--dry-run` 只生成运行配置。

```bash
.venv/bin/python -m tools.ci.rlt_upstream_workflow \
  --spec /path/to/maniskill-training-spec.json \
  --output /path/to/runner-output/rlt-stage1 --arm enactive --stage stage1 --dry-run
```

Enactive Stage 1 使用 `enactive.python` 与 `original.upstream_root`，调用`tools.ci.pi05_maniskill_stage1`。模型配置和初始权重从 `spec.enactive.checkpoint` 读取。`stage1_config` 提供原版 Stage 1 训练配置，`reference_dir/native-initial.json` 必须绑定该文件 SHA256。reference 由`tools.ci.rlt_maniskill_reference` 的原版初始化入口独立生成。原 loader、采样、FSDP、
optimizer、scheduler 和 runner 均保留，checkpoint 与 reference 验证仍由现有 owner 执行。工作流不附加单侧 batch、seed 或步数覆盖，也不自动生成 P0 或闭环学习结果。

每次 Stage 1 原生保存完成后，rank 0 从 `actor/model_state_dict/full_weights.pt`导出同级 `actor/policy/`，复用共享 safetensors、manifest 和 sidecar 写入流程。导出保留训练后的 VLA/RLT 权重、激活配置、混合存储精度、normalization 和 tokenizer；全部 tensor 的名称、shape、dtype 必须符合训练模型。`policy-export.json` 记录步骤和来源摘要；导出失败向全部 rank 传播。`policy/` 是可加载的策略产物，精确训练恢复仍使用旁边的原生 optimizer、loader 与 RNG 状态。单步保存/重载通过不构成闭环学习证据。

预训练来源凭据采用 `enactive.pi05-base-provenance.v1`，绑定原始 base 文件清单、持久转换输入、转换 receipt、实际 converter report 和最终 checkpoint 的 SHA256。调用者还需提供已核验的凭据文件 SHA256；仅声明 `source_family=pi05_base` 不构成来源证据。组合转换保留每一步的代码版本和中间文件 hash；成功校验后可删除可重建的中间权重。

Enactive Stage 2 校验 `stage2_control_receipt` 的阶段、任务、固定 revision、干净源码状态和配置摘要，再读取同目录的 `resolved.yaml`。原版 dry-run receipt 用于配置准备。Stage 2 将 `spec.enactive.model_config` 写入 `stage2.yaml` 的 `model.config`，从 `feature_checkpoint` 加载权重。生成的配置选择 Enactive 算法和 backend、`checkpoint_selective_no_autocast` 计算合同，并调整日志、视频与输出目录。训练预算、并行环境、no-expert critical-phase gate、dense replay、优化器和调度取自原配置。

该匹配入口要求 `compute_precision: checkpoint` 和 `parameter_precision: auto`，拒绝旧 spec 的全局 FP32/BF16 转型请求。模型按 checkpoint 保存的混合 dtype 恢复并逐参数校验，特征调用禁用外层 AMP。普通 native-batched 配置继续按其显式精度设置执行。工作流使用 `enactive.python` 调用 `train plan JOB` 或 `train --config JOB`，将生成的 `stage2.yaml` 作为 `JOB`。固定版本的 `third_party/RLinf` 集成校验模型合同，`feature_checkpoint` 必须是可加载的 Enactive 策略。数值等价需另行比对权重与执行结果。

`workflow.json` 记录命令和进程退出码，`preparation.json` 记录 Stage 2 配置来源及 hash。它们只描述启动和配置，不是 continuous alignment receipt；`task_learning_proven` 与`same_task_integration_parity_proven` 不会因命令成功而变为 true。

配对 P0/P1 评测由 `tools.ci.pi05_maniskill_eval` 继承原版环境、rollout worker 和`EmbodiedEvalRunner`。在上述 spec 中设置 `original.policy` 为 `P0` 或 `P1`，补充`original.evaluation_control_receipt`（对应原版独立评测的 `receipt.json`）与整数`original.evaluation_noise_seed`，再分别运行两臂：

直接调用该评测工具时，可用 `--mha-fastpath disabled` 选择两臂共同的显式 MHA计算合同。缺省 `preserve` 不修改运行时开关；显式 `enabled`/`disabled` 写入
resolved 配置和 receipt，并在真实前向前校验。该 CI 选项不改模型默认或权重精度；此合同下的原版基线应独立评测，不能复用旧默认 fastpath 的行为结论。

P0 使用 `original.base_model` / `enactive.checkpoint`；P1 使用`original.feature_model` / `enactive.feature_checkpoint`。两臂均使用`original.python`，校验同一干净固定 revision、解析配置摘要与环境设置；原版 worker禁止导入 Enactive。移除 `--dry-run` 才实际运行。Enactive 策略从便携 checkpoint恢复混合存储 dtype，要求 FP32/BF16 与保存清单一致，不用整体转换或 blanket autocast代替原版选择性精度；普通推理的精度配置机制保持原有行为。

两臂在模型加载后建立独立 FP32 动作噪声生成器，按 rollout rank 和调用次序配对，因此必须保持相同的 worker、环境数量与调用拓扑。输出保存第一次真实 observation、噪声、模型准备输入、动作、参数精度清单、reset IDs、终止指标与视频。该噪声命名空间不保证改变拓扑后的逐 episode 等价。单次 smoke、dry-run 或保存成功均不能证明学习。

上述 P0/P1 配对工作流拒绝 Enactive P2 请求。独立的 ManiSkill `train plan-evaluate JOB` 和 `train evaluate JOB` 读取训练后保存的 Actor 权重及其调度 sidecar。报告配对实验时，分别记录合同检查、实验机制对照和待完成的 GPU 与闭环验证。[独立 P2 评测的输入要求](../training/rlt.md#stage-2-matched-maniskill)

运行环境也必须配对。无桌面的 GPU runner 需要可用的 Vulkan loader、NVIDIA ICD和 ManiSkill 资产；按部署环境设置 `LD_LIBRARY_PATH`、`VK_ICD_FILENAMES` 与`MS_ASSET_DIR`，保留实际值。先用相同相机、shader 和设备设置验证 reset/step，再加载模型。相机初始化失败属于运行环境故障，不能计作策略任务失败或算法退化。

CI 上传小证据、日志与已有视频，不上传大权重；权重保留在指定的持久输出目录。原版与 Enactive native-batched 路径继承各自配置中的保存间隔，不自动删除 checkpoint，也不支持物理环境的精确恢复。旧 LIBERO/Cobot journal 路径的快照保留、候选保护和自动清理策略不适用于这条 ManiSkill 对照路径。

## H800 合并前的 RLinf CPU 检查 { #h800-rlinf-merge-check }

GitHub 和 Slurm 共用 `tools/ci/run_rlinf_cpu.sh`。H800-11 集成 checkout 的 `reference-transaction`
hook 会在 Git 更新本地 `master` 前，把即将写入的提交交给 Slurm。候选在独立的 detached checkout
运行，使用候选提交中 `dependencies.toml` 指定的 RLinf。H800 上所有候选均使用集成仓库根目录的 `.venv` 和其中的 CUDA 版 PyTorch。
`rlinf-cpu` 申请 CPU 资源并在测试进程中隐藏 GPU。候选目录中的 `.venv` 是指向仓库环境的临时符号链接，作业结束时移除。固定版本导入、golden 校验、pytest 和跳过检查通过后，Git 才会提交引用更新。
报告保存在集成 checkout 的 `outputs/tmp/rlinf-master.*/`，包含 Slurm 作业号、日志和 JUnit。

双方把候选提交交给 H800-11 的 `master` 维护者。可以先用 `git merge --no-commit --no-ff <commit>`
审阅合并结果，再用 `git commit` 触发检查。检查失败时 `master` 保持在原提交，暂存区保留待修的合并结果。
直接合并、快进和 cherry-pick 最终写入 `master` 时也会触发同一检查。在集成 checkout 根目录可以单独验证某个已存在的提交。

```bash
bash tools/ci/run_rlinf_cpu_slurm.sh <commit>
```

H800-11 当前使用 `halo` 账户的 `dev` QoS 和分区，将 CPU 作业限定到 `H800-node15`。
调度选项存放在集成 checkout 的本地 Git 配置，hook 从 `tools/ci/hooks/reference-transaction`
安装到该 checkout 的 Git hooks 目录。此检查约束 H800-11 集成 checkout 的本地 `master`。
GitHub 上的直接推送和网页合并由仓库权限与分支规则控制。

## CPU 冒烟检查（CPU smoke） {#cpu-smoke}

GitHub 托管 CPU runner 不安装 `gpu-model`、`train`、`inference` 或 `eval` dependency group；`gpu-model` 包含 `flash-attn`，其余 GPU 路径按职责包含该共享组。workflow 构建 wheel，通过`ci-cpu` 和不含 CUDA 包的 `inference-server` dependency group 安装完整`tools/ci/` 合同需要的 CPU PyTorch、TorchVision、Transformers 和数据/绘图依赖，再以 `--no-deps`安装 wheel。`ci-cpu` 是干净 CPU 测试环境的依赖真相源；新增合同测试若引入第三方 import，必须同步该组，不能只依赖开发机已有的完整环境。SentencePiece processor 的保存/恢复会触发 Transformers的 tokenizer 转换，所需 `protobuf` 同时声明在正式运行依赖与 `ci-cpu`，不依赖训练包间接安装。核心合同固定为：

```bash
enactive doctor smoke setup --workspace /tmp/enactive-smoke
enactive config validate --model smoke-tiny --data smoke-tiny --runtime smoke-tiny --strict-paths
enactive doctor smoke run --workspace /tmp/enactive-smoke
```

CPU smoke、`rlinf-cpu` 和 checkpoint abort 诊断共用 `tools/ci/install_cpu_runtime.sh`。
它将 `uv.lock` 导出为版本约束，在同一次解析中选择 CPU 版 PyTorch 和 TorchVision，
并锁定这些组的其余依赖。CUDA wheel 的传递依赖不进入 CPU 环境。
`ci-cpu` 声明了 CPU TorchInductor 编译 C++ 扩展时使用的 `setuptools`。
独立架构作业只安装 `pytest` 和 `PyYAML` 及其传递依赖。

fixture 位于 `enactive/evaluation/diagnostics/fixtures/smoke/`，tiny 模型位于 `enactive/modeling/models/tiny/`。两者必须随
wheel 发布，但不是公开性能样本或真实 Golden Path。

CPU job 使用与 CLI 相同的 YAML 解析器和 canonical validator 检查所有 Data YAML，并执行模型 forward/action、共享 MoT、
flow-matching state、video-action-flow action-stream、trainer/dataset 回归、open-loop 指标合同、闭环样本解析和
segment/action-transport protocol tests。wheel 检查同时拒绝把 `enactive/**/tests/` 打进安装包。需要提交的合同检查统一位于 `tools/ci/`，包括 model registry、Qwen3.5 与两个 layerwise core 的组合、DataLoader
runtime 和 closed-loop launcher/consolidation 合同；整体忽略的 `yrj_tests/` 只供本机临时验证，
workflow 和文档中的可执行命令都不能引用它。
workflow 直接运行整个 `tools/ci`，不手工枚举测试文件；新增长期合同放入该目录后会自动进入 CI。合同测试保护独立的行为和所有权边界；仅 dtype、shape 等输入不同的同一合同优先参数化，共用断言。文档检查保留公开符号、配置与 registry 对应关系、导航和资源可用性，不锁定说明文字、配色或 CSS 排版。依赖可用性由各 job 在干净环境中实际安装、收集并运行测试验证；依赖组的职责由`test_dependency_group_contract.py` 检查，不额外逐字匹配 workflow 的安装命令。其中 architecture job 会先单独运行纯静态 ownership tests，依赖很少、失败更快；CPU smoke 仍会再次运行整个目录，确保静态边界与真实 registry、配置组合、checkpoint 和运行时合同一起通过。仓库合同测试结束后，CPU job 单独安装可选 `checkpoint-import` SDK，并执行`test_openpi_fast_conversion.py` 的真实 Orbax 写入、转换、加载和继续训练测试；运行前显式 import SDK，防止缺少依赖时悄悄跳过。这些测试使用小型参数 fixture，不下载官方完整权重。SDK 在后续独立进程中初始化，避免 JAX 的线程池影响主测试套件的进程派生；普通 train/eval/server 依赖不包含该组。
CPU smoke 总是检出公开 Habitat 仓库的固定版本。NavBench 是独立私有仓库，GitHub 自动生成的`GITHUB_TOKEN` 无权读取其他私有仓库；配置只读 repository secret `NAVBENCH_READ_TOKEN` 后，workflow 才检出 NavBench 并运行跨仓库 public worker round-trip。未配置 secret（包括来自 fork 的 PR）时仅跳过依赖 NavBench 源码的测试，主仓库内的 NavBench wire、CLI、配置和边界合同仍完整执行。禁止把 checkout改回无条件 `submodules: recursive`，否则无跨仓库凭据的 CI 会在 checkout 阶段失败。`tools/ci/test_config_validation.py` 遍历仓库 Model、Data、Inference、High Policy、Robot、Prompt、DAgger、RL配置和四类 CLI preset，阻止文件名与 scope owner 漂移；它先拒绝未知目录、额外嵌套、错误扩展名和 symlink，再校验 Data 文件名的 `hN` 与`data.action_horizon` 一致。`tools/ci/test_cli_train_gpu_contract.py` 遍历 Runtime 与 Accelerate：Runtime 必须拓扑中立。普通 SFT 配方使用 auto per-device batch；离线 Actor-Critic 配方用自己的 Runtime 校验器，batch 在 `training` 中指定。Accelerate 必须显式 `gN` 且不能拥有 batch、GA、clip 或 precision。这些是全量目录合同，不使用旧文件 allowlist；新增或重命名配置会自动进入门禁。完整人类可读规则见[配置命名合同](../configuration/index.md#config-naming-contract)。`tools/ci/test_public_surface_documentation.py` 把高风险公共表面的结构化事实与权威文档 anchor 绑定。当前覆盖
trained RTC 的 Runtime 字段、CLI modes/default、layerwise/conditioned action-prefix capability、backend temporal-subchunk 文档入口，以及离线 Actor-Critic 的准备与拟合命令。测试将[Stage 2 完整 RLT Model 的表征与头声明](../configuration/yaml-models.md#rlt-head)和离线 Runtime 示例与实际预设核对，确认 Stage 1（`pi05-rlt`）不含 `rlt_head`、准备不传 Model、拟合与在线 episode 共用带 `rlt_head` 的 Stage 2 Model（`pi05-rlt-actor-critic`），并记录 `training.component_init_dir` 的交接入口。每份公开 Model YAML 必须有 `model_type`，列在所属 family 的说明表格中，并保留索引与 MkDocs 导航。合同测试不比较整段文案；新增跨配置/CLI/checkpoint/eval/deployment 的稳定机制时，应扩展同类结构化合同，而不是只依赖 MkDocs build。`.github/pull_request_template.md` 同时要求作者按`agents/skills/enactive-docs/references/public_surface_change.md` 报告影响矩阵、新旧术语搜索和真实入口验证。
checkbox 是 review 提示，结构化 CI contract 才是阻塞门禁。`tools/ci/test_dependency_boundaries.py` 同时把 `tools -> enactive` 固定为单向依赖：`enactive/` 和 `scripts/` 不能
import、执行、拼接 `tools/` 路径，也不能通过 `enactive tool` / `cli tool` 间接调用工具脚本。`enactive model golden-path list`、`golden-path setup --dry-run` 和 `enactive openpi parity --help` 只验证公开入口随 wheel 安装且命令可展开，不下载真实权重。

### 相机方向与图像身份门禁

普通 CPU job 自动运行 `tools/ci` 中的相机合同。测试图案同时区分相机、行、列和 RGB 通道，逐像素验证相机交换、水平/垂直翻转、RGB/BGR 误换及槽位顺序，不能只检查 shape 或平均颜色。物理方向使用各后端自己的坐标系：Habitat 左转为绕 `+Y` 正转，UE 左转为负 yaw，不能共享一个未经转换的角度符号。

| 路径 | 自动 CPU 覆盖 | 测试文件 |
| --- | --- | --- |
| Habitat | 生产相机配置的前、左、右、后朝向；非零前相机 yaw/pitch；后相机反向 | `test_habitat_geometry_contract.py` |
| UE / EVTBench | 原生相机字段、正式请求编码、live bridge、worker UUID、canonical 接收；缺失视图不能冒充完整四视图 | `test_navigation_view_contracts.py` |
| Go2 | USB 映射、流式与快照采集、BGR 解码、四视图 payload 与 canonical 接收 | `test_go2_multiview_client.py` |
| 公共数据与提示词 | PNG/NumPy/list/RGBA 编码、任意字典顺序、逐一缺失视图、map/sharded 数据源映射、当前帧与历史帧、名称与图像配对 | `test_camera_view_pipeline.py` |
| DAgger | 四张不同图像经实际 collector 保存、dataset 重读和训练 collator 后保持角色和像素 | `test_dagger_dataset_format_contract.py` |
| 操作任务 | LIBERO base/wrist、AGX head/left-wrist/right-wrist、DROID external1/external2/wrist，训练与推理输入、High Policy 选图、RGB-D 反投影 | `test_manipulation_camera_routing.py`、`test_agx_cobot_client.py`、`test_joint_position_trajectory.py`、`test_manipulation_harness_policy.py`、`test_mujoco_client_contract.py` |

Habitat SDK 可用时，几何合同还通过真实 `SensorFactory` 和原生转向校验传感器姿态，无需场景或 GPU。
Habitat 子仓库另有真实场景 `Evaluator` 集成测试，覆盖水平与默认俯视相机的原地转向、渲染图像和请求传输。`camera-native.yml` 在相关代码 push/PR 和手动触发时运行，复用 `self-hosted, linux, x64, gpu, habitat`
runner 与 `ENACTIVE_CANARY_HABITAT_PYTHON`。该 Python 必须预装兼容的 Habitat SDK、
Enactive 导入依赖和 pytest/scipy。workflow 先验证原生相机姿态赋值，再运行 Habitat、HM3D、速度积分与半转的
几何测试。未配置 Python 时整个原生 job 跳过。push/PR 路径过滤包含相机与几何源码、共享请求解析、
测试及其 pytest fixture、项目配置和记录 benchmark 版本的 `dependencies.toml`。
完整场景阶段会加载 benchmark evaluator。固定的 Habitat 和 EVTBench fork 使用 `gym>=0.22.0,<0.23.1`，
固定 Habitat evaluator 还会导入 Pydantic 和 Uvicorn。场景门禁在 Python 3.10、`gym==0.23.0` 和
兼容的 Habitat SDK 上通过了本地回放。

EVTBench 步骤复用只读 secret `NAVBENCH_READ_TOKEN`，其权限须包含 EVTBench。配置 token 后，
`test_evtbench_native_camera_geometry.py` 从 EVTBench 自带的 Habitat-Lab fork 加载真实 Spot
相机参数和 `Manipulator.update`，用刚体变换代表机身并验证原生转向。未配置 token 时此步骤报告跳过。

设置 `ENACTIVE_CAMERA_TEST_CONFIG` 为 runner 上真实场景 YAML 的绝对路径后，workflow 在 Habitat
benchmark 根目录执行渲染测试。`data_path` 和 `scenes_dir` 可使用绝对路径或相对于该工作目录的路径。
测试读取 `HABITAT_CAMERA_TEST_SPLIT`（默认 `val_unseen`），所选 split 必须包含可渲染的 episode。
CI 根据 Enactive 的 `dependencies.toml` 获取 Habitat 源码。渲染步骤优先使用该 checkout 的 `internnav`、
Habitat-Lab 和固定历史版本引用的 `habitat_baselines`、`depth_camera_filtering`，
其余 Python 依赖（如 `fastdtw`）由 runner 环境提供。未配置场景 YAML 时此步骤报告跳过。
每个启用的测试组都必须生成含测试用例且无跳过的 JUnit XML。结果作为 `native-camera-results` 保存。

UE 的相机组件姿态和原生请求由子仓库 Unreal Automation 覆盖。其原生 CI 需要`self-hosted, Windows, X64, unreal` runner 和 repository variable `UNREAL_ENGINE_DIR`，先通过现有`scripts/windows/build.ps1` 编译，再执行 `NavBench.Camera` 测试并校验报告；未配置引擎路径时该 job 跳过。未执行的 SDK/引擎测试必须列为未执行；普通 CPU 路由测试不能证明真机 USB/ROS 接线或物理安装标定正确。新增相机角色或生产者时，应同时扩展方向、生产端到消费者的图像身份测试，并保留各后端的坐标约定。

### Capability 组合门禁

跨 checkpoint/model、handler、client、backend 或 eval 的功能不能只测一个已知 task/backend。长期合同必须包含：

- 公开 mode 与所有布尔 capability 轴的完整笛卡尔积；
- 改变 `online_policy_contract`、task、model、dataset、simulator 或 backend 身份不改变共享 resolver 结果；
- `auto` 缺能力时回退、显式启用缺能力时失败、显式关闭始终关闭；
- backend 处理后的 committed value 与真实执行、记录、下一轮模型条件逐元素一致；
- AST ownership test 禁止 task-neutral capability resolver 读取身份字段。

RTC 的对应行为测试位于 `test_continuous_protocol.py` 和 `test_agx_cobot_client.py`，AST 门禁位于`test_architecture_ownership_contract.py`。以后新增同类 resolver 应扩展通用门禁和组合 fixture，不按 feature 名再复制一套测试框架。

OpenPI π₀.₅ 的正式 20 步训练门禁只使用 LIBERO H10 的 `sdpa` golden。`pi05-openpi` 指向`enactive_layerwise__paligemma_action_native_und_state.yaml`，原生视觉模型使用 `scaled_dot_product / torch_sdpa` MoT、`flax_tanh / torch_eager` GELU 和 `activation_product / torch_eager` GLU。H10 由 Data 声明。
CPU job 用 `tools.openpi.pi05_ci_golden check` 校验真实 global batch 256 输入的紧凑采样、完整哈希、每步 loss 和 grad norm，以及 step 1/10/20 的参数证据。GPU 检查用当前 Enactive 重新训练完整模型。

`OpenPI pi0.5 GPU lockstep` 手动运行时选择 `execution_mode=replay`，并填写 GPU runner 可读的`replay_baseline` 路径。配置仓库变量 `ENACTIVE_OPENPI_REPLAY_BASELINE` 后，定期任务也使用回放模式。基准目录包含 `init_checkpoint/`、`lockstep/official/` 和 `lockstep/exchange/fixture-*/`。回放启动前逐步比对输入清单与官方记录，训练中再验证实际输入文件的哈希。Enactive 在四张 GPU 上执行完整的 20 步更新，使用现有容差验收每步 loss、梯度范数和第 1、10、20 步的参数、梯度、更新量和 EMA。官方模型、初始化或输入生成规则改变时，用 `verify-gpu --execution-mode sequential --keep-fixtures`生成新的基准。基准使用通过对比的 run 下对应的 profile 目录。完整输入与初始权重放在持久存储，仓库里的紧凑 golden 仍由 CPU job 校验。

GPU CI 记录实际的训练 attention 执行方式，并在 golden 导出时核对 SDPA 配方的 `split` 执行。
2026-11-25 的 H800 作业 `19774` 使用相同初始权重和官方回放，将 eager 的执行方式切为 `joint`，
20 步最大 loss 相对误差为 0.220%。复现这次历史调试时，在 SDPA 基础配方上同时覆盖 MoT 为`qk_softmax_fp32 / torch_eager`、训练执行方式为 `joint`。

本次算子名称统一只迁移 manifest 的配置路径、哈希和 profile 名称；`operator_value_naming_migration`保存原配置及身份，迁移前先核验旧哈希及仅改名称的配置差异。原 metrics、tensor archive 与 fixture目录保持不变，这次元数据迁移没有重新执行数值对照。后续 GELU/GLU 拆分通过`gelu_glu_split_migration` 记录相同有效算子对应的配置哈希迁移。`model_config_ownership_migration`核对原 Model 配置和当前训练配置，确认算子一致，辅助绝对轨迹损失仍由原有 Runtime 显式关闭。这些迁移沿用原始数值证据。该步骤验证的是已归档的真实运行证据、配置哈希和数值容差，不会在每次 push 重新运行两个框架的完整模型。固定官方 `pi05_libero` 配方显式关闭离散状态输入，且 π0.5 动作专家不添加连续状态 Token；因此它的数值对齐不证明另一个含状态 prompt 的训练配方也正确。`test_policy_input_serialization.py` 另外通过真实
SentencePiece/HF processor、生产 feature adapter 和 collator，对比训练与推理的 token、视图 mask、图像和状态；改变机器人状态必须改变含状态配方的 token，纯指令配方则保持不变。真实 tiny PaliGemma/action-flow再通过一次 action-loss 更新后，固定图像、指令和噪声，检查状态变化影响训练速度预测和推理动作，且状态
Token 嵌入有梯度；纯指令配方的预测逐位不变。任务是否学会由下文真实 GPU learning recipe 的闭环门禁判定。

FA2 由独立的算子测试覆盖。标准双向 prefix 训练可执行 varlen FA2，CoT/future/causal/block mask 仍逐元素检查 SDPA fallback。action-flow cache回归测试还在 CPU 上替换实际 CUDA kernel，检查
B=1 有 padding 和无 padding 两种 cache 都显式传递 `fa2_unmasked_eligible` 并生成`bhsd_flash_attention_2_unmasked` 计划，同时检查 CoT/future block mask 仍生成精确的 masked SDPA fallback 计划。
GPU smoke 另外运行真实 FA2，检查 BF16 非连续 padding、GQA forward/backward 和 OpenPI finite-mask 契约。

OpenDM DM0.5 的 tiny training-step 门禁由 `tools/opendm/check_dm05_train_step_parity.py` 生成。重新生成 golden时，runner 要求官方 checkout 固定且 clean；官方 Torch 2.11 / Transformers 5.3 和 Enactive 分别在独立进程运行。普通 CPU CI 只重跑 Enactive stage，并与 `tools/ci/fixtures/opendm_dm05_train_step_v1/` 中提交的官方结果逐元素比较。该 text-only FP32 门禁覆盖异长 token mask、异构 action mask、prefix/suffix、velocity、逐样本 loss 和选定梯度；image processor/collator、optimizer/EMA、真实权重、BF16/CUDA、FSDP 与分布式 save/reload 必须由各自的
processor 回归和 GPU smoke 覆盖，不能由 tiny lockstep 代替。

### glx / gzq 核心门禁

`glx` 和 `gzq/cobot-pi05` 只是需求来源与审查对象，不是 Enactive 的运行时类型。主线不直接
cherry-pick 两个分支的旧实现；当前 owner 和阻断测试如下：

| 来源特性 | 当前主线 owner | 阻断合同 |
|---|---|---|
| glx 确定性 per-source fraction、exhaustive epoch、跨 rank/epoch 不重复 | `enactive/data/common/mixtures.py`、`enactive/data/trajectory/sharded/scheduler.py` | `test_branch_core_contract.py`、`test_dagger_replay_sampling.py` |
| glx post-transform trajectory statistics 与 normalization identity | `enactive/data/trajectory/sharded/traj_stats.py`、`enactive/data/trajectory/sharded/norm_contract.py` | `test_branch_core_contract.py`、`test_sharded_traj_stats.py`、`test_enactive_norm_stats_contract.py` |
| glx knowledge insulation / action-only graph | `enactive/modeling/models/common/`、`enactive/modeling/models/layerwise/action_flow/` | `test_pi_knowledge_insulation.py`、Pi0.5 SDPA 20-step golden |
| glx durable multi-node supervision、benchmark episode lifecycle | `scripts/entrypoints/train/`、`enactive/core/checkpoint/`、`enactive/evaluation/online/` | `test_watchdog_train.py`、`test_policy_session_runtime.py`、`test_habitat_pool.py` |
| glx/OpenPI performance-sensitive MoT dispatch | `enactive/modeling/models/common/mot_attention.py`、action-flow model hooks | `test_mot_attention_contract.py`、Pi0.5 SDPA 20-step golden |
| gzq training-free / trained-prefix RTC 组合 | `enactive/core/common/action_chunking.py`、模型 hook、统一 client/handler | `test_branch_core_contract.py`、`test_continuous_protocol.py` |
| gzq Cobot committed safe prefix、gripper tracking、部署 launcher | `enactive/runtime/simulator/agx_cobot/client.py`、`scripts/entrypoints/realworld/` | `test_agx_cobot_client.py`、`test_online_client_cli.py` |
| gzq LeRobot prompt/task-index 注入 | `tools/data/inject_lerobot_prompt.py` | `test_branch_core_contract.py` 的 parquet fixture |

这些合同文件位于 `tools/ci`，由普通 CPU job 的完整合同步骤自动执行；新增/修改任一条主线 owner都会进入同一个阻断门禁。该组不依赖分支 checkout，也不按 `glx`/`gzq` 添加兼容分支。

### GPU 性能基线

GitHub CPU runner 不能代表 H800 的 kernel 延迟。`branch-core-performance.yml` 在 self-hosted GPU上运行 `tools/ci/measure_branch_core_performance.py`，使用固定的 `B=2, Hq=8, Hkv=1, S=128, D=256`和固定 warmup/iteration 规则（每个计时样本连续执行 32 次 kernel），分别测量`qk_softmax_fp32_torch_eager`、`sdpa`、`flash_attention_2`。它不下载 checkpoint，所以不会把数据路径、模型权重或某次实验的 batch 设置混入 kernel 基线。

第一次在某个硬件族上运行时，workflow 只生成 JSON 报告。维护者审查稳定结果后，把报告放到该
self-hosted runner 的本地路径；手动运行可传 `baseline` input，定期运行则设置 repository variables：

| Variable | 含义 |
|---|---|
| `ENACTIVE_BRANCH_CORE_PERF_RUNNER=true` | 允许定期 GPU 性能 job 使用 self-hosted runner |
| `ENACTIVE_BRANCH_CORE_PERF_BASELINE` | 同一 GPU 型号可读的批准 JSON baseline 路径 |

配置 baseline 后，默认允许中位延迟回归 `20%`；不同 GPU 型号会直接拒绝比较，缺少某个成功
backend 结果也会失败。该门禁保护的是当前主线的数学/dispatch 性能，不宣称 CPU 合同可以替代真实训练吞吐；训练吞吐仍需在相同节点、相同 global batch、相同 checkpoint 上通过 `gpu-smoke`和训练监控结果复核。

Conditioned 的外部来源案例由同一个 CPU contract job 覆盖：`test_public_surface_documentation.py` 将 GR00T 与 Psi0案例表绑定到真实 Model YAML 的三轴 assembly 和 source 参数；`test_conditioned_generator_component_checkpoint.py`验证 GR00T `generator.*` namespace 只进入 generator component，并保持部分 warm-start 语义；`test_conditioned_joint_attention_dit.py` 验证 Psi0 VLM/action-header remap 双射、逐 tensor 零差异、统一 condition主链和完整 12 组合。官方大权重的多步 lockstep 仍是隔离 GPU parity 工具，不在 GitHub CPU runner 下载外部
checkpoint；CPU CI 固定其结构、公式、remap 和文档边界，不能把 synthetic fixture 宣称为官方多步 golden。

## 可选数值算子与分片更新验收

`test_gemma_normalization.py`、`test_joint_training_attention.py` 和`test_vision_projection.py` 分别覆盖共享 FP32 RMS、联合训练注意力及 packed QKV；这些能力均显式选择，旧 checkpoint 的缺省行为保持不变。`test_operator_public_contract.py`、`test_operator_checkpoint_roundtrip.py` 和`test_vision_projection_contract.py` 覆盖配置传递与保存恢复。CPU 合同随 `tools/ci` 收集。

真实双卡验收需另行执行，不能用单卡 `NO_SHARD` 或跳过项代替：

```bash
ENACTIVE_RUN_GPU_FSDP_TEST=1 ENACTIVE_FSDP_TEST_REPORT_DIR=/path/to/new-report \
  uv run torchrun --standalone --nproc-per-node=2 -m pytest -q \
  tools/ci/test_vision_projection_flat_fsdp.py \
  -k test_matched_two_rank_flat_parameter_gradients_and_updates
```

该测试使用实际 matched 包装、`use_orig_params=False`、选择性 BF16/FP32 存储，且 `param_dtype/reduce_dtype/buffer_dtype` 均为 `None`。两 rank 输入不同，分别覆盖有/无梯度检查点、两次 AdamW 更新，并核对完整参数分片及梯度、共享参数唯一所有权。`test_vision_projection_fsdp.py` 另外覆盖 attention owner 的 `use_orig_params=True` 路径；两种所有权模式的结果不能互相替代。

这些是计算和更新合同，不能证明任务学习有效。原版 RLinf 与 Enactive 的整网对照还须固定初始化、输入、随机数、预处理、微批及实际算术配置；完整张量比较与采样比较应明确区分。使用诊断补丁的结果不能标作无需补丁的生产流程对齐，SFT/RLT 收益仍以同条件闭环评测为准。

## 公开黄金路径（Public Golden Path） {#public-golden-path}

`golden-path.yml` 是手动 self-hosted GPU workflow。未传 `source_dir` 时从 Hugging Face 下载固定
revision；模型需要授权时配置 repository secret `HF_TOKEN`。传入 runner 上已有 snapshot 可避免重复下载。workflow 依次执行公开的 setup、run、verify，上传 canonical MP4、run manifest 和来源
manifest，不上传几十 GB checkpoint，并在结束时只清理由本次 run id 创建的 workspace。

## 自托管 Runner（Self-hosted runner） {#self-hosted-runner}

GPU workflow 使用 runner label `self-hosted, linux, x64, gpu`，当前选择的架构为 `layerwise`，覆盖既有 action-flow 与 video-action-flow checkpoint；workflow 会核对 checkpoint `model_type`，具体 `generator_core` 从 checkpoint 恢复。canary 额外要求 `habitat`。
从仓库根运行 `actionlint` 时，`.github/actionlint.yaml` 提供 `gpu` 和 `habitat` 标签。
runner 负责预装兼容的 NVIDIA driver/CUDA、uv 和 Habitat 环境；workflow 仍会同步仓库与各自需要的外部仓库：canary 只递归同步公开 Habitat，GPU smoke 与 Public Golden Path 不拉取
benchmark 源码。GPU smoke 同步 `ci-gpu` group（训练、评测依赖及 pytest）；`pi05-rlt-e2e` 另外初始化仓库记录的 RLinf revision 并同步 `rl` group。Public Golden Path 同步 `train` group，
canary 另外同步 `inference` group；真实 checkpoint 路径由手动 input 或
repository variable 提供，不写入仓库。

GPU smoke 设置 `CUDA_FORCE_PRELOAD_LIBRARIES=1`，让 NVIDIA driver 在 CUDA 初始化时预加载
NVVM/PTX 编译库。2026-10-17 的 H800 / 570.172.08 / Torch 2.8.0+cu128 排查中，默认延迟加载发生在
FSDP2 首次反向传播；训练和保存断言通过后，进程仍可能在 PTX 编译库的线程退出清理中 SIGSEGV。预加载将该库的加载提前到驱动初始化阶段；本机训练入口在主线程完成该初始化，不改变 kernel、精度或测试的退出码检查。选项定义见 [NVIDIA CUDA 环境变量](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#cuda-environment-variables)。本机复现和普通训练应在 Python 启动前传入相同环境，例如：

```bash
CUDA_FORCE_PRELOAD_LIBRARIES=1 CUDA_VISIBLE_DEVICES=0,1 ENACTIVE_RUN_PRECISION_GPU=1 \
  uv run --no-sync python -m pytest -q tools/ci/test_precision_gpu.py \
  tools/ci/test_checkpoint_precision_loading.py tools/ci/test_geometry_package_boundary.py \
  tools/ci/test_inference_precision.py
```

也可把 `CUDA_FORCE_PRELOAD_LIBRARIES=1` 写入本机环境文件，用现有 `uv run --env-file <文件>`加载。设备编号应选择空闲 GPU；初始化/训练成功仍不足以证明测试通过，训练、保存、恢复和正常退出都必须完成。

精度测试覆盖 ZeRO2、FSDP1、FSDP2 各五种公共 compute/parameter 组合：FP32/FP32、BF16/FP32、
BF16/BF16、FP16/FP32、FP16/FP16，optimizer 均为 FP32。断言读取真实算子输出、master/Adam 状态、
checkpoint 权重和恢复后的更新；FP32 案例还以独立解析梯度检查累积窗口的缩放，防止同后端训练与恢复同时带有相同错误却通过。另覆盖独立梯度归约、原生 BF16 optimizer、独立导出精度，以及单卡、DDP、组件 dtype 覆盖与 ZeRO3 溢出恢复。导出精度测试与不转换导出的训练对照逐步比较，并在新进程中恢复，防止用量化后的 portable 权重冒充精确续训。推理测试使用真实 checkpoint，在共享加载入口拒绝不满足 FP32 计算要求的低精度参数/buffer，并检查真实 CUDA 算子 dtype。

该精度阶段必须在本机 `.venv` 与 `uv.lock` 一致时运行，先执行`uv sync --frozen --group ci-gpu`。2026-11-16 的 H800 排查中，未按 lock 同步的`.venv` 使用 DeepSpeed 0.18.3 而 lock 为 0.18.4，使 ZeRO2 的 FP32 解析梯度检查稳定得到真实值的一半（`0.289638` 对 `0.579277`，比值等于 `gradient_accumulation_steps`）；换用 lock 版本后同一测试通过。干净 `HEAD` 在 0.18.3 下也复现该差异，因此这是环境漂移，不是源代码回归。若精度阶段失败，先核对 `.venv` 与 lock 的版本，再判断测试结果。几何组件测试在 CPU/CUDA 上检查调用方精度的传递、参数不被前向改写以及冻结特征后的投影器反向；该测试使用固定上游接口的轻量夹具，不代表加载真实 VGGT checkpoint 的质量评测。

GPU smoke 的 `metadata_config` input 指向 runner 上与 checkpoint 匹配的评测数据 YAML，通过 `enactive eval data --metadata-config` 传入。数据选择不由 checkpoint 推断，也不依赖 runner 的隐式环境设置。该步骤目前要求导航动作或具有结构化 `joint_position` 元数据的关节动作；LIBERO 末端增量动作尚未接入`eval data` 的指标计算。直接调用模型完成 LIBERO 推理不能视为该评测步骤通过。

### π0.5 真实数据端到端验收

在同一个 GPU workflow 选择 `suite=pi05-e2e`，使用两张获配 H800。`initialization` 选择`pretrained`（默认）或 `random`；两者共用训练、恢复和评估链路：

```text
固定真实 LIBERO 数据 → 连续训练 4 步
                    → 训练 2 步 → checkpoint → 新进程恢复到第 4 步
两个新产物分别校验 → 新进程加载 → 固定开环样本 → 固定 LIBERO 闭环 → 比较
```

训练复用 `run_enactive_training`、`VLACoTrainer` 和正式 checkpoint 路径。CI callback 只记录真实输入、loss、梯度和训练状态，不替换训练循环。评估复用生产 HTTP server、canonical client 和
MuJoCo LIBERO profile；没有 tiny 模型或模拟器替身。

各训练目录只保留最新一份恢复快照；中断路径的快照独立保留，供新进程恢复。连续/恢复对比使用完整导出权重和训练状态摘要，不需要保留连续路径的中间快照。当前模型每份恢复快照约 40 GiB，随机 smoke 的四个训练目录及 portable 产物需要数百 GiB临时空间；启动前应在实际 runner 核对输出盘空间，并避免多个验收同时争用临时空间。

| 固定项 | 合同 |
|---|---|
| 初始模型 | `pretrained` 使用已转换的官方 π0.5 LIBERO H10 权重；`random` 只读取其结构和输入 sidecar，从 seed 完整初始化视觉、语言和动作网络；`checkpoint_sha256` 固定来源 |
| 数据 | `physical-intelligence/libero` revision `a4336d589d589045d1c56423ffdf3b88a0e19b1f`，每个下载文件另验 SHA-256 |
| 下载规模 | 两条原始演示、原始 metadata、normalization 和 tokenizer，总计约 26 MB；不下载全量数据 |
| 训练/评估划分 | 同一 spatial task 0，训练 episode 1272，开环 episode 1273；两条演示不重叠 |
| 样本顺序 | 训练 frame 0..7，双 rank 交错、每 rank batch 1；开环固定 frame 0/10/20 |
| 训练 | seed 20261020，4 次 update，第 2 步保存；恢复保持完整 4 步 scheduler，workers=0、无 shuffle、无梯度累积 |
| 数值 | SDPA、BF16 compute、FP32 参数/优化器/归约/导出，关闭 TF32、EMA，constant LR 1e-5 |
| 闭环 | `libero_spatial` task 0 的 initialization 0/1，各最多 220 步，执行 chunk 5，去噪 10 步 |
| 仿真 | 固定 LIBERO SDK revision 和独立依赖，OSMesa 原生渲染；模型训练及推理使用 CUDA |

硬门禁包含实际样本身份和内容、连续/恢复的逐步 loss 与梯度范数、全部导出 tensor、每 rank优化器/scheduler/RNG 状态，以及固定开环动作和闭环动作 trace/终止结果的一致性。报告同时记录逐维物理动作 MAE、quantile-normalized MAE/RMSE、原生 success 和执行步数。训练必须实际更新权重，
GPU 不可用、缺失 episode、服务加载旧 checkpoint 或任何阶段异常都会失败。

此外，提交的 `tools/ci/fixtures/pi05_e2e/baseline.json`（预训练）与 `random-baseline.json`（随机初始化）绑定各自实测 initializer、GPU、依赖和数据，独立检查 loss、梯度范数、开环误差及每个闭环 episode 的 outcome，避免两条训练路径同时退化而相互比较通过。更换测试平台或有意改变数值行为，需要重新实测并审查 baseline diff；workflow不会自动覆盖基准。`--record-baseline /path/to/candidate.json` 仅用于显式校准，报告会注明尚未通过旧基准核对。

2026-10-22 的预训练模式双 H800 校准（作业 7437）完成 SFT 链路：820 个导出 tensor 的连续/恢复差异为 0，优化器、scheduler 和 RNG 状态精确一致；固定开环 physical MAE 为 `0.02245315`、
RMSE 为 `0.04341000`，两个产物在同样两个原生 LIBERO episode 中均成功。此次为显式校准，尚不代表更新基线后的独立完整重跑；同次运行的连续/恢复比较仍要求零差异。

随后 2026-10-22 的独立普通验收（作业 7501，不使用 `--record-baseline`）通过已更新基线：
820 个 portable tensor、optimizer/scheduler/RNG 及恢复后的动作精确一致，原生两个 case 均成功。这是固定小样本的正确性与回归验收，不证明随机初始化训练获得任务能力。

旧推理路径曾对原生纯指令配方使用 HF processor，缺失视角被标为有效且少了 BOS；当前路径与训练共用 SentencePiece 序列化。独立 GPU 对照（作业 7440）保持同一产物、三个真实样本和噪声，仅切换输入构造，逐元素复现旧 MAE `0.06730881` 与当前结果；训练 loss、梯度范数及闭环 outcome均未改变。基线更新记录这次已定位的输入修复，保持原数值容差。此结果不证明随机 SFT 已学会任务。

`random` 模式额外验证训练本身的作用：

1. 完整模型通过正式 registry 和组件原生初始化器构建，不载入来源 checkpoint 的模型 tensor；
   normalization、tokenizer 和模型结构保持相同。`initialization.json` 记录 seed、全部参数摘要和组件参数量。
2. 在同一个随机起点上，额外执行相同样本、相同步数但学习率为 0 的训练；逐个检查全部导出权重未变化，
   同时要求实际产生非零有限梯度和 optimizer state。
3. 保存连续训练的首批真实输入，包括噪声和 flow-time 的随机数身份。在独立进程中，通过共享 Trainer
   对随机初始产物、训练产物和零学习率产物计算这些完全相同输入的 loss。训练后平均 loss 必须至少下降**1%**，零学习率对照的逐批 loss 必须精确不变。
4. 初始随机产物和两个训练产物分别执行开环与原生 LIBERO 闭环，报告训练前后差异。
   随机模型不要求短训 4 步后完成任务；固定输入的 loss 改善证明这批数据上的优化效果，不能替代行为学习或泛化评估。

2026-10-20 的 H800 随机初始化对照使用完整 `3,353,500,432` 个参数，seed 为 `20261020`。固定输入平均 loss 从 `1.20685416` 降至 `1.10042685`（下降 `8.8186%`）；学习率为 0 的独立对照仍为 `1.20685416`，每个输入的 loss 都精确不变。这里比较的是相同输入和噪声下的训练目标，而不是不同训练步、不同样本之间的 loss 波动。完整作业 `7080` 通过全部验收：零学习率对照的 820 个 tensor 不变，连续/恢复的权重、优化器、
scheduler、RNG 和评估动作完全一致。三个 held-out 开环样本的 normalized MAE 从 `1.24410530`降至 `1.23443481`；两个闭环 case 训练前后均未成功，均在 220 步预算结束，不能据此声称学会了任务。

2026-10-22 的随机模式校准（作业 7434）再次通过上述链路与对照；有效 7 维动作的固定输入 loss从 `1.82182133` 降至 `1.56835896`（下降 `13.9126%`），零学习率对照不变。当前 normalized MAE为 `1.23398122`，闭环仍为 0/2。独立 GPU 对照 7444 用同一权重仅切换输入序列化，精确复现旧、新开环动作；initializer 的原有 17 个文件逐字节相同，其摘要变化来自新增的提示模板绑定。随机基线同样保持原容差，更新后仍需独立完整重跑，不能把本次校准当作任务学习通过。

这个小样本验收验证真实链路和可复现性，不能替代完整 LIBERO benchmark，也不能据此宣称训练
4 步提升了策略质量。完整 RLT 链路由下面的 `pi05-rlt-e2e` 接续运行。

workflow 的 `pi05-learning` 或 `tools.ci.pi05_e2e --recipe learning --initialization random` 为同一条训练、保存、新进程恢复、零学习率对照和评估流程增加任务学习门禁；默认 `--recipe smoke` 仍为上述 4 步验收。学习 recipe 的固定候选预算为 8192 次更新，第 4096 步中断恢复；双卡每卡 batch 4、无梯度累积，
seed 20261020，带种子 shuffle，丢弃每个 epoch 的不足批量。LR 为 3e-5，20 步线性 warmup 后恒定。该候选根据 2026-10-22 开发实验 7537 固定：相同开发试次 30–33 从 4096 步的 0/4提高到 8192 步的 2/4，固定 24 个开发窗口的动作 MAE 从 0.2474 降到 0.1680。这是单次开发选择证据，不能替代下述独立 CI、零学习率对照或最终试次 40–49 验收。使用已有 `openpi_pi05_state_instruction.py`、8 维归一化状态提示和 action-only 目标，完整模型所有参数从同一 seed 随机初始化，不读取来源 checkpoint 的预训练权重。

固定数据为同一任务的 45 条完整演示：38 条训练（3863 帧）、3 条开发、3 条 actor 初始化验证、
1 条外部开环验证（episode 1273）。逐文件固定上游 revision、SHA-256、任务和完整帧编号；归一化统计只读取 38 条训练演示。训练记录必须符合 manifest 的 episode/frame 清单、每卡批量和更新预算，覆盖全部训练帧，并与独立计算的带种子采样顺序一致；连续训练和恢复训练的顺序摘要必须相同。

SDK 的 50 个初始状态固定划分为在线采集 0–29、开发 30–39、最终验收 40–49。调参和预算选择只使用开发划分；最终 40–49 不能用于选择预算、模型或成功 case。演示数据没有公开的 SDK 初始状态映射，因此不声称这些演示与 SDK 最终状态在物理状态上严格不重叠。最终开环固定 episode 1273 的 frame 0/5/10/…/80，每个窗口只评分实际执行的前 5 步，共覆盖完整演示的 85 个真实动作，包括抓取、搬运和释放；SFT 与 RLT 从同一 recipe 读取这份清单。它不再仅检查前段夹爪张开的三个窗口，也不把 padding 当成目标。闭环固定 task 0 的全部
10 个最终状态，其余执行参数与 smoke 相同。

学习 recipe 要求固定批次的总 loss **以及有效物理动作维度 loss** 都下降至少 1%，零学习率对照精确不变。零学习率导出逐张量比较初始化权重：只有 `action_min/action_max` 按归一化 owner 生成的训练统计比较，其他所有 tensor 必须严格不变。初始策略评估加载这个零学习率导出，使其提示模板和归一化与训练产物一致。实际任务门禁还要求固定开环的 normalized MAE/RMSE 同时严格优于初始策略和零动作基线，闭环不丢失初始成功，并至少新增一次原生 LIBERO 成功；训练前后全失败不能通过。连续/恢复的权重、优化器、RNG 和评估动作仍须精确一致。

训练完成和恢复后的 HTTP 评估还检查状态是否实际影响动作：固定第一个开环样本的图像、指令，仅替换为最后一个真实样本的状态，重置噪声后交错执行 A/B/A/B。两组输出各自必须完全重复，且改变状态必须改变动作。`evaluation.json.open_loop.state_response` 保存来源、状态及动作差值；干预动作不进入原开环指标。随机初始化、零学习率对照及 instruction-only smoke 不要求状态敏感。这项检查证明状态被消费，任务收益仍由上述独立门禁判定。

`report.json` 的 `recipe=learning`、`task_learning.proven`、`learning.physical_actions` 和`sample_order` 分别记录 recipe、真实任务收益、物理动作 loss 和实际采样证据；后续 RLT 应读取本次`full` 导出及 `assets.splits` 中的分离数据，不重新加载原始预训练权重。学习数值基准使用单独的 `tools/ci/fixtures/pi05_e2e/learning-baseline.json`，必须经真实 GPU 完整运行和审查生成；不存在时默认验收直接报错。只有显式传入 `--record-baseline outputs/.../candidate.json` 才能记录候选基准，且仍必须通过全部任务学习门禁；它不代表已核对过独立基准。

2026-10-23 已接入经独立审核的学习基准：随机初始化校准训练 7553 与独立普通训练 7654均完成全部 14 阶段，包含 8192 步训练、4096 步后恢复到 8192 步、零学习率对照、原生恢复状态和采样一致性检查。只修复首次 episode reset 后，固定 task 0 的最终试次 40–49在两次训练的独立评估 7660 / 7677 中均为初始 `0/10`、训练后 `7/10`、恢复后 `7/10`；完整训练与恢复训练的全部 10 个动作轨迹及任务结果一致。基线迁移审核 7678 保留原数值容差，提交 fixture 的 SHA-256 为 `71f165615e84321cd7031d7d9f82ccf0fe1c21f0626368c5125ad6e25658df98`。

这项证据来自 v13 的实际训练和 v15 的 reset 修正评估；fixture 分别记录二者来源，`independent_verification.formal_normal_pass=false` 明确表示未在 v15 源码上重新训练整个链路。它支持此固定单任务协议下的 SFT 学习效果，不证明完整 LIBERO 泛化、示范与 SDK 初始状态完全独立，或 RLT 第二阶段带来额外收益。普通 GPU workflow 仍须重新执行完整训练链并通过已提交基准。

### 历史工具：仅修复首次 episode reset 后迁移学习基线

`python -m tools.ci.archive.pi05_e2e_baseline_migration` 保留 2026-10-23 LIBERO
first-canonical-reset 修复的 CPU 证据审核。该工具已归档，供复查上述历史迁移；不是通用基线更新器，也不参与当前 ManiSkill 对照。审核仍要求本 checkout 的验收实现与历史源码快照逐文件哈希一致；后续验收代码变化时会拒绝审核，不能跳过该检查。它不启动训练或评估，不把旧源码训练标记为新源码训练，也不放宽普通 `pi05-learning` 的验收条件。源快照只允许该 handler 的已审核三行修复、测试和文档变化；独立 normal 快照所携带的旧 `learning-baseline.json` 可在仅评估快照中移除。模型、训练、数据、配置、其他推理代码变化均拒绝迁移。

输入 evidence JSON 包含 `training_output`、`training_source`、`evaluation_output`、`evaluation_source`、`evaluation_seal` 路径，以及 `training_report_sha256`、`evaluation_report_sha256`、`training_manifest_sha256`、`evaluation_manifest_sha256`。原训练须完成 random/full/prefix/resume/zero-LR 全部14阶段；纠正评估须加载该训练的
zero-LR/full/resumed 导出，完成固定40–49全部试次及外部开环，并保留原设置和 seal。工具复用原权重/恢复/采样/学习检查，重新核验 checkpoint、原生动作记录及实际数据文件。训练测量来自原始训练；任务测量来自修复后的真实评估，不能手改成功数。

```bash
python -m tools.ci.archive.pi05_e2e_baseline_migration candidate \
  --evidence /audit/calibration-evidence.json \
  --original-baseline /calibration/candidate-baseline.json \
  --output /audit/migrated-candidate.json

python -m tools.ci.archive.pi05_e2e_baseline_migration verify \
  --candidate /audit/migrated-candidate.json \
  --evidence /audit/independent-evidence.json \
  --output /audit/reviewed-learning-baseline.json
```

candidate 始终标记 `verified=false`。verify 必须收到另一真实完成训练的纠正评估，重新审核候选来源，并调用原 `check_baseline()`；缺失、未完成、复用校准训练、修改容差或回归均拒绝写出。输出拒绝覆盖已有文件。只有独立审核通过后才产生 `verified=true` 的 fixture 候选，再经代码审查接入 `tools/ci/fixtures/pi05_e2e/learning-baseline.json`。输出明确记录两次训练和纠正评估的摘要及 `formal_normal_pass=false`，不声称这是在修复源码上重新训练。普通 GPU workflow 仍执行完整训练链并验证已提交的 measured baseline。

runner 需要兼容的 CUDA、两张已分配 H800、系统 `libOSMesa`，以及隔离的 LIBERO 环境。准备 SDK和环境（不要把模拟器的依赖装进模型环境）：

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/libero
git -C /path/to/libero checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
uv venv --python 3.11 /path/to/libero-venv
uv pip sync --index-strategy unsafe-best-match \
  --python /path/to/libero-venv/bin/python tools/ci/pi05_libero_requirements.txt
uv pip install --python /path/to/libero-venv/bin/python --no-deps -e /path/to/libero
```

模型转换见[Golden Path](../golden_path.md)。准备一次 initializer 后计算并保存经核对的摘要；后续 CI 输入这个固定摘要，不在每次运行时用当前文件重新生成“期望值”：

```bash
uv run --no-sync python -c 'from pathlib import Path; from tools.ci.pi05_e2e import checkpoint_digest; print(checkpoint_digest(Path("/path/to/initializer")))'
```

在 Slurm 分配内复现同一入口，保留调度器的 `CUDA_VISIBLE_DEVICES`，不要手动使用其他作业的卡：

```bash
uv run --no-sync python -m tools.ci.pi05_e2e \
  --checkpoint /path/to/initializer --checkpoint-sha256 REVIEWED_DIGEST \
  --libero-root /path/to/libero --libero-python /path/to/libero-venv/bin/python \
  --output /path/to/new-run
```

添加 `--initialization random` 可执行完整随机初始化及零学习率对照；参考 checkpoint 仍提供结构、
tokenizer 和 normalization，但其模型权重不参与初始化。

默认下载到本次 output 下；无网络计算节点可先运行`python -m tools.ci.pi05_e2e_assets --root /path/to/cache`，再传 `--assets /path/to/cache`，缓存仍逐文件校验。`report.json` 记录源码摘要、环境、资产和分阶段退出码；`training.json` 与 `eval-*/evaluation.json` 保留完整结果。workflow 上传日志、
JSON 和视频。通过验收的 SFT 另上传可复用产物 `pi05-sft-<run_id>-<run_attempt>`，保留 7 天：包含 `report.json`、三个配置 YAML 及完整 portable `full/` 树，排除 `checkpoint-*` 优化器快照和固定批次 probe tensor。上传成功后删除本次临时目录；若已验收的 SFT 产物上传失败，保留本地目录。下载数据和模型不提交进仓库。

### 从 SFT 新产物继续执行 LIBERO RLT {#from-sft}

选择同一 workflow 的 `suite=pi05-rlt-e2e`，默认先完成上述全部 SFT 门禁，再消费本次 `full` 新产物。已有验收产物时，将上述 SFT artifact 解压到 runner 可访问的目录，或使用通过验收的 Slurm SFT 输出目录，把目录填入 `sft_output` 即可跳过重复 SFT。复用目录必须位于本次临时清理目录之外，RLT 不修改它。`initialization=random` 同样适用；不会重新加载原始官方权重。它复用共享 Trainer、RLinf 的
RLT actor/critic、MuJoCo simulator registry 和正式 HTTP 推理入口：

```text
通过验收的 SFT 产物 → 表征 encoder/decoder 训练 2 步 → 冻结 feature checkpoint
                   → VLA 在 trial 0 收集 1 回合真实轨迹 → 固定 replay 导入
                   → LIBERO 连续采样训练 2 回合
                   → LIBERO 训练 1 回合 → 完整快照 → 新进程恢复到 2 回合
                   → 同初始化 BC-only 原生对照 2 回合
teacher / 初始 actor / 完整 RLT / 恢复 RLT / BC-only
                   → 3 个 held-out 开环样本＋零动作基线
                   → 独立固定 LIBERO 两个闭环 case → 恢复一致性和学习证据分别判定
```

验收分为三层，报告分别判定：

| 层次 | 必须检查的证据 | 结论边界 |
| --- | --- | --- |
| 数学与更新因果 | 独立算式逐样本核对 TD target、Q1＋BC 梯度、终止/截断、短 chunk/padding、target 停梯度；同一数据交换奖励，关闭 Q、BC 和学习率 | 真实生产 loss 和 RLinf 更新循环符合这些确定性合同；解析小模型不是 LIBERO 成功证据 |
| 原生执行和恢复 | 真实表征训练、LIBERO journal→replay→learner、权重变化、完整状态精确恢复、导出及 HTTP 一致 | `report.passed` 对应此层和上一层；校准数值基线不能证明任务学会了 |
| 任务效果 | 同一独立初始状态比较 feature teacher、未更新 actor、Q＋BC actor、BC-only actor；开环另算零动作基线 | `behavior.task_learning.proven` 独立判定，未满足条件逐项列出；两个 case 不能替代全套 benchmark |

两种预算都仅训练新增的表示 encoder/decoder，冻结 SFT 的视觉、语言、动作网络及 bridge。验证逐个比较全部原有 tensor（包括 normalization buffer），表示训练不允许通过 dtype 转换掩盖差异。共享 checkpoint 保存流程携带实际使用的 prompt 文件；SFT、表示模块和 actor 导出必须保持本地
prompt 内容及 normalization 一致。只存在仓库同名模板而导出缺失本地文件，也会拒绝验收。闭环 teacher 直接加载原 SFT 产物。

`suite=pi05-rlt-learning` 自动使用随机初始化的 SFT learning recipe，并把任务效果设为硬门禁。它复用上述入口，按以下候选预算执行：

- 表示训练 256 步；在 38 条训练演示上提取参考动作，额外 3 条独立演示只用于 actor 验证。
- 动作编码范围只从训练集原始 teacher 输出拟合，保留 10% 余量；独立验证的越界目标直接失败，禁止裁剪目标或使用验证集重算范围。
- 使用共享 Trainer 拟合 actor 2,000 步，通过独立 episode 的误差及参考响应检查后才启动在线训练。
- 使用现有 `rollout.mode=vla` 在 trial 0–4 收集 5 回合，不更新 actor/critic；通过 `training.replay_import` 将同一份已确认轨迹导入各训练分支。warmup 不消耗后续 30 回合预算，replay 容量保留全部 warmup 和在线轨迹。
- 在线使用 trial 0–29，共 30 回合，每回合 64 次 critic / 16 次 actor 更新，batch 128；在第 15 回合保存并验证新进程恢复。actor chunk 和原生执行窗口均为 5，与 SFT 闭环一致；开环明确比较共同前 5 步，不填充短预测或目标。
- 同起点、同预算执行 BC-only；最终 teacher、初始 actor、RLT、恢复 RLT、BC-only 都评估 trial 40–49。

学习预算使用每个原生控制步 `gamma=0.995`、actor LR `3e-5`、critic LR `3e-4`，保留参考条件。开发集 trial 30–39 用于确定预算，最终 trial 40–49 不参与选择。这些是待 GPU 完整验收的候选配置，不能因为预算加长就宣称已成功。尚无审查通过的`rlt-learning-baseline.json` 时，普通运行提前失败；显式校准也必须先通过真实任务学习门禁，才写出候选基线。

`test_rlt_learning_contract.py` 随每次 push 在固定 RLinf 的 CPU job 执行，GPU canary 开始时再以`ENACTIVE_RLT_TEST_DEVICE=cuda` 实跑，任何 skip 都使门禁失败。奖励交换对照要求 actor 更新方向翻转；零奖励、Q 权重为零或双优化器学习率为零必须切断相应变化。预期值来自独立解析公式，不调用被测 TD helper 生成答案。

短链路在线训练 seed 为 `20261020`，每回合最多 220 步，actor chunk 为 10，batch 为 4，每回合执行
4 次 critic 和 1 次 actor 更新。轻量 actor 和 critic 从同一固定 seed 随机初始化，SFT 产物提供冻结表征与参考动作。训练固定使用 task 0 的 trial 0、1；全部评估固定使用 trial 2、3。短链路同样先收集 trial 0 的 1 回合 VLA 轨迹，以覆盖预热、导入及恢复，而不依赖随机 actor 首先获得成功。
warmup 与后续分支必须使用同一环境候选 episode 列表；只通过 `training.max_episodes` 限制预热次数，不要缩小 warmup 的 `env.mujoco.num_episodes`，否则 replay 导入会因环境合同不一致而拒绝。学习预算的 `trials_per_task=50` 保证训练 0–29 留在同一任务，不能直接沿用 smoke 的值 4。`run_episodes(episode_ids=...)` 在共享客户端选择明确 episode，既不改环境物理，也不替换 policy server。
LIBERO 提供真实终止和 success，奖励经 episode journal 进入 replay。没有人为注入成功标签；解析测试中的受控奖励单独标识。7D 末端动作与 8D proprio 使用 `direct_affine_v1`，不解释成
Cobot 关节角；详情见 [RLT 合同](../training/rlt.md)。

新增 BC-only 原生训练仅将 `q_weight` 设为零，初始模型、优化器、scheduler 和 RNG 必须与完整 RLT逐项一致，初始 replay 内容也必须精确一致。预热轨迹的动作来源保持 `vla`，检查源合同、每个 journal 文件摘要、原生执行回执和终止奖励；导入轨迹也计入训练与评估的初始状态重叠检查。未更新 actor 从 round 0 的真实快照通过公共 exporter 导出，不重新随机初始化。所有分支使用同一评估样本、推理设置和初始状态。完整/恢复分支还逐项比较模型、优化器、scheduler、三 worker RNG、环境游标、journal 和 replay；导出 actor 必须与训练快照精确一致。

任务效果门禁要求真实 replay 中同时有正奖励和零奖励，并证实正奖励被实际 critic batch 采样、随后发生带 Q 的 actor 更新。原生检查器默认要求 actor 有非零梯度，且权重和同步动作输出实际改变。实验性`mean` 预测＋`initial_actor` 目标的 Q=0 对照可显式使用`verify_online_run(..., expect_stationary_actor=True)`：只接受从原始目标精确初始化的全新训练，要求正 BC 权重、零 Q、零 reference dropout，以及每次 actor 更新的损失和梯度精确为零。每个原生检查点的 actor 权重与 buffer、每次同步的权重和动作输出都必须保持不变；
critic、target critic 仍必须实际更新，更新预算、回放、奖励和执行证据检查保持完整。该结果标记为 `stationary_control`，不能作为 actor 学习有效的证据。浮点 Polyak 更新的
target actor 不要求与初值逐位相等；完整恢复比较仍检查它的实际状态。

纯 Q 系数时序实验可向 `verify_online_run`、`verify_online_checkpoint` 和`compare_online_runs` 显式传入 `expected_actor_weight_schedule`；默认 `None` 保留原有常数权重门禁。该字典必须完整声明原生 `algorithm.actor_weight_schedule` 的 `enable=true`、`warmup_updates`、`ramp_updates`、`warmup_bc_weight`、`online_bc_weight`、`warmup_q_weight` 和 `online_q_weight`。仅接受原始 anchor 的 `mean` 预测、零 dropout、常数正 BC、预热 Q=0 到正的最终 Q；`expected_q_weight` 必须等于最终 Q 权重。它与全程 `expect_stationary_actor=True` 不能混用，也不接受改变探索噪声的公共`training.online_*` 时序合同。该入口只扩展验收，不修改训练算法或默认配置。

检查器按每条实际 `train/critic_updates - 1` 的绝对零基步数核对 Q、BC、enabled、warmup 和 ramp指标。RLinf 日志计数允许有限且数值精确为整数的 `int`/`float`，拒绝布尔值、小数和非有限值，校验后转整数计算边界；原始日志与完整/恢复事件精确比较保留原值。若预热为 W、ramp 为 R，则 s<W 时 Q=0；s≥W 且 R=0 时直接启用最终 Q，R>0 时乘以`min(1, (s-W+1)/R)`。actor 只在 s=0,4,8,… 更新，因此离网 W 的首次有效 Q 更新在`4*ceil(W/4)`，不能把恢复后的局部步数当作绝对步数。

首次有效 Q 之前，每次 actor 损失与梯度必须精确为零；所有已保存前缀 actor 权重和 buffer、原始 anchor、同步权重与动作 probe 必须精确不变。resume 会沿实际 `tracking.json.resume_source`核查已消费的原生前缀，不能仅检查当前段末端。每个零 Q 前缀 checkpoint 都通过现有原生
DCP/local-shard 解码器核对 learner 的完整 model 与 published `full_weights.pt` 精确一致，再检查 actor 参数和 buffer 未改变，防止只验证发布副本而漏掉原生状态漂移。启用后继续要求非零 actor 损失/梯度和实际权重及动作变化。全在预热区间的 prefix 或 resume 段标记为 `scheduled_stationary_prefix`，并仍要求 critic 和
target critic 更新；含有效 Q 的段标记为 `scheduled_active`，报告各段零 Q/有效 Q actor 更新次数。完整/前缀/恢复的 learner、target、optimizer、scheduler、RNG、replay 和更新事件精确比较保持不变。这些门禁证明实际执行符合预注册时序，不证明某个预热长度已经使 Q 成熟，也不替代任务效果门禁。

闭环必须保留 teacher/初始 actor/BC-only 已有成功，并在独立初始状态上取得额外成功；RLT 必须严格优于原 SFT。开环与零动作基线用于诊断；RL 的有效新动作不必更接近一条固定演示，因此模仿误差不作为 RLT 学习门禁。未经裁剪的 reference 越出 actor 可表达范围的比例另行报告。全零奖励、全部失败、仅 BC 能解释同样改善，都不能满足任务学习门禁。
GitHub summary 分别显示两种结论；短链路可用 `--require-task-learning` 加上硬门禁，
learning recipe 始终要求任务效果通过，未满足时返回非零且保留报告和视频。

`tools/ci/fixtures/pi05_e2e/rlt-random-baseline.json` 与 `rlt-pretrained-baseline.json`分别固定两个初始化入口的表征/actor/critic loss、梯度范数、开环指标和闭环结果。普通运行必须匹配对应数值基线；只有显式校准时才使用 `--record-baseline /path/to/candidate.json`，审查结果后再更新基线文件。连续训练与恢复之间的比较始终要求精确一致。

2026-10-21 输入序列化修复及表示冻结变更前的双 H800 标定，分别从随机初始化 SFT 和预训练 SFT 产物接续。下述为历史短链路证据，不代表变更后的当前实现已完成验收。每条链路实际执行 2 步表征训练、8 次 critic 和 2 次 actor 更新；完整状态恢复零差异，导出的
13 个 actor tensor（694,121 个参数）与最终训练快照精确一致，恢复后的开环动作及闭环轨迹也一致。随机/预训练入口的 normalized MAE 分别为 `0.52604392` / `0.48492645`；两个入口的两个闭环
case 均为失败（各执行 220 步）。这是新基线的首次标定，不是独立重跑通过旧基线，也不证明任务能力提升。

已有通过验收的 SFT run 可在 Slurm 双卡分配内直接接续；显式指定期望的 recipe、初始化方式及原始参考 initializer 摘要，防止把另一个测试套件的产物误接入：

```bash
uv run --no-sync python -m tools.ci.pi05_rlt_e2e \
  --sft-output /path/to/passed-sft-run \
  --recipe smoke --initialization random --checkpoint-sha256 REVIEWED_DIGEST \
  --libero-root /path/to/libero --libero-python /path/to/libero-venv/bin/python \
  --output /path/to/new-rlt-run
```

`learning` 套件改用 `--recipe learning --initialization random`。接续要求当前 schema v2 的 SFT receipt、匹配的 recipe 设置、配置文件摘要、portable 权重及输入资产摘要，以及已通过的独立数值基线；learning还要求真实任务门禁通过。旧 receipt 不做兼容推断。只有 RLT 也显式传入 `--record-baseline`，才接受
SFT 的显式校准产物，任务门禁仍不放宽。新运行重新校验固定下载资产，并重绑新目录中的数据和统计路径，不依赖原机器的绝对路径；报告保留原 SFT 源码、receipt 和模型摘要。无外网的计算节点可像 SFT 一样显式传 `--assets /path/to/verified-cache`；先在联网节点用`tools.ci.pi05_e2e_assets` 下载同一 recipe 的资产。接续仍逐文件核对 SHA-256、数据划分和统计来源，缓存不改变验收口径。

`report.json` 保留 SFT 产物摘要及分阶段结果，`learning-contract.xml` 保留 GPU 解析测试明细；`training_updates.jsonl`、`actor_sync.jsonl`、`eval-*/evaluation.json` 与训练/评估视频作为 workflow artifacts 上传。完整快照只留在本次临时运行目录用于检查；可复用 SFT artifact 上传成功后，本次临时训练快照随目录清理。

### 定期导航 Canary

定期 canary 使用以下 repository variables：

| Variable | 含义 |
|---|---|
| `ENACTIVE_CANARY_CHECKPOINT` | self-hosted runner 可访问的真实 checkpoint |
| `ENACTIVE_CANARY_PROMPT` | 仓库相对 prompt 路径 |
| `ENACTIVE_CANARY_HABITAT_PYTHON` | Habitat 环境 Python |

未配置 checkpoint 时定期任务会明确跳过，不会退化成 tiny fixture。固定样本 index、Habitat
episode id 和阈值应由维护者在 workflow 中审查后更新，避免每次 PR 改变回归口径。

### 原生训练完成后的导出恢复

`verify_online_checkpoint` 可审核导出失败前已经完整保存的原生训练，不能替代`verify_online_run` 的真实 `result.json` 门禁。它要求 fresh run 的逐回合`metrics.jsonl`、worker PID、CUDA 使用记录、完整 checkpoint、预算和 journal 相互一致，并复用原生更新、同步、replay、critic 和可选 stationary BC 或显式 actor 权重时序检查。返回 `native_training_verified=true`，同时明确 `export_verified=false`、`original_run_success_verified=false`；不写入或补造原运行结果。

恢复导出必须写入新目录，使用实际最终 snapshot 的 actor tensors。现有`export_initial_actor` 可接收完整的任意轮 snapshot；参考 policy 仅提供与原生合同精确匹配的 actor config，不提供权重。仍须独立检查导出 actor、冻结表征和 checkpoint，保留原失败任务及部分导出，不能把恢复成功改写成原任务成功或任务学习成功。

### LIBERO 固定初态的 SDK 生命周期

`LiberoEnvironmentProfile.reset` 在后续 episode 重建 native worker；首个 reset 复用 catalogue worker，保持 seed、task/trial、init-state、稳定步和动作预算。`test_libero_reset_lifecycle.py` 使用会推进 fixture RNG、且 flat 状态恢复不覆盖 fixture 的 SDK 替身，验证同 client 经前序 reset/动作后与新 client 的图像、
fixture/proprio 一致，并覆盖 reset 失败清理、显式 close、catalogue 漂移和参数保持。现有 MuJoCo client 合同与 RLT fresh-process resume 测试继续适用。

2026-10-23 的固定训练 trial00–02 SDK 对照观察到：旧共享 worker 的后续初态 RGB/depth 与 fresh worker不同，proprio 和保存动作回放的原生收据一致。这支持修正 reset 生命周期；尚未证明它是 RLT 开发集退化原因。修复后的真实 SDK 对照须单独验收。新旧后续 reset 观测可能不同，因此学习效果比较必须对 teacher、初始 actor和候选使用同一冻结评估协议，不能改写旧记录或仅重评候选后宣布提升。

原版 Stage1 的 `--stem-fsdp-call-fix` 必须与 `--paired-rng` 同用，明确标记为**修正后的 RLinf 参考实现**。工具仅在隔离目录复制并校验 pinned SigLIP 源码，将绕过独立 FSDP stem owner 的 functional convolution 改为 `self.stem(x.float())`。
clean 上游 checkout、原包装和裁剪分组、默认无 flag 行为均不变。限定 FP32 stem、
NO_SHARD、无 autocast/FSDP dtype casts；实际 worker 校验已加载模块、模型类和
forward 来源，真实 Conv2d 调用再检查输入及权重精度。配置、补丁和运行模块 digest写入 receipt，checkpoint resume 绑定同一源码身份。该修复需要真实多卡归约与更新验证，不能将 CPU 前向相等或短轨迹通过称为任务学习已成功。
