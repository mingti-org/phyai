# Understander

`model_type=understander` 由 VLM 直接预测离散动作 Token，再由动作分词器还原连续动作。`UnderstanderModel` 只有可训练的 `understander` stream，不创建独立 `generator`。π₀-FAST 是这一架构的外部模型案例。本实现支持从普通 VLM 初始化，也支持将官方 π₀-FAST Orbax 权重导入同一架构；训练、推理和 checkpoint 均复用 Enactive 主链。官方导入保留来源 Token 合同，不声明 JAX 与 PyTorch BF16 完整前向逐位一致或真实机器人闭环 parity。

## 定位与边界

可选 backend 为 `paligemma`、`paligemma2`、`qwen3_vl`、`qwen3_5`、`gemma3`，与配置模板独立；`auto` 从 VLM 配置解析，PaliGemma2 通过嵌套 Gemma2 文本配置识别。当前仓内配置使用 PaliGemma。五种后端共享动作 Token 训练与解码合同。Qwen3.5 当前采用完整序列重算的自回归生成，尚无原生增量 KV cache，因此长动作序列的推理开销更高。视觉可选择 `native` 或共享 `video_vit`；五种后端都通过同一视觉记忆 adapter 编码历史，原生 VLM 继续负责动作 Token 的训练与生成。state 通过 `state_input_mode: und` 进入 prompt。本家族没有生成器，`gen` 和 `both` 状态路由没有接收端，仍明确拒绝。本家族暂不提供 geometry/cognitive memory、历史动作 Token、动作前缀 RTC、独立 generator、flow-matching 参数或 generator 采样后处理。

普通 PaliGemma 初始化和官方 π₀-FAST 导入共用一份模型结构配置，训练时用 `--init` 选择已准备的权重。通过 `enactive openpi convert-fast` 导入官方模型的完整权重、词表与动作 codec，并使用来源配套的 H/D、Prompt 和归一化合同，才对应 π₀-FAST 导入模型；该对应关系不等于完整 BF16 数值或闭环 parity。统一分类见[外部模型对应关系](index.md#external-model-correspondence)。

实现入口是 `enactive/modeling/models/understander/{config,model,runtime,init_export}.py`。配置可解析和 CPU contract 测试证明接线与数值行为，不代表完成真实训练或闭环效果评测。

## 核心结构与数据流

```mermaid
flowchart LR
    observation[图像、指令、归一化状态] --> vlm[VLM]
    vlm --> tokens[自回归动作 Token]
    tokens --> codec[动作分词器解码]
    codec --> actions[归一化动作块]
    actions --> canonical[公共反归一化与 canonical 输出]
```

`pi_fast` 使用 DCT+BPE 有损压缩，`nvidia` 使用逐元素量化。普通 VLM 初始化使用新增动作词表的实际 Token ID；官方导入保留 PaliGemma SentencePiece 的原有保留词表映射与后缀格式。两条初始化来源最终都从 checkpoint 恢复分词器、Token 合同、归一化和完整 Horizon。

物理训练数据通过通用 `build_training_feature_adapter(checkpoint_metadata=...)` hook 接入。数据 owner 提供物理 `modalities`；模型 runtime 据此构建或校验 `policy_input`，并保存相机顺序、state/action 维度、表示与预处理合同，供在线恢复使用。

## 配置与预设

| CLI Model 别名 → 正式入口 | Model YAML 完整文件名 | 结构、用途与限制 |
|---|---|---|
| `pi0-fast` → `understander-paligemma-native-und` | `enactive_understander__paligemma_native_und_state.yaml` | PaliGemma native 视觉 + und state + 自回归动作；从普通 VLM 创建 init checkpoint，action width 32、state prompt 最多 32 维、动作 Token 上限 256；Horizon 从 Data 固化 |

普通初始化和官方导入共用 `autoregressive-action-fast` Runtime。官方导入须显式将 `runtime.prompt_path` 设为 `scripts/configs/prompts/action_token_state_instruction.py`。[转换与训练命令](#official-fast-import) Runtime 使用包内 `pi_native` DCT+BPE 资产、纯动作 CE、全量训练 VLM，关闭 bridge/DiT 训练。普通初始化复用 `openpi_pi05_state_instruction.py` 的归一化状态与指令格式；物理数据的相机数量与顺序从 modalities 固化到 `policy_input`，示例关节数据使用三个视角。Runtime 显式发布 `artifact.online_policy_contract: manipulation`。

下面的 H50 示例从普通 PaliGemma 准备的 `--init` checkpoint 开始训练。

```bash
enactive model explain pi0-fast
enactive config validate --model pi0-fast \
  --data scripts/configs/data/joint_position__red_cube_on_green__h50.yaml \
  --runtime autoregressive-action-fast
enactive train pi0-fast \
  scripts/configs/data/joint_position__red_cube_on_green__h50.yaml \
  --runtime autoregressive-action-fast \
  --init "$INIT_CHECKPOINT" \
  --dry-run --print-cmd
```

检查解析结果后，移除 `--dry-run` 即走统一训练入口。这里的 H50 只来自示例 Data；模型与 Runtime 文件不绑定 Horizon，也不绑定 GPU 数。

| 字段 | Owner 与持久化 |
|---|---|
| `model_type: understander` | 模型 registry 与 checkpoint `config.json` 的唯一架构身份 |
| `action_dim` | 模型动作宽度，默认 32，固化到 checkpoint |
| `action_token_max_length` | 模型动作 Token 序列上限，默认 256，固化到 checkpoint；不是动作 Horizon |
| `action_horizon` | 训练 Data 唯一声明，经 exporter 固化到 checkpoint；已有 checkpoint 暂不支持 Horizon retarget |
| `state_input_mode: und` | 模型固定的状态路由，checkpoint 恢复 |
| 状态提示宽度 | 新训练从 Data 的有效状态形状推导，续训和部署从 checkpoint 恢复 |
| `fast_tokenizer_type` / `fast_bpe_dir` | Runtime 选择 `pi_fast` 或 `nvidia`；checkpoint 的 `action_tokenizer_config.json` 固化恢复信息 |
| `objectives.action` / `objectives.language` | Runtime 选择两个独立训练目标与权重 |

## 训练、推理与校验

### 训练合同与目标权重

训练仍走 `train_enactive.py → VLACoTrainer → model.forward()`。普通 VLM 初始化路径从共享 `action_input.action` 读取归一化动作，经 runtime 选择的 tokenizer 编码，追加 `fut_start / codes / fut_end` 序列。`fut_start` 是训练与推理共用的已知前缀，CE 只监督动作 code 与 `fut_end`，返回为 `loss_action`。无效动作标量先归零编码；完全无有效动作的样本不产生动作 CE。独立 LM-only 样本的可选语言交叉熵返回为 `loss_lm`。当前推理不生成 CoT，因此同一个动作样本不接受额外语言 labels，避免使用推理时不存在的教师文本条件。模型 forward 支持独立语言样本；共享 collator 的 VQA 混训还要求 backend 适配的 `chat_template` recipe，本页默认 `raw_text` recipe 只用于动作样本。

因此 `runtime.objectives.action: 1.0`、`language.weight: 0.0` 是纯动作训练。使用 CE 并不把动作目标变成语言目标；关闭 action 会同时关闭动作监督所需的数据合同。默认 `context_mix: {none: 1.0}`，模型直接构建动作目标，不要求 collator 生成 future-context labels。动作 CE 保持共享 Trainer 的 action loss 汇总口径，不使用辅助语言 CE 的全局 token 分母。

### 推理与保存

外部只调用 `model.get_action()`；eval 和 canonical policy server 复用既有入口、归一化与动作解码 hooks。模型在同一 VLM decoder 中自回归生成动作 Token，输出 `[batch, action_horizon, action_dim]` 的归一化动作后再进入公共反归一化路径。不新增 policy server、client 或模型专属 Trainer。

当前采用确定性贪心解码。缺失结束 Token、空动作、词表外 code、不能完整还原到 `H×D` 的序列或非有限动作都会报错，不通过补零/截断把畸形生成静默转换成控制量。

模型权重保存在 `understander.*`，配置、processor、Prompt、动作 tokenizer sidecar 与归一化通过现有 checkpoint 生命周期发布。动作 Horizon 与 tokenizer 配置必须一致；初始化 checkpoint 只提供模型资产；训练产物或显式提供完整部署资产的转换产物包含真实归一化与在线服务合同。

### 官方 π₀-FAST 权重导入 {#official-fast-import}

统一入口为 `enactive openpi convert-fast`，离线 importer 位于 `tools/openpi/convert_openpi_fast_to_policy.py`。它读取官方 Orbax 参数，映射 SigLIP 与 Gemma 张量到同一个 `UnderstanderModel`。每次转换严格检查源/目标参数覆盖、shape 与完整加载，并保存自包含 processor、SentencePiece、FAST 和模型配置。扫描层 QKV、MLP、词表等重排的逐元素证据来自小型 fixture 测试，不是每次转换额外运行的参考前向。正式 train/eval/server 不依赖 OpenPI checkout 或 JAX。

先安装可选导入依赖；该组只增加 Orbax/JAX CPU checkpoint 读取能力：当前固定 Orbax `0.11.22`、JAX/JAXLIB `0.6.2`，已在 Python 3.10 的真实 Orbax SDK 转换测试中验证。

```bash
uv sync --group checkpoint-import
enactive openpi download pi0-fast-base --output-dir outputs/openpi/pi0_fast_base
enactive openpi convert-fast \
  --openpi-checkpoint outputs/openpi/pi0_fast_base \
  --policy-tokenizer /path/to/paligemma_tokenizer.model \
  --action-dim 32 --action-horizon 32 \
  --output-dir output/policy-init-understander-paligemma-pi0-fast
```

上例导出官方 base 的初始化 checkpoint。训练时将其输出路径传给 `--init`。H/D 必须与选定来源模型或微调目标的合同一致，不能从权重形状猜测。输出目录必须不存在或为空；转换器在读取模型权重或写入产物前拒绝非空输出，防止覆盖已有 checkpoint。官方公开了 `pi0_fast_base` 与 `pi0_fast_droid`；DROID 配置为 D8/H10，基础类默认 D32/H32。源路径与参数依据 [OpenPI README](https://github.com/Physical-Intelligence/openpi#model-checkpoints) 和[官方配置](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)。

需要发布带真实归一化和机器人输入合同的策略时，显式成对提供统计与 `policy_input`：

```bash
enactive openpi download pi0-fast-droid --output-dir outputs/openpi/pi0_fast_droid
enactive openpi convert-fast \
  --openpi-checkpoint outputs/openpi/pi0_fast_droid \
  --policy-tokenizer /path/to/paligemma_tokenizer.model \
  --action-dim 8 --action-horizon 10 \
  --asset-id droid \
  --policy-input-json /path/to/verified_policy_input.json \
  --output-dir outputs/openpi/policy_fast_droid
```

`--asset-id` 显式选中源 `assets/<asset-id>/norm_stats.json`；也可以用 `--normalization-json` 提供准确的统计文件，两者互斥。统计与 `--policy-input-json` 同时提供时发布 `converted_policy`，均未提供时发布 `initialization`，只提供一项会报错。`policy_input` 必须真实声明相机顺序、state/action 维度、归一化和图像预处理，不能用占位统计或假定机器人维度补齐。物理 state 维度与 action 维度可以不同。

| 参数 | 合同 |
|---|---|
| `--openpi-checkpoint` | 本地官方 checkpoint 根目录或 Orbax `params/` |
| `--policy-tokenizer` | 官方 PaliGemma SentencePiece `.model` 文件，显式提供并归档 |
| `--processor-path` | 可选 processor 资产目录，不作为模型权重来源 |
| `--action-dim` / `--action-horizon` | 必填动作宽度与完整 chunk 长度 |
| `--action-token-max-length` | 生成后缀预算，默认 256 |
| `--max-token-len` | 非图像前缀文本上限，默认 250，作用于指令与 state 前缀；动作后缀独立受 `--action-token-max-length` 约束 |
| `--dtype` | 保存权重 dtype，默认 `float32`，可选 `bfloat16` |
| `--max-shard-size` | 保存分片上限，默认 `5GB` |

官方 FAST 使用 `Task/State` 前缀、完整 `Action: ` 起始文本、动作 code 和 `|` / EOS 后缀。官方训练 tokenizer 的 `max_token_len` 裁剪完整非图像序列；Enactive 只对前缀应用这个上限，训练始终保留完整动作后缀。后缀超过 `action_token_max_length` 时直接报错，不复刻官方总长度裁剪动作目标的行为。转换保留原 SentencePiece 词表及动作保留区，不把已有动作权重重新初始化为新增 Token。导入的 FAST codec 保存 `clip_input: false`，归一化范围外的动作值保留到 DCT 编码；继续训练从 sidecar 恢复。普通初始化与未保存该字段的旧工件默认 `clip_input: true`。这些差异固化为来源中立的 `action_token_layout`：`code_token_ids`、`prefix_token_ids`、`suffix_token_ids` 和 `prefix_is_condition`。普通初始化把动作起始标记作为已知条件；官方导入的 Action 起始文本属于模型预测目标。训练恢复沿同一词表，不重新 resize 或替换 codec。PaliGemma 的位置偏移与整段 newline 分词由 checkpoint 的 VLM backend 配置恢复；部署图像使用 `policy_input.image_resize_mode: pad` 等比缩放加黑边，不以 stretch 代替。

`conversion_report.json` 记录逐源 leaf 到目标 tensor 的映射、shape、源/目标数目、未映射或加载缺失项，以及产物阶段、H/D 和 Token 预算。转换后的工件继续使用统一 `understander` 的 train/eval/online 入口，不注册来源同名模型。

base 导入后的微调复用 `autoregressive-action-fast` Runtime，并选择导入合同的 Prompt。`/path/to/matching_data__h32.yaml` 是用户的真实 Data 配置，必须声明 `action_horizon: 32`；不新增来源专属 Data：

```bash
enactive train pi0-fast /path/to/matching_data__h32.yaml \
  --init output/policy-init-understander-paligemma-pi0-fast \
  --runtime autoregressive-action-fast \
  --set runtime.prompt_path=scripts/configs/prompts/action_token_state_instruction.py \
  --dry-run --print-cmd
```

使用 DROID 或其他已转换 checkpoint 时，按来源选择 `--init` 和与该权重匹配的 `model.action_dim`。例如 DROID 使用 `--init outputs/openpi/policy_fast_droid`、`model.action_dim=8`，并换成匹配 H10 的 Data。训练使用 Data 解析出来的状态提示宽度。转换产物的部署配置提供来源策略的状态宽度、视角、图像预处理和归一化。转换时另选的 `action_token_max_length` 也须保持一致。这些维度覆盖不能把 base 权重变成 DROID 策略；必须加载真实 DROID 转换权重，视角、图像预处理与归一化从该 converted checkpoint 的 `policy_input` 和 sidecar 恢复。Model 与 Runtime 都不声明 Horizon。默认 Runtime 的 pi0.5 Prompt 已含 `Action: `，官方导入的 `prefix_is_condition: false` 要由模型生成这段文本，所以必须覆盖为 `action_token_state_instruction.py`，不能重复预置 Action 前缀。训练读取 Runtime 的显式 Prompt，不会自动以 checkpoint Prompt 取代它；保存后的 eval/online 从 checkpoint 恢复。无需复制新的 Runtime preset。来源细节见[官方 tokenizer](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py)。Prompt/分词和参数映射通过，并不等价于完整 JAX/HF BF16 数值或机器人闭环已经对齐；底层算子的 BF16 舍入仍可能不同，完整 checkpoint 前向与部署效果需独立验证。
