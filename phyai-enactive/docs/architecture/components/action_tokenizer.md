# 动作分词器

Action Tokenizer 是 `runtime` scope 的通用组件，负责在归一化连续动作序列与离散 code 之间转换。它为 Prompt 提供历史动作 Token，也可以生成未来动作 Token 作为 VLM 辅助监督。`model_type=understander` 还用同一组件构建动作主监督，并将 VLM 预测的 code 解码为连续动作。

它不拥有动作坐标、canonical transform、normalization、continuous action target 或 generator horizon；这些公共语义由[模型输入、动作与上下文](../../action_context/index.md)定义。

## 实现

公共实现位于 `enactive/modeling/components/fast_tokenizer/`：

| 配置值 | 实现 | 方法 | 主要用途 |
|---|---|---|---|
| `pi_fast` | `PIFastTokenizer` | DCT 系数序列 + BPE | 更紧凑的轨迹 Token 和 Pi/FAST 路径 |
| `nvidia` | `NvidiaBinningTokenizer` | 每个动作维度独立 uniform binning | Alpamayo-style action Token 基线 |

两个实现共享 `ActionTokenizerBase`，并由 `create_action_tokenizer(...)` 唯一 factory 构建。禁止让模型、collator 或推理 handler 按类型分别实例化实现。

## 配置与发现

Action Tokenizer 由 train runtime 选择，不是 model YAML 的结构字段：

```yaml
runtime:
  fast_tokenizer_type: pi_fast
  fast_bpe_dir: enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1
```

`K_hist/H_fut` 与有效 action horizon 对齐，`action_dim` 来自动作合同，`with_summary` 跟随 Summary pipeline。不要在 model YAML 再写一套 horizon 或 BPE 路径。

通过统一组件 catalog 查询当前实现：

```bash
enactive model components --kind action_tokenizer
enactive model components --scope runtime --model-type layerwise
```

`enactive model compose` 只输出 model YAML，因此拒绝 runtime-scope 组件。训练完成后，评估和部署从 checkpoint 的 `action_tokenizer_config.json` 恢复，不能根据当前仓库默认值重建。

## 运行链路

![Train Runtime 构建 Action Tokenizer，经 Prompt 与 Collator 生成历史和未来动作 Token，并将配置写入 Checkpoint Sidecar，供 Eval 与 Server 恢复。](../../assets/images/architecture/action-tokenizer-lifecycle.png)

*动作分词器的唯一生命周期：训练 runtime 选择实现，checkpoint sidecar 固化语义，评估与服务只负责恢复。*

`action_tokenizer_config.json` 固化 tokenizer 类型、`K_hist`、`H_fut`、delimiter、可选 Summary Token 和 portable asset ID。`pi_fast` checkpoint 不保存个人 `bpe_dir`：保存时转换为已注册的 `bpe_asset` ID，加载时从安装包内解析。未知自定义目录必须先注册为 portable asset。

Action Tokenizer 挂到 `model.understander`，但这只是统一生命周期接线，不代表 tokenizer 属于某个 VLM backend。layerwise 与 conditioned 的 tokenizer-aware Prompt 路径复用同一组件与 sidecar 合同。

`understander` 的动作 tokenizer 由模型能力声明为必需，即使 Prompt 不含历史动作 slot 也会接线。它使用实际 token ID 与 code 的双向映射，不假定 HF Token ID 连续。动作 Token CE 属于`runtime.objectives.action`；语言目标权重为 0 不会关闭动作分词器。

官方 π₀-FAST 导入使用 checkpoint-owned `action_token_layout.code_token_ids` 绑定原 SentencePiece保留词表，并记录完整 prefix/suffix 和 `prefix_is_condition`；它继续使用 `pi_fast` 的 DCT+BPE。导入的 codec 保存 `clip_input=false`，保留官方对归一化范围外动作的编码；继续训练从 checkpoint恢复该设置。既有 checkpoint 未记录此字段时默认 `true`，维持原有 `[-1, 1]` 裁剪行为。普通 VLM 初始化默认沿 added-token 映射。训练恢复导入工件时保留原词表，不再新增动作 Token，也不允许换成不匹配的 codec。两种词表布局都由同一个模型 forward/get_action 消费。

## Owner

| 路径 | 职责 |
|---|---|
| `enactive/modeling/components/fast_tokenizer/base.py` | tokenizer 抽象合同 |
| `enactive/modeling/components/fast_tokenizer/nvidia_binning_tokenizer.py` | uniform-binning 实现 |
| `enactive/modeling/components/fast_tokenizer/pi_fast_tokenizer.py` | DCT+BPE 实现 |
| `enactive/modeling/components/fast_tokenizer/__init__.py` | supported types、唯一 factory 和 sidecar loader |
| `enactive/modeling/components/catalog.py` | `action_tokenizer` 的 runtime-scope 发现 metadata |
| `enactive/training/sft/action_tokenizer_wiring.py` | processor、model、collator 接线与 sidecar 写入 |
| `enactive/core/checkpoint/action_tokenizer_assets.py` | portable BPE asset registry |
| `enactive/modeling/models/common/enactive_base.py` | model 上统一的 attach/get 调用面 |

## 边界检查

- tokenizer 输入必须是与 continuous target 相同口径的 normalized action。
- Prompt recipe 必须显式提供 `hist_tokens` layout slot，不能从 recipe 文件名推断能力。
- checkpoint 加载必须恢复 tokenizer 类型、horizon 和 special tokens，并同步 resize processor/model embeddings。
- tokenizer 不选择数据 profile，不实现 action transform，也不定义模型 attention。
