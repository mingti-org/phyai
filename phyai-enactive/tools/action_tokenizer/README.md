# action tokenizer 工具

这里放 action tokenizer 资产生成和诊断工具。它们不是正式训练入口，但生成的资产会被训练/eval 通过 runtime config 读取。

## PI-FAST action BPE

`train_pi_fast_action_bpe.py` 从 normalized action 分布训练 PI-FAST 兼容的 ByteLevel BPE merge 表，不改变运行时预处理：

```text
normalized action [-1,1] -> DCT -> round(coeff * scale) -> char stream -> BPE
```

示例：

```bash
uv run tools/action_tokenizer/train_pi_fast_action_bpe.py \
  --data-config scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml \
  --output-dir enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1 \
  --num-samples 200000 \
  --action-dim 4 \
  --vocab-size 2048 \
  --scale 10 \
  --min-token -354
```

训练 runtime 可显式指定：

```yaml
fast_tokenizer_type: pi_fast
fast_bpe_dir: enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1
```

当前 Enactive 默认 `pi_fast` 已指向 `enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1`；
`fast_bpe_dir` 留空时也会使用这套 VLN h16 词表。原 PI 发布词表保留在
`enactive/modeling/components/fast_tokenizer/bpe_assets_pi_native/`，仅用于消融。

注意：换 BPE 资产会改变 `<nav_bpe_i>` 的语义，应作为单独实验训练；不要把使用 PI 原版 BPE 训练过的 checkpoint 静默 resume 成新 BPE。
