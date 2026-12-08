# OneVLA Interpretability Tools

## 文件

| 文件 | 功能 |
|---|---|
| `onevla_build_replay_manifest.py` | 闭环快照样本构建内部/调试工具；标准分析入口使用 `--source dataset` 或 `--source closed_loop` |
| `onevla_replay_common.py` | 公共闭环快照 loader、policy forward、metric、plot、runner；不是推荐直接入口 |
| `onevla_analyze_text_perturbations.py` | 指令扰动：shuffle / empty / generic / opposite instruction |
| `onevla_analyze_image_perturbations.py` | 全图扰动：image shuffle、全灰图、噪声图 |
| `onevla_analyze_temporal_perturbations.py` | 当前帧/历史帧扰动：当前帧置灰/噪声/早期帧替换，历史帧 shuffle/reverse/gray，current-only |
| `onevla_analyze_semantic_proxy_occlusion.py` | 固定 semantic proxy 区域遮挡：center doorway、left/right exit、far center、floor path |
| `onevla_analyze_grid_occlusion.py` | 当前帧网格遮挡 |
| `onevla_probe_token_attention.py` | Qwen-VL attention 与 DiT cross/self attention token 占比 |
| `onevla_summarize_replay_sensitivity.py` | 聚合多个闭环快照扰动 JSON/JSONL，输出统一敏感度表 |
| `onevla_analyze_visual_to_action_transfer.py` | 按 `sample_id` 合并 attention probe 与 perturbation metrics |

## 重点指标

- `first_r2r_l2`
- `chunk_r2r_rmse`
- `first_action_changed`
- `action_hamming`
- `dit_cross_mean.image/text/action_marker`
- `dit_self_mean.future_tokens/action_tokens`
