# InternVLA-N1 Interpretability Tools

## 文件

| 文件 | 功能 |
|---|---|
| `internvlan1_replay_common.py` | 公共闭环快照 loader、policy forward、metric、plot、runner；不是推荐直接入口 |
| `internvlan1_analyze_text_perturbations.py` | 指令扰动：wrong / empty / generic / opposite instruction |
| `internvlan1_analyze_image_perturbations.py` | 全图扰动：换样本图像、全灰图、噪声图 |
| `internvlan1_analyze_temporal_perturbations.py` | 当前帧/历史帧扰动：当前帧置灰/噪声/早期帧替换，历史帧 shuffle/reverse/gray，current-only |
| `internvlan1_analyze_grid_occlusion.py` | 当前帧网格遮挡 |
| `internvlan1_analyze_semantic_proxy_occlusion.py` | 固定 semantic proxy 区域遮挡：center doorway、left/right exit、far center、floor path |
| `internvlan1_analyze_visual_to_action_transfer.py` | 聚合闭环快照扰动 summary，比较视觉扰动是否传到 pixel goal、NavDP trajectory 和离散动作 |
| `internvlan1_summarize_replay_sensitivity.py` | 聚合多个闭环快照扰动 JSON，输出统一敏感度表 |
| `internvlan1_check_action_bridge.py` | 检查 text action、pixel goal、NavDP trajectory-to-action 的一致性 |

## 重点指标

- `pixel_delta_px`
- `traj_endpoint_delta_m`
- `action_edit_distance`
- `latent_l2`
- `latent_cos_delta`
- `first_action_mismatch_rate`，来自 `internvlan1_check_action_bridge.py`
