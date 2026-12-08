# tools/model_interpretability

这里放模型可解释性和行为分析工具，重点回答模型依赖了哪些输入、注意力如何流动、视觉/历史/语言信息是否真的影响动作输出。

本文里“闭环快照离线复测”指的是：把 Habitat 闭环测试中某一步保存下来的图片、历史帧、指令和状态快照，离线重新喂给模型，再做遮挡、换图、换指令等扰动。它不是重新跑完整 Habitat 环境，也不是继续执行那条 episode；目的只是判断某个失败时刻的模型动作到底受哪些输入影响。

命名约定：

- `enactive_*.py`：layerwise action-flow / conditioned 通用。
- `enactive_action_flow_*.py`：layerwise action-flow 专属。
- `onevla_*.py`：OneVLA。
- `internvlan1_*.py`：InternVLA-N1。

少数内部脚本文件名里仍有 `replay`，它只表示“闭环快照离线复测/复放”，不是重新跑完整闭环环境。

## 全量脚本功能矩阵

横轴是三类模型，纵轴是脚本功能。每个 `tools/model_interpretability` 下的 Python 脚本都至少出现在下面一个单元格里。

| 脚本功能 | Enactive / LayerwiseModel / ConditionedModel | OneVLA | InternVLA-N1 |
|---|---|---|---|
| 统一样本源 loader | `tools/model_interpretability/sample_sources.py` | `tools/model_interpretability/sample_sources.py` | `tools/model_interpretability/sample_sources.py` |
| 公共闭环快照 loader / runner | 不需要独立公共脚本 | `tools/model_interpretability/onevla/onevla_replay_common.py` | `tools/model_interpretability/internvla_n1/internvlan1_replay_common.py` |
| 闭环快照样本构建内部库 | 不需要独立清单脚本 | `tools/model_interpretability/onevla/onevla_build_replay_manifest.py` | 直接读取 Enactive 闭环快照，无独立清单脚本 |
| 文本扰动 | `tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py` | `tools/model_interpretability/onevla/onevla_analyze_text_perturbations.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_text_perturbations.py` |
| 图像扰动 | `tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py` | `tools/model_interpretability/onevla/onevla_analyze_image_perturbations.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_image_perturbations.py` |
| 当前帧 / 历史帧扰动 | `tools/model_interpretability/enactive_analyze_visual_interventions.py`<br>`tools/model_interpretability/enactive_ablate_history_video_context.py` | `tools/model_interpretability/onevla/onevla_analyze_temporal_perturbations.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_temporal_perturbations.py` |
| 网格 / 像素遮挡 | `tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py`<br>`tools/model_interpretability/enactive_visualize_generator_attention.py` | `tools/model_interpretability/onevla/onevla_analyze_grid_occlusion.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_grid_occlusion.py` |
| 语义 proxy 区域遮挡 | `tools/model_interpretability/enactive_analyze_visual_interventions.py` | `tools/model_interpretability/onevla/onevla_analyze_semantic_proxy_occlusion.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_semantic_proxy_occlusion.py` |
| attention / token 占比 | `tools/model_interpretability/enactive_analyze_eval_attention.py`<br>`tools/model_interpretability/enactive_action_flow_analyze_attention.py`<br>`tools/model_interpretability/enactive_replay_snapshot_attention.py`<br>`tools/model_interpretability/enactive_analyze_realworld_explain.py` | `tools/model_interpretability/onevla/onevla_probe_token_attention.py` | 不适用当前工具；InternVLA-N1 不是 Qwen hidden states cross-attend 到 DiT action token 的结构 |
| action / future token 自注意力 | `tools/model_interpretability/enactive_analyze_action_future_self_attention.py` | `tools/model_interpretability/onevla/onevla_probe_token_attention.py` | 不适用当前工具；需要另写真实 NavDP/VLM hook，不能套 OneVLA 逻辑 |
| 视觉信息是否传到动作侧 | `tools/model_interpretability/enactive_prove_visual_info_transfer.py` | `tools/model_interpretability/onevla/onevla_analyze_visual_to_action_transfer.py` | `tools/model_interpretability/internvla_n1/internvlan1_analyze_visual_to_action_transfer.py`<br>`tools/model_interpretability/internvla_n1/internvlan1_check_action_bridge.py` |
| 数据集视觉域 PCA / 高维 NN 诊断 | `tools/model_interpretability/enactive_visual_domain_gap.py`<br>`tools/model_interpretability/trajectory_visual_pca.py`<br>`tools/model_interpretability/trajectory_visual_domain_diagnostics.py` | 无 | 无 |
| 闭环快照扰动敏感度汇总 | 暂无统一汇总；按具体 Enactive 工具读输出 | `tools/model_interpretability/onevla/onevla_summarize_replay_sensitivity.py` | `tools/model_interpretability/internvla_n1/internvlan1_summarize_replay_sensitivity.py` |
| Enactive 视觉依赖总诊断 | `tools/model_interpretability/enactive_diagnose_visual_dependency.py` | 无 | 无 |
| Enactive base VLM image K/V 诊断 | `tools/model_interpretability/enactive_diagnose_image_kv_base_model.py`<br>`tools/model_interpretability/enactive_diagnose_image_kv_homogeneity.py` | 无 | 无 |
| Enactive visual memory token 检查 | `tools/model_interpretability/enactive_inspect_visual_memory_tokens.py` | 无 | 无 |
| Enactive Video-ViT temporal attention / causality | `tools/model_interpretability/enactive_visualize_video_vit_attention.py`<br>`tools/model_interpretability/enactive_analyze_video_vit_causality.py` | 无 | 无 |
| Enactive 历史帧 / 指令 / 长指令阶段 / STOP 因果探针 | `tools/model_interpretability/enactive_probe_history_instruction_progress.py` | 无 | 无 |
| Enactive und/gen/state 依赖 | `tools/model_interpretability/enactive_analyze_und_segment_ablation.py`<br>`tools/model_interpretability/enactive_analyze_gen_state_dependency.py` | 无 | 无 |
| Enactive generator attention / occlusion 可视化 | `tools/model_interpretability/enactive_visualize_generator_attention.py` | 无 | 无 |
| Enactive 指令阶段重要性 GIF | `tools/model_interpretability/enactive_make_instruction_importance_gif.py` | 无 | 无 |
| Enactive 原始 VLM 视觉迁移对照 | `tools/model_interpretability/enactive_visualize_generator_attention_vlm.py` | 无 | 无 |
| Enactive VGGT / geometry token 分析 | `tools/model_interpretability/enactive_analyze_vggt_geometry_usage.py`<br>`tools/model_interpretability/enactive_probe_vggt_geometry_signal.py`<br>`tools/model_interpretability/enactive_inspect_vggt_omega_outputs.py`<br>`tools/model_interpretability/enactive_summarize_geometry_usage.py` | 无 | 无 |

注意：`semantic_proxy_*` 是固定图像区域框，不是 detector 语义框。它适合做因果 smoke test，但不能单独证明模型理解门、路口或目标方向。

## Enactive 工具

| 文件 | 用途 |
|---|---|
| `enactive_visualize_generator_attention.py` | Enactive generator 梯度显著性、像素遮挡和 attention 可视化；支持 `--source dataset|closed_loop`，闭环模式只读取真实 understander 输入帧，不读取 `infer_*.png` 调试大图 |
| `enactive_make_instruction_importance_gif.py` | 读取 `enactive_visualize_generator_attention.py` 生成的 `token_importance.json` 和闭环真实第一视角 `episode_video_*.mp4`，生成 instruction 词/子句重要性随路程变化的 GIF/MP4；不重新跑模型 |
| `enactive_visualize_generator_attention_vlm.py` | 原始 VLM 视觉信息迁移对照分析 |
| `enactive_visualize_video_vit_attention.py` | video_vit temporal attention 热力图和 frame-to-frame attention |
| `enactive_analyze_video_vit_causality.py` | video_vit 输入帧因果 probe：置灰、单帧保留、gradient mass |
| `enactive_probe_history_instruction_progress.py` | 同一样本上扰动历史 10 帧、history action token、人工短指令、长指令子句和当前帧，输出每个变体的连续轨迹、bridge 离散动作、STOP proxy 和轨迹图 |
| `enactive_diagnose_visual_dependency.py` | 视觉消融，判断模型是否真实依赖视觉 |
| `trajectory_visual_pca.py` | 对 `datasets/upload`、`datasets/DataEngine` 等数据根目录下的最终数据集目录抽帧；分别用原始 Qwen3-VL 和训练 checkpoint 的 visual tower 聚合目录级 embedding 并画 PCA |
| `trajectory_visual_domain_diagnostics.py` | 读取 `trajectory_visual_pca.py` 的 sampled frames，以 checkpoint 训练配置中的数据集为 train reference，生成高维 nearest-neighbor 距离、train p95 风险、最近邻人工检查图和 dataset/type 级域外统计 |
| `enactive_diagnose_image_kv_base_model.py` | base VLM image K/V 表示分析 |
| `enactive_diagnose_image_kv_homogeneity.py` | image token K/V 同质化诊断 |
| `enactive_prove_visual_info_transfer.py` | 验证视觉信息是否迁移到 text/hist/action 侧 |
| `enactive_inspect_visual_memory_tokens.py` | 检查 visual memory token 形状、数量和分段 |
| `enactive_ablate_history_video_context.py` | 消融历史视频帧内容，检查历史视觉影响 |
| `enactive_analyze_eval_attention.py` | 在 eval 流程中提取 generator attention 并关联轨迹质量 |
| `enactive_replay_snapshot_attention.py` | 从保存的导航 snapshot 精确重放每一步，并提取最后一层、最后 denoise step 的 generator attention；支持多 GPU 静态分片和逐步 resume |
| `enactive_analyze_realworld_explain.py` | 把精确重放产物转成逐步四视角热力图、按 prompt 原顺序排列的完整指令词 attention 和浏览器 `attention_manifest.json` |
| `enactive_analyze_action_future_self_attention.py` | 分析 action/future token 自注意力，检查 action prior |
| `enactive_analyze_visual_interventions.py` | Enactive 闭环快照视觉因果干预：语义 proxy 遮挡、只换当前帧、只打乱历史帧、current-only |
| `enactive_action_flow_analyze_attention.py` | 分析 action-flow MoT cross-path attention 中 text/image/history/self 占比；支持 `--source dataset|closed_loop`，用于判断 action token 是否看 instruction、当前帧和历史动作 |
| `enactive_analyze_vggt_geometry_usage.py` | VGGT geometry token 的梯度显著性、zero/mask/shuffle 因果消融和 generator attention 分析 |
| `enactive_probe_vggt_geometry_signal.py` | 冻结 VGGT geometry token，训练小 ridge probe，验证 endpoint/path/turn 等导航信号是否线性可读 |
| `enactive_inspect_vggt_omega_outputs.py` | 直接运行原版 VGGT-Omega camera/depth heads，保存 depth、pose、点云 GLB 和 token 统计 |

默认输出写到 `outputs/model_analysis/`；真机专项分析写到 `outputs/realworld/analysis/`。

### 导航 episode 的逐时刻 attention

对于已经保存完整 `infer_*.txt`、`enactive_prompts/` 和 understander 帧的 NavBench
episode，先做不改变输入语义的精确重放：

```bash
CUDA_VISIBLE_DEVICES=0 enactive tool run \
  model_interpretability/enactive_replay_snapshot_attention.py -- \
  --checkpoint <checkpoint> \
  --snapshot-root <run>/snapshots/<task> \
  --output-root outputs/model_analysis/model_interpretability/<case>/raw \
  --device cuda:0

enactive tool run model_interpretability/enactive_analyze_realworld_explain.py -- \
  --root outputs/model_analysis/model_interpretability/<case>/raw \
  --output-dir outputs/model_analysis/model_interpretability/<case>/browser \
  --workers 8
```

GPU 工具从 snapshot 恢复原 prompt、四张当前视图、video_vit 历史、state、历史动作
token 和初始 Gaussian noise。每一步都校验 prompt、noise SHA256、canonical action；
只有校验通过且逐 token attention 非空才允许 resume 跳过。raw 与 browser-ready
产物分开保存，页面只读取后者，不持有模型，也不会触发 GPU 推理。

页面用一个逐 step 滑块同步切换两列 attention：左、右两列按 1:2 分配宽度。左侧的
`Action-token attention over instruction words` 保留原 prompt 词序，颜色在当前 step
内归一化，悬停可查看原始 attention 和该词占全部指令词 attention 的比例；右侧只
以单行 1×4 显示当前前、左、右、后四视角热力图。下方直接显示该 step 实际送入模型的 9 个历史
understander slot 和 4 个当前视角，不再使用合成 snapshot 或局部预测轨迹图。
四视角热力颜色在单个 step 内共享同一组 pooled p5/p95；热力图下方同时显示完整 h16
动作终点的 x/y/yaw 与横向方向，以及左、右视角原始 attention token 的最大值、平均值、
较大一侧和它是否与动作横向方向一致。页面顶部还汇总当前 analysis root 内全部 episode
和 step 的左右胜出方向 × 动作方向计数；中心动作、attention 平局和不可用值单列为
non-comparable，不进入同向/反向百分比的分母。
step 控件同时支持大尺寸拖拽手柄、前后一步按钮和精确数字跳转，并在 episode 卡片内
吸顶，查看下方视觉输入时仍可直接切换 step；在最后一步点击“下一步”会循环回到
第一步。

NavBench 页面还会在每个滑块 step 显示当前决策位置到 GT 参考折线最近点的 XY 距离
（米）。该值是连续诊断量，不应用“明显偏移”阈值，也不自动判定该 step 是否失败。

本流程只做 attention：默认最后一层、最后一个 zero-based denoise step，不保存完整
attention 权重，不做图像遮挡、指令/历史扰动或 gradient saliency。它能说明 action
token 与输入区域/指令词的关联强弱，但不能单独证明因果关系。

对选定 snapshot 做 fixed-noise 因果诊断时，使用
`enactive_replay_snapshot_counterfactuals.py`。它保持 checkpoint、state、历史动作、
pose 和初始 Gaussian noise 不变，仅模糊现有视觉区域或交换 left/right 指令词，输出
h8/h16 endpoint 变化；不会增加第五视角，也不连接 simulator。`video_vit` 模式下，
第一个 front placeholder 由 10 帧融合 token 替换，因而必须干预 understander frames
才能测试融合 front；修改 native `current_front` 只能作为输入合同负对照。

```bash
CUDA_VISIBLE_DEVICES=0 enactive tool run \
  model_interpretability/enactive_replay_snapshot_counterfactuals.py -- \
  --checkpoint <checkpoint> \
  --snapshot-root <run>/snapshots/<task> \
  --manifest <analysis>/gpu_key_steps.json \
  --output-dir <analysis>/gpu_counterfactuals \
  --device cuda:0
```

Enactive 闭环失败时优先组合这两类工具：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/enactive_visualize_generator_attention.py \
  --checkpoint output/<run>/checkpoint-XXXXX \
  --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --steps auto \
  --num_samples 3 \
  --layers 27 \
  --occlusion_grid 4 \
  --num_inference_steps 4 \
  --num_dit_seeds 3 \
  --output_dir outputs/model_analysis/model_interpretability/<run>/ckptXXXXX/closed_loop_teacher_heatmaps

CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/enactive_action_flow_analyze_attention.py \
  --checkpoint output/<run>/checkpoint-XXXXX \
  --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --steps auto \
  --num_samples 8 \
  --layers 0,13,27 \
  --save_plots \
  --output_dir outputs/model_analysis/model_interpretability/<run>/ckptXXXXX/closed_loop_pi_attention
```

如果要把成功/失败 episode 做成“真实第一视角 + 指令词重要性随路程变化”的 GIF，先用
`enactive_visualize_generator_attention.py` 生成每个闭环 step 的
`sample_*/token_importance.json`，再运行：

```bash
uv run python -m cli tool run enactive_make_instruction_importance_gif -- \
  --analysis-dir outputs/model_analysis/model_interpretability/<run>/ckptXXXXX/<case>/dit_occlusion_heatmaps \
  --snapshot-dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop/enactive_server_snapshots/<episode_id_instruction>
```

默认输出：

- `instruction_importance_progress.gif`
- `instruction_importance_progress.mp4`

解释边界：

- 工具会从当前 episode 的 `token_importance.json` 自动按 instruction 句子切分 `C1/C2/...` 子句；不同 episode 不共用固定子句标签。
- GIF 里的文字颜色来自 `gradient_saliency`，即 action 输出对文字 token embedding 的梯度 L2 敏感度。
- 它不是 raw attention，也不是因果文本消融；红色表示“当前动作对这个词局部敏感”，不等于模型真的完整理解了这个词。
- 它有价值的地方是观察长指令 episode 中，动作敏感词是否从前段子任务迁移到中段/后段子任务；结论最好和 `attention_layer_*.png`、指令扰动、闭环行为一起看。

当问题是“模型到底有没有用历史 10 帧、有没有听 instruction、为什么长指令阶段乱、为什么某个位置 STOP”时，优先跑：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/enactive_probe_history_instruction_progress.py \
  --checkpoint output/<run>/checkpoint-XXXXX \
  --device cuda:0 \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --steps auto \
  --max_samples 8 \
  --num_inference_steps 4 \
  --output_dir outputs/model_analysis/model_interpretability/<run>/ckptXXXXX/history_instruction_progress/closed_loop

CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/enactive_probe_history_instruction_progress.py \
  --checkpoint output/<run>/checkpoint-XXXXX \
  --device cuda:0 \
  --source dataset \
  --dataset_config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --max_samples 32 \
  --num_inference_steps 4 \
  --output_dir outputs/model_analysis/model_interpretability/<run>/ckptXXXXX/history_instruction_progress/dataset_first32
```

如果对 streaming dataset 使用 `--random_sample`，脚本默认只从前 `max(512, max_samples*16)` 个位置里抽样，避免随机抽到很大的全局 index 后长时间空扫；需要扩大候选池时显式传 `--streaming_random_pool_size`。

重点读输出：

- `history_instruction_progress_probe.csv/json`：每个变体的 endpoint、path length、bridge 离散动作和 STOP proxy。
- `samples/<sample_id>/probe_summary.png`：同一状态下 baseline、历史帧扰动、短指令、长指令子句的轨迹对比。
- `README.md`：各变体平均 ΔFDE/ΔADE/Δyaw/STOP 率。

不要只说“模型不是完全不看输入”。必须落到具体判断：`Turn left/right/Stop` 分别输出什么轨迹、left/right 是否方向一致、`Stop now` 是否真的 bridge 成 STOP、历史帧置灰/倒序/复制当前帧后轨迹变了多少。

判断口径：

- `enactive_action_flow_analyze_attention.py` 中 text 占比长期接近 0：优先怀疑 instruction 没进 action path 或被 mask/segment 处理错。
- text 占比不低但换指令/反指令扰动弱：模型可能看到了文字 token，但没有把路线阶段和当前位置绑定起来。
- image/current/history 占比低，同时 occlusion/signed occlusion 改不动动作：视觉闭环纠偏弱或 action prior 过强。
- hist_action 占比低：10 帧/历史动作没有被 action token 稳定利用，容易不知道“现在执行到指令哪一步”。

## InternVLA-N1

这个工具通过 `--reference-root` 引用外部 InternNav 源码树，默认是 `../reference/InternNav`。Enactive 仓库只放分析入口和输入适配层，不从 `benchmarks/Habitat-Navigation-Benchmark` 读取 InternVLA-N1 模型本体代码。

所有 Enactive / OneVLA / InternVLA-N1 扰动工具都必须显式选择输入源：

- `--source dataset`：直接读 Enactive/gr00t 数据集样本，不需要先跑闭环；外部模型还需要 `--data-checkpoint` 来复用 Enactive 的数据读取、processor、metadata 和 understander 帧布局。
- `--source closed_loop`：读取 `outputs/eval/canary/<run>/ckptXXXXX/closed_loop` 中保存的真实闭环状态，用于解释闭环失败。
- 样本数量统一用 `--max_samples`。不要再同时使用 `limit`、`num_samples`、`infer_limit` 这类重复概念；闭环的高级采样参数只控制候选集合，最终总数仍由 `--max_samples` 截断。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/internvla_n1/internvlan1_analyze_text_perturbations.py \
  --reference-root ../reference/InternNav \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --device cuda:0 \
  --max_samples 8 \
  --num_history 8 \
  --occlusion_grid 3 \
  --output_dir outputs/model_analysis/model_interpretability/internvla_n1/<case>
```

直接读训练/验证数据集样本时：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/internvla_n1/internvlan1_analyze_text_perturbations.py \
  --reference-root ../reference/InternNav \
  --source dataset \
  --data-checkpoint output/<enactive-run>/checkpoint-XXXXX \
  --dataset_config scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml \
  --device cuda:0 \
  --max_samples 8 \
  --output_dir outputs/model_analysis/model_interpretability/internvla_n1/<case>
```

按功能分别运行：

- `internvlan1_analyze_text_perturbations.py`：wrong / empty / generic / opposite instruction。
- `internvlan1_analyze_image_perturbations.py`：换样本图像、全灰图、噪声图。
- `internvlan1_analyze_temporal_perturbations.py`：当前帧替换、历史帧顺序/内容、current-only。
- `internvlan1_analyze_grid_occlusion.py`：当前帧网格遮挡。
- `internvlan1_analyze_semantic_proxy_occlusion.py`：固定 semantic proxy 区域遮挡。
- `internvlan1_check_action_bridge.py`：检查 text action、pixel goal、NavDP action bridge 一致性。
- `internvlan1_analyze_visual_to_action_transfer.py`：聚合已有扰动 summary，比较视觉扰动是否传到 pixel/trajectory/action。

主要输出：

- `<stem>_summary.json`
- `<stem>_report.txt`
- `*_<stem>.png`

重点看 `pixel_delta_px`、`traj_endpoint_delta_m`、`action_edit_distance`、`latent_l2` 和 `latent_cos_delta`。

## OneVLA

OneVLA 分析脚本和 InternVLA-N1 一样，用户侧显式选择 `dataset` 或 `closed_loop`：

默认引用外部 OneVLA 源码树 `../reference/OneVLA`。`--checkpoint` 可以省略，默认解析为
`../reference/OneVLA/checkpoints/onevla-checkpoint.pt`。注意这是 OneVLA 官方 loader
要求的 `.pt` 运行目录格式：同一个 run 目录下还必须有 `config.yaml` 和
`dataset_statistics.json`。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/onevla/onevla_analyze_image_perturbations.py \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --backend onevla \
  --reference-root ../reference/OneVLA \
  --qwen-model-path <path-to-Qwen2.5-VL-3B-Instruct> \
  --attn-implementation eager \
  --device cuda:0 \
  --max_samples 8 \
  --occlusion-grid 3 \
  --output-dir outputs/model_analysis/onevla_interpretability/<case>_snapshot_perturbation
```

OneVLA 直接读训练/验证数据集样本时同样使用 `--source dataset --data-checkpoint <enactive-checkpoint>`；`--checkpoint` 仍然表示 OneVLA 自己的权重路径，不参与 Enactive 数据读取。只有要覆盖默认权重时才显式传 `--checkpoint <onevla-pt>`。

跑 OneVLA attention probe：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/model_interpretability/onevla/onevla_probe_token_attention.py \
  --source closed_loop \
  --closed_loop_dir outputs/eval/canary/<run>/ckptXXXXX/closed_loop \
  --reference-root ../reference/OneVLA \
  --qwen-model-path <path-to-Qwen2.5-VL-3B-Instruct> \
  --attn-implementation eager \
  --device cuda:0 \
  --max_samples 8 \
  --output-dir outputs/model_analysis/onevla_interpretability/<case>_attention
```

`onevla_build_replay_manifest.py` 只保留为内部/调试工具；标准入口不再要求 `--manifest`，也不要把 manifest 作为用户侧常规参数。

按功能分别运行：

- `onevla_analyze_text_perturbations.py`：text shuffle / empty / generic / opposite instruction。
- `onevla_analyze_image_perturbations.py`：image shuffle、全灰图、噪声图。
- `onevla_analyze_temporal_perturbations.py`：当前帧替换、历史帧顺序/内容、current-only。
- `onevla_analyze_semantic_proxy_occlusion.py`：固定 semantic proxy 区域遮挡。
- `onevla_analyze_grid_occlusion.py`：当前帧网格遮挡。
- `onevla_probe_token_attention.py`：Qwen-VL attention、DiT cross attention、DiT action/future self-attention。
- `onevla_analyze_visual_to_action_transfer.py`：合并 attention probe 与 perturbation metrics。

闭环快照扰动输出：

- `<stem>_metrics.jsonl`
- `<stem>_summary.json`
- `*_<stem>.png`

Attention 输出：

- `onevla_attention_probe.jsonl`
- `onevla_attention_probe_summary.json`
