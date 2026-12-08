from __future__ import annotations

import argparse
from pathlib import Path

from ..core.errors import CliError
from ..core.output import emit, table
from ..core.paths import python_executable
from ..core.process import run_process


TOOL_DESCRIPTIONS = {
    "checkpoint/convert_rlinf_rlt.py": "Import a full RLinf representation-token feature policy through canonical checkpoints.",
    "action_tokenizer/evaluate_pi_fast_bpe.py": "评估 Pi FAST action BPE tokenizer 的编码质量和动作重建效果。",
    "action_tokenizer/train_pi_fast_action_bpe.py": "训练 Pi FAST action BPE tokenizer 资产。",
    "consolidate/dcp_to_hf.py": "把 distributed checkpoint 合并转换为 HuggingFace 单目录权重。",
    "dagger/force_train_after_collect_budget.sh": "DAgger 采集达到预算后强制启动训练的辅助脚本。",
    "dagger/merge_dagger_samples.py": "合并多轮 DAgger 采集样本。",
    "dagger/run_run50_no_oracle_continuous.sh": "运行 no-oracle continuous DAgger 实验脚本。",
    "dagger/run_run50_no_oracle_round0_unattended.sh": "运行 no-oracle round0 无人值守 DAgger 实验脚本。",
    "dagger/visualize_dagger_trajectory.py": "可视化 DAgger 采集轨迹和纠偏样本。",
    "data/analyze_action_granularity_distribution.py": "分析动作粒度分布，检查离散/连续动作是否过粗或过细。",
    "data/analyze_canonical_action_step_distribution.py": "分析 canonical action 每步增量分布。",
    "data/analyze_closed_loop_data_distribution.py": "分析闭环/DAgger 数据的状态和动作分布。",
    "data/analyze_gt_yaw_resampling.py": "分析 GT yaw 重采样是否引入方向误差。",
    "data/analyze_training_window16_distribution.py": "分析训练前 h16 轨迹窗口分布、转向丰富度和左右转平衡。",
    "data/analyze_trajectory_length_distribution.py": "分析轨迹长度分布，检查过短/过长样本比例。",
    "data/annotate_cot_summary_progress.py": "给 COT summary 标注导航进度信息。",
    "data/archive_training_spike_visualizations.py": "归档训练 spike/hard batch 可视化图片。",
    "data/benchmark_datasets.py": "benchmark 数据集读取吞吐和基本可用性。",
    "data/compute_norm_stats.py": "计算训练/评估所需 action normalization stats。",
    "data/copy_gr00t_cot_to_upload.py": "把 gr00t COT 标注复制到 upload 数据结构。",
    "data/materialize_rotation_primitives.py": "物化原地旋转等基础动作片段。",
    "data/plot_abs_trajectory_execution_comparison.py": "画绝对轨迹在不同数据 backend 下的对齐对比图。",
    "data/plot_canonical_action_alignment.py": "画 canonical action 和原始轨迹的对齐效果。",
    "data/plot_canonical_trajectory_examples.py": "画 canonical trajectory 示例，检查标签是否直观合理。",
    "data/plot_first_action_vs_canonical_trajectory.py": "比较第一个离散动作和 canonical 连续轨迹前几步是否一致。",
    "data/plot_pose_dataconfig_trajectories.py": "按 data config 抽样绘制 pose 轨迹。",
    "data/plot_same_trajectory_representation_check.py": "检查同一轨迹在不同表示下是否一致。",
    "data/plot_understander_sampling.py": "可视化 understander 图像帧采样位置和历史帧选择。",
    "data/plot_vln_ce_dyaw_distribution.py": "绘制 VLN-CE dyaw/转向分布。",
    "data/plot_trajectory_profile_action_stats.py": "按 data config 诊断 action stats 和分布异常。",
    "data/prepare_upload_pose_config.py": "准备 upload pose 数据配置和相关元信息。",
    "data/save_metadata.py": "保存/导出数据 metadata。",
    "data/verify_trajectory_pre_dataloader_alignment.py": "验证 VLA backend 进入 dataloader 前的数据对齐。",
    "data/visualize_training_spike_samples.py": "把训练 spike/hard batch 对应样本画成图片。",
    "data/visualize_vln_ce_pipeline.py": "可视化 VLN-CE 数据处理流水线。",
    "debug/check_data_collator_batch.py": "检查 data collator 输出 batch 的字段、形状和 dtype。",
    "debug/run_data_audit.sh": "运行数据审计脚本集合。",
    "dreamzero/check_dreamzero_droid_e2e_parity.py": "端到端检查 DreamZero DROID 与参考实现数值一致性。",
    "dreamzero/check_dreamzero_droid_parity.py": "检查 DreamZero DROID 模型 parity。",
    "dreamzero/check_transform_parity.py": "检查 DreamZero 推理 transform parity。",
    "dreamzero/convert_checkpoint.py": "把 DreamZero 开源权重转换为自包含 checkpoint。",
    "dreamzero/diff_intermediate_dump.py": "比较 DreamZero 中间层 dump 差异。",
    "dreamzero/download_dreamzero_weights.sh": "下载 DreamZero 权重。",
    "dreamzero/dump_layer_intermediates.py": "导出 DreamZero 层级中间激活用于对比。",
    "dreamzero/run_reference_inference.py": "运行 DreamZero 参考实现推理。",
    "dreamzero/setup_dreamzero_venv.sh": "创建 DreamZero 开源参考实现独立 venv。",
    "eval/append_closed_loop_birdview_to_snapshots.py": "给闭环 canary 的 inference snapshot 追加 Habitat 视频右侧鸟视图前后对比。",
    "eval/plot_rtc_diagnostics.py": "从 client_result.json 绘制 RTC 预测 chunk、已提交前缀及关节反馈位置和估算速度。",
    "eval/serve_debug_artifacts.py": "自动修复视频并浏览 NavBench、Habitat 或 DAgger 闭环 episode artifacts。",
    "model_interpretability/internvla_n1/internvlan1_analyze_grid_occlusion.py": "InternVLA-N1 当前帧网格遮挡，检查遮图是否改变 pixel goal/NavDP 动作。",
    "model_interpretability/internvla_n1/internvlan1_analyze_image_perturbations.py": "InternVLA-N1 换图、灰图、噪声图扰动分析。",
    "model_interpretability/internvla_n1/internvlan1_analyze_semantic_proxy_occlusion.py": "InternVLA-N1 遮住门口/出口/地面路径等语义 proxy 区域，看动作是否变。",
    "model_interpretability/internvla_n1/internvlan1_analyze_temporal_perturbations.py": "InternVLA-N1 当前帧替换、历史帧打乱、current-only 扰动分析。",
    "model_interpretability/internvla_n1/internvlan1_analyze_text_perturbations.py": "InternVLA-N1 换指令/空指令/反向指令扰动分析。",
    "model_interpretability/internvla_n1/internvlan1_analyze_visual_to_action_transfer.py": "汇总 InternVLA-N1 视觉扰动是否传到 pixel goal、NavDP 轨迹和离散动作。",
    "model_interpretability/internvla_n1/internvlan1_check_action_bridge.py": "检查 InternVLA-N1 text action、pixel goal、NavDP trajectory-to-action 是否一致。",
    "model_interpretability/internvla_n1/internvlan1_replay_common.py": "InternVLA-N1 闭环快照离线复测公共库，通常不直接运行。",
    "model_interpretability/internvla_n1/internvlan1_summarize_replay_sensitivity.py": "汇总 InternVLA-N1 闭环快照扰动敏感度 JSON。",
    "model_interpretability/onevla/onevla_analyze_grid_occlusion.py": "OneVLA 当前帧网格遮挡，检查动作对局部视觉区域是否敏感。",
    "model_interpretability/onevla/onevla_analyze_image_perturbations.py": "OneVLA 换图、灰图、噪声图扰动分析。",
    "model_interpretability/onevla/onevla_analyze_semantic_proxy_occlusion.py": "OneVLA 遮住门口/出口/地面路径等语义 proxy 区域，看动作是否变。",
    "model_interpretability/onevla/onevla_analyze_temporal_perturbations.py": "OneVLA 当前帧替换、历史帧打乱、current-only 扰动分析。",
    "model_interpretability/onevla/onevla_analyze_text_perturbations.py": "OneVLA 打乱/清空/替换/反向指令扰动分析。",
    "model_interpretability/onevla/onevla_analyze_visual_to_action_transfer.py": "合并 OneVLA attention probe 和扰动指标，判断视觉是否传到动作侧。",
    "model_interpretability/onevla/onevla_build_replay_manifest.py": "OneVLA 闭环快照样本构建内部/调试工具；标准入口使用 --source dataset|closed_loop。",
    "model_interpretability/onevla/onevla_probe_token_attention.py": "分析 OneVLA Qwen-VL token attention、DiT cross/self attention 占比。",
    "model_interpretability/onevla/onevla_replay_common.py": "OneVLA 闭环快照离线复测公共库，通常不直接运行。",
    "model_interpretability/onevla/onevla_summarize_replay_sensitivity.py": "汇总 OneVLA 闭环快照扰动敏感度 JSON/JSONL。",
    "model_interpretability/enactive_ablate_history_video_context.py": "Enactive 消融历史视频帧，检查历史视觉上下文是否影响动作。",
    "model_interpretability/enactive_analyze_action_future_self_attention.py": "分析 Enactive action/future token 自注意力，检查 action prior 是否过强。",
    "model_interpretability/enactive_analyze_eval_attention.py": "在 Enactive eval 流程中提取 generator attention 并关联轨迹质量。",
    "model_interpretability/enactive_analyze_und_segment_ablation.py": "消融 Enactive und 各段，判断文本/图像/历史/状态依赖。",
    "model_interpretability/enactive_analyze_gen_state_dependency.py": "分析 Enactive gen state 输入对动作输出的影响。",
    "model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py": "Enactive 换指令、换图、灰图、噪声图、像素遮挡和闭环快照离线扰动分析。",
    "model_interpretability/enactive_analyze_vggt_geometry_usage.py": "分析 Enactive VGGT geometry token 的梯度、attention 和 zero/mask/shuffle 因果影响。",
    "model_interpretability/enactive_analyze_video_vit_causality.py": "Enactive video_vit 帧级因果 probe：遮挡/只保留某帧/gradient mass。",
    "model_interpretability/enactive_analyze_visual_interventions.py": "Enactive 闭环快照视觉因果干预：语义 proxy 遮挡、换当前帧、打乱历史帧、current-only。",
    "model_interpretability/enactive_diagnose_image_kv_base_model.py": "诊断 base VLM image K/V 表示是否保留视觉差异。",
    "model_interpretability/enactive_diagnose_image_kv_homogeneity.py": "诊断 image token K/V 是否同质化。",
    "model_interpretability/enactive_diagnose_visual_dependency.py": "通过视觉消融判断 Enactive 是否真正依赖图像。",
    "model_interpretability/enactive_inspect_vggt_omega_outputs.py": "运行 VGGT-Omega camera/depth heads，保存 depth、pose、点云和 token 统计。",
    "model_interpretability/enactive_inspect_visual_memory_tokens.py": "检查 Enactive visual memory token 的形状、数量和分段。",
    "model_interpretability/enactive_make_instruction_importance_gif.py": "把闭环第一视角视频和 instruction token 梯度敏感度合成为进度 GIF/MP4。",
    "model_interpretability/enactive_probe_vggt_geometry_signal.py": "训练小 probe 检查 VGGT geometry token 是否线性包含路径/转向/endpoint 信号。",
    "model_interpretability/enactive_probe_history_instruction_progress.py": "Enactive 因果探针：扰动历史10帧、history action token、人工短指令和长指令子句，分析动作/STOP/进度是否受控。",
    "model_interpretability/enactive_prove_visual_info_transfer.py": "验证视觉信息是否迁移到 Enactive text/history/action 侧 token。",
    "model_interpretability/enactive_summarize_geometry_usage.py": "汇总 Enactive geometry/VGGT 使用情况分析输出。",
    "model_interpretability/enactive_visualize_generator_attention.py": "可视化 Enactive generator attention、梯度显著性和像素遮挡热力图；支持 --source dataset|closed_loop。",
    "model_interpretability/enactive_visualize_generator_attention_vlm.py": "用原始 VLM 对照 Enactive，检查视觉信息迁移是否是 VLM 固有行为。",
    "model_interpretability/enactive_visualize_video_vit_attention.py": "可视化 Enactive video_vit temporal/spatial attention 热力图。",
    "model_interpretability/enactive_action_flow_analyze_attention.py": "分析 layerwise action-flow joint attention 中 text/image/history/self 占比；支持 --source dataset|closed_loop。",
    "openpi/check_openpi_pi05_mapping.py": "检查 OpenPI pi0.5 到 Enactive 的参数映射。",
    "openpi/make_pi05_e2e_fixture.py": "生成 OpenPI/LayerwiseModel 最终 action parity 的固定 model input。",
    "openpi/run_openpi_pi05_e2e.py": "在 OpenPI 独立环境运行 pi0.5 reference checkpoint。",
    "openpi/run_enactive_pi05_e2e.py": "在 Enactive 独立环境运行转换后的 LayerwiseModel checkpoint。",
    "openpi/check_openpi_pi05_real_checkpoint_parity.py": "比较隔离 runner 输出的最终 action。",
    "openpi/convert_openpi_pi05_to_policy.py": "把 OpenPI pi0.5 权重转换为 portable policy checkpoint。",
    "openpi/download_openpi_gcs_checkpoint.py": "从 GCS 下载 OpenPI checkpoint。",
    "openpi/make_openpi_aria2_input.py": "生成 OpenPI 权重下载 aria2 输入文件。",
    "profiling/profile_train_enactive.py": "profile Enactive 训练吞吐、显存和耗时。",
    "profiling/profile_enactive_speed.py": "profile Enactive 推理/模块速度。",
    "training_eval_diagnostics/analyze_ckpt15k_deep.py": "深度分析指定 checkpoint 的 attention/诊断日志。",
    "training_eval_diagnostics/analyze_data_audit_logs.py": "分析数据审计日志。",
    "training_eval_diagnostics/analyze_eval_compare_metrics.py": "对比多个 eval 结果的核心指标。",
    "training_eval_diagnostics/analyze_eval_compare_yaw.py": "对比 eval yaw/方向误差。",
    "training_eval_diagnostics/analyze_eval_geometry_buckets.py": "按 geometry bucket 分析 eval 退化。",
    "training_eval_diagnostics/analyze_eval_results.py": "汇总 eval_trained_data/open-loop 结果。",
    "training_eval_diagnostics/analyze_eval_yaw_curvature.py": "分析 eval yaw、曲率和转向错误。",
    "training_eval_diagnostics/analyze_open_loop_vs_habitat_gap.py": "分析 open-loop 指标和 Habitat closed-loop 结果之间的 gap。",
    "training_eval_diagnostics/analyze_pi_loss.py": "分析 layerwise action-flow 训练 loss 曲线和分项 loss。",
    "training_eval_diagnostics/analyze_temporal_vit_weights.py": "分析 temporal ViT 权重和 attention 变化。",
    "training_eval_diagnostics/analyze_sharded_h16_trajectory_distribution.py": "分析 Enactive h16 预测/标签轨迹分布。",
    "training_eval_diagnostics/check_pi_training_health.py": "检查 Pi 训练健康度：loss、grad、clip、update ratio 等。",
    "training_eval_diagnostics/check_train_infer_contract.py": "检查训练和推理输入/输出契约是否一致。",
    "training_eval_diagnostics/compare_eval_geometry_degradation.py": "比较 geometry 相关 eval 退化情况。",
    "training_eval_diagnostics/dump_collator_fingerprint.py": "导出 collator batch fingerprint，定位训练输入变化。",
    "training_eval_diagnostics/habitat_bridge_check.py": "检查 Habitat 动作桥接和坐标转换是否一致。",
    "training_eval_diagnostics/plot_dataset_h16_habitat_bridge.py": "画数据集 h16 轨迹到 Habitat 动作桥接的对比。",
    "training_eval_diagnostics/plot_habitat_action_bridge.py": "画连续轨迹转 Habitat 离散动作的桥接过程。",
}


def _tool_root(repo: str | Path) -> Path:
    return Path(repo) / "tools"


def _iter_tool_scripts(repo: str | Path) -> list[Path]:
    root = _tool_root(repo)
    return sorted(
        path
        for path in [*root.rglob("*.py"), *root.rglob("*.sh")]
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.name != "__init__.py"
    )


def _resolve_tool(repo: str | Path, name: str) -> Path:
    root = _tool_root(repo)
    raw = Path(name)
    candidates: list[Path] = []
    if raw.suffix in {".py", ".sh"} or "/" in name:
        candidates.append(raw if raw.is_absolute() else root / raw)
        candidates.append(raw if raw.is_absolute() else Path(repo) / raw)
    else:
        candidates.extend(path for path in _iter_tool_scripts(repo) if path.stem == name)
    existing = [path for path in candidates if path.exists() and path.is_file()]
    if len(existing) == 1:
        return existing[0].resolve()
    if len(existing) > 1:
        rels = ", ".join(str(path.relative_to(root)) if path.is_relative_to(root) else str(path) for path in existing)
        raise CliError(f"工具名不唯一: {name!r}; 请传相对路径。候选: {rels}")
    raise CliError(f"找不到 tools 脚本: {name}")


def _fallback_description(rel: Path) -> str:
    category = rel.parts[0] if rel.parts else ""
    stem = rel.stem
    if stem.endswith("_common"):
        return "公共辅助库，通常不直接运行。"
    if category == "model_interpretability":
        return "模型可解释性/扰动/attention 分析工具。"
    if category == "data":
        return "数据分布、轨迹或动作标签分析工具。"
    if category == "training_eval_diagnostics":
        return "训练或评估诊断分析工具。"
    if category == "dreamzero":
        return "DreamZero 权重转换、parity 或参考实现工具。"
    if category == "openpi":
        return "OpenPI 权重下载、转换或 parity 工具。"
    if category == "dagger":
        return "DAgger 采集、合并或可视化辅助工具。"
    if category == "profiling":
        return "性能 profiling 工具。"
    if category == "checkpoint":
        return "checkpoint 转换或 key remap 工具。"
    if category == "debug":
        return "调试辅助工具。"
    if category == "action_tokenizer":
        return "action tokenizer 训练或评估工具。"
    return "人工分析/转换/诊断工具。"


def _tool_description(rel: Path) -> str:
    return TOOL_DESCRIPTIONS.get(rel.as_posix(), _fallback_description(rel))


def list_tools(args) -> int:
    scripts = _iter_tool_scripts(args.repo)
    rows = []
    root = _tool_root(args.repo)
    for path in scripts:
        rel = path.relative_to(root)
        if args.category and (not rel.parts or rel.parts[0] != args.category):
            continue
        rows.append((str(rel), rel.stem, _tool_description(rel)))
    payload = {
        "tools": [row[0] for row in rows],
        "items": [
            {
                "path": row[0],
                "name": row[1],
                "description": row[2],
            }
            for row in rows
        ],
    }
    emit(args, payload, table(("path", "name", "description"), rows))
    return 0


def run_tool(args) -> int:
    script = _resolve_tool(args.repo, args.tool)
    if script.suffix == ".sh":
        cmd = ["bash", script, *args.tool_args]
    else:
        cmd = [python_executable(args.repo), script, *args.tool_args]
    return run_process(args, cmd, cwd=args.repo)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="tool_command", required=True)

    p_list = sub.add_parser("list", help="列出 tools/ 下的 Python / shell 工具。")
    p_list.add_argument("--category", help="只列出某个子目录，例如 data 或 model_interpretability。")
    p_list.set_defaults(func=list_tools)

    p_run = sub.add_parser("run", help="运行 tools/ 下的某个 Python / shell 工具。")
    p_run.add_argument(
        "tool",
        help=(
            "工具名或 tools/ 下相对路径，例如 enactive_inspect_vggt_omega_outputs "
            "或 model_interpretability/enactive_inspect_vggt_omega_outputs.py。"
        ),
    )
    p_run.add_argument("tool_args", nargs=argparse.REMAINDER, help="原样传给工具脚本的参数；如需传 --foo，建议写在 `--` 后。")
    p_run.set_defaults(func=run_tool)
