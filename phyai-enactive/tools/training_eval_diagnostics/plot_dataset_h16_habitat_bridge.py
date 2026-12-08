#!/usr/bin/env python3
"""读取数据集 GT 16 步轨迹，并画出转 Habitat 离散动作后的执行轨迹。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from enactive.data.trajectory.map.schema import DatasetMetadata
from enactive.data.vla import build_vla_data, read_dataset_config
from enactive.data.common.dataloaders import is_streaming_vla_dataset
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_trajectory_representation,
    resolve_valid_action_dim,
)
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
from enactive.runtime.simulator.habitat import HabitatAdapter


ACTION_NAME = {0: "STOP", 1: "FWD", 2: "LEFT", 3: "RIGHT"}


def discrete_exec_trajectory(actions: list[int], *, positive_yaw_action: int = 2) -> np.ndarray:
    pose = np.zeros(4, dtype=np.float32)
    poses = [pose.copy()]
    for action in actions:
        if action == 1:
            yaw = np.deg2rad(float(pose[3]))
            pose[0] += 0.25 * np.cos(yaw)
            pose[1] += 0.25 * np.sin(yaw)
        elif action == 2:
            pose[3] += 15.0 if positive_yaw_action == 2 else -15.0
        elif action == 3:
            pose[3] += 15.0 if positive_yaw_action == 3 else -15.0
        pose[3] = (float(pose[3]) + 180.0) % 360.0 - 180.0
        poses.append(pose.copy())
    return np.asarray(poses, dtype=np.float32)


def parse_indices(text: str | None, *, total_len: int, num_samples: int, seed: int) -> list[int]:
    if text:
        out: list[int] = []
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = [int(x.strip()) for x in part.split("-", 1)]
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(part))
        return [i for i in out if 0 <= i < total_len]
    rng = random.Random(seed)
    count = min(int(num_samples), int(total_len))
    return rng.sample(range(total_len), count)


def stream_indices(*, total_len: int, num_samples: int, offset: int, stride: int) -> list[int]:
    count = max(0, min(int(num_samples), int(total_len)))
    offset = max(0, int(offset))
    stride = max(1, int(stride))
    out = []
    idx = offset
    while len(out) < count and idx < total_len:
        out.append(idx)
        idx += stride
    return out


def collect_stream_samples(dataset, indices: list[int]) -> list[tuple[int, dict[str, Any]]]:
    if not indices:
        return []
    wanted = sorted(set(int(i) for i in indices))
    max_idx = wanted[-1]
    wanted_set = set(wanted)
    samples: list[tuple[int, dict[str, Any]]] = []
    for idx, sample in enumerate(dataset):
        if idx in wanted_set:
            samples.append((idx, sample))
            if len(samples) == len(wanted):
                break
        if idx >= max_idx:
            break
    by_idx = dict(samples)
    return [(idx, by_idx[idx]) for idx in indices if idx in by_idx]


def get_action_tensor(sample: dict[str, Any]) -> torch.Tensor:
    action_input = sample.get("action_input")
    if action_input is None or "action" not in action_input:
        raise KeyError("sample does not contain action_input['action']")
    action = action_input["action"]
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action)
    while action.ndim > 2 and action.shape[0] == 1:
        action = action[0]
    if action.ndim != 2:
        raise ValueError(f"Expected action tensor [H,D], got {tuple(action.shape)}")
    return action.float()


def instruction_text(sample: dict[str, Any]) -> str:
    for key in ("instruction", "goal", "text", "prompt"):
        val = sample.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def draw_case(ax, *, title: str, gt_full: np.ndarray, exec_full: np.ndarray, actions: list[int]) -> None:
    ax.plot(gt_full[:, 0], gt_full[:, 1], "o-", color="tab:blue", linewidth=1.6, markersize=3, label="GT h16 traj")
    ax.plot(exec_full[:, 0], exec_full[:, 1], "x--", color="tab:red", linewidth=1.5, markersize=4, label="Habitat exec")
    for traj, color, label in ((gt_full, "tab:blue", "GT yaw"), (exec_full, "tab:red", "exec yaw")):
        if len(traj) == 0:
            continue
        every = max(1, len(traj) // 8)
        pts = traj[::every]
        yaw = np.deg2rad(pts[:, 3])
        ax.quiver(
            pts[:, 0],
            pts[:, 1],
            np.cos(yaw),
            np.sin(yaw),
            color=color,
            alpha=0.45,
            angles="xy",
            scale_units="xy",
            scale=12,
            width=0.004,
            label=label,
        )
    ax.scatter(gt_full[0, 0], gt_full[0, 1], c="green", marker="^", s=55, zorder=5)
    ax.scatter(gt_full[-1, 0], gt_full[-1, 1], c="tab:blue", marker="*", s=75, zorder=5)
    ax.scatter(exec_full[-1, 0], exec_full[-1, 1], c="tab:red", marker="X", s=65, zorder=5)
    action_preview = ",".join(str(a) for a in actions[:10])
    if len(actions) > 10:
        action_preview += ",..."
    if not action_preview:
        action_preview = "empty"
    ax.set_title(f"{title}\nactions={len(actions)} [{action_preview}]", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axis("equal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="用于读取 checkpoint-local metadata/norm stats 的 Enactive checkpoint。")
    parser.add_argument(
        "--data-config",
        required=True,
        help="外部数据配置 YAML；checkpoint 不保存数据集配置。",
    )
    parser.add_argument("--dataset-backend", default="auto")
    parser.add_argument("--indices", default=None, help="样本索引，如 0,1,2 或 10-19。默认随机采样。")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stream-offset", type=int, default=0, help="streaming dataset 起始样本位置。")
    parser.add_argument("--stream-stride", type=int, default=1000, help="streaming dataset 抽样间隔，避免只看连续近邻帧。")
    parser.add_argument("--output", default="outputs/eval/analysis/habitat_action_bridge/dataset_h16_bridge_panel.png")
    parser.add_argument("--memory-size", type=int, default=8)
    parser.add_argument("--understander-memory-size", type=int, default=10)
    parser.add_argument("--memory-step", type=int, default=4)
    parser.add_argument("--goal-step", type=int, default=60)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    metadata_path, _ = find_checkpoint_metadata_paths(str(checkpoint))
    if metadata_path is None:
        raise FileNotFoundError(f"vla_metadata.json not found in checkpoint: {checkpoint}")
    data_config = str(args.data_config)
    trajectory_representation = resolve_trajectory_representation(checkpoint, default="step_delta")
    action_dim = resolve_valid_action_dim(checkpoint)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata_payload = json.load(f)
    metadata = DatasetMetadata.model_validate(metadata_payload["drone"])

    normalizer = MetadataNormalizer(
        metadata_path,
        device="cpu",
        dtype=torch.float32,
        action_norm_mode="q99",
        trajectory_representation=trajectory_representation,
    )

    data_args = SimpleNamespace(
        memory_size=args.memory_size,
        understander_memory_size=args.understander_memory_size,
        memory_step=args.memory_step,
        goal_step=args.goal_step,
        group_by_vla_length=False,
    )
    training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=1,
        process_index=0,
        seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        output_dir=str(Path(args.output).parent / "_norm_stats_tmp"),
    )

    vla_build = build_vla_data(
        config_path=data_config,
        config_data=read_dataset_config(data_config),
        requested_backend=args.dataset_backend,
        data_args=data_args,
        training_args=training_args,
        traj_repr=trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=True,
        transform_metadata=metadata,
        eval_mode=True,
        inspect_sample=False,
    )
    dataset = vla_build.train_dataset
    total_len = len(dataset)
    streaming = is_streaming_vla_dataset(dataset)
    if streaming and args.indices:
        raise ValueError("--indices is not supported for streaming datasets")
    if streaming:
        indices = stream_indices(
            total_len=total_len,
            num_samples=args.num_samples,
            offset=args.stream_offset,
            stride=args.stream_stride,
        )
    else:
        indices = parse_indices(args.indices, total_len=total_len, num_samples=args.num_samples, seed=args.seed)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = HabitatAdapter(debug_dir_fallback=output.parent)

    summaries: list[dict[str, Any]] = []
    cols = min(5, max(1, len(indices)))
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.4 * rows), squeeze=False)

    if streaming:
        indexed_samples = collect_stream_samples(dataset, indices)
    else:
        indexed_samples = [(i, dataset[i]) for i in indices]
    if not indexed_samples:
        raise RuntimeError("No samples were collected from dataset")

    for plot_i, (sample_idx, sample) in enumerate(indexed_samples):
        action_norm = get_action_tensor(sample)[:, :action_dim]
        gt_denorm = normalizer.denormalize_action_pred(action_norm.unsqueeze(0))[0].cpu().float().numpy()
        horizon = int(gt_denorm.shape[0])
        init = np.array([0, 0, 0, 0], dtype=np.float32)
        if trajectory_representation == "chunk_anchor":
            gt_abs = gt_denorm[:, :4]
        else:
            gt_abs = relative_action_to_trajectory(init, gt_denorm[:, :4], degree=True)
        gt_full = np.concatenate([np.zeros((1, 4), dtype=np.float32), gt_abs.astype(np.float32)], axis=0)
        actions = adapter.trajectory_to_actions(gt_full, max_actions=horizon)
        exec_full = discrete_exec_trajectory(actions, positive_yaw_action=adapter.positive_yaw_action)

        ax = axes.reshape(-1)[plot_i]
        draw_case(ax, title=f"sample {sample_idx}", gt_full=gt_full, exec_full=exec_full, actions=actions)
        summaries.append(
            {
                "sample_idx": int(sample_idx),
                "instruction": instruction_text(sample),
                "horizon": horizon,
                "trajectory_representation": trajectory_representation,
                "converted_actions": actions,
                "converted_action_names": [ACTION_NAME[a] for a in actions],
                "gt_end_xyzyaw": gt_full[-1].astype(float).tolist(),
                "exec_end_xyzyaw": exec_full[-1].astype(float).tolist(),
            }
        )

    for ax in axes.reshape(-1)[len(indices) :]:
        ax.axis("off")

    handles, labels = axes.reshape(-1)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(f"Dataset GT h16 trajectory -> Habitat discrete actions\ncheckpoint={checkpoint}", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(output, dpi=170)
    plt.close(fig)

    summary = {
        "output": str(output),
        "checkpoint": str(checkpoint),
        "metadata_path": str(metadata_path),
        "data_config": str(data_config),
        "dataset_len": int(total_len),
        "indices": [int(i) for i in indices],
        "action_dim": int(action_dim),
        "cases": summaries,
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
