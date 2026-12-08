"""离线计算 normalization 统计量。

使用 sharded trajectory 的 ShardedEpisodeDataset + stats-only extractor 遍历数据，
用 RunningStats 流式计算 mean/std/q01/q99，按 embodiment_id 分类保存。

用法:
    uv run tools/data/compute_norm_stats.py \
        --dataset_path <dataset-root> \
        --output_path <dataset-root>/meta/enactive_norm_stats.json \
        --embodiment VLN_CE \
        --max_steps 0            # 0 = 全量，>0 = 采样

输出格式 (JSON):
    {
      "VLN_CE": {
        "state": {"mean": [...], "std": [...], "q01": [...], "q99": [...], "count": N,
                  "_running_state": { ... }},
        "action": { ... }
      }
    }

_running_state 保存 RunningStats 完整内部状态，支持后续新增数据时断点续算。
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from tqdm import tqdm

from enactive.data.trajectory.sharded.dataset import ShardedEpisodeDataset
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.embodiments import EmbodimentId
from enactive.data.trajectory.sharded.registry import get_dataset_type
from enactive.data.trajectory.sharded.stats import RunningStats, save_norm_stats
from enactive.data.trajectory.sharded.step_extractor import FieldExtractor

# 触发内置数据集类型注册
import enactive.data.trajectory.sharded  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description="Compute normalization statistics")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="LeRobot v2.1 dataset root path")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Output JSON path")
    parser.add_argument("--dataset_type", type=str, default="VLN_CE",
                        help="Registered dataset type name (default: VLN_CE)")
    parser.add_argument("--shard_size", type=int, default=2048,
                        help="Shard size for dataset iteration")
    parser.add_argument("--max_steps", type=int, default=0,
                        help="Max steps to process (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 从注册表获取数据集类型配置
    ds_config = get_dataset_type(args.dataset_type)
    emb_name = EmbodimentId(int(ds_config.embodiment_id)).name

    print(f"Dataset:      {args.dataset_path}")
    print(f"Dataset type: {emb_name} (embodiment_id={int(ds_config.embodiment_id)})")
    print(f"Output:       {args.output_path}")

    # 构建 dataset（使用注册表中的 stats extractor + transforms）
    loader = LeRobotEpisodeLoader(args.dataset_path)
    stats_extractor = ds_config.stats_extractor

    ds = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=stats_extractor,
        embodiment_id=ds_config.embodiment_id,
        transforms=ds_config.stats_transforms,
        shard_size=args.shard_size,
        shuffle=False,
        seed=args.seed,
    )

    total_steps = int(loader.episode_lengths.sum())
    max_steps = args.max_steps if args.max_steps > 0 else total_steps
    print(f"Total steps in dataset: {total_steps}")
    print(f"Will process: {max_steps} steps\n")

    # 从 extractor 获取 stat_keys
    # 对 FieldExtractor 可从 fields 中提取 key；对自定义 extractor 需要先 probe 一步
    if isinstance(stats_extractor, FieldExtractor):
        stat_keys = [spec.name for spec in stats_extractor.fields]
    else:
        # probe: 加载第一个 episode 的第一步来获取 key
        ep0 = loader.load_episode(0)
        probe = stats_extractor(ep0, 0)
        ep0.close()
        # 排除固定字段
        stat_keys = [
            k for k in probe
            if k not in ("episode_index", "step_index", "episode_length")
            and isinstance(probe[k], np.ndarray)
        ]
    running: dict[str, RunningStats] = {k: RunningStats() for k in stat_keys}

    # 判断每个字段是 per-frame 还是 per-chunk
    # per-frame: shape (1, D) → squeeze → stats (D,)
    # per-chunk: shape (T, D) 其中 T>1 → stats (T, D)
    # 对 FieldExtractor 可从 indices_fn 推断；对自定义 extractor 用 probe 推断
    is_chunk: dict[str, bool] = {}
    if isinstance(stats_extractor, FieldExtractor):
        for spec in stats_extractor.fields:
            if spec.name in stat_keys:
                probe_indices = spec.indices_fn(0, 100)
                is_chunk[spec.name] = len(probe_indices) > 1
    else:
        # 用 probe 结果推断: shape[0] > 1 视为 chunk
        for k in stat_keys:
            is_chunk[k] = probe[k].shape[0] > 1

    # 攒批后一次性 update，减少 per-step Python 开销
    ACCUM_SIZE = 1024
    buffers: dict[str, list[np.ndarray]] = {k: [] for k in stat_keys}
    count = 0
    t0 = time.time()

    pbar = tqdm(total=max_steps, desc="Computing stats", unit="step")
    for step in ds:
        for key in stat_keys:
            val = step[key]
            if not is_chunk[key]:
                # per-frame: (1, D) → squeeze 到 (D,)
                val = val.squeeze(0) if val.ndim > 1 and val.shape[0] == 1 else val
            buffers[key].append(val)
        count += 1

        if len(buffers[stat_keys[0]]) >= ACCUM_SIZE:
            for key in stat_keys:
                if is_chunk[key]:
                    # chunk 型: stack → (N, T, D)
                    batch = np.stack(buffers[key], axis=0)
                else:
                    # per-frame 型: stack/concat → (N, D)
                    batch = np.stack(buffers[key], axis=0)
                running[key].update(batch)
                buffers[key] = []

        pbar.update(1)
        if count >= max_steps:
            break

    # flush 剩余
    for key in stat_keys:
        if buffers[key]:
            if is_chunk[key]:
                batch = np.stack(buffers[key], axis=0)
            else:
                batch = np.stack(buffers[key], axis=0)
            running[key].update(batch)
            buffers[key] = []
    pbar.close()

    elapsed = time.time() - t0
    print(f"\nDone: {count} steps in {elapsed:.1f}s "
          f"({count / elapsed:.0f} steps/s)\n")

    # 汇总并保存
    output: dict[str, dict] = {emb_name: {}}
    for key in stat_keys:
        stats = running[key].get_statistics()
        stats["_running_state"] = running[key].state_dict()
        output[emb_name][key] = stats

        print(f"--- {key} ---")
        print(f"  shape: {stats['mean'].shape}")
        print(f"  mean:  {stats['mean']}")
        print(f"  std:   {stats['std']}")
        print(f"  q01:   {stats['q01']}")
        print(f"  q99:   {stats['q99']}")
        print(f"  count: {stats['count']}")

    save_norm_stats(output, args.output_path)
    print(f"\nSaved to {args.output_path}")


if __name__ == "__main__":
    main()
