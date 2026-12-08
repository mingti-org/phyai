"""Time the public SFT loader through its deferred worker-to-rank handoff on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from enactive.data.common.dataloaders import build_vla_dataloaders
from enactive.data.vla import build_vla_data, read_dataset_config, resolve_trajectory_representation_from_config
from enactive.training.sft.args import CoTrainDataArguments
from enactive.training.sft.collator_deferred import DEFERRED_COLLATION_KEY
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


META_KEYS = (
    "kind", "execution", "source", "dataset_name", "dataset_path", "episode_index",
    "trajectory_id", "step_index", "base_index", "frame_index", "step_id", "manifest",
    "manifest_index", "vqa_image_count", "mixture_component", "mixture_sample_index", "mixture_component_index",
    "data_mixture_component", "data_mixture_sample_index", "data_mixture_worker_index", "images",
)


def implementation(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def packed_image_storage(payload):
    groups = getattr(payload, "image_batches", ())
    if not groups:
        groups = (getattr(payload, "rgb_batches", None) or {}).values()
    return [dict(shape=list(group.shape), dtype=str(group.dtype), shared=group.is_shared(), nbytes=group.nbytes)
            for group in groups]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--consumer-ms", type=float, default=0, help="Sleep once after each handoff, including warmup")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1, help="Logical sampler rank count only")
    parser.add_argument("--visual-memory", type=json.loads, default={"type": "native"})
    parser.add_argument("--prompt", default="scripts/configs/prompts/cot_4img.py")
    parser.add_argument("--generator-frames", type=int, default=8)
    parser.add_argument("--group-by-vla-length", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.batches, args.prefetch) < 1 or min(args.workers, args.warmup, args.consumer_ms) < 0:
        parser.error("Invalid batch, worker, prefetch, warmup or timing window")
    if not 0 <= args.rank < args.world_size:
        parser.error("rank must be in [0, world_size)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    config = read_dataset_config(args.data)
    data_args = CoTrainDataArguments(memory_size=args.generator_frames, group_by_vla_length=args.group_by_vla_length)
    data_args.visual_memory_config = args.visual_memory
    training = SimpleNamespace(
        device="cpu", output_dir=str(args.output.parent), seed=args.seed, eval_strategy="no",
        dataloader_num_workers=args.workers, dataloader_prefetch_factor=args.prefetch,
        dataloader_persistent_workers=bool(args.workers), dataloader_pin_memory=False, dataloader_drop_last=True,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        world_size=args.world_size, process_index=args.rank,
    )
    started = datetime.now(timezone.utc).isoformat()
    begin = time.perf_counter()
    result = build_vla_data(
        config_path=args.data, config_data=config, data_args=data_args, training_args=training,
        traj_repr=resolve_trajectory_representation_from_config(config), resolved_inject_rel_pose_generator=False,
        world_size=args.world_size, rank=args.rank, is_main_process=args.rank == 0, inspect_sample=False,
    )
    collator = VLACoTrainDataCollator(processor=None, prompt_path=args.prompt, defer_to_model_device=True)
    loader, _ = build_vla_dataloaders(vla_build=result, vla_collator=collator, training_args=training)
    loader.set_epoch(args.epoch)
    constructed = time.perf_counter()
    iter_batches = iter(loader)
    iterated = time.perf_counter()
    classes = {name: implementation(getattr(loader, name)) for name in ("dataset", "sampler", "batch_sampler", "collate_fn")}
    print(json.dumps({"pipeline": classes, "dataset_rows": len(loader.dataset)}), flush=True)
    batches = []
    sample_counts = Counter()
    first_image_storage = None
    window_start = None
    for index in range(args.warmup + args.batches):
        begin_next = time.perf_counter()
        if index == args.warmup:
            window_start = begin_next
        batch = next(iter_batches)
        received = time.perf_counter()
        if index == 0:
            first_image_storage = packed_image_storage(batch[DEFERRED_COLLATION_KEY])
        sample_meta = [{key: meta[key] for key in META_KEYS if key in meta} for meta in batch["sample_meta"]]
        size = len(batch["_deferred_batch_size"])
        if size != len(sample_meta):
            raise ValueError("Worker handoff lost sample provenance")
        if index >= args.warmup:
            sample_counts.update(str(meta.get("source", meta.get("mixture_component", "unspecified"))) for meta in sample_meta)
        del batch
        before_sleep = time.perf_counter()
        if args.consumer_ms:
            time.sleep(args.consumer_ms / 1000)
        after_sleep = time.perf_counter()
        batches.append(dict(index=index, size=size, warmup=index < args.warmup,
                            wait_ms=1000 * (received - begin_next), sleep_ms=1000 * (after_sleep - before_sleep),
                            sample_meta=sample_meta))
    wall = after_sleep - window_start
    measured = batches[args.warmup:]
    waits = [row["wait_ms"] for row in measured]
    summary = dict(samples=sum(sample_counts.values()), wall_s=wall, samples_per_s=sum(sample_counts.values()) / wall,
                   wait_p50_ms=float(np.percentile(waits, 50)), wait_p95_ms=float(np.percentile(waits, 95)),
                   wait_sum_s=sum(waits) / 1000, source_counts=dict(sample_counts))
    owners = {Path(module.__file__) for name, module in sys.modules.copy().items()
              if name.startswith(("enactive.data.", "enactive.training.sft.collator", "enactive.training.sft.vla_collator"))
              and getattr(module, "__file__", "").endswith(".py")}
    evidence = dict(
        started_utc=started, host=socket.gethostname(), slurm_job=os.getenv("SLURM_JOB_ID"),
        affinity=sorted(os.sched_getaffinity(0)), python=sys.executable, torch=torch.__version__, cwd=os.getcwd(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), argv=sys.argv,
        owner_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(owners)},
        config=config, args=vars(args), data_kind=result.data_kind, sample_contract=result.sample_contract,
        pipeline=classes, dataset_rows=len(loader.dataset), construction_s=constructed - begin,
        iterator_s=iterated - constructed, first_batch_packed_image_storage=first_image_storage,
        summary=summary, batches=batches,
    )
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
