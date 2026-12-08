"""Epoch sampling for map-style trajectory sources with an ordered frame index."""

from collections.abc import Iterator, Sized
import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import DistributedSampler, RandomSampler, Sampler


class FrameBlockSampler(Sampler[int]):
    """Shuffle runs of logical frames and partition the resulting stream across ranks."""

    def __init__(self, length: int, *, block_frames: int, world_size: int, rank: int,
                 seed: int, shuffle: bool, drop_last: bool) -> None:
        if length < 1 or block_frames < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid frame block size, sample count or distributed rank")
        self.length = length
        self.block_frames = min(block_frames, length)
        self.rank = rank
        self.rank_size = length // world_size if drop_last else math.ceil(length / world_size)
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def __len__(self) -> int:
        return self.rank_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        full_blocks = self.length // self.block_frames
        rng = np.random.default_rng([self.seed, self.epoch])
        blocks = rng.permutation(full_blocks) if self.shuffle else range(full_blocks)
        offset = int(rng.integers(self.length)) if self.shuffle else 0
        position = self.rank * self.rank_size
        stop = position + self.rank_size
        while position < stop:
            ordinal = position % self.length
            block, within = divmod(ordinal, self.block_frames)
            source_block = int(blocks[block]) if block < full_blocks else block
            first = source_block * self.block_frames + within + offset
            count = min(self.block_frames - within, self.length - ordinal, stop - position)
            for step in range(count):
                yield (first + step) % self.length
            position += count


def build_frame_sampler(dataset: Sized, *, config: dict, training_args: Any, world_size: int,
                        rank: int, block_frames: int | None) -> Sampler[int] | None:
    shuffle = bool(config.get("shuffle", True))
    distributed_seed = int(config.get("distributed_sampler_seed", 0))
    if block_frames is not None:
        return FrameBlockSampler(
            len(dataset), block_frames=block_frames, world_size=world_size, rank=rank,
            seed=distributed_seed, shuffle=shuffle, drop_last=getattr(training_args, "dataloader_drop_last", False),
        )
    if world_size > 1:
        return DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, seed=distributed_seed, shuffle=shuffle,
            drop_last=bool(getattr(training_args, "dataloader_drop_last", True)),
        )
    if shuffle:
        seed = int(config.get("seed", getattr(training_args, "seed", 42)))
        return RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
    return None
