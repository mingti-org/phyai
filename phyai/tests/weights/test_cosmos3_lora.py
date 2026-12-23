"""Check Cosmos3 LoRA updates with unequal Q/K/V widths and split buckets."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from phyai.models.cosmos3.weights_rl_cosmos3 import Cosmos3LoRAUpdate


def test_repeated_cosmos3_lora_sync(tmp_path: Path):
    layer = nn.Module()
    attention = nn.Module()
    layer.cross_attention = attention
    attention.qkv_proj = nn.Linear(6, 12, bias=False, dtype=torch.bfloat16)
    attention.qkv_proj.output_partition_sizes = [6, 3, 3]
    attention.to_out = nn.Linear(6, 6, bias=False, dtype=torch.bfloat16)
    model = nn.Module()
    model.gen_layers = nn.ModuleList([layer])

    targets = dict(
        zip(
            ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"),
            (*attention.qkv_proj.weight.split([6, 3, 3]), attention.to_out.weight),
            strict=True,
        )
    )
    bases, adapters, expected = {}, {}, {}
    rng = torch.Generator().manual_seed(19)
    for leaf, target in targets.items():
        name = f"layers.0.self_attn.{leaf}"
        base = target.detach().clone()
        bases[name + ".weight"] = base
        a = torch.randn(2, 6, generator=rng)
        b = torch.randn(base.shape[0], 2, generator=rng)
        adapters[name + ".lora_A.weight"] = a
        adapters[name + ".lora_B.weight"] = b
        expected[leaf] = (base.float() + 2 * (b @ a)).to(base.dtype)
    save_file(bases, str(tmp_path / "model.safetensors"))
    receiver = Cosmos3LoRAUpdate(model, tmp_path, rank=2, alpha=4)
    receiver.begin()
    with pytest.raises(ValueError, match="Incomplete"):
        receiver.finish()
    for _ in range(2):
        receiver.begin()
        for name in reversed(adapters):
            receiver.apply({name: adapters[name]})
        assert receiver.finish() == {"tensors": 8, "projections": 4}
        for leaf, target in targets.items():
            torch.testing.assert_close(target, expected[leaf], rtol=0, atol=0)

    receiver.begin()
    receiver.apply(dict(list(adapters.items())[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        receiver.finish()
    receiver.abort()

    # A malformed later shard must leave all live projections at the previous version.
    previous = {leaf: target.detach().clone() for leaf, target in targets.items()}
    damaged = dict(bases)
    key = next(reversed(damaged))
    damaged[key] = damaged[key][:-1].contiguous()
    save_file(damaged, str(tmp_path / "model.safetensors"))
    receiver.begin()
    receiver.apply({key: torch.zeros_like(value) for key, value in adapters.items()})
    with pytest.raises(ValueError, match="Checkpoint projection"):
        receiver.finish()
    for leaf, target in targets.items():
        torch.testing.assert_close(target, previous[leaf], rtol=0, atol=0)
