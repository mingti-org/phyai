"""Packed projection through the complete attention FSDP owner."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.utils.checkpoint import checkpoint

from enactive.modeling.components.vlm.vision_projection import configure_siglip_qkv_projection
from tools.ci.test_joint_training_attention_fsdp import (
    _average_reference_gradients,
    fsdp_process_group as _fsdp_process_group,
)
from tools.ci.test_vision_projection import _attention


fsdp_process_group = _fsdp_process_group


class _Block(nn.Module):
    def __init__(self, dtype, checkpointing):
        super().__init__()
        self.before = nn.Linear(32, 32, dtype=dtype)
        self.attention = _attention(dtype)
        configure_siglip_qkv_projection(self.attention, implementation="packed")
        self.after = nn.Linear(32, 8, dtype=dtype)
        self.checkpointing = checkpointing

    def forward(self, values):
        hidden = self.before(values)
        if self.checkpointing:
            hidden = checkpoint(self.attention, hidden, use_reentrant=False)[0]
        else:
            hidden = self.attention(hidden)[0]
        return self.after(hidden)


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and CUDA required",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_whole_attention_fsdp_full_gradients_and_updates(fsdp_process_group, dtype, checkpointing):
    world_size, rank, local_rank, device = fsdp_process_group
    report = {
        "passed": False,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "dtype": str(dtype),
        "checkpointing": checkpointing,
        "use_reentrant": False,
        "full_tensor_comparison": True,
        "steps": [],
    }
    try:
        torch.manual_seed(922)
        reference = _Block(dtype, checkpointing).to(device).train()
        candidate = deepcopy(reference)
        candidate.attention = FSDP(
            candidate.attention, device_id=device, use_orig_params=True, sharding_strategy=ShardingStrategy.FULL_SHARD
        )
        wrapped = FSDP(candidate, device_id=device, use_orig_params=True, sharding_strategy=ShardingStrategy.FULL_SHARD)
        assert not isinstance(candidate.attention.module.q_proj, FSDP)
        assert not isinstance(candidate.attention.module.k_proj, FSDP)
        assert not isinstance(candidate.attention.module.v_proj, FSDP)
        if world_size > 1:
            assert candidate.attention.sharding_strategy == ShardingStrategy.FULL_SHARD
        report["actual_sharding_strategy"] = str(candidate.attention.sharding_strategy)
        torch.manual_seed(307 + rank)
        values = torch.randn(2, 9, 32, device=device, dtype=dtype) + rank * 0.1
        cotangent = torch.randn(2, 9, 8, device=device, dtype=dtype)
        optimizers = [
            torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0, foreach=False)
            for model in (reference, wrapped)
        ]
        for step in range(2):
            old = reference.attention.q_proj.weight.detach().clone()
            expected = reference(values)
            actual = wrapped(values)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            expected.backward(cotangent)
            actual.backward(cotangent)
            _average_reference_gradients(reference, world_size)
            nonzero = 0
            with FSDP.summon_full_params(wrapped, recurse=True, writeback=False, with_grads=True):
                for name, parameter in candidate.named_parameters():
                    other = reference.get_parameter(name.replace("_fsdp_wrapped_module.", ""))
                    assert parameter.grad is not None and other.grad is not None
                    assert parameter.grad.isfinite().all()
                    torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0, msg=name)
                    nonzero += int(bool(parameter.grad.count_nonzero()))
            assert nonzero == len(list(reference.parameters()))
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            assert not torch.equal(old, reference.attention.q_proj.weight)
            with FSDP.summon_full_params(wrapped, recurse=True, writeback=False):
                for name, parameter in candidate.named_parameters():
                    other = reference.get_parameter(name.replace("_fsdp_wrapped_module.", ""))
                    torch.testing.assert_close(parameter, other, rtol=0, atol=0, msg=name)
                    assert parameter.dtype == dtype
            report["steps"].append(
                {
                    "step": step,
                    "forward_exact": True,
                    "full_gradients_exact": True,
                    "full_updated_parameters_exact": True,
                    "nonzero_parameter_gradients": nonzero,
                }
            )
        invalid = _attention(dtype, device)
        configure_siglip_qkv_projection(invalid, implementation="packed")
        invalid.q_proj = FSDP(
            invalid.q_proj, device_id=device, use_orig_params=True, sharding_strategy=ShardingStrategy.FULL_SHARD
        )
        with pytest.raises(ValueError, match="separately wrapped QKV"):
            invalid(values)
        report["independent_qkv_fsdp_rejected"] = True
        report["passed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        output = os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR")
        if output:
            root = Path(output)
            root.mkdir(parents=True, exist_ok=True)
            name = f"vision-qkv-rank-{rank}-{str(dtype).split('.')[-1]}-checkpoint-{int(checkpointing)}.json"
            (root / name).write_text(json.dumps(report, indent=2) + "\n")
