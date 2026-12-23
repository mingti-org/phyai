"""Only the verified constant N10 expert index buffer uses the paired KV copy."""

import types
import torch
from pathlib import Path
from phyai_orin_int8._utils import source_module

ROOT = Path(__file__).resolve().parent


class ExpertKVCopy:
    def __init__(self, state):
        runner = state["scheduler"].expert_runner
        pool = runner.kv_pool
        indices = runner.write_indices_suffix_buf
        slots = indices.detach().cpu()
        assert (
            slots.shape == (10,)
            and len(set(slots.tolist())) == 10
            and slots.min() >= 0
            and slots.max() < pool.num_slots
        )
        assert pool.page_size == 1 and pool.num_kv_heads == 1 and pool.head_dim == 256
        self.expected_ptr = indices.data_ptr()
        self.expected_values = slots.tolist()
        self.mode = False
        self.pool = pool
        self.original = pool.write_kv
        self.ops = source_module("phyai39_model_kv_copy", ROOT / "kv_copy/ops.py")
        self.calls = dict(fused_eager=0, fused_capture=0, fallback=0)

        def write(pool, layer, slot_indices, k, v):
            if (
                self.mode
                and slot_indices.data_ptr() == self.expected_ptr
                and slot_indices.shape == (10,)
            ):
                self.ops.write_kv(
                    k, v, slot_indices, pool.k_buffers[layer], pool.v_buffers[layer]
                )
                key = (
                    "fused_capture"
                    if torch.cuda.is_current_stream_capturing()
                    else "fused_eager"
                )
                self.calls[key] += 1
                return
            self.calls["fallback"] += 1
            return self.original(layer, slot_indices, k, v)

        pool.write_kv = types.MethodType(write, pool)

    def set_mode(self, enabled):
        self.mode = bool(enabled)

    def verify_indices(self, state):
        assert (
            state["scheduler"]
            .expert_runner.write_indices_suffix_buf.detach()
            .cpu()
            .tolist()
            == self.expected_values
        )

    def describe(self):
        return dict(
            mode=self.mode,
            index_values=self.expected_values,
            n=10,
            head_count=1,
            head_dim=256,
            unique_in_range_verified=True,
            prefix_and_other_indices="Original write_kv fallback",
            arithmetic="Two pure BF16/uint16 copies, no RoPE math or attention implementation changed",
            calls=dict(self.calls),
        )
