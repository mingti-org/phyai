"""Packed QKV -> same RoPE arithmetic -> direct paged K/V, with same attention backend."""

import types
import torch
from pathlib import Path
from phyai_orin_int8._utils import source_module

ROOT = Path(__file__).resolve().parent


class PackedQKVFlow:
    def __init__(self, state, variant=0, shared_scratch=False):
        self.state = state
        self.mode = "baseline"
        self.variant = int(variant)
        self.shared_scratch = bool(shared_scratch)
        self.ops = source_module("phyai40_rope_kv", ROOT / "rope_kv/ops.py").load()
        self.rows = []
        self.buffers = {}
        self.shared_arena = None
        self.changed = []
        s = state["scheduler"]
        self.pool = s.kv_pool
        rope = state["model"].rope
        assert s.max_batch_size == 1
        assert (
            self.pool.page_size == 1
            and self.pool.num_kv_heads == 1
            and self.pool.head_dim == 256
        )
        assert (
            rope.head_dim == rope.rotary_dim == 256
            and not rope.interleave
            and rope.cos_sin_cache.dtype == torch.float32
        )
        self.cos_sin = rope.cos_sin_cache
        self.fallback_calls = {}
        self.attention_calls = {}
        self.validated_request_keys = set()
        for stack, scope in [("paligemma_lm", "prefix"), ("expert_stack", "expert")]:
            for i, layer in enumerate(getattr(state["model"], stack).layers):
                assert (
                    layer.q_heads_local == 8
                    and layer.kv_heads_local == 1
                    and layer.head_dim == 256
                )
                row = dict(
                    layer=layer,
                    index=i,
                    scope=scope,
                    original=layer.forward,
                    name=f"{stack}.layers.{i}",
                    calls={},
                )
                self.rows.append(row)
                self.changed.append(row["name"])
                if scope == "prefix":

                    def prefix(layer, h, position_ids, rope, attn_ctx, row=row):
                        if (
                            self.mode not in ["prefix", "both"]
                            or h.ndim != 2
                            or h.shape[0] not in (528, 560)
                        ):
                            return row["original"](h, position_ids, rope, attn_ctx)
                        residual = h
                        n = layer.input_layernorm(h)
                        fused, _ = layer.qkv_proj(n)
                        attn_out = self.attend(row, fused, position_ids, attn_ctx)
                        flat = attn_out.reshape(*attn_out.shape[:-2], -1)
                        out, _ = layer.o_proj(flat)
                        h = residual + out
                        residual = h
                        m = layer.post_attention_layernorm(h)
                        m = layer.mlp(m)
                        return residual + m

                    layer.forward = types.MethodType(prefix, layer)
                else:

                    def expert(
                        layer,
                        h,
                        position_ids,
                        cond,
                        rope,
                        attn_ctx,
                        *,
                        modulation=None,
                        row=row,
                    ):
                        if (
                            self.mode not in ["expert", "both"]
                            or h.ndim != 2
                            or h.shape[0] != 10
                        ):
                            return row["original"](
                                h,
                                position_ids,
                                cond,
                                rope,
                                attn_ctx,
                                modulation=modulation,
                            )
                        residual = h
                        if modulation is None:
                            n, gate_attn = layer.input_layernorm(h, cond)
                        else:
                            n, gate_attn = layer.input_layernorm(
                                h, modulation=modulation.input_ln
                            )
                        fused, _ = layer.qkv_proj(n)
                        attn_out = self.attend(row, fused, position_ids, attn_ctx)
                        flat = attn_out.reshape(*attn_out.shape[:-2], -1)
                        out, _ = layer.o_proj(flat)
                        h = torch.addcmul(residual, out, gate_attn)
                        residual = h
                        if modulation is None:
                            m, gate_mlp = layer.post_attention_layernorm(h, cond)
                        else:
                            m, gate_mlp = layer.post_attention_layernorm(
                                h, modulation=modulation.post_attention_ln
                            )
                        m = layer.mlp(m)
                        return torch.addcmul(residual, m, gate_mlp)

                    layer.forward = types.MethodType(expert, layer)

    def attend(self, row, fused, position_ids, ctx):
        assert ctx.kv_pool is self.pool and not ctx.mode.is_idle()
        scope = row["scope"]
        m = fused.shape[0]
        assert (
            fused.shape == (m, 2560)
            and fused.is_contiguous()
            and fused.dtype == torch.bfloat16
        )
        assert (
            position_ids.dtype == torch.int32
            and position_ids.is_contiguous()
            and position_ids.numel() == m
        )
        indices = ctx.write_indices
        assert (
            indices.dtype == torch.int64
            and indices.is_contiguous()
            and indices.numel() == m
        )
        if self.shared_scratch and self.shared_arena is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Shared Q arena must be allocated before capture")
            self.shared_arena = torch.empty(
                (560, 8, 256), device=fused.device, dtype=torch.bfloat16
            )
        key = ("shared_arena", m) if self.shared_scratch else (scope, row["index"], m)
        if key not in self.buffers:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Q scratch must be allocated by eager warmup before capture"
                )
            self.buffers[key] = (
                self.shared_arena[:m]
                if self.shared_scratch
                else torch.empty((m, 8, 256), device=fused.device, dtype=torch.bfloat16)
            )
        q = self.buffers[key]
        kcache, vcache = self.pool.kv_buffer(row["index"])
        self.ops.forward(
            fused,
            position_ids.reshape(-1),
            self.cos_sin,
            indices,
            q,
            kcache,
            vcache,
            self.variant,
        )
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
        row["calls"][phase] = row["calls"].get(phase, 0) + 1
        # Same wrapper, same planned metadata and same cache: only its input production changes.
        return ctx.plan.wrapper.run(q, (kcache, vcache))

    def set_mode(self, mode):
        assert mode in ["baseline", "prefix", "expert", "both"]
        self.mode = mode

    def describe(self):
        return dict(
            mode=self.mode,
            variant=self.variant,
            shared_scratch=self.shared_scratch,
            q_scratch_buffers=len(self.buffers),
            q_scratch_bytes=sum(
                t.numel() * t.element_size()
                for k, t in self.buffers.items()
                if k[0] != "shared_arena"
            )
            + (
                self.shared_arena.numel() * self.shared_arena.element_size()
                if self.shared_arena is not None
                else 0
            ),
            shared_arena_bytes=self.shared_arena.numel()
            * self.shared_arena.element_size()
            if self.shared_arena is not None
            else 0,
            q_scratch=[
                dict(key=list(k), shape=list(v.shape), ptr=v.data_ptr())
                for k, v in self.buffers.items()
            ],
            changed_forward_modules=self.changed,
            rows=[
                dict(scope=r["scope"], layer=r["index"], calls=r["calls"])
                for r in self.rows
            ],
            math="Same normalization/GEMM/attention/gating; installed FlashInfer RoPE helper; direct original-BF16 cache writes",
            padding="Slot0 not written; caller validates all live read indices are positive and all positive writes unique",
            fallback="Unqualified prefix shapes and other row counts call the original stage39 layer body",
        )


def capture_prefix_graphs(state):
    runner = state["scheduler"].llm_runner
    # Keep backend metadata/wrapper addresses; never call runner.setup() here.
    out = {}
    previous = runner.graphs
    try:
        for m in (528, 560):
            runner.attn_backend.replay_metadata(
                runner._capture_plan, runner._capture_seed_metadata(m)
            )
            out[m] = runner._capture_graph(m)
        runner.graphs = out
        return out
    except BaseException:
        runner.graphs = previous
        raise
    finally:
        state["scheduler"]._last_layout_key = None
