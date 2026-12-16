"""Per-instance expert-only fusion; stage41 GEMM choices and other graphs survive."""

from pathlib import Path
import importlib.util, types, sys
import torch

ROOT = Path(__file__).resolve().parent


class ExpertNormQuant:
    def __init__(self, state):
        spec = importlib.util.spec_from_file_location(
            "phyai42_native",
            ROOT / "native/__init__.py",
            submodule_search_locations=[str(ROOT / "native")],
        )
        self.ops = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.ops
        spec.loader.exec_module(self.ops)
        self.state = state
        self.backend = state["expert_backend"]
        self.mode = "baseline"
        self.rows = []
        self.saved = []
        self.calls = {}
        self.flow = state["stage40_handles"]["flow"]
        self.flow_rows = {
            id(row["layer"]): row for row in self.flow.rows if row["scope"] == "expert"
        }
        assert len(self.flow_rows) == 18 and self.flow.mode == "both"
        for i, layer in enumerate(state["model"].expert_stack.layers):
            local = {}
            for phase, norm_name, projection in [
                ("input", "input_layernorm", "qkv_proj"),
                ("post", "post_attention_layernorm", "gate_up_proj"),
            ]:
                norm = getattr(layer, norm_name)
                linear = getattr(
                    layer.mlp if projection == "gate_up_proj" else layer, projection
                )
                q, scale, y = linear._fusion_cache[10]
                assert (
                    q.shape == (10, 1024)
                    and q.dtype == torch.int8
                    and scale.shape == (10,)
                )
                row = dict(
                    index=i,
                    phase=phase,
                    norm=norm,
                    linear=linear,
                    q=q,
                    scale=scale,
                    y=y,
                    normalized=torch.empty(
                        (10, 1024), device=q.device, dtype=torch.bfloat16
                    ),
                    gate=torch.empty((1, 1024), device=q.device, dtype=torch.bfloat16),
                    residual=torch.empty(
                        (10, 1024), device=q.device, dtype=torch.bfloat16
                    ),
                    eps=float(norm.variance_epsilon),
                )
                local[phase] = row
                self.rows.append(row)
                old = norm.forward
                self.saved.append((norm, old))

                def nf(norm, x, cond=None, *, modulation=None, row=row, old=old):
                    if (
                        self.mode == "baseline"
                        or x.shape != (10, 1024)
                        or x.dtype != torch.bfloat16
                        or modulation is None
                        or modulation.shape != (1, 3072)
                        or not x.is_contiguous()
                        or not modulation.is_contiguous()
                    ):
                        return old(x, cond, modulation=modulation)
                    assert cond is None
                    return self.run(row, x, modulation)

                norm.forward = types.MethodType(nf, norm)
                old = linear.forward
                self.saved.append((linear, old))

                def lf(linear, x, row=row, old=old):
                    if (
                        self.mode == "baseline"
                        or x.shape != (10, 1024)
                        or x.data_ptr() != row["normalized"].data_ptr()
                    ):
                        return old(x)
                    self.backend.gemm(
                        row["q"],
                        linear._fusion_weight,
                        row["scale"],
                        linear._fusion_weight_scale,
                        row["y"],
                    )
                    key = "skip_quant_" + row["phase"]
                    self.calls[key] = self.calls.get(key, 0) + 1
                    return row["y"], None

                linear.forward = types.MethodType(lf, linear)
            old = layer.forward
            self.saved.append((layer, old))
            flow_row = self.flow_rows[id(layer)]

            def forward(
                layer,
                h,
                position_ids,
                cond,
                rope,
                attn_ctx,
                *,
                modulation=None,
                local=local,
                old=old,
                flow_row=flow_row,
            ):
                if (
                    self.mode != "post_residual_norm_quant"
                    or h.shape != (10, 1024)
                    or modulation is None
                ):
                    return old(
                        h, position_ids, cond, rope, attn_ctx, modulation=modulation
                    )
                residual = h
                n, gate_attn = layer.input_layernorm(h, modulation=modulation.input_ln)
                fused, _ = layer.qkv_proj(n)
                attn = self.flow.attend(flow_row, fused, position_ids, attn_ctx)
                flat = attn.reshape(*attn.shape[:-2], -1)
                out, _ = layer.o_proj(flat)
                row = local["post"]
                m, gate_mlp = self.run(
                    row,
                    out,
                    modulation.post_attention_ln,
                    residual=residual,
                    residual_gate=gate_attn,
                )
                h = row["residual"]
                m = layer.mlp(m)
                return torch.addcmul(h, m, gate_mlp)

            layer.forward = types.MethodType(forward, layer)

    def run(self, row, x, modulation, *, residual=None, residual_gate=None):
        self.ops.launch(
            x,
            modulation,
            row["q"],
            row["scale"],
            row["gate"],
            row["normalized"],
            eps=row["eps"],
            residual=residual,
            residual_gate=residual_gate,
            residual_out=row["residual"] if residual is not None else None,
            num_warps=4,
        )
        kind = ("residual_" if residual is not None else "") + row["phase"]
        self.calls[kind] = self.calls.get(kind, 0) + 1
        return row["normalized"], row["gate"]

    def set_mode(self, mode):
        assert mode in ["baseline", "norm_quant", "post_residual_norm_quant"]
        self.mode = mode

    def restore(self):
        for module, old in reversed(self.saved):
            module.forward = old

    def describe(self):
        return dict(
            mode=self.mode,
            rows=len(self.rows),
            calls=dict(self.calls),
            fixed_gemm_choices=self.state["stage41_adapter"].describe(),
            math="BF16 residual before RMS; original per-step Ada modulation; BF16 norm before exact row quant; stage41 GEMMs retained",
            fallback="Original forwards for other shapes, noncontiguous input, missing/different modulation",
            expected_expert_kernel_counts=dict(
                baseline=3150, norm_quant=2790, post_residual_norm_quant=2610
            ),
        )
