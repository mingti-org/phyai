"""Integrate the qualified paired epilogue while preserving standalone Linear API."""

import types, torch
from phyai_orin_int8.base.base import ROOT, producer
from phyai_orin_int8.base.fusion.paired import load_paired, interleave_gate_up


def install(model, backend, config):
    choices = config.get("fusion", {})
    assert choices, "paired choices must be qualified and frozen before install"
    ext = producer.load_extension()
    op = load_paired()
    quant_choices = __import__("json").loads(
        (producer.ROOT / "results/operator_qualification.json").read_text()
    )["choices"]
    records = []
    backend.fusion_calls = {}
    for stack in ["paligemma_lm", "expert_stack"]:
        role = "prefix" if stack == "paligemma_lm" else "expert"
        label = choices.get(role, "base")
        if label == "base":
            continue
        assert len(label) == 4 and label[0] == "f" and label[2] == "q"
        variant, qvariant = int(label[1]), int(label[3])
        target_m = 522 if role == "prefix" else 10
        for index, layer in enumerate(getattr(model, stack).layers):
            mlp = layer.mlp
            gate = mlp.gate_up_proj
            down = mlp.down_proj
            n, k = gate._fusion_weight.shape
            h = n // 2
            wp, swp = interleave_gate_up(gate._fusion_weight, gate._fusion_weight_scale)
            assert torch.equal(wp[0::2], gate._fusion_weight[:h]) and torch.equal(
                wp[1::2], gate._fusion_weight[h:]
            )
            assert torch.equal(
                swp[0::2].view(torch.int32),
                gate._fusion_weight_scale[:h].view(torch.int32),
            ) and torch.equal(
                swp[1::2].view(torch.int32),
                gate._fusion_weight_scale[h:].view(torch.int32),
            )
            mlp._p30_packed = (wp, swp)
            mlp._p30_act_cache = {}
            original = mlp.forward
            name = f"{stack}.layers.{index}.mlp"

            def forward(
                self,
                x,
                original=original,
                k=k,
                h=h,
                n=n,
                target_m=target_m,
                variant=variant,
                qvariant=qvariant,
                name=name,
            ):
                xx = x.reshape(-1, k).contiguous()
                m = xx.shape[0]
                if m != target_m:
                    return original(x)
                gate = self.gate_up_proj
                down = self.down_proj
                if m not in self._p30_act_cache:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("paired work buffers must be warmed")
                    self._p30_act_cache[m] = torch.empty(
                        (m, h), device=x.device, dtype=torch.bfloat16
                    )
                if m not in gate._fusion_cache:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("gate input buffers must be warmed")
                    gate._fusion_cache[m] = (
                        torch.empty((m, k), device=x.device, dtype=torch.int8),
                        torch.empty(m, device=x.device, dtype=torch.float32),
                        torch.empty((m, n), device=x.device, dtype=torch.bfloat16),
                    )
                dn = down._fusion_weight.shape[0]
                if m not in down._fusion_cache:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("down buffers must be warmed")
                    down._fusion_cache[m] = (
                        torch.empty((m, h), device=x.device, dtype=torch.int8),
                        torch.empty(m, device=x.device, dtype=torch.float32),
                        torch.empty((m, dn), device=x.device, dtype=torch.bfloat16),
                    )
                qa, sa, _ = gate._fusion_cache[m]
                qd, sd, y = down._fusion_cache[m]
                act = self._p30_act_cache[m]
                ext.quant(xx, qa, sa, quant_choices.get(f"quant_M{m}_K{k}", 1))
                op.gate_up(
                    qa, self._p30_packed[0], sa, self._p30_packed[1], act, variant
                )
                ext.quant(act, qd, sd, qvariant)
                backend.gemm(qd, down._fusion_weight, sd, down._fusion_weight_scale, y)
                backend.fusion_calls[name] = dict(
                    m=m, n=n, k=k, paired_variant=variant, quant_variant=qvariant
                )
                return y.reshape(*x.shape[:-1], dn)

            mlp.forward = types.MethodType(forward, mlp)
            records.append(
                dict(
                    module=name,
                    target_m=target_m,
                    n=n,
                    k=k,
                    choice=label,
                    weight_codes_and_scale_permutation_exact=True,
                    other_m="stage29 fallback",
                )
            )
    return dict(
        records=records,
        source="INT8 GEMM -> separately rounded BF16 gate/up -> FP32 tanh GeGLU product -> BF16 activation -> unchanged rowwise INT8 quant",
        weights_extra_bytes=sum(
            layer.mlp._p30_packed[0].numel() + layer.mlp._p30_packed[1].numel() * 4
            for stack in ["paligemma_lm", "expert_stack"]
            for layer in getattr(model, stack).layers
            if hasattr(layer.mlp, "_p30_packed")
        ),
    )
