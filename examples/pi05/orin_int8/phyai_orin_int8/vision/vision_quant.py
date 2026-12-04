"""Per-instance vision INT8 candidates; the disabled branch is frozen stage33."""

from pathlib import Path
import hashlib, json, re, types
import numpy as np
import torch
from pathlib import Path
from phyai_orin_int8._utils import source_module, digest

ROOT = Path(__file__).resolve().parent


class VisionQuant:
    def __init__(self, model, activation_stats=None):
        from phyai_orin_int8.base.base import producer

        self.hf = producer.hf_ops()
        self.native = source_module(
            "phyai36_model_native", ROOT / "native/native_ops.py"
        )
        self.ops = self.native.load()
        choice_path = ROOT / "results/gemm_choices.json"
        if choice_path.exists():
            self.choices = json.loads(choice_path.read_text())["choices"]
        else:
            self.choices = {
                key: dict(library="native", variant=v)
                for key, v in json.loads(
                    (ROOT / "results/operator_choices.json").read_text()
                )["choices"].items()
            }
        self.longk_ops = (
            source_module(
                "phyai36_model_longk", ROOT / "native_longk/native_ops.py"
            ).load()
            if any(c["library"] == "native_longk" for c in self.choices.values())
            else None
        )
        self.records = {}
        self.enabled = {}
        self.fused = None
        self.stats = activation_stats or {}
        self.fused = source_module(
            "phyai_orin_scaled_quant", ROOT / "scaled_quant/ops.py"
        ).load()
        before = [
            (n, id(p), p.data_ptr(), p._version if not p.is_inference() else None)
            for n, p in list(model.named_parameters()) + list(model.named_buffers())
        ]
        for name, mod in model.named_modules():
            if not name.startswith("vision.") or not name.endswith(
                (".qkv_proj", ".o_proj", ".mlp.fc1", ".mlp.fc2")
            ):
                continue
            match = re.search(r"\.layers\.(\d+)\.", name)
            assert match
            n, k = mod.weight.shape
            assert (
                mod.weight.dtype == torch.bfloat16
                and mod.bias is not None
                and not mod.skip_bias_add
            )
            row = dict(
                name=name,
                module=mod,
                original=mod.forward,
                layer=int(match.group(1)),
                part=name.split(".")[-1],
                n=n,
                k=k,
                schemes={},
                cache={},
                calls={},
            )
            self.records[name] = row
            self._scheme(row, "rtn")

            def forward(module, x, row=row):
                scheme = self.enabled.get(row["name"])
                if scheme is None:
                    return row["original"](x)
                k = row["k"]
                n = row["n"]
                xx = x.reshape(-1, k).contiguous()
                m = xx.shape[0]
                if m != 512:
                    raise ValueError("Vision INT8 experiment expects M512")
                w, sw, inv = self._scheme(row, scheme)
                key = (m, scheme)
                if key not in row["cache"]:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Vision quant buffers must be warmed before capture"
                        )
                    row["cache"][key] = dict(
                        q=torch.empty((m, k), device=x.device, dtype=torch.int8),
                        sa=torch.empty(m, device=x.device, dtype=torch.float32),
                        y=torch.empty((m, n), device=x.device, dtype=torch.bfloat16),
                        f=torch.empty((m, k), device=x.device, dtype=torch.float32)
                        if inv.numel()
                        else None,
                        b=torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
                        if inv.numel()
                        else None,
                    )
                cache = row["cache"][key]
                if not inv.numel():
                    if scheme == "rtn_own":
                        if self.fused is None:
                            raise RuntimeError(
                                "Own identity quantizer is not qualified"
                            )
                        self.fused.quant(xx, inv, cache["q"], cache["sa"])
                    else:
                        self.hf.quantize_int8_rowwise_bf16(xx, cache["q"], cache["sa"])
                elif self.fused is not None:
                    self.fused.quant(xx, inv, cache["q"], cache["sa"])
                else:
                    torch.mul(xx, inv, out=cache["f"])
                    cache["b"].copy_(cache["f"])
                    self.hf.quantize_int8_rowwise_bf16(
                        cache["b"], cache["q"], cache["sa"]
                    )
                choice = self.choices[f"N{n}_K{k}"]
                ops = self.ops if choice["library"] == "native" else self.longk_ops
                ops.mm(
                    cache["q"],
                    w,
                    cache["sa"],
                    sw,
                    module.bias,
                    cache["y"],
                    choice["variant"],
                )
                phase = (
                    "capture" if torch.cuda.is_current_stream_capturing() else "eager"
                )
                row["calls"][(scheme, phase)] = row["calls"].get((scheme, phase), 0) + 1
                return cache["y"].reshape(*x.shape[:-1], n), None

            mod.forward = types.MethodType(forward, mod)
        assert len(self.records) == 108
        after = [
            (n, id(p), p.data_ptr(), p._version if not p.is_inference() else None)
            for n, p in list(model.named_parameters()) + list(model.named_buffers())
        ]
        assert before == after, "registered parameter/buffer identity or value changed"

    def _scheme(self, row, scheme):
        if scheme in row["schemes"]:
            return row["schemes"][scheme]
        if scheme == "rtn_own":
            row["schemes"][scheme] = self._scheme(row, "rtn")
            return row["schemes"][scheme]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Weights/scale schemes must be prepared before graph capture"
            )
        mod = row["module"]
        w = mod.weight
        if scheme == "rtn":
            inv = torch.empty(0, device=w.device, dtype=torch.float32)
            source = w
        else:
            assert scheme in ("sq03", "sq05", "sq07") and row["name"] in self.stats
            alpha = int(scheme[-2:]) / 10
            amax = torch.from_numpy(self.stats[row["name"]].copy()).to(w.device)
            wmax = w.float().abs().amax(dim=0)
            scale = (
                amax.clamp_min(1e-5).pow(alpha) / wmax.clamp_min(1e-5).pow(1 - alpha)
            ).clamp(1e-5, 1e5)
            inv = scale.reciprocal().contiguous()
            source = (w.float() * scale[None, :]).to(torch.bfloat16).contiguous()
            assert torch.isfinite(source).all()
        q = torch.empty_like(w, dtype=torch.int8)
        sw = torch.empty(w.shape[0], device=w.device, dtype=torch.float32)
        self.hf.quantize_int8_rowwise_bf16(source, q, sw)
        row["schemes"][scheme] = (q, sw, inv)
        return q, sw, inv

    def set_policy(self, modules, scheme="rtn"):
        if isinstance(modules, dict):
            mapping = dict(modules)
        else:
            mapping = {n: scheme for n in modules}
        assert set(mapping) <= set(self.records)
        for name, s in mapping.items():
            self._scheme(self.records[name], s)
        self.enabled = mapping

    def describe(self):
        return dict(
            gemm_choices=self.choices,
            enabled=dict(self.enabled),
            quantized_modules=len(self.enabled),
            original_weights_retained_for_fallback=True,
            fused_scaled_quant=self.fused is not None,
            weights=[
                dict(
                    name=n,
                    scheme=s,
                    codes_sha256=digest(self.records[n]["schemes"][s][0]),
                    scale_sha256=digest(self.records[n]["schemes"][s][1]),
                    inv_channel_scale_sha256=digest(self.records[n]["schemes"][s][2]),
                )
                for n, s in sorted(self.enabled.items())
            ],
            calls={
                n: [
                    dict(scheme=k[0], phase=k[1], count=v)
                    for k, v in sorted(r["calls"].items())
                ]
                for n, r in self.records.items()
                if r["calls"]
            },
        )


def collect_stats(model, rows, infer, policy):
    stats = {}
    counts = {}
    handles = []
    for name, mod in model.named_modules():
        if not name.startswith("vision.") or not name.endswith(
            (".qkv_proj", ".o_proj", ".mlp.fc1", ".mlp.fc2")
        ):
            continue

        def pre(module, args, name=name):
            x = args[0].reshape(-1, args[0].shape[-1])
            v = x.float().abs().amax(dim=0)
            if name not in stats:
                stats[name] = v
            else:
                torch.maximum(stats[name], v, out=stats[name])
            counts[name] = counts.get(name, 0) + 1

        handles.append(mod.register_forward_pre_hook(pre))
    for _, req in rows:
        infer(policy, req)
    for h in handles:
        h.remove()
    assert len(stats) == 108 and set(counts.values()) == {len(rows)}
    return {name: v.cpu().numpy() for name, v in stats.items()}, counts
