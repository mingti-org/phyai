"""Qualified per-shape BF16 replacement; keep rejected shapes on cuDNN."""

import importlib.util, types, torch
from phyai_orin_int8.base.base import ROOT


def install(model, backend, config):
    choices = config.get("bf16", {})
    assert choices
    spec = importlib.util.spec_from_file_location(
        "stage30_bf16_runtime", ROOT / "bf16/bf16.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    ext = loader.load_bf16()
    rows = []
    backend.bf16_calls = {}
    for name, mod in model.named_modules():
        if not name.startswith("vision.") or not name.endswith(
            (".qkv_proj", ".mlp.fc1")
        ):
            continue
        assert mod.tp_size == 1 and getattr(mod, "sp_axis", None) is None
        n, k = mod.weight.shape
        label = f"M512_N{n}_K{k}"
        if label not in choices:
            continue
        assert mod.weight.dtype == torch.bfloat16 and mod.weight.is_contiguous()
        original = mod.forward
        v = int(choices[label])
        mod._p30_bf16_cache = {}
        mod._p30_empty_bias = torch.empty(
            0, device=mod.weight.device, dtype=torch.bfloat16
        )

        def forward(self, x, original=original, name=name, n=n, k=k, v=v):
            if x.dtype != torch.bfloat16 or x.shape[-1] != k:
                return original(x)
            xx = x.reshape(-1, k)
            if xx.shape[0] != 512 or not xx.is_contiguous():
                return original(x)
            if 512 not in self._p30_bf16_cache:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("BF16 outputs must be warmed before capture")
                self._p30_bf16_cache[512] = torch.empty(
                    (512, n), device=x.device, dtype=x.dtype
                )
            y = self._p30_bf16_cache[512]
            bias = self.bias if not self.skip_bias_add else None
            ext.mm(
                xx, self.weight, self._p30_empty_bias if bias is None else bias, y, v
            )
            backend.bf16_calls[name] = dict(m=512, n=n, k=k, variant=v)
            return y.reshape(*x.shape[:-1], n), (
                self.bias if self.skip_bias_add else None
            )

        mod.forward = types.MethodType(forward, mod)
        rows.append(dict(module=name, shape_key=label, variant=v))
    assert len(rows) == 54
    return dict(
        modules=rows,
        non_target_shapes="unchanged cuDNN",
        math="BF16 multiplicands, FP32 accumulator and bias, one BF16 store; no splitK",
    )
