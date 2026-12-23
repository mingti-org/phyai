"""Vision-only fusion over frozen MLP INT8; all weights and GEMMs stay identical."""

from pathlib import Path
import types
import torch
from pathlib import Path
from phyai_orin_int8._utils import source_module

ROOT = Path(__file__).resolve().parent


class VisionMLPFusion:
    def __init__(self, state, gelu_variant=0):
        self.state = state
        self.controller = state["vision_controller"]
        self.mode = "baseline"
        self.variant = int(gelu_variant)
        self.gelu = source_module(
            "phyai39_model_gelu", ROOT / "gelu_quant/ops.py"
        ).load()
        self.norm = source_module("phyai39_model_norm", ROOT / "norm_quant/ops.py")
        self.rows = []
        model = state["model"]
        modules = dict(model.named_modules())
        self.changed = []
        for i in range(27):
            name = f"vision.vision_tower.vision_model.encoder.layers.{i}"
            mlp = modules[name + ".mlp"]
            norm = modules[name + ".pre_ff_norm"]
            a = self.controller.records[name + ".mlp.fc1"]
            b = self.controller.records[name + ".mlp.fc2"]
            assert (
                not mlp.gated
                and mlp.activation == "gelu_tanh"
                and (a["n"], a["k"], b["n"], b["k"]) == (4304, 1152, 1152, 4304)
            )
            assert (
                a["cache"] and b["cache"]
            ), "Warm the retained eager vision once before installing fusion"
            row = dict(
                index=i,
                name=name,
                mlp=mlp,
                norm=norm,
                a=a,
                b=b,
                original_mlp=mlp.forward,
                original_norm=norm.forward,
                original_fc1=mlp.fc1.forward,
                original_fc2=mlp.fc2.forward,
                norm_h=torch.empty(
                    (512, 1152), device=norm.weight.device, dtype=torch.bfloat16
                ),
                calls={},
            )
            self.rows.append(row)

            def norm_forward(module, x, row=row):
                if self.mode not in ("norm", "combined"):
                    return row["original_norm"](x)
                xx = x.reshape(-1, 1152).contiguous()
                assert xx.shape[0] == 512 and x.dtype == torch.bfloat16
                cache = row["a"]["cache"][512, "rtn_own"]
                self.norm.norm_quant(
                    xx,
                    module.weight,
                    module.bias,
                    float(module.variance_epsilon),
                    cache["q"],
                    cache["sa"],
                    row["norm_h"],
                )
                phase = (
                    "capture" if torch.cuda.is_current_stream_capturing() else "eager"
                )
                row["calls"]["norm_" + phase] = row["calls"].get("norm_" + phase, 0) + 1
                # Preserve the public norm return, including its BF16 rounding; FC1 reuses q/sa.
                return row["norm_h"].reshape_as(x)

            def mlp_forward(module, x, row=row):
                mode = self.mode
                if mode == "baseline":
                    return row["original_mlp"](x)
                if mode in ("norm", "combined"):
                    h = self.mm(row["a"], x.shape)
                else:
                    h, _ = row["original_fc1"](x)
                if mode in ("gelu", "combined"):
                    cache = row["b"]["cache"][512, "rtn_own"]
                    self.gelu.gelu_quant(
                        h.reshape(512, 4304), cache["q"], cache["sa"], self.variant
                    )
                    out = self.mm(row["b"], h.shape)
                else:
                    h = module._act_fn(h)
                    out, _ = row["original_fc2"](h)
                phase = (
                    "capture" if torch.cuda.is_current_stream_capturing() else "eager"
                )
                row["calls"][mode + "_" + phase] = (
                    row["calls"].get(mode + "_" + phase, 0) + 1
                )
                return out

            norm.forward = types.MethodType(norm_forward, norm)
            mlp.forward = types.MethodType(mlp_forward, mlp)
            self.changed.extend([name + ".mlp", name + ".pre_ff_norm"])

    def mm(self, row, shape):
        cache = row["cache"][512, "rtn_own"]
        w, sw, inv = row["schemes"]["rtn_own"]
        assert inv.numel() == 0
        choice = self.controller.choices[f"N{row['n']}_K{row['k']}"]
        ops = (
            self.controller.ops
            if choice["library"] == "native"
            else self.controller.longk_ops
        )
        ops.mm(
            cache["q"],
            w,
            cache["sa"],
            sw,
            row["module"].bias,
            cache["y"],
            choice["variant"],
        )
        return cache["y"].reshape(*shape[:-1], row["n"])

    def set_mode(self, mode):
        assert mode in ("baseline", "gelu", "norm", "combined")
        self.mode = mode

    def describe(self):
        return dict(
            mode=self.mode,
            gelu_variant=self.variant,
            changed_forward_modules=self.changed,
            rows=[dict(layer=r["index"], calls=r["calls"]) for r in self.rows],
            weights_and_gemm_implementations_unchanged=True,
            norm_public_output_preserved=True,
        )
