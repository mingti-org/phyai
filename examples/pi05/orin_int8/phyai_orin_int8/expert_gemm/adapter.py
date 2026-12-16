"""Execution-only expert dispatch over existing quantized buffers and stage40 math."""

import importlib.util, types
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent


class ExpertGemmChoice:
    def __init__(self, state, choices):
        spec = importlib.util.spec_from_file_location(
            "phyai41_selected_native", ROOT / "native/ops.py"
        )
        ops = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ops)
        self.ext = ops.load()
        self.choices = dict(choices)
        self.backend = state["expert_backend"]
        self.original = self.backend.gemm
        self.mode = "baseline"
        self.lookup = {}
        self.calls = {}
        for i, layer in enumerate(state["model"].expert_stack.layers):
            for name in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]:
                mod = getattr(
                    layer.mlp if name in ["gate_up_proj", "down_proj"] else layer, name
                )
                self.lookup[mod._fusion_weight.data_ptr()] = dict(
                    layer=i, projection=name, module=mod
                )
        assert len(self.lookup) == 72
        owner = self

        def dispatch(_backend, q, w, sa, sw, y):
            row = owner.lookup.get(w.data_ptr())
            projection = None if row is None else row["projection"]
            active = (
                owner.mode != "baseline"
                and q.shape[0] == 10
                and projection in owner.choices
                and (owner.mode == "mixed" or projection == "gate_up_proj")
            )
            if active:
                owner.ext.gemm(q, w, sa, sw, y, int(owner.choices[projection]))
                owner.calls[projection] = owner.calls.get(projection, 0) + 1
            else:
                owner.original(q, w, sa, sw, y)

        self.wrapper = types.MethodType(dispatch, self.backend)
        self.backend.gemm = self.wrapper

    def set_mode(self, mode):
        assert mode in ["baseline", "gate_only", "mixed"]
        self.mode = mode

    def restore(self):
        assert self.backend.gemm is self.wrapper
        self.backend.gemm = self.original

    def describe(self):
        return dict(
            mode=self.mode,
            choices=self.choices,
            calls=self.calls,
            scope="Only existing72 expert weights and M10; original quantizer and model math unchanged; all other calls use original backend",
        )
