"""Isolated PhyAI rowwise INT8 backend and optional exact GeGLU-quant fusion."""

from __future__ import annotations
import gc, hashlib, json, types
from pathlib import Path
import torch
from phyai_orin_int8.base.kernels import ROOT, BASE, hf_ops, load_extension
from phyai_orin_int8.base.backend import Backend

STACKS = ("paligemma_lm", "expert_stack")
PROJECTIONS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def fingerprint_tensor(x):
    return hashlib.sha256(
        x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def protected_snapshot(model):
    selected = set()
    for stack in STACKS:
        for layer in getattr(model, stack).layers:
            for short in PROJECTIONS:
                mod = getattr(
                    layer.mlp if short in ("gate_up_proj", "down_proj") else layer,
                    short,
                )
                selected.add(id(mod.weight))
    rows = []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if id(t) not in selected:
            rows.append(
                dict(
                    name=name,
                    shape=list(t.shape),
                    dtype=str(t.dtype),
                    tensor_id=id(t),
                    ptr=t.data_ptr(),
                    version=None if t.is_inference() else t._version,
                    sha256=fingerprint_tensor(t),
                )
            )
    return rows


def install(model, mode):
    assert mode in {"baseline", "gemm", "vision", "fused", "copy", "bf16", "combined"}
    backend = Backend(mode)

    def gemm(q, w, s, ws, y):
        if backend is None:
            hf.int8_rowwise_linear_bf16(q, w, s, ws, y, 0)
        else:
            backend.gemm(q, w, s, ws, y)

    hf = hf_ops()
    ext = load_extension()
    qualification = (
        None
        if ext is None
        else json.loads((BASE / "results/operator_qualification.json").read_text())
    )
    choices = {} if qualification is None else qualification["choices"]
    details = []
    audit = []
    protected = protected_snapshot(model)
    for stack in STACKS:
        for index, layer in enumerate(getattr(model, stack).layers):
            for short in PROJECTIONS:
                mod = getattr(
                    layer.mlp if short in ("gate_up_proj", "down_proj") else layer,
                    short,
                )
                w = mod.weight.detach().contiguous()
                n, k = w.shape
                assert (
                    mod.bias is None
                    and mod.tp_size == 1
                    and getattr(mod, "sp_axis", None) is None
                )
                assert w.dtype == torch.bfloat16 and w.is_cuda
                wq = torch.empty((n, k), device=w.device, dtype=torch.int8)
                ws = torch.empty(n, device=w.device, dtype=torch.float32)
                hf.quantize_int8_rowwise_bf16(w, wq, ws)
                mod._fusion_weight = wq
                mod._fusion_weight_scale = ws
                mod._fusion_cache = {}
                backend.register(f"{stack}.layers.{index}.{short}", mod)
                name = f"{stack}.layers.{index}.{short}"
                seen = set()

                def forward(
                    self,
                    x,
                    hf=hf,
                    ext=ext,
                    choices=choices,
                    mode=mode,
                    k=k,
                    n=n,
                    name=name,
                    seen=seen,
                    gemm=gemm,
                ):
                    assert (
                        x.dtype == torch.bfloat16
                        and x.shape[-1] == k
                        and x.device == self._fusion_weight.device
                    )
                    xx = x.reshape(-1, k).contiguous()
                    m = xx.shape[0]
                    seen.add(m)
                    if m == 0:
                        return x.new_empty((*x.shape[:-1], n)), None
                    if m not in self._fusion_cache:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("buffers must be warmed before capture")
                        self._fusion_cache[m] = (
                            torch.empty((m, k), device=x.device, dtype=torch.int8),
                            torch.empty(m, device=x.device, dtype=torch.float32),
                            torch.empty((m, n), device=x.device, dtype=torch.bfloat16),
                        )
                    q, s, y = self._fusion_cache[m]
                    if True:
                        variant = choices.get(f"quant_M{m}_K{k}", 1)
                        ext.quant(xx, q, s, variant)
                    else:
                        hf.quantize_int8_rowwise_bf16(xx, q, s)
                    gemm(q, self._fusion_weight, s, self._fusion_weight_scale, y)
                    return y.reshape(*x.shape[:-1], n), None

                mod.forward = types.MethodType(forward, mod)
                mod.register_parameter("weight", None)
                details.append(
                    dict(name=name, n=n, k=k, seen=seen, cache=mod._fusion_cache)
                )
            if True:
                mlp = layer.mlp
                assert (
                    mlp.gated and mlp.activation == "gelu_tanh" and not mlp.bias_enabled
                )
                mlp._fusion_empty = torch.empty(0, device="cuda", dtype=torch.bfloat16)
                name = f"{stack}.layers.{index}.mlp"
                k = mlp.down_proj._fusion_weight.shape[1]
                n = mlp.down_proj._fusion_weight.shape[0]

                def mlp_forward(
                    self,
                    x,
                    hf=hf,
                    ext=ext,
                    choices=choices,
                    k=k,
                    n=n,
                    name=name,
                    gemm=gemm,
                ):
                    gate, _ = self.gate_up_proj(x)
                    gate2 = gate.reshape(-1, 2 * k)
                    m = gate2.shape[0]
                    down = self.down_proj
                    if m not in down._fusion_cache:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError(
                                "MLP buffers must be warmed before capture"
                            )
                        down._fusion_cache[m] = (
                            torch.empty((m, k), device=x.device, dtype=torch.int8),
                            torch.empty(m, device=x.device, dtype=torch.float32),
                            torch.empty((m, n), device=x.device, dtype=torch.bfloat16),
                        )
                    q, s, y = down._fusion_cache[m]
                    variant = choices.get(f"geglu_quant_M{m}_K{k}", 1)
                    ext.geglu_quant(gate2, q, s, self._fusion_empty, variant)
                    gemm(q, down._fusion_weight, s, down._fusion_weight_scale, y)
                    return y.reshape(*x.shape[:-1], n)

                mlp.forward = types.MethodType(mlp_forward, mlp)
    assert len(details) == 144
    # Weight/buffer values and objects outside those 144 projections must survive
    # installation exactly. No inference has run between these two snapshots.
    after = []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        # Experimental tensors are closure/attribute owned and absent from state_dict.
        after.append(
            dict(
                name=name,
                shape=list(t.shape),
                dtype=str(t.dtype),
                tensor_id=id(t),
                ptr=t.data_ptr(),
                version=None if t.is_inference() else t._version,
                sha256=fingerprint_tensor(t),
            )
        )
    assert after == protected, "non-INT8 parameter/buffer changed during installation"
    audit = dict(
        protected_tensor_count=len(protected),
        protected_tensors=protected,
        protected_values_unchanged=True,
        replaced_linear_count=len(details),
        fused_mlp_count=36,
        math="original FlashInfer tanh GeGLU with BF16 intermediate rounding; HF INT8 quant codes/scales exactly preserved",
        source="only per-instance Linear/MLP forward overrides; shared files and default services unchanged",
    )
    model._phyai_stage30_backend = backend
    audit.update(
        gemm_backend="stage29_with_stage30_candidates",
        requested_mode=mode,
        configuration_sha256=hashlib.sha256(
            (ROOT / "results/configuration.json").read_bytes()
        ).hexdigest()
        if (ROOT / "results/configuration.json").exists()
        else None,
    )
    if mode == "vision" or (
        mode == "combined" and backend.config.get("vision_enabled", False)
    ):
        from phyai_orin_int8.base.mapping.vision_layout import install as install_vision

        audit["vision_layout"] = install_vision(model)
    if mode in {"copy", "combined"}:
        config = backend.config
        if config.get("copy_enabled", False):
            from phyai_orin_int8.base.copy_adapter import install as install_copy

            audit["copy"] = install_copy(model)
    if mode in {"fused", "combined"}:
        config = backend.config
        if mode == "fused" or config.get("fusion", {}):
            from phyai_orin_int8.base.fusion_adapter import install as install_fusion

            audit["paired_fusion"] = install_fusion(model, backend, config)
    if mode == "bf16" or (mode == "combined" and backend.config.get("bf16", {})):
        from phyai_orin_int8.base.bf16_adapter import install as install_bf16

        audit["bf16"] = install_bf16(model, backend, backend.config)
    gc.collect()
    torch.cuda.empty_cache()
    return details, audit


def serial(details):
    return [
        {
            **{k: v for k, v in d.items() if k not in {"seen", "cache"}},
            "observed_m": sorted(d["seen"]),
            "cached_m": sorted(d["cache"]),
        }
        for d in details
    ]
