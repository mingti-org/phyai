"""Stage-33 prefix shape dispatch over the frozen stage-30 paired kernels.

Install after stage30 adapter.install(model, 'combined'). Only Python eager and
capture invocations are counted; CUDA graph replay does not enter this wrapper.
No kernels, weights, quantization rules, or other stacks are replaced here.
"""

from __future__ import annotations

import functools
import hashlib
import json
import types

import torch
from phyai_orin_int8.base.base import producer
from phyai_orin_int8.base.fusion.paired import load_paired

_STATE = "_p33_shape_fusion"


def _tensor_metadata(tensor):
    return dict(
        shape=list(tensor.shape),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        ptr=tensor.data_ptr(),
    )


def _buffers(row, m):
    mlp = row["mlp"]
    gate = mlp.gate_up_proj._fusion_cache.get(m)
    down = mlp.down_proj._fusion_cache.get(m)
    act = mlp._p30_act_cache.get(m)
    return dict(
        ready=gate is not None and down is not None and act is not None,
        gate=None if gate is None else [_tensor_metadata(t) for t in gate],
        down=None if down is None else [_tensor_metadata(t) for t in down],
        activation=None if act is None else _tensor_metadata(act),
    )


def _preflight(layer, index, targets, choices):
    mlp = layer.mlp
    gate, down = mlp.gate_up_proj, mlp.down_proj
    name = f"paligemma_lm.layers.{index}.mlp"
    required = ("_p30_packed", "_p30_act_cache")
    if any(not hasattr(mlp, attr) for attr in required):
        raise RuntimeError(f"{name}: install frozen stage30 combined adapter first")
    n, k = gate._fusion_weight.shape
    h = n // 2
    dn, dk = down._fusion_weight.shape
    if (n, k, h, dn, dk) != (32768, 2048, 16384, 2048, 16384):
        raise ValueError(f"{name}: unexpected prefix gate/down shapes")
    if not mlp.gated or mlp.activation != "gelu_tanh" or mlp.bias_enabled:
        raise ValueError(f"{name}: expected bias-free tanh GeGLU")
    packed = mlp._p30_packed
    if not isinstance(packed, tuple) or len(packed) != 2:
        raise ValueError(f"{name}: invalid existing stage30 packed weights")
    device = gate._fusion_weight.device
    tensors = (
        (packed[0], (n, k), torch.int8),
        (packed[1], (n,), torch.float32),
        (gate._fusion_weight, (n, k), torch.int8),
        (gate._fusion_weight_scale, (n,), torch.float32),
        (down._fusion_weight, (dn, h), torch.int8),
        (down._fusion_weight_scale, (dn,), torch.float32),
    )
    for tensor, shape, dtype in tensors:
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device != device
            or not tensor.is_cuda
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name}: incompatible existing stage30 weight/scale")
    caches = (mlp._p30_act_cache, gate._fusion_cache, down._fusion_cache)
    if not all(isinstance(cache, dict) for cache in caches):
        raise ValueError(f"{name}: expected existing stage30 cache dictionaries")
    input_variants = {m: choices.get(f"quant_M{m}_K{k}", 1) for m in targets}
    if any(type(v) is not int or v not in range(4) for v in input_variants.values()):
        raise ValueError(f"{name}: invalid input quant variant in frozen choices")
    return dict(
        name=name,
        mlp=mlp,
        original=mlp.forward,
        packed=packed,
        caches=caches,
        weights=tuple(t[0] for t in tensors[2:]),
        n=n,
        k=k,
        h=h,
        dn=dn,
        input_variants=input_variants,
        calls={},
    )


def _make_forward(row, state, backend, ext, op):
    original = row["original"]
    k, h, n, dn = (row[key] for key in ("k", "h", "n", "dn"))
    targets = state["targets"]
    variant, qvariant = state["paired_variant"], state["quant_variant"]

    @functools.wraps(original.__func__)
    def forward(self, x):
        shape = tuple(x.shape)
        m = x.numel() // x.shape[-1] if x.ndim and x.shape[-1] else 0
        capturing = torch.cuda.is_current_stream_capturing()
        phase = "capture" if capturing else "eager"
        if m not in targets:
            result = original(x)
            key = (m, shape, phase, "original")
            row["calls"][key] = row["calls"].get(key, 0) + 1
            return result
        gate, down = self.gate_up_proj, self.down_proj
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] != k
            or x.device != gate._fusion_weight.device
        ):
            raise ValueError(
                f"{row['name']}: expected BF16 input [..., {k}] on the weight device"
            )
        missing = (
            m not in self._p30_act_cache
            or m not in gate._fusion_cache
            or m not in down._fusion_cache
        )
        if capturing and (missing or not x.is_contiguous()):
            raise RuntimeError(
                f"{row['name']}: warm M{m} eagerly and use contiguous input before capture"
            )
        # Contiguous captured input makes both operations storage-only views/no-ops.
        xx = x.reshape(-1, k).contiguous()
        if m not in self._p30_act_cache:
            self._p30_act_cache[m] = torch.empty(
                (m, h), device=x.device, dtype=torch.bfloat16
            )
        if m not in gate._fusion_cache:
            # Retain the full stage30 Linear cache contract, including its BF16 y.
            gate._fusion_cache[m] = (
                torch.empty((m, k), device=x.device, dtype=torch.int8),
                torch.empty(m, device=x.device, dtype=torch.float32),
                torch.empty((m, n), device=x.device, dtype=torch.bfloat16),
            )
        if m not in down._fusion_cache:
            down._fusion_cache[m] = (
                torch.empty((m, h), device=x.device, dtype=torch.int8),
                torch.empty(m, device=x.device, dtype=torch.float32),
                torch.empty((m, dn), device=x.device, dtype=torch.bfloat16),
            )
        qa, sa, _ = gate._fusion_cache[m]
        qd, sd, y = down._fusion_cache[m]
        act = self._p30_act_cache[m]
        ext.quant(xx, qa, sa, row["input_variants"][m])
        op.gate_up(qa, self._p30_packed[0], sa, self._p30_packed[1], act, variant)
        ext.quant(act, qd, sd, qvariant)
        backend.gemm(qd, down._fusion_weight, sd, down._fusion_weight_scale, y)
        backend.fusion_calls[row["name"]] = dict(
            m=m, n=n, k=k, paired_variant=variant, quant_variant=qvariant
        )
        result = y.reshape(*x.shape[:-1], dn)
        key = (m, shape, phase, "paired")
        row["calls"][key] = row["calls"].get(key, 0) + 1
        return result

    return types.MethodType(forward, row["mlp"])


def install(model, backend, target_ms=(528, 560), label="f0q2"):
    """Wrap 18 prefix MLPs and return a JSON-serializable metadata snapshot.

    Buffer allocation is lazy outside capture. Warm each actual target shape
    through the full prefix before capture, including backend GEMM workspaces.
    The input quant variant comes from the stage30 producer table (default 1).
    ``label`` selects paired f0..2 and activation quant q0..3; default f0q2.
    """
    targets = tuple(target_ms)
    if (
        not targets
        or any(type(m) is not int or m <= 0 for m in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("target_ms must contain distinct positive integer row counts")
    targets = tuple(sorted(targets))
    if (
        not isinstance(label, str)
        or len(label) != 4
        or label[0] != "f"
        or label[1] not in "012"
        or label[2] != "q"
        or label[3] not in "0123"
    ):
        raise ValueError("label must be f[0-2]q[0-3], for example f0q2 or f1q2")
    previous = getattr(model, _STATE, None)
    if previous is not None and previous["active"]:
        raise RuntimeError(
            "shape fusion is already active; restore(model) before reinstall"
        )
    if (
        getattr(model, "_phyai_stage30_backend", None) is not backend
        or getattr(backend, "mode", None) != "combined"
    ):
        raise RuntimeError("call stage30 adapter.install(model, 'combined') first")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("install shape fusion outside CUDA graph capture")
    layers = list(model.paligemma_lm.layers)
    if len(layers) != 18:
        raise ValueError("expected exactly 18 prefix MLPs")
    choices_path = producer.ROOT / "results/operator_qualification.json"
    choices_bytes = choices_path.read_bytes()
    choices = json.loads(choices_bytes)["choices"]
    rows = [_preflight(layer, i, targets, choices) for i, layer in enumerate(layers)]
    # Resolve existing operators once, before any forward is replaced or captured.
    ext, op = producer.load_extension(), load_paired()
    state = dict(
        active=True,
        targets=targets,
        label=label,
        paired_variant=int(label[1]),
        quant_variant=int(label[3]),
        rows=rows,
        metadata=dict(
            stage=33,
            scope="paligemma_lm.layers[0:18].mlp.forward",
            source="frozen stage30 producer.quant + paired.gate_up + backend.gemm",
            stage30_prefix_label=backend.config.get("fusion", {}).get("prefix", "base"),
            input_quant_choices_path=str(choices_path),
            input_quant_choices_sha256=hashlib.sha256(choices_bytes).hexdigest(),
            input_quant_default=1,
            new_weight_bytes=0,
            math="INT32 GEMM; RN FP32 scales; separately RN BF16 gate/up; "
            "FP32 tanh GeGLU product; RN BF16 activation; unchanged rowwise INT8 quant",
            fallback="the exact pre-install bound forward for every unmatched M",
            counters="successful Python eager/capture invocations; graph replay is not counted",
            qualification="PENDING_MAIN_AGENT_GPU",
            speedup_measured=False,
            correctness_qualified=False,
        ),
    )
    for row in rows:
        row["wrapped"] = _make_forward(row, state, backend, ext, op)
    changed = []
    try:
        for row in rows:
            row["mlp"].forward = row["wrapped"]
            changed.append(row)
        setattr(model, _STATE, state)
    except Exception:
        for row in reversed(changed):
            row["mlp"].forward = row["original"]
        raise
    return audit(model)


def audit(model):
    """Return current shapes, object reuse and eager/capture counts without GPU work.

    This is a fresh, JSON-serializable snapshot. It neither resets counters nor
    infers graph replay counts, speedups, numerical equality, or qualification.
    """
    state = getattr(model, _STATE, None)
    if state is None:
        return dict(installed=False, active=False)
    records = []
    totals = {route: dict(eager=0, capture=0) for route in ("paired", "original")}
    coverage = {
        str(m): dict(ready_layers=0, eager_layers=0, capture_layers=0)
        for m in state["targets"]
    }
    for row in state["rows"]:
        mlp = row["mlp"]
        gate, down = mlp.gate_up_proj, mlp.down_proj
        calls = [
            dict(m=m, shape=list(shape), phase=phase, route=route, count=count)
            for (m, shape, phase, route), count in sorted(row["calls"].items())
        ]
        for call in calls:
            totals[call["route"]][call["phase"]] += call["count"]
        buffers = {str(m): _buffers(row, m) for m in state["targets"]}
        for m in state["targets"]:
            coverage[str(m)]["ready_layers"] += int(buffers[str(m)]["ready"])
            for phase in ("eager", "capture"):
                coverage[str(m)][phase + "_layers"] += int(
                    any(
                        call["m"] == m
                        and call["phase"] == phase
                        and call["route"] == "paired"
                        for call in calls
                    )
                )
        current_caches = (mlp._p30_act_cache, gate._fusion_cache, down._fusion_cache)
        current_weights = (
            gate._fusion_weight,
            gate._fusion_weight_scale,
            down._fusion_weight,
            down._fusion_weight_scale,
        )
        records.append(
            dict(
                module=row["name"],
                gate_weight_shape=[row["n"], row["k"]],
                down_weight_shape=[row["dn"], row["h"]],
                input_quant_variants={
                    str(m): v for m, v in row["input_variants"].items()
                },
                packed_weight=_tensor_metadata(row["packed"][0]),
                packed_scales=_tensor_metadata(row["packed"][1]),
                packed_objects_reused=(mlp._p30_packed is row["packed"]),
                projection_weights_reused=all(
                    a is b for a, b in zip(current_weights, row["weights"])
                ),
                cache_objects_reused=all(
                    a is b for a, b in zip(current_caches, row["caches"])
                ),
                forward_matches_expected=(
                    mlp.forward is row["wrapped" if state["active"] else "original"]
                ),
                buffers=buffers,
                calls=calls,
            )
        )
    return dict(
        state["metadata"],
        installed=True,
        active=state["active"],
        target_ms=list(state["targets"]),
        label=state["label"],
        paired_variant=state["paired_variant"],
        quant_variant=state["quant_variant"],
        layer_count=len(records),
        target_coverage=coverage,
        python_call_totals=totals,
        records=records,
    )


def restore(model):
    """Restore the saved prefix forwards; retain warmed buffers and audit history.

    Restore/remove any subsequently installed MLP wrappers first. Existing CUDA
    graphs retain captured kernels: stop using or recapture those graphs after
    restore/reinstall to change their dispatch. Replay cannot be undone in Python.
    """
    state = getattr(model, _STATE, None)
    if state is None or not state["active"]:
        return audit(model)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("restore shape fusion outside CUDA graph capture")
    for row in state["rows"]:
        if row["mlp"].forward is not row["wrapped"]:
            raise RuntimeError(
                f"{row['name']}: remove the newer MLP wrapper before restore"
            )
    for row in state["rows"]:
        row["mlp"].forward = row["original"]
    state["active"] = False
    return audit(model)
