#!/usr/bin/env python3
"""Instance-only stage30 removal of packed Q/K input copies before cached RoPE.

    audit = install(model)   # before warmup / CUDA-graph capture
    audit = restore(model)   # recapture graphs after changing execution

The public apply_rope_pos_ids API computes trig on the fly. This adapter keeps
PhyAI's existing FP32-cache API/kernel and its nonmutating output allocation.
No torch/FlashInfer import or CUDA work occurs when importing this file.
"""

from __future__ import annotations
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import types

_STATE = "_stage30_rope_views_state"
_EXPECTED_ROPE_MODULE = "phyai.layers.rotary_embedding"
_KNOWN_FLASHINFER_VERSION = "0.6.12"
_EXPECTED_PHYAI_ROPE_SHA256 = (
    "a3772782da49642f583e0bcbc6446729a98df64df1501c679852c63dc5f7890b"
)
_NATIVE_HASHES = {
    "rope.py": "1d9d061b359d4fe9eba986581bd1198c3cf424101935b47548a35597e90f262b",
    "data/csrc/rope.cu": "20d0f4c537d6524ff39d9a65cca4868b17ff99d6cb64ee6f04c51b2c13f249ad",
    "data/include/flashinfer/pos_enc.cuh": "6a94df7647512f9474198ee99a04bf84b7dad9c65be1d10d8d20c9c9f9cf2abf",
}


def _source_info(fn):
    fn = getattr(fn, "__func__", fn)
    unwrapped = inspect.unwrap(fn)
    path = inspect.getsourcefile(unwrapped)
    return {
        "module": getattr(unwrapped, "__module__", None),
        "qualname": getattr(unwrapped, "__qualname__", type(unwrapped).__qualname__),
        "source_file": path,
        "source_line": getattr(
            getattr(unwrapped, "__code__", None), "co_firstlineno", None
        ),
        "source_file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if path and Path(path).is_file()
        else None,
    }


def _inventory(model):
    return [
        (
            kind,
            name,
            id(t),
            t.data_ptr(),
            tuple(t.shape),
            tuple(t.stride()),
            str(t.dtype),
            None if t.is_inference() else t._version,
        )
        for kind, tensors in [
            ("parameter", model.named_parameters()),
            ("buffer", model.named_buffers()),
        ]
        for name, t in tensors
    ]


def _module(model):
    rope = model.rope
    if (
        type(rope).__name__ != "RotaryEmbedding"
        or type(rope).__module__ != _EXPECTED_ROPE_MODULE
    ):
        raise TypeError(
            f"Expected actual PhyAI RotaryEmbedding at model.rope; got {type(rope)}"
        )
    return rope


def compatibility():
    """CPU source/API inspection only; no JIT/native module load or GPU call.

    Version is bounded to the installed package inspected for this experiment.
    Fail on a new version until its allocation/stride/math path is reviewed.
    """
    import flashinfer.rope as fi_rope

    version = importlib.metadata.version("flashinfer-python")
    if version != _KNOWN_FLASHINFER_VERSION:
        raise RuntimeError(
            f"rope_views inspected FlashInfer {_KNOWN_FLASHINFER_VERSION}; found {version}. Review source before enabling on another version."
        )
    root = Path(fi_rope.__file__).resolve().parent
    native_files = {}
    for relative, expected_hash in _NATIVE_HASHES.items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError("Inspected FlashInfer source is missing: " + str(path))
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                "FlashInfer source changed since CPU review: " + str(path)
            )
        native_files[relative] = {"path": str(path), "sha256": actual_hash}
    api = fi_rope.apply_rope_with_cos_sin_cache
    expected = ("positions", "query", "key", "head_size", "cos_sin_cache", "is_neox")
    if tuple(inspect.signature(api).parameters) != expected:
        raise RuntimeError(
            "Unexpected cached RoPE API signature; refusing to change path."
        )
    source = inspect.getsource(inspect.unwrap(api))
    for required in (
        "torch.empty_like(query)",
        "torch.empty_like(key)",
        "_apply_rope_pos_ids_cos_sin_cache(",
        "q=query.view(",
        "k=key.view(",
    ):
        if required not in source:
            raise RuntimeError(
                "Cached RoPE allocation/view contract changed: " + required
            )
    core = fi_rope._apply_rope_pos_ids_cos_sin_cache
    required_core = (
        "q",
        "k",
        "q_rope",
        "k_rope",
        "cos_sin_cache",
        "pos_ids",
        "interleave",
    )
    if tuple(inspect.signature(core).parameters) != required_core:
        raise RuntimeError("Unexpected cached RoPE core signature.")
    return {
        "flashinfer_python": version,
        "inspected_native_sources": native_files,
        "public_api": _source_info(api),
        "cached_core": _source_info(core),
        "public_api_signature": str(inspect.signature(api)),
        "cached_core_signature": str(inspect.signature(core)),
        "source_allocation_and_view_contract_checked": True,
        "native_stride_source_review": "FlashInfer 0.6.12 data/csrc/rope.cu:116-156: last-dim contiguous inputs; independent q/k input/output row/head strides.",
        "math_path": "existing apply_rope_with_cos_sin_cache -> apply_rope_pos_ids_cos_sin_cache",
        "apply_rope_pos_ids_used": False,
        "reason": "apply_rope_pos_ids recomputes trig; retain current cache values and rounding.",
    }


def _eligible(rope, positions, q, k):
    # Guard metadata only. All other inputs retain the original backend method.
    # These bounds guarantee view flattening and compact empty_like allocations.
    return (
        q.dim() == 3
        and k.dim() == 3
        and q.shape[0] > 0
        and q.shape[0] == k.shape[0]
        and q.shape[1:] == (8, 256)
        and k.shape[1:] == (1, 256)
        and str(q.dtype) == "torch.bfloat16"
        and k.dtype == q.dtype
        and q.device == k.device == rope.cos_sin_cache.device
        and q.stride(-1) == k.stride(-1) == 1
        and q.stride(-2) == k.stride(-2) == 256
        and q.stride(0) >= 2048
        and k.stride(0) >= 256
        and positions.dim() == 1
        and positions.shape[0] == q.shape[0]
        and not q.requires_grad
        and not k.requires_grad
    )


def install(model):
    """Patch only model.rope._forward_flashinfer; return serializable audit.

    Keep original forward shape checks/backend dispatch and positional int32
    conversion. The fast path views Q/K without copying and calls the same
    public cached, out-of-place API. Nonmatching shapes/layouts fall back to
    the exact saved original method. Nothing is modified in place.
    """
    rope = _module(model)
    previous = getattr(rope, _STATE, None)
    if previous is not None:
        if rope._forward_flashinfer is not previous["installed"]:
            raise RuntimeError("RoPE method changed after rope_views installation.")
        return {**previous["audit"], "already_installed": True}
    if rope.backend != "flashinfer":
        raise ValueError("rope_views requires the existing flashinfer backend.")
    if rope.head_dim != 256 or rope.rotary_dim != 256 or rope.interleave is not False:
        raise ValueError(
            "This bounded adapter is for current full head_dim256 NeoX RoPE."
        )
    if (
        rope.rope_theta != 10000.0
        or rope.rope_type != "default"
        or rope.partial_rotary_factor != 1.0
    ):
        raise ValueError(
            "Unexpected current PhyAI theta/type/partial rotary configuration."
        )
    if (
        str(rope.cos_sin_cache.dtype) != "torch.float32"
        or not rope.cos_sin_cache.is_contiguous()
    ):
        raise ValueError("Expected the original contiguous FP32 cos/sin cache.")
    original = rope._forward_flashinfer
    if getattr(original, "__func__", None) is not type(rope)._forward_flashinfer:
        raise RuntimeError(
            "RoPE already has a different instance backend method; review that patch before composing."
        )
    original_info = _source_info(original)
    if original_info["source_file_sha256"] != _EXPECTED_PHYAI_ROPE_SHA256:
        raise RuntimeError(
            "PhyAI RotaryEmbedding source changed since CPU review; inspect it before enabling this bounded adapter."
        )
    compat = compatibility()
    import flashinfer.rope as fi_rope
    import torch

    api = fi_rope.apply_rope_with_cos_sin_cache
    before = _inventory(model)
    had_override = "_forward_flashinfer" in vars(rope)
    original_override = vars(rope).get("_forward_flashinfer")

    def forward_flashinfer(self, positions, q, k):
        if not _eligible(self, positions, q, k):
            return original(positions, q, k)
        nnz = q.shape[0]
        flat_q = q.view(nnz, 8 * self.head_dim)
        flat_k = k.view(nnz, self.head_dim)
        # Exactly the original positional conversion: no .item(), .cpu(),
        # trigonometric recomputation, parameter writes, or mutable workspace.
        flat_pos = positions.contiguous().to(torch.int32)
        q_out, k_out = api(
            positions=flat_pos,
            query=flat_q,
            key=flat_k,
            head_size=self.head_dim,
            cos_sin_cache=self.cos_sin_cache,
            is_neox=not self.interleave,
        )
        if not q_out.is_contiguous() or not k_out.is_contiguous():
            raise RuntimeError(
                "FlashInfer output layout changed; expected fresh compact outputs."
            )
        return q_out.view(q.shape), k_out.view(k.shape)

    installed = types.MethodType(forward_flashinfer, rope)
    rope._forward_flashinfer = installed
    after = _inventory(model)
    if before != after:
        if had_override:
            rope._forward_flashinfer = original_override
        else:
            delattr(rope, "_forward_flashinfer")
        raise RuntimeError("Unexpected parameter/buffer metadata change.")
    audit = {
        "candidate": "rope_packed_qk_views_cached_out_of_place",
        "module_path": "rope",
        "method_path": "rope._forward_flashinfer",
        "original_method": original_info,
        "had_instance_override": had_override,
        "already_installed": False,
        "class_method_modified": False,
        "global_flashinfer_functions_modified": False,
        "compatibility": compat,
        "flags": {
            "head_dim": rope.head_dim,
            "rotary_dim": rope.rotary_dim,
            "theta": rope.rope_theta,
            "rope_type": rope.rope_type,
            "partial_rotary_factor": rope.partial_rotary_factor,
            "interleave": rope.interleave,
            "is_neox": not rope.interleave,
            "attention_scaling": rope.attention_scaling,
            "max_position_embeddings": rope.max_position_embeddings,
            "cache_dtype": str(rope.cos_sin_cache.dtype),
        },
        "cache_data_ptr": rope.cos_sin_cache.data_ptr(),
        "parameter_buffer_count": len(before),
        "parameter_buffer_identity_pointer_shape_stride_version_unchanged": before
        == after,
        "parameter_buffer_values_written": False,
        "q_k_v_input_mutation": False,
        "output_contract": "Separate fresh contiguous Q and K storage; no alias of packed QKV or each other. Same output shapes and BF16 math/cache as original.",
        "fast_path": "BF16 ragged Mx8x256 Q / Mx1x256 K, unit inner stride, dense head stride, nonoverlapping rows; original method otherwise.",
        "prediction": {
            "stage29_qk_input_copies_per_replay": 396,
            "candidate_qk_input_copies_per_replay": 0,
            "historical_exposure_ms_per_replay": 1.7963723333333333,
            "measured_candidate_saving_ms": None,
        },
        "graph_lifetime": "No cached outputs/workspace added. Install/restore before recapture; already captured graphs retain their prior execution.",
    }
    setattr(
        rope,
        _STATE,
        {
            "original": original,
            "had_override": had_override,
            "original_override": original_override,
            "installed": installed,
            "audit": audit,
        },
    )
    return audit


def restore(model):
    """Restore exact previous instance backend method; no GPU/capture operation."""
    rope = _module(model)
    state = getattr(rope, _STATE, None)
    if state is None:
        return {"restored": False, "module_path": "rope", "reason": "not installed"}
    if rope._forward_flashinfer is not state["installed"]:
        raise RuntimeError(
            "RoPE method changed after installation; refusing to overwrite another patch."
        )
    if state["had_override"]:
        rope._forward_flashinfer = state["original_override"]
    else:
        delattr(rope, "_forward_flashinfer")
    audit = {
        "restored": True,
        "module_path": "rope",
        "method_path": "rope._forward_flashinfer",
        "original_method": state["audit"]["original_method"],
        "graph_recapture_required_for_changed_execution": True,
    }
    delattr(rope, _STATE)
    return audit
