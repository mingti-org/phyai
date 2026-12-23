#!/usr/bin/env python3
"""Isolated stage30 vision layout candidate and optional eager stride probe.

Install AFTER stage29 backend installation and BEFORE warmup/graph capture:
    audit = install(model)
    probe = VisionLayoutProbe(model)
    engine.step(request)  # main schedules GPU; eager mode for module hooks
    observed = probe.snapshot(hash_vision_output=True)  # outside timing/capture
    probe.remove()
    restore(model)  # recapture graphs if subsequently benchmarking restored code

This file imports no torch until probe hashing is explicitly requested.
"""

from __future__ import annotations
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import types

EMBEDDING_PATH = "vision.vision_tower.vision_model.embeddings"
VISION_MODEL_PATH = "vision.vision_tower.vision_model"
_STATE = "_stage30_vision_layout_state"


def _embedding(model):
    module = model.get_submodule(EMBEDDING_PATH)
    if (
        type(module).__name__ != "SiglipVisionEmbeddings"
        or type(module).__module__ != "phyai.models.pi05.modeling_pi05"
    ):
        raise TypeError(
            f"Expected actual PhyAI SiglipVisionEmbeddings at {EMBEDDING_PATH}; got {type(module)}"
        )
    return module


def _method_info(method):
    fn = getattr(method, "__func__", method)
    path = inspect.getsourcefile(fn)
    return {
        "module": getattr(fn, "__module__", None),
        "qualname": getattr(fn, "__qualname__", type(fn).__qualname__),
        "source_file": path,
        "source_line": getattr(getattr(fn, "__code__", None), "co_firstlineno", None),
        "source_file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if path and Path(path).is_file()
        else None,
        "is_bound_to_instance": isinstance(method, types.MethodType),
    }


def _tensor_inventory(model):
    # Metadata reads only: no tensor copies, value reads, device work or mutation.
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


def install(model):
    """Wrap exactly one instance's existing forward; return JSON-serializable audit.

    .contiguous() moves BF16 bits without arithmetic and returns the same Tensor
    when already contiguous. Parameters/buffers and original arithmetic are
    untouched. No hooks, graph capture, inference or hashing are run here.
    """
    module = _embedding(model)
    previous = getattr(module, _STATE, None)
    if previous is not None:
        return {**previous["audit"], "already_installed": True}
    before = _tensor_inventory(model)
    original = module.forward
    had_instance_forward = "forward" in vars(module)
    original_instance_forward = vars(module).get("forward")

    def forward(self, *args, **kwargs):
        output = original(*args, **kwargs)
        return output.contiguous()

    installed = types.MethodType(forward, module)
    module.forward = installed
    after = _tensor_inventory(model)
    if before != after:
        if had_instance_forward:
            module.forward = original_instance_forward
        else:
            delattr(module, "forward")
        raise RuntimeError(
            "Unexpected parameter/buffer metadata change during layout installation."
        )
    audit = {
        "candidate": "vision_embeddings_contiguous_once",
        "module_path": EMBEDDING_PATH,
        "module_class": type(module).__module__ + "." + type(module).__qualname__,
        "original_method": _method_info(original),
        "had_instance_forward_override": had_instance_forward,
        "already_installed": False,
        "parameter_buffer_objects_pointers_shapes_strides_versions_unchanged": True,
        "parameter_buffer_count": len(before),
        "parameter_buffer_values_written": False,
        "forward_change": "return original_forward(*args, **kwargs).contiguous()",
        "arithmetic_change": False,
        "class_method_modified": False,
        "expected_copy_count_per_vision_graph": {
            "stage29_observed": 55,
            "candidate_predicted": 1,
            "removed_repeated_copies_predicted": 54,
            "measured_candidate_count": None,
        },
        "expectation_condition": "The observed source residual layout propagation and norm implementation remain the same; runtime probe and fresh graph trace must confirm.",
        "lifetime": "The embedding output has new contiguous storage when needed; retain full tensor until normal consumers finish. Install before graph capture; restore does not rewrite captured graphs.",
    }
    setattr(
        module,
        _STATE,
        {
            "original": original,
            "original_instance_forward": original_instance_forward,
            "had_instance_forward": had_instance_forward,
            "installed": installed,
            "audit": audit,
        },
    )
    return audit


def restore(model):
    """Restore exact previous instance-forward state. Existing CUDA graphs persist."""
    module = _embedding(model)
    state = getattr(module, _STATE, None)
    if state is None:
        return {
            "restored": False,
            "module_path": EMBEDDING_PATH,
            "reason": "not installed",
        }
    if module.forward is not state["installed"]:
        raise RuntimeError(
            "Embedding forward changed after installation; refusing to overwrite another patch."
        )
    if state["had_instance_forward"]:
        module.forward = state["original_instance_forward"]
    else:
        delattr(module, "forward")
    audit = {
        "restored": True,
        "module_path": EMBEDDING_PATH,
        "original_method": state["audit"]["original_method"],
        "graph_recapture_required_for_changed_execution": True,
    }
    delattr(module, _STATE)
    return audit


def _layout(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "is_contiguous": tensor.is_contiguous(),
        "storage_offset_elements": tensor.storage_offset(),
        "data_ptr": tensor.data_ptr(),
    }


class VisionLayoutProbe:
    """Count real embedding/residual/LayerNorm layouts via temporary instance hooks.

    Hooks read metadata only and retain the most recent full vision output for
    hashing AFTER execution. They do not synchronize, copy, hash or change
    outputs. Hashing in snapshot(True) performs a device-to-host copy and must
    run outside timed/profiled regions and graph capture. Python hooks count
    eager/capture executions, not kernels during CUDA-graph replay.
    """

    def __init__(self, model):
        _embedding(model)
        self.hooks, self.counts, self.first_pointers = [], Counter(), {}
        self.last_output, self.vision_output_calls = None, 0

        def observe(name, boundary, value):
            if value is None:
                return
            data = _layout(value)
            key = (
                name,
                boundary,
                tuple(data["shape"]),
                tuple(data["stride"]),
                data["dtype"],
                data["is_contiguous"],
            )
            self.counts[key] += 1
            self.first_pointers.setdefault(key, data["data_ptr"])

        def pre(name, boundary):
            return lambda module, args: observe(name, boundary, args[0])

        def post(name, boundary):
            return lambda module, args, output: observe(name, boundary, output)

        embedding = model.get_submodule(EMBEDDING_PATH)
        self.hooks.append(
            embedding.register_forward_hook(post(EMBEDDING_PATH, "embedding_output"))
        )
        vision_model = model.get_submodule(VISION_MODEL_PATH)
        for index, layer in enumerate(vision_model.encoder.layers):
            name = f"{VISION_MODEL_PATH}.encoder.layers.{index}"
            self.hooks.append(
                layer.register_forward_pre_hook(pre(name, "residual_input"))
            )
            self.hooks.append(
                layer.register_forward_hook(post(name, "residual_output"))
            )
            for short in ("input_norm", "pre_ff_norm"):
                norm = getattr(layer, short)
                self.hooks.append(
                    norm.register_forward_pre_hook(
                        pre(name + "." + short, "layernorm_input")
                    )
                )
        final = VISION_MODEL_PATH + ".post_layernorm"
        self.hooks.append(
            vision_model.post_layernorm.register_forward_pre_hook(
                pre(final, "layernorm_input")
            )
        )

        def vision_out(module, args, output):
            self.vision_output_calls += 1
            observe("vision", "vision_output", output)
            self.last_output = output.detach()

        self.hooks.append(
            model.get_submodule("vision").register_forward_hook(vision_out)
        )

    def snapshot(self, *, hash_vision_output=False):
        rows = [
            {
                "module": key[0],
                "boundary": key[1],
                "shape": list(key[2]),
                "stride": list(key[3]),
                "dtype": key[4],
                "is_contiguous": key[5],
                "calls": count,
                "first_data_ptr": self.first_pointers[key],
            }
            for key, count in sorted(self.counts.items())
        ]
        norm_rows = [row for row in rows if row["boundary"] == "layernorm_input"]
        result = {
            "module_layouts": rows,
            "vision_output_calls": self.vision_output_calls,
            "layernorm_input_calls": sum(row["calls"] for row in norm_rows),
            "layernorm_noncontiguous_input_calls": sum(
                row["calls"] for row in norm_rows if not row["is_contiguous"]
            ),
            "vision_output_hash": None,
            "counts_are": "Observed Python forward-hook invocations; use eager execution for one-step counts. CUDA graph replays bypass hooks.",
        }
        if hash_vision_output:
            if self.last_output is None:
                raise RuntimeError(
                    "No vision forward observed. Run one eager step or attach before capture."
                )
            import torch

            if self.last_output.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Hash only after graph capture and outside timing/profiling."
                )
            raw = (
                self.last_output.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
            result["vision_output_hash"] = {
                "sha256_raw_tensor_bytes": hashlib.sha256(raw).hexdigest(),
                "layout": _layout(self.last_output),
                "full_output": True,
            }
        return result

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def install_stride_probe(model):
    return VisionLayoutProbe(model)
