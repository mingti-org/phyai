from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

import torch.nn as nn
import transformers

from enactive.core.common.dtype import coerce_torch_dtype as coerce_torch_dtype

@contextmanager
def temporary_prompt_path(prompt_path: str | None):
    previous = os.environ.get("PROMPT_PATH")
    if prompt_path:
        os.environ["PROMPT_PATH"] = prompt_path
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PROMPT_PATH", None)
        else:
            os.environ["PROMPT_PATH"] = previous


def strip_lora_wrappers_inplace(module: nn.Module) -> int:
    """Replace PEFT LoRA wrapper modules in a copied generator with base layers."""

    stripped = 0
    for name, child in list(module.named_children()):
        base_layer = getattr(child, "base_layer", None)
        has_lora = hasattr(child, "lora_A") or hasattr(child, "lora_B")
        if isinstance(base_layer, nn.Module) and has_lora:
            setattr(module, name, base_layer)
            stripped += 1
            continue
        stripped += strip_lora_wrappers_inplace(child)
    return stripped


def nested_getattr(obj, path: str, default=None):
    current = obj
    for part in path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return default
    return current


def unwrap_vlm_model(vlm_model):
    base_model = vlm_model
    if hasattr(base_model, "get_base_model"):
        try:
            base_model = base_model.get_base_model()
        except Exception:
            pass
    return base_model


def resolve_hf_class(class_name_or_obj, default=None):
    """Resolve a class object, a transformers top-level name, or an import path."""

    if isinstance(class_name_or_obj, type):
        return class_name_or_obj
    if class_name_or_obj is None:
        return default
    if isinstance(class_name_or_obj, str):
        if hasattr(transformers, class_name_or_obj):
            return getattr(transformers, class_name_or_obj)
        if "." in class_name_or_obj:
            module_path, class_name = class_name_or_obj.rsplit(".", 1)
            try:
                module = importlib.import_module(module_path)
                return getattr(module, class_name)
            except (AttributeError, ImportError, ValueError):
                return default
    return default
