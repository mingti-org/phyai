"""Explicit, hash-bound correction of one pinned native SigLIP FSDP call site.

The clean upstream checkout is never modified. This is a corrected reference
variant, not an untouched upstream model. No Enactive runtime imports occur.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys


MODULE = "rlinf.models.embodiment.openpi_rlinf.modules.siglip"
RELATIVE_SOURCE = "rlinf/models/embodiment/openpi_rlinf/modules/siglip.py"
BASE_SHA256 = "a5c54299435969bf200b80618a6e6a4b85b4f93792ea9c2869073782903d53b3"
SCHEMA = "native-stem-module-forward.v1"
VARIANT = "RLinf with explicit FP32 stem FSDP call correction"
OLD = """        x = F.conv2d(
            x.float(),
            self.stem.weight.float(),
            None if self.stem.bias is None else self.stem.bias.float(),
            stride=self.stem.stride,
            padding=self.stem.padding,
        )
"""
NEW = "        x = self.stem(x.float())\n"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_config(cfg):
    """Reject precision or wrapping modes not covered by this narrow correction."""
    actor = cfg["actor"]
    fsdp = actor["fsdp_config"]
    if (
        actor["model"]["model_type"] != "openpi_rlinf"
        or actor["model"].get("precision") is not None
        or fsdp.get("strategy") != "fsdp"
        or fsdp.get("sharding_strategy") != "no_shard"
        or fsdp.get("use_orig_params") is not False
        or fsdp.get("amp_autocast", {}).get("enabled") is not False
        or any(
            fsdp.get("mixed_precision", {}).get(key) is not None
            for key in ("param_dtype", "reduce_dtype", "buffer_dtype")
        )
    ):
        raise ValueError(
            "Stem call correction requires verified native NO_SHARD FP32-stem precision, without AMP or FSDP casts"
        )


def prepare_overlay(root, isolation, cfg):
    validate_config(cfg)
    base = Path(root) / RELATIVE_SOURCE
    if sha256(base) != BASE_SHA256:
        raise ValueError("Unsupported native SigLIP source digest")
    original = base.read_text()
    if original.count(OLD) != 1:
        raise ValueError("Expected exactly one pinned functional stem call")
    corrected = original.replace(OLD, NEW, 1)
    folder = Path(isolation) / "stem-overlay"
    folder.mkdir(exist_ok=False)
    module = folder / "siglip.py"
    module.write_text(corrected)
    patch = folder / "siglip.patch"
    patch.write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                corrected.splitlines(keepends=True),
                fromfile=RELATIVE_SOURCE,
                tofile="corrected/" + RELATIVE_SOURCE,
            )
        )
    )
    contract = {
        "schema": SCHEMA,
        "variant": VARIANT,
        "runtime_source_unmodified": False,
        "module": MODULE,
        "base_source": str(base.resolve()),
        "base_sha256": BASE_SHA256,
        "overlay_source": str(module.resolve()),
        "overlay_sha256": sha256(module),
        "patch": str(patch.resolve()),
        "patch_sha256": sha256(patch),
        "precision_scope": "FP32 stem/input; no autocast or FSDP parameter/reduction/buffer casts",
        "wrap_policy_changed": False,
        "clip_layout_changed": False,
    }
    (folder / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    return contract


def verify_contract(contract):
    if (
        contract["schema"] != SCHEMA
        or contract["module"] != MODULE
        or contract["runtime_source_unmodified"] is not False
        or contract["base_sha256"] != BASE_SHA256
    ):
        raise ValueError("Unsupported stem source overlay contract")
    base, overlay = Path(contract["base_source"]), Path(contract["overlay_source"])
    if sha256(base) != BASE_SHA256 or sha256(overlay) != contract["overlay_sha256"]:
        raise ValueError("Stem source identity changed")
    if sha256(contract["patch"]) != contract["patch_sha256"]:
        raise ValueError("Stem source patch identity changed")
    original = base.read_text()
    if original.count(OLD) != 1 or overlay.read_text() != original.replace(OLD, NEW, 1):
        raise ValueError("Only the exact functional-to-module stem call correction is permitted")


class _SingleModuleOverlay(importlib.abc.MetaPathFinder):
    def __init__(self, contract):
        self.contract = dict(contract)

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        verify_contract(self.contract)
        return importlib.util.spec_from_file_location(fullname, self.contract["overlay_source"])


def install_overlay(contract, cfg):
    validate_config(cfg)
    verify_contract(contract)
    loaded = sys.modules.get(MODULE)
    if loaded is not None:
        if Path(loaded.__file__).resolve() != Path(contract["overlay_source"]).resolve():
            raise RuntimeError("Native SigLIP was already imported without this explicit overlay")
        return
    existing = [item for item in sys.meta_path if isinstance(item, _SingleModuleOverlay)]
    if existing:
        if any(item.contract != dict(contract) for item in existing):
            raise RuntimeError("A different native stem overlay is already installed")
        return
    sys.meta_path.insert(0, _SingleModuleOverlay(contract))


def verify_model(model, contract, cfg, *, wrapped=False):
    """Check the actual model and module, not just a configuration declaration."""
    import torch

    validate_config(cfg)
    verify_contract(contract)
    module = sys.modules.get(MODULE)
    if module is None or Path(module.__file__).resolve() != Path(contract["overlay_source"]).resolve():
        raise RuntimeError("Worker did not load the declared corrected SigLIP source")
    if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("Stem correction has not been admitted under autocast")
    image = model.img
    if wrapped:
        from torch.distributed.fsdp import FullyShardedDataParallel

        if isinstance(image, FullyShardedDataParallel):
            image = image.module
    if (
        type(image) is not module.SigLIPViT
        or type(image).__module__ != MODULE
        or Path(type(image).forward.__code__.co_filename).resolve() != Path(module.__file__).resolve()
    ):
        raise RuntimeError("Actual image owner/forward does not come from the declared overlay")
    stem = image.stem
    if wrapped:
        from torch.distributed.fsdp import FullyShardedDataParallel

        if not isinstance(stem, FullyShardedDataParallel):
            raise ValueError("Expected the unchanged independent native FSDP stem owner")
        if any(
            getattr(stem.mixed_precision, key) is not None for key in ("param_dtype", "reduce_dtype", "buffer_dtype")
        ):
            raise ValueError("Actual stem FSDP precision differs from the admitted contract")
        stem = stem.module
    if (
        type(stem) is not torch.nn.Conv2d
        or stem.weight.dtype != torch.float32
        or stem.bias is None
        or stem.bias.dtype != torch.float32
        or tuple(stem.weight.shape) != (1152, 3, 14, 14)
        or tuple(stem.bias.shape) != (1152,)
        or stem.stride != (14, 14)
        or stem.padding != (0, 0)
        or stem.dilation != (1, 1)
        or stem.groups != 1
        or stem.padding_mode != "zeros"
    ):
        raise ValueError("Actual stem is outside the verified FP32 Conv2d geometry/precision")
    return {
        "passed": True,
        "variant": VARIANT,
        "runtime_source_unmodified": False,
        "actual_module_path": str(Path(module.__file__).resolve()),
        "actual_module_sha256": sha256(module.__file__),
        "base_sha256": BASE_SHA256,
        "actual_image_class": type(image).__qualname__,
        "actual_forward_source": type(image).forward.__code__.co_filename,
        "stem_weight_dtype": str(stem.weight.dtype),
        "stem_bias_dtype": str(stem.bias.dtype),
        "stem_parameter_numel": stem.weight.numel() + stem.bias.numel(),
        "independent_fsdp_stem_verified": wrapped,
        "autocast": False,
        "enactive_imports": [name for name in sys.modules if name == "enactive" or name.startswith("enactive.")],
    }


def resume_identity(contract):
    """Exclude per-run paths while binding every permitted runtime source change."""
    verify_contract(contract)
    return {key: contract[key] for key in ("schema", "module", "base_sha256", "overlay_sha256", "patch_sha256")}


def observe_execution(model, contract, cfg, path):
    """Fail closed at the actual Conv2d call after FSDP's own precision handling."""
    import torch

    report = verify_model(model, contract, cfg, wrapped=True)
    report["execution_verified"] = False
    path = Path(path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    stem = model.img.stem.module

    def verify_call(owner, inputs):
        if (
            torch.is_autocast_enabled()
            or torch.is_autocast_enabled("cpu")
            or len(inputs) != 1
            or inputs[0].dtype != torch.float32
            or owner.weight.dtype != torch.float32
            or owner.bias.dtype != torch.float32
        ):
            raise RuntimeError("Actual stem execution left the admitted FP32/no-autocast contract")
        if not report["execution_verified"]:
            report.update(execution_verified=True, actual_input_dtype=str(inputs[0].dtype))
            path.write_text(json.dumps(report, indent=2) + "\n")

    return stem.register_forward_pre_hook(verify_call)
