"""Explicit flat-gradient layouts for cross-implementation numerical controls.

This CI adapter does not change wrapping, parameter dtype, communication, or
optimizer ownership. The ordinary training path does not install it. Layouts
must be captured from the reference execution, including its parameter order.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch


def canonical_name(name: str) -> str:
    parts = [part for part in name.split(".") if part not in {"_fsdp_wrapped_module", "_flat_param"}]
    if parts and parts[0] == "model":
        parts.pop(0)
    return ".".join(parts)


@dataclass(frozen=True)
class ParameterView:
    parameter: torch.nn.Parameter
    start: int
    end: int
    shape: tuple[int, ...]

    def gradient(self):
        value = self.parameter.grad
        return None if value is None else value.reshape(-1)[self.start : self.end].view(self.shape)


def parameter_views(model):
    """Resolve actual unsharded FSDP storage without materializing parameters."""
    views = {}
    for owner, parameter in model.named_parameters():
        fqns = getattr(parameter, "_fqns", None)
        if fqns is None:
            entries = [("", parameter.numel(), parameter.shape)]
        else:
            entries = list(zip(fqns, parameter._numels, parameter._shapes, strict=True))
        offset = 0
        for local, numel, shape in entries:
            name = canonical_name(".".join(filter(None, (owner, local))))
            if name in views:
                raise ValueError(f"Duplicate logical parameter: {name}")
            views[name] = ParameterView(parameter, offset, offset + int(numel), tuple(shape))
            offset += int(numel)
        if offset != parameter.numel():
            raise ValueError("Reference clipping requires unsharded, unpadded parameters")
    return views


class FlatClipContract:
    """Apply PyTorch clipping in an explicitly validated reference flat layout.

    A missing slice within an active group contributes zeros to the reference
    norm, but remains absent in the candidate optimizer. An entirely inactive
    group is omitted. This preserves None/zero optimizer semantics; it does not
    claim that inactive optimizer counters are identical across wrappers.
    """

    def __init__(self, model, contract):
        if contract.get("version") != 1:
            raise ValueError("Unsupported flat clip contract version")
        self.views = parameter_views(model)
        self.groups = []
        seen = set()
        for group in contract["groups"]:
            pieces = []
            for piece in group["pieces"]:
                name = piece["name"]
                if name in seen or name not in self.views:
                    raise ValueError(f"Missing or repeated clip parameter: {name}")
                view = self.views[name]
                if list(view.shape) != piece["shape"] or str(view.parameter.dtype) != group["dtype"]:
                    raise ValueError(f"Clip shape/dtype mismatch: {name}")
                permutation = tuple(piece.get("permute", range(len(view.shape))))
                if sorted(permutation) != list(range(len(view.shape))):
                    raise ValueError(f"Invalid clip layout permutation: {name}")
                seen.add(name)
                pieces.append((view, permutation))
            if not pieces or sum(v.end - v.start for v, _ in pieces) != group["numel"]:
                raise ValueError("Clip group size mismatch")
            if len({v.parameter.device for v, _ in pieces}) != 1:
                raise ValueError("Clip group spans devices")
            self.groups.append(pieces)
        excluded = set(contract.get("inactive_extras", []))
        if seen & excluded or seen | excluded != self.views.keys():
            raise ValueError("Clip contract does not cover the model exactly")
        self.excluded = [self.views[name] for name in excluded]

    @torch.no_grad()
    def clip_(self, max_norm, norm_type=2.0):
        if any(view.gradient() is not None for view in self.excluded):
            raise RuntimeError("An excluded clip parameter acquired a gradient")
        proxies, copies = [], []
        # Validate every gradient before any in-place clipping occurs.
        for pieces in self.groups:
            gradients = [view.gradient() for view, _ in pieces]
            if not any(value is not None for value in gradients):
                continue
            packed = []
            for (view, permutation), gradient in zip(pieces, gradients, strict=True):
                if gradient is None:
                    packed.append(view.parameter.new_zeros(view.end - view.start))
                else:
                    if gradient.dtype != view.parameter.dtype:
                        raise RuntimeError("Clip contract requires storage-dtype gradients")
                    packed.append(gradient.permute(permutation).reshape(-1))
            # Always own the temporary buffer: validation failures and layout
            # construction cannot partially mutate real optimizer gradients.
            combined = torch.cat(packed)
            proxies.append(SimpleNamespace(grad=combined))
            copies.append((combined, pieces, gradients))
        total_norm = torch.nn.utils.clip_grad_norm_(proxies, max_norm, norm_type)
        for combined, pieces, gradients in copies:
            offset = 0
            for (view, permutation), gradient in zip(pieces, gradients, strict=True):
                size = view.end - view.start
                if gradient is not None:
                    layout_shape = tuple(view.shape[index] for index in permutation)
                    inverse = tuple(permutation.index(index) for index in range(len(permutation)))
                    gradient.copy_(combined[offset : offset + size].view(layout_shape).permute(inverse))
                offset += size
        return total_norm


class FlatClipStrategy:
    """Keep the existing optimizer/scaler/scheduler; replace its clip callback."""

    def __init__(self, delegate, model, contract):
        self._delegate = delegate
        self._clip = FlatClipContract(model, contract)

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def clip_grad_norm_(self, model, norm_type=2.0):
        return self._clip.clip_(float(self._delegate.cfg.optim.clip_grad), norm_type).cpu().item()
