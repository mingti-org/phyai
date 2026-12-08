"""Custom decoder computation through normal module hooks and FSDP ownership."""
from functools import lru_cache

from torch import nn


@lru_cache(maxsize=None)
def _call_boundary_class(base_class):
    class DecoderCallBoundary(base_class):
        def __call__(self, *args, **kwargs):
            if "_enactive_fn" in kwargs:
                # The paired execution owner checkpoints this body. Nesting the
                # HF checkpoint wrapper would replay its call-scoped memory.
                return nn.Module.__call__(self, *args, **kwargs)
            return super().__call__(*args, **kwargs)

        def forward(self, *args, **kwargs):
            body = kwargs.pop("_enactive_fn", None)
            return super().forward(*args, **kwargs) if body is None else body(self)

    # Keep the backend's FSDP wrap-policy class name and isinstance contract.
    DecoderCallBoundary.__name__ = base_class.__name__
    DecoderCallBoundary.__qualname__ = base_class.__qualname__
    DecoderCallBoundary._enactive_decoder_base = base_class
    return DecoderCallBoundary


def install_decoder_call_boundary(layers):
    for layer in layers:
        base_class = getattr(type(layer), "_enactive_decoder_base", type(layer))
        layer.__class__ = _call_boundary_class(base_class)


def call_decoder_layer(layer, hidden_states, body, *, position_embeddings=None):
    kwargs = {"_enactive_fn": lambda current: body(current, hidden_states)}
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    return layer(hidden_states, **kwargs)
