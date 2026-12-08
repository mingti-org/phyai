from importlib import import_module

from enactive.modeling.components.vlm.names import (
    implemented_understander_backend_names,
    normalize_understander_backend_name,
    understander_backend_component_metadata,
)

__all__ = [
    "ImagePlaceholderUndContextBuilder",
    "LayerAlignedDecoderAdapter",
    "LayerAlignedDecoderSpec",
    "UnderstanderContextBuilder",
    "UnderstanderRuntime",
    "VLMBackend",
    "build_understander_backend",
    "implemented_understander_backend_names",
    "infer_understander_backend_name_from_hf_config",
    "infer_understander_backend_name_from_path",
    "normalize_understander_backend_name",
    "understander_backend_component_metadata",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in {
        "normalize_understander_backend_name",
        "implemented_understander_backend_names",
        "understander_backend_component_metadata",
    }:
        return globals()[name]

    backend = import_module("enactive.modeling.components.vlm.backend")
    value = getattr(backend, name)
    globals()[name] = value
    return value
