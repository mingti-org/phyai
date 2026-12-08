from __future__ import annotations

from importlib import import_module

__all__ = [
    "FlowmatchingGeneratorConfig",
    "NullUnderstander",
    "ModelTrainingPolicy",
    "MoTAttentionPlan",
    "UnderstanderVisibility",
    "EnactiveBase",
    "EnactiveConfig",
    "block_generator_to_understander_keys",
    "build_generator_to_understander_attention_mask",
    "build_generator_visible_und_mask",
    "build_mot_generator_attention_mask",
    "build_self_attention_mask",
    "detach_kv_cache",
    "eager_attention_bhsd",
    "mot_cross_path_attention",
    "sdpa_attention_with_bool_mask",
]


def __getattr__(name):
    if name == "FlowmatchingGeneratorConfig":
        module = import_module("enactive.modeling.models.common.flow_matching_config")
    elif name == "NullUnderstander":
        module = import_module("enactive.modeling.models.common.null_understander")
    elif name in {
        "block_generator_to_understander_keys",
        "build_generator_to_understander_attention_mask",
        "build_generator_visible_und_mask",
        "build_mot_generator_attention_mask",
        "build_self_attention_mask",
        "sdpa_attention_with_bool_mask",
    }:
        module = import_module("enactive.modeling.models.common.attention")
    elif name in {"MoTAttentionPlan", "eager_attention_bhsd", "mot_cross_path_attention"}:
        module = import_module("enactive.modeling.models.common.mot_attention")
    elif name in {"UnderstanderVisibility", "detach_kv_cache"}:
        module = import_module("enactive.modeling.models.common.training_features")
    elif name == "ModelTrainingPolicy":
        module = import_module("enactive.modeling.models.common.training_policy")
    elif name == "EnactiveBase":
        module = import_module("enactive.modeling.models.common.enactive_base")
    elif name == "EnactiveConfig":
        module = import_module("enactive.modeling.models.common.enactive_config")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
