"""Configuration for a VLM that predicts its own action tokens."""

from __future__ import annotations

from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.modeling.components.vlm.names import understander_backend_component_metadata


def normalize_action_token_layout(value):
    """Describe token placement independently of a checkpoint's source project."""
    if value is None:
        return None
    fields = {"code_token_ids", "prefix_token_ids", "suffix_token_ids", "prefix_is_condition"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"action_token_layout must define exactly {sorted(fields)}")
    result = dict(value)
    for key in ("code_token_ids", "prefix_token_ids", "suffix_token_ids"):
        ids = value[key]
        if not isinstance(ids, (list, tuple)) or any(type(item) is not int or item < 0 for item in ids):
            raise ValueError(f"action_token_layout.{key} must contain non-negative integer IDs")
        result[key] = list(ids)
    if not result["code_token_ids"] or len(set(result["code_token_ids"])) != len(result["code_token_ids"]):
        raise ValueError("Action code token IDs must be nonempty and unique")
    if not result["suffix_token_ids"] or not isinstance(result["prefix_is_condition"], bool):
        raise ValueError("Action token layout needs a suffix and a boolean prefix_is_condition")
    prefix, suffix, codes = result["prefix_token_ids"], result["suffix_token_ids"], result["code_token_ids"]
    if set(codes) & set(prefix + suffix) or suffix[-1] in prefix + suffix[:-1]:
        raise ValueError("Action codes and framing tokens must be distinct, with a unique terminal token")
    return result


def resolve_action_token_layout(config, action_tokenizer, text_tokenizer):
    layout = normalize_action_token_layout(getattr(config, "action_token_layout", None))
    if layout is None:
        vocabulary = text_tokenizer.get_vocab()
        delimiters = action_tokenizer.delimiter_names
        if any(delimiters[key] not in vocabulary for key in ("fut_start", "fut_end")):
            raise ValueError("VLM tokenizer is missing action delimiter tokens")
        layout = normalize_action_token_layout({
            "code_token_ids": action_tokenizer.token_ids(text_tokenizer),
            "prefix_token_ids": [int(vocabulary[delimiters["fut_start"]])],
            "suffix_token_ids": [int(vocabulary[delimiters["fut_end"]])],
            "prefix_is_condition": True,
        })
    action_tokenizer.token_ids(text_tokenizer, code_token_ids=layout["code_token_ids"])
    vocabulary_ids = set(text_tokenizer.get_vocab().values())
    unknown = getattr(text_tokenizer, "unk_token_id", None)
    if any(token not in vocabulary_ids or token == unknown for token in layout["prefix_token_ids"] + layout["suffix_token_ids"]):
        raise ValueError("Action framing token IDs must belong to the text tokenizer vocabulary")
    return layout


class UnderstanderConfig(EnactiveConfig):
    model_type = "understander"
    checkpoint_family = "understander"
    is_composition = True

    def __init__(
        self,
        *,
        action_dim: int = 32,
        action_horizon: int = 16,
        action_token_max_length: int = 256,
        action_token_layout: dict | None = None,
        state_input_mode: str = "und",
        **kwargs,
    ):
        for name, value in (
            ("action_dim", action_dim), ("action_horizon", action_horizon),
            ("action_token_max_length", action_token_max_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, value)
        if state_input_mode != "und":
            raise ValueError("understander requires state_input_mode='und'")
        self.state_input_mode = state_input_mode
        self.action_token_layout = normalize_action_token_layout(action_token_layout)
        if action_token_max_length < 2:
            raise ValueError("action_token_max_length must allow at least one code and its end marker")
        if kwargs.pop("generator_core", None) is not None or kwargs.get("dit_config"):
            raise ValueError("understander has no generator_core or dit_config")
        kwargs.setdefault("understander_state_prompt_dims", 32)
        super().__init__(**kwargs)
        if self.understander_backend is not None:
            backend = understander_backend_component_metadata(self.understander_backend)
            if self.model_type not in backend["compatible_model_modes"]:
                raise ValueError(f"understander does not support backend {self.understander_backend!r}")
        for name in ("geometry_memory", "cognitive_map", "discrete_action_classifier"):
            if getattr(self, name).get("enabled", False):
                raise ValueError(f"understander does not support {name}")
        if self.enable_knowledge_insulation or self.inject_rel_pose_generator:
            raise ValueError("understander has no separate generator for insulation or state injection")
        if self.generator_attention_layout is not None or self.generator_visibility_mode is not None:
            raise ValueError("understander does not use generator attention settings")
        self.keys_to_ignore_at_inference = ["action_labels", "lm_labels"]
