from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from transformers import PreTrainedModel

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_directory
from enactive.core.common.model_serialization import skip_deepspeed_unwrap_for_plain_model
from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.components.vlm import build_understander_backend


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        candidate = int(value)
    except (TypeError, ValueError):
        return None
    return candidate if candidate > 0 else None


def _tokenizer_embedding_vocab_size(tokenizer: Any) -> int | None:
    """Return the tokenizer size that should be backed by text embeddings."""

    base_vocab = _positive_int(getattr(tokenizer, "vocab_size", None))
    try:
        total_vocab = _positive_int(len(tokenizer))
    except TypeError:
        total_vocab = None

    if base_vocab is not None and total_vocab is not None:
        if total_vocab <= base_vocab:
            return total_vocab
        try:
            added_vocab = tokenizer.get_added_vocab()
        except (AttributeError, TypeError, ValueError):
            added_vocab = None
        extra_tokens: list[str] = []
        if isinstance(added_vocab, dict):
            for token, token_id in added_vocab.items():
                token_index = _positive_int(token_id)
                if token_index is not None and token_index >= base_vocab:
                    extra_tokens.append(str(token))
        if extra_tokens and all(token == "<image>" for token in extra_tokens):
            return base_vocab
        return total_vocab

    return total_vocab if total_vocab is not None else base_vocab


def _state_dict_understander_vocab_size(
    state_dict: Mapping[str, Any] | None,
) -> int | None:
    if state_dict is None:
        return None
    candidates: set[int] = set()
    for key, value in state_dict.items():
        name = str(key)
        if not (
            (name.startswith("understander.") or ".understander." in name)
            and name.endswith("embed_tokens.weight")
        ):
            continue
        shape = tuple(int(dim) for dim in getattr(value, "shape", ()))
        if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
            candidates.add(shape[0])
    if len(candidates) > 1:
        raise ValueError(
            "Saved state_dict contains understander embedding tables with different "
            f"vocabulary sizes: {sorted(candidates)}"
        )
    return next(iter(candidates), None)


def _embedding_module_vocab_size(embeddings: Any) -> int | None:
    if embeddings is None:
        return None
    weight = getattr(embeddings, "weight", None)
    shape = tuple(int(value) for value in getattr(weight, "shape", ()))
    if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
        return shape[0]
    num_embeddings = _positive_int(getattr(embeddings, "num_embeddings", None))
    embedding_dim = _positive_int(getattr(embeddings, "embedding_dim", None))
    if num_embeddings is not None and embedding_dim is not None:
        return num_embeddings
    return None


def _unwrap_checkpoint_model(model):
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "config") and (
            hasattr(current, "understander")
            or hasattr(current, "understander_processor")
        ):
            return current
        current = getattr(current, "module", None)
    return model


def checkpoint_config_payload_for_save(
    model,
    payload: dict,
    *,
    state_dict: Mapping[str, Any] | None = None,
    understander_vocab_size: int | None = None,
) -> dict:
    """Return a detached checkpoint config with a verified VLM vocabulary."""

    result = deepcopy(dict(payload))
    vlm_config = result.get("vlm_config")
    if not isinstance(vlm_config, dict):
        return result

    core = _unwrap_checkpoint_model(model)
    vlm_config.pop("model_path", None)
    vlm_config["processor_path"] = "."
    backend_name = getattr(getattr(core, "config", None), "understander_backend", None)
    if backend_name is not None:
        vlm_config.setdefault("backend", backend_name)
    for key in ("model_class", "processor_class"):
        value = vlm_config.get(key)
        if value is not None and not isinstance(value, str):
            vlm_config[key] = value.__name__

    vl_config = vlm_config.get("vl_config")
    text_config = vl_config.get("text_config") if isinstance(vl_config, dict) else None
    if not isinstance(text_config, dict):
        return result

    actual_vocab = _positive_int(understander_vocab_size)
    if understander_vocab_size is not None and actual_vocab is None:
        raise ValueError(
            "understander_vocab_size must be a positive integer, "
            f"got {understander_vocab_size!r}"
        )
    state_dict_vocab = _state_dict_understander_vocab_size(state_dict)
    if actual_vocab is not None and state_dict_vocab is not None and actual_vocab != state_dict_vocab:
        raise ValueError(
            "Explicit understander vocabulary does not match the saved state_dict: "
            f"explicit={actual_vocab}, state_dict={state_dict_vocab}"
        )
    if actual_vocab is None:
        actual_vocab = state_dict_vocab
    understander = getattr(core, "understander", None)
    try:
        if actual_vocab is None and understander is not None and hasattr(
            understander, "get_input_embeddings"
        ):
            actual_vocab = _embedding_module_vocab_size(
                understander.get_input_embeddings()
            )
    except Exception:
        pass
    try:
        if actual_vocab is None and understander is not None:
            backend = build_understander_backend(backend_name)
            language_model = backend.language_model(understander)
            actual_vocab = _embedding_module_vocab_size(language_model.embed_tokens)
    except Exception:
        pass

    processor = getattr(core, "understander_processor", None)
    tokenizer = getattr(processor, "tokenizer", None)
    if actual_vocab is None and tokenizer is not None:
        actual_vocab = _tokenizer_embedding_vocab_size(tokenizer)
    if actual_vocab is None:
        actual_vocab = _positive_int(text_config.get("vocab_size", 0))
    if actual_vocab is None:
        raise ValueError(
            "Cannot save a policy checkpoint with a non-positive "
            "understander vocabulary"
        )
    text_config["vocab_size"] = actual_vocab
    return result


def save_enactive_pretrained(model, save_directory, **kwargs) -> None:
    """Shared Enactive checkpoint save path used by EnactiveBase.save_pretrained."""
    validate_identity = getattr(model.config, "validate_checkpoint_identity", None)
    if callable(validate_identity):
        validate_identity()

    understander_obj = getattr(model, "understander", None)
    is_lora_model = understander_obj is not None and hasattr(understander_obj, "peft_config")
    if is_lora_model:
        peft_cfg = understander_obj.peft_config.get("default")
        if peft_cfg:
            model.config.peft_config = model.config._sanitize_config(peft_cfg.to_dict())

    if hasattr(model.config, "dit_config") and isinstance(model.config.dit_config, dict):
        generator_cfg = model.config.dit_config.get("generator_cfg")
        if isinstance(generator_cfg, dict) and "norm_stats" in generator_cfg:
            generator_cfg.pop("norm_stats")

    generator_obj = getattr(model, "generator", None)
    generator_outer_cfg = getattr(generator_obj, "config", None)
    if generator_outer_cfg is not None and hasattr(generator_outer_cfg, "generator_cfg"):
        generator_cfg = generator_outer_cfg.generator_cfg
        if hasattr(generator_cfg, "norm_stats"):
            delattr(generator_cfg, "norm_stats")
        if hasattr(model.config, "dit_config") and isinstance(model.config.dit_config, dict):
            model.config.dit_config["generator_cfg"] = model.config._sanitize_config(
                generator_cfg.to_dict() if hasattr(generator_cfg, "to_dict") else vars(generator_cfg)
            )

            # Operator selections are serialized once, at policy scope.
            model.config.dit_config["generator_cfg"].pop("operators", None)

    has_vlm_config = (
        isinstance(getattr(model.config, "vlm_config", None), dict)
        and (
            bool(getattr(model.config, "vlm_config", None))
            or getattr(model.config, "understander_backend", None) is not None
        )
    )
    original_vlm_config = deepcopy(model.config.vlm_config) if has_vlm_config else None
    original_has_understander_weights = getattr(model.config, "has_understander_weights", None)
    if has_vlm_config:
        payload = checkpoint_config_payload_for_save(
            model,
            {"vlm_config": original_vlm_config},
            state_dict=kwargs.get("state_dict"),
        )
        model.config.vlm_config = payload["vlm_config"]
    if hasattr(model.config, "has_understander_weights"):
        provided_state_dict = kwargs.get("state_dict")
        model.config.has_understander_weights = bool(
            understander_obj is not None
            and (
                provided_state_dict
                if provided_state_dict is not None
                else understander_obj.state_dict()
            )
        )

    try:
        with skip_deepspeed_unwrap_for_plain_model():
            PreTrainedModel.save_pretrained(model, save_directory, **kwargs)
    finally:
        if has_vlm_config:
            model.config.vlm_config = original_vlm_config
        if hasattr(model.config, "has_understander_weights"):
            model.config.has_understander_weights = original_has_understander_weights

    understander_processor = getattr(model, "understander_processor", None)
    if understander_processor is not None:
        understander_processor.save_pretrained(save_directory)
        rank0_print(f"[{type(model).__name__}] Saved processor to {save_directory}")

    # A bare save writes checkpoint artifacts at the directory root. Trainer
    # run roots can also contain diagnostics that are outside the checkpoint;
    # top-level exporters and periodic checkpoint callbacks run the recursive
    # final check after all of their own artifacts have been written.
    assert_brand_neutral_checkpoint_directory(save_directory, recursive=False)
    rank0_print(f"[{type(model).__name__}] Self-contained model saved to {save_directory}.")
