from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    Gemma3Processor,
)
from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb

from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.components.vlm.context import ImagePlaceholderUndContextBuilder
from enactive.modeling.components.vlm.paligemma2 import PaliGemma2DecoderAdapter, PaliGemma2VisualMemoryHost
from enactive.modeling.components.vlm.utils import coerce_torch_dtype


_GEMMA3_PROCESSOR_SPECIAL_TOKENS = ("image_token", "boi_token", "eoi_token")


def _load_local_json_object(path: Path, *, artifact_name: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read Gemma3 {artifact_name} at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Gemma3 {artifact_name} must contain a JSON object: {path}")
    return payload


def load_local_gemma3_processor(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
) -> Gemma3Processor:
    """Load a local Gemma3 processor across Transformers 4/5 metadata formats."""

    root = Path(path).expanduser().resolve()
    tokenizer_config_path = root / "tokenizer_config.json"
    if not tokenizer_config_path.is_file():
        raise FileNotFoundError(
            f"Gemma3 processor directory is missing tokenizer_config.json: {tokenizer_config_path}"
        )
    tokenizer_config = _load_local_json_object(
        tokenizer_config_path,
        artifact_name="tokenizer config",
    )
    configured_special_tokens = tokenizer_config.get("extra_special_tokens")
    if not isinstance(configured_special_tokens, dict):
        configured_special_tokens = tokenizer_config.get("model_specific_special_tokens")
    if not isinstance(configured_special_tokens, dict):
        configured_special_tokens = {}
    special_tokens = {
        name: configured_special_tokens.get(name, tokenizer_config.get(name))
        for name in _GEMMA3_PROCESSOR_SPECIAL_TOKENS
    }
    missing = sorted(
        name
        for name, value in special_tokens.items()
        if not isinstance(value, str) or not value
    )
    if missing:
        raise ValueError(
            "Gemma3 processor tokenizer metadata is missing model-specific special tokens: "
            f"{missing}"
        )

    # Transformers 5 exports may call this map model_specific_special_tokens,
    # while the supported Transformers 4 loader consumes extra_special_tokens.
    # Passing the normalized map also makes the re-export portable on reload.
    tokenizer = AutoTokenizer.from_pretrained(
        str(root),
        trust_remote_code=trust_remote_code,
        extra_special_tokens=special_tokens,
    )
    image_processor = AutoImageProcessor.from_pretrained(
        str(root),
        trust_remote_code=trust_remote_code,
    )

    processor_config_path = root / "processor_config.json"
    processor_config = (
        _load_local_json_object(processor_config_path, artifact_name="processor config")
        if processor_config_path.is_file()
        else {}
    )
    image_seq_length = int(
        processor_config.get(
            "image_seq_length",
            getattr(image_processor, "image_seq_length", 256),
        )
    )
    if image_seq_length <= 0:
        raise ValueError(
            f"Gemma3 processor image_seq_length must be positive, got {image_seq_length}"
        )
    return Gemma3Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
        image_seq_length=image_seq_length,
    )


def normalize_gemma3_config_dict(config_data: dict) -> dict:
    """Bridge Transformers 5.x per-layer RoPE metadata to 4.x fields."""

    normalized = copy.deepcopy(config_data)
    text_config = normalized.get("text_config")
    if not isinstance(text_config, dict):
        raise ValueError("Gemma3 config is missing text_config.")
    rope_parameters = text_config.get("rope_parameters")
    if not isinstance(rope_parameters, dict):
        return normalized

    full = rope_parameters.get("full_attention")
    sliding = rope_parameters.get("sliding_attention")
    if not isinstance(full, dict) or not isinstance(sliding, dict):
        return normalized
    sliding_type = str(sliding.get("rope_type", "default"))
    if sliding_type != "default":
        raise ValueError(
            "The installed Gemma3 compatibility path cannot represent a non-default "
            f"sliding-attention RoPE type: {sliding_type!r}"
        )

    text_config.setdefault("rope_theta", float(full.get("rope_theta", 1_000_000.0)))
    text_config.setdefault("rope_local_base_freq", float(sliding.get("rope_theta", 10_000.0)))
    full_scaling = {key: value for key, value in full.items() if key != "rope_theta"}
    if full_scaling and full_scaling != {"rope_type": "default"}:
        text_config.setdefault("rope_scaling", full_scaling)
    return normalized


class Gemma3VisualMemoryHost(PaliGemma2VisualMemoryHost):
    name = "gemma3"

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        del processor, visual_memory, num_frames
        if logger is not None:
            logger.info("Gemma3 visual processor uses native image preprocessing for native/video_vit memory")

    def get_sequence_vision_tower(self, model):
        core_model = getattr(model, "model", model)
        vision_tower = getattr(core_model, "vision_tower", None)
        if vision_tower is None:
            raise AttributeError("Gemma3 vision_tower not found on model.model")
        return vision_tower

    def project_sequence_vision_features(self, model, current_hidden: torch.Tensor) -> torch.Tensor:
        core_model = getattr(model, "model", model)
        return core_model.multi_modal_projector(current_hidden)


class Gemma3UndContextBuilder(ImagePlaceholderUndContextBuilder):
    """Build the Gemma3 prefix exactly where its text decoder starts."""

    position_start = 0

    def embedding_input_ids(self, core_model, input_ids: torch.LongTensor) -> torch.LongTensor:
        # Match HF Gemma3's multimodal forward when the image placeholder is
        # outside the text embedding table: visual features replace it later.
        if input_ids is None or core_model.config.image_token_id < core_model.vocab_size:
            return input_ids
        embedding_ids = input_ids.clone()
        embedding_ids[input_ids == core_model.config.image_token_id] = 0
        return embedding_ids

    def build(self, *args, **kwargs):
        context = super().build(*args, **kwargs)
        return self.refresh_context(context)

    def refresh_context(self, context):
        valid = context["und_pad_mask"].to(dtype=torch.bool)
        visual = context.get("visual_pos_masks")
        if visual is None:
            visual = torch.zeros_like(valid)
        else:
            visual = visual.to(device=valid.device, dtype=torch.bool)

        sequence_length = valid.shape[1]
        positions = torch.arange(sequence_length, device=valid.device)
        causal = positions[None, :] <= positions[:, None]
        causal = causal.unsqueeze(0).expand(valid.shape[0], -1, -1)

        previous_visual = torch.nn.functional.pad(visual, (1, 0), value=False)[:, :-1]
        image_starts = visual & ~previous_visual
        image_groups = image_starts.long().cumsum(dim=1) - 1
        same_image = (
            visual[:, :, None]
            & visual[:, None, :]
            & (image_groups[:, :, None] == image_groups[:, None, :])
        )
        context["understander_attention_mask"] = (
            (causal | same_image)
            & valid[:, :, None]
            & valid[:, None, :]
        )
        context["understander_bidirectional_mask"] = same_image & valid[:, :, None] & valid[:, None, :]
        return context


class Gemma3DecoderAdapter(PaliGemma2DecoderAdapter):
    name = "gemma3"
    supports_fsdp_layer_forward = True
    requires_causal_understander = True
    prefix_is_bidirectional = False
    prefix_uses_sliding_window = True
    q_norm_path = "self_attn.q_norm"
    k_norm_path = "self_attn.k_norm"
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)

    def prepare_prefix_context(self, context):
        # Gemma3's embedding module already applies its native scaling.
        return context

    def prefix_layer_kwargs(self, position_embeddings) -> dict:
        return {
            "position_embeddings_global": position_embeddings["full_attention"],
            "position_embeddings_local": position_embeddings["sliding_attention"],
        }

    def rotary_embeddings(
        self,
        model: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ):
        """Keep Gemma3's global and local RoPE tables available to each layer."""

        rotary = model.rotary_emb
        local_rotary = getattr(model, "rotary_emb_local", None)
        if local_rotary is not None:
            return {
                "full_attention": rotary(hidden_states, position_ids),
                "sliding_attention": local_rotary(hidden_states, position_ids),
            }

        # Transformers >=5 stores both frequency tables in one rotary module
        # and selects them by layer type.
        layer_types = tuple(dict.fromkeys(getattr(model.config, "layer_types", ("full_attention",))))
        return {
            layer_type: rotary(hidden_states, position_ids, layer_type=layer_type)
            for layer_type in layer_types
        }

    def apply_rotary(
        self,
        layer: nn.Module,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        position_embeddings,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # HF Gemma3 uses the local frequency base on sliding-attention layers
        # and the global table on full-attention layers. The generic Pi loop
        # computes both tables once, then this adapter selects per layer.
        if isinstance(position_embeddings, dict):
            layer_type = getattr(layer, "attention_type", None) or getattr(
                getattr(layer, "self_attn", None),
                "layer_type",
                "full_attention",
            )
            position_embeddings = position_embeddings[layer_type]
        elif (
            isinstance(position_embeddings, tuple)
            and len(position_embeddings) == 2
            and isinstance(position_embeddings[0], (tuple, list))
        ):
            position_embeddings = (
                position_embeddings[1]
                if bool(getattr(getattr(layer, "self_attn", None), "is_sliding", False))
                else position_embeddings[0]
            )
        cos, sin = position_embeddings
        return self.apply_rotary_pos_emb_fn(query_states, key_states, cos, sin)

    def split_adarms_attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        # DM0.5's Gemma3 action expert applies the decoder's post-attention
        # output norm before the adaptive residual gate.
        return self.attention_output(layer, attn_output)

    def split_adarms_mlp_output(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        # The post-FFN output norm is likewise part of Gemma3's residual branch.
        return self.mlp(layer, hidden_states)


class Gemma3Backend(VLMBackend):
    """Gemma3 understander backend for layerwise/conditioned.

    OpenDM/DM0.5 is an external checkpoint format built around Gemma3. Its
    one-time import is owned by ``tools/opendm``. Runtime Enactive checkpoints
    use this backend with the ``layerwise`` and ``conditioned`` families.
    """

    lora_target_modules = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv",
        "proj",
        "fc1",
        "fc2",
    )
    name = "gemma3"
    model_cls = Gemma3ForConditionalGeneration
    processor_cls = Gemma3Processor
    und_context_builder_cls = Gemma3UndContextBuilder
    layer_aligned_decoder_adapter_cls = Gemma3DecoderAdapter
    visual_memory_host_cls = Gemma3VisualMemoryHost
    default_trust_remote_code = False
    default_hidden_size = 2304
    default_num_layers = 26
    default_num_heads = 8
    default_num_kv_heads = 4
    attention_projection_size_may_differ = True
    # This is the ordinary HF VLM attention map. Pi prefix execution reads the
    # text entry from the same backend-owned map; the action suffix has its own
    # model-level MoT implementation setting.
    default_attn_implementation = {
        "": "auto",
        "text_config": "auto",
        "vision_config": "auto",
    }

    def load_processor_from_config(self, config: dict):
        processor_path = config.get("processor_path")
        if processor_path is None:
            return None
        local_root = Path(processor_path).expanduser()
        if not local_root.is_dir():
            return super().load_processor_from_config(config)
        processor = load_local_gemma3_processor(
            local_root,
            trust_remote_code=bool(config.get("trust_remote_code", False)),
        )
        vlm_config = config.get("vl_config")
        if isinstance(vlm_config, dict):
            expected_ids = {
                "image_token": vlm_config.get("image_token_index"),
                "boi_token": vlm_config.get("boi_token_index"),
                "eoi_token": vlm_config.get("eoi_token_index"),
            }
            mismatches = []
            for token_name, expected in expected_ids.items():
                if expected is None:
                    continue
                actual = getattr(processor.tokenizer, f"{token_name}_id")
                if int(actual) != int(expected):
                    mismatches.append(
                        f"{token_name}: processor={actual}, config={expected}"
                    )
            if mismatches:
                raise ValueError(
                    "Gemma3 processor special-token IDs do not match the model config: "
                    + "; ".join(mismatches)
                )
        return processor

    @staticmethod
    def _flash_attention_2_available(*, torch_dtype: torch.dtype | None) -> bool:
        if not torch.cuda.is_available() or torch_dtype not in (torch.float16, torch.bfloat16):
            return False
        try:
            if importlib.util.find_spec("flash_attn") is None:
                return False
            import flash_attn  # noqa: F401
        except (ImportError, OSError):
            return False
        return True

    @classmethod
    def _resolve_attention_value(
        cls,
        value,
        *,
        vision: bool,
        torch_dtype: torch.dtype | None,
    ) -> str:
        if value is None:
            value = "auto"
        if not isinstance(value, str):
            raise ValueError(
                "Gemma3 attention implementation must be a string or a nested map; "
                f"got {type(value).__name__}"
            )
        normalized = value.strip().lower().replace("-", "_")
        if normalized == "auto":
            if vision and cls._flash_attention_2_available(torch_dtype=torch_dtype):
                return "flash_attention_2"
            # Enactive's Pi path executes the aligned text layers itself and
            # may carry backend-owned dense masks. SDPA is the portable
            # default for ordinary text forward; FlexAttention remains an
            # explicit HF option when a model/config has validated it.
            return "sdpa"
        if normalized in {"flash_attention_2", "flashattention2"}:
            return "flash_attention_2"
        return value.strip()

    @classmethod
    def _resolve_attention_map(cls, value, *, torch_dtype: torch.dtype | None) -> dict[str, str]:
        if isinstance(value, str) or value is None:
            text = cls._resolve_attention_value(
                value,
                vision=False,
                torch_dtype=torch_dtype,
            )
            vision = cls._resolve_attention_value(
                value,
                vision=True,
                torch_dtype=torch_dtype,
            )
            return {"": text, "text_config": text, "vision_config": vision}
        if not isinstance(value, dict):
            raise ValueError(
                "Gemma3 attention implementation must be a string or mapping with "
                "'', text_config, and vision_config keys"
            )
        allowed = {"", "text_config", "vision_config"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"Unknown Gemma3 attention map keys: {unknown}")
        default = value.get("", "auto")
        text = cls._resolve_attention_value(
            value.get("text_config", default),
            vision=False,
            torch_dtype=torch_dtype,
        )
        vision = cls._resolve_attention_value(
            value.get("vision_config", default),
            vision=True,
            torch_dtype=torch_dtype,
        )
        return {"": text, "text_config": text, "vision_config": vision}

    def resolve_attention_implementation(
        self,
        value,
        *,
        torch_dtype: torch.dtype | None = None,
    ):
        """Resolve Gemma3 text/vision attention without touching Pi MoT math."""

        return self._resolve_attention_map(value, torch_dtype=torch_dtype)

    def load_config(self, path: str):
        config = super().load_config(path)
        config_data = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        return Gemma3Config.from_dict(normalize_gemma3_config_dict(config_data))

    def load_model_from_config(self, config: dict) -> tuple[nn.Module, torch.dtype]:
        # New Gemma3 exports persist this map. Apply the backend default only
        # for older Gemma3 configs that predate the nested attention field;
        # other VLM backends keep their historical config fallback behavior.
        config = dict(config)
        config.setdefault("attn_implementation", self.default_attn_implementation)
        if config.get("model_path") is not None:
            return super().load_model_from_config(config)

        torch_dtype = coerce_torch_dtype(config.get("dtype"), default=torch.bfloat16)
        previous_dtype = torch.get_default_dtype()
        try:
            # Gemma3 understander + full-size action expert is large. Construct
            # directly in the requested storage dtype instead of materializing
            # a transient FP32 copy before conversion/training.
            torch.set_default_dtype(torch_dtype)
            return super().load_model_from_config(config)
        finally:
            torch.set_default_dtype(previous_dtype)

    def generation_kwargs(self, **kwargs) -> dict:
        allowed = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "token_type_ids",
        )
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}
