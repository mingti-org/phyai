from __future__ import annotations

import json
import os
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoProcessor

from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.models.common.state_input import (
    normalize_state_input_mode,
    normalize_understander_state_prompt_dims,
)
from enactive.modeling.models.common.flow_matching_config import normalize_adarms_layout
from enactive.modeling.models.common.generator_attention import normalize_generator_attention_layout
from collections.abc import Mapping
from typing import Any

from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.modeling.ops.config import normalize_operators, normalize_optional_operator_selection, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.components.vlm.context import LayerAlignedDecoderSpec, UnderstanderContextBuilder, UnderstanderRuntime
from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter
from enactive.modeling.components.vlm.names import (
    UNDERSTANDER_BACKEND_SPECS,
    implemented_understander_backend_names as implemented_understander_backend_names,
    normalize_understander_backend_name,
)
from enactive.modeling.components.vlm.utils import coerce_torch_dtype, resolve_hf_class, temporary_prompt_path, unwrap_vlm_model

REPO_ROOT = Path(__file__).resolve().parents[4]


def _without_architectures(value):
    if isinstance(value, dict):
        return {
            key: _without_architectures(child) for key, child in value.items() if str(key).lower() != "architectures"
        }
    if isinstance(value, list):
        return [_without_architectures(item) for item in value]
    return value


class VLMBackend:
    """Template backend for VLM-specific model internals.

    A backend owns VLM-specific processor/model classes, understanding-context
    construction, optional layer-aligned decoder access, native/video_vit
    visual-memory preparation, and architecture metadata. Model families
    consume these capabilities without branching on backend names.
    """

    name = "base"

    def supports_pi_model_numerical_capability(self, capability: str) -> bool:
        """Report a backend-owned numerical capability without selecting by name."""

        from enactive.modeling.components.vlm.names import understander_backend_numerical_capabilities

        return capability in understander_backend_numerical_capabilities(self.name)

    # Integer metadata consumed by host indexing, never model arithmetic.
    cpu_input_names: frozenset[str] = frozenset()
    model_cls = AutoModel
    processor_cls = AutoProcessor
    und_context_builder_cls = None
    layer_aligned_decoder_adapter_cls = None
    visual_memory_host_cls = None
    default_trust_remote_code = True
    default_attn_implementation: str | dict | None = None
    default_hidden_size = 2048
    default_num_layers = 28
    default_num_heads = 16
    default_num_kv_heads: int | None = None
    attention_projection_size_may_differ = False
    uses_pi_reference_numerics = False
    lora_target_modules = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv",
        "proj",
        "linear_fc1",
        "linear_fc2",
    )

    def model_class(self):
        return self.model_cls

    def prepare_cpu_training_layout(self, model, inputs: dict) -> dict:
        """Return backend-owned layout additions before training input transfer."""
        return {}

    def processor_class(self):
        return self.processor_cls

    def load_config(self, path: str):
        return AutoConfig.from_pretrained(path, trust_remote_code=True)

    def load_model(
        self,
        path: str,
        *,
        torch_dtype: torch.dtype,
        device_map: str | None = None,
        **kwargs,
    ) -> nn.Module:
        load_kwargs = dict(kwargs)
        load_kwargs.setdefault("trust_remote_code", self.default_trust_remote_code)
        load_kwargs["torch_dtype"] = torch_dtype
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        requested_attn = load_kwargs.get("attn_implementation", self.default_attn_implementation)
        if requested_attn is not None:
            load_kwargs["attn_implementation"] = self.resolve_attention_implementation(
                requested_attn,
                torch_dtype=torch_dtype,
            )
        return self.model_class().from_pretrained(path, **load_kwargs)

    def resolve_model_class(self, value=None):
        return resolve_hf_class(value, default=self.model_class())

    def resolve_processor_class(self, value=None):
        return resolve_hf_class(value, default=self.processor_class())

    def load_processor_from_config(self, config: dict):
        processor_path = config.get("processor_path")
        if processor_path is None:
            return None
        processor_class = self.resolve_processor_class(config.get("processor_class"))
        trust_remote_code = bool(config.get("trust_remote_code", False))
        return processor_class.from_pretrained(processor_path, trust_remote_code=trust_remote_code)

    def load_model_from_config(self, config: dict) -> tuple[nn.Module, torch.dtype]:
        model_class = self.resolve_model_class(config.get("model_class"))
        model_path = config.get("model_path")
        torch_dtype = coerce_torch_dtype(config.get("dtype"), default=torch.bfloat16)
        trust_remote_code = bool(config.get("trust_remote_code", False))
        device_map = config.get("device_map")
        if device_map == "auto" and not torch.cuda.is_available():
            device_map = None
            rank0_print("[VLMBackend] No GPU available, setting device_map=None")

        requested_attn = config.get("attn_implementation")
        attn_implementation = (
            self.resolve_attention_implementation(requested_attn, torch_dtype=torch_dtype)
            if requested_attn is not None
            else None
        )

        if model_path is not None:
            load_kwargs = {"dtype": torch_dtype, "trust_remote_code": trust_remote_code}
            if device_map is not None:
                load_kwargs["device_map"] = device_map
            if attn_implementation is not None:
                load_kwargs["attn_implementation"] = attn_implementation
            return model_class.from_pretrained(model_path, **load_kwargs), torch_dtype

        vl_config = config.get("vl_config")
        if vl_config is None:
            raise ValueError("If 'model_path' is not provided, 'vl_config' must be present in VLM config.")
        if isinstance(vl_config, dict) and hasattr(model_class, "config_class"):
            vl_config = model_class.config_class.from_dict(vl_config)
        if isinstance(vl_config, type):
            vl_config = vl_config()
        if attn_implementation is not None:
            vl_config._attn_implementation = attn_implementation
        model = model_class(vl_config)
        model.to(dtype=torch_dtype)
        return model, torch_dtype

    def create_und_context_builder(
        self,
        vlm_model: nn.Module,
        visual_memory=None,
        geometry_memory=None,
    ) -> UnderstanderContextBuilder:
        builder_cls = self.und_context_builder_cls
        if builder_cls is None:
            raise NotImplementedError(f"{type(self).__name__}.und_context_builder_cls is not set")
        return builder_cls(
            vlm_model,
            visual_memory=visual_memory,
            geometry_memory=geometry_memory,
            visual_memory_host_cls=self.visual_memory_host_cls,
        )

    def create_understander_runtime(
        self,
        vlm_model: nn.Module,
        visual_memory=None,
        geometry_memory=None,
    ) -> UnderstanderRuntime:
        return UnderstanderRuntime(
            vlm_model,
            self,
            visual_memory=visual_memory,
            geometry_memory=geometry_memory,
        )

    def create_visual_memory_host(self, visual_memory=None):
        if self.visual_memory_host_cls is None:
            raise NotImplementedError(f"{type(self).__name__}.visual_memory_host_cls is not set")
        return self.visual_memory_host_cls(visual_memory)

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        self.create_visual_memory_host(visual_memory).prepare_processor_for_visual_memory(
            processor,
            visual_memory,
            num_frames=num_frames,
            logger=logger,
        )

    def prepare_processor_for_prompt(self, processor, *, model_config=None) -> None:
        del processor, model_config

    def visual_memory_trainable_markers(self, visual_memory: dict | None = None) -> dict[str, str]:
        return self.create_visual_memory_host(visual_memory).trainable_markers(visual_memory)

    def language_model(self, vlm_model: nn.Module) -> nn.Module:
        base_model = unwrap_vlm_model(vlm_model)
        language_model = getattr(base_model, "language_model", None)
        if language_model is None and hasattr(base_model, "model"):
            language_model = getattr(base_model.model, "language_model", None)
        if language_model is None:
            raise ValueError(f"{self.name} backend requires a language_model.")
        return language_model

    def visual_model(self, vlm_model: nn.Module) -> nn.Module:
        core = getattr(unwrap_vlm_model(vlm_model), "model", vlm_model)
        for name in ("visual", "vision_tower", "vision_encoder"):
            module = getattr(core, name, None)
            if module is not None:
                return module
        raise ValueError(f"{self.name} backend does not expose a visual encoder")

    def generation_kwargs(self, **kwargs) -> dict:
        allowed = ("input_ids", "attention_mask", "pixel_values")
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}

    def resolve_attention_implementation(
        self,
        value,
        *,
        torch_dtype: torch.dtype | None = None,
    ):
        """Resolve a backend-owned attention request before HF construction.

        Composite VLMs may use a nested HuggingFace attention map. Backends
        that need device- or dtype-dependent ``auto`` behavior can override
        this hook without making model families know about their submodules.
        """

        del torch_dtype
        return value

    def configure_pi_model_numerics(
        self,
        vlm_model: nn.Module,
        *,
        generator_model: nn.Module | None,
        operators: Mapping[str, Any],
        vision_qkv_layout: str = "separate",
    ) -> None:
        """Apply fixed numerical details owned by this understander backend."""
        resolved = normalize_operators(operators)
        requirements = (
            ("gelu", normalize_optional_operator_selection("gelu", resolved.get("gelu"), default=GELU_FLAX_TANH_EAGER), GELU_FLAX_TANH_EAGER),
            ("glu", normalize_optional_operator_selection("glu", resolved.get("glu"), default=GLU_PRODUCT_EAGER), GLU_PRODUCT_EAGER),
            (
                "rms_norm",
                normalize_optional_operator_selection("rms_norm", resolved.get("rms_norm"), default=RMS_NORM_PROVIDER_INHERIT),
                RMS_NORM_PROVIDER_INHERIT,
            ),
            (
                "vision_attention_scaling",
                normalize_optional_operator_selection(
                    "vision_attention_scaling",
                    resolved.get("vision_attention_scaling"),
                    default=VISION_SCALING_TENSOR_DIVIDE_EAGER,
                ),
                VISION_SCALING_TENSOR_DIVIDE_EAGER,
            ),
            (
                "text_embedding_scaling",
                normalize_optional_operator_selection(
                    "text_embedding_scaling",
                    resolved.get("text_embedding_scaling"),
                    default=TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
                ),
                TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
            ),
            (
                "rotary_embedding",
                normalize_optional_operator_selection(
                    "rotary_embedding",
                    resolved.get("rotary_embedding"),
                    default=ROTARY_PROVIDER_INHERIT,
                ),
                ROTARY_PROVIDER_INHERIT,
            ),
        )
        for name, selection, supported in requirements:
            if selection != supported:
                raise ValueError(
                    f"{self.name} does not support operators.{name}={selection.key!r}; "
                    f"expected {supported.key!r}"
                )
        del vlm_model, generator_model
        if vision_qkv_layout != "separate":
            raise ValueError(f"{self.name} does not support vision_qkv_layout={vision_qkv_layout!r}")

    def apply_lora(
        self,
        vlm_model: nn.Module,
        *,
        peft_config: dict | None = None,
        r: int = 128,
        alpha: int = 256,
        dropout: float = 0.05,
    ) -> nn.Module:
        """Wrap this backend's VLM with the backend-owned LoRA target set."""
        from peft import LoraConfig, get_peft_model

        config = (
            LoraConfig(**dict(peft_config))
            if peft_config is not None
            else LoraConfig(
                r=int(r),
                lora_alpha=int(alpha),
                target_modules=list(self.lora_target_modules),
                lora_dropout=float(dropout),
                bias="none",
                task_type="CAUSAL_LM",
            )
        )
        return get_peft_model(vlm_model, config)

    def create_layer_aligned_decoder_adapter(self, vlm_model: nn.Module) -> LayerAlignedDecoderAdapter:
        adapter_cls = self.layer_aligned_decoder_adapter_cls
        if adapter_cls is None:
            raise NotImplementedError(f"{type(self).__name__}.layer_aligned_decoder_adapter_cls is not set")
        return adapter_cls(vlm_model)

    def get_layer_aligned_decoder_spec(self, vlm_model: nn.Module) -> LayerAlignedDecoderSpec:
        decoder = self.create_layer_aligned_decoder_adapter(vlm_model)
        cfg = decoder.und_model.config
        hidden_size = int(cfg.hidden_size)
        num_heads = int(cfg.num_attention_heads)
        return LayerAlignedDecoderSpec(
            hidden_size=hidden_size,
            num_layers=int(cfg.num_hidden_layers),
            num_attention_heads=num_heads,
            num_key_value_heads=int(getattr(cfg, "num_key_value_heads", num_heads)),
            head_dim=int(getattr(cfg, "head_dim", hidden_size // num_heads)),
            intermediate_size=int(getattr(cfg, "intermediate_size", 0)) or None,
        )

    def _text_config(self, vlm_config):
        return vlm_config.text_config if hasattr(vlm_config, "text_config") else vlm_config

    def hidden_size_from_config(self, vlm_config) -> int:
        text_config = self._text_config(vlm_config)
        return int(getattr(text_config, "hidden_size", self.default_hidden_size))

    def _vlm_config_extra(self) -> dict:
        if self.default_attn_implementation is None:
            return {}
        return {"attn_implementation": deepcopy(self.default_attn_implementation)}

    def _hf_class_reference(self, cls) -> str:
        module = getattr(cls, "__module__", None)
        name = getattr(cls, "__name__", None)
        if module and name:
            return f"{module}.{name}"
        return str(cls)

    def build_vlm_config_dict(
        self,
        *,
        vlm_config,
        vlm_path: str,
        torch_dtype: torch.dtype,
        device: str,
        attn_implementation=None,
    ) -> dict:
        config_dict = {
            "backend": self.name,
            "model_class": self._hf_class_reference(self.model_class()),
            "vl_config": vlm_config,
            "processor_class": self._hf_class_reference(self.processor_class()),
            "processor_path": vlm_path,
            "device_map": device,
            "dtype": torch_dtype,
            "trust_remote_code": False,
        }
        config_dict.update(self._vlm_config_extra())
        if attn_implementation is not None:
            config_dict["attn_implementation"] = deepcopy(attn_implementation)
        return config_dict

    def build_action_flow_config_dict(
        self,
        *,
        vlm_config,
        vlm_path: str,
        torch_dtype: torch.dtype,
        device: str,
        prompt_path: str | None = None,
        action_dim: int = 32,
        action_horizon: int = 32,
        state_input_mode: str = "gen",
        understander_state_prompt_dims: int = 4,
        adarms_layout: str = "split_per_norm",
        generator_attention_layout: str = "match_understander",
        operators: Mapping[str, Any] | None = None,
        vlm_attn_implementation=None,
        vision_qkv_layout: str | None = None,
        flow_matching_loss_reduction: str | None = None,
        training_attention_execution: str | None = None,
        generator_hidden_size: int | None = None,
        generator_intermediate_size: int | None = None,
    ) -> dict:
        text_config = self._text_config(vlm_config)
        hidden_size = self.hidden_size_from_config(vlm_config)
        num_layers = int(getattr(text_config, "num_hidden_layers", self.default_num_layers))
        num_heads = int(getattr(text_config, "num_attention_heads", self.default_num_heads))
        default_kv = self.default_num_kv_heads if self.default_num_kv_heads is not None else num_heads
        num_kv_heads = int(getattr(text_config, "num_key_value_heads", default_kv))
        head_dim = int(getattr(text_config, "head_dim", hidden_size // num_heads))
        if num_heads * head_dim != hidden_size and not self.attention_projection_size_may_differ:
            raise ValueError(
                f"Invalid {self.name} hidden/head config: hidden_size={hidden_size}, "
                f"num_heads={num_heads}, head_dim={head_dim}"
            )
        dtype_name = "bfloat16" if torch_dtype == torch.bfloat16 else str(torch_dtype).replace("torch.", "")

        with temporary_prompt_path(prompt_path):
            resolved_prompt_path = os.environ.get(
                "PROMPT_PATH",
                str(REPO_ROOT / "scripts/configs/prompts/nothink_directional_cm_8img.py"),
            )

        return {
            "dtype": dtype_name,
            "model_type": "layerwise",
            "generator_core": "action_flow",
            "inject_rel_pose_generator": False,
            "prompt_path": resolved_prompt_path,
            "visual_memory": {"type": "native"},
            "understander_backend": self.name,
            "state_input_mode": normalize_state_input_mode(state_input_mode),
            "understander_state_prompt_dims": normalize_understander_state_prompt_dims(understander_state_prompt_dims),
            "operators": operators_to_dicts({
                **model_operator_spec("layerwise", "action_flow").default_operators(),
                **normalize_operators(
                    operators,
                    allowed=model_operator_spec("layerwise", "action_flow").supported,
                ),
            }),
            "vision_qkv_layout": vision_qkv_layout,
            "flow_matching_loss_reduction": flow_matching_loss_reduction,
            "training_attention_execution": training_attention_execution,
            "generator_attention_layout": normalize_generator_attention_layout(generator_attention_layout),
            "vlm_config": _without_architectures(
                self.build_vlm_config_dict(
                    vlm_config=vlm_config,
                    vlm_path=vlm_path,
                    torch_dtype=torch_dtype,
                    device=device,
                    attn_implementation=vlm_attn_implementation,
                )
            ),
            "dit_config": {
                "generator_cfg": {
                    "action_dim": int(action_dim),
                    "action_horizon": int(action_horizon),
                    "add_pos_embed": False,
                    "und_embedding_dim": hidden_size,
                    "diffusion_model_cfg": {
                        "attention_head_dim": head_dim,
                        "cross_attention_dim": hidden_size,
                        "dropout": 0.0,
                        "final_dropout": False,
                        "interleave_self_attention": False,
                        "norm_type": "layer_norm",
                        "num_attention_heads": num_heads,
                        "num_key_value_heads": num_kv_heads,
                        "num_layers": num_layers,
                        "output_dim": 1024,
                        "positional_embeddings": None,
                    },
                    "hidden_size": 1024,
                    "input_embedding_dim": hidden_size,
                    "max_action_dim": int(action_dim),
                    "max_state_dim": 64,
                    "model_dtype": dtype_name,
                    "state_input_mode": normalize_state_input_mode(state_input_mode),
                    "adarms_layout": normalize_adarms_layout(adarms_layout),
                    "generator_attention_layout": normalize_generator_attention_layout(generator_attention_layout),
                    "generator_hidden_size": generator_hidden_size,
                    "generator_intermediate_size": generator_intermediate_size,
                    "noise_beta_alpha": 1.5,
                    "noise_beta_beta": 1.0,
                    "noise_s": 0.999,
                    "num_inference_timesteps": 10,
                    "num_timestep_buckets": 1000,
                    "tune_diffusion_model": True,
                    "tune_projector": True,
                    "use_vlln": False,
                    "pi0_use_cfg": False,
                    "vl_self_attention_cfg": None,
                },
            },
        }


_BACKEND_REGISTRY = UNDERSTANDER_BACKEND_SPECS


def infer_understander_backend_name_from_hf_config(config) -> str:
    """Infer an Enactive VLM backend from a HuggingFace config object."""
    for backend_name, spec in _BACKEND_REGISTRY.items():
        nested_markers = spec.get("nested_config_markers", {})
        matches = []
        for path, expected in nested_markers.items():
            value = config
            for part in path.split("."):
                value = value.get(part) if isinstance(value, dict) else getattr(value, part, None)
            matches.append(value == expected)
        if matches and all(matches):
            return backend_name
    if isinstance(config, dict):
        model_type = config.get("model_type")
        architectures = config.get("architectures")
        config_name = None
    else:
        model_type = getattr(config, "model_type", None)
        architectures = getattr(config, "architectures", None)
        config_name = type(config).__name__
    candidates = [
        model_type,
        config_name,
    ]
    if isinstance(architectures, (list, tuple)):
        candidates.extend(str(item) for item in architectures)

    normalized = " ".join(str(item).lower().replace("-", "_") for item in candidates if item)
    for backend_name, spec in _BACKEND_REGISTRY.items():
        if any(marker in normalized for marker in spec["config_markers"]):
            return backend_name
    raise ValueError(
        "Could not infer VLM backend from HuggingFace config. "
        f"model_type={model_type!r}, "
        f"architectures={architectures!r}. Set understander_backend explicitly."
    )


def infer_understander_backend_name_from_path(path: str) -> str:
    config_path = Path(path).expanduser() / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            config_data = json.load(f)
        try:
            return infer_understander_backend_name_from_hf_config(config_data)
        except ValueError:
            pass
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    return infer_understander_backend_name_from_hf_config(config)


def build_understander_backend(name: str | None = None) -> VLMBackend:
    backend_name = normalize_understander_backend_name(name)
    if backend_name == "auto":
        # Runtime default. Export paths that have a source HF VLM should infer
        # the understander backend from the source config first.
        backend_name = "qwen3_vl"
    spec = _BACKEND_REGISTRY[backend_name]
    module = import_module(spec["module"])
    backend_cls = getattr(module, spec["class"])
    return backend_cls()
