"""Generator policy model."""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
import tree

from enactive.modeling.models.common.component_factory import build_component
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.model_catalog import model_stream_capabilities
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.generator.config import GeneratorConfig, CausalVideoActionGeneratorConfig
from enactive.modeling.models.generator.component_registry import register_generator_component_types
from enactive.modeling.models.generator.input_normalizer import (
    ACTION_KEY,
    GeneratorInputNormalizer,
    LOSS_KEY,
    UNDERSTANDER_FEATURE_KEY,
    validate_generator_inputs,
    validate_generator_outputs,
)
from enactive.core.checkpoint.loading import validate_checkpoint_loading_info
from enactive.modeling.models.generator.runtime import (
    build_generator_policy_inputs,
    configure_generator_policy_input_runtime,
    decode_generator_policy_actions,
    infer_generator_policy,
)
from enactive.core.config.precision import normalize_precision
from enactive.core.common.dtype import coerce_torch_dtype
from enactive.core.config.precision import normalize_parameter_precision_overrides


from enactive.core.common.dtype import resolve_torch_dtype as _resolve_dtype

# Default Wan2.1 weight bundle layout under
# ``$GENERATOR_MODELS/Wan2.1-I2V-14B-480P/``. Used to inject local paths into
# DROID generator's null ``pretrained_path`` fields so
# ``CausalVideoActionGenerator.__init__`` finds them via ``os.path.exists()`` and skips the
# default ``hf_hub_download`` fallback (which fails offline / behind GFW).
_DEFAULT_WAN21_BUNDLE_FILES = {
    "diffusion_model_pretrained_path": "",  # directory, not single file
    "vae_pretrained_path": "Wan2.1_VAE.pth",
    "text_encoder_pretrained_path": "models_t5_umt5-xxl-enc-bf16.pth",
    "image_encoder_pretrained_path": "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
}

_GENERATOR_WAN21_BUNDLE_ENV = "GENERATOR_WAN21_BUNDLE"


def _resolve_wan21_bundle() -> str | None:
    """Locate the local Wan2.1-I2V-14B-480P weights directory.

    Resolution order:

    1. ``$GENERATOR_WAN21_BUNDLE`` (explicit override)
    2. ``$GENERATOR_MODELS/Wan2.1-I2V-14B-480P``
    3. ``./checkpoints/Wan2.1-I2V-14B-480P`` (matches generator README default)

    Returns ``None`` if none of the candidates exist; caller falls back to
    ``hf_hub_download`` (which is the upstream behavior).
    """

    candidates: list[str] = []
    if env_path := os.environ.get(_GENERATOR_WAN21_BUNDLE_ENV):
        candidates.append(env_path)
    if models_root := os.environ.get("GENERATOR_MODELS"):
        candidates.append(os.path.join(models_root, "Wan2.1-I2V-14B-480P"))
    candidates.append(os.path.join("checkpoints", "Wan2.1-I2V-14B-480P"))
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return None


def _inject_local_pretrained_paths(generator_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a private build spec with prior paths filled for matching Wan2.1 components."""

    cfg = deepcopy(generator_cfg)
    bundle = _resolve_wan21_bundle()
    inner = cfg.get("config")
    if bundle is None or not isinstance(inner, dict):
        return cfg

    dm_cfg = inner.get("diffusion_model_cfg")
    if isinstance(dm_cfg, dict) and dm_cfg.get("diffusion_model_pretrained_repo") == "Wan-AI/Wan2.1-I2V-14B-480P":
        if dm_cfg.get("diffusion_model_pretrained_path") in (None, ""):
            dm_cfg["diffusion_model_pretrained_path"] = bundle

    for key in ("vae_pretrained_path", "text_encoder_pretrained_path", "image_encoder_pretrained_path"):
        sub_key = key.replace("_pretrained_path", "_cfg")
        sub_cfg = inner.get(sub_key)
        if isinstance(sub_cfg, dict) and sub_cfg.get(key) in (None, ""):
            if key == "vae_pretrained_path" and sub_cfg.get("component_type") != "wan_video_vae":
                continue
            if key == "text_encoder_pretrained_path" and sub_cfg.get("dim", 4096) != 4096:
                continue
            if key == "image_encoder_pretrained_path" and sub_cfg.get("clip_arch", "vit_h_14") != "vit_h_14":
                continue
            filename = _DEFAULT_WAN21_BUNDLE_FILES[key]
            if filename:
                local_path = os.path.join(bundle, filename)
                if os.path.exists(local_path):
                    sub_cfg[key] = local_path

    return cfg


class GeneratorModel(EnactiveBase):
    """Generator model integrated through the common policy contract.

    Inherits :class:`EnactiveBase` so Generator shares gradient-checkpointing,
    checkpoint serialisation, and ``resolve_action_dim`` with LayerwiseModel / ConditionedModel.
    """

    config_class = GeneratorConfig
    model_ready_training_samples = True
    training_input_strategy = "model_ready"
    training_requires_processor = False
    supports_gradient_checkpointing = True
    base_model_prefix = "generator"
    stream_capabilities = model_stream_capabilities("generator")
    checkpoint_missing_key_allowlist: tuple[str, ...] = ()
    checkpoint_unexpected_key_allowlist: tuple[str, ...] = ()
    # The imported Wan attention/encoder path owns BF16 kernels today. Keep
    # the public runtime precision contract honest instead of silently running
    # FP32/FP16 requests through a hard-coded BF16 implementation.
    supported_compute_precisions = frozenset({"bf16"})

    @classmethod
    def prepare_training_load_config(cls, path, model_args, *, action_horizon=None):
        config = super().prepare_training_load_config(path, model_args, action_horizon=action_horizon)
        template = getattr(model_args, "generator_init_config", None)
        if template is not None:
            from enactive.core.checkpoint.training_init import check_checkpoint_field
            from enactive.modeling.models.generator.composition import generator_template_structure

            check_checkpoint_field(generator_template_structure(template), config.to_dict(), "generator_init_config")
        return config

    def validate_compute_precision(self, compute_precision: str) -> None:
        resolved = normalize_precision(compute_precision)
        if resolved not in self.supported_compute_precisions:
            raise ValueError(
                "Generator currently supports only BF16 compute because its Wan "
                "generator owns BF16 attention/encoder kernels; requested "
                f"runtime.compute_precision={resolved!r}"
            )

    @classmethod
    def export_init_checkpoint(cls, **kwargs: Any) -> str:
        from enactive.modeling.models.generator.init_export import export_generator_init

        return export_generator_init(**kwargs)

    @classmethod
    def prepare_init_export_contract(
        cls,
        model_args: Any,
        data_args: Any,
        *,
        action_dim: int,
        action_horizon: int,
        torch_dtype: torch.dtype,
        runtime_args=None,
    ) -> tuple[dict, dict]:
        del data_args
        from enactive.modeling.models.generator.init_export import retarget_generator_init_config

        init_config = retarget_generator_init_config(
            model_args.generator_init_config,
            action_dim=action_dim,
            action_horizon=action_horizon,
            embodiment_tag=getattr(model_args, "embodiment_tag", None),
        )
        overrides = normalize_parameter_precision_overrides(
            getattr(runtime_args, "parameter_precision_overrides", None)
        )
        torch_dtype = coerce_torch_dtype(overrides.get("generator"), default=torch_dtype)
        return {
            "init_config": init_config,
            "tokenizer_path": model_args.generator_tokenizer_path,
            "wan22_dir": model_args.generator_wan22_dir,
            "text_encoder_path": getattr(model_args, "generator_text_encoder_path", None),
            "image_encoder_path": getattr(model_args, "generator_image_encoder_path", None),
            "skip_weights": bool(model_args.generator_skip_weights),
            "torch_dtype": torch_dtype,
            "max_shard_size": model_args.init_export_max_shard_size,
            "verify": False,
        }, {
            "expected_config_values": {"action_horizon": int(action_horizon)},
        }

    def __init__(self, config: GeneratorConfig, *, _skip_component_loading: bool = False) -> None:
        if config.action_horizon is None or int(config.action_horizon) <= 0:
            raise ValueError(
                "Generator checkpoint config must record a positive action_horizon; "
                "re-export the checkpoint from a Data YAML"
            )
        # Skip EnactiveBase._init_understander: Generator creates its own
        # understander/generator from package-neutral component specs.
        super().__init__(config)
        self.config = config
        self.compute_dtype = _resolve_dtype(config.compute_dtype)
        if not isinstance(config.understander_cfg, dict):
            raise TypeError("GeneratorConfig.understander_cfg must be a component spec")
        if not isinstance(config.generator_cfg, dict):
            raise TypeError("GeneratorConfig.generator_cfg must be a component spec")
        if _skip_component_loading:
            generator_spec = deepcopy(config.generator_cfg)
            inner = generator_spec.get("config")
            if isinstance(inner, dict):
                inner["skip_component_loading"] = True
            else:
                generator_spec["skip_component_loading"] = True
        else:
            generator_spec = _inject_local_pretrained_paths(config.generator_cfg)
        register_generator_component_types()
        self.understander = build_component(deepcopy(config.understander_cfg))
        self.generator = build_component(generator_spec)
        self.config.generator_cfg["config"]["prior_initialized_modules"] = list(
            self.generator.config.prior_initialized_modules
        )
        self._ensure_stream_modules()
        self.action_horizon = int(config.action_horizon)
        self.action_dim = int(config.action_dim)
        diffusion_model = self.generator.model
        if int(diffusion_model.action_dim) != self.action_dim:
            raise ValueError(
                "Generator action_dim must match diffusion_model_cfg.action_dim; "
                f"got {self.action_dim} and {diffusion_model.action_dim}"
            )
        self.input_normalizer = GeneratorInputNormalizer(
            prompt_path=getattr(config, "prompt_path", None),
            tokenizer_path=getattr(config, "tokenizer_path", None),
            embodiment=getattr(config, "embodiment_tag", None),
            action_horizon=self.action_horizon,
            max_action_dim=self.action_dim or 32,
            max_state_dim=int(diffusion_model.max_state_dim),
            max_length=int(diffusion_model.text_len),
        )
        setattr(self.generator, "input_normalizer", self.input_normalizer)

    # ------------------------------------------------------------------ load
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args: Any,
        **kwargs: Any,
    ) -> Any:
        """Load a Generator-family embodied-policy checkpoint.

        ``config.json`` uses the shared embodied-policy schema and the weights
        live under ``understander.*`` and ``generator.*``.
        """

        requested_loading_info = bool(kwargs.pop("output_loading_info", False))
        skip_component_loading = kwargs.pop("_skip_component_loading", True)
        if skip_component_loading is not True:
            raise ValueError("Generator full-checkpoint loading requires _skip_component_loading=True")

        # Delegate downloading, config overrides, dtype/device placement, and
        # shard-at-a-time loading to Transformers. The previous implementation
        # accumulated every safetensors shard in one Python dict and discarded
        # all standard from_pretrained kwargs.
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            output_loading_info=True,
            _skip_component_loading=True,
            **kwargs,
        )
        validate_checkpoint_loading_info(
            loading_info,
            model_name="Generator",
            allowed_missing_patterns=cls.checkpoint_missing_key_allowlist,
            allowed_unexpected_patterns=cls.checkpoint_unexpected_key_allowlist,
        )

        # Keep the serialized path portable while pointing the lazy tokenizer
        # loader at the checkpoint directory for local checkpoints.
        checkpoint_path = os.fspath(pretrained_model_name_or_path)
        tokenizer_path = str(getattr(model.config, "tokenizer_path", ".") or ".")
        if os.path.isdir(checkpoint_path) and not os.path.isabs(tokenizer_path):
            model.input_normalizer.tokenizer_path = os.path.normpath(os.path.join(checkpoint_path, tokenizer_path))

        if requested_loading_info:
            return model, loading_info
        return model

    # ----------------------------------------------------------------- forward
    def forward(self, **inputs: Any) -> BatchFeature:
        return self._run_generator(inputs, method="__call__", is_training=True)

    @torch.no_grad()
    def get_action(
        self,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        payload = dict(inputs or {})
        payload.update(kwargs)
        return self._run_generator(payload, method="get_action", is_training=False)

    def lazy_joint_video_action(
        self,
        inputs: dict[str, Any],
        latent_video: torch.Tensor | None = None,
    ) -> BatchFeature:
        return self._run_generator(
            inputs, method="lazy_joint_video_action", is_training=False, latent_video=latent_video
        )

    def _run_generator(
        self,
        inputs: dict[str, Any],
        *,
        method: str,
        is_training: bool,
        **method_kwargs: Any,
    ) -> BatchFeature:
        understander_inputs, generator_inputs = self.prepare_input(inputs)
        understander_outputs = self.understander(understander_inputs)
        if method == "__call__":
            generator_outputs = self.generator(understander_outputs, generator_inputs)
        else:
            fn = getattr(self.generator, method)
            generator_outputs = fn(understander_outputs, generator_inputs, **method_kwargs)
        if not is_training:
            validate_generator_outputs(
                generator_outputs,
                understander_outputs,
                action_horizon=self.action_horizon,
                action_dim=self.action_dim,
                is_training=is_training,
            )
        return generator_outputs

    def prepare_input(self, inputs: dict[str, Any]) -> tuple[BatchFeature, BatchFeature]:
        from enactive.core.common.image_processing import move_image_tree_to_device

        inputs = {
            key: move_image_tree_to_device(value, self.device)
            if key in {"images", "generator_images", "video"} or key.startswith("video.")
            else value
            for key, value in inputs.items()
        }
        inputs = self.input_normalizer.normalize(inputs)
        validate_generator_inputs(
            inputs,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
        )
        understander_inputs = self.understander.prepare_input(inputs)
        generator_inputs = self.generator.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            if not isinstance(x, torch.Tensor):
                return x
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.generator.dtype)
            return x.to(self.device)

        understander_inputs = tree.map_structure(to_device_with_maybe_dtype, understander_inputs)
        generator_inputs = tree.map_structure(to_device_with_maybe_dtype, generator_inputs)
        return understander_inputs, generator_inputs

    def post_initialize(self) -> None:
        if hasattr(self.generator, "post_initialize"):
            self.generator.post_initialize()

    def configure_training(self, policy: ModelTrainingPolicy) -> None:
        if policy.use_understander_lora:
            raise ValueError("Generator does not support understander LoRA")
        if not policy.tune_generator and str(policy.train_architecture).lower() == "lora":
            raise ValueError("Generator train_architecture='lora' requires tune_generator=true")

        self.understander.requires_grad_(bool(policy.tune_understander))
        self.generator.configure_training_architecture(policy.train_architecture)
        if not policy.tune_generator:
            self.generator.requires_grad_(False)

        generator_cfg = self.config.generator_cfg
        if isinstance(generator_cfg, dict):
            inner = generator_cfg.get("config")
            target = inner if isinstance(inner, dict) else generator_cfg
            target["train_architecture"] = str(policy.train_architecture).strip().lower()
            target["defer_lora_injection"] = False

        use_checkpointing = bool(policy.use_gradient_checkpointing and policy.gradient_checkpointing_generator)
        self.generator.use_gradient_checkpointing = use_checkpointing
        self.generator.config.use_gradient_checkpointing = use_checkpointing
        if isinstance(generator_cfg, dict):
            target["use_gradient_checkpointing"] = use_checkpointing
        diffusion_model = getattr(self.generator, "model", None)
        if diffusion_model is not None and hasattr(diffusion_model, "use_gradient_checkpointing"):
            diffusion_model.use_gradient_checkpointing = use_checkpointing
        self.train()
        self.generator.text_encoder.requires_grad_(False)
        self.generator.image_encoder.requires_grad_(False)
        self.generator.vae.requires_grad_(False)
        self.generator.set_frozen_modules_to_eval_mode()

    def resolve_action_dim(self) -> int:
        return int(self.action_dim)

    def configure_action_data(self, **kwargs) -> None:
        super().configure_action_data(**kwargs)
        self.input_normalizer.configure(
            prompt_path=self.config.prompt_path,
            tokenizer_path=kwargs.get("tokenizer_path"),
            embodiment=kwargs.get("embodiment"),
        )

    def configure_policy_input_runtime(
        self,
        *,
        checkpoint,
        manifest: dict[str, Any],
        num_inference_steps: int,
    ) -> dict[str, Any]:
        return configure_generator_policy_input_runtime(
            self,
            checkpoint=checkpoint,
            manifest=manifest,
            num_inference_steps=num_inference_steps,
        )

    def build_policy_inputs(
        self,
        *,
        instruction: str,
        rgb_views,
        proprio_state,
        device: torch.device,
    ) -> dict[str, Any]:
        return build_generator_policy_inputs(
            self,
            instruction=instruction,
            rgb_views=rgb_views,
            proprio_state=proprio_state,
            device=device,
        )

    def infer_policy(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return infer_generator_policy(self, inputs)

    def decode_policy_actions(
        self,
        output: dict[str, Any],
        *,
        proprio_state,
    ) -> np.ndarray:
        return decode_generator_policy_actions(
            self,
            output,
            proprio_state=proprio_state,
        )


__all__ = [
    "ACTION_KEY",
    "GeneratorModel",
    "LOSS_KEY",
    "UNDERSTANDER_FEATURE_KEY",
    "CausalVideoActionGeneratorConfig",
]
