"""Video/action execution for the shared layerwise policy host.

The video/action flow core treats action tokens as a first-class modality in the MoT
generation stream; vision + action are jointly denoised by `self.generator`.

Training batch contract (keyword arguments accepted by forward):
    video_latents  [B, 48, T_lat, H_lat, W_lat]  normalized Wan VAE latents
    actions        [B, action_horizon, action_dim]  raw ground-truth actions
    input_ids      [L] or [B, L]                  Qwen2 tokenized prompt ids
    condition_frame_mask  [B, T_lat]  (optional)  1.0 = conditioning (clean) frame

Inference (get_action) inputs dict:
    vision_latents   [1, 48, T_lat, H_lat, W_lat]  conditioning video as latents
    input_ids        [L]                            tokenized prompt
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.models.common.generator_attention import (
    normalize_generator_attention_layout,
    normalize_generator_visibility_mode,
)
from enactive.modeling.models.layerwise.execution import LayerwiseExecution
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.modeling.models.common.registry import infer_model_type_from_path
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.video_action_flow.config import (
    EMBODIMENT_TO_DOMAIN_ID,
    EMBODIMENT_TO_RAW_ACTION_DIM,
    VideoActionFlowConfig,
    training_action_config_from_args,
)
from enactive.modeling.models.layerwise.video_action_flow.checkpoint import (
    config_kwargs_from_json,
    load_safetensors_state_dict,
    log_load_result,
)
from enactive.modeling.models.layerwise.video_action_flow.mot import build_mot_from_config
from enactive.modeling.models.layerwise.video_action_flow.runtime import (
    TrainingBatchAdapter,
    build_mot_understander_condition,
    generate_mot_policy_action,
    run_mot_forward,
    prepare_mot_lm_labels,
)
from enactive.modeling.components.visual_memory import normalize_visual_memory_config, resolve_visual_memory_type
from enactive.modeling.components.vlm.qwen3_vl import qwen3vl_key_to_understander


from enactive.core.common.dtype import resolve_torch_dtype as _resolve_dtype

def _checkpoint_parameter_dtype(
    config: VideoActionFlowConfig,
    state_dict: dict[str, torch.Tensor],
    *,
    fallback: torch.dtype,
) -> torch.dtype:
    """Resolve ``torch_dtype='auto'`` from checkpoint data, never compute config."""

    # A freshly constructed ``PretrainedConfig`` reports torch.float32 even
    # when an older checkpoint omitted its dtype marker. The weight tensors are
    # therefore authoritative whenever they provide a floating dtype.
    for name in sorted(state_dict):
        value = state_dict[name]
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.dtype
    serialized = getattr(config, "dtype", None)
    if isinstance(serialized, torch.dtype):
        return serialized
    if serialized is not None:
        name = str(serialized).strip().lower().removeprefix("torch.")
        if name and name not in {"auto", "none"}:
            try:
                return _resolve_dtype(name)
            except ValueError:
                pass
    return fallback


def _freeze_disabled_vlm_vision(understander) -> None:
    """Keep only decoder/head parameters active for a text-only native VLM."""
    native_vlm = getattr(understander, "vlm_model", None)
    if native_vlm is None:
        return
    text_parameters = {
        id(parameter)
        for module in (understander.decoder_adapter.und_model, understander.lm_head)
        for parameter in module.parameters()
    }
    for parameter in native_vlm.parameters():
        if id(parameter) not in text_parameters:
            parameter.requires_grad_(False)


class VideoActionFlowCore(LayerwiseExecution):
    """Packed video/action execution for the shared layerwise host.

    Static hooks receive the policy host; all trainable streams and the frozen
    codec are registered directly on that host, never on this component.
    """

    generator_core = "video_action_flow"
    config_class = VideoActionFlowConfig

    @staticmethod
    def shape_invariant_checkpoint_contract(self, config: object | None = None) -> dict[str, object]:
        source = self.config if config is None else config
        if isinstance(source, dict):
            execution = source.get("training_attention_execution")
        else:
            execution = source.training_attention_execution
        return {"training_attention_execution": normalize_training_attention_execution(execution)}

    @classmethod
    def export_init_checkpoint(cls, **kwargs: Any) -> str:
        from enactive.modeling.models.layerwise.video_action_flow.init_export import export_init

        return export_init(**kwargs)

    @classmethod
    def prepare_training_load_config(
        cls,
        path: str,
        model_args: Any,
        *,
        action_horizon: int | None = None,
    ) -> VideoActionFlowConfig:
        cls.config_class.validate_generator_overrides(model_args)
        config = cls.config_class.from_pretrained(path)
        for name, dimension in (("generator_hidden_size", "hidden_size"), ("generator_intermediate_size", "intermediate_size")):
            requested = getattr(model_args, name, None)
            current = config.transformer_cfg.get(dimension)
            if requested is not None and int(requested) != current:
                raise ValueError(
                    f"{name} is checkpoint-owned: checkpoint={current}, requested={requested}. "
                    "Export a new initialization checkpoint to change generator dimensions."
                )
        requested_vit = getattr(model_args, "understander_vit_enabled", None)
        if requested_vit is not None and bool(requested_vit) != config.understander_vit_enabled:
            raise ValueError(
                "understander_vit_enabled is checkpoint-owned: "
                f"checkpoint={config.understander_vit_enabled}, requested={requested_vit}. "
                "Export a new initialization checkpoint to change the vision tower."
            )
        cls.apply_training_action_horizon_contract(
            config,
            action_horizon=action_horizon,
        )
        requested_layout = getattr(model_args, "generator_attention_layout", None)
        if requested_layout is not None:
            config.generator_attention_layout = normalize_generator_attention_layout(
                requested_layout,
                default=config.generator_attention_layout,
            )
        requested_visibility = getattr(model_args, "generator_visibility_mode", None)
        if requested_visibility is not None:
            config.generator_visibility_mode = normalize_generator_visibility_mode(
                requested_visibility,
                default=config.generator_visibility_mode,
            )
        config.apply_operators_override(getattr(model_args, "operators", None))
        requested_execution = getattr(model_args, "training_attention_execution", None)
        if requested_execution is not None:
            config.training_attention_execution = normalize_training_attention_execution(requested_execution)
        return config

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
        cls.config_class.validate_generator_overrides(model_args)
        requested_operators = normalize_operators(
            getattr(model_args, "operators", None),
            allowed=("mot_attention",),
        )
        vit_enabled = model_args.understander_vit_enabled
        if vit_enabled is None and not model_args.source_checkpoint:
            vit_enabled = bool(model_args.vlm_path)
        execution = getattr(model_args, "training_attention_execution", None)
        expected_execution = {}
        if execution is not None or not model_args.source_checkpoint:
            expected_execution["training_attention_execution"] = normalize_training_attention_execution(execution)
        return {
            "vlm_path": None if model_args.source_checkpoint else model_args.vlm_path,
            "source_checkpoint": model_args.source_checkpoint,
            "vae_path": model_args.vae_path,
            "source_checkpoint_path": model_args.source_checkpoint_path,
            "understander_vit_enabled": vit_enabled,
            "understander_type": model_args.understander_backend or "auto",
            "generator_init": model_args.generator_init,
            "generator_hidden_size": getattr(model_args, "generator_hidden_size", None),
            "generator_intermediate_size": getattr(model_args, "generator_intermediate_size", None),
            "action_dim": int(action_dim),
            "action_horizon": int(action_horizon),
            "state_input_mode": model_args.state_input_mode,
            "generator_memory": model_args.generator_memory,
            "generator_attention_layout": model_args.generator_attention_layout,
            "generator_visibility_mode": model_args.generator_visibility_mode,
            "training_attention_execution": execution,
            "generator_vision_frames_per_block": model_args.generator_vision_frames_per_block,
            "generator_action_tokens_per_block": model_args.generator_action_tokens_per_block,
            "operators": operators_to_dicts(requested_operators) if requested_operators else None,
            **training_action_config_from_args(model_args),
            "compute_dtype": model_args.compute_dtype,
            "torch_dtype": torch_dtype,
            "parameter_precision_overrides": getattr(runtime_args, "parameter_precision_overrides", None),
            "max_shard_size": model_args.init_export_max_shard_size,
            "verify": False,
        }, {
            "legacy_config_defaults": {"training_attention_execution": "split"},
            "expected_config_values": {
                "action_horizon": int(action_horizon),
                **expected_execution,
                **{
                    f"operators.{name}": selection.to_dict()
                    for name, selection in requested_operators.items()
                },
            },
        }

    @staticmethod
    def initialize(
        self,
        config: VideoActionFlowConfig,
        *,
        _skip_component_loading: bool = False,
    ) -> None:
        self.config = config

        self.compute_dtype = _resolve_dtype(config.compute_dtype)
        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.domain_name = config.domain_name
        self.domain_id = EMBODIMENT_TO_DOMAIN_ID.get(config.domain_name, 2)
        self.raw_action_dim = EMBODIMENT_TO_RAW_ACTION_DIM.get(config.domain_name, config.action_dim)
        # Explicit switch for the omni understander ViT path. Older checkpoints
        # infer the same value from vision_encoder_cfg/image_pad_token_id.
        self.understander_vit_enabled = bool(getattr(config, "understander_vit_enabled", False))
        self.image_pad_token_id = config.image_pad_token_id if self.understander_vit_enabled else None

        transformer_kwargs = self._transformer_kwargs(config)
        vision_encoder_cfg = transformer_kwargs.get("vision_encoder_cfg") if self.understander_vit_enabled else None
        understander_type = config.understander_backend or "qwen3"
        self.understander, self.generator = build_mot_from_config(
            transformer_kwargs,
            image_pad_token_id=self.image_pad_token_id,
            vision_encoder_cfg=vision_encoder_cfg,
            text_understander_type=understander_type,
            vlm_config=config.vlm_config or None,
            understander_backend=config.understander_backend,
        )
        self.understander.vit_enabled = self.understander_vit_enabled
        self.generator.configure_generator_memory(config.generator_memory)
        if self.understander.decoder_adapter is not None:
            self.understander_runtime = self.understander.runtime
        if not self.understander_vit_enabled:
            _freeze_disabled_vlm_vision(self.understander)
        self.config.visual_memory = normalize_visual_memory_config(getattr(config, "visual_memory", None))
        self._und_hidden_size = int(self.understander.config.hidden_size)
        self.set_visual_memory_config(self.config.visual_memory)
        self.set_geometry_memory_config(getattr(config, "geometry_memory", None))
        self.set_cognitive_map_config(getattr(config, "cognitive_map", None))
        self.generator.discrete_action_classifier = None
        self._target_dtype = self.compute_dtype
        self.set_discrete_action_classifier_config(getattr(config, "discrete_action_classifier", None))

        self.vae = self._build_vae(config)
        self.tokenizer = None
        self._vae_latents_mean: torch.Tensor | None = None
        self._vae_latents_inv_std: torch.Tensor | None = None

        if not _skip_component_loading:
            self._load_components()

    @staticmethod
    def apply_training_overrides(self, model_args: Any) -> None:
        """Apply Video/action flow-owned architecture/runtime checks before common training."""
        from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config

        requested = getattr(model_args, "generator_memory", None)
        if requested is not None and normalize_generator_memory_config(requested) != self.config.generator_memory:
            raise ValueError("generator_memory is checkpoint-owned; export a new initialization checkpoint to change it")
        requested_visibility = getattr(model_args, "generator_visibility_mode", None)
        if requested_visibility is not None:
            self.config.generator_visibility_mode = normalize_generator_visibility_mode(
                requested_visibility,
                default=self.config.generator_visibility_mode,
            )
        if model_args.generator_vision_frames_per_block is not None:
            self.config.generator_vision_frames_per_block = int(model_args.generator_vision_frames_per_block)
        action_tokens_per_block = model_args.generator_action_tokens_per_block
        if action_tokens_per_block is not None:
            self.config.generator_action_tokens_per_block = int(action_tokens_per_block)
        if not any(
            getattr(model_args, key, None) is not None
            for key in ("latent_action", "action_factorization")
        ):
            return

        action_config = training_action_config_from_args(model_args)
        self.config.set_action_config(**{
            name: getattr(self.config, name) if value is None else value
            for name, value in action_config.items()
        })
        latent_cfg = self.config.latent_action
        factor_cfg = self.config.action_factorization
        if bool(latent_cfg.get("enabled", False)):
            if not bool(getattr(self.generator, "latent_action_enabled", False)):
                raise ValueError(
                    "latent_action.enabled=true requires a Video/action flow init checkpoint exported "
                    "with latent-action heads"
                )
            expected = int(latent_cfg.get("dim", 64))
            found = int(getattr(self.generator, "latent_action_dim", -1))
            if found != expected:
                raise ValueError(
                    "Video/action flow checkpoint latent_action_dim mismatch: "
                    f"checkpoint={found}, yaml={expected}"
                )
        if bool(factor_cfg.get("enabled", False)):
            if not bool(getattr(self.generator, "action_factorization_enabled", False)):
                raise ValueError(
                    "action_factorization=true requires a Video/action flow init checkpoint exported "
                    "with factorized action heads"
                )
            expected_dims = {
                "mobility_action_dim": factor_cfg["mobility_dim"],
                "manipulation_action_dim": factor_cfg["manipulation_dim"],
            }
            for attr, expected in expected_dims.items():
                found = int(getattr(self.generator, attr, -1))
                if found != expected:
                    raise ValueError(
                        f"Video/action flow checkpoint {attr} mismatch: checkpoint={found}, yaml={expected}"
                    )

    @staticmethod
    def _update_generator_config(self, values: dict[str, Any]) -> None:
        from enactive.modeling.models.common.state_input import normalize_state_input_mode, uses_gen_state

        if "state_input_mode" in values:
            mode = normalize_state_input_mode(values["state_input_mode"])
            if uses_gen_state(mode) != (self.generator.state_proj is not None):
                raise ValueError("Changing the generator state route requires a new initialization checkpoint")
        for name, value in values.items():
            setattr(self.generator.config, name, value)

    # -------------------------------------------------------------------------
    # Optional component loading (VAE + tokenizer)
    # -------------------------------------------------------------------------

    @staticmethod
    def _transformer_kwargs(config: VideoActionFlowConfig) -> dict[str, Any]:
        transformer_kwargs = dict(config.transformer_cfg or {})
        vae_channels = dict(config.vae_config or {}).get("z_dim")
        if vae_channels is not None:
            latent_channels = int(transformer_kwargs.setdefault("latent_channel", int(vae_channels)))
            if latent_channels != int(vae_channels):
                raise ValueError(
                    "transformer_cfg.latent_channel must match vae_config.z_dim: "
                    f"transformer={latent_channels}, vae={vae_channels}"
                )
            patch_size = int(transformer_kwargs.get("latent_patch_size", 2))
            expected_patch_dim = latent_channels * patch_size * patch_size
            patch_dim = int(transformer_kwargs.setdefault("patch_latent_dim", expected_patch_dim))
            if patch_dim != expected_patch_dim:
                raise ValueError(
                    "transformer_cfg.patch_latent_dim must equal latent_channel * latent_patch_size**2: "
                    f"expected={expected_patch_dim}, configured={patch_dim}"
                )
        transformer_kwargs["action_gen"] = True
        transformer_kwargs["state_input_mode"] = config.state_input_mode
        transformer_kwargs["max_state_dim"] = config.max_state_dim
        transformer_kwargs.setdefault("action_dim", config.action_dim)
        transformer_kwargs["operators"] = dict(config.operators)
        transformer_kwargs["training_attention_execution"] = config.training_attention_execution
        latent_cfg = config.latent_action
        factor_cfg = config.action_factorization
        if latent_cfg["enabled"]:
            transformer_kwargs["latent_action_enabled"] = True
            transformer_kwargs["latent_action_dim"] = latent_cfg["dim"]
        if factor_cfg["enabled"]:
            transformer_kwargs["action_factorization_enabled"] = True
            transformer_kwargs["mobility_action_dim"] = factor_cfg["mobility_dim"]
            transformer_kwargs["manipulation_action_dim"] = factor_cfg["manipulation_dim"]
        if bool(getattr(config, "understander_vit_enabled", False)) and config.image_pad_token_id is not None:
            transformer_kwargs["image_pad_token_id"] = config.image_pad_token_id
        else:
            transformer_kwargs.pop("vision_encoder_cfg", None)
        return transformer_kwargs

    @staticmethod
    def _build_vae(config: VideoActionFlowConfig) -> nn.Module:
        if not config.vae_config:
            raise ValueError(
                "VideoActionFlowConfig.vae_config is required. Embodied-policy checkpoints must "
                "contain VAE architecture config and vae.* weights."
            )
        from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

        vae = AutoencoderKLWan.from_config(dict(config.vae_config))
        vae.requires_grad_(False)
        return vae

    @staticmethod
    def _refresh_vae_norm_stats(self) -> None:
        vae = getattr(self, "vae", None)
        vae_cfg = getattr(vae, "config", None)
        if vae_cfg is None:
            self._vae_latents_mean = None
            self._vae_latents_inv_std = None
            return
        self._vae_latents_mean = torch.tensor(vae_cfg.latents_mean)
        self._vae_latents_inv_std = 1.0 / torch.tensor(vae_cfg.latents_std)

    @staticmethod
    def _freeze_vae(self) -> None:
        if self.vae is not None:
            self.vae.requires_grad_(False)
            self.vae.eval()

    @staticmethod
    def _load_components(self) -> None:
        """Load non-weight components after state_dict restoration."""
        self._freeze_vae()
        self._refresh_vae_norm_stats()

        if self.config.text_tokenizer_path:
            from transformers import AutoTokenizer

            # Resolve a relative tokenizer path against the checkpoint dir; skip
            # silently when offline or when it is a not-yet-cached HF model id.
            tok_path = Path(self.config.text_tokenizer_path)
            if not tok_path.is_absolute():
                ckpt_path = getattr(self.config, "_name_or_path", None)
                if ckpt_path:
                    tok_path = Path(ckpt_path) / tok_path
            if tok_path.is_dir():
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(tok_path), trust_remote_code=True
                )

    # -------------------------------------------------------------------------
    # Custom from_pretrained (safetensors checkpoint)
    # -------------------------------------------------------------------------

    @classmethod
    def load_checkpoint(
        cls,
        model_class,
        pretrained_model_name_or_path: str,
        *,
        vlm_pretrained_path: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load a LayerwiseModel from a checkpoint directory.

        Expects config.json with model_type="layerwise" and generator_core="video_action_flow" plus model.safetensors
        [.index.json] with keys under "understander.*" / "generator.*" / "vae.*".

        Optional ``vlm_pretrained_path`` (omni / ViT variant only): initialise the
        understander und pathway + ViT from a Qwen3VL checkpoint. Key mapping:
            model.embed_tokens.* / model.norm.*  → embed_tokens.* / norm.*
            model.layers.{i}.self_attn.{q,k,v,o}_proj.* → understander layers
            model.layers.{i}.{mlp,*_layernorm}.* → layers.{i}.*
            lm_head.*                            → lm_head.*
            visual.*                             → vision_encoder.*
        """
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.core.checkpoint.loading import validate_checkpoint_loading_info

        supplied_config = kwargs.pop("config", None)
        requested_loading_info = bool(kwargs.pop("output_loading_info", False))
        if bool(kwargs.pop("ignore_mismatched_sizes", False)):
            raise ValueError(
                "Full policy checkpoints require an exact tensor restore; "
                "ignore_mismatched_sizes=True is not supported"
            )
        requested_dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", None))
        device_map = kwargs.pop("device_map", None)
        if device_map is not None:
            raise NotImplementedError(
                "LayerwiseModel's strict checkpoint loader does not implement device_map"
            )
        if kwargs:
            raise TypeError(
                "Unsupported LayerwiseModel.from_pretrained keyword argument(s): "
                f"{sorted(kwargs)}"
            )

        ckpt_dir = Path(pretrained_model_name_or_path).expanduser()
        if ckpt_dir.is_file():
            ckpt_dir = ckpt_dir.parent
        validate_loadable_policy_checkpoint(ckpt_dir)
        if infer_model_type_from_path(str(ckpt_dir)) != "layerwise":
            raise ValueError(
                "LayerwiseModel.from_pretrained expects model_type='layerwise' in config.json."
            )
        config = supplied_config or VideoActionFlowConfig(**config_kwargs_from_json(ckpt_dir))
        config._name_or_path = str(ckpt_dir)
        model = model_class(config, _skip_component_loading=True)
        state_dict = load_safetensors_state_dict(ckpt_dir)
        # HF safetensors saves one tensor for tied embeddings/output heads.
        # Restore only aliases declared by this constructed architecture, while
        # retaining strict missing-key validation for genuinely absent weights.
        tied_names: dict[int, list[str]] = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            tied_names.setdefault(id(parameter), []).append(name)
        for names in tied_names.values():
            saved = next((state_dict[name] for name in names if name in state_dict), None)
            if saved is not None:
                for name in names:
                    state_dict.setdefault(name, saved)
        if requested_dtype is None or (
            isinstance(requested_dtype, str) and requested_dtype.strip().lower() == "auto"
        ):
            target_dtype = _checkpoint_parameter_dtype(
                config,
                state_dict,
                fallback=model.compute_dtype,
            )
        elif isinstance(requested_dtype, torch.dtype):
            target_dtype = requested_dtype
        elif isinstance(requested_dtype, str):
            target_dtype = _resolve_dtype(requested_dtype)
        else:
            raise TypeError(
                "LayerwiseModel torch_dtype/dtype must be a torch.dtype, supported string, "
                f"'auto', or None; got {requested_dtype!r}"
            )
        if requested_dtype is None or requested_dtype == "auto":
            checkpoint_dtypes = {}
            for name, value in (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)):
                saved = state_dict.get(name)
                if saved is not None and value.is_floating_point():
                    previous = checkpoint_dtypes.setdefault(id(value), saved.dtype)
                    if previous != saved.dtype:
                        raise ValueError(f"Tied checkpoint tensor {name!r} has conflicting storage dtypes")
            model._apply(lambda value: value.to(dtype=checkpoint_dtypes.get(id(value), target_dtype)) if value.is_floating_point() else value)
        else:
            model.to(dtype=target_dtype)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        loading_info = {
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "mismatched_keys": [],
            "error_msgs": [],
        }
        validate_checkpoint_loading_info(
            loading_info,
            model_name=model_class.__name__,
        )
        log_load_result("LayerwiseModel", missing, unexpected)

        if vlm_pretrained_path is not None:
            model._load_vlm_weights(vlm_pretrained_path)

        model._load_components()
        if requested_loading_info:
            return model, loading_info
        return model

    @staticmethod
    def _load_vlm_weights(self, vlm_path: str) -> None:
        """Load Qwen3VL checkpoint weights into the und pathway + ViT (omni variant)."""
        native_vlm = getattr(self.understander, "vlm_model", None)
        if native_vlm is not None:
            backend = self.understander.backend
            source = backend.load_model(vlm_path, torch_dtype=next(native_vlm.parameters()).dtype)
            native_vlm.load_state_dict(source.state_dict(), strict=True)
            return

        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ImportError("safetensors required for VLM weight loading") from e

        vlm_dir = Path(vlm_path).expanduser()
        index_file = vlm_dir / "model.safetensors.index.json"
        single_file = vlm_dir / "model.safetensors"

        if index_file.exists():
            with index_file.open("r") as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
            raw: dict[str, torch.Tensor] = {}
            for shard in shard_files:
                raw.update(load_file(vlm_dir / shard))
        elif single_file.exists():
            raw = load_file(single_file)
        else:
            raise FileNotFoundError(f"No safetensors checkpoint found in {vlm_dir}")

        remap: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            mapped = qwen3vl_key_to_understander(k, prefix="understander.")
            if mapped is not None:
                remap[mapped] = v

        missing, unexpected = self.load_state_dict(remap, strict=False)
        logging.getLogger(__name__).info(
            "LayerwiseModel VLM init: %d tensors provided, %d missing, %d unexpected",
            len(remap),
            len(missing),
            len(unexpected),
        )

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------

    @staticmethod
    def count_lm_valid_tokens(self, batch):
        return sum((labels != -100).sum() for labels in prepare_mot_lm_labels(self, batch))

    @staticmethod
    def forward(self, *, memory_state=None, memory_active_mask=None, memory_temporal_position=None,
                memory_create_graph=None, memory_bypass=False, return_loss_per_sample=False,
                noise=None, video_noise=None, time=None, **inputs: Any) -> BatchFeature:
        return run_mot_forward(self, memory_state=memory_state, memory_active_mask=memory_active_mask,
                               memory_temporal_position=memory_temporal_position,
                               memory_create_graph=torch.is_grad_enabled() if memory_create_graph is None else memory_create_graph,
                               memory_bypass=memory_bypass, return_loss_per_sample=return_loss_per_sample,
                               noise=noise, video_noise=video_noise, time=time, **inputs)

    @staticmethod
    def generator_memory_module(self):
        return self.generator.generator_memory

    @staticmethod
    def configure_generator_memory(self, memory_config):
        self.generator.configure_generator_memory(memory_config)

    @staticmethod
    def configure_training(self, policy: ModelTrainingPolicy) -> None:
        if str(policy.train_architecture).strip().lower() == "memory_only":
            LayerwiseExecution.configure_training(self, policy)
            self._freeze_vae()
            return
        if policy.use_understander_lora:
            raise ValueError("Video/action flow does not support understander LoRA")
        if str(policy.train_architecture).strip().lower() != "full":
            raise ValueError(
                f"Video/action flow does not support train_architecture={policy.train_architecture!r}"
            )
        self.understander.requires_grad_(bool(policy.tune_understander))
        if not self.understander_vit_enabled:
            _freeze_disabled_vlm_vision(self.understander)
        self.generator.requires_grad_(bool(policy.tune_generator))
        if policy.freeze_understander_visual_encoder or not self.understander_vit_enabled:
            visual = self._get_understander_visual_module()
            if visual is None and policy.freeze_understander_visual_encoder:
                raise ValueError("Video/action flow cannot resolve its understander visual encoder")
            if visual is not None:
                visual.requires_grad_(False)
        self.gradient_checkpointing_disable()
        if policy.use_gradient_checkpointing:
            self.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
                understander=bool(policy.gradient_checkpointing_understander),
                generator=bool(policy.gradient_checkpointing_generator),
            )
        self.train()
        if policy.freeze_understander_visual_encoder or not self.understander_vit_enabled:
            visual = self._get_understander_visual_module()
            if visual is not None:
                visual.eval()
        self._freeze_vae()

    @staticmethod
    def set_visual_memory_config(self, visual_memory_config):
        self.config.visual_memory = normalize_visual_memory_config(visual_memory_config)
        if (
            resolve_visual_memory_type(self.config.visual_memory) == "video_vit"
            and not bool(self.understander_vit_enabled)
        ):
            raise ValueError("Video/action flow visual_memory.type='video_vit' requires understander_vit_enabled=true")
        self.understander.set_visual_memory_config(self.config.visual_memory)
        self.understander.prepare_visual_memory_model()

    @staticmethod
    def prepare_understander_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        cfg = self.config.visual_memory if visual_memory is None else visual_memory
        self.understander.visual_memory_host.prepare_processor_for_visual_memory(
            processor,
            cfg,
            num_frames=num_frames,
            logger=logger,
        )

    # -------------------------------------------------------------------------
    # Inference
    # -------------------------------------------------------------------------

    @staticmethod
    def build_understander_condition(self, **kwargs: Any) -> dict[str, Any]:
        return build_mot_understander_condition(self, kwargs)

    @staticmethod
    def generate_policy_action(self, understander_condition, **kwargs: Any) -> BatchFeature:
        return generate_mot_policy_action(self, understander_condition, **kwargs)

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def resolve_action_dim(self) -> int:
        return int(self.action_dim)

    @staticmethod
    def _set_gradient_checkpointing(self, module: torch.nn.Module, value: bool = False) -> None:
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value

    @staticmethod
    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None,
        understander: bool = True, generator: bool = True,
    ) -> None:
        # The paired MoT layer is one replay unit and consumes both streams.
        if understander or generator:
            self.understander.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        else:
            self.understander.gradient_checkpointing_disable()

    @staticmethod
    def gradient_checkpointing_disable(self) -> None:
        self.understander.gradient_checkpointing_disable()
    @staticmethod
    def build_training_batch_adapter(self, *, compute_lm_loss: bool, **_kwargs):
        return TrainingBatchAdapter(compute_lm_loss=compute_lm_loss)
