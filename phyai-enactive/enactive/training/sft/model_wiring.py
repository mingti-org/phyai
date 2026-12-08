from __future__ import annotations

from enactive.modeling.models.common.model_catalog import model_execution_spec

import json
import os
from dataclasses import dataclass
from logging import Logger
from pathlib import Path

import torch
from transformers import AutoProcessor

from enactive.data.vla import (
    read_dataset_config,
    resolve_action_horizon_from_config,
    resolve_key_action_horizon_from_config,
    resolve_trajectory_representation_from_config,
    resolve_valid_action_dim_from_config,
)
from enactive.core.common.action_representation import STEP_DELTA
from enactive.modeling.components.discrete_action_head import normalize_discrete_action_classifier_config
from enactive.modeling.models.common.registry import (
    infer_model_type_from_path,
    load_enactive_model,
    resolve_enactive_model_class,
)
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.common.flow_matching_config import normalize_adarms_layout
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
    normalize_generator_attention_layout,
    normalize_generator_visibility_mode,
)
from enactive.modeling.components.cognitive_map.config import cognitive_map_config_from_model
from enactive.modeling.components.geometry_memory import normalize_geometry_memory_config
from enactive.modeling.components.geometry_memory.config import reject_flat_geometry_memory_fields
from enactive.modeling.models.common.action_input import (
    ensure_inject_rel_pose_generator_consistency,
    resolve_inject_rel_pose_generator,
)
from enactive.modeling.models.common.state_input import (
    normalize_state_input_mode,
)
from enactive.modeling.ops.config import normalize_operators
from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments
from enactive.core.prompt.config import resolve_num_understander_images
from enactive.core.prompt.context_mix import (
    context_mix_requires_future_tokens,
    context_mix_requires_generator_label_context,
    parse_context_mix,
)
from enactive.core.prompt.config import load_prompt_adapter


@dataclass(frozen=True)
class ActionDatasetSpec:
    raw_config: dict
    trajectory_representation: str
    use_absolute_trajectory: bool
    action_horizon: int
    key_action_horizon: int | None
    valid_action_dim: int | None


def resolve_model_type(model_args, path=None) -> str:
    requested = getattr(model_args, "model_type", None)
    if requested is not None and str(requested).strip():
        return str(requested).strip().lower()
    if path and os.path.exists(path):
        return infer_model_type_from_path(path)
    raise ValueError("model_type is required without a selected training checkpoint")


def resolve_requested_model_type(model_args) -> str | None:
    if getattr(model_args, "model_type", None) is None:
        return None
    return str(model_args.model_type).strip().lower()


def resolve_requested_action_dim(model_args) -> int:
    requested_action_dim = int(model_args.action_dim)
    if requested_action_dim <= 0:
        raise ValueError(f"--action_dim must be > 0, got {requested_action_dim}")
    return requested_action_dim


def _json_bool_dict_or_string_arg(value, *, name: str) -> bool | dict | str | None:
    if value is None:
        return None
    if isinstance(value, (bool, dict)):
        return value
    raw = str(value).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(parsed, (bool, dict, str)):
        raise ValueError(f"{name} must decode to a bool, string, or mapping, got {type(parsed).__name__}")
    return parsed


def sync_prompt_image_slots(data_args, *, logger: Logger, is_main_process: bool) -> None:
    """Populate the reader image-slot count from the prompt recipe.

    ``understander_memory_size`` is retained on ``data_args`` because the
    trajectory readers and action-tokenizer metadata use that image-slot
    field. It is an internal input-layout projection: temporal history is
    owned by ``model.visual_memory.history.num_frames`` and must not be
    inferred from this value once that contract is available.
    """
    data_args.understander_memory_size = resolve_num_understander_images(
        getattr(data_args, "prompt_path", None), default=1,
    )
    if is_main_process:
        logger.info("✓ Resolved understander image-slot count=%d from prompt_path", int(data_args.understander_memory_size))


def resolve_action_dataset_spec(
    data_args, *, model_action_dim: int, model_type: str | None = None
) -> ActionDatasetSpec:
    if not data_args.vla_dataset_config_path or not os.path.exists(data_args.vla_dataset_config_path):
        raise ValueError(f"Please provide a valid YAML config path: {data_args.vla_dataset_config_path}")
    raw_config = read_dataset_config(data_args.vla_dataset_config_path)
    traj_repr = resolve_trajectory_representation_from_config(raw_config)
    action_horizon = int(resolve_action_horizon_from_config(raw_config))
    key_action_horizon = resolve_key_action_horizon_from_config(raw_config)
    valid_action_dim = resolve_valid_action_dim_from_config(raw_config)
    if valid_action_dim is not None and valid_action_dim > int(model_action_dim):
        model_type_label = f"{model_type} " if model_type else ""
        raise ValueError(
            f"Dataset valid_action_dim={valid_action_dim} exceeds {model_type_label}model action_dim={model_action_dim}."
        )
    return ActionDatasetSpec(
        raw_config=raw_config,
        trajectory_representation=traj_repr,
        use_absolute_trajectory=(traj_repr != STEP_DELTA),
        action_horizon=action_horizon,
        key_action_horizon=int(key_action_horizon) if key_action_horizon is not None else None,
        valid_action_dim=valid_action_dim,
    )


def apply_action_dataset_spec_to_args(data_args, spec: ActionDatasetSpec) -> None:
    data_args.action_horizon = int(spec.action_horizon)
    data_args.key_action_horizon = int(spec.key_action_horizon) if spec.key_action_horizon is not None else None
    data_args.valid_action_dim = spec.valid_action_dim


def resolve_vqa_action_input_shape(model, *, action_horizon: int) -> tuple[int, int, int]:
    """Read state and action padding from the constructed training model."""
    generator = getattr(model, "generator", None)
    flow_config = getattr(getattr(generator, "flow_model", None), "config", None)
    state_dim = getattr(flow_config, "max_state_dim", None)
    if state_dim is None:
        state_dim = getattr(model.config, "max_state_dim", 0)
    return int(state_dim or 0), action_horizon, model.resolve_action_dim()


def reject_model_action_horizon(model_args) -> None:
    if getattr(model_args, "action_horizon", None) is not None:
        raise ValueError(
            "model.action_horizon is retired; set action_horizon only in the Data YAML"
        )


def log_action_dataset_spec(
    spec: ActionDatasetSpec,
    *,
    model_action_dim: int,
    logger: Logger,
    is_main_process: bool,
) -> None:
    if not is_main_process:
        return
    key_note = f", default key_action_horizon={spec.key_action_horizon}" if spec.key_action_horizon is not None else ""
    logger.info(
        "✓ Resolved action config from data config: trajectory_representation=%s, action_horizon=%s%s, "
        "valid_action_dim=%s, model_action_dim=%s",
        spec.trajectory_representation,
        spec.action_horizon,
        key_note,
        spec.valid_action_dim,
        model_action_dim,
    )


def build_visual_memory_config(model_args) -> dict:
    from enactive.core.config.visual_memory import visual_memory_config_from_model

    return visual_memory_config_from_model(vars(model_args))


def build_geometry_memory_config(model_args) -> dict:
    reject_flat_geometry_memory_fields(vars(model_args))
    grouped = _json_bool_dict_or_string_arg(model_args.geometry_memory, name="geometry_memory")
    return normalize_geometry_memory_config(grouped)


def build_cognitive_map_config(model_args) -> dict:
    return cognitive_map_config_from_model(vars(model_args))


def build_discrete_action_classifier_config(model_args, runtime_args) -> dict:
    enabled = bool(model_args.discrete_action_classifier_enabled)
    return normalize_discrete_action_classifier_config(
        {
            "enabled": enabled,
            "loss_weight": runtime_args.discrete_action_classifier_loss_weight if enabled else 0.0,
        }
    )


def build_generator_overrides(
    model_args, runtime_args, *, action_dim: int, use_absolute_trajectory: bool
) -> dict:
    overrides = {
        "action_dim": int(action_dim),
        "state_input_mode": normalize_state_input_mode(model_args.state_input_mode),
        "enable_relative_aux_abs_loss": False if use_absolute_trajectory else runtime_args.enable_relative_aux_abs_loss,
        "relative_aux_abs_loss_apply_above_t_min": runtime_args.relative_aux_abs_loss_apply_above_t_min,
        "relative_aux_abs_loss_t_min": float(runtime_args.relative_aux_abs_loss_t_min),
        "relative_aux_abs_loss_use_timestep_reweight": runtime_args.relative_aux_abs_loss_use_timestep_reweight,
        "relative_aux_abs_loss_use_circular_yaw": runtime_args.relative_aux_abs_loss_use_circular_yaw,
        "abs_loss_update_interval": int(runtime_args.abs_loss_update_interval),
        "abs_loss_scale_beta": float(runtime_args.abs_loss_scale_beta),
        "abs_loss_scale_max": float(runtime_args.abs_loss_scale_max),
        "abs_loss_scale_warmup_steps": int(runtime_args.abs_loss_scale_warmup_steps),
        "loss_use_timestep_reweight": runtime_args.loss_use_timestep_reweight,
        "velocity_smooth_weight": float(runtime_args.velocity_smooth_weight),
        "loss_yaw_weight": float(runtime_args.loss_yaw_weight),
        "relative_aux_endpoint_loss_weight": 0.0
        if use_absolute_trajectory
        else float(runtime_args.relative_aux_endpoint_loss_weight),
        "relative_aux_heading_loss_weight": 0.0
        if use_absolute_trajectory
        else float(runtime_args.relative_aux_heading_loss_weight),
        "relative_aux_yaw_range_loss_weight": 0.0
        if use_absolute_trajectory
        else float(runtime_args.relative_aux_yaw_range_loss_weight),
        "relative_loss_small_action_boost": 0.0
        if use_absolute_trajectory
        else float(runtime_args.relative_loss_small_action_boost),
        "training_noise_std": float(runtime_args.training_noise_std),
        "rtc_training_max_delay_steps": int(
            runtime_args.rtc_training_max_delay_steps
        ),
        "inference_init_mode": str(model_args.inference_init_mode),
        "enable_knowledge_insulation": bool(runtime_args.enable_knowledge_insulation),
        "vlm_und_causal": bool(runtime_args.vlm_und_causal),
        "adarms_layout": str(model_args.adarms_layout),
    }
    requested_layout = getattr(model_args, "generator_attention_layout", None)
    if requested_layout is not None:
        overrides["generator_attention_layout"] = normalize_generator_attention_layout(
            requested_layout,
            default=GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
        )
    for field in ("generator_hidden_size", "generator_intermediate_size"):
        requested = getattr(model_args, field, None)
        if requested is not None:
            overrides[field] = int(requested)
    return overrides


def validate_requested_generator_attention_contract(model_args, *, model_type: str) -> None:
    execution = model_execution_spec(model_type, model_args)
    attention = execution.generator_attention
    normalize_operators(getattr(model_args, "operators", None), allowed=execution.operators.supported)
    requested_layout = getattr(model_args, "generator_attention_layout", None)
    if requested_layout is not None:
        layout = normalize_generator_attention_layout(
            requested_layout,
        )
        if layout not in attention.layouts:
            raise ValueError(
                f"model_type={model_type!r} does not support generator_attention_layout={layout!r}; "
                f"supported={sorted(attention.layouts)}"
            )

    requested_visibility = getattr(model_args, "generator_visibility_mode", None)
    if requested_visibility is not None:
        visibility_mode = normalize_generator_visibility_mode(
            requested_visibility,
        )
        if visibility_mode not in attention.visibility_modes:
            raise ValueError(
                f"model_type={model_type!r} does not support "
                f"generator_visibility_mode={visibility_mode!r}; "
                f"supported={sorted(attention.visibility_modes)}"
            )


def try_load_processor(path: str, *, logger: Logger, is_main_process: bool):
    try:
        return AutoProcessor.from_pretrained(path, fix_mistral_regex=True)
    except TypeError:
        try:
            return AutoProcessor.from_pretrained(path)
        except Exception as exc:
            if is_main_process:
                logger.warning("[train] AutoProcessor load failed for %s: %s", path, exc)
            return None
    except Exception as exc:
        if is_main_process:
            logger.warning("[train] AutoProcessor load failed for %s: %s", path, exc)
        return None


def load_enactive_checkpoint_model(
    path: str,
    *,
    model_type: str | None,
    torch_dtype: torch.dtype,
    model_args=None,
    action_horizon: int | None = None,
    parameter_precision_overrides=None,
    resume: bool = False,
):
    from enactive.core.config.precision import normalize_parameter_precision_overrides
    from enactive.modeling.components.vlm.names import normalize_understander_backend_name
    from enactive.core.common.dtype import configure_parameter_storage_dtypes

    overrides = normalize_parameter_precision_overrides(parameter_precision_overrides)
    # A uniform low-precision load would round higher-precision component
    # weights before the per-component storage policy could be applied.
    if overrides:
        torch_dtype = torch.float32
    load_kwargs = {}
    resolved_model_type = model_type or infer_model_type_from_path(path)
    if model_args is not None or overrides:
        model_class = resolve_enactive_model_class(resolved_model_type)
        if model_args is None:
            training_config = model_class.config_class.from_pretrained(path)
        else:
            training_config = model_class.prepare_training_load_config(
                path,
                model_args,
                action_horizon=action_horizon,
            )
        requested_backend = normalize_understander_backend_name(getattr(model_args, "understander_backend", None))
        saved_backend = normalize_understander_backend_name(getattr(training_config, "understander_backend", None))
        if requested_backend != "auto" and requested_backend != saved_backend:
            raise ValueError(
                "Requested understander_backend does not match checkpoint config.json: "
                f"checkpoint={saved_backend!r}, requested={requested_backend!r}. "
                "Export a new initialization checkpoint to change the understander."
            )
        configure_parameter_storage_dtypes(training_config, torch_dtype)
        load_kwargs["config"] = training_config
    if resume and (Path(path) / "pytorch_model_fsdp_0" / ".metadata").is_file():
        # Trainer restores distributed weights after FSDP wrapping and restores its
        # optimizer and scheduler in the same train(resume_from_checkpoint=...) call.
        model_class = resolve_enactive_model_class(resolved_model_type)
        config = load_kwargs.get("config") or model_class.config_class.from_pretrained(path)
        config._name_or_path = str(path)
        import inspect

        init_params = inspect.signature(model_class.__init__).parameters
        skip_components = "_skip_component_loading" in init_params and (
            getattr(config, "generator_core", None) == "video_action_flow"
            or hasattr(config, "tokenizer_path")
        )
        model = model_class(config, **({"_skip_component_loading": True} if skip_components else {}))
        if hasattr(model, "input_normalizer") and hasattr(config, "tokenizer_path"):
            model.input_normalizer.tokenizer_path = str(Path(path) / (config.tokenizer_path or "."))
        return model
    return load_enactive_model(
        path,
        model_type=resolved_model_type,
        torch_dtype=torch_dtype,
        **load_kwargs,
    )


class UnderstanderActionGradientRouter:
    """Shared action-loss routing policy injected into the generic trainer."""

    def __init__(
        self,
        model,
        *,
        last_n_layers: int,
        logger: Logger | None = None,
    ) -> None:
        if last_n_layers < 0:
            raise ValueError("last_n_layers must be >= 0 for gradient routing")
        understander = getattr(model, "understander", None)
        if understander is None:
            raise ValueError(
                f"understander action-gradient routing requires model.understander; got {type(model).__name__}"
            )

        self._mode = "normal"
        self._last_n_layers = int(last_n_layers)
        allowed_layer_parameters: set[int] = set()
        self._latent_token_ids = list(getattr(model, "latent_token_ids", ()) or ())
        try:
            self._embedding_weight = understander.get_input_embeddings().weight
        except Exception:
            self._embedding_weight = None

        if self._last_n_layers > 0:
            decoder_layers = getattr(model, "get_understander_decoder_layers", None)
            if not callable(decoder_layers):
                raise ValueError("Action-gradient routing with last_n_layers > 0 requires model decoder layers")
            layers = decoder_layers()
            allowed_layer_parameters = {
                id(parameter) for layer in layers[-self._last_n_layers:] for parameter in layer.parameters()
            }

        params_to_hook = [parameter for parameter in understander.parameters() if parameter.requires_grad]
        for parameter in params_to_hook:
            parameter.register_hook(
                self._make_hook(
                    allow_action_gradient=id(parameter) in allowed_layer_parameters,
                    is_input_embedding=(self._embedding_weight is not None and parameter is self._embedding_weight),
                )
            )
        if logger is not None:
            logger.info(
                "registered action-gradient routing hooks on %d understander parameters",
                len(params_to_hook),
            )

    def _make_hook(self, *, allow_action_gradient: bool, is_input_embedding: bool):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            if self._mode != "component_restricted":
                return grad
            if self._last_n_layers == 0:
                return self._embedding_only_gradient(grad) if is_input_embedding else torch.zeros_like(grad)
            if is_input_embedding:
                return self._embedding_only_gradient(grad)
            if allow_action_gradient:
                return grad
            return torch.zeros_like(grad)

        return hook

    def _embedding_only_gradient(self, grad: torch.Tensor) -> torch.Tensor:
        if not self._latent_token_ids:
            return torch.zeros_like(grad)
        masked = torch.zeros_like(grad)
        index = torch.as_tensor(
            self._latent_token_ids,
            device=grad.device,
            dtype=torch.long,
        )
        masked.index_copy_(0, index, grad.index_select(0, index))
        return masked

    def backward(
        self,
        *,
        accelerator,
        total_loss: torch.Tensor,
        component_loss: torch.Tensor,
        component_weight: float,
        gradient_accumulation_steps: int,
    ) -> None:
        """Backpropagate a restricted component and the normal loss remainder."""
        scale = max(1, int(gradient_accumulation_steps))
        weighted_component = component_loss * float(component_weight)
        normal_remainder = total_loss - weighted_component
        has_component_grad = bool(weighted_component.requires_grad)
        has_normal_grad = bool(normal_remainder.requires_grad)
        try:
            if has_component_grad:
                self._mode = "component_restricted"
                accelerator.backward(
                    (weighted_component / scale).float(),
                    retain_graph=has_normal_grad,
                )
            if has_normal_grad:
                self._mode = "normal"
                accelerator.backward((normal_remainder / scale).float())
        finally:
            self._mode = "normal"


def build_understander_action_gradient_router(
    model,
    *,
    last_n_layers: int,
    logger: Logger | None = None,
) -> UnderstanderActionGradientRouter | None:
    """Build the optional routing policy; ``-1`` selects normal backward."""
    if int(last_n_layers) == -1:
        return None
    return UnderstanderActionGradientRouter(
        model,
        last_n_layers=int(last_n_layers),
        logger=logger,
    )


def configure_model_training(
    model,
    runtime_args,
    *,
    logger: Logger | None = None,
) -> dict[str, object]:
    """Project runtime args into the model-owned trainability capability."""
    configure = getattr(model, "configure_training", None)
    if not callable(configure):
        raise TypeError(f"{type(model).__name__} must implement configure_training(policy)")
    policy = ModelTrainingPolicy(
        tune_understander=bool(runtime_args.tune_vlm),
        tune_generator=bool(runtime_args.tune_dit),
        tune_bridge=bool(runtime_args.tune_bridge),
        use_understander_lora=bool(runtime_args.tune_understander_lora),
        lora_r=int(runtime_args.lora_r),
        lora_alpha=int(runtime_args.lora_alpha),
        lora_dropout=float(runtime_args.lora_dropout),
        freeze_understander_visual_encoder=bool(runtime_args.freeze_vlm_visual_encoder),
        train_architecture=str(getattr(runtime_args, "train_architecture", "full") or "full"),
        use_gradient_checkpointing=bool(runtime_args.use_gradient_checkpointing),
        gradient_checkpointing_understander=bool(runtime_args.gradient_checkpointing_understander),
        gradient_checkpointing_generator=bool(runtime_args.gradient_checkpointing_generator),
    )
    configure(policy)
    prefix_skip_layers = tuple(getattr(runtime_args, "gradient_checkpointing_prefix_skip_layers", ()))
    configure_prefix = getattr(model, "configure_prefix_checkpointing", None)
    if callable(configure_prefix):
        configure_prefix(prefix_skip_layers)
    elif prefix_skip_layers:
        raise ValueError("gradient_checkpointing_prefix_skip_layers requires split layerwise action-flow training")

    total = 0
    trainable = 0
    trainable_tensors = 0
    groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        total += count
        if not parameter.requires_grad:
            continue
        trainable += count
        trainable_tensors += 1
        group = name.split(".", 1)[0]
        groups[group] = groups.get(group, 0) + count
    if trainable == 0:
        raise ValueError(f"{type(model).__name__} training policy produced zero trainable parameters")
    report: dict[str, object] = {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_tensors": trainable_tensors,
        "trainable_groups": groups,
    }
    if logger is not None:
        logger.info(
            "%s trainability: %.3fB / %.3fB params across %d tensors; groups=%s",
            type(model).__name__,
            trainable / 1e9,
            total / 1e9,
            trainable_tensors,
            {name: round(count / 1e6, 3) for name, count in groups.items()},
        )
    return report


def apply_shared_training_features(
    model, model_args, runtime_args, *, logger: Logger | None = None, is_main_process: bool = False
) -> None:
    model.set_discrete_action_classifier_config(build_discrete_action_classifier_config(model_args, runtime_args))
    enable_ki = bool(runtime_args.enable_knowledge_insulation)
    applied_ki = model.set_knowledge_insulation(enable_ki)
    if is_main_process and logger is not None:
        capabilities = model.get_stream_capabilities() if hasattr(model, "get_stream_capabilities") else None
        logger.info(
            "✓ shared training features: knowledge_insulation=%s, "
            "supports_visibility_mask=%s, supports_generator_label_context=%s, "
            "supports_action_context_tokens=%s, "
            "supports_lm_loss=%s, supports_visual_memory=%s, supports_geometry_memory=%s, "
            "supports_history_action_tokens=%s",
            bool(applied_ki),
            bool(getattr(capabilities, "supports_understander_visibility_mask", False)),
            bool(getattr(capabilities, "supports_generator_label_context", False)),
            bool(getattr(capabilities, "supports_action_context_tokens", False)),
            bool(getattr(capabilities, "supports_lm_loss", False)),
            bool(getattr(capabilities, "supports_visual_memory", False)),
            bool(getattr(capabilities, "supports_geometry_memory", False)),
            bool(getattr(capabilities, "supports_history_action_tokens", False)),
        )


def validate_context_mix_support(model, context_mix: object) -> None:
    parsed = parse_context_mix(context_mix or "")
    if not parsed:
        return
    needs_action_context = context_mix_requires_future_tokens(parsed)
    if needs_action_context and hasattr(model, "supports_action_context_tokens"):
        if not model.supports_action_context_tokens():
            raise ValueError(
                f"{type(model).__name__} does not support action context token modes "
                f"but context_mix={context_mix!r} requests future action tokens."
            )
    needs_generator_label_context = context_mix_requires_generator_label_context(parsed)
    supports_generator_label_context = getattr(model, "supports_generator_label_context", None)
    if needs_generator_label_context and (
        not callable(supports_generator_label_context) or not supports_generator_label_context()
    ):
        raise ValueError(
            f"{type(model).__name__} does not support generator-visible assistant labels "
            f"but context_mix={context_mix!r} requests *_gen modes."
        )


def validate_memory_feature_support(
    model,
    *,
    visual_memory_config: dict,
    geometry_memory_config: dict,
) -> None:
    visual_type = str((visual_memory_config or {}).get("type", "native"))
    history = (visual_memory_config or {}).get("history") or {}
    sampling = history.get("sampling") or {"mode": "timestamp"}
    sampling_mode = sampling if isinstance(sampling, str) else sampling.get("mode", "timestamp")
    requires_observation_history = bool(history) and (
        sampling_mode == "timestamp"
    )
    if (visual_type == "video_vit" and requires_observation_history
            and not model.get_stream_capabilities().supports_observation_history):
        raise ValueError(f"{type(model).__name__} does not support physical observation history")
    if visual_type != "native" and hasattr(model, "supports_visual_memory") and not model.supports_visual_memory():
        raise ValueError(f"{type(model).__name__} does not support visual_memory.type={visual_type!r}")
    if bool((geometry_memory_config or {}).get("enabled", False)):
        if hasattr(model, "supports_geometry_memory") and not model.supports_geometry_memory():
            raise ValueError(f"{type(model).__name__} does not support geometry_memory")


def apply_model_action_contract(model, model_args, data_args, spec: ActionDatasetSpec) -> None:
    apply_action_dataset_spec_to_args(data_args, spec)
    model.configure_action_data(
        action_horizon=spec.action_horizon,
        trajectory_representation=spec.trajectory_representation,
        prompt_path=data_args.prompt_path,
        tokenizer_path=None,
        embodiment=getattr(model_args, "embodiment_tag", None),
    )


def bind_training_state_prompt(model, data, *, resume: bool) -> None:
    """Bind new training to the data layout and keep the saved width on resume."""
    from enactive.modeling.models.common.state_input import uses_und_state

    if resume or not uses_und_state(model.config.state_input_mode):
        return
    width = data.state_prompt_width()
    if width is not None:
        model.set_understander_state_prompt_dims(width)


def resolve_training_pose_injection(model, model_args) -> bool:
    resolved = (
        bool(model_args.inject_rel_pose_generator)
        if model_args.inject_rel_pose_generator is not None
        else resolve_inject_rel_pose_generator(default=False, model_config=model.config, prefer_env=False)
    )
    ensure_inject_rel_pose_generator_consistency(
        runtime_enabled=resolved, model_config=model.config, source="train_runtime",
    )
    return resolved


def configure_training_model(
    model, model_args, data_args, runtime_args, *, key_action_horizon: int | None,
    visual_memory_config: dict, geometry_memory_config: dict, cognitive_map_config: dict,
    resolved_inject_rel_pose_generator: bool,
    runtime_context_mix: object | None, action_tokenizer_enabled: bool, generator_overrides: dict,
) -> None:
    """Resolve common inputs once; models own their component and checkpoint mirrors."""
    from enactive.core.config.visual_memory import validate_visual_history_generation

    model.config.inject_rel_pose_generator = bool(resolved_inject_rel_pose_generator)
    model.config.prompt_path = data_args.prompt_path
    model.config.enable_summary = bool(runtime_args.enable_summary)
    prompt_runtime = load_prompt_adapter(data_args.prompt_path).resolve_runtime(
        runtime_context_mix, recipe_name=Path(data_args.prompt_path).stem,
    )
    validate_visual_history_generation(visual_memory_config, infer_generate=bool(prompt_runtime.infer_generate))
    model.config.inference_context_mix = prompt_runtime.context_mix or None
    model.config.fast_tokenizer_type = str(runtime_args.fast_tokenizer_type) if action_tokenizer_enabled else None
    model.set_state_input_mode(model_args.state_input_mode)
    model.apply_training_overrides(model_args)
    model.set_visual_memory_config(visual_memory_config)
    model.set_geometry_memory_config(geometry_memory_config)
    model.set_cognitive_map_config(cognitive_map_config)
    nondefault_options = frozenset(
        name
        for arguments, schema in ((model_args, ModelArguments), (runtime_args, TrainingRuntimeArguments))
        for name in generator_overrides.keys() & schema.__dataclass_fields__.keys() - {"action_dim", "state_input_mode"}
        if getattr(arguments, name) != schema.__dataclass_fields__[name].default
    )
    model.configure_action_training(
        generator_overrides, key_action_horizon=key_action_horizon,
        nondefault_options=nondefault_options,
    )






def normalize_adarms_layout_arg(model_args) -> None:
    model_args.adarms_layout = normalize_adarms_layout(model_args.adarms_layout)
