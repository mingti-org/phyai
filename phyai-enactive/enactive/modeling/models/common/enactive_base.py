from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
from transformers import BatchFeature, PreTrainedModel

from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.modeling.models.common.enactive_base_inference import EnactiveBaseInferenceMixin
from enactive.modeling.models.common.attention import build_generator_visible_und_mask
from enactive.modeling.models.common.generator_attention import GeneratorAttentionContract
from enactive.modeling.models.common.lm_statistics import lm_statistics
from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.models.common.stream_capabilities import DEFAULT_STREAM_CAPABILITIES, EnactiveStreamCapabilities
from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.components.visual_memory import resolve_visual_memory_type
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.core.prompt.config import resolve_coordinate_regex


def _restore_unlabelled_parameter_storage(model: torch.nn.Module, checkpoint_dir: str | Path) -> None:
    """Restore precision exceptions directly from the validated safetensors shards."""
    from safetensors import safe_open

    dtype_names = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32", torch.float64: "F64"}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    for shard in Path(checkpoint_dir).expanduser().glob("model*.safetensors"):
        with safe_open(str(shard), framework="pt", device="cpu") as archive:
            for name in parameters.keys() & archive.keys():
                parameter = parameters[name]
                if archive.get_slice(name).get_dtype() == dtype_names.get(parameter.dtype):
                    continue
                saved = archive.get_tensor(name)
                if parameter.dtype != saved.dtype:
                    parameter.data = saved.to(device=parameter.device)


def concatenate_policy_input_rows(values: list[Any]) -> Any:
    """Join single-row policy tensors without changing their dtype or device."""
    first = values[0]
    if isinstance(first, (dict, BatchFeature)):
        if any(set(value) != set(first) for value in values):
            raise ValueError("Batched policy input keys differ")
        return BatchFeature({key: concatenate_policy_input_rows([value[key] for value in values]) for key in first})
    if not isinstance(first, torch.Tensor):
        raise TypeError("Batched policy inputs must contain tensors")
    return torch.cat(values, dim=0)


def build_policy_inputs_by_row(
    model: Any,
    *,
    instructions: list[str],
    rgb_views: dict[str, Any],
    proprio_state: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Preserve the single-input hook and its raw observation carriers."""
    rows = [
        model.build_policy_inputs(
            instruction=instruction,
            rgb_views={name: value[index] for name, value in rgb_views.items()},
            proprio_state=proprio_state[index],
            device=device,
        )
        for index, instruction in enumerate(instructions)
    ]
    return dict(concatenate_policy_input_rows(rows))


# ---------------------------------------------------------------------------
# EnactiveBase — shared parent for all Enactive model variants.
#
# Naming convention:
# - ``understander``: the upstream perception module that produces
#   navigation / video embeddings (Qwen-VL, Wan2.1, etc.)
# - ``generator``: the downstream module that turns those embeddings into
#   an action chunk (DiT generator, WAN flow-matching, etc.)
# Families and execution components own generator layouts through explicit hooks;
# the shared base never discovers flow-core config or normalization by probing.
# ---------------------------------------------------------------------------
class EnactiveBase(EnactiveBaseInferenceMixin, PreTrainedModel):
    """Abstract base for all Enactive model variants.

    Provides understander (perception) initialisation, checkpoint serialisation,
    end-to-end inference plumbing, and common utility methods. Subclasses must
    implement ``forward``. Models using the common conditioned
    inference flow implement ``build_understander_condition`` and
    ``generate_policy_action``. Families with a different input payload may
    specialize the implementation while preserving the public ``get_action``
    caller contract.
    """

    config_class = EnactiveConfig
    IMAGE_TOKEN_INDEX = 151655  # Qwen3-VL image patch token id
    base_model_prefix = "understander"
    stream_capabilities = DEFAULT_STREAM_CAPABILITIES
    training_input_strategy = "conditioned_vla"
    training_requires_processor = True
    training_consumes_generator_images = True
    training_uses_common_action_tokenizer = False
    uses_condition_bridge_training = False
    supports_legacy_fsdp_consolidation = False
    supports_video_vit_distillation = False
    supports_action_horizon_retarget = False
    supported_generator_attention_layouts: frozenset[str] = frozenset()
    supported_generator_visibility_modes: frozenset[str] = frozenset()

    def __init__(self, config: EnactiveConfig) -> None:
        EnactiveConfig.validate_composition(config)
        super().__init__(config)
        self._validate_observation_history(getattr(config, "visual_memory", None))
        self.validate_generator_attention_contract()

    def _validate_observation_history(self, config) -> None:
        config = config or {}
        history = config.get("history") or {}
        needs_observation_history = bool(history) and (
            str((history.get("sampling") or {}).get("mode", "timestamp")).strip().lower() == "timestamp"
        )
        if (
            config.get("type") == "video_vit"
            and needs_observation_history
            and not self.get_stream_capabilities().supports_observation_history
        ):
            raise ValueError(f"{type(self).__name__} does not support physical observation history")

    def shape_invariant_checkpoint_contract(self, config: object | None = None) -> dict[str, object]:
        """Return model-owned config values that tensor shape checks cannot verify."""

        del config
        return {}

    @property
    def generator_attention_contract(self) -> GeneratorAttentionContract:
        return GeneratorAttentionContract(
            layout=getattr(self.config, "generator_attention_layout", None),
            visibility_mode=getattr(self.config, "generator_visibility_mode", None),
        )

    def validate_generator_attention_contract(self) -> None:
        contract = self.generator_attention_contract
        if contract.layout is not None and contract.layout not in self.supported_generator_attention_layouts:
            raise ValueError(
                f"{type(self).__name__} does not support generator_attention_layout="
                f"{contract.layout!r}; supported={sorted(self.supported_generator_attention_layouts)}"
            )
        if (
            contract.visibility_mode is not None
            and contract.visibility_mode not in self.supported_generator_visibility_modes
        ):
            raise ValueError(
                f"{type(self).__name__} does not support generator_visibility_mode="
                f"{contract.visibility_mode!r}; supported={sorted(self.supported_generator_visibility_modes)}"
            )

    def configure_representation_training(self, *, enabled):
        if enabled:
            raise ValueError("This model does not support the representation objective")

    def apply_training_overrides(self, model_args: Any) -> None:
        """Apply model-owned training overrides before common data/trainer wiring."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """Load only a finalized, self-contained policy artifact."""

        from enactive.core.checkpoint.loading import restore_checkpoint_buffer_storage, validate_checkpoint_loading_info
        from enactive.core.checkpoint.policy_loader import (
            checkpoint_requires_understander_vocab_repair,
            repair_understander_vocab_for_load,
            validate_loadable_policy_checkpoint,
        )

        manifest = validate_loadable_policy_checkpoint(pretrained_model_name_or_path)
        if checkpoint_requires_understander_vocab_repair(pretrained_model_name_or_path):
            config = kwargs.get("config")
            if config is None or isinstance(config, (str, os.PathLike)):
                config = cls.config_class.from_pretrained(config or pretrained_model_name_or_path)
            repaired_vocab = repair_understander_vocab_for_load(
                config,
                pretrained_model_name_or_path,
            )
            kwargs["config"] = config
            rank0_print(
                f"[Enactive] Recovered understander vocab_size={repaired_vocab} from checkpoint tensor metadata"
            )
        from enactive.core.common.dtype import (
            configure_parameter_storage_dtypes,
            materialize_model_parameter_precision,
            resolve_parameter_dtype,
        )

        from enactive.core.config.precision import normalize_parameter_precision_overrides

        runtime = manifest["runtime"]
        storage_overrides = normalize_parameter_precision_overrides(runtime.get("parameter_precision_overrides"))
        requested_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
        preserve_storage = requested_dtype in (None, "auto")
        base_precision = runtime.get("parameter_precision")
        load_dtype = requested_dtype
        if preserve_storage:
            if storage_overrides and base_precision is None:
                raise ValueError("Checkpoint component precision overrides require an explicit parameter_precision")
            load_dtype = resolve_parameter_dtype(base_precision) if base_precision is not None else "auto"
            if storage_overrides:
                load_dtype = torch.float32
            kwargs.pop("torch_dtype", None)
            kwargs["dtype"] = load_dtype
        construction_dtype = getattr(torch, load_dtype, None) if isinstance(load_dtype, str) else load_dtype
        if isinstance(construction_dtype, torch.dtype):
            config = kwargs.get("config")
            if config is None or isinstance(config, (str, os.PathLike)):
                config = cls.config_class.from_pretrained(config or pretrained_model_name_or_path)
            config = copy.deepcopy(config)
            configure_parameter_storage_dtypes(config, construction_dtype)
            kwargs["config"] = config

        requested_loading_info = bool(kwargs.pop("output_loading_info", False))
        allowed_missing_patterns = kwargs.pop(
            "_checkpoint_missing_key_allowlist",
            getattr(cls, "checkpoint_missing_key_allowlist", ()),
        )
        if bool(kwargs.get("ignore_mismatched_sizes", False)):
            raise ValueError(
                "Full policy checkpoints require an exact tensor restore; ignore_mismatched_sizes=True is not supported"
            )
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            output_loading_info=True,
            **kwargs,
        )
        validate_checkpoint_loading_info(
            loading_info,
            allowed_missing_patterns=allowed_missing_patterns,
            allowed_unexpected_patterns=getattr(cls, "checkpoint_unexpected_key_allowlist", ()),
            model_name=cls.__name__,
        )
        if preserve_storage:
            if storage_overrides:
                materialize_model_parameter_precision(model, base_precision, storage_overrides)
            elif base_precision is None:
                _restore_unlabelled_parameter_storage(model, pretrained_model_name_or_path)
            restore_checkpoint_buffer_storage(model, pretrained_model_name_or_path)
        if requested_loading_info:
            return model, loading_info
        return model

    @classmethod
    def prepare_training_load_config(
        cls,
        path: str,
        model_args: Any,
        *,
        action_horizon: int | None = None,
    ):
        """Return the checkpoint config after model-owned training overrides."""

        del model_args
        config = cls.config_class.from_pretrained(path)
        return cls.apply_training_action_horizon_contract(
            config,
            action_horizon=action_horizon,
        )

    @classmethod
    def apply_training_action_horizon_contract(
        cls,
        config,
        *,
        action_horizon: int | None,
    ):
        """Validate a Data-owned training Horizon against a fixed checkpoint."""

        if action_horizon is None:
            return config
        expected = int(action_horizon)
        if expected <= 0:
            raise ValueError(f"data.action_horizon must be positive, got {expected}")
        checkpoint_horizon = getattr(config, "action_horizon", None)
        if checkpoint_horizon is None:
            raise ValueError(
                f"{cls.__name__} checkpoint does not record action_horizon; "
                "re-export a self-contained init checkpoint from the selected Data config"
            )
        checkpoint_horizon = int(checkpoint_horizon)
        if checkpoint_horizon != expected:
            if not cls.supports_action_horizon_retarget:
                raise ValueError(
                    f"{cls.__name__} checkpoint action_horizon={checkpoint_horizon} does not match "
                    f"Data action_horizon={expected}; this model family does not support "
                    "shape-safe Horizon retargeting"
                )
            retarget = getattr(config, "apply_action_horizon_override", None)
            if not callable(retarget):
                raise TypeError(
                    f"{cls.__name__} declares shape-safe Horizon retargeting but "
                    f"{type(config).__name__} does not implement apply_action_horizon_override()"
                )
            retarget(expected)
        return config

    def validate_training_action_horizon(self, action_horizon: int) -> None:
        """Verify that the instantiated model kept the Data/checkpoint contract."""

        expected = int(action_horizon)
        actual = getattr(self.config, "action_horizon", None)
        if actual is None or int(actual) != expected:
            raise ValueError(
                f"{type(self).__name__} instantiated action_horizon={actual!r} does not match "
                f"Data action_horizon={expected}"
            )

    @classmethod
    def prepare_init_export_contract(
        cls,
        model_args: Any,
        data_args: Any,
        *,
        action_dim: int,
        action_horizon: int,
        torch_dtype: torch.dtype,
        runtime_args: Any | None = None,
    ) -> tuple[dict, dict]:
        """Build model-owned init-export kwargs and post-export validation kwargs."""

        del data_args, runtime_args
        from enactive.modeling.models.common.state_input import normalize_state_input_mode

        return {
            "action_dim": int(action_dim),
            "action_horizon": int(action_horizon),
            "state_input_mode": normalize_state_input_mode(model_args.state_input_mode),
            "torch_dtype": torch_dtype,
        }, {
            "expected_config_values": {
                "action_horizon": int(action_horizon),
            },
        }

    @classmethod
    def export_init_checkpoint(cls, **kwargs: Any) -> str:
        """Export a self-contained Enactive init checkpoint for this model family.

        Training startup calls this through the resolved model class. Subclasses
        own the source-weight mapping; shared ensure code only handles locking,
        existence checks, and validation.
        """

        raise NotImplementedError(f"{cls.__name__} does not implement export_init_checkpoint()")

    def _build_null_understander(self):
        from enactive.modeling.models.common.null_understander import NullUnderstander

        return NullUnderstander()

    def _ensure_stream_modules(
        self,
        *,
        require_understander: bool = True,
        require_generator: bool = True,
    ) -> None:
        missing = []
        invalid = []
        understander = getattr(self, "understander", None)
        generator = getattr(self, "generator", None)
        if require_understander:
            if understander is None:
                missing.append("understander")
            elif not isinstance(understander, torch.nn.Module):
                invalid.append(f"understander={type(understander).__name__}")
        if require_generator:
            if generator is None:
                missing.append("generator")
            elif not isinstance(generator, torch.nn.Module):
                invalid.append(f"generator={type(generator).__name__}")
        if missing or invalid:
            parts = []
            if missing:
                parts.append("missing " + ", ".join(missing))
            if invalid:
                parts.append("invalid " + ", ".join(invalid))
            raise RuntimeError(f"{type(self).__name__} stream module check failed: {'; '.join(parts)}")

    def tie_weights(self):
        super().tie_weights()
        understander = getattr(self, "understander", None)
        if understander is not None and hasattr(understander, "tie_weights"):
            understander.tie_weights()

    def _visual_token_ids(self) -> set[int]:
        """Resolve image/video placeholder token ids from the active VLM config."""
        ids: set[int] = set()
        config_candidates = []
        understander_model = getattr(self, "understander", None)
        if understander_model is not None:
            config_candidates.append(getattr(understander_model, "config", None))
            for name in ("model", "vlm_model"):
                inner_model = getattr(understander_model, name, None)
                if inner_model is not None:
                    config_candidates.append(getattr(inner_model, "config", None))

        for cfg in config_candidates:
            if cfg is None:
                continue
            for attr in ("image_token_id", "image_token_index", "video_token_id", "image_pad_token_id"):
                value = getattr(cfg, attr, None)
                if value is not None:
                    try:
                        ids.add(int(value))
                    except (TypeError, ValueError):
                        pass
        if not ids:
            ids.add(int(self.IMAGE_TOKEN_INDEX))
        return ids

    def _unwrap_vlm_model(self, vlm_model=None):
        understander = getattr(self, "understander", None) if vlm_model is None else vlm_model
        if understander is None:
            return None
        if hasattr(understander, "get_base_model"):
            try:
                understander = understander.get_base_model()
            except Exception:
                pass
        return understander

    def get_understander_decoder_layers(self) -> tuple[torch.nn.Module, ...]:
        """Return ordered text decoder layers for action-gradient routing."""
        backend = getattr(self, "understander_backend", None)
        if backend is None:
            raise ValueError(f"{type(self).__name__} does not expose understander decoder layers")
        adapter = backend.create_layer_aligned_decoder_adapter(self.understander)
        return tuple(adapter.layers(adapter.und_model))

    def _get_understander_visual_module(self):
        """Return the active VLM visual encoder if the backend exposes one."""

        understander = self._unwrap_vlm_model()
        if understander is None:
            return None
        for attr_path in (
            "visual",
            "model.visual",
            "vision_encoder",
            "model.vision_encoder",
            "vision_tower",
            "model.vision_tower",
        ):
            module = understander
            found = True
            for attr in attr_path.split("."):
                module = getattr(module, attr, None)
                if module is None:
                    found = False
                    break
            if found:
                return module
        return None

    def _compute_und_lm_outputs(
        self,
        *,
        und_output: Optional[torch.Tensor],
        lm_labels: Optional[torch.Tensor],
        return_lm_logits: bool = False,
        return_lm_statistics: bool = False,
    ) -> dict:
        """Compute caller-side LM/action-token CE from VLM und hidden states."""
        if und_output is None or lm_labels is None:
            return {}
        base_model = self._unwrap_vlm_model()
        lm_head = getattr(base_model, "lm_head", None)
        if lm_head is None:
            return {}
        logits = lm_head(und_output.to(lm_head.weight.dtype))
        lm_valid_token_count = (lm_labels != -100).sum()
        # Sum CE keeps an autograd connection even when every target is ignored.
        # Clamping only the denominator avoids a device scalar read and gives
        # zero loss/gradients on ranks with no LM targets.
        loss_lm_sum = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            lm_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        loss_lm = loss_lm_sum / lm_valid_token_count.clamp_min(1).to(dtype=loss_lm_sum.dtype)
        outputs = {
            "loss_lm": loss_lm,
            "loss_lm_sum": loss_lm_sum,
            "lm_valid_token_count": lm_valid_token_count,
            "lm_labels": lm_labels,
        }
        if return_lm_logits:
            outputs["lm_logits"] = logits
        if return_lm_statistics:
            outputs.update(lm_statistics(logits, lm_labels))
        return outputs

    def count_lm_valid_tokens(self, batch: dict) -> torch.Tensor:
        """Count the exact input-level LM targets before a training forward."""
        input_ids = batch.get("input_ids")
        attention_mask = batch.get("attention_mask")
        if input_ids is None or attention_mask is None:
            raise KeyError("LM token counting requires input_ids and attention_mask")
        labels = self._shift_lm_labels_for_und(
            input_ids=input_ids,
            labels=batch.get("labels"),
            attention_mask=attention_mask,
        )
        return (labels != -100).sum()

    @staticmethod
    def _causal_lm_outputs_from_mean(
        *,
        loss_lm: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        logits: Optional[torch.Tensor] = None,
        return_lm_statistics: bool = False,
    ) -> dict:
        """Expose sum/count for a causal-LM backend that returned token mean CE."""
        if loss_lm is None or labels is None:
            return {}
        valid_token_count = (labels[:, 1:] != -100).sum()
        if return_lm_statistics:
            if logits is None:
                raise ValueError("Causal LM evaluation statistics require logits from the existing forward")
            statistics = lm_statistics(logits[:, :-1], labels[:, 1:])
            loss_sum = statistics["lm_loss_sum_per_sample"].sum().float()
            return {
                "loss_lm": loss_sum / valid_token_count.clamp_min(1),
                "loss_lm_sum": loss_sum,
                "lm_valid_token_count": valid_token_count,
                **statistics,
            }
        return {
            "loss_lm": loss_lm,
            "loss_lm_sum": loss_lm * valid_token_count.to(dtype=loss_lm.dtype),
            "lm_valid_token_count": valid_token_count,
        }

    def _build_joint_lm_labels(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Next-token CE labels for understander hidden states."""
        labels = input_ids.clone()
        labels[:, :-1] = input_ids[:, 1:]
        labels[:, -1] = -100
        for visual_token_id in self._visual_token_ids():
            labels[input_ids == visual_token_id] = -100
        labels[~attention_mask.bool()] = -100
        return labels

    def _shift_lm_labels_for_und(
        self,
        *,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Shift collator labels to align with same-position understander states."""
        if labels is None:
            return self._build_joint_lm_labels(input_ids, attention_mask)

        shifted = labels.clone()
        shifted[:, :-1] = labels[:, 1:]
        shifted[:, -1] = -100
        for visual_token_id in self._visual_token_ids():
            shifted[input_ids == visual_token_id] = -100
        shifted[~attention_mask.bool()] = -100
        return shifted

    @staticmethod
    def _align_sequence_for_geometry_und(
        sequence: Optional[torch.Tensor],
        *,
        und_len: int,
        geometry_token_spans: Optional[torch.Tensor],
        geometry_token_count: Optional[int],
        fill_value: int,
        mask_position_before_span: bool = False,
    ) -> Optional[torch.Tensor]:
        """Align a token-level sequence with a geometry-expanded und stream."""

        if sequence is None:
            return None
        seq_len = int(sequence.shape[1])
        if seq_len == und_len:
            return sequence

        if geometry_token_spans is None or geometry_token_count is None:
            if seq_len < und_len:
                pad = torch.full(
                    (sequence.shape[0], und_len - seq_len),
                    int(fill_value),
                    dtype=sequence.dtype,
                    device=sequence.device,
                )
                return torch.cat([sequence, pad], dim=1)
            raise ValueError(f"sequence length {seq_len} exceeds und length {und_len}")

        spans = geometry_token_spans.to(device=sequence.device, dtype=torch.long)
        if spans.shape != (sequence.shape[0], 2):
            raise ValueError(f"geometry_token_spans must have shape {(sequence.shape[0], 2)}, got {tuple(spans.shape)}")

        aligned_rows = []
        for b in range(sequence.shape[0]):
            start = int(spans[b, 0].item())
            end = int(spans[b, 1].item())
            if start < 0 or end <= start or end > seq_len:
                raise ValueError(
                    f"Invalid geometry token span for sample {b}: ({start}, {end}) with sequence length {seq_len}"
                )
            before = sequence[b, :start]
            if mask_position_before_span and before.numel() > 0:
                before = before.clone()
                before[-1] = int(fill_value)
            geometry_fill = torch.full(
                (int(geometry_token_count),),
                int(fill_value),
                dtype=sequence.dtype,
                device=sequence.device,
            )
            aligned_rows.append(torch.cat([before, geometry_fill, sequence[b, end:]], dim=0))

        aligned = torch.nn.utils.rnn.pad_sequence(
            aligned_rows,
            batch_first=True,
            padding_value=int(fill_value),
        )
        aligned_len = int(aligned.shape[1])
        if aligned_len < und_len:
            pad = torch.full(
                (aligned.shape[0], und_len - aligned_len),
                int(fill_value),
                dtype=aligned.dtype,
                device=aligned.device,
            )
            aligned = torch.cat([aligned, pad], dim=1)
        elif aligned_len > und_len:
            raise ValueError(f"aligned sequence length {aligned_len} exceeds und length {und_len}")
        return aligned

    @staticmethod
    def _pool_last_visible_und_hidden(
        und_output: torch.Tensor,
        und_pad_mask: Optional[torch.Tensor],
        und_ar_mask: Optional[torch.Tensor] = None,
        gen_block_threshold: int | torch.Tensor = 1,
    ) -> torch.Tensor:
        if und_pad_mask is None:
            visible = torch.ones(und_output.shape[:2], dtype=torch.bool, device=und_output.device)
        else:
            visible = und_pad_mask.to(device=und_output.device, dtype=torch.bool)
        if und_ar_mask is not None:
            ar_mask = und_ar_mask.to(device=und_output.device)
            policy_visible = build_generator_visible_und_mask(
                ar_mask,
                und_pad_mask=visible,
                gen_block_threshold=gen_block_threshold,
            )
            has_policy_visible = policy_visible.any(dim=1, keepdim=True)
            visible = torch.where(has_policy_visible, policy_visible, visible)
        positions = torch.arange(visible.shape[1], device=visible.device).unsqueeze(0)
        last_indices = torch.where(visible, positions, torch.full_like(positions, -1)).amax(dim=1)
        last_indices = last_indices.clamp(min=0)
        batch_indices = torch.arange(und_output.shape[0], device=und_output.device)
        return und_output[batch_indices, last_indices]

    def resolve_action_dim(self) -> int:
        """Return the canonical model width; families with nested configs own that layout."""
        action_dim = int(self.config.action_dim)
        if action_dim <= 0:
            raise ValueError(f"{type(self).__name__} action_dim must be positive")
        return action_dim

    def validate_training_action_dim(self, requested: int) -> None:
        actual = self.resolve_action_dim()
        if actual != int(requested):
            raise ValueError(
                f"{type(self).__name__} checkpoint action_dim={actual} does not match configured "
                f"action_dim={requested}; use a checkpoint with matching generator dimensions"
            )

    def _update_generator_config(self, values: Mapping[str, Any]) -> None:
        """Family hook for generator config mirrors; absent for understander-only policies."""

    def configure_action_training(
        self,
        overrides: Mapping[str, Any],
        *,
        key_action_horizon=None,
        nondefault_options: frozenset[str] | None = None,
    ) -> None:
        """Reject unsupported action-core settings while allowing shared parser defaults."""
        requested = set(overrides) if nondefault_options is None else nondefault_options
        if requested or key_action_horizon is not None:
            raise ValueError(
                f"{type(self).__name__} has no configurable flow action core: "
                f"unsupported options={sorted(requested)}, key_action_horizon={key_action_horizon}"
            )

    def configure_action_data(
        self,
        *,
        action_horizon: int,
        trajectory_representation: str,
        prompt_path: str | None,
        tokenizer_path: str | None = None,
        embodiment: str | None = None,
    ) -> None:
        from enactive.core.common.action_representation import STEP_DELTA

        self.validate_training_action_horizon(action_horizon)
        values = {
            "trajectory_representation": trajectory_representation,
            "use_absolute_trajectory": trajectory_representation != STEP_DELTA,
        }
        for name, value in values.items():
            setattr(self.config, name, value)
        self._update_generator_config(values)
        # Bind the explicit training recipe before a save can interpret its
        # basename relative to the model's initialization checkpoint.
        self.config.prompt_path = os.path.abspath(os.path.expanduser(prompt_path)) if prompt_path else prompt_path
        if tokenizer_path:
            self.config.tokenizer_path = tokenizer_path
        if embodiment:
            self.config.embodiment_tag = embodiment

    def set_action_normalization(self, stats: dict | None) -> None:
        """Family hook for action-core normalization, distinct from dataset normalization."""

    def action_normalization_bounds(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Bounds consumed by history-token quantization, when the action core supplies them."""
        return None

    def _configure_action_modules(self, policy: ModelTrainingPolicy) -> None:
        """Family hook for generator/bridge trainability and permanently frozen components."""

    def configure_policy_input_runtime(
        self,
        *,
        checkpoint,
        manifest: dict[str, Any],
        num_inference_steps: int,
        prompt_path=None,
    ) -> dict[str, Any]:
        from enactive.modeling.models.common.policy_runtime import (
            configure_default_policy_input_runtime,
        )

        return configure_default_policy_input_runtime(
            self,
            checkpoint=checkpoint,
            manifest=manifest,
            num_inference_steps=num_inference_steps,
            prompt_path=prompt_path,
        )

    def configure_inference_runtime(
        self,
        *,
        compile_mode: str = "none",
        training: bool = False,
    ) -> dict[str, str]:
        """Apply process-local inference execution options after model loading.

        The base contract keeps eager execution as the default. Model families
        that own a safe tensor-only compiled path override this hook; runtime
        options never alter checkpoint identity or training behavior.
        """

        mode = str(compile_mode).strip().lower()
        if mode == "none":
            return {"compile_mode": mode}
        if training:
            raise ValueError("Inference compilation cannot be enabled while the model is training")
        raise ValueError(f"Model family {type(self).__name__} does not support inference.compile_mode={mode!r}")

    def build_policy_inputs(
        self,
        *,
        instruction: str,
        rgb_views,
        proprio_state,
        device: torch.device,
        visual_memory_frames=None,
        visual_memory_states=None,
        visual_memory_frame_gaps=None,
    ) -> dict[str, Any]:
        from enactive.modeling.models.common.policy_runtime import build_default_policy_inputs

        return build_default_policy_inputs(
            self,
            instruction=instruction,
            rgb_views=rgb_views,
            proprio_state=proprio_state,
            device=device,
            visual_memory_frames=visual_memory_frames,
            visual_memory_states=visual_memory_states,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
        )

    def build_policy_inputs_batch(
        self,
        *,
        instructions: list[str],
        rgb_views: dict[str, Any],
        proprio_state: Any,
        device: torch.device,
    ) -> dict[str, Any]:
        return build_policy_inputs_by_row(
            self, instructions=instructions, rgb_views=rgb_views, proprio_state=proprio_state, device=device
        )

    def infer_policy(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from enactive.modeling.models.common.policy_runtime import infer_default_policy

        return infer_default_policy(self, inputs)

    def decode_policy_actions(
        self,
        output: dict[str, Any],
        *,
        proprio_state,
    ):
        from enactive.modeling.models.common.policy_runtime import decode_default_policy_actions

        return decode_default_policy_actions(
            self,
            output,
            proprio_state=proprio_state,
        )

    # ------------------------------------------------------------------
    # Understander (VLM) initialisation — shared by layerwise/conditioned paths.
    # ------------------------------------------------------------------
    def _init_understander(self, config: EnactiveConfig):
        """Create the HF VLM module and optionally apply LoRA.

        This is the *only* VLM creation path — both ConditionedModel and LayerwiseModel
        call it, keeping the VLM bootstrap code DRY. Variants whose
        understander is not a HuggingFace VLM (e.g. the generator-owned identity stream) skip
        this method entirely and assign ``self.understander`` themselves.
        """
        has_understander_weights = bool(getattr(config, "has_understander_weights", False))
        if has_understander_weights:
            vlm_config = config.vlm_config.copy() if isinstance(config.vlm_config, dict) else {}
            vlm_config.pop("model_path", None)
            vlm_config["processor_path"] = "."
            # Hugging Face has resolved the requested/archived load dtype.
            # A bootstrap VLM dtype must not downcast self-contained weights.
            vlm_config["dtype"] = getattr(config, "dtype", None)
            if hasattr(config, "_name_or_path") and config._name_or_path is not None:

                def _resolve(path):
                    return path if os.path.isabs(path) else os.path.normpath(os.path.join(config._name_or_path, path))

                if "processor_path" in vlm_config:
                    vlm_config["processor_path"] = _resolve(vlm_config["processor_path"])
        else:
            vlm_config = config.vlm_config.copy() if isinstance(config.vlm_config, dict) else {}

        self.understander_backend = build_understander_backend(
            getattr(config, "understander_backend", None)
            or (vlm_config.get("backend") if isinstance(vlm_config, dict) else None)
        )
        vlm_config.setdefault("backend", self.understander_backend.name)
        if hasattr(config, "understander_backend"):
            config.understander_backend = self.understander_backend.name
        EnactiveConfig.validate_composition(config)
        self.understander_processor = None
        try:
            self.understander_processor = self.understander_backend.load_processor_from_config(vlm_config)
        except Exception as e:
            rank0_print(f"[{type(self).__name__}] Warning: failed to load VLM processor: {e}")

        self.understander, self.understander_dtype = self.understander_backend.load_model_from_config(vlm_config)
        if hasattr(self.understander, "config"):
            self.understander.config.output_hidden_states = True
        if has_understander_weights and hasattr(self.understander, "tie_weights"):
            try:
                self.understander.tie_weights()
            except Exception:
                pass
        if hasattr(self.understander, "hf_device_map"):
            self.hf_device_map = self.understander.hf_device_map

        if hasattr(config, "peft_config") and config.peft_config:
            tag = "saved checkpoint" if has_understander_weights else "init"
            self._apply_lora(config, tag=tag)
        if has_understander_weights:
            rank0_print(f"[{type(self).__name__}] Loaded VLM from self-contained checkpoint weights")

    def _init_understander_runtime(
        self,
        *,
        visual_memory=None,
        geometry_memory=None,
        prepare_model: bool = True,
    ):
        understander = getattr(self, "understander", None)
        backend = getattr(self, "understander_backend", None)
        if understander is None or backend is None:
            return None
        runtime = backend.create_understander_runtime(
            understander,
            visual_memory=visual_memory,
            geometry_memory=geometry_memory,
        )
        self.understander_runtime = runtime
        object.__setattr__(understander, "enactive_runtime", runtime)
        if prepare_model:
            runtime.prepare_model()
        return runtime

    def prepare_understander_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        runtime = getattr(self, "understander_runtime", None)
        if runtime is not None:
            runtime.prepare_processor_for_visual_memory(
                processor,
                visual_memory=visual_memory,
                num_frames=num_frames,
                logger=logger,
            )
        backend = getattr(self, "understander_backend", None)
        if runtime is None and backend is not None and hasattr(backend, "prepare_processor_for_visual_memory"):
            backend.prepare_processor_for_visual_memory(
                processor,
                visual_memory=visual_memory,
                num_frames=num_frames,
                logger=logger,
            )
        if backend is not None and hasattr(backend, "prepare_processor_for_prompt"):
            backend.prepare_processor_for_prompt(processor, model_config=self.config)

    def set_visual_memory_config(self, visual_memory_config):
        from enactive.modeling.components.visual_memory import normalize_visual_memory_config

        resolved = normalize_visual_memory_config(visual_memory_config)
        EnactiveConfig.validate_composition(self.config, visual_memory=resolved)
        self._validate_observation_history(resolved)
        self.config.visual_memory = resolved
        runtime = getattr(self, "understander_runtime", None)
        if runtime is not None:
            runtime.set_visual_memory_config(self.config.visual_memory)
            rank0_print(
                f"[{type(self).__name__}] visual_memory.type={self.config.visual_memory['type']} (understander runtime)"
            )

    def set_geometry_memory_config(self, geometry_memory_config):
        """Build / rebuild shared geometry-memory modules on the understander."""
        from enactive.modeling.components.geometry_memory import (
            GeometryTokenProjector,
            build_geometry_memory_encoder,
            normalize_geometry_memory_config,
        )

        resolved = normalize_geometry_memory_config(geometry_memory_config)
        EnactiveConfig.validate_composition(self.config, geometry_memory=resolved)
        self.config.geometry_memory = resolved
        understander = getattr(self, "understander", None)
        if understander is None:
            return
        und_hidden_size = getattr(self, "_und_hidden_size", None)
        if und_hidden_size is None:
            und_hidden_size = getattr(getattr(understander, "config", None), "hidden_size", None)
        understander.geometry_memory = build_geometry_memory_encoder(self.config.geometry_memory)
        understander.geometry_projector = GeometryTokenProjector(
            output_dim=int(und_hidden_size) if und_hidden_size is not None else None,
            input_dim=self.config.geometry_memory.get("projector", {}).get("input_dim"),
            dropout=float(self.config.geometry_memory.get("projector", {}).get("dropout", 0.0)),
        )
        runtime = getattr(self, "understander_runtime", None)
        if runtime is not None:
            runtime.set_geometry_memory_config(self.config.geometry_memory)
        if self.config.geometry_memory.get("enabled"):
            rank0_print(
                f"[{type(self).__name__}] geometry_memory.type={self.config.geometry_memory['type']} "
                f"(projector input_dim={self.config.geometry_memory.get('projector', {}).get('input_dim')})"
            )

    def set_cognitive_map_config(self, cognitive_map_config) -> None:
        """Store the shared CognitiveMap plugin config on any Enactive model.

        Models with an understander embedding space may override or extend this
        to build runtime modules. The config itself is common and checkpointed
        for every model family.
        """
        from enactive.modeling.components.cognitive_map import build_cognitive_map_encoder, normalize_cognitive_map_config

        cfg = normalize_cognitive_map_config(cognitive_map_config)
        EnactiveConfig.validate_composition(self.config, cognitive_map=cfg)
        self.config.cognitive_map = cfg

        understander = getattr(self, "understander", None)
        if understander is None:
            self.cognitive_map = build_cognitive_map_encoder(cfg, und_hidden_size=1, visual_input_dim=None)
            return

        und_hidden_size = getattr(self, "_und_hidden_size", None)
        if und_hidden_size is None:
            und_hidden_size = getattr(getattr(understander, "config", None), "hidden_size", None)
        und_hidden_size = int(und_hidden_size or 1)
        visual_input_dim = (
            und_hidden_size if bool(cfg.get("enabled", False)) and bool(cfg.get("use_visual", True)) else None
        )
        encoder = build_cognitive_map_encoder(
            cfg,
            und_hidden_size=und_hidden_size,
            visual_input_dim=visual_input_dim,
        )

        embeddings = None
        if hasattr(understander, "get_input_embeddings"):
            embeddings = understander.get_input_embeddings()
        if embeddings is None and hasattr(understander, "embed_tokens"):
            embeddings = understander.embed_tokens
        if embeddings is not None and hasattr(embeddings, "weight"):
            encoder.to(device=embeddings.weight.device, dtype=embeddings.weight.dtype)
        self.cognitive_map = encoder
        if cfg.get("enabled", False):
            rank0_print(
                f"[{type(self).__name__}] cognitive_map.type={cfg['type']} "
                f"(slots={cfg.get('num_slots')}, tokens={cfg.get('num_tokens')})"
            )

    def _project_geometry_memory(
        self,
        *,
        geometry_memory_pixel_values=None,
        geometry_memory_pose_delta=None,
        geometry_memory_frame_gaps=None,
        geometry_memory_arc_gap_m=None,
        geometry_memory_intrinsics=None,
        target_device=None,
    ) -> dict[str, torch.Tensor]:
        if geometry_memory_pixel_values is None or not self.config.geometry_memory.get("enabled", False):
            return {}
        understander = getattr(self, "understander", None)
        geometry_memory = getattr(understander, "geometry_memory", None)
        geometry_projector = getattr(understander, "geometry_projector", None)
        if geometry_memory is None or geometry_projector is None:
            return {}

        embeddings = None
        if understander is not None and hasattr(understander, "get_input_embeddings"):
            embeddings = understander.get_input_embeddings()
        if embeddings is None and hasattr(understander, "embed_tokens"):
            embeddings = understander.embed_tokens
        if embeddings is None or not hasattr(embeddings, "weight"):
            raise RuntimeError(f"{type(self).__name__} understander does not expose input embeddings")

        embedding_weight = embeddings.weight
        output = geometry_memory(
            geometry_memory_pixel_values,
            pose_delta=geometry_memory_pose_delta,
            frame_gaps=geometry_memory_frame_gaps,
            arc_gap_m=geometry_memory_arc_gap_m,
            intrinsics=geometry_memory_intrinsics,
        )
        return geometry_projector(
            output,
            target_dtype=embedding_weight.dtype,
            target_device=target_device or embedding_weight.device,
            target_dim=embedding_weight.shape[-1],
        )

    def set_state_input_mode(self, mode: str) -> str:
        from enactive.modeling.models.common.state_input import normalize_state_input_mode

        resolved = normalize_state_input_mode(mode)
        EnactiveConfig.validate_composition(self.config, state_input_mode=resolved)
        self._update_generator_config({"state_input_mode": resolved})
        self.config.state_input_mode = resolved
        return resolved

    def set_understander_state_prompt_dims(self, dims: Any) -> int:
        """Persist the state-prompt width used by training on the checkpoint config."""

        from enactive.modeling.models.common.state_input import normalize_understander_state_prompt_dims

        resolved = normalize_understander_state_prompt_dims(dims)
        self.config.understander_state_prompt_dims = resolved
        return resolved

    def get_stream_capabilities(self) -> EnactiveStreamCapabilities:
        return self.stream_capabilities

    def requires_understanding_prompt_sync(self) -> bool:
        """Whether inference must rebuild prompt ids from the same processor call as vision tensors."""
        return bool(self.get_stream_capabilities().understanding_prompt_sync_required)

    def uses_generator_images(self) -> bool:
        """Whether external inference should prepare image history for the generator stream."""
        return bool(self.get_stream_capabilities().uses_generator_images)

    def supports_understander_visibility_mask(self) -> bool:
        return bool(self.get_stream_capabilities().supports_understander_visibility_mask)

    def supports_generator_label_context(self) -> bool:
        return bool(self.get_stream_capabilities().supports_generator_label_context)

    def supports_knowledge_insulation(self) -> bool:
        return bool(self.get_stream_capabilities().supports_knowledge_insulation)

    def supports_action_context_tokens(self) -> bool:
        return bool(self.get_stream_capabilities().supports_action_context_tokens)

    def supports_lm_loss(self) -> bool:
        return bool(self.get_stream_capabilities().supports_lm_loss)

    def supports_visual_memory(self) -> bool:
        return bool(self.get_stream_capabilities().supports_visual_memory)

    def supports_geometry_memory(self) -> bool:
        return bool(self.get_stream_capabilities().supports_geometry_memory)

    def supports_history_action_tokens(self) -> bool:
        return bool(self.get_stream_capabilities().supports_history_action_tokens)

    def supports_discrete_action_classifier(self) -> bool:
        return bool(self.get_stream_capabilities().supports_discrete_action_classifier)

    def supports_action_sampling_postprocess(self) -> bool:
        return bool(self.get_stream_capabilities().supports_action_sampling_postprocess)

    def set_knowledge_insulation(self, enabled: bool) -> bool:
        requested = bool(enabled)
        if requested and not self.supports_knowledge_insulation():
            raise ValueError(f"{type(self).__name__} does not support knowledge insulation")
        self.config.enable_knowledge_insulation = requested
        self._update_generator_config({"enable_knowledge_insulation": requested})
        return requested

    def filter_generator_sampling_kwargs(
        self,
        kwargs: Mapping[str, object] | None = None,
        **overrides,
    ) -> dict[str, object]:
        """Keep generator-specific inference kwargs accepted by this model."""
        return self.get_stream_capabilities().filter_generator_sampling_kwargs(kwargs, **overrides)

    def _discrete_action_classifier(self):
        generator = getattr(self, "generator", None)
        classifier = getattr(generator, "discrete_action_classifier", None)
        if classifier is not None:
            return classifier
        return getattr(self, "discrete_action_classifier", None)

    def _discrete_action_classifier_input_dim(self) -> int | None:
        hidden_size = getattr(self, "_und_hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
        understander = getattr(self, "understander", None)
        config = getattr(understander, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        return int(hidden_size) if hidden_size is not None else None

    def _set_discrete_action_classifier_module(self, classifier) -> None:
        generator = getattr(self, "generator", None)
        if generator is not None:
            setattr(generator, "discrete_action_classifier", classifier)
        else:
            setattr(self, "discrete_action_classifier", classifier)

    def set_discrete_action_classifier_config(self, discrete_action_classifier_config):
        """Build / rebuild the shared auxiliary next-action classifier."""

        from enactive.modeling.components.discrete_action_head import (
            build_discrete_action_classifier,
            normalize_discrete_action_classifier_config,
        )

        cfg = normalize_discrete_action_classifier_config(discrete_action_classifier_config)
        if cfg.get("enabled", False) and not self.supports_discrete_action_classifier():
            raise ValueError(f"{type(self).__name__} does not support discrete_action_classifier")
        self.config.discrete_action_classifier = cfg
        input_dim = self._discrete_action_classifier_input_dim()
        if input_dim is None and cfg.get("enabled", False):
            raise RuntimeError(f"{type(self).__name__} cannot resolve understander hidden size")
        classifier = build_discrete_action_classifier(cfg, input_dim=int(input_dim or 1))
        self._set_discrete_action_classifier_module(classifier)
        if classifier is not None:
            target_dtype = getattr(self, "_target_dtype", None)
            if target_dtype is None:
                target_dtype = getattr(self, "compute_dtype", None)
            if target_dtype is not None:
                classifier.to(dtype=target_dtype)
            rank0_print(
                f"[{type(self).__name__}] discrete_action_classifier enabled: "
                f"classes={cfg['num_classes']}, weight={cfg['loss_weight']}"
            )
        return classifier

    def _compute_discrete_action_outputs(
        self,
        *,
        outputs: dict,
        und_output: Optional[torch.Tensor],
        und_pad_mask: torch.Tensor,
        action_input=None,
        und_ar_mask: Optional[torch.Tensor] = None,
        gen_block_threshold: int | torch.Tensor = 1,
        add_loss: bool = True,
        detach_logits: bool = True,
    ) -> dict:
        classifier = self._discrete_action_classifier()
        if classifier is None or und_output is None:
            return outputs
        if und_pad_mask is None:
            und_pad_mask = torch.ones(
                und_output.shape[:2],
                dtype=torch.bool,
                device=und_output.device,
            )
        elif und_pad_mask.ndim == 1:
            und_pad_mask = und_pad_mask.unsqueeze(0)
        if und_ar_mask is not None and und_ar_mask.ndim == 1:
            und_ar_mask = und_ar_mask.unsqueeze(0)
        hidden = self._pool_last_visible_und_hidden(
            und_output,
            und_pad_mask,
            und_ar_mask,
            gen_block_threshold,
        )
        logits = classifier(hidden)
        pred = logits.detach().argmax(dim=-1) if detach_logits else logits.argmax(dim=-1)
        outputs["discrete_action_logits"] = logits.detach() if detach_logits else logits
        outputs["discrete_action_pred"] = pred

        if not add_loss:
            return outputs
        if isinstance(action_input, Mapping):
            target = action_input.get("discrete_action_target")
        else:
            target = getattr(action_input, "discrete_action_target", None)
        if target is None:
            return outputs
        loss_discrete_action = classifier.compute_loss(logits, target.to(hidden.device))
        loss_discrete_action_weighted = classifier.loss_weight * loss_discrete_action
        outputs["loss_discrete_action"] = loss_discrete_action
        outputs["loss_discrete_action_weighted"] = loss_discrete_action_weighted
        if "loss_action_per_sample" in outputs:
            per_sample = classifier.compute_loss(logits, target, reduction="none")
            outputs["loss_discrete_action_per_sample"] = per_sample
            outputs["loss_per_sample"] = (
                outputs.get("loss_per_sample", outputs["loss_action_per_sample"]) + classifier.loss_weight * per_sample
            )
        if "loss" in outputs:
            outputs["loss"] = outputs["loss"] + loss_discrete_action_weighted
        return outputs

    @torch.no_grad()
    def _predict_discrete_action_from_hidden(
        self,
        outputs: dict,
        *,
        und_output: Optional[torch.Tensor],
        und_pad_mask: Optional[torch.Tensor],
        und_ar_mask: Optional[torch.Tensor] = None,
        gen_block_threshold: int | torch.Tensor = 1,
    ) -> dict:
        return self._compute_discrete_action_outputs(
            outputs=outputs,
            und_output=und_output,
            und_pad_mask=und_pad_mask,
            und_ar_mask=und_ar_mask,
            gen_block_threshold=gen_block_threshold,
            add_loss=False,
            detach_logits=False,
        )

    def _apply_action_sampling_postprocess(self, run_once, **sampling_kwargs):
        from enactive.modeling.models.common.action_sampling import apply_action_sampling_postprocess

        if not self.supports_action_sampling_postprocess():
            filtered = {
                key: value
                for key, value in sampling_kwargs.items()
                if key in {"num_samples", "smooth_sigma", "chunk_ensemble", "act_lambda"}
                and value not in (None, 0, 0.0, 1)
            }
            if filtered:
                raise ValueError(
                    f"{type(self).__name__} does not support action sampling postprocess: {sorted(filtered)}"
                )
            return BatchFeature(data=dict(run_once()))
        return apply_action_sampling_postprocess(run_once, **sampling_kwargs)

    def _apply_lora(self, config: EnactiveConfig, tag: str = ""):
        rank0_print(f"[{type(self).__name__}] Detected LoRA config ({tag}), applying LoRA to understander...")
        self.understander = self.understander_backend.apply_lora(
            self.understander,
            peft_config=dict(config.peft_config),
        )
        rank0_print(f"[{type(self).__name__}] LoRA applied successfully")

    @staticmethod
    def _is_lora_module(module: torch.nn.Module | None) -> bool:
        return module is not None and hasattr(module, "peft_config")

    @staticmethod
    def _set_only_lora_parameters_trainable(module: torch.nn.Module) -> None:
        module.requires_grad_(False)
        for name, parameter in module.named_parameters():
            if "lora_" in name or ".modules_to_save." in name:
                parameter.requires_grad_(True)

    def apply_understander_lora(self, *, r: int, alpha: int, dropout: float) -> None:
        """Apply a runtime-selected adapter before distributed model wrapping."""
        understander = getattr(self, "understander", None)
        if understander is None:
            raise ValueError(f"{type(self).__name__} does not expose an understander for LoRA")
        if self._is_lora_module(understander):
            self._set_only_lora_parameters_trainable(understander)
            return
        understander.requires_grad_(False)
        self.understander = self.understander_backend.apply_lora(
            understander,
            r=int(r),
            alpha=int(alpha),
            dropout=float(dropout),
        )
        refresh = getattr(self, "refresh_understander_binding", None)
        if callable(refresh):
            refresh(refresh_generator=False)

    def _after_understander_lora_configured(self) -> None:
        """Family hook for model-owned parameters that remain trainable with LoRA."""

    def _validate_training_modules(self) -> None:
        cfg = getattr(getattr(self, "config", None), "visual_memory", None)
        understander = getattr(self, "understander", None)
        if resolve_visual_memory_type(cfg) != "video_vit" or understander is None:
            return
        names = [name for name, _ in understander.named_parameters()]
        runtime = getattr(self, "understander_runtime", None)
        markers = (
            runtime.visual_memory_trainable_markers(cfg)
            if runtime is not None and hasattr(runtime, "visual_memory_trainable_markers")
            else {
                "temporal_attn": ".temporal_attn.",
                "temporal_norm1": ".temporal_norm1.",
                "temporal_pose_proj": ".temporal_pose_proj.",
            }
        )
        missing = [label for label, marker in markers.items() if not any(marker in name for name in names)]
        if missing:
            raise RuntimeError(
                "video_vit trainable temporal modules are not registered before optimizer creation: "
                f"missing={missing}. Call visual_memory.prepare_model(understander) during model init."
            )

    def _apply_understander_training_invariants(self) -> None:
        cfg = getattr(getattr(self, "config", None), "visual_memory", None)
        if resolve_visual_memory_type(cfg) != "video_vit":
            return
        runtime = self.understander_runtime
        runtime.visual_memory_host.freeze_replaced_spatial_attention(self.understander)

    def configure_training(self, policy: ModelTrainingPolicy) -> None:
        """Apply the default layerwise/conditioned component policy before Trainer creation."""
        if str(policy.train_architecture).strip().lower() != "full":
            raise ValueError(f"{type(self).__name__} does not support train_architecture={policy.train_architecture!r}")
        if policy.use_understander_lora and not policy.tune_understander:
            raise ValueError("use_understander_lora=true requires tune_understander=true")

        self._validate_training_modules()
        understander = getattr(self, "understander", None)
        if understander is not None:
            if policy.use_understander_lora:
                self.apply_understander_lora(
                    r=policy.lora_r,
                    alpha=policy.lora_alpha,
                    dropout=policy.lora_dropout,
                )
                self._after_understander_lora_configured()
            elif self._is_lora_module(understander) and policy.tune_understander:
                raise ValueError(
                    "checkpoint contains understander LoRA adapters but runtime disables "
                    "use_understander_lora; resume with the matching LoRA runtime"
                )
            else:
                understander.requires_grad_(bool(policy.tune_understander))

        self._configure_action_modules(policy)

        self._apply_understander_training_invariants()
        if policy.freeze_understander_visual_encoder:
            visual = self._get_understander_visual_module()
            if visual is None:
                raise ValueError(f"{type(self).__name__} cannot resolve its understander visual encoder")
            visual.requires_grad_(False)
            visual.eval()

        # The current policy owns every stream, including an explicit off after a prior enable.
        self.gradient_checkpointing_disable()
        if policy.use_gradient_checkpointing:
            self.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
                understander=bool(policy.gradient_checkpointing_understander),
                generator=bool(policy.gradient_checkpointing_generator),
            )
        self.train()
        if policy.freeze_understander_visual_encoder:
            self._get_understander_visual_module().eval()

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------
    def _load_prompt_config(self):
        """Load prompt config module to obtain coordinate regex."""
        target_path = getattr(self.config, "prompt_path", None)
        if target_path is None:
            return None
        try:
            return resolve_coordinate_regex(target_path)
        except Exception as e:
            rank0_print(f"[{type(self).__name__}] Warning: Failed to load prompt config: {e}")
        return None

    def _auto_prepare_action_input_for_policy(
        self,
        action_input: Optional[BatchFeature],
        generator_state=None,
        understander_state=None,
        inject_rel_pose_generator: Optional[bool] = None,
        state_min=None,
        state_max=None,
        normalizer=None,
        logger=None,
    ):
        from enactive.modeling.models.common.action_input import (
            maybe_inject_relative_pose_into_action_input,
            resolve_inject_rel_pose_generator,
            ensure_inject_rel_pose_generator_consistency,
        )

        if action_input is None:
            return action_input
        if inject_rel_pose_generator is None:
            enabled = resolve_inject_rel_pose_generator(default=False, model_config=self.config, prefer_env=False)
        else:
            enabled = bool(inject_rel_pose_generator)
            ensure_inject_rel_pose_generator_consistency(
                runtime_enabled=enabled,
                model_config=self.config,
                source="model_api",
            )
        if (state_min is None or state_max is None) and normalizer is not None:
            state_min = getattr(normalizer, "relpose_state_min", None)
            state_max = getattr(normalizer, "relpose_state_max", None)
        return maybe_inject_relative_pose_into_action_input(
            action_input=action_input,
            generator_state=generator_state,
            understander_state=understander_state,
            enabled=enabled,
            logger=logger,
            inplace=True,
            state_min=state_min,
            state_max=state_max,
        )

    def set_action_tokenizer(self, tok) -> None:
        """Attach the action tokenizer to the understander stream."""
        understander = getattr(self, "understander", None)
        if understander is None:
            raise RuntimeError(f"{type(self).__name__} has no understander stream for action tokenizer")
        object.__setattr__(understander, "action_tokenizer", tok)

    def get_action_tokenizer(self):
        understander = getattr(self, "understander", None)
        if understander is None:
            return None
        return getattr(understander, "action_tokenizer", None)

    def _history_action_token_ids(
        self,
        past_actions: torch.Tensor,
        history_action_bounds=None,
    ) -> list[list[int]]:
        act_tok = self.get_action_tokenizer()
        if act_tok is None:
            raise RuntimeError(
                "full_cot_hist_act inference requires an action tokenizer. "
                "Call model.set_action_tokenizer(tok) before inference."
            )

        tokenizer = self.understander_processor.tokenizer
        bounds = history_action_bounds if history_action_bounds is not None else self.action_normalization_bounds()
        if bounds is not None:
            action_min, action_max = (
                torch.as_tensor(value, dtype=torch.float32, device=past_actions.device) for value in bounds
            )
            dim = int(action_min.shape[-1])
            safe_diff = (action_max - action_min).clamp(min=1e-6)
            past_norm = ((past_actions.float()[..., :dim] - action_min) / safe_diff * 2.0 - 1.0).clamp(-1.0, 1.0)
        else:
            past_norm = past_actions.float().clamp(-1.0, 1.0)

        token_names = act_tok.special_token_names
        delimiters = act_tok.delimiter_names
        hist_start_id = tokenizer.convert_tokens_to_ids(delimiters["hist_start"])
        hist_end_id = tokenizer.convert_tokens_to_ids(delimiters["hist_end"])

        hist_ids = []
        for batch_idx in range(int(past_norm.shape[0])):
            codes = act_tok.encode_hist(past_norm[batch_idx])
            sample_ids = [tokenizer.convert_tokens_to_ids(token_names[code]) for code in codes]
            hist_ids.append([hist_start_id] + sample_ids + [hist_end_id])
        return hist_ids

    def _inject_history_action_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_actions: Optional[torch.Tensor],
        history_action_bounds=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if past_actions is None:
            return input_ids, attention_mask

        hist_ids = self._history_action_token_ids(past_actions, history_action_bounds)
        tokenizer = self.understander_processor.tokenizer
        act_tok = self.get_action_tokenizer()
        if act_tok is None:
            raise RuntimeError("Action tokenizer is not attached to the understander stream.")
        hist_start_id = tokenizer.convert_tokens_to_ids(act_tok.delimiter_names["hist_start"])
        vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

        new_ids_list = []
        new_mask_list = []
        for batch_idx in range(int(input_ids.shape[0])):
            ids_b = input_ids[batch_idx]
            mask_b = attention_mask[batch_idx]
            if bool((ids_b == hist_start_id).any()):
                new_ids_list.append(ids_b)
                new_mask_list.append(mask_b)
                continue

            hist_t = torch.tensor(hist_ids[batch_idx], dtype=ids_b.dtype, device=ids_b.device)
            hist_mask = torch.ones(hist_t.shape[0], dtype=mask_b.dtype, device=mask_b.device)

            positions = (ids_b == vision_end_id).nonzero(as_tuple=False)
            insert_pos = int(positions[-1].item() + 1) if len(positions) > 0 else 0

            new_ids_list.append(torch.cat([ids_b[:insert_pos], hist_t, ids_b[insert_pos:]]))
            new_mask_list.append(torch.cat([mask_b[:insert_pos], hist_mask, mask_b[insert_pos:]]))

        max_len = max(t.shape[0] for t in new_ids_list)
        for batch_idx in range(len(new_ids_list)):
            pad_n = max_len - new_ids_list[batch_idx].shape[0]
            if pad_n > 0:
                new_ids_list[batch_idx] = torch.cat(
                    [new_ids_list[batch_idx], new_ids_list[batch_idx].new_full((pad_n,), pad_id)]
                )
                new_mask_list[batch_idx] = torch.cat(
                    [new_mask_list[batch_idx], new_mask_list[batch_idx].new_zeros(pad_n)]
                )

        return torch.stack(new_ids_list), torch.stack(new_mask_list)

    def forward(self, *args: Any, **kwargs: Any):
        """Compute training outputs; every model family owns this contract."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    # ------------------------------------------------------------------
    # Gradient checkpointing
    # ------------------------------------------------------------------
    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs=None,
        understander: bool = True,
        generator: bool = True,
    ):
        if gradient_checkpointing_kwargs is None:
            gradient_checkpointing_kwargs = {}
        tag = type(self).__name__
        for name, enabled in (("understander", understander), ("generator", generator)):
            hook = getattr(getattr(self, name, None), "gradient_checkpointing_enable", None)
            if enabled and callable(hook):
                hook(gradient_checkpointing_kwargs)
                rank0_print(f"[{tag}] Gradient checkpointing enabled for {name}")

    def gradient_checkpointing_disable(self):
        tag = type(self).__name__
        for name in ("understander", "generator"):
            hook = getattr(getattr(self, name, None), "gradient_checkpointing_disable", None)
            if callable(hook):
                hook()
                rank0_print(f"[{tag}] Gradient checkpointing disabled for {name}")
