from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.models.common.flow_matching_config import (
    RETIRED_TRAINING_RTC_FIELDS,
    find_retired_training_rtc_fields,
    normalize_flow_matching_loss_reduction,
)
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
    normalize_generator_attention_layout,
)
from enactive.modeling.models.common.operator_config import reject_retired_mot_configuration_fields
from enactive.modeling.models.common.operator_config import (
    reject_retired_operator_fields,
    validate_saved_operator_config,
)
from enactive.modeling.models.common.layout_config import (
    normalize_training_attention_execution,
    normalize_vision_qkv_layout,
    resolve_saved_training_attention_execution,
)
from enactive.modeling.models.layerwise.components import generator_core_spec
from enactive.modeling.models.layerwise.config import LayerwiseConfig
from enactive.modeling.ops.config import (
    OperatorSelection,
    normalize_operator_selection,
    normalize_operators,
    operators_to_dicts,
)
from enactive.modeling.ops.arithmetic_spec import (
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    RMS_NORM_FP32_EAGER,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    CUSTOM_VISION_ATTENTION,
    HF_VISION_ATTENTION_BACKENDS,
)


_RETIRED_PI_OPERATOR_FIELDS = frozenset(
    {
        "pi_operator_contract",
        "understander_attention_implementation",
        "action_projection_compute_dtype",
        "time_embedding_calculation_dtype",
        "time_input_dtype",
        "time_mlp_compute_dtype",
    }
)

_GENERATOR_OPERATOR_NAMES = ("mot_attention", "prefix_attention", "gated_residual")


def _retired_fields_in_config(config: dict, *, nested: dict | None = None) -> list[str]:
    found = set(_RETIRED_PI_OPERATOR_FIELDS.intersection(config))
    if nested is not None:
        found.update(_RETIRED_PI_OPERATOR_FIELDS.intersection(nested))
    found.update(find_retired_training_rtc_fields(config, nested))
    return sorted(found)


def _raise_on_retired_fields(fields: list[str]) -> None:
    if fields:
        category = "training RTC" if RETIRED_TRAINING_RTC_FIELDS.intersection(fields) else "operator"
        raise ValueError(
            f"Retired Pi {category} fields are not accepted by runtime code: "
            f"{fields}. Rewrite the checkpoint config with "
            "tools/checkpoint/migrate_artifact_schema.py, then use the current "
            "Pi configuration fields directly."
        )


def _config_requires_concrete_vlm_backend(
    config: Mapping[str, Any],
    operators: Mapping[str, OperatorSelection],
) -> bool:
    if normalize_vision_qkv_layout(config.get("vision_qkv_layout")) == "packed":
        return True
    if (
        operators.get("rms_norm") == RMS_NORM_FP32_EAGER
        or (operators.get("pixel_normalization") not in (None, PIXEL_NORM_TENSOR_RESCALE_EAGER))
        or (operators.get("vision_attention_scaling") not in (None, VISION_SCALING_TENSOR_DIVIDE_EAGER))
        or (operators.get("text_embedding_scaling") not in (None, TEXT_SCALING_TENSOR_MULTIPLY_EAGER))
        or (operators.get("rotary_embedding") not in (None, ROTARY_PROVIDER_INHERIT))
        or (operators.get("gelu") not in (None, GELU_FLAX_TANH_EAGER))
        or (operators.get("glu") not in (None, GLU_PRODUCT_EAGER))
    ):
        return True
    if operators.get("vision_attention") in CUSTOM_VISION_ATTENTION:
        return True
    return False


def _hf_vision_attn_value(selection: OperatorSelection) -> str:
    from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key

    return HF_VISION_ATTENTION_BACKENDS.get(selection) or vision_attention_execution_key(selection)


def _apply_vision_attention_to_vlm_config(
    vlm_config: Mapping[str, Any],
    selection: OperatorSelection | None,
    *,
    override: bool = False,
) -> dict[str, Any]:
    config = dict(vlm_config)
    if selection is None:
        return config
    hf_value = _hf_vision_attn_value(selection)
    request = config.get("attn_implementation")
    choices = dict(request) if isinstance(request, Mapping) else ({"": request} if request is not None else {})
    if not override and "vision_config" in choices and choices["vision_config"] != hf_value:
        raise ValueError("Conflicting vision attention selections; configure operators.vision_attention")
    choices["vision_config"] = hf_value
    config["attn_implementation"] = choices
    return config


class ActionFlowConfig(LayerwiseConfig):
    """Layerwise action flow with optional recurrent generator memory."""

    model_type = "layerwise"
    checkpoint_family = "layerwise"
    generator_core = "action_flow"

    def __init__(
        self,
        *,
        action_horizon: int | None = None,
        generator_memory: dict | None = None,
        rlt: dict | None = None,
        rlt_actor: dict | None = None,
        rlt_head: dict | None = None,
        operators: Mapping[str, Any] | None = None,
        flow_matching_loss_reduction: str | None = None,
        vision_qkv_layout: str | None = None,
        training_attention_execution: str | None = None,
        generator_attention_layout: str | None = None,
        dit_config: dict | None = None,
        **kwargs,
    ) -> None:
        from enactive.modeling.components.representation_tokens import normalize_rlt_config

        # Legacy policy checkpoints may contain the former training setting.
        # Consume it without keeping it as an executable model option.
        kwargs.pop("image_training_augmentation", None)
        # Older checkpoints could force a vision input memory format.
        kwargs.pop("vision_input_layout", None)
        reject_retired_operator_fields({**kwargs, "dit_config": dit_config})
        dit_config = deepcopy(dit_config) if dit_config is not None else {}
        generator_cfg = dict(dit_config.get("generator_cfg") or {})
        _raise_on_retired_fields(_retired_fields_in_config(kwargs, nested=generator_cfg))
        reject_retired_mot_configuration_fields(kwargs, generator_cfg)

        spec = generator_core_spec(self.generator_core).operators
        defaults = spec.default_operators()
        nested_ops = normalize_operators(generator_cfg.pop("operators", None), allowed=spec.supported)
        top_ops = normalize_operators(operators, allowed=spec.supported)
        for name in top_ops.keys() & nested_ops.keys():
            if top_ops[name] != nested_ops[name]:
                raise ValueError(
                    f"Conflicting top-level and nested operators.{name}: {top_ops[name].key!r} != {nested_ops[name].key!r}"
                )
        resolved_ops = {**defaults, **nested_ops, **top_ops}

        vlm_config = kwargs.get("vlm_config")
        if vlm_config is not None:
            kwargs["vlm_config"] = _apply_vision_attention_to_vlm_config(
                vlm_config, resolved_ops.get("vision_attention"), override=False
            )

        self.generator_memory = normalize_generator_memory_config(generator_memory)
        recurrent = self.generator_memory["type"] != "none"
        self.rlt = None if rlt is None else normalize_rlt_config(rlt)
        self.rlt_actor = None if rlt_actor is None else dict(rlt_actor)
        self.set_rlt_head(rlt_head)

        for name, value in (
            ("action_horizon", action_horizon),
            ("generator_cfg.action_horizon", generator_cfg.get("action_horizon")),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        nested_action_horizon = generator_cfg.get("action_horizon")
        if action_horizon is not None and nested_action_horizon is not None:
            if int(action_horizon) != int(nested_action_horizon):
                raise ValueError(
                    "Conflicting top-level and generator action_horizon values: "
                    f"{action_horizon!r} != {nested_action_horizon!r}"
                )
        resolved_action_horizon = int(
            action_horizon
            if action_horizon is not None
            else (nested_action_horizon if nested_action_horizon is not None else 16)
        )
        if resolved_action_horizon <= 0:
            raise ValueError(f"action_horizon must be a positive integer, got {resolved_action_horizon}")
        generator_cfg["action_horizon"] = resolved_action_horizon

        nested_layout = generator_cfg.pop("generator_attention_layout", None)
        if "generator_attention_mode" in generator_cfg:
            raise ValueError("generator_attention_mode is unsupported; use generator_attention_layout")
        attention_layout = normalize_generator_attention_layout(
            generator_attention_layout if generator_attention_layout is not None else nested_layout,
            default="full" if recurrent else GENERATOR_ATTENTION_LAYOUT_MATCH_UNDERSTANDER,
        )
        if recurrent and attention_layout != "full":
            raise ValueError("Generator memory requires generator_attention_layout='full'")
        if nested_layout is not None and normalize_generator_attention_layout(nested_layout) != attention_layout:
            raise ValueError("Conflicting top-level and generator attention layout")
        generator_cfg["generator_attention_layout"] = attention_layout

        nested_execution = generator_cfg.pop("training_attention_execution", None)
        execution = resolve_saved_training_attention_execution(training_attention_execution, nested_execution)
        generator_cfg["training_attention_execution"] = execution
        self.training_attention_execution = execution

        nested_reduction = generator_cfg.pop("flow_matching_loss_reduction", None)
        reduction = normalize_flow_matching_loss_reduction(
            flow_matching_loss_reduction if flow_matching_loss_reduction is not None else nested_reduction,
        )
        if nested_reduction is not None and normalize_flow_matching_loss_reduction(nested_reduction) != reduction:
            raise ValueError("Conflicting top-level and nested flow_matching_loss_reduction values")
        self.flow_matching_loss_reduction = reduction
        generator_cfg["flow_matching_loss_reduction"] = reduction

        self.operators = operators_to_dicts(resolved_ops)
        generator_cfg["operators"] = {
            name: dict(self.operators[name]) for name in _GENERATOR_OPERATOR_NAMES if name in self.operators
        }
        dit_config["generator_cfg"] = generator_cfg

        self.vision_qkv_layout = normalize_vision_qkv_layout(vision_qkv_layout)

        super().__init__(
            dit_config=dit_config,
            generator_attention_layout=attention_layout,
            **kwargs,
        )
        self.action_horizon = resolved_action_horizon
        from enactive.modeling.components.vlm.attention_config import VISION_ATTENTION_CONTRACT_VERSION
        from enactive.modeling.components.vlm.names import UNDERSTANDER_BACKEND_SPECS

        if UNDERSTANDER_BACKEND_SPECS.get(self.understander_backend, {}).get("custom_vision_attention_selections"):
            self.vlm_config.setdefault("vision_attention_contract_version", VISION_ATTENTION_CONTRACT_VERSION)
        self.validate_vision_attention_contract()

    def set_rlt_head(self, declaration: dict | None) -> None:
        from enactive.modeling.components.rlt.config import normalize_rlt_head

        if self.rlt_actor is not None and declaration is not None:
            raise ValueError("A policy with an attached rlt_actor cannot also declare a deferred rlt_head")
        self.rlt_head = normalize_rlt_head(declaration, rlt=self.rlt)

    def operator(self, name: str) -> OperatorSelection:
        if name not in self.operators:
            raise KeyError(f"Operator {name!r} is not configured in model.operators")
        return normalize_operator_selection(name, self.operators[name])

    def optional_operator(self, name: str) -> OperatorSelection | None:
        if name not in self.operators:
            return None
        return normalize_operator_selection(name, self.operators[name])

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        validate_saved_operator_config(config_dict)
        if "rlt_head" in kwargs or config_dict.get("rlt_head") is not None:
            overrides = {key: kwargs.pop(key) for key in ("rlt", "rlt_actor", "rlt_head") if key in kwargs}
            config_dict = {**config_dict, **overrides}
        from enactive.modeling.components.vlm.attention_config import validate_vision_attention_contract_version
        from enactive.modeling.components.vlm.names import UNDERSTANDER_BACKEND_SPECS, resolve_understander_backend_name

        vlm = config_dict.get("vlm_config") or {}
        backend = resolve_understander_backend_name(config_dict.get("understander_backend"), vlm.get("backend"))
        selected = {
            **normalize_operators(config_dict.get("operators")),
            **normalize_operators(kwargs.get("operators")),
        }
        if backend is None and _config_requires_concrete_vlm_backend(config_dict, selected):
            raise ValueError(
                "Checkpoint selects backend-owned VLM arithmetic but does not declare understander_backend; "
                "run the explicit checkpoint migration before loading"
            )
        if UNDERSTANDER_BACKEND_SPECS.get(backend, {}).get("custom_vision_attention_selections"):
            validate_vision_attention_contract_version(vlm)
        return super().from_dict(config_dict, **kwargs)

    def validate_vision_attention_contract(self) -> None:
        from enactive.modeling.components.vlm.attention_config import (
            validate_vision_attention_contract_version,
            validate_vision_attention_selection,
            vision_selection_from_vlm_request,
        )
        from enactive.modeling.components.vlm.names import UNDERSTANDER_BACKEND_SPECS

        supported = UNDERSTANDER_BACKEND_SPECS.get(self.understander_backend, {}).get(
            "custom_vision_attention_selections",
            (),
        )
        if supported:
            validate_vision_attention_contract_version(self.vlm_config)
        selection = self.optional_operator("vision_attention")
        if selection is None:
            selection = vision_selection_from_vlm_request(self.vlm_config.get("attn_implementation"))
        validate_vision_attention_selection(
            selection,
            supported_custom=supported,
            projection=self.vision_qkv_layout,
            scaling=self.operator("vision_attention_scaling"),
        )

    def apply_operators_override(self, operators: Mapping[str, Any] | None = None) -> dict[str, dict[str, str]]:
        if not operators:
            return dict(self.operators)
        spec = generator_core_spec(self.generator_core).operators
        updates = normalize_operators(operators, allowed=spec.supported)
        updated = dict(self.operators)
        for name, selection in updates.items():
            updated[name] = selection.to_dict()
        self.operators = updated
        gen_cfg = self.dit_config.setdefault("generator_cfg", {})
        gen_cfg["operators"] = {
            name: dict(self.operators[name]) for name in _GENERATOR_OPERATOR_NAMES if name in self.operators
        }
        if "vision_attention" in updates:
            self.vlm_config = _apply_vision_attention_to_vlm_config(
                self.vlm_config, updates["vision_attention"], override=True
            )
        return dict(self.operators)

    def apply_action_horizon_override(self, value: int) -> int:
        action_horizon = int(value)
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        self.action_horizon = action_horizon
        self.dit_config.setdefault("generator_cfg", {})["action_horizon"] = action_horizon
        return action_horizon

    def apply_vision_qkv_layout_override(self, value: str | None = None) -> str:
        implementation = normalize_vision_qkv_layout(self.vision_qkv_layout if value is None else value)
        self.vision_qkv_layout = implementation
        return implementation

    def apply_flow_matching_loss_reduction_override(self, value: str | None = None) -> str:
        reduction = normalize_flow_matching_loss_reduction(
            self.flow_matching_loss_reduction if value is None else value,
        )
        self.flow_matching_loss_reduction = reduction
        self.dit_config.setdefault("generator_cfg", {})["flow_matching_loss_reduction"] = reduction
        return reduction

    def apply_training_attention_override(self, value: str | None = None) -> str:
        execution = normalize_training_attention_execution(
            self.training_attention_execution if value is None else value,
        )
        self.training_attention_execution = execution
        self.dit_config.setdefault("generator_cfg", {})["training_attention_execution"] = execution
        return execution

    def to_dict(self) -> dict:
        self.validate_vision_attention_contract()
        output = super().to_dict()
        generator_cfg = output.get("dit_config", {}).get("generator_cfg", {})
        output["vision_qkv_layout"] = self.vision_qkv_layout
        output["flow_matching_loss_reduction"] = self.flow_matching_loss_reduction
        generator_cfg.pop("flow_matching_loss_reduction", None)
        generator_cfg.pop("training_attention_execution", None)
        output["training_attention_execution"] = self.training_attention_execution
        output["action_horizon"] = int(self.action_horizon)
        output.setdefault("dit_config", {}).setdefault("generator_cfg", {})["action_horizon"] = int(self.action_horizon)
        return output

    def _checkpoint_payload(self, payload: dict) -> dict:
        if payload.get("rlt_head") is None:
            payload.pop("rlt_head", None)
        vlm = dict(payload.get("vlm_config") or {})
        request = vlm.get("attn_implementation")
        if isinstance(request, Mapping) and "vision_config" in request:
            choices = dict(request)
            choices.pop("vision_config")
            if choices:
                vlm["attn_implementation"] = choices
            else:
                vlm.pop("attn_implementation")
        payload["vlm_config"] = vlm
        dit = dict(payload.get("dit_config") or {})
        if isinstance(dit.get("generator_cfg"), Mapping):
            gen_cfg = dict(dit["generator_cfg"])
            gen_cfg.pop("operators", None)
            dit["generator_cfg"] = gen_cfg
        payload["dit_config"] = dit
        payload["operators"] = operators_to_dicts(normalize_operators(self.operators))
        return payload


__all__ = ["ActionFlowConfig"]
