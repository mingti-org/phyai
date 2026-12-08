from __future__ import annotations

from argparse import ArgumentError
from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path, PureWindowsPath
from typing import Any

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.core.config.accelerate_materialization import source_accelerate_issues
from enactive.core.config.composition import (
    model_composition_errors,
    model_section,
    resolved_model_type,
    selected_components,
    validate_model_source_ownership,
)
from enactive.core.config.environment import expand_config_environment
from enactive.core.config.optimizer import normalize_optimizer_contract, validate_optimizer_state_precision
from enactive.core.config.precision import (
    normalize_parameter_precision_overrides,
    normalize_parameter_dtype,
    normalize_precision,
    resolve_precision_contract,
    validate_deepspeed_precision,
    validate_fsdp_precision,
)
from enactive.core.config.training_recipe import OFFLINE_ACTOR_CRITIC, runtime_recipe
from enactive.core.config.visual_memory import visual_memory_config_from_model
from enactive.modeling.models.common.flow_matching_config import (
    find_retired_training_rtc_fields,
)
from enactive.modeling.models.common.model_catalog import model_component_specs
from enactive.modeling.models.conditioned.assembly import resolve_conditioned_assembly
from enactive.modeling.models.common.layout_config import normalize_vision_qkv_layout
from enactive.modeling.models.common.flow_matching_config import normalize_flow_matching_loss_reduction
from enactive.modeling.models.common.layout_config import (
    JOINT_TRAINING_ATTENTION_EXECUTIONS,
    normalize_training_attention_execution,
)
from enactive.core.checkpoint.policy_contract import normalize_online_policy_contract
from enactive.core.prompt.context_mix import (
    context_mix_requires_future_tokens,
    context_mix_requires_generator_label_context,
    context_mix_uses_only_none,
    parse_context_mix,
)
from enactive.core.prompt.config import load_prompt_adapter
from enactive.data.adapters import (
    ACTION_TARGET,
    DATA_ACTION_WIDTH_FIELDS,
    DATA_CONFIG_ALLOWED_FIELDS,
    JOINT_POSITION_ACTION_CONTRACT,
    VQA_CONFIG_ALLOWED_FIELDS,
    get_dataset_adapter,
    source_frame_block_size,
    validate_dataset_source,
    validate_data_joint_coordinates,
)
from enactive.core.common.navigation_normalization import NAVIGATION_TASKS
from enactive.core.common.understander_image_resolution import resolve_understander_image_size
from enactive.data.common.understander_multiview import normalize_understander_multiview_config
from enactive.data.common.mixtures import (
    SAMPLING_MODE_EXHAUSTIVE,
    dagger_base_exclusion_error,
    normalize_sampling_mode,
    sharded_sampler_option_errors,
    source_sample_fraction,
)
from enactive.training.sft.objectives import normalize_training_objectives
from enactive.training.sft.runtime_config import normalize_image_training_augmentation
from enactive.core.common.action_representation import (
    ABSOLUTE_TARGET,
    ACTION_REPRESENTATIONS,
    CHUNK_ANCHOR,
)
from enactive.core.common.joint_action import openpi_bimanual_joint_delta_mask


DATA_SOURCE_KINDS = frozenset({"trajectory", "vqa"})
DATA_TRAJECTORY_REPRESENTATIONS = ACTION_REPRESENTATIONS
DATA_COMMON_REQUIRED_FIELDS = ("action_horizon",)
RETIRED_PI_OPERATOR_FIELDS = frozenset(
    {
        "pi_operator_contract",
        "understander_attention_implementation",
        "action_projection_compute_dtype",
        "time_embedding_calculation_dtype",
        "time_input_dtype",
        "time_mlp_compute_dtype",
    }
)
DATA_FORBIDDEN_MODEL_RUNTIME_FIELDS = frozenset(
    {
        "action_token_max_length",
        "adarms_layout",
        "batch_memory_budget",
        "enable_ddp_gradient_as_bucket_view",
        "expected_global_batch_size",
        "fsdp_reduce_dtype",
        "global_batch_size",
        "generator_attention_layout",
        "generator_memory",
        "generator_visibility_mode",
        "operators",
        "vision_qkv_layout",
        "flow_matching_loss_reduction",
        "image_training_augmentation",
        "training_attention_execution",
        "max_steps",
        "vla_loss_weight",
        "optimizer_contract",
        "optimizer_precision",
        "reduction_precision",
        "export_precision",
        "openpi_pi05_dtype_contract",
        "parameter_ema_decay",
        "parameter_precision",
        "parameter_storage_dtype",
        "pi05_numerical_contract",
        "policy_tokenizer_path",
        "rtc_training_max_delay_steps",
        "sequence_tbptt_segment_length",
        "policy_teacher_checkpoint",
        "policy_teacher_prompt_path",
        "policy_distillation_weight",
        "precision",
        "compute_precision",
        "online_policy_contract",
        "tokenizer_model",
        "understander_state_prompt_dims",
        "dit_config",
        "bridge_config",
        "num_latent_tokens",
    }
)
RUNTIME_GENERATOR_TRAINING_FIELDS = frozenset(
    {
        "image_training_augmentation",
        "abs_loss_scale_beta",
        "abs_loss_scale_max",
        "abs_loss_scale_warmup_steps",
        "abs_loss_update_interval",
        "bridge_branch_consistency_loss_weight",
        "bridge_diversity_loss_weight",
        "enable_knowledge_insulation",
        "enable_relative_aux_abs_loss",
        "loss_use_timestep_reweight",
        "loss_yaw_weight",
        "relative_aux_abs_loss_apply_above_t_min",
        "relative_aux_abs_loss_t_min",
        "relative_aux_abs_loss_use_circular_yaw",
        "relative_aux_abs_loss_use_timestep_reweight",
        "relative_aux_endpoint_loss_weight",
        "relative_aux_heading_loss_weight",
        "relative_aux_yaw_range_loss_weight",
        "relative_loss_small_action_boost",
        "rtc_training_max_delay_steps",
        "training_noise_std",
        "velocity_smooth_weight",
        "vlm_und_causal",
    }
)
MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS = RUNTIME_GENERATOR_TRAINING_FIELDS | frozenset(
    {
        "discrete_action_classifier_loss_weight",
        "enable_ddp_gradient_as_bucket_view",
        "expected_global_batch_size",
        "fsdp_reduce_dtype",
        "gradient_checkpointing_generator",
        "gradient_checkpointing_prefix_skip_layers",
        "gradient_checkpointing_understander",
        "optimizer_contract",
        "optimizer_precision",
        "reduction_precision",
        "export_precision",
        "parameter_ema_decay",
        "parameter_precision",
        "parameter_storage_dtype",
        "precision",
        "compute_precision",
        "online_policy_contract",
        "policy_tokenizer_path",
        "sequence_tbptt_segment_length",
        "use_gradient_checkpointing",
        "policy_teacher_checkpoint",
        "policy_teacher_prompt_path",
        "policy_distillation_weight",
    }
)
RUNTIME_FORBIDDEN_MODEL_FIELDS = frozenset(
    {
        "discrete_action_classifier_enabled",
        "action_horizon",
        "action_token_max_length",
        "adarms_layout",
        "bridge_use_per_token_output_proj",
        "bridge_use_two_stream",
        "embodiment_tag",
        "generator_attention_layout",
        "generator_memory",
        "generator_visibility_mode",
        "operators",
        "vision_qkv_layout",
        "flow_matching_loss_reduction",
        "model_type",
        "training_attention_execution",
        "pi05_numerical_contract",
        "online_policy_contract",
        "policy_tokenizer_path",
        "understander_state_prompt_dims",
    }
)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    location: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "location": self.location,
            "message": self.message,
        }


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _section(config: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if config is None:
        return {}
    value = config.get(name, config)
    return value if isinstance(value, dict) else {}


def _looks_local(path: str) -> bool:
    expanded = str(expand_config_environment(path))
    return (
        Path(expanded).is_absolute()
        or PureWindowsPath(expanded).is_absolute()
        or expanded.startswith((".", "/", "output", "outputs", "datasets", "scripts", "enactive"))
    )


def _resolve_local_path(repo: Path, value: str) -> Path:
    path = Path(str(expand_config_environment(value))).expanduser()
    return path if path.is_absolute() else repo / path


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _key_locations(value: Any, key: str, *, prefix: str) -> tuple[str, ...]:
    locations: list[str] = []
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            location = f"{prefix}.{child_key}"
            if child_key == key:
                locations.append(location)
            locations.extend(_key_locations(child_value, key, prefix=location))
    elif isinstance(value, list):
        for index, child_value in enumerate(value):
            locations.extend(_key_locations(child_value, key, prefix=f"{prefix}[{index}]"))
    return tuple(locations)


def misplaced_model_training_fields(model: dict, *, section: str = "model"):
    """Training recipe fields cannot be supplied indirectly in a model component mapping."""
    for field in sorted(RUNTIME_GENERATOR_TRAINING_FIELDS):
        for location in _key_locations(model, field, prefix=section):
            yield field, location
    classifier = model.get("discrete_action_classifier")
    if isinstance(classifier, dict) and "loss_weight" in classifier:
        yield "discrete_action_classifier_loss_weight", f"{section}.discrete_action_classifier.loss_weight"


def validate_data_config(
    data_config: dict[str, Any],
    *,
    model_config: dict[str, Any] | None = None,
    runtime_config: dict[str, Any] | None = None,
    repo: str | Path | None = None,
    strict_paths: bool = False,
) -> ValidationReport:
    """Validate the canonical production or smoke data-config contract."""

    issues: list[ValidationIssue] = []
    repo_path = Path(repo or Path.cwd()).resolve()
    data = _section(data_config, "data")

    def add(severity: str, code: str, location: str, message: str) -> None:
        issues.append(ValidationIssue(severity, code, location, message))

    recognized_retired_fields = {
        "batch_memory_budget",
        "forward_keep_rate",
        "kind",
        "max_steps",
        "sample_kind",
        "traj_repr",
        "use_absolute_trajectory",
    }
    unknown_fields = sorted(
        set(data) - DATA_CONFIG_ALLOWED_FIELDS - DATA_FORBIDDEN_MODEL_RUNTIME_FIELDS
        - recognized_retired_fields - DATA_ACTION_WIDTH_FIELDS
    )
    for key in unknown_fields:
        add(
            "error",
            "data.unknown_field",
            f"data.{key}",
            f"unsupported data-config field {key!r}; check for a spelling error",
        )
    for key in sorted(DATA_ACTION_WIDTH_FIELDS.intersection(data)):
        add("error", "data.action_width_source", f"data.{key}", "The registered adapter determines action width.")
    if "sample_kind" in data:
        add(
            "error",
            "data.retired_sample_kind",
            "data.sample_kind",
            "top-level sample_kind is retired; datasets[].adapter determines routing",
        )
    if "kind" in data:
        add(
            "error",
            "data.top_level_kind",
            "data.kind",
            "kind is retired; routing is derived from datasets[].adapter",
        )
    if "traj_repr" in data:
        add(
            "error",
            "data.retired_traj_repr",
            "data.traj_repr",
            "traj_repr is retired; use trajectory_representation",
        )
    if "use_absolute_trajectory" in data:
        add(
            "error",
            "data.retired_use_absolute_trajectory",
            "data.use_absolute_trajectory",
            "use_absolute_trajectory is retired; use trajectory_representation",
        )
    sampling = data.get("sampling", {"mode": SAMPLING_MODE_EXHAUSTIVE})
    try:
        normalize_sampling_mode(sampling)
    except ValueError as exc:
        add("error", "data.sampling", "data.sampling", str(exc))
    if "understander_sampling" in data:
        add(
            "error",
            "data.understander_sampling",
            "data.understander_sampling",
            "understander_sampling is retired; declare model.visual_memory.history.sampling",
        )
    if "understander_image_resolution" in data:
        try:
            resolve_understander_image_size(data["understander_image_resolution"])
        except (TypeError, ValueError) as exc:
            add(
                "error",
                "data.understander_image_resolution",
                "data.understander_image_resolution",
                str(exc),
            )
    if "understander_multiview" in data:
        try:
            normalize_understander_multiview_config(data["understander_multiview"])
        except (TypeError, ValueError) as exc:
            add(
                "error",
                "data.understander_multiview",
                "data.understander_multiview",
                str(exc),
            )
    vqa_config = data.get("vqa")
    if vqa_config is not None:
        if not isinstance(vqa_config, dict):
            add(
                "error",
                "data.vqa.structure",
                "data.vqa",
                "vqa must be a mapping",
            )
        else:
            unknown_vqa_fields = sorted(set(vqa_config) - VQA_CONFIG_ALLOWED_FIELDS)
            for key in unknown_vqa_fields:
                add(
                    "error",
                    "data.vqa.unknown_field",
                    f"data.vqa.{key}",
                    f"unsupported vqa option {key!r}; check for a spelling error",
                )
            for key in (
                "max_images",
                "max_question_chars",
                "max_answer_chars",
                "max_text_chars",
                "max_text_retries",
            ):
                if key in vqa_config and not _is_positive_int(vqa_config[key]):
                    add(
                        "error",
                        "data.vqa.value",
                        f"data.vqa.{key}",
                        f"vqa.{key} must be a positive integer",
                    )
            if "allow_missing_images" in vqa_config and not isinstance(vqa_config["allow_missing_images"], bool):
                add(
                    "error",
                    "data.vqa.allow_missing_images",
                    "data.vqa.allow_missing_images",
                    "vqa.allow_missing_images must be a boolean",
                )
            for key in ("image_roots",):
                if key in vqa_config:
                    value = vqa_config[key]
                    valid = isinstance(value, str) or (
                        isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)
                    )
                    if not valid:
                        add(
                            "error",
                            "data.vqa.value",
                            f"data.vqa.{key}",
                            f"vqa.{key} must be a string or list of strings",
                        )
    for key in sorted(DATA_FORBIDDEN_MODEL_RUNTIME_FIELDS.intersection(data)):
        add(
            "error",
            "data.responsibility_boundary",
            f"data.{key}",
            f"{key} belongs to model or runtime config and is forbidden in data config",
        )

    for key in DATA_COMMON_REQUIRED_FIELDS:
        if key not in data:
            add("error", "data.required", f"data.{key}", f"{key} is required")

    trajectory_representation = data.get("trajectory_representation")
    if trajectory_representation is not None and trajectory_representation not in DATA_TRAJECTORY_REPRESENTATIONS:
        add(
            "error",
            "data.trajectory_representation",
            "data.trajectory_representation",
            f"must be one of {sorted(DATA_TRAJECTORY_REPRESENTATIONS)}",
        )

    horizon = data.get("action_horizon")
    if horizon is not None and not _is_positive_int(horizon):
        add("error", "data.action_horizon", "data.action_horizon", "action_horizon must be a positive integer")

    if "shuffle" in data and not isinstance(data.get("shuffle"), bool):
        add("error", "data.shuffle", "data.shuffle", "shuffle must be a boolean")
    if "seed" in data and (not isinstance(data.get("seed"), int) or isinstance(data.get("seed"), bool)):
        add("error", "data.seed", "data.seed", "seed must be an integer")
    sequence = data.get("sequence")
    if sequence is not None:
        from enactive.data.trajectory.sharded.sequence import parse_sequence_config

        try:
            parse_sequence_config(sequence)
        except (TypeError, ValueError) as exc:
            add("error", "data.sequence", "data.sequence", str(exc))

    datasets = data.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        add("error", "data.datasets", "data.datasets", "datasets must be a non-empty list")
        return ValidationReport(tuple(issues))

    try:
        source_frame_block_size([entry for entry in datasets if isinstance(entry, dict)])
    except ValueError as exc:
        add("error", "data.shuffle_block_frames", "data.datasets", str(exc))

    for index, entry in enumerate(datasets):
        if not isinstance(entry, dict):
            continue
        for key in sorted(DATA_FORBIDDEN_MODEL_RUNTIME_FIELDS.intersection(entry)):
            add(
                "error",
                "data.responsibility_boundary",
                f"data.datasets[{index}].{key}",
                f"{key} belongs to model or runtime config and is forbidden in a dataset entry",
            )

    has_sharded_reader = False
    for index, item in enumerate(datasets):
        location = f"data.datasets[{index}]"
        if not isinstance(item, dict):
            add("error", "data.dataset", location, "dataset entry must be a mapping")
            continue

        try:
            adapter = validate_dataset_source(item)
            validate_data_joint_coordinates(data, item, adapter)
        except ValueError as exc:
            add("error", "data.source", location, str(exc))
            adapter = None
        if adapter is not None and adapter.builder == "canonical_sharded":
            has_sharded_reader = True
        try:
            source_sample_fraction(item)
        except ValueError as exc:
            add(
                "error",
                "data.sample_fraction",
                f"{location}.sample_fraction",
                str(exc),
            )
        item_kind = adapter.kind if adapter is not None else None
        task = item.get("navigation_task")
        if task is not None and (
            not isinstance(task, str) or task not in NAVIGATION_TASKS or item_kind != "trajectory"
        ):
            add(
                "error",
                "data.navigation_task",
                f"{location}.navigation_task",
                f"navigation_task must be one of {', '.join(NAVIGATION_TASKS)} on a trajectory source",
            )
        if (
            adapter is not None
            and trajectory_representation is not None
            and adapter.action_representations is not None
            and trajectory_representation not in adapter.action_representations
        ):
            add(
                "error",
                "data.trajectory_representation",
                "data.trajectory_representation",
                f"adapter {adapter.name!r} allows only {sorted(adapter.action_representations)}",
            )
        if adapter is not None and adapter.action_contract == JOINT_POSITION_ACTION_CONTRACT:
            if trajectory_representation is None:
                add(
                    "error",
                    "data.joint_position_representation",
                    "data.trajectory_representation",
                    f"adapter {adapter.name!r} requires explicit trajectory_representation: "
                    f"{sorted(adapter.action_representations)}",
                )
            delta_mask = item.get("delta_action_mask")
            if delta_mask is None and trajectory_representation == CHUNK_ANCHOR:
                try:
                    openpi_bimanual_joint_delta_mask(int(adapter.action_dim))
                except ValueError as exc:
                    add("error", "data.joint_position_delta_mask", f"{location}.delta_action_mask", str(exc))
            if delta_mask is not None:
                if (
                    not isinstance(delta_mask, list)
                    or len(delta_mask) != int(adapter.action_dim or 0)
                    or not all(isinstance(value, bool) for value in delta_mask)
                ):
                    add(
                        "error",
                        "data.joint_position_delta_mask",
                        f"{location}.delta_action_mask",
                        "delta_action_mask must contain one boolean per physical action dimension",
                    )
                elif trajectory_representation == ABSOLUTE_TARGET and any(delta_mask):
                    add(
                        "error",
                        "data.joint_position_delta_mask",
                        f"{location}.delta_action_mask",
                        "delta_action_mask can enable dimensions only for chunk_anchor actions",
                    )
                elif trajectory_representation == CHUNK_ANCHOR and not any(delta_mask):
                    add(
                        "error",
                        "data.joint_position_delta_mask",
                        f"{location}.delta_action_mask",
                        "Chunk-anchor joint actions require at least one delta dimension",
                    )
        if item_kind not in DATA_SOURCE_KINDS:
            add(
                "error",
                "data.source_kind",
                f"{location}.adapter",
                f"adapter must produce one of {sorted(DATA_SOURCE_KINDS)}, got {item_kind!r}",
            )
        if "sample_kind" in item:
            add(
                "error",
                "data.retired_sample_kind",
                f"{location}.sample_kind",
                "datasets[].sample_kind is retired; use datasets[].adapter",
            )

        if sequence is not None:
            if adapter is None or adapter.builder != "canonical_sharded":
                add(
                    "error",
                    "data.sequence_adapter",
                    f"{location}.adapter",
                    "trajectory sequence mode requires canonical sharded adapters",
                )
            if item.get("step_selection", "all") != "all":
                add(
                    "error",
                    "data.sequence_step_selection",
                    f"{location}.step_selection",
                    "trajectory sequence mode requires step_selection='all'",
                )
            if item.get("step_index_path") is not None:
                add(
                    "error",
                    "data.sequence_step_index",
                    f"{location}.step_index_path",
                    "trajectory sequence mode does not support step_index_path",
                )

        if "step_index_path" in item:
            index_path = item.get("step_index_path")
            if (
                adapter is None
                or adapter.builder != "canonical_sharded"
                or not isinstance(index_path, str)
                or not index_path.strip()
                or item.get("step_selection", "all") != "all"
                or item.get("sample_fraction", 1.0) != 1.0
            ):
                add(
                    "error",
                    "data.step_index_path",
                    f"{location}.step_index_path",
                    "step_index_path requires a canonical sharded source, nonempty path, step_selection=all, sample_fraction=1",
                )
            elif not _resolve_local_path(repo_path, index_path).is_file():
                add(
                    "error" if strict_paths else "warning",
                    "path.missing",
                    f"{location}.step_index_path",
                    "Step index does not exist",
                )

        if "step_selection" in item:
            step_selection = item.get("step_selection")
            if step_selection not in {"all", "stop"}:
                add(
                    "error",
                    "data.step_selection",
                    f"{location}.step_selection",
                    "step_selection must be 'all' or 'stop'",
                )
            elif adapter is None or adapter.builder != "canonical_sharded":
                add(
                    "error",
                    "data.step_selection",
                    f"{location}.step_selection",
                    "step_selection is supported only by canonical sharded adapters",
                )

        value = item.get("path")
        if not isinstance(value, str) or not value:
            add("error", "data.dataset_path", f"{location}.path", "dataset path is required")
        elif _looks_local(value):
            resolved = _resolve_local_path(repo_path, value)
            if not resolved.exists():
                severity = "error" if strict_paths else "warning"
                add(severity, "path.missing", f"{location}.path", f"Local path does not exist: {resolved}")

    for field, message in sharded_sampler_option_errors(data, has_sharded_reader=has_sharded_reader).items():
        add("error", f"data.{field}", f"data.{field}", message)

    trajectory_items = []
    for item in datasets:
        if not isinstance(item, dict) or not item.get("adapter"):
            continue
        try:
            item_adapter = get_dataset_adapter(item["adapter"])
        except ValueError:
            continue
        if item_adapter.kind == "trajectory":
            trajectory_items.append(item)
    replay_items = [
        item for item in trajectory_items if str(item.get("adapter", "")).strip().lower() == "dagger_replay"
    ]
    non_replay_items = [item for item in trajectory_items if item not in replay_items]
    task_navigation = "navigation_normalization" in data or any(
        item.get("navigation_task") is not None for item in trajectory_items
    )
    if task_navigation:
        selected_model = model_section(model_config) if model_config is not None else {}
        for scope, fields in (
            ("model", {"inject_rel_pose_generator": selected_model.get("inject_rel_pose_generator")}),
            ("runtime", {"enable_relative_aux_abs_loss": _section(runtime_config, "runtime").get("enable_relative_aux_abs_loss")}),
        ):
            for field, enabled in fields.items():
                if not enabled:
                    continue
                add(
                    "error",
                    "data.navigation_normalization",
                    f"{scope}.{field}",
                    f"Task navigation normalization does not support {field}",
                )
        for index, item in enumerate(datasets):
            if item in trajectory_items and item.get("navigation_task") not in NAVIGATION_TASKS:
                add(
                    "error",
                    "data.navigation_task",
                    f"data.datasets[{index}].navigation_task",
                    "Task navigation normalization requires an explicit identity from "
                    f"{', '.join(NAVIGATION_TASKS)} on every trajectory source",
                )
            if item in trajectory_items and get_dataset_adapter(item["adapter"]).builder not in {
                "canonical_sharded",
                "dagger_replay",
            }:
                add(
                    "error",
                    "data.navigation_normalization",
                    f"data.datasets[{index}].adapter",
                    "Task normalization requires canonical sharded or replay navigation data",
                )
        if (
            horizon != 16
            or any(get_dataset_adapter(item["adapter"]).action_dim != 4 for item in trajectory_items)
            or trajectory_representation not in (None, "step_delta")
        ):
            add("error", "data.navigation_normalization", "data", "Task normalization requires H16 / 4D / step_delta")
        if data.get("premerged_norm_stats_path") or any(item.get("norm_stats_path") for item in trajectory_items):
            add(
                "error",
                "data.navigation_normalization",
                "data",
                "Use navigation_normalization.stats_paths instead of premerged/source normalization paths",
            )
    settings = data.get("navigation_normalization", {})
    if not isinstance(settings, dict) or set(settings) - {"stats_paths"}:
        add(
            "error",
            "data.navigation_normalization",
            "data.navigation_normalization",
            "Must be a mapping containing only stats_paths",
        )
    else:
        paths = settings.get("stats_paths", {})
        tasks = [item.get("navigation_task") for item in trajectory_items]
        if not isinstance(paths, dict) or any(
            task not in tasks or task not in NAVIGATION_TASKS or not isinstance(path, str) or not path.strip()
            for task, path in paths.items()
        ):
            add(
                "error",
                "data.navigation_normalization",
                "data.navigation_normalization.stats_paths",
                "Must map current training task names to nonempty statistics paths",
            )
    base_exclusion_error = dagger_base_exclusion_error(
        data.get("dagger_exclude_base_trajectory", False),
        has_base=bool(non_replay_items),
        has_replay=bool(replay_items),
    )
    if base_exclusion_error is not None:
        add(
            "error",
            "data.dagger_exclude_base_trajectory",
            "data.dagger_exclude_base_trajectory",
            base_exclusion_error,
        )
    if replay_items and not non_replay_items and not task_navigation:
        normalization_path = data.get("premerged_norm_stats_path")
        if not isinstance(normalization_path, str) or not normalization_path:
            add(
                "error",
                "data.dagger_normalization",
                "data.premerged_norm_stats_path",
                "DAgger-only data requires premerged_norm_stats_path",
            )
        elif _looks_local(normalization_path):
            resolved = _resolve_local_path(repo_path, normalization_path)
            if not resolved.exists():
                severity = "error" if strict_paths else "warning"
                add(
                    severity,
                    "path.missing",
                    "data.premerged_norm_stats_path",
                    f"Local path does not exist: {resolved}",
                )
    return ValidationReport(tuple(issues))


def validate_config_bundle(
    *,
    model_config: dict[str, Any] | None = None,
    data_config: dict[str, Any] | None = None,
    runtime_config: dict[str, Any] | None = None,
    accelerate_config: dict[str, Any] | None = None,
    repo: str | Path | None = None,
    strict_paths: bool = False,
    training_yaml_sources: Mapping[str, str | Path] | None = None,
    training_from_checkpoint: bool = False,
) -> ValidationReport:
    """Validate an offline recipe and its optional full policy Model, or an SFT configuration bundle.

    ``training_yaml_sources`` maps the selected ``model`` and ``runtime`` scopes to source labels for diagnostics.
    With ``training_from_checkpoint``, checkpoint preflight checks the saved Conditioned pose input.
    """
    issues: list[ValidationIssue] = []
    repo_path = Path(repo or Path.cwd()).resolve()

    def add(severity: str, code: str, location: str, message: str) -> None:
        issues.append(ValidationIssue(severity, code, location, message))

    try:
        recipe = runtime_recipe(runtime_config) if runtime_config is not None else None
    except ValueError as exc:
        add("error", "runtime.recipe", "runtime.recipe", str(exc))
        return ValidationReport(tuple(issues))
    if recipe == OFFLINE_ACTOR_CRITIC:
        from enactive.training.rl.rlt_bc_mc_config import (
            validate_offline_actor_critic_config,
            validate_offline_actor_critic_model,
        )

        if model_config is not None:
            if "recipe" not in runtime_config["runtime"]:
                add("error", "runtime.recipe_combination", "model", "The legacy offline Runtime does not accept --model")
            else:
                try:
                    validate_offline_actor_critic_model(model_config)
                except (TypeError, ValueError) as exc:
                    add("error", "model.structure", "model", str(exc))
        try:
            validate_offline_actor_critic_config(
                runtime_config, source_path=(training_yaml_sources or {}).get("runtime"), repo=repo_path,
            )
        except (TypeError, ValueError) as exc:
            add("error", "runtime.offline_actor_critic", "runtime", str(exc))
        for scope, config in (("data", data_config), ("accelerate", accelerate_config)):
            if config is not None:
                add("error", "runtime.recipe_combination", scope, f"Cached offline fitting does not accept --{scope}")
        return ValidationReport(tuple(issues))

    model: dict[str, Any] = {}
    model_type: str | None = None
    model_spec = None
    memory = None
    conditioned_assembly = None
    selected_stack: dict[str, list[str]] = {}
    if model_config is not None:
        try:
            model = model_section(model_config)
            if "understander_state_prompt_dims" in model:
                add(
                    "error",
                    "model.retired_field",
                    "model.understander_state_prompt_dims",
                    "Remove this field. Training derives the state prompt width from Data and resume restores it from the checkpoint.",
                )
            from enactive.core.config.source_fields import CHECKPOINT_LAUNCH_FIELDS
            for key in CHECKPOINT_LAUNCH_FIELDS.intersection(model):
                add("error", "model.checkpoint_source", f"model.{key}", "Pass --init or prepare component sources with ckpt export-init")
            retired = {
                "generator_attention_mode",
                "visual_memory_history",
                "vision_input_layout",
                "world_action",
                "action_streams",
            }.intersection(model)
            if retired:
                raise ValueError(f"Unsupported model configuration fields: {sorted(retired)}")
            assert_brand_neutral_checkpoint_payload(model, artifact_name="model config")
            model_type = resolved_model_type(model_config)
        except ValueError as exc:
            add("error", "model.structure", "model", str(exc))
        if model_type:
            try:
                validate_model_source_ownership(model)
            except (TypeError, ValueError) as exc:
                add("error", "model.source_field", "model", str(exc))
            try:
                model_spec = next(
                    (
                        spec
                        for spec in model_component_specs(dict(model, model_type=model_type))
                        if spec.name == model_type
                    ),
                    None,
                )
            except (TypeError, ValueError) as exc:
                add("error", "model.component", "model", str(exc))
            local_model = repo_path / "enactive" / "modeling" / "models" / model_type / "model.py"
            if model_spec is None and not local_model.is_file():
                add("error", "model.type", "model.model_type", f"Unknown model type {model_type!r}")
            for message in model_composition_errors(model_config):
                field = next(
                    (
                        name
                        for name in ("generator_attention_layout", "generator_visibility_mode", "visual_memory")
                        if name in message
                    ),
                    None,
                )
                code = f"model.{field}" if field else "model.composition"
                add("error", code, f"model.{field}" if field else "model.composition", message)
            try:
                memory = visual_memory_config_from_model(model)
                selected_stack = selected_components(model_config)
            except (TypeError, ValueError):
                # The shared composition contract already reports these errors.
                pass

            action_dim = model.get("action_dim")
            if action_dim is not None and (not isinstance(action_dim, int) or action_dim < 1):
                add("error", "model.action_dim", "model.action_dim", "action_dim must be a positive integer")
            if model_type == "conditioned":
                if "conditioned_generator_type" in model:
                    add(
                        "error",
                        "model.retired_field",
                        "model.conditioned_generator_type",
                        "conditioned_generator_type is retired; configure the three conditioned assembly axes",
                    )
                if "conditioned_visual_source" in model:
                    add(
                        "error",
                        "model.retired_field",
                        "model.conditioned_visual_source",
                        "conditioned_visual_source is retired; image consumption is derived from conditioned_action_core",
                    )
                if "bridge_visual_layer_index" in model:
                    add(
                        "error",
                        "model.retired_field",
                        "model.bridge_visual_layer_index",
                        "bridge_visual_layer_index is retired; use conditioned_condition_visual_layer_index",
                    )
                try:
                    conditioned_assembly = resolve_conditioned_assembly(
                        action_core=model.get("conditioned_action_core"),
                        condition_source=model.get("conditioned_condition_source"),
                        condition_projector=model.get("conditioned_condition_projector"),
                    )
                except ValueError as exc:
                    add(
                        "error",
                        "model.conditioned_assembly",
                        "model",
                        str(exc),
                    )
            for key in find_retired_training_rtc_fields(model):
                add(
                    "error",
                    "model.retired_field",
                    f"model.{key}",
                    f"{key} is retired; use runtime.rtc_training_max_delay_steps",
                )

            if model_type == "layerwise":
                for key in sorted(RETIRED_PI_OPERATOR_FIELDS.intersection(model)):
                    add(
                        "error",
                        "model.retired_field",
                        f"model.{key}",
                        f"{key} is retired; migrate the checkpoint and use the generic attention/activation configuration fields",
                    )
                try:
                    normalize_vision_qkv_layout(model.get("vision_qkv_layout"))
                except ValueError as exc:
                    add("error", "model.vision_qkv_layout", "model.vision_qkv_layout", str(exc))
                try:
                    normalize_flow_matching_loss_reduction(model.get("flow_matching_loss_reduction"))
                except ValueError as exc:
                    add("error", "model.flow_matching_loss_reduction", "model.flow_matching_loss_reduction", str(exc))
                try:
                    normalize_training_attention_execution(
                        model.get("training_attention_execution"),
                    )
                except ValueError as exc:
                    add(
                        "error",
                        "model.training_attention_execution",
                        "model.training_attention_execution",
                        str(exc),
                    )
                if "pi05_numerical_contract" in model:
                    add(
                        "error",
                        "model.legacy_numerical_profile",
                        "model.pi05_numerical_contract",
                        "Remove pi05_numerical_contract; select model.operators.mot_attention directly",
                    )

            if model.get("prompt_path") is not None:
                add(
                    "error",
                    "model.prompt_coupling",
                    "model.prompt_path",
                    "Source model configs describe structure only; select prompt_path in the runtime config",
                )

            for location in _key_locations(model, "action_horizon", prefix="model"):
                add(
                    "error",
                    "model.responsibility_boundary",
                    location,
                    "action_horizon belongs only to the Data config during training; "
                    "the model exporter persists the resolved value in checkpoint config.json",
                )

            for key, location in misplaced_model_training_fields(model):
                add(
                    "error",
                    "model.responsibility_boundary",
                    location,
                    f"{key} belongs to the runtime config at runtime.{key}",
                )

            forbidden_fields = MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS - RUNTIME_GENERATOR_TRAINING_FIELDS
            for key in sorted(forbidden_fields.intersection(model)):
                owner = {
                    "online_policy_contract": "runtime artifact section",
                    "policy_tokenizer_path": "checkpoint conversion command",
                }.get(key, "runtime config")
                add(
                    "error",
                    "model.responsibility_boundary",
                    f"model.{key}",
                    f"{key} belongs to the {owner} and is forbidden in model config",
                )

        if "initialization" in model_config:
            add(
                "error",
                "initialization.retired",
                "initialization",
                "Initialization source sections are retired; pass --init with "
                "a self-contained checkpoint",
            )

    if data_config is not None:
        data_model_contract = model
        if conditioned_assembly is not None and not training_from_checkpoint:
            data_model_contract = {**model, "inject_rel_pose_generator": conditioned_assembly.default_relative_pose_input}
        issues.extend(
            validate_data_config(
                data_config,
                model_config=data_model_contract,
                runtime_config=runtime_config,
                repo=repo_path,
                strict_paths=strict_paths,
            ).issues
        )

    if model_config is not None and data_config is not None:
        data = _section(data_config, "data")
        if isinstance(memory, dict):
            from types import SimpleNamespace
            from enactive.data.vla import resolve_visual_history_data_config

            try:
                resolve_visual_history_data_config(data, SimpleNamespace(visual_memory_config=memory))
            except (TypeError, ValueError) as exc:
                add("error", "model.visual_memory", "model.visual_memory.history", str(exc))
    runtime = _section(runtime_config, "runtime")
    runtime_objectives = None
    precision = resolve_precision_contract()
    precision_overrides = {}
    if runtime_config is not None:
        if "runtime" in runtime_config and not isinstance(runtime_config.get("runtime"), dict):
            add("error", "runtime.structure", "runtime", "runtime must be a mapping")
        training = runtime_config.get("training", {})
        if not isinstance(training, dict):
            add("error", "training.structure", "training", "training must be a mapping")
            training = {}
        artifact = runtime_config.get("artifact", {})
        if not isinstance(artifact, dict):
            add("error", "artifact.structure", "artifact", "artifact must be a mapping")
            artifact = {}
        if "vla_loss_weight" in runtime:
            add(
                "error",
                "runtime.retired_field",
                "runtime.vla_loss_weight",
                "vla_loss_weight is retired; use runtime.objectives.action",
            )
        for key in find_retired_training_rtc_fields(runtime):
            add(
                "error",
                "runtime.retired_field",
                f"runtime.{key}",
                f"{key} is retired; use runtime.rtc_training_max_delay_steps",
            )
        try:
            runtime_objectives = normalize_training_objectives(runtime.get("objectives"))
        except ValueError as exc:
            add("error", "runtime.objectives", "runtime.objectives", str(exc))
        unknown_artifact = sorted(set(artifact) - {"online_policy_contract"})
        for key in unknown_artifact:
            add(
                "error",
                "artifact.unknown_field",
                f"artifact.{key}",
                f"Unknown artifact field {key!r}",
            )
        if artifact.get("online_policy_contract") is not None:
            try:
                normalize_online_policy_contract(
                    artifact["online_policy_contract"],
                    model_family=model_type,
                )
            except ValueError as exc:
                add(
                    "error",
                    "artifact.online_policy_contract",
                    "artifact.online_policy_contract",
                    str(exc),
                )
        for key in sorted(RUNTIME_FORBIDDEN_MODEL_FIELDS.intersection(runtime)):
            owner = {
                "action_horizon": "data config",
                "online_policy_contract": "artifact section",
                "policy_tokenizer_path": "checkpoint conversion command",
            }.get(key, "model config")
            add(
                "error",
                "runtime.responsibility_boundary",
                f"runtime.{key}",
                f"{key} belongs to the {owner} and is forbidden in runtime config",
            )
        try:
            normalize_image_training_augmentation(runtime.get("image_training_augmentation"))
        except ValueError as exc:
            add("error", "runtime.image_training_augmentation", "runtime.image_training_augmentation", str(exc))
        obsolete_precision_fields = sorted(
            set(runtime).intersection({"precision", "parameter_storage_dtype", "fsdp_reduce_dtype"})
        )
        for key in obsolete_precision_fields:
            replacement = {
                "precision": "compute_precision",
                "parameter_storage_dtype": "parameter_precision",
                "fsdp_reduce_dtype": "reduction_precision",
            }[key]
            add(
                "error",
                "runtime.retired_precision_field",
                f"runtime.{key}",
                f"runtime.{key} is retired; use runtime.{replacement}",
            )
        for key in ("compute_precision", "parameter_precision", "reduction_precision", "export_precision"):
            value = runtime.get(key)
            if value is None:
                continue
            try:
                if key == "compute_precision":
                    normalize_precision(value)
                else:
                    normalize_parameter_dtype(value, field=f"runtime.{key}")
            except ValueError as exc:
                precision = None
                add("error", f"runtime.{key}", f"runtime.{key}", str(exc))
        try:
            precision_overrides = normalize_parameter_precision_overrides(runtime.get("parameter_precision_overrides"))
        except (TypeError, ValueError) as exc:
            precision = None
            add("error", "runtime.parameter_precision_overrides", "runtime.parameter_precision_overrides", str(exc))
        if precision is not None:
            try:
                precision = resolve_precision_contract(
                    runtime.get("compute_precision"),
                    runtime.get("parameter_precision"),
                    runtime.get("optimizer_precision"),
                    parameter_precision_overrides=precision_overrides,
                    requested_reduction=runtime.get("reduction_precision"),
                    requested_export=runtime.get("export_precision"),
                )
            except ValueError as exc:
                precision = None
                add("error", "runtime.optimizer_precision", "runtime.optimizer_precision", str(exc))
        if precision is not None and model_type == "generator" and precision[0] != "bf16":
            add(
                "error",
                "runtime.compute_precision",
                "runtime.compute_precision",
                "Generator currently supports only bf16 compute; the Wan generator has fixed BF16 kernels",
            )
        legacy_precision_keys = [key for key in ("bf16", "fp16") if key in training]
        if legacy_precision_keys:
            add(
                "error",
                "runtime.compute_precision_source",
                "training",
                "runtime.compute_precision is the source of truth; remove "
                + ", ".join(f"training.{key}" for key in legacy_precision_keys),
            )
        try:
            optimizer_contract = normalize_optimizer_contract(runtime.get("optimizer_contract"))
        except ValueError as exc:
            add("error", "runtime.optimizer_contract", "runtime.optimizer_contract", str(exc))
        else:
            if precision is not None:
                try:
                    validate_optimizer_state_precision(optimizer_contract, training.get("optim"), precision[2])
                except ValueError as exc:
                    add("error", "runtime.optimizer_precision", "runtime.optimizer_precision", str(exc))
        batch_size = training.get("per_device_train_batch_size")
        batch_is_auto = isinstance(batch_size, str) and batch_size.strip().lower() == "auto"
        if batch_size is not None and not batch_is_auto and (not isinstance(batch_size, int) or batch_size < 1):
            add(
                "error",
                "training.per_device_train_batch_size",
                "training.per_device_train_batch_size",
                "must be a positive integer or 'auto'",
            )
        if batch_is_auto:
            expected_global_batch = runtime.get("expected_global_batch_size")
            if not isinstance(expected_global_batch, int) or expected_global_batch < 1:
                add(
                    "error",
                    "runtime.expected_global_batch_size",
                    "runtime.expected_global_batch_size",
                    "must be a positive integer when training.per_device_train_batch_size is 'auto'",
                )
        gradient_accumulation = training.get("gradient_accumulation_steps")
        if gradient_accumulation is not None and (
            not isinstance(gradient_accumulation, int) or gradient_accumulation < 1
        ):
            add(
                "error",
                "training.gradient_accumulation_steps",
                "training.gradient_accumulation_steps",
                "must be a positive integer",
            )
        learning_rate = training.get("learning_rate")
        if learning_rate is not None and (not isinstance(learning_rate, (int, float)) or float(learning_rate) < 0.0):
            add("error", "training.learning_rate", "training.learning_rate", "must be non-negative")
        prompt_path = runtime.get("prompt_path")
        if isinstance(prompt_path, str) and _looks_local(prompt_path):
            resolved = _resolve_local_path(repo_path, prompt_path)
            if not resolved.exists():
                severity = "error" if strict_paths else "warning"
                add(severity, "path.missing", "runtime.prompt_path", f"Local path does not exist: {resolved}")

        effective_prompt = prompt_path
        if isinstance(effective_prompt, str) and effective_prompt:
            prompt_file = _resolve_local_path(repo_path, effective_prompt)
            if prompt_file.is_file():
                try:
                    adapter = load_prompt_adapter(str(prompt_file))
                    adapter.validate_collator_options(
                        context_mix=bool(runtime.get("context_mix"))
                        and not context_mix_uses_only_none(runtime.get("context_mix")),
                        enable_summary=bool(runtime.get("enable_summary")),
                        enable_geometry_memory=any(
                            name != "none" for name in selected_stack.get("geometry_memory", ["none"])
                        ),
                        enable_cognitive_map=any(
                            name != "none" for name in selected_stack.get("cognitive_map", ["none"])
                        ),
                        include_goal_text_labels=False,
                        enable_prompt_only_branch_training=False,
                    )
                except (ImportError, TypeError, ValueError) as exc:
                    add("error", "runtime.prompt_recipe", "runtime.prompt_path", str(exc))
        prompt_contracts = {
            "cognitive_map": ("none", "cognitive_map_tokens"),
            "geometry_memory": ("none", "geometry_tokens"),
        }
        for kind, (disabled_name, marker) in prompt_contracts.items():
            selected = selected_stack.get(kind, [disabled_name])
            enabled = any(name != disabled_name for name in selected)
            if not enabled:
                continue
            if not isinstance(effective_prompt, str) or not effective_prompt:
                add(
                    "error",
                    "runtime.prompt_contract",
                    "runtime.prompt_path",
                    f"enabled {kind} requires a prompt with a {marker} slot",
                )
                continue
            prompt_file = _resolve_local_path(repo_path, effective_prompt)
            if prompt_file.is_file():
                prompt_source = prompt_file.read_text(encoding="utf-8")
                if marker not in prompt_source:
                    add(
                        "error",
                        "runtime.prompt_contract",
                        "runtime.prompt_path",
                        f"{effective_prompt} does not declare the required {marker} slot for {kind}",
                    )

        data_sequence = _section(data_config, "data").get("sequence") if data_config is not None else None
        segment_length = runtime.get("sequence_tbptt_segment_length")
        if data_sequence is not None or segment_length is not None:
            if not _is_positive_int(segment_length):
                add(
                    "error",
                    "runtime.sequence_tbptt_segment_length",
                    "runtime.sequence_tbptt_segment_length",
                    "trajectory sequence training requires a positive TBPTT segment length",
                )
            elif (
                isinstance(data_sequence, dict)
                and _is_positive_int(data_sequence.get("length"))
                and segment_length > data_sequence["length"]
            ):
                add(
                    "error",
                    "runtime.sequence_tbptt_segment_length",
                    "runtime.sequence_tbptt_segment_length",
                    "TBPTT segment length cannot exceed the fixed data sequence length",
                )
        distillation_weight = runtime.get("policy_distillation_weight", 0.0)
        valid_distillation_weight = (
            isinstance(distillation_weight, (int, float))
            and not isinstance(distillation_weight, bool)
            and math.isfinite(distillation_weight)
            and distillation_weight >= 0
        )
        if not valid_distillation_weight:
            add(
                "error",
                "runtime.policy_distillation_weight",
                "runtime.policy_distillation_weight",
                "policy_distillation_weight must be finite and nonnegative",
            )
        for key in ("policy_teacher_checkpoint", "policy_teacher_prompt_path"):
            value = runtime.get(key)
            if (
                valid_distillation_weight
                and distillation_weight > 0
                and (not isinstance(value, str) or not value.strip())
            ):
                add(
                    "error",
                    "runtime.policy_teacher",
                    f"runtime.{key}",
                    f"positive policy_distillation_weight requires {key}",
                )
            elif value is not None and (not isinstance(value, str) or not value.strip()):
                add("error", "runtime.policy_teacher", f"runtime.{key}", "must be a nonempty path")
            elif isinstance(value, str) and _looks_local(value) and not _resolve_local_path(repo_path, value).exists():
                add(
                    "error" if strict_paths else "warning",
                    "path.missing",
                    f"runtime.{key}",
                    "Teacher path does not exist",
                )
        if valid_distillation_weight and distillation_weight > 0 and data_sequence is None:
            add(
                "error",
                "runtime.policy_distillation_sequence",
                "data.sequence",
                "policy distillation requires trajectory sequence data",
            )

        context_mix = runtime.get("context_mix")
        try:
            parsed_mix = parse_context_mix(context_mix or "")
        except (TypeError, ValueError) as exc:
            add("error", "runtime.context_mix", "runtime.context_mix", str(exc))
            parsed_mix = {}
        needs_action_context = context_mix_requires_future_tokens(parsed_mix)
        if model_type == "understander":
            if any(name != "none" and weight > 0 for name, weight in parsed_mix.items()):
                add(
                    "error",
                    "runtime.context_mix",
                    "runtime.context_mix",
                    "understander currently requires context_mix: {none: 1.0}; action targets are encoded by the model",
                )
            for key in (
                "tune_dit",
                "tune_bridge",
                "enable_summary",
                "enable_relative_aux_abs_loss",
                "loss_use_timestep_reweight",
            ):
                if runtime.get(key):
                    add("error", "runtime.unsupported_field", f"runtime.{key}", f"understander does not support {key}")
        if needs_action_context and model_spec is not None:
            if "supports_action_context_tokens" not in model_spec.provides:
                add(
                    "error",
                    "runtime.missing_capability",
                    "runtime.context_mix",
                    f"model:{model_type} does not support future action-context tokens",
                )
        needs_generator_label_context = context_mix_requires_generator_label_context(parsed_mix)
        if needs_generator_label_context and model_spec is not None:
            if "supports_generator_label_context" not in model_spec.provides:
                add(
                    "error",
                    "runtime.missing_capability",
                    "runtime.context_mix",
                    f"model:{model_type} does not support generator-visible assistant labels",
                )
        if bool(runtime.get("enable_knowledge_insulation")) and model_spec is not None:
            try:
                attention_execution = normalize_training_attention_execution(
                    model_section(model_config).get("training_attention_execution")
                    if model_config is not None
                    else None
                )
            except ValueError:
                # The model field validator reports unsupported values above.
                attention_execution = None
            if attention_execution in JOINT_TRAINING_ATTENTION_EXECUTIONS:
                add(
                    "error",
                    "model.training_attention_execution",
                    "runtime.enable_knowledge_insulation",
                    f"training_attention_execution={attention_execution!r} does not support knowledge insulation",
                )
            if "supports_knowledge_insulation" not in model_spec.provides:
                add(
                    "error",
                    "runtime.missing_capability",
                    "runtime.enable_knowledge_insulation",
                    f"model:{model_type} does not support knowledge insulation",
                )
        rtc_max_delay = runtime.get("rtc_training_max_delay_steps", 0)
        if not isinstance(rtc_max_delay, int) or isinstance(rtc_max_delay, bool):
            add(
                "error",
                "runtime.rtc_training_max_delay_steps",
                "runtime.rtc_training_max_delay_steps",
                "must be an integer",
            )
        elif rtc_max_delay < 0:
            add(
                "error",
                "runtime.rtc_training_max_delay_steps",
                "runtime.rtc_training_max_delay_steps",
                "must be non-negative",
            )
        elif rtc_max_delay > 0:
            if model_spec is not None and "supports_action_prefix_conditioning" not in model_spec.provides:
                add(
                    "error",
                    "runtime.missing_capability",
                    "runtime.rtc_training_max_delay_steps",
                    f"model:{model_type} does not support trained action-prefix conditioning",
                )
            if (
                model_type == "conditioned"
                and conditioned_assembly is not None
                and not conditioned_assembly.supports_action_prefix_conditioning
            ):
                add(
                    "error",
                    "runtime.missing_capability",
                    "runtime.rtc_training_max_delay_steps",
                    "The configured Conditioned action core does not provide trained action-prefix conditioning",
                )
            data = _section(data_config, "data") if data_config is not None else {}
            action_horizon = data.get("action_horizon")
            if isinstance(action_horizon, int) and rtc_max_delay >= action_horizon:
                add(
                    "error",
                    "runtime.rtc_training_max_delay_steps",
                    "runtime.rtc_training_max_delay_steps",
                    f"must be smaller than data.action_horizon={action_horizon}",
                )

    if data_config is not None and runtime_objectives is not None:
        data = _section(data_config, "data")
        for target in sorted(runtime_objectives.required_targets):
            incompatible = []
            available = False
            for index, source in enumerate(data.get("datasets") or []):
                if not isinstance(source, dict):
                    continue
                try:
                    adapter = get_dataset_adapter(source.get("adapter"))
                except ValueError:
                    continue
                if target not in adapter.targets:
                    incompatible.append(f"datasets[{index}]={adapter.name}")
                else:
                    available = True
            # Action masks permit LM-only sources in mixed training. At least
            # one source must still supply the requested action supervision.
            if incompatible and (target != ACTION_TARGET or not available):
                add(
                    "error",
                    "runtime.objective_target",
                    "runtime.objectives",
                    f"{target} is unavailable from: " + ", ".join(incompatible),
                )

    if accelerate_config is not None:
        for issue in source_accelerate_issues(accelerate_config):
            add("error", issue.code, issue.location, issue.message)
        accelerate = accelerate_config if isinstance(accelerate_config, dict) else {}
        distributed_type = str(accelerate.get("distributed_type", "NO")).strip().upper()
        routing_layers = runtime.get("understander_action_grad_last_n_layers", -1)
        if (
            distributed_type == "DEEPSPEED"
            and runtime_objectives is not None
            and runtime_objectives.action_enabled
            and isinstance(routing_layers, int)
            and routing_layers >= 0
        ):
            add(
                "error",
                "accelerate.gradient_routing",
                "runtime.understander_action_grad_last_n_layers",
                "Enactive's DeepSpeed integration does not implement per-loss gradient routing; "
                "use a supported training backend, or explicitly set "
                "understander_action_grad_last_n_layers=-1 to train without gradient routing.",
            )
        if precision is not None and distributed_type in {"DEEPSPEED", "FSDP"}:
            try:
                if distributed_type == "DEEPSPEED":
                    validate_deepspeed_precision(
                        *precision[:3],
                        precision_overrides,
                        reduction_precision=precision[3],
                    )
                else:
                    validate_fsdp_precision(*precision[:3], precision_overrides)
            except ValueError as exc:
                add("error", "accelerate.precision", "runtime.compute_precision", str(exc))
        elif precision is not None and precision[3] != precision[2]:
            add(
                "error",
                "accelerate.precision",
                "runtime.reduction_precision",
                "Enactive's ordinary/DDP Trainer requires reduction_precision to match optimizer_precision",
            )
        if distributed_type == "DEEPSPEED" and runtime.get("parameter_ema_decay") is not None:
            add(
                "error",
                "accelerate.parameter_ema_backend",
                "accelerate.distributed_type",
                "DeepSpeed is incompatible with runtime.parameter_ema_decay; use FSDP or DDP",
            )
        if distributed_type == "FSDP" and runtime.get("parameter_ema_decay") is not None:
            fsdp = accelerate.get("fsdp_config")
            fsdp = fsdp if isinstance(fsdp, dict) else {}
            if fsdp.get("fsdp_use_orig_params") is not True:
                add(
                    "error",
                    "accelerate.parameter_ema_fsdp",
                    "accelerate.fsdp_config.fsdp_use_orig_params",
                    "FSDP parameter EMA requires fsdp_use_orig_params=true",
                )
    if training_yaml_sources:
        from enactive.training.sft.cli_config import validate_training_yaml_configs

        configs = [
            (scope, training_yaml_sources[scope], config)
            for scope, config in (("model", model_config), ("runtime", runtime_config))
            if scope in training_yaml_sources and config is not None
        ]
        try:
            validate_training_yaml_configs(configs)
        except (ArgumentError, ValueError) as exc:
            add("error", "training.arguments", "training", str(exc))

    return ValidationReport(tuple(issues))
