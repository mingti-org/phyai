"""Resolve configuration editor choices from their production registries."""

from __future__ import annotations

from copy import deepcopy
import dataclasses
from typing import Any, get_args

from enactive.modeling.components.catalog import component_specs
from enactive.modeling.components.vlm.names import normalize_understander_backend_name
from enactive.data.adapters import list_dataset_adapters


def _field_default(field: dataclasses.Field) -> Any:
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    return field.default


def _dataclass_defaults(cls: type[Any]) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    for field in dataclasses.fields(cls):
        value = _field_default(field)
        if value is None or isinstance(value, (str, int, float, bool)):
            defaults[field.name] = value
    return defaults


def _non_model_defaults() -> dict[str, dict[str, Any]]:
    from enactive.training.sft.args import (
        CoTrainDataArguments,
        EnactiveTrainingArguments,
        TrainingRuntimeArguments,
    )
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig

    runtime: dict[str, Any] = {}
    for key, value in _dataclass_defaults(TrainingRuntimeArguments).items():
        if value is not None:
            runtime[f"runtime.{key}"] = value
    for key, value in _dataclass_defaults(TrainerRuntimeConfig).items():
        if value is not None:
            runtime.setdefault(f"runtime.{key}", value)
    for key, value in _dataclass_defaults(EnactiveTrainingArguments).items():
        if value is not None:
            runtime[f"training.{key}"] = value
    data: dict[str, Any] = _dataclass_defaults(CoTrainDataArguments)
    return {"runtime": runtime, "data": data}


def _yaml_control_type(value: Any, annotation: Any) -> str:
    types = set(get_args(annotation) or (annotation,)) - {type(None)}
    if types == {bool} or isinstance(value, bool):
        return "boolean"
    if (types and types <= {int, float}) or isinstance(value, (int, float)):
        return "number"
    if types == {str} or isinstance(value, str):
        return "text"
    return "json"


def _yaml_leaves(path: str, value: Any):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from _yaml_leaves(f"{path}.{key}", child)
    else:
        yield path, value


def _model_fields(model_type: str, selectors: dict, defaults: dict) -> dict[str, dict]:
    from enactive.core.config.visual_memory import VIDEO_VIT_MODEL_DEFAULTS, VISUAL_MEMORY_MODEL_ALIASES
    from enactive.modeling.components.cognitive_map.config import COGNITIVE_MAP_MODEL_ALIASES
    from enactive.modeling.models.common.model_catalog import model_execution_spec
    from enactive.training.sft.cli_config import model_yaml_fields

    result = {}
    capabilities = model_execution_spec(model_type, selectors).capabilities
    for name, field in model_yaml_fields(model_type, selectors.get("generator_core")).items():
        if name in VISUAL_MEMORY_MODEL_ALIASES or name in COGNITIVE_MAP_MODEL_ALIASES:
            continue
        value = defaults[name] if name in defaults else _field_default(field)
        if name == "visual_memory":
            video_defaults = VIDEO_VIT_MODEL_DEFAULTS if capabilities.supports_visual_memory else {}
            value = {**video_defaults, "history": None, **value}
        for path, default in _yaml_leaves(name, value):
            root = path == name
            control_type = _yaml_control_type(default, field.type if root else None)
            if root and field.metadata.get("yaml_json"):
                control_type = "json"
            control = {"path": path, "type": control_type}
            if default is dataclasses.MISSING:
                control["required"] = True
            else:
                control["default"] = default
            if default is None or (root and type(None) in get_args(field.type)):
                control["nullable"] = True
            if root and field.metadata.get("help"):
                control["help"] = field.metadata["help"]
            if root and "choices" in field.metadata:
                control["options"] = list(field.metadata["choices"])
            result[path] = control
    return result


def _resolve_model_profiles(schema: dict) -> None:
    from enactive.modeling.models.common.registry import resolve_enactive_config_class

    scope = schema["scopes"]["models"]
    scope_paths = {field["path"] for field in scope["fields"]}
    recipes = {recipe["id"]: recipe for recipe in schema["recipes"] if recipe["scope"] == "models"}
    for spec in component_specs(kind="model"):
        if spec.name not in recipes:
            recipe = {"id": spec.name, "scope": "models", "title": spec.name,
                      "when": {"path": "model_type", "equals": spec.name}}
            schema["recipes"].append(recipe)
        else:
            recipe = recipes[spec.name]
        groups = [schema["fragments"][name] for name in recipe.get("fragments", [])] + [recipe]
        labels = {field["path"]: field for group in groups for field in group.get("fields", [])}
        aliases = {alias for field in labels.values() for alias in field.get("alternatives", [])}
        for field in [*scope["fields"], *labels.values()]:
            if "default" in field:
                raise ValueError(f"Model defaults belong to the Python configuration owner: {field['path']}")
        config_class = resolve_enactive_config_class(spec.name)
        profiles = []
        available = set()
        for selectors in config_class.model_yaml_variants():
            defaults = config_class.model_yaml_defaults(**selectors)
            inventory = _model_fields(spec.name, selectors, defaults)
            available.update(inventory)
            controls = []
            for path in dict.fromkeys([*labels, *inventory]):
                if path not in inventory or path in scope_paths or path in aliases:
                    continue
                definition = inventory[path]
                presentation = labels.get(path, {})
                if "type" in presentation and presentation["type"] != definition["type"]:
                    if definition["type"] != "json" or definition.get("default") is not None:
                        raise ValueError(f"Model YAML type for {spec.name}.{path} is {definition['type']}")
                controls.append({**definition, **presentation})
            profile: dict[str, Any] = {"fields": controls}
            if selectors:
                profile["when"] = {"all": [{"path": key, "equals": value} for key, value in selectors.items()]}
            profiles.append(profile)
        orphaned = (labels.keys() | aliases | scope_paths) - available
        if orphaned:
            raise ValueError(f"Unknown Model YAML fields in {spec.name} presentation: {sorted(orphaned)}")
        recipe["field_profiles"] = profiles


def resolve_config_schema_options(schema: dict[str, Any]) -> dict[str, Any]:
    """Populate a freshly loaded descriptor's ``options_source`` and reflected defaults in place.

    Model YAML fields are discovered independently of optional presentation metadata.
    """
    scope_defaults = _non_model_defaults()

    def attach_defaults(fields: Any, defaults: dict[str, Any]) -> None:
        if not isinstance(fields, list):
            return
        for field in fields:
            if not isinstance(field, dict) or "default" in field:
                continue
            path = field.get("path")
            if isinstance(path, str) and path in defaults and defaults[path] is not None:
                field["default"] = defaults[path]

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            source = value.get("options_source")
            if source is not None:
                kind = source["kind"]
                if kind == "data_adapter":
                    choices = list(list_dataset_adapters())
                else:
                    choices = [spec.name for spec in component_specs(**source)]
                    if kind == "vlm_backend":
                        choices.insert(0, normalize_understander_backend_name(None))
                if not choices:
                    raise ValueError(f"No registered choices for options_source={source!r}")
                value["options"] = choices
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(schema)
    if "models" in schema.get("scopes", {}):
        _resolve_model_profiles(schema)
    for scope_name, scope_spec in (schema.get("scopes") or {}).items():
        if isinstance(scope_spec, dict) and scope_name in scope_defaults:
            attach_defaults(scope_spec.get("fields"), scope_defaults[scope_name])
    fragments = schema.get("fragments") or {}
    for recipe in schema.get("recipes") or []:
        if not isinstance(recipe, dict):
            continue
        scope_name = recipe.get("scope")
        defaults = scope_defaults.get(scope_name)
        if not defaults:
            continue
        attach_defaults(recipe.get("fields"), defaults)
        for frag_name in recipe.get("fragments") or []:
            frag = fragments.get(frag_name)
            if isinstance(frag, dict):
                attach_defaults(frag.get("fields"), defaults)
    return schema


def model_config_option_states(
    schema: dict[str, Any], config: dict[str, Any], paths: list[str],
) -> dict[str, Any]:
    """Check editor choices with the production composition contract.

    Existing draft errors are reported separately: a choice that leaves the
    same error must remain selectable so users can repair one field at a time.
    """
    from enactive.core.config.composition import model_section, model_source_composition_errors

    fields: dict[str, dict[str, Any]] = {}
    groups = [schema["scopes"]["models"]]
    for recipe in schema["recipes"]:
        if recipe["scope"] == "models":
            groups.extend(schema["fragments"][name] for name in recipe.get("fragments", []))
            groups.append(recipe)
            groups.extend(recipe.get("field_profiles", []))
    for group in groups:
        for field in group.get("fields", []):
            if "options" in field:
                for path in [field["path"], *field.get("alternatives", [])]:
                    entry = fields.setdefault(path, {**field, "options": []})
                    for option in field["options"]:
                        if option not in entry["options"]:
                            entry["options"].append(option)

    original_errors = model_source_composition_errors(config)
    choices = {}
    for path in dict.fromkeys(paths):
        if path not in fields:
            raise ValueError(f"Unknown model editor choice field: {path}")
        choices[path] = []
        for value in fields[path]["options"]:
            candidate = deepcopy(config)
            target = model_section(candidate)
            parts = path.split(".")
            for part in parts[:-1]:
                if not isinstance(target.get(part), dict):
                    target[part] = {}
                target = target[part]
            target[parts[-1]] = value
            errors = model_source_composition_errors(candidate)
            added_errors = [error for error in errors if error not in original_errors]
            choices[path].append({
                "value": value,
                "enabled": fields[path].get("allow_transition", False) or not added_errors,
                "reasons": list(errors),
            })
    return {"fields": choices, "errors": list(original_errors)}
