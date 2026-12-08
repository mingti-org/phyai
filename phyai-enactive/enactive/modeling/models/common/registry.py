from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

from transformers import PreTrainedModel

from enactive.core.checkpoint.hygiene import _RETIRED_MODEL_IDENTITIES
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    checkpoint_model_family,
    load_checkpoint_manifest,
)
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.core.checkpoint.policy_contract import normalize_online_policy_contract
from enactive.modeling.models.common.model_catalog import built_in_model_types, model_config_target, model_target


def infer_model_type_from_config_data(config_data: dict) -> str:
    return checkpoint_model_family(config_data)


def infer_model_type_from_config(config: EnactiveConfig) -> str:
    return infer_model_type_from_config_data(config.to_dict())


def infer_model_type_from_path(model_name_or_path: str) -> str:
    config_path = Path(model_name_or_path).expanduser()
    if config_path.is_file():
        config_path = config_path.parent
    config_file = config_path / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Checkpoint config.json does not exist: {config_file}")
    with config_file.open("r", encoding="utf-8") as f:
        config_data = json.load(f)
    return infer_model_type_from_config_data(config_data)


def checkpoint_online_policy_contract(model_name_or_path: str) -> str:
    """Read serving metadata without loading model config objects or weights."""

    root = Path(model_name_or_path).expanduser()
    if root.is_file():
        root = root.parent
    config_path = root / "config.json"
    with config_path.open("r", encoding="utf-8") as stream:
        config_data = json.load(stream)
    if not isinstance(config_data, dict):
        raise ValueError(f"Checkpoint config.json must contain an object: {config_path}")
    if "online_policy_contract" in config_data:
        raise ValueError("online_policy_contract belongs to checkpoint_manifest.json runtime, not config.json")
    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    manifest = load_checkpoint_manifest(
        manifest_path,
        config_path=config_path,
        require_sidecars=False,
    )
    contract = manifest["runtime"].get("online_policy_contract")
    if contract is None:
        raise ValueError("Checkpoint runtime must declare online_policy_contract before serving")
    return normalize_online_policy_contract(contract)


_SAFE_MODEL_TYPE = re.compile(r"^[a-z][a-z0-9_]*$")


def registered_model_types() -> tuple[str, ...]:
    """Return built-ins plus locally scaffolded ``enactive.modeling.models.<model_type>`` packages."""

    model_types = set(built_in_model_types())
    models_root = Path(__file__).resolve().parents[1]
    for child in models_root.iterdir():
        if (
            child.is_dir()
            and child.name not in _RETIRED_MODEL_IDENTITIES
            and (child / "__init__.py").is_file()
            and (child / "model.py").is_file()
            and _SAFE_MODEL_TYPE.fullmatch(child.name)
        ):
            model_types.add(child.name)
    return tuple(sorted(model_types))


def resolve_enactive_config_class(model_type: str) -> type[EnactiveConfig]:
    target = model_config_target(model_type)
    if target is None:
        return resolve_enactive_model_class(model_type).config_class
    module_path, class_name = target.split(":", 1)
    return getattr(importlib.import_module(module_path), class_name)


def register_enactive_auto_configs() -> None:
    """Register every built-in checkpoint config with Hugging Face AutoConfig."""

    from transformers import AutoConfig

    for model_type in built_in_model_types():
        config_class = resolve_enactive_config_class(model_type)
        AutoConfig.register(config_class.model_type, config_class, exist_ok=True)


def resolve_enactive_model_class(model_type: str) -> type[PreTrainedModel]:
    normalized_model_type = str(model_type).strip().lower()
    if normalized_model_type in _RETIRED_MODEL_IDENTITIES:
        raise ValueError(
            f"Retired model_type={normalized_model_type!r}; select a supported architecture "
            "in the Model YAML. Use `enactive ckpt migrate-model-type` for supported "
            "checkpoint identities or re-export the checkpoint."
        )
    target = model_target(normalized_model_type)
    if target is not None:
        module_path, class_name = target.split(":")
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    if _SAFE_MODEL_TYPE.fullmatch(normalized_model_type):
        try:
            module = importlib.import_module(f"enactive.modeling.models.{normalized_model_type}")
        except ModuleNotFoundError as exc:
            if exc.name != f"enactive.modeling.models.{normalized_model_type}":
                raise
        else:
            model_class = getattr(module, "MODEL_CLASS", None)
            if isinstance(model_class, type) and issubclass(model_class, EnactiveBase):
                return model_class
            raise ValueError(
                f"enactive.modeling.models.{normalized_model_type} exists but does not export MODEL_CLASS as an "
                "EnactiveBase subclass"
            )
    raise ValueError(
        f"Unknown model_type={model_type!r}. Expected one of: {', '.join(registered_model_types())}"
    )


def build_enactive_model(config: EnactiveConfig):
    model_class = resolve_enactive_model_class(infer_model_type_from_config(config))
    if not isinstance(config, model_class.config_class):
        config = model_class.config_class(**config.to_dict())
    return model_class(config)


def load_enactive_model(model_name_or_path: str, model_type: str | None = None, **kwargs):
    validate_loadable_policy_checkpoint(model_name_or_path)
    inferred_model_type = infer_model_type_from_path(model_name_or_path)
    if model_type is None:
        resolved_model_type = inferred_model_type
    else:
        resolved_model_type = str(model_type).strip().lower()
        config_path = Path(model_name_or_path).expanduser()
        if config_path.is_file():
            config_path = config_path.parent
        config_file = config_path / "config.json"
        if config_file.exists() and inferred_model_type != resolved_model_type:
            raise ValueError(
                "Requested model_type does not match checkpoint config.json: "
                f"requested={resolved_model_type}, checkpoint={inferred_model_type}, path={config_file}"
            )

    model_class = resolve_enactive_model_class(resolved_model_type)
    return model_class.from_pretrained(model_name_or_path, **kwargs)
