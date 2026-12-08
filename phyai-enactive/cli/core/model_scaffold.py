from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from enactive.core.checkpoint.hygiene import _RETIRED_MODEL_IDENTITIES


_SAFE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ScaffoldResult:
    model_type: str
    class_name: str
    paths: tuple[Path, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_type": self.model_type,
            "class_name": self.class_name,
            "paths": [str(path) for path in self.paths],
        }


def normalize_model_name(name: str) -> str:
    value = str(name).strip().lower().replace("-", "_")
    if not _SAFE_NAME.fullmatch(value):
        raise ValueError("model name must match [a-z][a-z0-9_]*")
    if value in _RETIRED_MODEL_IDENTITIES:
        raise ValueError(f"model name {value!r} is a retired architecture identity")
    return value


def _class_stem(model_type: str) -> str:
    return "".join(part.capitalize() for part in model_type.split("_"))


def _component_spec_source(model_type: str) -> str:
    return f'''from __future__ import annotations

from enactive.modeling.components.spec import ComponentSpec
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities


CAPABILITIES = EnactiveStreamCapabilities(
    uses_generator_images=False,
    supports_lm_loss=False,
)

COMPONENT_SPEC = ComponentSpec(
    kind="model",
    name="{model_type}",
    summary="Locally scaffolded Enactive model.",
    status="experimental",
    compatible_model_modes=frozenset({{"{model_type}"}}),
    provides=CAPABILITIES.enabled_names(),
    config_key="model.model_type",
    config_value="{model_type}",
    properties=CAPABILITIES.to_properties(),
    source="enactive.modeling.models.{model_type}.model:Enactive{_class_stem(model_type)}",
)
'''


def _config_source(model_type: str) -> str:
    stem = _class_stem(model_type)
    return f'''from __future__ import annotations

from enactive.modeling.models.common.enactive_config import EnactiveConfig


class Enactive{stem}Config(EnactiveConfig):
    model_type = "{model_type}"
    checkpoint_family = "{model_type}"

    def __init__(
        self,
        action_dim: int = 4,
        action_horizon: int = 16,
        state_dim: int = 4,
        goal_dim: int = 4,
        hidden_size: int = 128,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.hidden_size = int(hidden_size)
'''


def _model_source(model_type: str) -> str:
    stem = _class_stem(model_type)
    return f'''from __future__ import annotations

import torch
from torch import nn

from enactive.modeling.models.common.null_understander import NullUnderstander
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.{model_type}.component_spec import CAPABILITIES
from enactive.modeling.models.{model_type}.config import Enactive{stem}Config


class Enactive{stem}(EnactiveBase):
    config_class = Enactive{stem}Config
    base_model_prefix = ""
    stream_capabilities = CAPABILITIES

    def __init__(self, config: Enactive{stem}Config):
        super().__init__(config)
        self.understander = NullUnderstander()
        self.generator = nn.Sequential(
            nn.Linear(config.state_dim + config.goal_dim, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.action_horizon * config.action_dim),
        )
        self.post_init()

    @classmethod
    def export_init_checkpoint(cls, output_dir: str, **kwargs) -> str:
        from enactive.modeling.models.{model_type}.init_export import export_{model_type}_init

        return export_{model_type}_init(output_dir=output_dir, **kwargs)

    def _features(self, state, goal):
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device)
        goal = torch.as_tensor(goal, dtype=self.dtype, device=self.device)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if goal.ndim == 1:
            goal = goal.unsqueeze(0)
        return torch.cat([state, goal], dim=-1)

    def _predict_features(self, features):
        action = self.generator(features)
        return action.view(features.shape[0], self.config.action_horizon, self.config.action_dim)

    def _predict(self, state, goal):
        return self._predict_features(self._features(state, goal))

    def forward(self, state, goal, action=None, actions=None, **_):
        target = action if action is not None else actions
        if target is None:
            raise ValueError("training batch requires action or actions")
        prediction = self._predict(state, goal)
        target = torch.as_tensor(target, dtype=prediction.dtype, device=prediction.device)
        loss = torch.nn.functional.mse_loss(prediction, target)
        return {{"loss": loss, "action_pred": prediction}}

    @torch.no_grad()
    def get_action(self, inputs=None, **kwargs):
        payload = dict(inputs or {{}})
        payload.update(kwargs)
        return {{"action_pred": self._predict(payload["state"], payload["goal"])}}
'''


def _init_export_source(model_type: str) -> str:
    stem = _class_stem(model_type)
    return f'''from __future__ import annotations

from pathlib import Path

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint


def export_{model_type}_init(output_dir: str, **kwargs) -> str:
    from enactive.modeling.models.{model_type}.config import Enactive{stem}Config
    from enactive.modeling.models.{model_type}.model import Enactive{stem}

    target = Path(output_dir)
    begin_policy_export(target)
    config = Enactive{stem}Config(
        action_dim=int(kwargs.get("action_dim", 4)),
        action_horizon=int(kwargs.get("action_horizon", 16)),
    )
    Enactive{stem}(config).save_pretrained(target)
    write_policy_export_contract(
        target,
        artifact_stage="initialization",
        action_horizon=config.action_horizon,
    )
    finalize_policy_checkpoint(target, purpose="load")
    return str(target)
'''


def _init_source(model_type: str) -> str:
    stem = _class_stem(model_type)
    return f'''from enactive.modeling.models.{model_type}.config import Enactive{stem}Config
from enactive.modeling.models.{model_type}.model import Enactive{stem}

MODEL_CLASS = Enactive{stem}

__all__ = ["MODEL_CLASS", "Enactive{stem}", "Enactive{stem}Config"]
'''


def _yaml_source(model_type: str) -> str:
    return f'''model:
  model_type: {model_type}
  action_dim: 4
  state_input_mode: gen
'''


def _doc_source(model_type: str) -> str:
    stem = _class_stem(model_type)
    return f'''# Enactive-{stem}

This model was generated with `enactive model create {model_type}`.

Implementation: `enactive/modeling/models/{model_type}/model.py`

Model config: `scripts/configs/models/enactive_{model_type}__base.yaml`

Replace the sample state/goal MLP while preserving `EnactiveBase`, `MODEL_CLASS`,
`COMPONENT_SPEC`, and the unified training/inference contracts.
'''


def create_model_scaffold(
    repo: str | Path,
    name: str,
) -> ScaffoldResult:
    repo_path = Path(repo).resolve()
    model_type = normalize_model_name(name)
    stem = _class_stem(model_type)
    model_dir = repo_path / "enactive" / "modeling" / "models" / model_type
    config_path = repo_path / "scripts" / "configs" / "models" / f"enactive_{model_type}__base.yaml"
    doc_path = repo_path / "docs" / "architecture" / "models" / f"enactive_{model_type}.md"
    paths = (
        model_dir / "__init__.py",
        model_dir / "component_spec.py",
        model_dir / "config.py",
        model_dir / "model.py",
        model_dir / "init_export.py",
        config_path,
        doc_path,
    )
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing scaffold files: {existing}")

    model_dir.mkdir(parents=True, exist_ok=False)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    sources = (
        _init_source(model_type),
        _component_spec_source(model_type),
        _config_source(model_type),
        _model_source(model_type),
        _init_export_source(model_type),
        _yaml_source(model_type),
        _doc_source(model_type),
    )
    for path, source in zip(paths, sources, strict=True):
        path.write_text(source, encoding="utf-8")
    return ScaffoldResult(model_type, f"Enactive{stem}", paths)
