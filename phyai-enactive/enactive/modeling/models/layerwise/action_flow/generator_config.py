from __future__ import annotations

from dataclasses import dataclass, field

from transformers import PretrainedConfig

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig


@dataclass
class ActionFlowGeneratorConfig(PretrainedConfig):
    model_type = "action_flow_generator"

    generator_cfg: FlowmatchingGeneratorConfig = field(
        default_factory=FlowmatchingGeneratorConfig,
        metadata={"help": "Action-flow generator configuration."},
    )

    def __init__(
        self,
        generator_cfg: FlowmatchingGeneratorConfig | dict | None = None,
        model_type: str | None = None,
        **kwargs,
    ):
        if model_type is not None and model_type != type(self).model_type:
            raise ValueError(
                f"ActionFlowGeneratorConfig requires model_type={type(self).model_type!r}, got {model_type!r}"
            )
        super().__init__(**kwargs)
        if isinstance(generator_cfg, dict):
            generator_cfg = dict(generator_cfg)
            generator_cfg.pop("norm_stats", None)
            self.generator_cfg = FlowmatchingGeneratorConfig(**generator_cfg)
        else:
            self.generator_cfg = generator_cfg or FlowmatchingGeneratorConfig()
