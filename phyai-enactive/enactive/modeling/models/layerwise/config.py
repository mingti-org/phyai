"""One checkpoint identity with component-owned configuration codecs."""

from __future__ import annotations

from enactive.modeling.models.common.enactive_config import EnactiveConfig
from enactive.modeling.models.layerwise.components import (
    generator_core_from_config,
    generator_core_spec,
    registered_generator_cores,
)


class LayerwiseConfig(EnactiveConfig):
    model_type = "layerwise"
    checkpoint_family = "layerwise"
    is_composition = True
    generator_core = None

    @classmethod
    def model_yaml_variants(cls):
        from itertools import product

        from enactive.modeling.components.catalog import component_specs

        def selections(kind):
            active = ({f"{kind}.type": spec.name} for spec in component_specs(kind=kind, model_type=cls.model_type)
                      if isinstance(spec.config_value, dict) and spec.config_value.get("type") not in (None, "none"))
            return (*active, {})

        return tuple(
            {"generator_core": core, **memory, **geometry}
            for core, memory, geometry in product(
                registered_generator_cores(), selections("generator_memory"), selections("geometry_memory"),
            )
        )

    def __new__(cls, *args, **kwargs):
        if cls is LayerwiseConfig:
            codec = generator_core_spec(generator_core_from_config(kwargs)).config_class()
            return object.__new__(codec)
        return super().__new__(cls)

    def __init__(self, *, generator_core=None, **kwargs):
        expected = type(self).generator_core
        selected = expected if generator_core is None else generator_core_spec(generator_core).name
        if selected != expected:
            raise ValueError(f"{type(self).__name__} requires generator_core={expected!r}, got {selected!r}")
        self.generator_core = selected
        super().__init__(**kwargs)

    def validate_checkpoint_identity(self):
        super().validate_checkpoint_identity()
        if self.generator_core != type(self).generator_core:
            raise ValueError(
                f"{type(self).__name__} requires generator_core={type(self).generator_core!r}, "
                f"got {self.generator_core!r}"
            )

    def to_dict(self):
        self.validate_checkpoint_identity()
        return super().to_dict()

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        selected = generator_core_from_config(config_dict)
        if cls is LayerwiseConfig:
            return generator_core_spec(selected).config_class().from_dict(config_dict, **kwargs)
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def from_json_file(cls, json_file):
        # HF's default directly invokes the constructor, bypassing the
        # component checkpoint codec and its serialized-contract validation.
        return cls.from_dict(cls._dict_from_json_file(json_file))
