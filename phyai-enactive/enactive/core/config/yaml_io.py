from pathlib import Path
from typing import Any, TextIO

import yaml
from yaml.composer import ComposerError
from yaml.constructor import ConstructorError
from yaml.events import AliasEvent

from enactive.core.config.environment import expand_config_environment


class DuplicateConfigKeyError(ConstructorError):
    """A configuration mapping declares the same key twice."""


class RecursiveConfigAliasError(ComposerError):
    """An alias refers to a configuration node that is still being composed."""


class _ConfigLoader(yaml.SafeLoader):
    def __init__(self, stream) -> None:
        super().__init__(stream)
        self._checked_mappings: set[yaml.MappingNode] = set()
        self._active_anchors: set[str] = set()

    def compose_node(self, parent, index):
        event = self.peek_event()
        anchor = event.anchor
        if isinstance(event, AliasEvent):
            if anchor in self._active_anchors:
                raise RecursiveConfigAliasError(
                    None, None, f"recursive YAML alias {anchor!r}", event.start_mark
                )
        elif anchor is not None and anchor not in self._active_anchors:
            self._active_anchors.add(anchor)
            try:
                return super().compose_node(parent, index)
            finally:
                self._active_anchors.remove(anchor)
        return super().compose_node(parent, index)

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        # A YAML merge may provide defaults. An explicit key can override a
        # merged default, but writing the same explicit key twice is ambiguous.
        # Merge aliases may cause PyYAML to revisit a mapping it has flattened.
        if node in self._checked_mappings:
            return
        seen = set()
        for key_node, _ in node.value:
            is_merge = key_node.tag == "tag:yaml.org,2002:merge"
            if key_node.tag == "tag:yaml.org,2002:value":
                key_node.tag = "tag:yaml.org,2002:str"
            key = "<<" if is_merge else self.construct_object(key_node)
            identity = (is_merge, key)
            try:
                if identity not in seen:
                    seen.add(identity)
                    continue
            except TypeError as exc:
                raise ConstructorError("while reading a config mapping", node.start_mark,
                                       "unhashable mapping key", key_node.start_mark) from exc
            raise DuplicateConfigKeyError("while reading a config mapping", node.start_mark,
                                          f"duplicate key {key!r}", key_node.start_mark)
        super().flatten_mapping(node)
        self._checked_mappings.add(node)


def parse_config_yaml(stream: str | TextIO) -> Any:
    return yaml.load(stream, Loader=_ConfigLoader)


def read_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Read one repository configuration without losing duplicate keys."""
    with Path(path).open(encoding="utf-8") as stream:
        data = parse_config_yaml(stream)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must contain a mapping: {path}")
    return expand_config_environment(data)
