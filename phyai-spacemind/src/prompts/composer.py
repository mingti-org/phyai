"""Three-layer deterministic PromptComposer: base -> envs (with extends) -> skills (L3)."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from src.contracts.actions import build_command_schema
from src.contracts.profiles import EnvProfile
from src.contracts.robot import Capabilities
from src.contracts.skill_spec import SkillSpec

DEFAULT_PROMPTS_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RolePromptTemplate:
    system: str
    text: str


@dataclass(frozen=True)
class ComposedPrompts:
    """Fully composed, code-limit-synced prompts for every cognitive role."""

    planner: Dict[str, Any]
    executor: Dict[str, Any]
    memory: Dict[str, Any]
    loaded_layers: Tuple[str, ...]
    command_schema_json: str


def _apply_overlay(base: Dict[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for section, value in (patch or {}).items():
        if section == "extends":
            continue
        if isinstance(value, Mapping):
            target = out.setdefault(section, {})
            if not isinstance(target, dict):
                out[section] = deepcopy(dict(value))
                continue
            for key, subval in value.items():
                if key.endswith("_append"):
                    base_key = key[: -len("_append")]
                    prefix = str(target.get(base_key) or "").rstrip()
                    suffix = str(subval or "").strip()
                    target[base_key] = (
                        f"{prefix}\n\n{suffix}"
                        if prefix and suffix
                        else (suffix or prefix)
                    )
                else:
                    target[key] = deepcopy(subval)
        elif section.endswith("_append"):
            base_key = section[: -len("_append")]
            prefix = str(out.get(base_key) or "").rstrip()
            suffix = str(value or "").strip()
            out[base_key] = (
                f"{prefix}\n\n{suffix}" if prefix and suffix else (suffix or prefix)
            )
        else:
            out[section] = deepcopy(value)
    return out


class PromptComposer:
    """Strictly validates and composes base -> envs -> skills YAML layers with code-derived limits."""

    def __init__(self, prompts_root: Optional[Path] = None) -> None:
        self.root = (
            Path(prompts_root) if prompts_root is not None else DEFAULT_PROMPTS_ROOT
        )

    def _load_yaml_strict(self, rel_path: str) -> Dict[str, Any]:
        full = self.root / rel_path
        if not full.is_file():
            raise FileNotFoundError(f"Required prompt layer missing: {full}")
        loaded = yaml.safe_load(full.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Prompt layer {full} must parse to a YAML mapping")
        return loaded

    def _load_env_chain(
        self, env_key: str, visited: Optional[set[str]] = None
    ) -> List[Tuple[str, Dict[str, Any]]]:
        seen = set() if visited is None else visited
        if env_key in seen:
            raise ValueError(f"Circular prompt env extends detected at {env_key!r}")
        seen.add(env_key)
        rel = f"envs/{env_key}.yaml"
        doc = self._load_yaml_strict(rel)
        parent = doc.get("extends")
        chain: List[Tuple[str, Dict[str, Any]]] = []
        if parent:
            chain.extend(self._load_env_chain(str(parent).strip(), seen))
        chain.append((rel, doc))
        return chain

    def _format_capabilities_block(
        self, caps: Capabilities, active_skills: Sequence[SkillSpec]
    ) -> str:
        spec = caps.arm_spec()
        lines = [
            f"- active_frame: {caps.frame_name} (frame_epoch={caps.frame_epoch})",
            f"- active_arm: {caps.active_arm} (available arms: {', '.join(a.arm_id for a in caps.arms)})",
            f"- max_command_translation_mm: {caps.max_command_translation_m * 1000.0:.0f}",
            f"- max_command_rotation_deg: {math.degrees(caps.max_command_rotation_rad):.0f}",
            f"- max_speed_mm_s: {caps.max_speed_m_s * 1000.0:.0f} (default: {caps.default_speed_m_s * 1000.0:.0f})",
        ]
        if caps.table_z_m is not None and caps.floor_above_table_m is not None:
            floor_mm = (caps.table_z_m + caps.floor_above_table_m) * 1000.0
            lines.append(f"- hard_floor_z_mm: {floor_mm:.0f}")
        if spec.reach_m is not None:
            lines.append(f"- arm_reach_mm: {spec.reach_m * 1000.0:.0f}")
        if spec.gripper_open_span_m is not None:
            lines.append(
                f"- gripper_open_span_mm: {spec.gripper_open_span_m * 1000.0:.1f}"
            )
        lines.append(
            f"- enabled_skills: {', '.join(s.name for s in active_skills) if active_skills else 'none'}"
        )
        return "\n".join(lines)

    def compose(
        self,
        env_profile: EnvProfile,
        capabilities: Capabilities,
        active_skills: Sequence[SkillSpec] = (),
    ) -> ComposedPrompts:
        layers: List[str] = []
        planner = self._load_yaml_strict("base/planner.yaml")
        executor = self._load_yaml_strict("base/executor.yaml")
        memory = self._load_yaml_strict("base/memory.yaml")
        layers.extend(["base/planner.yaml", "base/executor.yaml", "base/memory.yaml"])

        for rel, env_doc in self._load_env_chain(env_profile.prompt_env):
            layers.append(rel)
            if "planner" in env_doc:
                planner = _apply_overlay(planner, env_doc["planner"])
            if "executor" in env_doc:
                executor = _apply_overlay(executor, env_doc["executor"])
            if "memory" in env_doc:
                memory = _apply_overlay(memory, env_doc["memory"])

        skill_cards: List[str] = []
        planner_skill_summaries: List[str] = []
        for spec in active_skills:
            rel = f"skills/{spec.overlay_key()}.yaml"
            sdoc = self._load_yaml_strict(rel)
            layers.append(rel)
            card = str(sdoc.get("card") or "").strip()
            schema_str = json.dumps(
                dict(spec.params_json_schema), sort_keys=True, ensure_ascii=False
            )
            skill_cards.append(
                f"### Skill `{spec.name}`\n{spec.summary}\n{card}\nParams JSON Schema: `{schema_str}`"
            )
            planner_skill_summaries.append(f"- `{spec.name}`: {spec.summary}")

        dirs_table = env_profile.load_directions()
        schema = build_command_schema(
            directions=list(dirs_table["directions"].keys()),
            rotations=list(dirs_table["rotations"].keys()),
            active_skills=active_skills,
            max_translation_mm=capabilities.max_command_translation_m * 1000.0,
            max_rotation_deg=math.degrees(capabilities.max_command_rotation_rad),
        )
        schema_json = json.dumps(schema, indent=2, ensure_ascii=False)
        caps_block = self._format_capabilities_block(capabilities, active_skills)
        cards_block = (
            "\n\n".join(skill_cards)
            if skill_cards
            else "(no mechanism skills enabled; use the 5 primitives only)"
        )
        planner_skills_block = (
            "Enabled mechanism skills available to the executor (describe high-level subgoals only; do NOT emit executor action JSON):\n"
            + "\n".join(planner_skill_summaries)
            if planner_skill_summaries
            else "(no mechanism skills enabled; executor uses primitives only)"
        )

        planner["capabilities_block"] = caps_block
        planner["skills_block"] = planner_skills_block
        executor["capabilities_block"] = caps_block
        executor["skills_block"] = cards_block
        executor["command_schema_json"] = schema_json
        return ComposedPrompts(
            planner=planner,
            executor=executor,
            memory=memory,
            loaded_layers=tuple(layers),
            command_schema_json=schema_json,
        )
