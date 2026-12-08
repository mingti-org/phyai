"""SkillRegistry for instantiating and querying enabled MechanismSkills (L2)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.contracts.skill_spec import SkillSpec

from .alignment_move import AlignmentMoveSkill
from .base import MechanismSkill
from .capture_handoff import CaptureHandoffSkill
from .fastener_actuation import FastenerActuationSkill
from .keyed_insertion import KeyedInsertionSkill
from .linear_pull_push import LinearPullPushSkill

SkillFactory = Callable[[], MechanismSkill]

_BUILTIN_FACTORIES: Dict[str, SkillFactory] = {
    "capture_handoff": CaptureHandoffSkill,
    "alignment_move": AlignmentMoveSkill,
    "linear_pull_push": LinearPullPushSkill,
    "keyed_insertion": KeyedInsertionSkill,
    "fastener_actuation": FastenerActuationSkill,
}


def register_builtin_skills(
    extra: Optional[Dict[str, SkillFactory]] = None,
) -> Dict[str, SkillFactory]:
    out = dict(_BUILTIN_FACTORIES)
    if extra:
        out.update(extra)
    return out


class SkillRegistry:
    """Holds the active set of MechanismSkills enabled for a given environment profile."""

    def __init__(self, skills: Sequence[MechanismSkill] = ()) -> None:
        self._skills: Dict[str, MechanismSkill] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: MechanismSkill) -> None:
        self._skills[skill.spec.name] = skill

    def names(self) -> Tuple[str, ...]:
        return tuple(self._skills.keys())

    def specs(self) -> Tuple[SkillSpec, ...]:
        return tuple(skill.spec for skill in self._skills.values())

    def terminating_names(self) -> Tuple[str, ...]:
        return tuple(
            name for name, skill in self._skills.items() if skill.spec.terminates_batch
        )

    def get(self, name: str) -> MechanismSkill:
        key = str(name).strip().lower()
        if key not in self._skills:
            raise KeyError(
                f"Skill {key!r} is not enabled; active skills: {sorted(self._skills)}"
            )
        return self._skills[key]

    def __contains__(self, name: str) -> bool:
        return str(name).strip().lower() in self._skills


def build_skill_registry(
    enabled_names: Sequence[str],
    *,
    direction_table: Optional[Dict[str, object]] = None,
) -> SkillRegistry:
    """Build a SkillRegistry strictly for the skill names declared by ``EnvProfile.skills``."""
    factories = register_builtin_skills()
    instances: List[MechanismSkill] = []
    for raw_name in enabled_names:
        key = str(raw_name).strip().lower()
        if key not in factories:
            raise ValueError(
                f"Unknown MechanismSkill {key!r}; available: {sorted(factories)}"
            )
        inst = factories[key]()
        if direction_table is not None and hasattr(inst, "set_direction_table"):
            inst.set_direction_table(direction_table)
        instances.append(inst)
    return SkillRegistry(instances)
