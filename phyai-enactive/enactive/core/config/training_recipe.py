"""Read the training recipe selector without importing a trainer or a backend."""

from collections.abc import Mapping
from typing import Any


OFFLINE_ACTOR_CRITIC = "offline_actor_critic"


def runtime_recipe(config: Mapping[str, Any]) -> str | None:
    """Identify a declared Runtime recipe; ordinary SFT and job documents have no selector."""
    runtime = config.get("runtime")
    if not isinstance(runtime, Mapping):
        return None
    if "bc_mc" in runtime:
        if len(runtime) != 1:
            raise ValueError("Legacy runtime.bc_mc cannot be combined with runtime.recipe or other Runtime fields")
        return OFFLINE_ACTOR_CRITIC
    if "actor" in runtime or "critic" in runtime:
        raise ValueError("runtime.actor/runtime.critic are retired: put structure in --model and losses in runtime.objectives")
    if "recipe" not in runtime:
        return None
    recipe = runtime["recipe"]
    if recipe != OFFLINE_ACTOR_CRITIC:
        raise ValueError(f"Unsupported runtime.recipe {recipe!r}; expected {OFFLINE_ACTOR_CRITIC!r}")
    return OFFLINE_ACTOR_CRITIC
