"""Registration hooks for loading policy components into RLinf."""

from __future__ import annotations

def register_rlinf_components(*, force: bool = False) -> None:
    from rlinf.models import register_model

    def build_registered_policy(cfg, torch_dtype=None):
        from enactive.training.rl.policies.enactive import build_policy_model

        return build_policy_model(cfg, torch_dtype)

    register_model(
        "policy_model",
        build_registered_policy,
        category="embodied",
        force=force,
    )
