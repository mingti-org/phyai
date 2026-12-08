"""Canonical online policy server entrypoint."""

from __future__ import annotations

import os


def main() -> None:
    checkpoint = os.getenv("ENACTIVE_SIM_MODEL_PATH", "").strip()
    if not checkpoint:
        raise FileNotFoundError("ENACTIVE_SIM_MODEL_PATH is required")
    from enactive.core.checkpoint.policy_contract import ONLINE_POLICY_CONTRACT_MANIPULATION
    from enactive.modeling.models.common.registry import checkpoint_online_policy_contract

    policy_contract = checkpoint_online_policy_contract(checkpoint)
    if policy_contract == ONLINE_POLICY_CONTRACT_MANIPULATION:
        from enactive.runtime.inference.manipulation.handler import run_manipulation_policy_server

        run_manipulation_policy_server()
        return

    from enactive.runtime.inference.navigation.handler import main as run_navigation_policy_server

    run_navigation_policy_server()


if __name__ == "__main__":
    main()
