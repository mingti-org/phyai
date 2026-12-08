from __future__ import annotations


ONLINE_POLICY_CONTRACT_NAVIGATION = "navigation"
ONLINE_POLICY_CONTRACT_MANIPULATION = "manipulation"
_ONLINE_POLICY_CONTRACTS = frozenset(
    {
        ONLINE_POLICY_CONTRACT_NAVIGATION,
        ONLINE_POLICY_CONTRACT_MANIPULATION,
    }
)
_DEFAULT_CONTRACT_BY_MODEL_FAMILY = {
    "generator": ONLINE_POLICY_CONTRACT_MANIPULATION,
}


def normalize_online_policy_contract(
    value: str | None,
    *,
    model_family: str | None = None,
) -> str:
    default = _DEFAULT_CONTRACT_BY_MODEL_FAMILY.get(
        str(model_family or "").strip().lower(),
        ONLINE_POLICY_CONTRACT_NAVIGATION,
    )
    normalized = default if value is None else str(value).strip().lower()
    if normalized not in _ONLINE_POLICY_CONTRACTS:
        raise ValueError(
            "online_policy_contract must be one of "
            f"{sorted(_ONLINE_POLICY_CONTRACTS)}, got {value!r}"
        )
    return normalized


__all__ = [
    "ONLINE_POLICY_CONTRACT_MANIPULATION",
    "ONLINE_POLICY_CONTRACT_NAVIGATION",
    "normalize_online_policy_contract",
]
