"""Sample-stable random identities for topology-independent training draws."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


TRAINING_RNG_KEY_FIELD = "training_rng_key"
TRAINING_RNG_KEY_VERSION = 1
TRAINING_RNG_DOMAINS = frozenset(
    {"context", "flow_noise", "flow_rtc_prefix", "flow_time"}
)
_REQUIRED_KEY_FIELDS = frozenset(
    {
        "version",
        "training_seed",
        "logical_epoch",
        "component_name",
        "component_index",
        "source_identity",
        "sampling_cycle",
    }
)


def make_training_rng_key(
    *,
    training_seed: int,
    logical_epoch: int,
    component_name: str,
    component_index: int,
    source_identity: Any,
    sampling_cycle: int,
) -> dict[str, Any]:
    """Build the canonical, rank-independent identity for one training sample."""
    key = {
        "version": TRAINING_RNG_KEY_VERSION,
        "training_seed": int(training_seed),
        "logical_epoch": int(logical_epoch),
        "component_name": str(component_name),
        "component_index": int(component_index),
        "source_identity": source_identity,
        "sampling_cycle": int(sampling_cycle),
    }
    _canonical_key_bytes(key)
    return key


def require_training_rng_key(sample_meta: Any) -> Mapping[str, Any]:
    """Return a validated canonical key or fail before stochastic training."""
    if not isinstance(sample_meta, Mapping):
        raise TypeError("sample_meta must be a mapping for sample-stable training RNG")
    key = sample_meta.get(TRAINING_RNG_KEY_FIELD)
    if not isinstance(key, Mapping):
        raise KeyError(
            f"sample_meta.{TRAINING_RNG_KEY_FIELD} is required for stochastic training"
        )
    _canonical_key_bytes(key)
    return key


def training_rng_seed(key: Mapping[str, Any], *, domain: str) -> int:
    """Hash one canonical sample key and semantic domain to a positive int64 seed."""
    normalized_domain = str(domain).strip().lower()
    if normalized_domain not in TRAINING_RNG_DOMAINS:
        raise ValueError(
            f"training RNG domain must be one of {sorted(TRAINING_RNG_DOMAINS)}, "
            f"got {domain!r}"
        )
    payload = b"enactive-training-rng-v1\0" + normalized_domain.encode("utf-8") + b"\0"
    digest = hashlib.blake2b(
        payload + _canonical_key_bytes(key),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)


def training_rng_uniform(key: Mapping[str, Any], *, domain: str) -> float:
    """Map a stable seed to one deterministic uniform variate in [0, 1)."""
    seed = training_rng_seed(key, domain=domain)
    # Use the upper 53 bits so the result is exactly representable as float64.
    return float(seed >> 10) / float(1 << 53)


def _canonical_key_bytes(key: Mapping[str, Any]) -> bytes:
    unknown = sorted(set(key) - _REQUIRED_KEY_FIELDS)
    missing = sorted(_REQUIRED_KEY_FIELDS - set(key))
    if missing or unknown:
        raise ValueError(
            "invalid training RNG key fields: "
            f"missing={missing}, unknown={unknown}"
        )
    if int(key["version"]) != TRAINING_RNG_KEY_VERSION:
        raise ValueError(
            f"unsupported training RNG key version: {key['version']!r}"
        )
    normalized = {
        "version": TRAINING_RNG_KEY_VERSION,
        "training_seed": int(key["training_seed"]),
        "logical_epoch": int(key["logical_epoch"]),
        "component_name": str(key["component_name"]),
        "component_index": int(key["component_index"]),
        "source_identity": key["source_identity"],
        "sampling_cycle": int(key["sampling_cycle"]),
    }
    try:
        encoded = json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TypeError("training RNG source_identity must be JSON serializable") from exc
    return encoded
