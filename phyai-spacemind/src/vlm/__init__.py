"""Canonical L3 VLM client, replica scheduler, and DAgger router package."""

from __future__ import annotations

from .client import (
    QwenClient,
    VlmReply,
    encode_image_bytes,
    resolve_api_key,
    resolve_provider,
)
from .endpoints import (
    IMAGE_SIDES,
    ROLES,
    ReplicatedClient,
    client_for,
    load_dotenv,
    thinking_call_kwargs,
    thinking_for,
)
from .router import DaggerClient, InterventionPolicy, build_role_client

__all__ = [
    "DaggerClient",
    "IMAGE_SIDES",
    "InterventionPolicy",
    "QwenClient",
    "ROLES",
    "ReplicatedClient",
    "VlmReply",
    "build_role_client",
    "client_for",
    "encode_image_bytes",
    "load_dotenv",
    "resolve_api_key",
    "resolve_provider",
    "thinking_call_kwargs",
    "thinking_for",
]
