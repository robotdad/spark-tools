"""Server-side principal & role mapping for the Ambrose GPU Broker.

Security invariants:
- Caller identity (`Actor`) is mapped ONLY from an immutable server-side profile
  registry (`SERVER_PROFILES`).
- No client argument, JSON-RPC field, or CLI `--role` flag can supply or elevate
  a caller's role.
- Remote stdio transport profiles NEVER include `ActorRole.OWNER`.
- Unknown or missing profiles default to least-privilege `READ_ONLY` (or fail
  closed when an explicit unknown profile name is requested).
"""

from __future__ import annotations

from types import MappingProxyType

from .models import Actor, ActorRole

DEFAULT_READONLY_PROFILE = "ssh-readonly"

# Immutable server-side allowlist for remote stdio / SSH MCP clients.
# Owner role is intentionally absent from remote stdio profiles.
SERVER_PROFILES: MappingProxyType[str, Actor] = MappingProxyType(
    {
        "ssh-readonly": Actor(
            principal="ssh-readonly",
            role=ActorRole.READ_ONLY,
        ),
        "codex-ducasse-ro": Actor(
            principal="codex-ducasse",
            role=ActorRole.READ_ONLY,
        ),
        "in-frame-coordinator": Actor(
            principal="in-frame-coordinator",
            role=ActorRole.LEASE_HOLDER,
        ),
        "dyad-preempt-caller": Actor(
            principal="dyad-preempt-caller",
            role=ActorRole.LEASE_HOLDER,
        ),
        "shadow-cauldron-app": Actor(
            principal="shadow-cauldron-app",
            role=ActorRole.LEASE_HOLDER,
        ),
    }
)


class IdentityError(ValueError):
    """Raised when an unknown or unauthorized server-side profile is requested."""


def resolve_server_profile(profile_name: str | None) -> Actor:
    """Resolve a server-side profile name to an immutable `Actor`.

    - `None` or empty string resolves to `DEFAULT_READONLY_PROFILE` (`READ_ONLY`).
    - Any unknown profile fails closed with `IdentityError`.
    - `ActorRole.OWNER` is never returned by remote profile resolution.
    """
    if profile_name is None or not profile_name.strip():
        return SERVER_PROFILES[DEFAULT_READONLY_PROFILE]

    key = profile_name.strip()
    actor = SERVER_PROFILES.get(key)
    if actor is None:
        raise IdentityError(f"Unknown server-side broker profile: {key!r}")
    if actor.role == ActorRole.OWNER:
        raise IdentityError("Remote stdio profiles cannot bind owner role")
    return actor
