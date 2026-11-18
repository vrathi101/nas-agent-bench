"""Episode (virtual) keys: generation, hashing, scopes and the hashed key registry.

A key is 'nbk_' + 32 hex chars (128 bits), shown once by create_episode. Only its sha256 is stored,
as the KV key of a record {episode_id, route, model, effort, max_inflight, scope, revoked,
expires_utc} (DESIGN section 6). The gateway reads the same records to authenticate requests.

Scopes (hardening key split, 2026-11-15; notes/hardening.md "Key split"): a record's `scope` says
which gateway routes accept the key.
- "all": the nas routes and the episode's model routes (one combined key, held by the sandbox;
  the native and exploratory tracks, whose CLIs call the model from inside the sandbox). A
  record without a `scope` (written before the split) is "all".
- "nas": the nas routes only (`/nas/v1/*`): the common track's sandbox key, in /etc/nas/env.
- "llm": the episode's model routes only (its route, model, effort and policy): the common
  track's host key, kept in the Harbor host's memory for Terminus-2's LLM loop (never in the
  sandbox). Refused on /nas and never an admin credential (admin ops are Modal RPC only).
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Mapping
from typing import Any, Literal, get_args

from nasbench.broker.common import parse_utc
from nasbench.broker.store import KV, MemoryKV

KEY_RE = re.compile(r"nbk_[0-9a-f]{32}")
KeyScope = Literal["all", "nas", "llm"]
KEY_SCOPES: tuple[KeyScope, ...] = get_args(KeyScope)
RouteKind = Literal["nas", "llm"]  # what a gateway route serves: the broker's ops or a model


def new_agent_key() -> str:
    return "nbk_" + secrets.token_hex(16)


def hash_key(agent_key: str) -> str:
    return hashlib.sha256(agent_key.encode()).hexdigest()


def record_scope(record: Mapping[str, Any]) -> KeyScope:
    """A key record's scope ("all" when absent: a record written before the key split). An
    unknown value raises ValueError (a malformed record is refused, never widened)."""
    scope = record.get("scope", "all")
    if scope not in KEY_SCOPES:
        raise ValueError(f"key record has unknown scope {scope!r}")
    return scope


def scope_allows(scope: KeyScope, kind: RouteKind) -> bool:
    """Whether a key of `scope` is accepted on a route serving `kind`."""
    return scope == "all" or scope == kind


class KeyRegistry:
    """Hashed key records over a KV (modal.Dict 'nasbench-keys' in production)."""

    def __init__(self, kv: KV | None = None) -> None:
        self.kv: KV = kv if kv is not None else MemoryKV()

    def put_many(self, records: Mapping[str, dict[str, Any]]) -> None:
        """Write key records (keyed by key hash) in one batch."""
        self.kv.update(records)

    def get(self, key_hash: str) -> dict[str, Any] | None:
        record = self.kv.get(key_hash)
        return record if isinstance(record, dict) else None

    def resolve(self, agent_key: str, now: float) -> dict[str, Any] | None:
        """The record for a live key, or None if malformed, unknown, revoked or expired (any
        scope: callers check `scope_allows` for the route they serve)."""
        if not KEY_RE.fullmatch(agent_key):
            return None
        record = self.get(hash_key(agent_key))
        if record is None or record.get("revoked"):
            return None
        if now >= parse_utc(str(record["expires_utc"])):
            return None
        return record
