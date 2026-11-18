"""Episode virtual keys as the gateway sees them: extraction, hashing and the key record.

Keys are `nbk_` + 32 hex chars, created by the broker (`nasbench.broker.keys`), which stores only
the sha256 as the key of a record {episode_id, route, model, effort, max_inflight, scope, revoked,
expires_utc} (DESIGN section 6). Clients present the key as `Authorization: Bearer`, `x-api-key`,
`x-goog-api-key` or `?key=`.

`scope` (hardening key split, `nasbench.broker.keys`): "all" (one combined key; absent in records
written before the split), "nas" (the /nas routes only: a common-track sandbox key) or "llm" (the
episode's model routes only: the common track's host key). A key used outside its scope is a
403 `key_scope`, logged as a violation.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol, get_args

Route = Literal["anthropic", "openai", "openrouter", "gemini"]
ROUTES: tuple[Route, ...] = get_args(Route)
KeyScope = Literal["all", "nas", "llm"]  # nasbench.broker.keys.KeyScope
KEY_SCOPES: tuple[KeyScope, ...] = get_args(KeyScope)
RouteKind = Literal["nas", "llm"]  # what a route serves: the broker's ops or a model
KEY_RE = re.compile(r"nbk_[0-9a-f]{32}")
KEY_HEADERS = ("x-api-key", "x-goog-api-key")


def hash_key(key: str) -> str:
    """The key-store id of a virtual key (same as `nasbench.broker.keys.hash_key`)."""
    return hashlib.sha256(key.encode()).hexdigest()


class KeyStore(Protocol):
    """Read access to the key records, keyed by `hash_key(key)` (modal.Dict in production)."""

    async def get(self, key_hash: str) -> Mapping[str, Any] | None: ...


class InMemoryKeyStore:
    """Key store for local runs and tests."""

    def __init__(self, records: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self.records: dict[str, Mapping[str, Any]] = dict(records or {})

    def add(self, key: str, record: Mapping[str, Any]) -> None:
        self.records[hash_key(key)] = record

    async def get(self, key_hash: str) -> Mapping[str, Any] | None:
        return self.records.get(key_hash)


@dataclass(frozen=True)
class KeyRecord:
    """One episode's binding: which route, model and effort its key may use."""

    key_hash: str
    episode_id: str
    route: Route
    model: str
    effort: str
    max_inflight: int = 8
    revoked: bool = False
    expires_unix: float | None = None
    scope: KeyScope = "all"

    @classmethod
    def parse(cls, key_hash: str, raw: Mapping[str, Any]) -> KeyRecord:
        """Validate a stored record; raises ValueError if it is malformed (an unknown scope too:
        a malformed record is refused, never widened)."""
        route = raw.get("route")
        if route not in ROUTES:
            raise ValueError(f"key record has unknown route {route!r}")
        scope = raw.get("scope", "all")
        if scope not in KEY_SCOPES:
            raise ValueError(f"key record has unknown scope {scope!r}")
        expires = raw.get("expires_utc")
        return cls(
            key_hash=key_hash,
            episode_id=str(raw["episode_id"]),
            route=route,
            model=str(raw["model"]),
            effort=str(raw["effort"]),
            max_inflight=int(raw.get("max_inflight", 8)),
            revoked=bool(raw.get("revoked", False)),
            expires_unix=None if expires is None else _parse_utc(str(expires)),
            scope=scope,
        )

    def live(self, now: float) -> bool:
        return not self.revoked and (self.expires_unix is None or now < self.expires_unix)

    def allows(self, kind: RouteKind) -> bool:
        """Whether this key is accepted on a route serving `kind` ("nas" or "llm")."""
        return self.scope == "all" or self.scope == kind


def _parse_utc(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def extract_key(headers: Mapping[str, str], query: Mapping[str, str]) -> str | None:
    """The single virtual key a request presents, or None if it presents none or several."""
    found: set[str] = set()
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        found.add(auth[7:].strip())
    for name in KEY_HEADERS:
        if value := headers.get(name, "").strip():
            found.add(value)
    if value := query.get("key", "").strip():
        found.add(value)
    if len(found) != 1:
        return None
    key = found.pop()
    return key if KEY_RE.fullmatch(key) else None
